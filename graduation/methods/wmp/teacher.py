"""Frozen DreamerV3 RSSM world model and ActorCriticWMP teacher interface for Unitree A1.

Reconstructs the exact trained WMP world model and locomotion policy from a frozen snapshot,
verifies deterministic forward-pass tensor signatures (`atol = rtol = 1e-3` across GPU architectures),
and exposes synchronized 10 Hz RSSM latent updates alongside 50 Hz teacher action/value targets.

--- [教学导读] ---
【为什么默认开启 `lightweight=True` 轻量模式？】
原版 WMP 训练器初始化时会分配数百万条 AMP 回放缓存与世界模型图像序列缓存，光空载就要吃掉 8~10 GB 显存！
`lightweight=True` 只精确实例化推理所需的 `WorldModel`（DreamerV3 RSSM）与 `ActorCriticWMP` 权重并冻结梯度，
使整套在线闭环蒸馏（128 并行环境 + 深度相机渲染 + 脉冲学生 BPTT）在单张 15~16 GB 显存 GPU 上流畅运行！
"""
import gc
from pathlib import Path
from types import SimpleNamespace

import torch

from graduation.paths import WMP


class FrozenWMP:
    def __init__(self, checkpoint, env, adapter, out, *, lightweight=True):
        path = Path(checkpoint)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.iteration = int(saved["iter"])
        train = saved["train_cfg"]
        wm = dict(saved["wm_config"])

        if lightweight:
            from dreamer import networks as dreamer_networks
            from dreamer.models import WorldModel
            from rsl_rl.modules import ActorCriticWMP

            wm.update(
                device=str(env.device),
                compile=False,
                batch_size=wm.get("batch_size", 2),
                batch_length=wm.get("batch_length", 16),
                train_steps_per_iter=wm.get("train_steps_per_iter", 1),
                train_start_steps=wm.get("train_start_steps", 256),
                num_actions=adapter.num_actions * adapter.cfg.depth.update_interval,
            )
            wm_ns = SimpleNamespace(**wm)
            prop_dim = adapter.num_obs - adapter.privileged_dim - adapter.height_dim - adapter.num_actions
            image_shape = tuple(adapter.cfg.depth.resized) + (1,)
            orig_mlp_defaults = dreamer_networks.MLP.__init__.__defaults__
            dreamer_networks.MLP.__init__.__defaults__ = tuple(
                str(env.device) if v == "cuda" else v for v in orig_mlp_defaults
            )
            try:
                world = WorldModel(
                    wm_ns,
                    {"prop": (prop_dim,), "image": image_shape},
                    use_camera=adapter.cfg.depth.use_camera,
                ).to(env.device)
            finally:
                dreamer_networks.MLP.__init__.__defaults__ = orig_mlp_defaults
            history_dim = 5 * (adapter.num_obs - adapter.privileged_dim - adapter.height_dim - 3)
            num_critic_obs = adapter.num_privileged_obs if adapter.num_privileged_obs is not None else adapter.num_obs
            policy = ActorCriticWMP(
                num_actor_obs=adapter.num_obs,
                num_critic_obs=num_critic_obs,
                num_actions=adapter.num_actions,
                height_dim=adapter.height_dim,
                privileged_dim=adapter.privileged_dim,
                history_dim=history_dim,
                wm_feature_dim=int(wm_ns.dyn_deter),
                **train["policy"],
            ).to(env.device)

            policy_state = {k: v.to(env.device) for k, v in saved["model_state_dict"].items()}
            world_state = {k: v.to(env.device) for k, v in saved["world_model_dict"].items()}
            policy.load_state_dict(policy_state)
            world.load_state_dict(world_state)
            for module, ref in ((policy, policy_state), (world, world_state)):
                for name, value in module.state_dict().items():
                    if not torch.equal(value, ref[name]):
                        raise RuntimeError(f"Checkpoint tensor mismatch: {name}")

            self.checkpoint_verified = False
            if "signatures" in saved:
                with torch.no_grad():
                    sig_policy = policy.act_inference(
                        torch.zeros(1, adapter.num_obs, device=env.device),
                        torch.zeros(1, history_dim, device=env.device),
                        torch.zeros(1, int(wm_ns.dyn_deter), device=env.device),
                    ).cpu()
                    sig_encoder = world.encoder(
                        {
                            "prop": torch.zeros(1, prop_dim, device=env.device),
                            "image": torch.zeros(1, *image_shape, device=env.device),
                        }
                    ).cpu()
                # Cross-architecture (TF32 Ampere/Blackwell export vs pure FP32 Turing/CPU) Conv2d diff is ~2.2e-4
                tol = 1e-3
                self.signature_max_abs_diff = {
                    "policy": float((sig_policy - saved["signatures"]["policy"].cpu()).abs().max()),
                    "encoder": float((sig_encoder - saved["signatures"]["encoder"].cpu()).abs().max()),
                }
                torch.testing.assert_close(sig_policy, saved["signatures"]["policy"].cpu(), rtol=tol, atol=tol)
                torch.testing.assert_close(sig_encoder, saved["signatures"]["encoder"].cpu(), rtol=tol, atol=tol)
                self.checkpoint_verified = True

            self.policy = policy.eval().requires_grad_(False)
            self.world = world.eval().requires_grad_(False)
            self.latent_size = int(wm_ns.dyn_deter)
            del saved, policy_state, world_state
            gc.collect()
        else:
            from wmp_lab.runner import Runner

            train["runner"]["amp_num_preload_transitions"] = 64
            train["algorithm"]["amp_replay_buffer_size"] = 512
            dataset = WMP / "datasets/mocap_motions"
            train["runner"]["amp_motion_files"] = sorted(str(p) for p in dataset.glob("*.txt"))
            del saved
            runner = Runner(
                adapter, train, str(out), env.device, wm_batch=wm["batch_size"],
                wm_length=wm["batch_length"], wm_updates=wm["train_steps_per_iter"],
                wm_start=wm["train_start_steps"],
            )
            runner.load(str(path), load_optimizer=False)
            self.checkpoint_verified = runner.round_trip_verified
            self.policy = runner.alg.actor_critic.eval().requires_grad_(False)
            self.world = runner._world_model.eval().requires_grad_(False)
            self.latent_size = runner.wm_feature_dim

        self.wm_latent_size = int(train["policy"].get("wm_latent_dim", 32))
        self.prop_latent_size = int(train["policy"].get("latent_dim", 35))
        self.env = env
        self.offset = adapter.privileged_dim
        self.height_dim = adapter.height_dim
        self.period = adapter.cfg.depth.update_interval
        device, count = env.device, env.num_envs
        self.history = torch.zeros(count, 5, 42, device=device)
        self.action_history = torch.zeros(count, self.period, 12, device=device)
        self.first = torch.ones(count, device=device)
        self.feature = torch.zeros(count, self.latent_size, device=device)
        self.state = None

    def _update_step(self, obs, step, image_override=None):
        start = self.offset
        no_command = torch.cat((obs[:, start:start + 6], obs[:, start + 9:-self.height_dim]), dim=1)
        self.history = torch.cat((self.history[:, 1:], no_command[:, None]), dim=1)
        if step % self.period == 0:
            prop = obs[:, start:start + 33]
            image = self.env.core.depth_buffer[:, -2, ..., None] if image_override is None else image_override
            embedding = self.world.encoder({"prop": prop, "image": image, "is_first": self.first})
            self.state, _ = self.world.dynamics.obs_step(
                self.state, self.action_history.flatten(1), embedding, self.first, sample=False
            )
            self.feature = self.world.dynamics.get_deter_feat(self.state)
            self.first.zero_()

    @torch.no_grad()
    def act(self, obs, step, image_override=None):
        self._update_step(obs, step, image_override=image_override)
        action = self.policy.act_inference(obs, self.history.flatten(1), self.feature)
        return action, self.feature

    @torch.no_grad()
    def act_with_targets(self, obs, step, image_override=None):
        self._update_step(obs, step, image_override=image_override)
        flat_history = self.history.flatten(1)
        prop_latent = self.policy.history_encoder(flat_history)
        wm_latent = self.policy.wm_feature_encoder(self.feature)
        command = obs[:, self.offset + 6:self.offset + 9]
        action = self.policy.actor(torch.cat((prop_latent, command, wm_latent), dim=-1))
        return {
            "action": action,
            "deter": self.feature,
            "wm_latent": wm_latent,
            "prop_latent": prop_latent,
            "lin_vel": prop_latent[:, -3:],
        }

    def advance(self, executed, done):
        self.action_history = torch.cat((self.action_history[:, 1:], executed[:, None]), dim=1)
        self.action_history[done] = 0
        self.history[done] = 0
        self.feature = self.feature.masked_fill(done[:, None], 0)
        self.first[done] = 1
