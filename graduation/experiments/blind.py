"""Unified blind-locomotion training and evaluation loop for S-HIM, HIMLoco ANN, FullySNN RMA, and PPO-MLP.

Orchestrates vectorized Isaac Lab rollouts, pre-reset AMP transition collection,
decoupled auxiliary estimator optimization, balanced CaRe-BN population recalibration,
microbatched PPO updates, and verified TorchScript policy export.

--- [教学导读：单轮迭代（Iteration）完整执行时序拆解】 ---
当你运行 `scripts/bench_blind.py s-him --task s_him_a1_rough_cmdcur` 时，每一轮迭代严格按以下 6 步闭环推进：
1. **在线采样（Rollout，`steps=100` 步 × `4096` 环境）**：
   - 估计器与脉冲 Actor 在 `statistics="fixed"`（或配置的采样统计模式）下推理 12 维动作，仿真器推进 20 ms 控制步；
   - 若开启 AMP（`args.amp=True`），提取无噪 `(s_t, s_{t+1})` 动作转移对（摔倒环境通过 `attach_amp_terminal_hook` 取重置前真实末态），由 `AmpDiscriminator.predict_reward` 计算风格奖励并叠加到环境任务奖励上；
2. **GAE 优势估计**：调用 `returns()` 计算 100 步折扣回报 `target` 与标准化优势 `advantage`；
3. **S-HIM 自监督状态估计器更新（Auxiliary Update）**：
   - 使用独立优化器 `aux_optimizer`（`aux_learning_rate=3e-4`）优化 `velocity_loss + swap_weight * swap_loss`；
   - 正式训练默认覆盖整轮数据，每遍均分为至多四组。每组内按最多 2048 条微批累积梯度，统一裁剪并更新一次。409600 条时每组 102400 条，每遍仍只更新四次。指定 `--aux-epochs 5` 即可对齐 ANN 的遍数与更新次数。
4. **CaRe-BN 地形均衡总体校准（Balanced Calibration）**：
   - 每隔 `calibration_interval=5` 轮，从不同地形难度与速度区间均衡抽取样本执行 `model.calibrate()`，消除课程推进带来的脉冲分布漂移；
5. **AMP 判别器更新**：从策略回放池 `AmpReplayBuffer` 与动捕专家库 `AmpMotionDataset` 各采小批次更新 LSGAN + GP；
6. **PPO 策略与价值更新**：若 `ppo_rollout_features=True`，PPO 复用采样时的演员输入。关闭后才会用更新后的估计器重算输入。估计器独立更新造成的动作漂移需要单独监测。
"""

import json
import math
from contextlib import nullcontext
from pathlib import Path


def resolve_shim_budget(args, checkpoint):
    """Restore explicit sampling choices while scaling automatic grouping with the rollout.

    --- [教学导读] ---
    无预算记录的历史权重采用新的全量默认值。新权重中保留自动分组标记，
    续训改并行环境数时重新计算分组。显式切换抽样量后恢复自动分组，
    避免把旧对照的逐微批更新带入全量训练，造成每轮更新次数突增。
    """
    saved = (checkpoint or {}).get("aux_budget", {}) if not args.eval else {}
    samples = getattr(args, "aux_samples", None)
    epochs = getattr(args, "aux_epochs", None)
    accumulation = getattr(args, "aux_accumulation", None)
    if accumulation is None and samples is None:
        accumulation = saved.get("aux_accumulation")
    args.aux_samples = saved.get("aux_samples", 0) if samples is None else samples
    args.aux_epochs = saved.get("aux_epochs", 1) if epochs is None else epochs
    args.aux_accumulation = 1 if accumulation is None and not args.paper_training else accumulation
    if getattr(args, "aux_max_grad_norm", None) is None:
        args.aux_max_grad_norm = saved.get("aux_max_grad_norm", 1.0)
    if not 0 < args.aux_max_grad_norm < math.inf:
        raise ValueError("Estimator gradient limit must be positive and finite")


def update_shim_estimator(model, optimizer, parameters, histories, successors, *, samples,
                          epochs, accumulation, microbatch, swap_weight, estimator_stats, diagnostics,
                          graphs=None, aux_max_grad_norm=1.0):
    """Cover the rollout in up to four balanced updates per pass unless explicitly overridden.

    --- [教学导读] ---
    samples 为零时取全量。每轮只打乱一次，让各遍学习相同的转移。先累加梯度，
    每组最后统一裁剪和更新。末组可能不足整批，按真实样本数加权。归一化和
    Sinkhorn 分配仍在微批内计算，因此不能把累积梯度当作整批统计完全等价。
    裁剪阈值独立于 PPO。记录每次 Adam 更新前的全局 L2 梯度范数，裁剪比例
    以更新次数为分母。统计随轮末汇总，避免为日志每步增加一次设备同步。
    """
    import torch

    total = len(histories)
    count = min(samples or total, total)
    order = torch.randperm(total, device=histories.device)[:count]
    if accumulation is None:
        # [教学] 平分后再拆微批，避免尾部只剩一条样本却独占一次 Adam 更新。
        groups = order.tensor_split(min(4, math.ceil(count / microbatch)))
        batches = [g.tensor_split(math.ceil(len(g) / microbatch)) for g in groups]
    else:
        groups = order.split(microbatch * accumulation)
        batches = [g.split(microbatch) for g in groups]
    steps = 0
    visits = 0
    sums = histories.new_zeros(3, dtype=torch.float32)
    norms = []
    metrics = {}
    for epoch in range(epochs):
        for group, chunks in zip(groups, batches):
            optimizer.zero_grad(set_to_none=True)
            for batch in chunks:
                visits += len(batch)
                last = visits == count * epochs
                if graphs is not None and estimator_stats == "batch" and not (diagnostics and last):
                    result = graphs.auxiliary(histories[batch], successors[batch])
                else:
                    result = model.auxiliary_loss(
                        histories[batch], successors[batch], swap_weight, estimator_stats=estimator_stats,
                        return_metrics=diagnostics and last,
                    )
                loss, regression, swap = result[:3]
                if len(result) == 4:
                    metrics.update(result[3])
                sums += torch.stack((loss.detach(), regression.detach(), swap.detach())) * len(batch)
                (loss * (len(batch) / len(group))).backward()
            norms.append(torch.nn.utils.clip_grad_norm_(parameters, aux_max_grad_norm, error_if_nonfinite=True))
            optimizer.step()
            steps += 1
    # [教学] 保留旧日志最后一批的读数，跨不同数据量比较时另看按样本加权均值。
    norms = torch.stack(norms)
    loss_mean, velocity_mean, swap_mean, grad_mean, grad_max, clip_fraction = torch.cat((
        sums / (count * epochs),
        torch.stack((norms.mean(), norms.max(), (norms > aux_max_grad_norm).float().mean())),
    )).tolist()
    if visits != count * epochs:
        raise RuntimeError("Incomplete estimator pass over the requested transitions")
    metrics.update(aux_unique_samples=count, aux_sample_fraction=count / total,
                   aux_sample_visits=visits, aux_optimizer_steps=steps,
                   aux_microbatches=sum(map(len, batches)) * epochs,
                   aux_step_samples_min=min(map(len, groups)), aux_step_samples_max=max(map(len, groups)),
                   auxiliary_loss=float(loss.detach()), velocity_loss=float(regression.detach()),
                   swap_loss=float(swap.detach()), auxiliary_loss_mean=loss_mean,
                   velocity_loss_mean=velocity_mean, swap_loss_mean=swap_mean,
                   aux_grad_norm_mean=grad_mean, aux_grad_norm_max=grad_max,
                   aux_clip_fraction=clip_fraction)
    return metrics


def store_rollout_step(storage, fields, tick, steps):
    """Snapshot one transition into reusable, time-major tensors during no-grad sampling.

    --- [教学导读] ---
    各字段按实际形状和数据类型只分配一次，逐帧拷贝到对应时间槽，保留完整特权观测。
    这样即使仿真器在下一步复用或改写张量，旧帧也不会跟着变化。整轮优化结束后
    才能覆盖下一轮的数据，无需同时保存逐步列表、拼接结果和上一轮的整块张量。
    """
    if storage is None:
        storage = tuple(value.new_empty((steps, *value.shape)) for value in fields)
    for dst, value in zip(storage, fields, strict=True):
        dst[tick].copy_(value)
    return storage


def run(args):
    import random
    from time import monotonic

    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.distributions import Normal

    from graduation.evaluation.energy import SynapticMeter
    from graduation.legacy.base.s_him_base_config import BlindBenchCfgPPO
    from graduation.methods.fully_snn.rma import build_rma, load_rma_policy
    from graduation.methods.ppo_mlp.policy import build_mlp
    from graduation.methods.s_him.policy import SHIM, shim_spike_inputs
    from graduation.rl.amp import (
        AmpDiscriminator, AmpMotionDataset, AmpReplayBuffer, RunningMomentNormalizer,
        amp_obs_dim, attach_amp_terminal_hook, extract_him_amp_observations,
        resolve_amp_motion_files,
    )
    from graduation.rl.ppo import ppo_update, returns
    from graduation.sim.himloco import (
        himloco_algorithm_kwargs, himloco_policy_kwargs, himloco_ppo_with_lr_floor, make_blind_env,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env, adapter, defaults = make_blind_env(args)
    try:
        managed = getattr(args, "managed", False)
        if managed and (list(env.core.dof_names) != args.expected_joints or
                        f"_{env.core.cfg.asset.name}_" not in args.task):
            raise ValueError("Simulation robot or joint order differs from preflight")
        obs, critic_obs = adapter.reset()
        model_config_keys = ("normalization", "history", "estimator_width", "estimator_layers", "actor_widths",
                             "population", "ticks", "en_pop_dim", "estimator", "grsn_threshold", "grsn_bias",
                             "critic_widths", "actor_output_norm", "actor_type", "actor_norm", "actor_threshold",
                             "actor_output_spike", "actor_readout_mode", "actor_surrogate",
                             "en_mean_range", "en_std", "freeze_encoder", "actor_intra_feedback",
                             "swap_temperature", "swap_reduction", "target_mode", "multiscale_beta",
                             "dual_spike_trace_readout", "actor_proprio_error")
        policy_cfg = defaults["policy"]
        ppo_cfg = defaults["algorithm"]
        epochs = ppo_cfg["num_learning_epochs"]
        if not getattr(args, "task", None) and not args.paper_training:
            epochs = BlindBenchCfgPPO.algorithm.num_learning_epochs
        args.critic_widths = tuple(
            policy_cfg["critic_hidden_dims"] if args.paper_training else policy_cfg["default_critic_widths"]
        )
        args.actor_widths = tuple(args.actor_widths or policy_cfg["default_actor_widths"])
        args.en_mean_range = tuple(args.en_mean_range)
        args.actor_norm = None if args.actor_norm == "inherit" else args.actor_norm
        args.actor_output_spike = getattr(args, "actor_output_spike", args.actor_readout_mode == "spike")
        max_log_std = math.log(float(args.max_action_std)) if args.max_action_std else 2.0
        checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True) if args.checkpoint else None
        if checkpoint and checkpoint.get("robot", env.core.cfg.asset.name) != env.core.cfg.asset.name:
            raise ValueError("Checkpoint robot does not match the selected training task")
        if checkpoint and checkpoint.get("joint_names", list(env.core.dof_names)) != list(env.core.dof_names):
            raise ValueError("Checkpoint joint ordering does not match the selected robot")

        if checkpoint and args.method == "s-him":
            for key, val in checkpoint.get("model_config", {}).items():
                if managed and key not in model_config_keys:
                    raise ValueError(f"Unexpected model configuration field: {key}")
                setattr(args, key, val)
        args.grsn_threshold = 1.0 if args.grsn_threshold is None else args.grsn_threshold
        width = adapter.num_one_step_obs
        actions = adapter.num_actions
        himloco = args.method == "himloco"
        alg = None
        if himloco:
            from rsl_rl.modules.him_actor_critic import HIMActorCritic
            model = HIMActorCritic(obs.shape[1], critic_obs.shape[1], width, actions,
                                   **himloco_policy_kwargs(defaults)).to(args.device)
            if not args.eval:
                from rsl_rl.algorithms.him_ppo import HIMPPO

                if args.aux_max_grad_norm is None:
                    args.aux_max_grad_norm = (checkpoint or {}).get("aux_budget", {}).get(
                        "aux_max_grad_norm", model.estimator.max_grad_norm)
                if not 0 < args.aux_max_grad_norm < math.inf:
                    raise ValueError("Estimator gradient limit must be positive and finite")
                model.estimator.max_grad_norm = args.aux_max_grad_norm
                algorithm = dict(
                    himloco_algorithm_kwargs(defaults), learning_rate=args.learning_rate, schedule=args.lr_schedule,
                    desired_kl=args.desired_kl, entropy_coef=args.entropy_coef, max_grad_norm=args.max_grad_norm,
                )
                ppo_class = HIMPPO
                if args.lr_schedule == "adaptive" and getattr(args, "override_lr_min", False):
                    ppo_class = himloco_ppo_with_lr_floor(HIMPPO, args.lr_min)
                alg = ppo_class(model, device=args.device, **algorithm)
                alg.init_storage(args.num_envs, args.steps, [obs.shape[1]], [critic_obs.shape[1]], [actions])
        elif args.method == "s-him":
            model = SHIM(width, critic_obs.shape[1], actions, args.normalization, args.history,
                         args.estimator_width, args.estimator_layers, actor_widths=tuple(args.actor_widths),
                         population=args.population, ticks=args.ticks,
                         recurrent=args.estimator == "grsn", grsn_threshold=args.grsn_threshold,
                         grsn_bias=args.grsn_bias, critic_widths=args.critic_widths,
                         actor_output_norm=args.actor_output_norm, actor_type=args.actor_type,
                         swap_temperature=args.swap_temperature, swap_reduction=args.swap_reduction,
                         target_mode=args.target_mode, actor_norm=args.actor_norm,
                         actor_threshold=args.actor_threshold,
                         actor_output_spike=args.actor_output_spike,
                         en_pop_dim=args.en_pop_dim,
                         actor_readout_mode=args.actor_readout_mode,
                         actor_surrogate=args.actor_surrogate,
                         en_mean_range=args.en_mean_range,
                         en_std=args.en_std,
                         freeze_encoder=args.freeze_encoder,
                         actor_intra_feedback=args.actor_intra_feedback,
                         multiscale_beta=args.multiscale_beta,
                         dual_spike_trace_readout=args.dual_spike_trace_readout,
                         actor_proprio_error=args.actor_proprio_error).to(args.device)
            with torch.no_grad():
                model.log_std.fill_(math.log(policy_cfg["init_noise_std"]))
            if hasattr(model.actor, "static_projection"):
                model.actor.static_projection = not args.legacy_actor_projection
            if args.actor_output_bias_offset and hasattr(model.actor, "layers"):
                with torch.no_grad():
                    model.actor.layers[-1].bias.add_(args.actor_output_bias_offset)
        elif args.method == "fully-snn":
            dimensions = (width, critic_obs.shape[1], obs.shape[1], actions, args.device)
            if args.eval:
                model, _ = load_rma_policy(checkpoint, *dimensions)
            else:
                model = build_rma(*dimensions)
        else:
            model = build_mlp(obs.shape[1], critic_obs.shape[1], actions, args.device)
        shim = args.method == "s-him"
        rma = args.method == "fully-snn"
        if shim:
            if getattr(args, "snn_fusion", "off") != "off":
                from graduation.methods.s_him.fusion import configure_fusion

                configure_fusion(model, args.snn_fusion, temporal=getattr(args, "snn_temporal", False))
            resolve_shim_budget(args, checkpoint)
            if not args.eval:
                total = args.num_envs * args.steps
                n = min(args.aux_samples or total, total)
                print(f"[Estimator] {n}/{total} windows ({n/total:.2%}), {args.aux_epochs} pass(es), "
                      f"accumulation={args.aux_accumulation or 'auto (up to 4 steps per pass)'}", flush=True)
            aux_params = [*model.estimator.parameters(), *model.estimate.parameters(),
                          *model.target.parameters(), model.prototypes]
            if model.estimate_trace is not None:
                aux_params.extend(model.estimate_trace.parameters())
            ppo_params = [*model.actor.parameters(), *model.critic.parameters(), model.log_std]
        elif rma:
            aux_params = list(model.upstream.adaptation_module.parameters())
            ppo_params = [*model.upstream.actor.parameters(), *model.upstream.critic.parameters(),
                          *model.upstream.env_factor_encoder.parameters()]
        else:
            aux_params = []
            ppo_params = list(model.parameters())
        if himloco:
            optimizer = alg.optimizer if alg is not None else None
        elif shim and (args.log_std_lr_scale != 1.0 or args.actor_weight_decay > 0.0):
            optimizer = torch.optim.AdamW([
                {"params": list(model.actor.parameters()), "lr": args.learning_rate, "lr_scale": 1.0,
                 "weight_decay": args.actor_weight_decay},
                {"params": list(model.critic.parameters()), "lr": args.learning_rate, "lr_scale": 1.0,
                 "weight_decay": 0.0},
                {"params": [model.log_std], "lr": args.learning_rate * args.log_std_lr_scale,
                 "lr_scale": args.log_std_lr_scale, "weight_decay": 0.0},
            ], lr=args.learning_rate)
        else:
            optimizer = torch.optim.Adam(ppo_params, lr=args.learning_rate)
        aux_optimizer = torch.optim.Adam(aux_params, lr=args.aux_learning_rate) if aux_params else None

        amp_enabled = bool(args.amp and not args.eval)
        obs_mode = getattr(args, "amp_obs_mode", "wmp30")
        amp_dataset = amp_replay = amp_norm = amp_disc = amp_optimizer = None
        if amp_enabled:
            obs_dim = amp_obs_dim(obs_mode)
            if not args.amp_motions and env.core.cfg.asset.name in ("go2", "a1"):
                if (env.core.cfg.asset.name == "go2") != args.amp_motion_set.startswith("go2_"):
                    raise ValueError("AMP preset robot mismatch")
            motion_paths, amp_leg_order = resolve_amp_motion_files(args.amp_motion_set, args.amp_motions)
            if args.amp_motions:
                for source in motion_paths:
                    identifiers = set(Path(source).parts) | {Path(source).stem.split("_")[0]}
                    for other in ("go2", "a1"):
                        if other in identifiers and other != env.core.cfg.asset.name:
                            raise ValueError(f"Explicit AMP motion robot mismatch: {source}")
            amp_dataset = AmpMotionDataset(
                motion_paths, time_between_frames=env.step_dt,
                preload_transitions=args.amp_preload, device=args.device, seed=args.seed,
                leg_order=amp_leg_order, obs_mode=obs_mode,
                mirror_symmetry=getattr(args, "amp_mirror_symmetry", False),
                bidirectional=getattr(args, "amp_bidirectional", False),
            )
            amp_replay = AmpReplayBuffer(obs_dim, args.amp_replay_size, args.device)
            amp_norm = RunningMomentNormalizer(obs_dim).to(args.device)
            amp_disc = AmpDiscriminator(
                obs_dim, hidden_dims=args.amp_discr_widths,
                amp_reward_coef=args.amp_reward_coef, task_reward_lerp=args.amp_task_lerp, dt=env.step_dt,
                logit_reg=getattr(args, "amp_logit_reg", 0.0),
                target_scale=getattr(args, "amp_target_scale", 1.0),
                grad_pen_mix=getattr(args, "amp_grad_pen_mix", False),
                obs_noise_std=getattr(args, "amp_obs_noise_std", 0.0),
            ).to(args.device)
            amp_optimizer = torch.optim.Adam(
                amp_disc.parameters(), lr=args.amp_discr_lr,
                weight_decay=getattr(args, "amp_discr_weight_decay", 0.0),
            )
            attach_amp_terminal_hook(env, obs_mode=obs_mode)

        def mean(observation, privileged=None):
            if args.method == "himloco":
                return model.act_inference(observation)
            if shim:
                return model(observation)
            if rma:
                return model.mean(observation, privileged)
            return model.actor(observation)

        def value(observation, privileged):
            return model.value(observation, privileged) if rma else model.critic(privileged)

        completed = 0
        if args.checkpoint:
            if args.method == "himloco":
                model.load_state_dict(checkpoint["model_state_dict"])
            elif checkpoint["method"] != args.method:
                raise ValueError("Checkpoint method does not match requested method")
            elif not (rma and args.eval):
                model.load_state_dict(checkpoint["model"])
            if not args.eval:
                if alg is not None:
                    optimizer.load_state_dict(checkpoint.get("optimizer", checkpoint.get("optimizer_state_dict")))
                    alg.learning_rate = optimizer.param_groups[0]["lr"]
                    estimator_state = checkpoint.get("estimator_optimizer", checkpoint.get("estimator_optimizer_state_dict"))
                    if estimator_state is not None:
                        model.estimator.optimizer.load_state_dict(estimator_state)
                else:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                if aux_optimizer:
                    aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
                    if getattr(args, "override_aux_lr", False):
                        for group in aux_optimizer.param_groups:
                            group["lr"] = args.aux_learning_rate
                    args.aux_learning_rate = aux_optimizer.param_groups[0]["lr"]
                if amp_enabled and checkpoint.get("amp") is not None:
                    amp_state = checkpoint["amp"]
                    amp_disc.load_state_dict(amp_state["discriminator"])
                    amp_norm.load_state_dict(amp_state["normalizer"])
                    amp_optimizer.load_state_dict(amp_state["optimizer"])
                if himloco:
                    completed = int(checkpoint.get("iteration", checkpoint.get("iter", 0)))
                else:
                    completed = checkpoint["iteration"]
                core = getattr(env, "core", None)
                saved = checkpoint.get("terrain_levels")
                target = getattr(core, "terrain_levels", None)
                if args.terrain != "flat" and saved is not None and saved.numel() and target is not None:
                    levels = saved.flatten().to(device=target.device, dtype=target.dtype)
                    if levels.numel() != target.numel():
                        levels = levels[torch.arange(target.numel(), device=target.device) % levels.numel()]
                    if getattr(core, "max_terrain_level", None) is not None:
                        levels = levels.clamp(0, core.max_terrain_level - 1)
                    target.copy_(levels.reshape_as(target))
                    if all(getattr(core, name, None) is not None
                           for name in ("terrain_origins", "terrain_types", "env_origins")):
                        core.env_origins[:] = core.terrain_origins[target.long(), core.terrain_types.long()]
                    # Respawn on the restored terrain without applying the curriculum to this reset.
                    had_init_done = hasattr(core, "init_done")
                    init_done = getattr(core, "init_done", None)
                    core.init_done = False
                    try:
                        obs, critic_obs = adapter.reset()
                    finally:
                        if had_init_done:
                            core.init_done = init_done
                        else:
                            del core.init_done
        if shim and args.max_action_std:
            with torch.no_grad():
                model.log_std.clamp_(max=max_log_std)

        teacher = warm_optimizer = warmstart_spec = None
        if args.warmstart_teacher:
            from rsl_rl.modules.him_actor_critic import HIMActorCritic

            warmstart_spec = {"teacher": str(args.warmstart_teacher.resolve()), "iterations": args.warmstart_iterations}
            if checkpoint and checkpoint.get("warmstart_spec") != warmstart_spec:
                raise ValueError("Resume imitation with the same teacher and warm-start iteration cutoff")
            weights = torch.load(args.warmstart_teacher, map_location=args.device, weights_only=True)
            teacher = HIMActorCritic(obs.shape[1], critic_obs.shape[1], width, actions,
                                     **himloco_policy_kwargs(defaults)).to(env.device).eval()
            teacher.load_state_dict(weights["model_state_dict"])
            teacher.requires_grad_(False)
            warm_optimizer = torch.optim.Adam(model.actor.parameters(), lr=1e-3)
            if checkpoint:
                warm_optimizer.load_state_dict(checkpoint["warm_optimizer"])
            else:
                model.critic.load_state_dict(teacher.critic.state_dict())
                with torch.no_grad():
                    model.log_std.copy_(teacher.std.detach().clamp_min(1e-6).log())

        noise_source = torch.Generator(device=args.device).manual_seed(args.seed + 1)

        def history_observation(observation, previous=None, reset_ids=None):
            frames = observation.reshape(args.num_envs, -1, width)
            clean = frames[:, :1].clone()
            count = max(frames.shape[1], args.history) if shim else frames.shape[1]
            if args.imu_noise:
                gyro = clean[:, :, 3:6]
                gyro.add_((torch.rand(gyro.shape, device=gyro.device, dtype=gyro.dtype, generator=noise_source) * 2 - 1) * args.imu_noise)
            if previous is None:
                return clean.expand(-1, count, -1).flatten(1).contiguous()
            older = previous.reshape(args.num_envs, count, width)[:, :-1]
            result = torch.cat((clean, older), dim=1)
            result[reset_ids] = clean[reset_ids].expand(-1, count, -1)
            return result.flatten(1)

        obs = history_observation(obs)
        graphs = None
        defer_sync = shim and getattr(args, "snn_defer_sync", False)
        if shim and getattr(args, "snn_cuda_graphs", False):
            from graduation.methods.s_him.graphs import TrainingGraphs

            graphs = TrainingGraphs(model, args.swap_weight)
        meter = None
        if args.energy:
            if shim:
                meter = SynapticMeter(model, shim_spike_inputs(model))
            elif args.method == "himloco":
                meter = SynapticMeter(model)
            elif rma:
                spike_layers = {name for name, submodule in model.named_modules()
                                if isinstance(submodule, nn.Linear) and ".snn." in name}
                meter = SynapticMeter(model, spike_layers)
            else:
                meter = SynapticMeter(model.actor)
        results = []
        args.out.mkdir(parents=True, exist_ok=True)
        if managed:
            from graduation.experiments.shim_runs import snapshot

            snapshot(args, env.core.cfg, defaults, "runtime")
        manifest = None
        if not args.eval:
            from graduation.rl.amp_manifest import save_manifest

            pool = ("explicit" if args.amp_motions else args.amp_motion_set) if amp_enabled else None
            if pool == "go2_omni_stairs_v1":
                masses = dict(flat=0., up=0., down=0.)
                for row, prob in zip(amp_dataset.clips, amp_dataset.weights):
                    group = ("up" if row["name"].startswith("go2_up_") else
                             "down" if row["name"].startswith("go2_down_") else "flat")
                    masses[group] += float(prob)
                if any(not math.isclose(masses[k], v) for k, v in (("flat", .5), ("up", .35), ("down", .15))):
                    raise ValueError("Unexpected Go2 AMP probability mass")
                print(f"[AMP] flat={masses['flat']:.0%} up={masses['up']:.0%} down={masses['down']:.0%}", flush=True)
            manifest = save_manifest(
                args.out, env.core.cfg.asset.name, args.task, pool, amp_dataset.clips if amp_enabled else [],
                args.checkpoint, (checkpoint or {}).get("amp_manifest"), method=args.method,
                preload_counts=amp_dataset.preload_counts.tolist() if amp_enabled else [],
                seed=args.seed, preset=getattr(args, "amp_motion_set", None), step_dt=float(env.step_dt), obs_mode=obs_mode,
                mirror=getattr(args, "amp_mirror_symmetry", False), reverse=getattr(args, "amp_bidirectional", False),
            )
        weights = args.out / "checkpoints" if managed else args.out
        exports = args.out / "exports" if managed else args.out

        def save_checkpoint(path, iteration):
            temp = path.with_suffix(".tmp")
            if himloco:
                state = {"method": "himloco", "model_state_dict": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "iteration": iteration,
                         "estimator_optimizer": model.estimator.optimizer.state_dict()}
            else:
                state = {"method": args.method, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "aux_optimizer": aux_optimizer.state_dict() if aux_optimizer else None,
                            "iteration": iteration,
                            "model_config": {key: getattr(args, key) for key in model_config_keys} if shim else {}}
            state["robot"] = env.core.cfg.asset.name
            state["amp_manifest"] = manifest
            if managed:
                state.update(task=args.task, amp_motion_set=args.amp_motion_set if amp_enabled else None,
                             run_id=args.out.name)
            if rma:
                state["rma_phase"] = args.rma_phase
            if shim or himloco:
                state["aux_budget"] = {"aux_max_grad_norm": args.aux_max_grad_norm}
            if shim:
                state["aux_budget"].update(
                    {k: getattr(args, k) for k in ("aux_samples", "aux_epochs", "aux_accumulation")}
                )
            state["joint_names"] = list(env.core.dof_names)
            if amp_enabled:
                state["amp"] = {
                    "discriminator": amp_disc.state_dict(),
                    "normalizer": amp_norm.state_dict(),
                    "optimizer": amp_optimizer.state_dict(),
                }
            if warm_optimizer is not None:
                state.update(warmstart_spec=warmstart_spec, warm_optimizer=warm_optimizer.state_dict())
            terrain_levels = getattr(getattr(env, "core", None), "terrain_levels", None)
            if args.terrain != "flat" and terrain_levels is not None:
                state["terrain_levels"] = terrain_levels.detach().cpu().clone()
            torch.save(state, temp)
            temp.replace(path)

        def update_amp(statistics, task_rewards, amp_styles):
            statistics["task_reward_mean"] = float(torch.stack(task_rewards).mean())
            statistics["amp_style_reward_per_sec"] = float(torch.stack(amp_styles).mean())
            statistics.update(amp_disc.update_from_batches(
                amp_replay.sample_minibatches(args.amp_discr_updates, args.amp_batch_size),
                amp_dataset.sample_minibatches(args.amp_discr_updates, args.amp_batch_size),
                amp_optimizer,
                normalizer=amp_norm,
            ))

        def action_kl_stats(after_act, before_act):
            sigma = model.log_std.clamp(-5, max_log_std).exp()
            kl = 0.5 * ((after_act - before_act) / sigma).square().sum(-1)
            return float(kl.mean()), float(torch.quantile(kl.float(), 0.95))

        def actor_population_stats(obs_batch):
            with torch.no_grad():
                features = model.actor_input(obs_batch)
                zero_obs = obs_batch.reshape(obs_batch.shape[0], -1, width).clone()
                zero_obs[..., 0] = 0.0
                pos_obs = zero_obs.clone()
                pos_obs[..., 0] = 0.6 * float(env.core.commands_scale[0])
                neg_obs = zero_obs.clone()
                neg_obs[..., 0] = -0.6 * float(env.core.commands_scale[0])
                act_zero = model(zero_obs.flatten(1))
                act_pos = model(pos_obs.flatten(1))
                act_neg = model(neg_obs.flatten(1))
                base_stats = {
                    "cmd_delta_0_to_pos06": float((act_pos - act_zero).abs().mean()),
                    "cmd_delta_0_to_neg06": float((act_neg - act_zero).abs().mean()),
                }
                if not hasattr(model.actor, "layers"):
                    act = model.actor(features)
                    base_stats["actor_action_std_mean"] = float(act.std(0).mean())
                    return base_stats
                act_base, rates, silent = model.actor.forward_with_stats(features, "fixed")
                base_stats.update({
                    "actor_layer_firing_rates": rates,
                    "actor_layer_silent_ratios": silent,
                    "actor_action_std_mean": float(act_base.std(0).mean()),
                })
                return base_stats

        episode_start_x = env.core.root_states[:, 0].clone()
        amp_obs = extract_him_amp_observations(env.core, obs_mode=obs_mode) if amp_enabled else None
        him_training = alg is not None
        log_training_details = args.paper_training or him_training or rma
        log_aligned_speeds = args.ppo_rollout_features or him_training
        buffer = feature_buffer = None
        for iteration in range(1 if args.eval else args.iterations):
            started = monotonic()
            lengths = []
            rollouts = env.episode_length_buf
            him_rewards, him_dones = [], []
            warm = completed + iteration < args.warmstart_iterations
            due = iteration == 0 or (completed + iteration + 1) % args.diagnostics_interval == 0
            teacher_actions = []
            aligned_speeds = []
            tracking_errors = []
            forward_offsets = []
            task_rewards = []
            amp_styles = []
            reward_term_totals = {}
            reward_term_steps = 0
            has_episode_sums = hasattr(env.core, "episode_sums")
            log_reward_terms = has_episode_sums and (him_training or (args.paper_training and due))
            applied = 0
            impulse_velocity = None
            perturbation_enabled = args.rma_phase == "adaptation" or args.eval
            scale = torch.zeros(actions, device=args.device) if args.method == "himloco" else model.log_std
            completed_episodes = 0
            successes = 0
            episode_success = torch.zeros(args.num_envs, device=args.device, dtype=torch.bool)
            with torch.no_grad():
                for tick in range(args.steps):
                    applying = tick == args.impulse_step and args.impulse != 0
                    if applying:
                        lateral_before = env.core.base_lin_vel[:, 1].clone()
                        env.pending_force[:, env.core.base_body_id, 1] += args.impulse / env.cfg.sim.dt
                        applied += 1
                    location = env.core.root_states[:, :2].clone()
                    command = env.core.commands[:, :2].clone()
                    if him_training:
                        if args.max_action_std is not None:
                            model.std.clamp_(max=args.max_action_std)
                        action = alg.act(obs, critic_obs)
                    else:
                        current_value = value(obs, critic_obs).reshape(-1)
                        with meter if meter else nullcontext():
                            if args.ppo_rollout_features and not warm:
                                if graphs is not None:
                                    features, action_mean = graphs.rollout(obs)
                                else:
                                    features = model.actor_input(obs)
                                    action_mean = model.actor(features)
                                feature_buffer = store_rollout_step(feature_buffer, (features,), tick, args.steps)
                            else:
                                action_mean = mean(obs, None if perturbation_enabled else critic_obs)
                        action_sigma = scale.clamp(-5, max_log_std).exp().expand_as(action_mean)
                        batch_checks = defer_sync and not warm
                        distribution = Normal(action_mean, action_sigma, validate_args=False if batch_checks else None)
                        action = distribution.mean if perturbation_enabled else distribution.sample()
                        if batch_checks:
                            # [教学] 合并三项合法性检查，异常动作仍在发送给环境之前拒绝。
                            valid = (Normal.arg_constraints["loc"].check(action_mean).all()
                                     & Normal.arg_constraints["scale"].check(action_sigma).all()
                                     & Normal.support.check(action).all())
                            if not valid:
                                raise ValueError("Invalid rollout distribution or action")
                        if warm:
                            target_action = teacher.act_inference(obs)
                            teacher_actions.append(target_action)
                            teacher_fraction = max(.25, 1. - (completed + iteration) / max(1, args.warmstart_iterations - 1))
                            use_teacher = torch.rand((args.num_envs, 1), device=env.device) < teacher_fraction
                            action = torch.where(use_teacher, target_action, action_mean)
                    if log_training_details:
                        step_lengths = rollouts + 1
                    if log_reward_terms:
                        prev_sums = {k: v.clone() for k, v in env.core.episode_sums.items()}
                    nxt, successor, reward, done, extras, ids, terminal = adapter.step(action)
                    if log_reward_terms:
                        keep = ~done
                        if defer_sync:
                            # [教学] 每步只生成一次有效下标。保持筛选顺序和逐步求和的舍入点。
                            good = keep.nonzero(as_tuple=True)[0]
                            reward_term_steps += len(good)
                            for k, v in env.core.episode_sums.items():
                                reward_term_totals.setdefault(k, []).append((v[good] - prev_sums[k][good]).sum())
                        elif keep.any():
                            reward_term_steps += int(keep.sum())
                            for k, v in env.core.episode_sums.items():
                                reward_term_totals[k] = reward_term_totals.get(k, 0.0) + float((v[keep] - prev_sums[k][keep]).sum())
                    if amp_enabled:
                        task_rewards.append(reward.clone())
                        next_amp = extract_him_amp_observations(env.core, obs_mode=obs_mode)
                        after_amp = next_amp.clone()
                        if len(ids):
                            after_amp[ids] = env.core._amp_terminal_obs
                        amp_replay.insert(amp_obs, after_amp)
                        reward, style_per_sec, _ = amp_disc.predict_reward(
                            amp_obs, after_amp, reward, normalizer=amp_norm
                        )
                        amp_styles.append(style_per_sec)
                        amp_obs = next_amp
                    if log_training_details:
                        lengths.append(step_lengths[ids])
                    if applying:
                        impulse_velocity = float((env.core.base_lin_vel[:, 1] - lateral_before).mean())
                    nxt = history_observation(nxt, obs, ids)
                    terminal_batch = successor.clone()
                    terminal_batch[ids] = terminal
                    if him_training:
                        alg.process_env_step(reward, done, extras, terminal_batch)
                        him_rewards.append(reward.clone())
                        him_dones.append(done.clone())
                    else:
                        next_value = value(nxt, successor).reshape(-1)
                        next_value[done] = 0
                        timeout = extras["time_outs"][ids]
                        if (not defer_sync or len(ids)) and timeout.any():
                            next_value[ids[timeout]] = value(terminal[timeout, :width] if rma else nxt[ids[timeout]],
                                                            terminal[timeout]).reshape(-1)
                        buffer = store_rollout_step(buffer, (
                            obs, critic_obs, action, distribution.log_prob(action).sum(-1), current_value,
                            reward, next_value, done, terminal_batch, action_mean, action_sigma
                        ), tick, args.steps)
                    if args.success_distance_m is not None:
                        progress = env.core.root_states[:, 0] - episode_start_x
                        goal = (progress >= args.success_distance_m) & ~done
                        episode_success |= goal
                        completed_episodes += int(done.sum())
                        successes += int(episode_success[done].sum())
                        episode_success[done] = False
                        episode_start_x[done] = env.core.root_states[done, 0]
                    velocity = env.core.base_lin_vel[:, :2]
                    tracking_errors.append((command - velocity).square().sum(-1))
                    if log_aligned_speeds:
                        projection = (command * velocity).sum(-1) / command.norm(dim=-1).clamp_min(.1)
                        aligned_speeds.append(torch.where(done, 0., projection))
                    displacement = env.core.root_states[:, :2] - location
                    forward_offsets.append(torch.where(done, 0, displacement[:, 0]))
                    obs, critic_obs = nxt, successor
            if him_training:
                reward, done = torch.stack(him_rewards), torch.stack(him_dones)
            else:
                histories, privileged, sampled, old_logp, old_value, reward, next_value, done, successor, old_mu, old_sigma = buffer
            flatten = lambda data: data.flatten(0, 1)
            statistics = {"iteration": completed + iteration + 1, "mean_reward": float(reward.mean()),
                          "resets": int(done.sum()), "tracking_rmse_mps": float(torch.stack(tracking_errors).mean().sqrt()),
                          "mean_forward_displacement_m": float(torch.stack(forward_offsets).sum(0).mean()),
                          "impulses_per_env": applied}
            if hasattr(env.core, "command_ranges"):
                rx = env.core.command_ranges["lin_vel_x"]
                ry = env.core.command_ranges["lin_vel_y"]
                statistics["command_range_x"] = [float(rx[0]), float(rx[1])]
                statistics["command_range_y"] = [float(ry[0]), float(ry[1])]
            if reward_term_steps > 0:
                denom = reward_term_steps * env.step_dt
                if defer_sync:
                    # [教学] 每个奖励分项仍按原先的时间顺序用 Python 双精度相加。
                    values = torch.stack([torch.stack(v) for v in reward_term_totals.values()]).tolist()
                    reward_term_totals = {k: sum(row) for k, row in zip(reward_term_totals, values)}
                statistics["reward_per_second"] = {k: v / denom for k, v in reward_term_totals.items()}
            if impulse_velocity is not None:
                statistics["mean_lateral_velocity_change_mps"] = impulse_velocity
            if args.success_distance_m is not None:
                ongoing_successes = int(episode_success.sum())
                finished = completed_episodes + ongoing_successes
                success_count = successes + ongoing_successes
                statistics.update(successes=success_count, finished_episodes=finished,
                                  terminated_episodes=completed_episodes,
                                  censored_episodes=args.num_envs - ongoing_successes,
                                  success_rate=success_count / finished if finished else None)
            if log_aligned_speeds:
                statistics["command_aligned_velocity_mps"] = float(torch.stack(aligned_speeds).mean())
            if him_training:
                with torch.no_grad():
                    alg.compute_returns(critic_obs)
                value_loss, surrogate_loss, estimation_loss, swap_loss = alg.update()
                # [教学] 上游整除分批，舍去不足一组的尾部。与辅助优化器的真实步数交叉核对。
                total = alg.storage.num_envs * alg.storage.num_transitions_per_env
                unique = total // alg.num_mini_batches * alg.num_mini_batches
                statistics.update(aux_unique_samples=unique, aux_sample_fraction=unique / total,
                                  aux_sample_visits=unique * alg.num_learning_epochs,
                                  aux_optimizer_steps=alg.num_mini_batches * alg.num_learning_epochs,
                                  aux_learning_rate=model.estimator.optimizer.param_groups[0]["lr"])
                max_lr = args.max_lr
                if alg.learning_rate > max_lr:
                    alg.learning_rate = max_lr
                    for group in optimizer.param_groups:
                        group["lr"] = max_lr
                if args.max_action_std is not None:
                    with torch.no_grad():
                        model.std.clamp_(max=args.max_action_std)
                statistics.update(value_loss=value_loss, surrogate_loss=surrogate_loss,
                                  velocity_loss=estimation_loss, swap_loss=swap_loss,
                                  auxiliary_loss=estimation_loss + swap_loss,
                                  ppo_loss=surrogate_loss + alg.value_loss_coef * value_loss,
                                  learning_rate=alg.learning_rate)
                if amp_enabled:
                    update_amp(statistics, task_rewards, amp_styles)
            elif not args.eval:
                probe_obs = probe_succ = probe_before = None
                if shim and args.paper_training and due:
                    flat_h = flatten(histories)
                    flat_s = flatten(successor)
                    stride = max(1, len(flat_h) // 2048)
                    probe_obs = flat_h[::stride][:2048]
                    probe_succ = flat_s[::stride][:2048]
                    with torch.no_grad():
                        probe_before = model(probe_obs)
                if aux_optimizer and args.rma_phase != "policy":
                    if shim:
                        statistics["aux_learning_rate"] = aux_optimizer.param_groups[0]["lr"]
                        statistics.update(update_shim_estimator(
                            model, aux_optimizer, aux_params, flatten(histories), flatten(successor),
                            samples=args.aux_samples, epochs=args.aux_epochs, accumulation=args.aux_accumulation,
                            microbatch=2048 if args.paper_training else 512, swap_weight=args.swap_weight,
                            estimator_stats="batch" if args.freeze_aux_estimator_stats else "adapt", diagnostics=due,
                            graphs=graphs, aux_max_grad_norm=args.aux_max_grad_norm,
                        ))
                    else:
                        indices = torch.randperm(histories.shape[0] * histories.shape[1], device=args.device)
                        for batch in indices.split(512):
                            auxiliary = model.adaptation_loss(flatten(histories)[batch], flatten(privileged)[batch])
                            aux_optimizer.zero_grad(set_to_none=True)
                            auxiliary.backward()
                            nn.utils.clip_grad_norm_(aux_params, 1.0, error_if_nonfinite=True)
                            aux_optimizer.step()
                        statistics["auxiliary_loss"] = float(auxiliary.detach())
                    if probe_obs is not None:
                        with torch.no_grad():
                            aux_kl_m, aux_kl_p95 = action_kl_stats(model(probe_obs), probe_before)
                            spd, _ = model.estimate_history(probe_obs, "fixed")
                            gt_vel = probe_succ[:, width:width + 3] / 2.0
                            statistics.update(
                                aux_update_kl_mean=aux_kl_m,
                                aux_update_kl_p95=aux_kl_p95,
                                speed_rmse_mps=float(F.mse_loss(spd / 2.0, gt_vel).sqrt()),
                                zero_speed_rmse_mps=float(gt_vel.square().mean().sqrt()),
                            )
                # Historical behavior log-probabilities remain fixed while the updated estimator is frozen.
                if warm:
                    policy_obs = flatten(histories)
                    labels = flatten(torch.stack(teacher_actions))
                    selected = torch.randperm(len(labels), device=env.device)[:32768]
                    total = torch.zeros((), device=env.device)
                    for batch in selected.split(2048):
                        predicted = model(policy_obs[batch])
                        loss = F.mse_loss(predicted, labels[batch])
                        warm_optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 1., error_if_nonfinite=True)
                        warm_optimizer.step()
                        total += loss.detach() * len(batch)
                    targets, _ = returns(reward, old_value, next_value, done, ppo_cfg["gamma"], ppo_cfg["lam"])
                    critic_inputs, targets = flatten(privileged), flatten(targets)
                    critic_total = torch.zeros((), device=env.device)
                    for batch in selected[:8192].split(2048):
                        critic_error = F.mse_loss(model.critic(critic_inputs[batch]).flatten(), targets[batch])
                        optimizer.zero_grad(set_to_none=True)
                        critic_error.backward()
                        nn.utils.clip_grad_norm_(model.critic.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        critic_total += critic_error.detach() * len(batch)
                    statistics.update(phase="teacher_warmstart", teacher_action_fraction=teacher_fraction,
                                      imitation_mse=float(total / len(selected)),
                                      warmstart_value_mse=float(critic_total / min(len(selected), 8192)))
                elif args.rma_phase != "adaptation":
                    target, advantage = returns(reward, old_value, next_value, done, ppo_cfg["gamma"], ppo_cfg["lam"])
                    policy_obs = flatten(histories)
                    policy_mean = mean
                    if args.paper_training:
                        with torch.no_grad():
                            if args.ppo_rollout_features:
                                original = flatten(feature_buffer[0])
                                if due:
                                    stride = max(1, len(original) // 2048)
                                    behavior = model.actor(original[::stride])
                                    updated = model.actor(model.actor_input(policy_obs[::stride]))
                                    kl = ((updated - behavior) / model.log_std.clamp(-5, max_log_std).exp()).square()
                                    statistics["estimator_update_policy_kl"] = float(.5 * kl.sum(-1).mean())
                                policy_obs = original
                            else:
                                policy_obs = torch.cat([model.actor_input(chunk) for chunk in policy_obs.split(4096)])
                        actor = graphs.actor if graphs is not None else model.actor
                        policy_mean = lambda features, _: actor(features)
                    ppo_loss, ppo_metrics = ppo_update(
                        policy_mean, value, model.log_std, optimizer,
                        (policy_obs, *map(flatten, (privileged, sampled, old_logp, old_value, target, advantage))),
                        epochs=epochs, minibatches=ppo_cfg["num_mini_batches"],
                        microbatch=4096 if args.paper_training or rma else None,
                        clip_param=ppo_cfg["clip_param"], value_loss_coef=ppo_cfg["value_loss_coef"],
                        use_clipped_value_loss=ppo_cfg["use_clipped_value_loss"],
                        old_mu=flatten(old_mu), old_sigma=flatten(old_sigma),
                        desired_kl=args.desired_kl if args.lr_schedule == "adaptive" else None,
                        lr_min=args.lr_min,
                        lr_max=args.max_lr,
                        max_grad_norm=args.max_grad_norm,
                        separate_grad_clip=args.separate_grad_clip,
                        actor_params=list(model.actor.parameters()) if shim else None,
                        critic_params=list((model.upstream.critic if rma else model.critic).parameters()),
                        std_params=[model.log_std] if shim else None,
                        return_metrics=True,
                        entropy_coef=args.entropy_coef,
                        max_log_std=max_log_std,
                        defer_metrics=defer_sync,
                    )
                    statistics["ppo_loss"] = ppo_loss
                    statistics.update(ppo_metrics)
                    if amp_enabled:
                        update_amp(statistics, task_rewards, amp_styles)
                if teacher is not None and not warm:
                    statistics["phase"] = "paper_ppo"
                if shim:
                    with torch.no_grad():
                        size = 2048 if args.paper_training else 1024
                        if args.balanced_calibration:
                            steps_n, envs_n = histories.shape[:2]
                            env_perm = torch.randperm(envs_n, device=args.device)
                            env_idx = env_perm.repeat((size + envs_n - 1) // envs_n)[:size]
                            tick_idx = torch.randint(steps_n, (size,), device=args.device)
                            sample = histories[tick_idx, env_idx]
                        else:
                            sample = flatten(histories)[::max(1, histories.shape[0] * histories.shape[1] // size)][:size]
                        if probe_obs is not None:
                            pre_adapt = model(probe_obs)
                        model(sample, "adapt")
                        if probe_obs is not None:
                            adapt_kl_m, adapt_kl_p95 = action_kl_stats(model(probe_obs), pre_adapt)
                            statistics.update(adapt_kl_mean=adapt_kl_m, adapt_kl_p95=adapt_kl_p95)
                    if args.calibration_interval > 0:
                        is_commit_step = (completed + iteration + 1) % args.calibration_interval == 0
                        if is_commit_step and probe_obs is not None:
                            with torch.no_grad():
                                pre_commit = model(probe_obs)
                        model.calibrate(sample, commit=is_commit_step)
                        if is_commit_step and probe_obs is not None:
                            with torch.no_grad():
                                commit_kl_m, commit_kl_p95 = action_kl_stats(model(probe_obs), pre_commit)
                                statistics.update(commit_kl_mean=commit_kl_m, commit_kl_p95=commit_kl_p95)
                    if probe_obs is not None:
                        statistics.update(actor_population_stats(probe_obs))
            if log_training_details:
                finished_lengths = torch.cat(lengths)
                action_std = model.std.detach() if him_training else model.log_std.detach().exp()
                statistics.update(iteration_seconds=monotonic() - started, samples_per_iteration=args.num_envs * args.steps,
                                  episode_length_steps=float(finished_lengths.float().mean()) if len(finished_lengths) else None,
                                  action_std=float(action_std.mean()),
                                  terrain_level=float(env.core.terrain_levels.float().mean()) if args.terrain != "flat" else None)
            if shim and due and (args.grsn_diagnostics or args.grsn_threshold != 1.0 or args.grsn_bias is not None):
                statistics["grsn_layers"] = model.estimator_diagnostics(flatten(histories)[:1024])
            if managed:
                with (args.out / "logs/metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(statistics) + "\n")
            results.append(statistics)
            print(statistics, flush=True)
            if not args.eval and args.checkpoint_interval and statistics["iteration"] % args.checkpoint_interval == 0:
                save_checkpoint(weights / f'model_{statistics["iteration"]:06d}.pt', statistics["iteration"])
        if not args.eval:
            save_checkpoint(weights / "model.pt", completed + args.iterations)
        with torch.no_grad():
            if shim:
                from graduation.methods.s_him.export import check_and_export

                if getattr(args, "snn_fusion", "off") != "off":
                    configure_fusion(model, "off")
                statistics.update(check_and_export(model, obs, None if args.eval else exports / "policy.pt"))
            final_action = mean(obs)
            if not torch.isfinite(final_action).all():
                raise RuntimeError("Nonfinite deployment action")
        report = {"status": "passed", "method": args.method, "mode": "eval" if args.eval else "train",
                  "action_shape": list(final_action.shape), "dt": env.step_dt,
                  "arguments": {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()},
                  "results": results}
        if meter:
            report["energy"] = meter.report(args.steps * args.num_envs, 1 / env.step_dt)
        (args.out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()
