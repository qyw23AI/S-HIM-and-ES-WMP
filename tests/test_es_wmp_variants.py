"""Unit tests for ES-WMP short-run architectures, CaRe-BN fusion, energy metering, and CLI presets."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from graduation.evaluation.energy import SynapticMeter
from graduation.methods.es_wmp import EventSpikingWMP, get_preset, list_presets
from graduation.paths import ROOT, WMP
from scripts.train_event_wmp import parse_args


class ESWMPVariantsTest(unittest.TestCase):
    def setUp(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def _build_from_preset(self, name, **overrides):
        p = get_preset(name)
        p.update(overrides)
        if p["arch"] == "legacy" and not p["dual_rate"]:
            return EventSpikingWMP(
                proprio_dim=45,
                latent_dim=512,
                actions=12,
                memory_width=p["memory_width"],
                channels=tuple(p["channels"]),
                normalization=p["normalization"],
                memory=p["memory"],
            )
        return EventSpikingWMP(
            proprio_dim=45,
            latent_dim=512,
            actions=12,
            memory_width=p["memory_width"],
            channels=tuple(p["channels"]),
            normalization=p["normalization"],
            memory=p["memory"],
            grsn_threshold=p["grsn_threshold"],
            arch=p["arch"],
            vision_ticks=p["vision_ticks"],
            vision_threshold=p["vision_threshold"],
            vision_surrogate=p["vision_surrogate"],
            spatial_grid=p["spatial_grid"],
            dual_rate=p["dual_rate"],
            wm_latent_dim=p["wm_latent_dim"],
            prop_latent_dim=p["prop_latent_dim"],
            prop_memory=p["prop_memory"],
            prop_memory_width=p["prop_memory_width"],
            actor_input_mode=p["actor_input_mode"],
            actor_widths=tuple(p["actor_widths"]),
            actor_population=p["actor_population"],
            actor_ticks=p["actor_ticks"],
            actor_norm=p["actor_norm"],
            actor_readout_mode=p["actor_readout_mode"],
            actor_surrogate=p["actor_surrogate"],
            actor_threshold=p["actor_threshold"],
            aux_deter_head=p["deter_aux_weight"] > 0,
            aux_yaw_head=p["yaw_weight"] > 0,
            event_gated_vision=bool(p.get("event_gated_vision", False)),
        )

    def test_all_presets_forward_backward_fuse_and_meter_strictly_binary(self):
        for name in list_presets():
            with self.subTest(preset=name):
                torch.manual_seed(11)
                model = self._build_from_preset(name, actor_norm="care" if name == "E1" else get_preset(name)["actor_norm"])
                batch = 4
                state, visual = model.initial(batch)
                events = (torch.rand(batch, 2, 64, 64) > 0.92).float()
                prop = torch.randn(batch, 45, requires_grad=True)

                # Adapt + calibrate so CaRe-BN running mean/variance are non-trivial before fusion check
                vis_adapt = model.encode(events, "adapt")
                act_train, state_next, aux = model.forward_train(
                    prop, vis_adapt, state, statistics="adapt", update_wm=True, record_stats=True
                )
                loss = act_train.square().mean()
                if aux["wm_latent"] is not None:
                    loss = loss + aux["wm_latent"].square().mean()
                if aux["prop_latent"] is not None:
                    loss = loss + aux["prop_latent"].square().mean()
                if aux["deter"] is not None:
                    loss = loss + aux["deter"].square().mean()
                if aux["yaw"] is not None:
                    loss = loss + aux["yaw"].square().mean()
                loss.backward()
                self.assertIsNotNone(prop.grad)
                self.assertGreater(float(model.convs[0].weight.grad.abs().sum()), 0.0)

                with torch.no_grad():
                    vis_cal = model.encode(events, "calibrate")
                    model(prop.detach(), vis_cal, state_next.detach(), "calibrate", update_wm=True)
                    model.commit_norms()

                model.eval()
                # Exercise fused() outside torch.no_grad() to match post-training export path
                fused = model.fused()
                with torch.no_grad():
                    vis_reg = model.encode(events)
                    vis_fus = fused.encode(events)
                    torch.testing.assert_close(vis_reg, vis_fus, rtol=1e-5, atol=1e-5)

                    out_reg = model(prop.detach(), vis_reg, state_next.detach(), update_wm=True)
                    out_fus = fused(prop.detach(), vis_fus, state_next.detach(), update_wm=True)
                    for a, b in zip(out_reg, out_fus):
                        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

                    if model.dual_rate:
                        fast_reg = model.step_fast(prop.detach(), vis_reg, out_reg[2])
                        fast_fus = fused.step_fast(prop.detach(), vis_fus, out_fus[2])
                        for a, b in zip(fast_reg, fast_fus):
                            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

                    # Verify SynapticMeter binary spike contract and 10Hz/50Hz call counts over 10 steps
                    m_state, m_vis = fused.initial(batch)
                    with SynapticMeter(fused, fused.spike_layers(), event_inputs={"convs.0"}) as meter:
                        for step in range(10):
                            due = (step % 5 == 0)
                            if due:
                                m_vis = fused.encode(events)
                            _, _, m_state = fused(
                                prop.detach(), m_vis, m_state, update_wm=(due if fused.dual_rate else True)
                            )
                    energy = meter.report(batch * 10, 50)
                    self.assertEqual(energy["layers"]["convs.0"]["calls"], 2)
                    if fused.dual_rate:
                        self.assertEqual(energy["layers"]["vis_proj"]["calls"], 2)
                        self.assertEqual(energy["layers"]["wm_head"]["calls"], 2)
                        if fused.prop_memory is not None:
                            self.assertEqual(energy["layers"]["prop_head"]["calls"], 10)
                    self.assertGreater(energy["conservative_first_layer_mac"]["energy_pj_per_decision"], 0.0)
                    self.assertGreater(energy["strict_event_ac"]["energy_pj_per_decision"], 0.0)
                    if fused.event_gated_vision:
                        zero_vis = fused.encode(torch.zeros_like(events))
                        self.assertEqual(float(zero_vis.abs().sum()), 0.0)

    def test_cli_preset_and_explicit_override_precedence(self):
        with patch.dict(sys.modules, {"isaaclab.app": SimpleNamespace(AppLauncher=Mock())}):
            args_default = parse_args(["--teacher", "t.pt", "--out", "o"])
            self.assertEqual((args_default.arch, args_default.dual_rate, args_default.num_envs), ("legacy", False, 8))

            args_e1 = parse_args(["--preset", "E1", "--teacher", "t.pt", "--out", "o"])
            self.assertEqual(
                (args_e1.arch, args_e1.dual_rate, args_e1.actor_readout_mode, args_e1.num_envs, args_e1.iterations),
                ("spatial", True, "nlif", 128, 400),
            )

            args_override = parse_args([
                "--preset", "E2", "--teacher", "t.pt", "--out", "o",
                "--num-envs", "32", "--flow-mode", "random",
            ])
            self.assertEqual((args_override.arch, args_override.actor_readout_mode, args_override.num_envs, args_override.flow_mode),
                             ("sew", "spike", 32, "random"))

    def test_lightweight_frozen_wmp_round_trip_if_checkpoint_present(self):
        ckpt = ROOT / "artifacts/teachers/wmp-a1-15000.pt"
        if not ckpt.is_file():
            self.skipTest("Local wmp-a1-15000.pt checkpoint not present")
        saved_modules = {
            k: v for k, v in sys.modules.items()
            if k == "rsl_rl" or k.startswith("rsl_rl.") or k == "dreamer" or k.startswith("dreamer.")
        }
        for k in list(saved_modules):
            sys.modules.pop(k, None)
        try:
            with patch.object(sys, "path", [str(WMP), str(WMP / "isaaclab_migration"), *sys.path]):
                from graduation.methods.wmp.teacher import FrozenWMP

                fake_env = SimpleNamespace(
                    device=torch.device("cpu"),
                    num_envs=2,
                    core=SimpleNamespace(depth_buffer=torch.zeros(2, 2, 64, 64)),
                )
                fake_adapter = SimpleNamespace(
                    num_obs=285,
                    num_privileged_obs=285,
                    num_actions=12,
                    height_dim=187,
                    privileged_dim=53,
                    cfg=SimpleNamespace(
                        depth=SimpleNamespace(update_interval=5, resized=(64, 64), use_camera=True),
                    ),
                )
                teacher = FrozenWMP(ckpt, fake_env, fake_adapter, ROOT / "runs/tmp", lightweight=True)
                self.assertTrue(teacher.checkpoint_verified)
                self.assertEqual((teacher.latent_size, teacher.wm_latent_size, teacher.prop_latent_size), (512, 32, 35))
                obs = torch.zeros(2, 285)
                targets = teacher.act_with_targets(obs, 0)
                self.assertEqual(tuple(targets["action"].shape), (2, 12))
                self.assertEqual(tuple(targets["deter"].shape), (2, 512))
                self.assertEqual(tuple(targets["wm_latent"].shape), (2, 32))
                self.assertEqual(tuple(targets["prop_latent"].shape), (2, 35))
                self.assertEqual(tuple(targets["lin_vel"].shape), (2, 3))
        finally:
            for k in [k for k in sys.modules if k == "rsl_rl" or k.startswith("rsl_rl.") or k == "dreamer" or k.startswith("dreamer.")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved_modules)


if __name__ == "__main__":
    unittest.main()
