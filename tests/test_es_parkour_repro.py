"""CPU regression tests for paper-faithful ES-Parkour reproduction modules, presets, and CLI."""

import copy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from graduation.evaluation.energy import SynapticMeter
from graduation.methods.es_parkour.presets import get_parkour_preset, list_parkour_presets
from graduation.methods.es_parkour.student import ESStudent, es_spike_inputs
from graduation.methods.es_parkour.teacher import Teacher
from graduation.paths import ROOT
from scripts.bench_parkour import parse_args as parse_parkour


class ESParkourReproTest(unittest.TestCase):
    def test_static_stem_and_actor_projection_preserve_exact_outputs_gradients_and_quarter_ops(self):
        torch.manual_seed(11)
        base_model = ESStudent(
            44, 12, base=4, latent=16, ticks=4, normalization="tdbn", threshold=0.5,
            residual="sew-or", actor_widths=(32, 16, 8), static_stem=False, static_actor_first=False,
        )
        opt_model = copy.deepcopy(base_model)
        opt_model.static_stem = True
        opt_model.static_actor_first = True

        events = torch.randint(0, 2, (3, 2, 32, 32)).float()
        proprio = torch.randn(3, 44, requires_grad=True)
        memory = torch.randn(3, 16, requires_grad=True)

        results = []
        for model in (base_model, opt_model):
            p_leaf = proprio.detach().clone().requires_grad_()
            m_leaf = memory.detach().clone().requires_grad_()
            with SynapticMeter(model, es_spike_inputs(model), event_inputs={"stem"}) as meter:
                h = model.observe(events, p_leaf, m_leaf)
                act, yaw = model(p_leaf, h)
                (act.square().sum() + yaw.square().sum()).backward()
            rep = meter.report(len(events), 50)
            results.append((act.detach(), yaw.detach(), p_leaf.grad, m_leaf.grad,
                            model.stem.weight.grad, model.actor[0].weight.grad, rep))

        naive, fast = results
        torch.testing.assert_close(naive[0], fast[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(naive[1], fast[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(naive[2], fast[2], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(naive[3], fast[3], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(naive[4], fast[4], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(naive[5], fast[5], rtol=1e-5, atol=1e-5)
        self.assertEqual(naive[6]["layers"]["stem"]["event_dense_mac"], fast[6]["layers"]["stem"]["event_dense_mac"] * 4)
        self.assertEqual(naive[6]["layers"]["actor.0"]["mac"], fast[6]["layers"]["actor.0"]["mac"] * 4)

    def test_sew_or_keeps_all_deep_blocks_strictly_binary_for_pure_ac_metering(self):
        torch.manual_seed(19)
        model = ESStudent(
            44, 12, base=4, latent=16, ticks=4, normalization="tdbn", threshold=0.5, residual="sew-or"
        ).eval()
        spike_layers = es_spike_inputs(model)
        for idx in range(8):
            self.assertIn(f"blocks.{idx}.first", spike_layers)
            self.assertIn(f"blocks.{idx}.second", spike_layers)
        event = torch.randint(0, 2, (2, 2, 64, 64)).float()
        prop = torch.randn(2, 44)
        mem = torch.zeros(2, 16)
        with torch.no_grad(), SynapticMeter(model, spike_layers, event_inputs={"stem"}) as meter:
            mem = model.observe(event, prop, mem)
            act, yaw = model(prop, mem)
        rep = meter.report(2, 50)
        self.assertEqual(act.shape, (2, 12))
        self.assertEqual(yaw.shape, (2, 1))
        self.assertEqual(rep["layers"]["blocks.1.first"]["mac"], 0)
        self.assertGreater(rep["layers"]["blocks.1.first"]["ac"], 0)

    def test_paper_table_iii_parameter_counts_and_teacher_variants(self):
        student = ESStudent(44, 12, base=64, latent=128, ticks=4, normalization="tdbn", threshold=0.5, residual="sew-or")
        vision_params = sum(p.numel() for p in student.stem.parameters()) + sum(p.numel() for p in student.blocks.parameters())
        actor_params = sum(p.numel() for p in student.actor.parameters())
        # ES-Parkour Table III: ResNet-18 ~ 11.19M, 3-layer MLP ~ 0.26M
        self.assertAlmostEqual(vision_params / 1e6, 11.18, delta=0.05)
        self.assertAlmostEqual(actor_params / 1e6, 0.25, delta=0.03)

        legacy_teacher = Teacher(44, 187, 12)
        paper_teacher = Teacher(
            44, 187, 12, priv_extra_dim=38, scan_widths=(128, 64, 32),
            priv_widths=(64, 20), actor_widths=(512, 256, 128), scan_out_tanh=True,
        )
        prop = torch.randn(4, 44)
        self.assertEqual(legacy_teacher.mean(prop, torch.randn(4, 188)).shape, (4, 12))
        priv_full = torch.randn(4, 38 + 187 + 1)
        self.assertEqual(paper_teacher.mean(prop, priv_full).shape, (4, 12))
        self.assertEqual(paper_teacher.value(prop, priv_full).shape, (4, 1))
        self.assertEqual(paper_teacher.scan_features(priv_full).shape, (4, 32))

    def test_presets_cli_precedence_and_launcher_dry_run(self):
        self.assertTrue({"P1", "P2", "P0", "T_soft", "T_strict", "P3_native"}.issubset(list_parkour_presets()))
        with patch.dict(sys.modules, {"isaaclab.app": SimpleNamespace(AppLauncher=Mock())}):
            p1 = parse_parkour(["--preset", "P1", "--teacher", "wmp.pt", "--out", "runs/p1", "--num-envs", "64"])
            self.assertEqual(
                (p1.mode, p1.terrain, p1.num_envs, p1.base_channels, p1.student_residual, p1.flow_mode, p1.bptt_steps),
                ("distill", "mixed", 64, 64, "sew-add", "analytical", 15),
            )
            t_soft = parse_parkour(["--preset", "T_soft", "--out", "runs/t_soft"])
            self.assertEqual(
                (t_soft.mode, t_soft.terrain, t_soft.reward_profile, t_soft.minimal_camera, t_soft.paper_teacher),
                ("teacher", "parkour", "soft", True, True),
            )
        proc = subprocess.run(
            ["bash", str(ROOT / "scripts/run_es_parkour_exp.sh"), "smoke-P2", "--teacher", "dummy.pt", "--dry-run"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("--preset P2", proc.stdout)
        self.assertIn("scripts/bench_parkour.py", proc.stdout)


if __name__ == "__main__":
    unittest.main()
