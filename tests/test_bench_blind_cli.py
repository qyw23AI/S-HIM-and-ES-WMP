import io
import sys
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock, patch

from graduation.legacy import load_config
from scripts.bench_blind import parse_args


class BenchBlindCLITest(unittest.TestCase):
    def parse(self, *extra_args):
        app = SimpleNamespace(AppLauncher=Mock())
        with patch.dict(sys.modules, {"isaaclab.app": app}):
            return parse_args(["--out", "unused.json", *extra_args])

    def parse_max_lr(self, value, *extra_args):
        return self.parse("s-him", "--max-lr", value, *extra_args)

    def test_opt_in_fusion_is_training_only(self):
        task = ("--task", "s_him_go2_b0_reflex_climb")
        default = self.parse(*task)
        self.assertEqual(default.snn_fusion, "off")
        self.assertFalse(default.snn_temporal or default.snn_cuda_graphs or default.snn_defer_sync)
        enabled = self.parse(*task, "--snn-fusion", "both", "--snn-temporal", "--snn-cuda-graphs", "--snn-defer-sync")
        self.assertTrue(enabled.snn_temporal and enabled.snn_cuda_graphs and enabled.snn_defer_sync)
        self.assertIsNone(enabled.aux_samples)
        for option in (("--snn-temporal",), ("--snn-cuda-graphs", "--no-freeze-aux-estimator-stats")):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.parse(*task, *option)
        for mode in ("lif", "grsn", "both"):
            args = self.parse(*task, "--snn-fusion", mode)
            self.assertEqual(args.snn_fusion, mode)
            self.assertIsNone(args.aux_samples)
        for command in (("fully-snn",), (*task, "--eval", "--checkpoint", "example.pt")):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.parse(*command, "--snn-fusion", "both")

    def test_estimator_budget(self):
        task = ("--task", "s_him_go2_b0_reflex_climb")
        self.assertIsNone(self.parse(*task).aux_samples)
        args = self.parse(*task, "--aux-samples", "0", "--aux-epochs", "5", "--aux-accumulation", "50")
        self.assertEqual((args.aux_samples, args.aux_epochs, args.aux_accumulation), (0, 5, 50))
        for option, bad in (("--aux-epochs", "0"), ("--aux-samples", "-1"), ("--aux-accumulation", "-1")):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.parse(*task, option, bad)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.parse("fully-snn", "--aux-samples", "0")

    def test_auxiliary_clip_is_independent_and_restored(self):
        from graduation.experiments.blind import resolve_shim_budget

        task = ("--task", "s_him_go2_b0_reflex_climb")
        saved = {"aux_budget": {"aux_max_grad_norm": 6.0}}
        for extra, checkpoint, limit in (((), None, 1.0), ((), saved, 6.0),
                                          (("--aux-max-grad-norm", "10"), saved, 10.0)):
            args = self.parse(*task, "--max-grad-norm", "3", *extra)
            resolve_shim_budget(args, checkpoint)
            self.assertEqual((args.max_grad_norm, args.aux_max_grad_norm), (3.0, limit))
        for invalid in ("0", "-1", "nan", "inf"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.parse(*task, "--aux-max-grad-norm", invalid)

    def test_full_rollout_defaults_and_explicit_resume_overrides(self):
        from graduation.experiments.blind import resolve_shim_budget

        def budget(checkpoint, *extra):
            args = self.parse("--task", "s_him_go2_b0_reflex_climb", *extra)
            resolve_shim_budget(args, checkpoint)
            return args.aux_samples, args.aux_epochs, args.aux_accumulation

        self.assertEqual(budget(None), (0, 1, None))
        self.assertEqual(budget({"iteration": 2000}), (0, 1, None))
        self.assertEqual(budget(None, "--aux-epochs", "5"), (0, 5, None))
        saved = {"aux_budget": {"aux_samples": 8192, "aux_epochs": 1, "aux_accumulation": 1}}
        self.assertEqual(budget(saved), (8192, 1, 1))
        self.assertEqual(budget(saved, "--aux-samples", "0"), (0, 1, None))
        self.assertEqual(budget(saved, "--aux-samples", "0", "--aux-accumulation", "10"), (0, 1, 10))
        self.assertEqual(budget({"aux_budget": {"aux_samples": 0, "aux_epochs": 5,
                                                 "aux_accumulation": None}}), (0, 5, None))

    def test_go2_task_selects_robot_amp_and_64_input_policy(self):
        cfg, train = load_config("s_him_go2_rough")
        args = self.parse("--task", "s_him_go2_rough")
        self.assertEqual(cfg.asset.name, "go2")
        # Actuators, spawn height and rewards are aligned with the A1 main line.
        self.assertEqual((cfg.control.stiffness["joint"], cfg.control.damping["joint"]), (40.0, 1.0))
        self.assertEqual(cfg.control.hip_reduction, 1.0)
        self.assertEqual(cfg.asset.self_collisions, 1)
        self.assertEqual(cfg.init_state.pos, [0.0, 0.0, 0.42])
        self.assertEqual(cfg.rewards.base_height_target, 0.30)
        self.assertEqual(args.amp_motion_set, "go2_omni_stairs_v1")
        self.assertFalse(args.actor_proprio_error)
        self.assertEqual((args.history, cfg.env.num_one_step_observations), (6, 45))
        _, baseline = load_config("himloco_go2_amp_rough")
        self.assertEqual(baseline["policy"]["method"], "himloco")
        self.assertEqual(baseline["amp"], train["amp"])

    def test_six_directions_keep_tracking_scales_and_expose_model_variants(self):
        names = (
            "d1_amp_stair30", "d2_lookahead_l1_swing", "d3_climb_unshackle_airtime",
            "d4_curriculum_outbound", "d5_long_multiscale_shim", "d6_reflex_synergy_allstar",
        )
        for direction in names:
            with self.subTest(direction=direction):
                task = "s_him_a1_" + direction
                cfg, _ = load_config(task)
                scales = cfg.rewards.scales
                self.assertEqual((scales.tracking_lin_vel, scales.tracking_ang_vel, scales.stand_still),
                                 (1.5, 0.7, -0.35))
                args = self.parse("--task", task)
                self.assertEqual(args.amp_obs_mode, "wmp30")
                if direction.startswith("d5"):
                    self.assertEqual((args.history, args.estimator_width), (12, 128))
                    self.assertTrue(args.multiscale_beta and args.dual_spike_trace_readout)
                if direction.startswith("d6"):
                    self.assertTrue(args.actor_intra_feedback)
                    self.assertFalse(args.actor_proprio_error)

    def test_named_tasks_apply_training_defaults_and_preserve_overrides(self):
        for task, method, readout in (
            ("s_him_a1_rough_cmdcur", "s-him", "nlif"),
            ("s_him_a1_spike_rough_cmdcur", "s-him", "spike"),
            ("himloco_a1_amp_rough_cmdcur", "himloco", "spike"),
        ):
            with self.subTest(task=task):
                args = self.parse("--task", task)
                self.assertEqual((args.method, args.actor_readout_mode), (method, readout))
                self.assertEqual((args.terrain, args.num_envs, args.steps, args.iterations, args.seed),
                                 ("rough", 4096, 100, 5000, 1))
                self.assertEqual((args.cmd_curriculum_init_x, args.cmd_curriculum_init_y, args.cmd_curriculum_max_x),
                                 (0.2, 0.2, 2.0))
                self.assertEqual(args.cmd_curriculum_threshold, 0.70)
                self.assertTrue(args.cmd_curriculum_stratify)
                self.assertEqual((args.learning_rate, args.max_lr, args.desired_kl, args.lr_schedule),
                                 (8e-4, 8e-4, 0.045, "adaptive"))
                self.assertEqual((args.max_grad_norm, args.entropy_coef, args.max_action_std), (5.0, 0.003, 0.55))
                self.assertEqual((args.diagnostics_interval, args.checkpoint_interval), (10, 250))
                self.assertTrue(args.amp)
                self.assertEqual((args.amp_motion_set, args.amp_obs_mode, args.amp_reward_coef, args.amp_task_lerp,
                                  args.amp_discr_lr, args.amp_discr_updates),
                                 ("a1_procedural_omni", "wmp30", 0.75, 0.0, 3e-5, 2))
                self.assertEqual((args.amp_discr_widths, args.amp_discr_weight_decay, args.amp_logit_reg),
                                 ([512, 256], 1e-4, 0.05))
                self.assertEqual((args.amp_target_scale, args.amp_grad_pen_mix, args.amp_obs_noise_std,
                                  args.amp_mirror_symmetry, args.amp_bidirectional),
                                 (0.8, True, 0.02, False, False))
                if method == "s-him":
                    self.assertEqual((args.actor_norm, args.actor_surrogate, args.actor_threshold,
                                      args.ticks, args.actor_widths), ("none", "rect", 0.5, 8, [256, 128]))
                    self.assertTrue(args.freeze_aux_estimator_stats and args.balanced_calibration)
                    self.assertEqual(args.calibration_interval, 5)
                    self.assertFalse(args.actor_intra_feedback)
                    self.assertEqual((args.estimator_width, args.estimator_layers, args.history,
                                      args.grsn_threshold, args.target_mode), (64, 2, 6, 0.70, "himloco"))
                    self.assertTrue(args.paper_training and args.separate_grad_clip and args.ppo_rollout_features)
                else:
                    self.assertFalse(args.paper_training or args.separate_grad_clip or args.ppo_rollout_features)
                    self.assertEqual(args.actor_weight_decay, 0.0)

                override = self.parse("--task", task, "--terrain=flat", "--num-envs", "8",
                                      "--cmd-curriculum-init-y", "0", "--amp-reward-coef", "2",
                                      "--amp-obs-mode", "full43", "--max-lr", "6e-4", "--no-amp",
                                      "--no-cmd-curriculum-stratify", "--amp-discr-weight-decay", "0.002",
                                      "--amp-logit-reg", "0.1")
                self.assertEqual((override.terrain, override.num_envs), ("flat", 8))
                self.assertEqual((override.cmd_curriculum_init_y, override.amp_reward_coef, override.max_lr),
                                 (0.0, 2.0, 6e-4))
                self.assertFalse(override.amp)
                self.assertFalse(override.cmd_curriculum_stratify)
                self.assertEqual((override.amp_discr_weight_decay, override.amp_logit_reg), (0.002, 0.1))
                self.assertEqual(override.amp_obs_mode, "full43")

    def test_l5_checkpoint_and_actor_overrides(self):
        task = ("--task", "s_him_a1_rough_cmdcur")
        resume = self.parse(*task, "--checkpoint", "model.pt", "--eval")
        self.assertFalse(resume.actor_intra_feedback)
        self.assertTrue(self.parse(*task, "--actor-intra-feedback").actor_intra_feedback)
        self.assertFalse(self.parse(*task, "--no-actor-intra-feedback").actor_intra_feedback)
        ann = self.parse("himloco", *task)
        self.assertFalse(ann.actor_intra_feedback)
        self.assertTrue(ann.cmd_curriculum_stratify)

    def test_diagonal_amp_motion_presets(self):
        defaults = self.parse_max_lr("6e-4")
        self.assertEqual((defaults.amp_motion_set, defaults.amp_obs_mode), ("a1_diagonal", "wmp30"))
        for preset in ("a1_diagonal_turn", "a1_diagonal_omni", "a1_diagonal_multispeed", "a1_procedural_omni"):
            with self.subTest(preset=preset):
                args = self.parse_max_lr("6e-4", "--amp-motion-set", preset, "--amp-obs-mode", "full43")
                self.assertEqual((args.amp_motion_set, args.amp_obs_mode), (preset, "full43"))

    def test_rejects_nonpositive_max_lr(self):
        for value in ("0", "-0.001"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    self.parse_max_lr(value)
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--max-lr must be positive", stderr.getvalue())

    def test_command_curriculum_defaults(self):
        args = self.parse("s-him")
        self.assertIsNone(args.cmd_curriculum_init_x)
        self.assertIsNone(args.cmd_curriculum_init_y)
        self.assertIsNone(args.cmd_curriculum_max_x)
        self.assertEqual(args.cmd_curriculum_step, 0.2)
        self.assertEqual(args.cmd_curriculum_threshold, 0.8)

    def test_accepts_progressive_commands_for_shared_methods(self):
        for method in ("s-him", "himloco"):
            with self.subTest(method=method):
                args = self.parse(method, "--cmd-curriculum-init-x", "0.2", "--cmd-curriculum-init-y", "0",
                                  "--cmd-curriculum-max-x", "1.5", "--cmd-curriculum-step", "0.1",
                                  "--cmd-curriculum-threshold", "1")
                self.assertEqual(args.terrain, "rough")
                self.assertEqual(args.cmd_curriculum_init_x, 0.2)
                self.assertEqual(args.cmd_curriculum_init_y, 0.0)
                self.assertEqual(args.cmd_curriculum_max_x, 1.5)
                self.assertEqual(args.cmd_curriculum_step, 0.1)
                self.assertEqual(args.cmd_curriculum_threshold, 1.0)

    def test_rejects_invalid_command_curriculum_values(self):
        for name, values in (
            ("init-x", ("0", "-0.2", "nan", "inf")),
            ("init-y", ("-0.2", "nan", "inf")),
            ("max-x", ("0", "-1", "nan", "inf")),
            ("step", ("0", "-0.2", "nan", "inf")),
            ("threshold", ("0", "-0.2", "1.1", "nan", "inf")),
        ):
            flag = f"--cmd-curriculum-{name}"
            for value in values:
                with self.subTest(flag=flag, value=value), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        self.parse("s-him", flag, value)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(f"error: {flag} must be", stderr.getvalue())

    def test_rejects_initial_range_above_forward_ceiling(self):
        for init_x, extra in (("2.1", ()), ("0.3", ("--cmd-curriculum-max-x", "0.2"))):
            with self.subTest(init_x=init_x, extra=extra), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    self.parse("himloco", "--cmd-curriculum-init-x", init_x, *extra)
                self.assertEqual(error.exception.code, 2)
                self.assertIn("must be at least --cmd-curriculum-init-x", stderr.getvalue())
