"""Contract tests for simulator-independent task snapshots and benchmark selection."""

import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from graduation.legacy import TASKS, class_to_dict, list_tasks, load_config
from graduation.legacy.s_him.common.base import BlindBaseCfg, BlindBaseCfgPPO
from graduation.legacy.base.s_him_base_config import SHIMBaseCfg, SHIMBaseCfgPPO
from graduation.legacy.es_wmp.es_wmp_config import ESWMPA1ParkourCfg, ESWMPA1ParkourStrictCfg
from graduation.paths import HIM, ROOT, WMP
from graduation.sim.himloco import _reward_swing_clearance, install_swing_clearance_reward
from graduation.sim.wmp import make_visual_env
from scripts.bench_parkour import parse_args as parse_parkour
from scripts.train_event_wmp import parse_args as parse_wmp


class LegacyConfigTest(unittest.TestCase):
    def test_every_task_loads_without_upstream_or_simulator_imports_and_is_isolated(self):
        subprocess.run(
            [sys.executable, "-c", """
import sys
from importlib.abc import MetaPathFinder

class NoSimulator(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {
            'isaacgym', 'isaaclab', 'isaacsim', 'omni', 'wmp_lab', 'himloco_lab', 'torch',
        }:
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, NoSimulator())
from graduation.legacy import list_tasks, load_config
for task in list_tasks():
    load_config(task)
"""],
            cwd=ROOT,
            check=True,
        )
        self.assertEqual(list_tasks(), list(TASKS))

        for task in list_tasks():
            with self.subTest(task=task):
                cfg, train = load_config(task)
                original_terrain = list(cfg.terrain.terrain_proportions)
                cfg.terrain.terrain_proportions.append(123)
                cfg.init_state.default_joint_angles["FL_hip_joint"] = 123
                group, widths = ("student", "channels") if task.startswith("es_wmp_") else ("policy", "actor_hidden_dims")
                original_widths = list(train[group][widths])
                train[group][widths].append(123)
                cfg, train = load_config(task)
                self.assertEqual(cfg.terrain.terrain_proportions, original_terrain)
                self.assertNotEqual(cfg.init_state.default_joint_angles["FL_hip_joint"], 123)
                self.assertEqual(train[group][widths], original_widths)
                self.assertEqual(type(cfg)().terrain.terrain_proportions, original_terrain)

    def test_himloco_paper_config_matches_upstream(self):
        with patch.object(sys, "path", [str(HIM / "isaaclab_migration"), *sys.path]):
            upstream = importlib.import_module("himloco_lab.legacy.a1.a1_config")
        expected = class_to_dict(upstream.A1RoughCfg())
        actual = class_to_dict(SHIMBaseCfg())
        for name in ("progressive_curriculum", "curriculum_init_x", "curriculum_init_y",
                     "curriculum_step", "curriculum_threshold", "curriculum_stratify"):
            del actual["commands"][name]
        del actual["terrain"]["curriculum_climb_bonus"]

        # [教学] 这两项是 S-HIM 在 L7 新增的扩展奖励，上游原版没有，比较前先剔除。
        self.assertEqual(actual["rewards"]["scales"].pop("diagonal_trot"), 0.0)
        del actual["rewards"]["scales"]["swing_clearance"], actual["rewards"]["swing_clearance_target"]
        del actual["rewards"]["swing_clearance_step_margin"], actual["rewards"]["swing_clearance_max_height"]
        self.assertEqual(actual, expected)
        original_train = class_to_dict(upstream.A1RoughCfgPPO())
        train = class_to_dict(SHIMBaseCfgPPO())
        self.assertEqual(train["seed"], original_train["seed"])
        self.assertEqual(train["runner_class_name"], original_train["runner_class_name"])
        for group in ("policy", "algorithm", "runner"):
            self.assertEqual({name: train[group][name] for name in original_train[group]}, original_train[group])

    def test_wmp_a1_mixed_matches_upstream_with_explicit_layout(self):
        with patch.object(sys, "path", [str(WMP / "isaaclab_migration"), *sys.path]):
            upstream = importlib.import_module("wmp_lab.a1_config")
        original = upstream.A1AMPCfg()
        expected = class_to_dict(original)
        cfg, _ = load_config("es_wmp_a1_mixed")
        paths = [Path(path) for path in cfg.env.amp_motion_files]
        self.assertTrue(paths)
        self.assertTrue(all(path.is_file() for path in paths))
        del expected["env"]["amp_motion_files"]
        actual = class_to_dict(cfg)
        del actual["env"]["amp_motion_files"], actual["terrain_name"], actual["reward_profile"]
        expected["terrain"].update(num_rows=10, num_cols=20, border_size=5.0)
        self.assertEqual(actual, expected)

    def test_registry_has_only_the_active_tasks_with_independent_blind_configs(self):
        blind_modules = {
            "s_him_a1_rough_cmdcur": "a1.rough",
            "s_him_a1_spike_rough_cmdcur": "a1.spike",
            "himloco_a1_amp_rough_cmdcur": "a1.ann",
        }
        go2_modules = {
            "s_him_go2_rough": "go2.robot",
            "himloco_go2_amp_rough": "go2.robot",
        }
        b0_modules = {
            "s_him_a1_b0_reflex_climb": "a1.baselines",
            "himloco_a1_b0_reflex_climb": "a1.baselines",
            "s_him_go2_b0_reflex_climb": "go2.baselines",
            "himloco_go2_b0_reflex_climb": "go2.baselines",
            "s_him_go2_b0_h8": "go2.ablations",
            "himloco_go2_b0_h8": "go2.ablations",
            "s_him_go2_b0_h12": "go2.ablations",
            "himloco_go2_b0_h12": "go2.ablations",
            "s_him_go2_b0_stairs40": "go2.ablations",
            "himloco_go2_b0_stairs40": "go2.ablations",
            "s_him_go2_b0_swing09": "go2.ablations",
        }
        reward_screen_tasks = {
            f"{method}_go2_b0_{suffix}"
            for method in ("s_him", "himloco")
            for suffix in ("upstream", "diag", "linz15", "clear_soft", "upstream_diag")
        }
        self.assertEqual({task for task in TASKS if not task.startswith("s_him_a1_d")},
                         blind_modules.keys() | go2_modules.keys() | b0_modules.keys() | reward_screen_tasks | {
            "es_wmp_a1_mixed", "es_wmp_a1_flat", "es_wmp_a1_parkour",
            "es_wmp_a1_parkour_soft", "es_wmp_a1_parkour_strict",
        })
        self.assertFalse((ROOT / "graduation/legacy/s_him/s_him_config.py").exists())
        for task, module_name in blind_modules.items():
            with self.subTest(task=task):
                cfg, _ = load_config(task)
                cls = type(cfg)
                self.assertEqual(cls.__module__, f"graduation.legacy.s_him.{module_name}")
                module = importlib.import_module(cls.__module__)
                ppo_cls = getattr(module, f"{cls.__name__}PPO")
                self.assertEqual(ppo_cls.__module__, cls.__module__)
                self.assertTrue(issubclass(cls, BlindBaseCfg))
                self.assertTrue(issubclass(ppo_cls, BlindBaseCfgPPO))
                self.assertEqual(issubclass(cls, SHIMBaseCfg), "_a1_" in task)
                self.assertEqual(issubclass(ppo_cls, SHIMBaseCfgPPO), "_a1_" in task)
        for task, module_name in go2_modules.items():
            with self.subTest(task=task):
                cfg, _ = load_config(task)
                cls = type(cfg)
                self.assertEqual(cls.__module__, f"graduation.legacy.s_him.{module_name}")
                module = importlib.import_module(cls.__module__)
                ppo_cls = getattr(module, f"{cls.__name__}PPO")
                self.assertTrue(issubclass(cls, BlindBaseCfg))
                self.assertTrue(issubclass(ppo_cls, BlindBaseCfgPPO))
                self.assertEqual(issubclass(cls, SHIMBaseCfg), "_a1_" in task)
                self.assertEqual(issubclass(ppo_cls, SHIMBaseCfgPPO), "_a1_" in task)
                self.assertEqual(cfg.asset.name, "go2")
        for task, module_name in b0_modules.items():
            with self.subTest(task=task):
                cfg, _ = load_config(task)
                cls = type(cfg)
                self.assertEqual(cls.__module__, f"graduation.legacy.s_him.{module_name}")
                module = importlib.import_module(cls.__module__)
                ppo_cls = getattr(module, f"{cls.__name__}PPO")
                self.assertTrue(issubclass(cls, BlindBaseCfg))
                self.assertTrue(issubclass(ppo_cls, BlindBaseCfgPPO))
                self.assertEqual(issubclass(cls, SHIMBaseCfg), "_a1_" in task)
                self.assertEqual(issubclass(ppo_cls, SHIMBaseCfgPPO), "_a1_" in task)
                # B0 training contract.
                self.assertEqual(cfg.asset.name, "go2" if "go2" in task else "a1")
                self.assertEqual(cfg.commands.resampling_time, 15.0)
                self.assertEqual((cfg.commands.curriculum_init_x, cfg.commands.curriculum_init_y), (1.0, 0.5))
                self.assertEqual(cfg.terrain.curriculum_climb_bonus, 1.0)
                self.assertEqual(cfg.rewards.swing_clearance_mode, "l1_dual")
                if "swing09" not in task:
                    self.assertEqual(cfg.rewards.swing_clearance_target, 0.08)
                    self.assertEqual(cfg.rewards.scales.swing_clearance, -1.0)
                self.assertEqual(cfg.rewards.scales.stumble, -0.5)

    def test_go2_b0_variants_change_only_the_declared_variable(self):
        base, base_train = load_config("s_him_go2_b0_reflex_climb")
        for task, obs, history in (("s_him_go2_b0_h8", 360, 8), ("s_him_go2_b0_h12", 540, 12)):
            for prefix in ("s_him", "himloco"):
                with self.subTest(task=f"{prefix}_{task[6:]}"):
                    cfg, train = load_config(f"{prefix}_{task[6:]}")
                    self.assertEqual(cfg.env.num_observations, obs)
                    self.assertEqual(train["estimator"]["history"], history)
                    self.assertEqual(cfg.terrain.terrain_proportions, base.terrain.terrain_proportions)
                    self.assertEqual(cfg.rewards.scales.stumble, base.rewards.scales.stumble)
                    self.assertEqual(train["algorithm"]["schedule"],
                                     "adaptive" if prefix == "s_him" else "fixed")
        with self.subTest(task="s_him_go2_b0_swing09"):
            cfg, _ = load_config("s_him_go2_b0_swing09")
            self.assertEqual(cfg.rewards.swing_clearance_target, 0.09)
            self.assertEqual(cfg.rewards.scales.swing_clearance, -1.5)
            self.assertEqual(cfg.rewards.swing_clearance_max_height, 0.20)
        for prefix in ("s_him", "himloco"):
            with self.subTest(task=f"{prefix}_go2_b0_stairs40"):
                cfg, train = load_config(f"{prefix}_go2_b0_stairs40")
                self.assertEqual(cfg.terrain.terrain_proportions, [0.1, 0.2, 0.4, 0.2, 0.1])
                self.assertEqual(cfg.env.num_observations, base.env.num_observations)
                self.assertEqual(train["estimator"]["history"], base_train["estimator"]["history"])
                self.assertEqual(cfg.rewards.swing_clearance_target, 0.08)
                self.assertEqual(cfg.commands.resampling_time, 15.0)

    def test_rough_command_curriculum_and_matching_training_defaults(self):
        cfg, train = load_config("s_him_a1_rough_cmdcur")
        spike, spike_train = load_config("s_him_a1_spike_rough_cmdcur")
        ann, ann_train = load_config("himloco_a1_amp_rough_cmdcur")
        self.assertEqual(class_to_dict(cfg.terrain), class_to_dict(SHIMBaseCfg().terrain))
        self.assertTrue(cfg.commands.progressive_curriculum and cfg.commands.curriculum_stratify)
        self.assertEqual((cfg.commands.curriculum_init_x, cfg.commands.curriculum_init_y), (0.2, 0.2))
        self.assertEqual(cfg.commands.ranges.lin_vel_x, [-2.0, 2.0])
        self.assertEqual(cfg.commands.ranges.lin_vel_y, [-1.0, 1.0])
        self.assertEqual((cfg.commands.curriculum_step, cfg.commands.curriculum_threshold), (0.2, 0.70))
        self.assertEqual(cfg.rewards.base_height_target, 0.30)
        self.assertEqual(cfg.rewards.swing_clearance_target, 0.10)
        self.assertEqual(cfg.rewards.clearance_height_target, SHIMBaseCfg().rewards.clearance_height_target)
        self.assertEqual(class_to_dict(cfg.rewards.scales), dict(
            class_to_dict(SHIMBaseCfg().rewards.scales),
            tracking_lin_vel=1.5, tracking_ang_vel=0.7, lin_vel_z=-1.5, ang_vel_xy=-0.03,
            orientation=-0.2, dof_acc=-1.0e-7, joint_power=-1.0e-5, base_height=-1.0,
            foot_clearance=0.0, swing_clearance=0.0, action_rate=-0.008, smoothness=-0.01,
            stumble=0.0, collision=0.0, stand_still=-0.35,
        ))
        self.assertEqual(class_to_dict(cfg), class_to_dict(spike))
        self.assertEqual(class_to_dict(cfg), class_to_dict(ann))
        self.assertEqual(spike_train, dict(train, policy=dict(train["policy"], actor_readout_mode="spike")))
        base_train = class_to_dict(SHIMBaseCfgPPO())
        self.assertEqual(train["amp"], dict(
            base_train["amp"], enabled=True, motion_set="a1_procedural_omni", obs_mode="wmp30",
            reward_coef=0.75, task_lerp=0.0, discr_widths=[512, 256], discr_lr=3e-5, discr_updates=2,
            discr_weight_decay=1e-4, logit_reg=0.05, target_scale=0.8, grad_pen_mix=True,
            obs_noise_std=0.02, mirror_symmetry=False, bidirectional=False,
        ))
        shared_algorithm = dict(
            learning_rate=8e-4, aux_learning_rate=3e-4, desired_kl=0.045, lr_min=5e-5,
            max_lr=8e-4, max_grad_norm=5.0, entropy_coef=0.003,
        )
        self.assertEqual({name: train["algorithm"][name] for name in shared_algorithm}, shared_algorithm)
        self.assertEqual(ann_train, dict(
            train,
            policy=dict(base_train["policy"], method="himloco", max_action_std=0.55),
            estimator=base_train["estimator"],
            algorithm=dict(base_train["algorithm"], **shared_algorithm),
        ))

    def test_go2_task_is_aligned_with_the_a1_main_line(self):
        """Go2 must differ from A1 only by geometry and joint limits, not by actuators or rewards."""
        a1, a1_train = load_config("s_him_a1_rough_cmdcur")
        go2, go2_train = load_config("s_him_go2_rough")
        ann, ann_train = load_config("himloco_go2_amp_rough")
        self.assertEqual(go2.asset.name, "go2")
        self.assertEqual(go2.asset.self_collisions, a1.asset.self_collisions)
        for name in ("control_type", "action_scale", "decimation", "hip_reduction"):
            self.assertEqual(getattr(go2.control, name), getattr(a1.control, name), name)
        self.assertEqual(class_to_dict(go2.control.stiffness), class_to_dict(a1.control.stiffness))
        self.assertEqual(class_to_dict(go2.control.damping), class_to_dict(a1.control.damping))
        self.assertEqual(go2.init_state.pos, a1.init_state.pos)
        self.assertEqual(class_to_dict(go2.init_state.default_joint_angles),
                         class_to_dict(a1.init_state.default_joint_angles))
        self.assertEqual(go2.rewards.base_height_target, 0.30)
        self.assertEqual(go2.rewards.swing_clearance_target, a1.rewards.swing_clearance_target)
        self.assertEqual(go2.rewards.scales.swing_clearance, a1.rewards.scales.swing_clearance)
        self.assertEqual(class_to_dict(go2.rewards.scales), class_to_dict(a1.rewards.scales))
        self.assertEqual(class_to_dict(go2), class_to_dict(ann))
        self.assertEqual(go2_train["amp"]["motion_set"], "go2_omni_stairs_v1")
        self.assertEqual(go2_train["amp"]["obs_mode"], a1_train["amp"]["obs_mode"])
        self.assertEqual(go2_train["amp"]["reward_coef"], a1_train["amp"]["reward_coef"])
        self.assertEqual(go2_train["policy"]["actor_hidden_dims"], a1_train["policy"]["actor_hidden_dims"])
        self.assertEqual(go2_train["policy"]["actor_widths"], a1_train["policy"]["actor_widths"])
        self.assertEqual(ann_train["policy"]["method"], "himloco")

    def test_parkour_strict_inherits_layout_and_changes_only_three_scales(self):
        cfg, _ = load_config("es_wmp_a1_parkour_strict")
        soft, _ = load_config("es_wmp_a1_parkour_soft")
        self.assertIsInstance(cfg, ESWMPA1ParkourStrictCfg)
        self.assertIsInstance(cfg, ESWMPA1ParkourCfg)
        self.assertEqual((cfg.terrain.num_rows, cfg.terrain.num_cols, cfg.terrain.spawn_jitter_m), (6, 4, 0.15))
        self.assertEqual(cfg.terrain.terrain_proportions, [0.0] * 10 + [0.25] * 4)
        self.assertEqual(cfg.commands.ranges.lin_vel_x, [0.6, 1.0])
        expected_scales = dict(class_to_dict(soft.rewards.scales), collision=-10.0, feet_stumble=-1.0, feet_edge=-1.0)
        self.assertEqual(class_to_dict(cfg.rewards.scales), expected_scales)
        self.assertTrue(cfg.rewards.only_positive_rewards)
        self.assertFalse(cfg.rewards.reward_curriculum)

    def test_stage_and_env_overrides_are_local(self):
        cfg, _ = load_config("s_him_a1_rough_cmdcur", num_envs=7, stage=1)
        self.assertEqual(cfg.env.num_envs, 7)
        self.assertEqual(cfg.terrain.mesh_type, "plane")
        self.assertFalse(cfg.noise.add_noise)
        self.assertFalse(cfg.domain_rand.randomize_friction)
        self.assertFalse(cfg.commands.progressive_curriculum)
        cfg, _ = load_config("s_him_a1_rough_cmdcur")
        self.assertTrue(cfg.commands.progressive_curriculum)
        self.assertEqual(cfg.terrain.mesh_type, "trimesh")
        visual, _ = load_config("es_wmp_a1_mixed", num_envs=7)
        self.assertEqual((visual.env.num_envs, visual.depth.camera_num_envs), (7, 7))


class SwingClearanceRewardTest(unittest.TestCase):
    """Unit tests for the unbiased single-sided swing-foot clearance reward.

    --- [教学导读] ---
    这三个用例分别锁定新奖励的三条防偏置性质：支撑脚零偏置、超过目标零惩罚、
    未抬够且水平移动时才有显著正 raw 值（乘以 -4.0 后为负惩罚）。
    """

    @staticmethod
    def _core(heights, velocities, target=0.10):
        import torch

        rewards = SimpleNamespace(swing_clearance_target=target)
        return SimpleNamespace(
            cfg=SimpleNamespace(rewards=rewards),
            feet_vel=torch.tensor([velocities], dtype=torch.float32),
            _get_feet_heights=lambda: torch.tensor([heights], dtype=torch.float32),
        )

    def test_base_config_keeps_the_new_term_disabled_by_default(self):
        self.assertEqual(SHIMBaseCfg().rewards.scales.swing_clearance, 0.0)
        self.assertEqual(SHIMBaseCfg().rewards.swing_clearance_target, 0.10)
        self.assertEqual(SHIMBaseCfg().rewards.swing_clearance_step_margin, 0.03)
        self.assertEqual(SHIMBaseCfg().rewards.swing_clearance_max_height, 0.20)

    def test_stair_directions_use_the_capped_dual_clearance(self):
        for task in ("s_him_a1_d2_lookahead_l1_swing", "s_him_a1_d3_climb_unshackle_airtime",
                     "s_him_a1_d6_reflex_synergy_allstar"):
            with self.subTest(task=task):
                cfg, _ = load_config(task)
                self.assertEqual(cfg.rewards.swing_clearance_mode, "l1_dual")
                self.assertEqual(cfg.rewards.swing_clearance_target, 0.08)
                self.assertEqual(cfg.rewards.swing_clearance_step_margin, 0.03)
                self.assertEqual(cfg.rewards.swing_clearance_max_height, 0.20)
                self.assertLess(cfg.rewards.scales.swing_clearance, 0.0)

    def test_stance_feet_contribute_zero_at_any_height(self):
        # Zero world-frame horizontal speed means a planted foot, even in a deep crouch.
        core = self._core([0.30, 0.32, 0.02, 0.01], [[0.0, 0.0, 0.0]] * 4)
        self.assertEqual(float(_reward_swing_clearance(core)), 0.0)

    def test_feet_above_the_target_are_never_penalized(self):
        core = self._core([0.16, 0.16, 0.16, 0.16],
                          [[1.5, 0.0, 0.0], [1.2, 0.0, 0.0], [0.8, 0.0, 0.0], [2.0, 0.0, 0.0]])
        self.assertEqual(float(_reward_swing_clearance(core)), 0.0)

    def test_low_moving_foot_yields_a_large_positive_raw_term(self):
        # Only the 3 cm foot moves horizontally; its radius-corrected clearance is 1 cm,
        # so raw = (0.10 - (0.03 - 0.02))^2 * 1.0 = 0.0081.
        core = self._core([0.03, 0.30, 0.30, 0.30],
                          [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        raw = float(_reward_swing_clearance(core))
        self.assertAlmostEqual(raw, 0.0081, places=6)
        self.assertLess(raw * -4.0, -0.03)
        # The 3 m/s speed clamp keeps a single foot's penalty bounded.
        fast = self._core([0.03, 0.30, 0.30, 0.30],
                          [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(_reward_swing_clearance(fast)), 0.0081 * 3.0, places=6)

    def test_installer_attaches_the_reward_to_the_core_class(self):
        class DummyCore:
            pass

        install_swing_clearance_reward(DummyCore)
        self.assertIs(DummyCore._reward_swing_clearance, _reward_swing_clearance)


class LegacyTaskEntryPointTest(unittest.TestCase):
    def setUp(self):
        launcher = patch.dict(sys.modules, {"isaaclab.app": SimpleNamespace(AppLauncher=Mock())})
        self.addCleanup(launcher.stop)
        launcher.start()

    def test_named_visual_cli_defaults_and_overrides(self):
        args = parse_wmp(["--task", "es_wmp_a1_parkour", "--teacher", "teacher.pt", "--out", "unused",
                          "--terrain", "flat", "--rollout-steps", "10"])
        self.assertEqual((args.terrain, args.num_envs, args.rollout_steps, args.warmup_iterations), ("flat", 32, 10, 2))
        args = parse_parkour(["distill", "--task", "es_wmp_a1_parkour_strict", "--teacher", "teacher.pt",
                              "--out", "unused", "--num-envs", "8"])
        self.assertEqual((args.terrain, args.reward_profile, args.num_envs, args.steps), ("parkour", "strict", 8, 25))

    def test_visual_env_binds_lazy_factories_and_keeps_reward_override_with_flat_terrain(self):
        terrain_factory = Mock()
        core_factory = Mock()
        fake_modules = {
            "wmp_lab.env": SimpleNamespace(WMPEnv=lambda cfg: cfg, Adapter=lambda env: env),
            "wmp_lab.env_cfg": SimpleNamespace(make_env_cfg=lambda legacy, *_: SimpleNamespace(legacy=legacy)),
            "graduation.sim.parkour": SimpleNamespace(ParkourTerrain=terrain_factory),
            "graduation.methods.es_parkour.task": SimpleNamespace(ParkourCore=core_factory),
        }
        args = SimpleNamespace(task="es_wmp_a1_parkour_strict", num_envs=2, device="cpu")
        with patch.dict(sys.modules, fake_modules):
            parkour, _, _ = make_visual_env(args)
            args.terrain = "flat"
            flat, _, _ = make_visual_env(args, reward_profile="soft")

        self.assertIs(parkour.legacy.terrain.terrain_factory, terrain_factory)
        self.assertIs(parkour.legacy.core_factory, core_factory)
        self.assertTrue(parkour.is_finite_horizon)
        self.assertEqual(parkour.legacy.depth.camera_num_envs, 2)
        self.assertEqual(flat.legacy.terrain.mesh_type, "plane")
        self.assertFalse(hasattr(flat.legacy.terrain, "terrain_factory"))
        self.assertEqual(flat.legacy.rewards.scales.collision, -1.0)
        self.assertFalse(flat.legacy.rewards.only_positive_rewards)
