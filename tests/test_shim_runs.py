"""Simulator-free checks for robot identity and immutable run directories.

--- [教学导读] ---
用最小资产测试训练入口，确保无需显卡就能拒绝错误权重与缺失碰撞体。
"""

import json
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from graduation.experiments.shim_runs import inspect_task, record_run, verify_checkpoint
from graduation.legacy import load_config
from graduation.sim.blind_logic import diagonal_trot
from scripts.train_shim import plan


def arguments(robot="go2", method="shim"):
    return ["--robot", robot, "--experiment", "e02_main_baselines", "--method", method,
            "--amp", "on", "--seed", "1", "--iterations", "100", "--dry-run"]


@pytest.fixture
def assets(tmp_path):
    def load(task, count):
        cfg, train = load_config(task, count)
        name = cfg.asset.name
        path = tmp_path / (name + ".urdf")
        joints = "".join(f'<joint name="{key}" type="revolute"/>' for key in cfg.init_state.default_joint_angles)
        contact = "base" if name == "go2" else "trunk"
        path.write_text(f'<robot name="{name}"><link name="{contact}"><collision><geometry/>'
                        f'</collision></link>{joints}</robot>')
        cfg.asset.file = str(path)
        return cfg, train

    with patch("graduation.experiments.shim_runs.load_config", load):
        yield tmp_path / "runs"


@pytest.mark.parametrize("method", ["shim", "ann", "ppo-mlp", "fully-snn"])
def test_explicit_profiles(assets, method):
    _, args, info, *_ = plan(arguments(method=method), assets)
    assert info["robot"] == "go2" and info["motion_set"] == "go2_omni_stairs_v1"
    assert info["task"].startswith("s_him_go2_" if method == "shim" else "himloco_go2_")
    assert args.out.is_relative_to(assets / "s_him" / "go2" / "03_baselines" / "e02_main_baselines")
    assert "__amp-omni15__s001" in args.out.name
    assert not assets.exists()
    args.amp_motion_set = "a1_procedural_omni"
    with pytest.raises(ValueError, match="AMP"):
        inspect_task(args, "go2")


def test_missing_or_mismatched_identity(assets):
    for argv in (arguments()[2:], arguments() + ["--out", "other"], arguments() + ["--task", "a1"]):
        with pytest.raises(SystemExit):
            plan(argv, assets)
    with pytest.raises(ValueError, match="collision geometry"):
        plan(arguments("a1"), assets)
    args = SimpleNamespace(method="s-him", task="go2", eval=False, amp=False)
    sample = dict(robot="go2", joint_names=["left", "right"], method="s-him")
    verify_checkpoint(sample, "go2", sample["joint_names"], args)
    for error in (dict(robot="a1"), dict(robot=None), dict(joint_names=["right", "left"]),
                  dict(method="himloco"), dict(amp={"enabled": True}), dict(task="a1")):
        with pytest.raises(ValueError):
            verify_checkpoint({**sample, **error}, "go2", sample["joint_names"], args)


def test_managed_auxiliary_clip_forwarding(assets):
    _, args, _, _, _ = plan(arguments() + ["--aux-max-grad-norm", "10", "--max-grad-norm", "3"], assets)
    assert (args.aux_max_grad_norm, args.max_grad_norm) == (10.0, 3.0)


def test_reward_screen_config_and_amp_override(assets):
    _, args, info, cfg, train = plan(
        arguments(method="ann") + ["--task-variant", "upstream_diag", "--amp-reward-coef", "1.25"],
        assets,
    )
    scales = cfg.rewards.scales
    assert scales.diagonal_trot == 0.3 and scales.lin_vel_z == -2.0
    assert scales.tracking_lin_vel == 1.0 and scales.swing_clearance == 0.0
    assert cfg.env.num_observations == 270 and cfg.env.num_privileged_obs == 238
    assert train["policy"]["method"] == "himloco"
    assert args.amp_reward_coef == info["amp_reward_coef"] == 1.25
    assert info["stage"] == 4
    b0, _ = load_config("himloco_go2_b0_reflex_climb")
    assert b0.rewards.scales.diagonal_trot == 0.0


def test_diagonal_trot_named_feet_and_gates():
    # Store all sixteen contact configurations in a permuted body order.
    contacts = torch.tensor(list(product((0.0, 1.0), repeat=4)))
    forces = torch.zeros(16, 5, 3)
    forces[:, 1:, 2] = 10 * contacts[:, [3, 1, 0, 2]]
    core = SimpleNamespace(
        body_names=["base", "RR_foot", "FR_foot", "FL_foot", "RL_foot"],
        cfg=SimpleNamespace(asset=SimpleNamespace(foot_name="foot"), terrain=SimpleNamespace(mesh_type="plane")),
        commands=torch.tensor([[0.20, 0.0]] * 16),
        contact_forces=forces,
    )
    flat = diagonal_trot(core)
    assert torch.equal(torch.nonzero(flat == 1.0).flatten(), torch.tensor([6, 9]))
    assert (flat[0], flat[15]) == (0.0, 0.0)
    core.cfg.terrain.mesh_type = "trimesh"
    core.measured_heights = torch.tensor([[0.0, 0.05]] * 16)
    torch.testing.assert_close(diagonal_trot(core), flat * 0.25)
    core.measured_heights[:, 1] = 0.02
    torch.testing.assert_close(diagonal_trot(core), flat * 0.625)
    core.commands[:, 0] = 0.15
    assert not diagonal_trot(core).any()


def test_distinct_runs(assets):
    _, args, info, cfg, train = plan(arguments(), assets)
    with record_run(args, info, cfg, train):
        with pytest.raises(ValueError, match="active"):
            plan(arguments() + ["--repeat"], assets)
        (args.out / "validation.json").write_text(json.dumps({
            "status": "passed", "results": [{"iteration": 1, "mean_reward": 0.5, "terrain_level": 2.0},
                                           {"iteration": 2, "mean_reward": 0.6, "terrain_level": 2.25}]}))
    assert json.loads((args.out / "manifest.json").read_text())["status"] == "completed"
    assert (args.out / "config_resolved.json").exists()
    assert "iteration 2 = 2.25" in (args.out / "README.md").read_text()
    assert (args.out / "plots/training.svg").is_file()
    assert args.out.name in (assets / "s_him" / "go2" / "README.md").read_text()
    with pytest.raises(ValueError, match="Duplicate"):
        plan(arguments(), assets)
    _, other, entry, *_ = plan(arguments() + ["--repeat"], assets)
    assert args.out != other.out
    with pytest.raises(RuntimeError):
        with record_run(other, entry, cfg, train, repeat=True):
            raise RuntimeError("interrupted")
    assert json.loads((other.out / "manifest.json").read_text())["status"] == "failed"


def test_canonical_alignment_layout_and_variant_isolation(assets):
    with pytest.raises(SystemExit):
        plan(["--robot", "go2", "--category", "ann_alignment", "--topic", "loss_budget_A0_A9",
              "--tag", "A6", "--method", "shim", "--amp", "on", "--seed", "1", "--iterations", "10", "--dry-run"],
             assets)

    a0_argv = [
        "--robot", "go2", "--category", "ann_alignment", "--topic", "loss_budget_A0_A9",
        "--tag", "A0_base", "--purpose", "Baseline S-HIM before loss alignment",
        "--method", "shim", "--amp", "on", "--amp-motion-set", "go2_supermimic_v1",
        "--seed", "1", "--iterations", "10", "--no-actor-intra-feedback",
        "--lr-schedule", "fixed", "--dry-run",
    ]
    a6_argv = [
        "--robot", "go2", "--category", "ann_alignment", "--topic", "loss_budget_A0_A9",
        "--tag", "A6_tau3_mean", "--purpose", "Align SwAV temperature and mean reduction",
        "--change", "swap_temperature=3.0, swap_reduction=mean",
        "--method", "shim", "--amp", "on", "--amp-motion-set", "go2_supermimic_v1",
        "--seed", "1", "--iterations", "10", "--swap-temperature", "3.0",
        "--swap-reduction", "mean", "--no-actor-intra-feedback",
        "--actor-widths", "512,256", "--estimator-width", "128", "--log-std-lr-scale", "1.0", "--dry-run",
    ]
    _, a0_args, a0_info, a0_cfg, a0_train = plan(a0_argv, assets)
    _, a6_args, a6_info, a6_cfg, a6_train = plan(a6_argv, assets)
    assert a0_args.out.is_relative_to(assets / "s_him" / "go2" / "02_ann_alignment" / "loss_budget_A0_A9")
    assert "_A0_base__shim__amp-smv1__s001" in a0_args.out.name
    assert "_A6_tau3_mean__shim__amp-smv1__s001" in a6_args.out.name
    assert a6_args.swap_temperature == 3.0 and a6_args.swap_reduction == "mean"
    assert a6_args.actor_intra_feedback is False
    assert a0_info["motion_set"] == "go2_supermimic_v1"

    # Distinct variants (A0 vs A6) with the same seed under the same topic do not collide on lock
    with record_run(a0_args, a0_info, a0_cfg, a0_train):
        with record_run(a6_args, a6_info, a6_cfg, a6_train):
            (a6_args.out / "validation.json").write_text(json.dumps({"status": "passed", "results": []}))
        (a0_args.out / "validation.json").write_text(json.dumps({"status": "passed", "results": []}))
    assert "Align SwAV temperature and mean reduction" in (a6_args.out / "README.md").read_text()
    manifest = json.loads((a6_args.out / "manifest.json").read_text())
    resolved = json.loads((a6_args.out / "config_resolved.json").read_text())["arguments"]
    assert manifest["actor_widths"] == resolved["actor_widths"] == [512, 256]
    assert manifest["estimator_width"] == resolved["estimator_width"] == 128
    assert manifest["ppo"]["log_std_lr_scale"] == resolved["log_std_lr_scale"] == 1.0
