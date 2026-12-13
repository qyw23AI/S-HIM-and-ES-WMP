"""Simulator-free checks for robot identity and immutable run directories.

--- [教学导读] ---
用最小资产测试训练入口，确保无需显卡就能拒绝错误权重与缺失碰撞体。
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from graduation.experiments.shim_runs import inspect_task, record_run, verify_checkpoint
from graduation.legacy import load_config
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
        "--swap-reduction", "mean", "--no-actor-intra-feedback", "--dry-run",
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
