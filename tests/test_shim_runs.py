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
    assert info["robot"] == "go2" and info["motion_set"] == "go2_procedural_omni"
    assert info["task"].startswith("s_him_go2_" if method == "shim" else "himloco_go2_")
    assert args.out.is_relative_to(assets / "s_him" / "go2" / "e02_main_baselines")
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
