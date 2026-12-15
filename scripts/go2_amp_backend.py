"""Run TrackerLab SuperMimic in the Go2 AMP collection workspace.

--- [教学导读] ---
每次启动只处理一个动作和一张 GPU。对照、训练与标称采集各自创建仿真进程。
"""

import argparse
import json
from pathlib import Path
import time

from graduation.experiments.go2_amp_dynamics import (
    LINK_TOLERANCES, compare_contracts, configure_imports, exact_kinematics, him_config, make_runtime, snapshot,
)
from graduation.experiments.go2_amp_references import JOINTS, MOTIONS, digest, write_json


def setup(mode, args, trackerlab, motion_file, cache, expected_path, *, restored_levels=None):
    """Build one simulator process and bind its single reference and nominal contract."""
    from isaaclab.app import AppLauncher

    configure_imports(trackerlab)
    cache.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(headless=True, device=args.device)
    legacy, cfg, source_hash = him_config(args.num_envs, args.device, cache)
    if mode == "reference":
        return app, legacy, cfg, source_hash
    manifest = json.loads((motion_file.parent / "references.json").read_text())
    receipt = manifest["motions"][motion_file.stem]
    if digest(motion_file) != receipt["config_sha256"] or digest(motion_file.with_suffix(".csv")) != receipt["csv_sha256"]:
        raise RuntimeError("Reference snapshot changed")
    mjcf = cache / "go2_kinematics.xml"
    exact_kinematics(cfg.robot.spawn.asset_path, mjcf)
    expected = json.loads(expected_path.read_text())["nominal"] if expected_path else None
    motion = next(m for m in MOTIONS if m.id == motion_file.stem)
    approach = "first_riser_x" in manifest
    spec, tracking, launch, make_sim = make_runtime(motion, legacy, cfg, source_hash, mjcf, expected,
        approach=approach, training_args=args if mode == "train" else None, restored_levels=restored_levels)
    return app, spec, tracking, launch, make_sim


def make_tracking(args, configured, motion_file, reward_cfg=None):
    """Create the nominal evaluation MDP before entering the simulation context."""
    import torch
    from trackerLab.kinematics.supermimic.robot import RobotKinematics
    from trackerLab.motion_buffer.motion_lib.supermimic import MotionLib
    from trackerLab.tracker_env.mdp.supermimic import MDP, RewardCfg
    from trackerTask.supermimic.robots import get_task_cfg

    app, spec, tracking, launch, make_sim = configured
    task = get_task_cfg("go2")
    kin = RobotKinematics(args.device, spec)
    library = MotionLib.from_config(str(motion_file), kin, args.device)
    mdp = MDP(kin, library, torch.tensor(spec.default_q, device=args.device),
              cfg=RewardCfg(**(reward_cfg or task.reward_overrides)), obs_mode="relative_orientation")
    return mdp, library, task, launch(make_sim(args.device, args), args, app_launcher=app), tracking


def probe(args, result, trackerlab, ref, cache, reference):
    """Compare per-physics-step dynamics under the same open-loop action sequence.

    --- [教学导读] ---
    绕过策略推理与回合重置，用同一组小幅正弦关节指令验证目标角、力矩、关节响应及触地。
    """
    from contextlib import nullcontext
    import torch

    configured = setup("reference" if reference else "tracker", args, trackerlab, ref, cache, None)
    if reference:
        from himloco_lab.core import HIMCore, HIMFieldCore
        from himloco_lab.env import HIMLabEnv
        from graduation.sim.himloco import install_swing_clearance_reward

        app, legacy, cfg, source_hash = configured
        install_swing_clearance_reward(HIMCore, HIMFieldCore)
        env = HIMLabEnv(cfg)
        robot, sensor, sim = env.robot, env.contacts, env.sim
        joint_ids = [robot.joint_names.index(name) for name in JOINTS]
        report = snapshot(robot, sensor, cfg, legacy, source_hash, joint_ids)
        context = nullcontext(sim)
    else:
        mdp, library, task, context, tracking = make_tracking(args, configured, ref)

    with context as sim:
        if not reference:
            env = tracking(sim.cfg, args.num_envs, library, mdp, task_cfg=task, eval_mode=True)
            robot, sensor, joint_ids, report = env.robot, env.contacts, env.joint_ids, env.contract
        report.pop("friction_interval", None)
        default = robot.data.default_joint_pos[:, joint_ids].clone()
        root = robot.data.default_root_state.clone()
        root[:, :3] = env.scene.env_origins + torch.tensor(report["init_position"], device=args.device)
        root[:, 7:] = 0.
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(default, torch.zeros_like(default), joint_ids=joint_ids)
        env.scene.write_data_to_sim()
        sim.forward()
        env.scene.update(report["physics_dt"])
        channel = torch.arange(len(JOINTS), device=args.device) * .31
        feet = [sensor.body_names.index(f"{leg}_foot") for leg in ("FL", "FR", "RL", "RR")]
        observations = []
        for step in range(160):
            if step % report["control_decimation"] == 0:
                action = (.22 * torch.sin(channel + step * .045)).expand_as(default)
                if reference:
                    inverse_order = [JOINTS.index(robot.joint_names[idx]) for idx in env.joint_ids]
                    env._pre_physics_step(action[:, inverse_order])
                else:
                    target = default + action * env.action_scale
                    robot.set_joint_position_target(target, joint_ids=joint_ids)
            if reference:
                env._apply_action()
                target = env.core.joint_pos_target[:, [inverse_order.index(i) for i in range(len(JOINTS))]]
            env.scene.write_data_to_sim()
            effort = robot.data.applied_torque[:, joint_ids].clone()
            sim.step(render=False)
            env.scene.update(report["physics_dt"])
            observations.append({"target": target[0].cpu().tolist(), "effort": effort[0].cpu().tolist(),
                "position": robot.data.joint_pos[0, joint_ids].cpu().tolist(),
                "velocity": robot.data.joint_vel[0, joint_ids].cpu().tolist(),
                "root": (robot.data.root_link_pos_w[0] - env.scene.env_origins[0]).cpu().tolist(),
                "contact": (sensor.data.net_forces_w[0, feet].norm(dim=-1) > 5.).cpu().tolist()})
        write_json(result, {"nominal": report, "sequence": observations})
    if reference:
        env.close()
        app.app.close()


def check_probe(reference, tracker, receipt):
    """Gate training on controller, imported asset and contact-response equivalence."""
    import numpy as np

    a, b = (json.loads(path.read_text()) for path in (reference, tracker))
    contract_differences, link_errors = compare_contracts(b["nominal"], a["nominal"])
    left, right = a["sequence"], b["sequence"]
    bounds = {"target": .000002, "effort": .05, "position": .001, "velocity": .05, "root": .0005}
    errors = {key: float(np.max(np.abs(np.asarray([row[key] for row in left]) - [row[key] for row in right])))
              for key in bounds}
    contacts = [np.asarray([row["contact"] for row in seq], dtype=bool) for seq in (left, right)]
    mismatch = int(np.count_nonzero(contacts[0] != contacts[1]))
    passed = (not contract_differences and all(errors[key] <= bounds[key] for key in bounds)
              and mismatch <= 4 and all(contact.any() for contact in contacts))
    nominal = a["nominal"].copy()
    nominal.pop("shape_material_values")
    write_json(receipt, {"passed": passed, "nominal": nominal, "contract_differences": contract_differences,
        "max_abs_error": errors, "tolerances": bounds, "link_max_abs_error": link_errors,
        "link_tolerances": LINK_TOLERANCES, "contact_substeps_mismatched": mismatch,
        "contact_substeps_allowed": 4, "probe_sha256": {"himloco": digest(reference), "trackerlab": digest(tracker)}})
    if not passed:
        raise SystemExit("Common dynamics parity failed; see the two runtime snapshots and parity receipt")


RECIPE = "continuous_flat_v1"
RUNNER_SHA = "4913202e1694b606c169e5b2d43f16420bb42850d3cab993b66729f0cf4fc5cf"


def training_library(library, kin, args, cache):
    """Bind one translated 20 s flat clip and use interior phases for all future goals.

    --- [教学导读] ---
    真实轨迹和奖励仍用连续平移的绝对位置。目标只含相对位移和局部速度，因此可映射到
    第二个周期的同相位，避免首尾差分和未来十帧的静止填充。楼梯不可循环。
    """
    from graduation.experiments.go2_amp_rollout import long_flat_library

    path = Path(args.motion_config)
    if not path.stem.startswith("F"):
        return library
    options = argparse.Namespace(motion_config=path, cyclic_flat_goals=False, cache=cache)
    motion = long_flat_library(library, kin, args.device, options, args.goal_frames, training=True)
    period = options.period_frames
    if 2 * period + args.goal_frames >= motion.num_frames:
        raise ValueError("Insufficient interior gait periods")
    original = motion.goal
    motion.goal = lambda f, K: original(period + f % period, K)
    write_json(cache / "continuous.json", {"period_frames": period, "frames": motion.num_frames,
        "sha256": digest(cache / "continuous_reference.csv"), "source_sha256": args.reference_sha256})
    return motion


def bootstrap_value(value, frame, end, flat, bound):
    """Bound only bootstrap estimates and mask finite task endpoints.

    --- [教学导读] ---
    正向回报上界为每步最大奖励除以 1−γ。对称负界是防发散的工程限幅，
    保留原始 Critic 拟合梯度。平地时间截断使用同相位价值，楼梯终点无后续回报。
    真实跌倒和软终止仍由上游生存概率处理。
    """
    value = value.clamp(min=-bound, max=bound)
    return value if flat else value.masked_fill(frame >= end, 0.)


def monitor_loss(args, row):
    """Flag sustained instability and preserve a receipt before early stopping.

    --- [教学导读] ---
    每个日志窗口统计一次。三次连续超限报警，六次超限或非有限损失触发停止；
    计数随优化器断点保存，避免跨分段漏报。
    """
    import math

    invalid = any(not math.isfinite(row[i]) for i in (3, 4, 5, 6, 8, 10))
    args.high_loss_windows = args.high_loss_windows + 1 if row[6] > 1000 else 0
    stop = invalid or args.high_loss_windows >= 6
    if stop or args.high_loss_windows >= 3:
        message = {"iteration": row[0], "v_loss": str(row[6]), "nonfinite": invalid,
                   "windows": args.high_loss_windows, "stop": stop}
        write_json(Path(args.log_dir) / ("diverged.json" if stop else "warning.json"), message)
        print("SuperMimic stability alert", message, flush=True)
    return stop


def guarded_runner(cache):
    """Build a private runner from the verified TrackerLab revision without editing upstream.

    --- [教学导读] ---
    上游将价值计算封装在训练函数内部。只在本次缓存副本接入边界处理和日志监控，
    SHA256 或任何插入点不符就拒绝运行，避免无声改变优化流程。
    """
    import importlib.util
    from trackerLab.algorithms.supermimic import runner

    source = Path(runner.__file__)
    if digest(source) != RUNNER_SHA:
        raise RuntimeError("Unexpected TrackerLab runner revision")
    code = source.read_text()
    changes = [
        ('    if start_it >= args.iterations:',
         '    if args.warmstart:\n'
         '        start_it = load_warmstart(args, wm, pi, critic, mdp.cfg)\n'
         '    if start_it >= args.iterations:'),
        ('    with (Path(args.log_dir) / "motion_library.json")',
         '    motion = training_library(motion, kin, args, Path(__file__).parent)\n'
         '    with (Path(args.log_dir) / "motion_library.json")'),
        ('def value_estimate(x):', 'def value_estimate(x, frame):'),
        ('value = value.clamp(max=MAX_STEP_REWARD / (1 - args.gamma))',
         'value = bootstrap_value(value, frame, motion.clip_end[0], flat_task, MAX_STEP_REWARD / (1 - args.gamma))'),
        ('value_estimate(_critic_input(S, f, xi_n, g))', 'value_estimate(_critic_input(S, f, xi_n, g), f)'),
        ('V = value_estimate(X)', 'V = value_estimate(X, f_c.view(HZ + 1, B))'),
        ('                log_f.flush()', '                log_f.flush()\n'
         '                if monitor_loss(args, row):\n'
         '                    stop_requested = final_iteration = True'),
    ]
    for old, new in changes:
        if code.count(old) != 1:
            raise RuntimeError(f"Missing unique runner hook: {old}")
        code = code.replace(old, new)
    target = cache / "guarded_runner.py"
    with target.open("x") as stream:
        stream.write(code)
    spec = importlib.util.spec_from_file_location("go2_guarded_runner", target)
    module = importlib.util.module_from_spec(spec)
    module.bootstrap_value = bootstrap_value
    module.training_library = training_library
    module.monitor_loss = monitor_loss
    module.load_warmstart = load_warmstart
    spec.loader.exec_module(module)
    return module


def ascent_cost(feet, riser):
    """Penalize approach to a vertical face before the toe clears its lip.

    --- [教学导读] ---
    世界模型没有预测接触力，因此用足球世界坐标构造连续的几何代价。距立面越近、
    越低，代价越大。提前约 4 cm 开始提供抬脚梯度，目标为球半径加 1 cm 余量。
    台阶编号由绝对位置给出，平地、首级和顶端平台不额外扣分。
    """
    import torch
    from graduation.experiments.go2_amp_approach import STAIR_TOP
    from graduation.experiments.go2_amp_references import EDGE, TREAD

    x, z = feet[..., 0], feet[..., 2]
    level = torch.round((x - EDGE) / TREAD)
    dx = x - (EDGE + level * TREAD)
    depth = torch.nn.functional.softplus((level * riser + .032 - z) / .01)
    active = (level >= 2) & (level <= STAIR_TOP)
    return (active * torch.exp(-.5 * (dx / .04).square()) * depth * .10).sum(-1)


def foothold_cost(actual, reference):
    """Track toes in the fixed staircase frame with a smooth robust distance.

    --- [教学导读] ---
    上游身体跟踪会把参考水平位置对齐到当前机身，整机落后一段距离时相对姿态仍可得高分。
    使用场景局部坐标，误差达到 8 cm 后逐渐接近线性增长，避免远离目标时梯度消失。
    四足取平均，完全对齐时不扣分。默认项关闭，正式评测不添加任何控制或辅助。
    """
    distance = ((actual - reference) / .08).square().sum(-1)
    return .4 * ((1. + distance).sqrt() - 1.).mean(-1)


def ascent_mdp(riser, *, world_feet=False):
    """Share one differentiable toe penalty between real and imagined transitions.

    --- [教学导读] ---
    复用上游正运动学，按名称匹配足端，保留原有奖励权重、动作空间和动力学。
    扣分乘控制周期，与上游每秒奖励积分一致。
    """
    from trackerLab.tracker_env.mdp.supermimic import MDP
    from graduation.experiments.go2_amp_references import DT, LEGS

    class AscentMDP(MDP):
        """Apply the optional ascent cost to the same body poses used for tracking.

        --- [教学导读] ---
        仅在显式指定上楼补训时构造，避免影响旧实验的断点恢复。
        """
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.feet = [self.kin.body_names.index(leg + "_foot") for leg in LEGS]
            if world_feet:
                state = self.motion.ref_state(slice(None))
                self.targets = self.kin.forward(*state, all_bodies=True)[0][:, self.feet, :].detach()

        def reward(self, S, f, a, a_prev, terms=False, *, body_state=None):
            # [教学] 上游默认仅输出跟踪子集，足端索引属于完整刚体表。
            bp, br, bv, bw = self.kin.forward(*S, all_bodies=True)
            if body_state is None:
                idx = self.kin.tracked_idx
                body_state = (bp[..., idx, :], br[..., idx, :, :], bv[..., idx, :], bw[..., idx, :])
            result = super().reward(S, f, a, a_prev, terms, body_state=body_state)
            feet = bp[..., self.feet, :]
            cost = DT * (foothold_cost(feet, self.targets[f]) if world_feet else ascent_cost(feet, riser))
            if terms:
                key = "world_footholds" if world_feet else "ascent_clearance"
                return result[0] - cost, {**result[1], key: -cost}
            return result - cost

    return AscentMDP


def launch_fraction(requested, previous, motion, same_directory):
    """Resolve the training-only fraction of full-course resets on ascent retries.

    --- [教学导读] ---
    六档课程保留各自的晋降记录。额外抽中整程练习的回合从起步平台出发，
    不修改对应环境的档位。旧断点默认抽样概率为 10%，分支实验必须另存目录。
    """
    baseline = previous.get("launch_probe_fraction", .10)
    value = baseline if requested is None else requested
    if not 0 <= value < 1 or (motion != "U03" and value != .10):
        raise ValueError("Only U03 supports experimental launch fractions in [0, 1)")
    if same_directory and value != baseline:
        raise ValueError("Change launch sampling only in a separate experiment")
    return value


def train(args, trackerlab, cache, parity):
    """Use the upstream SuperMimic runner and its optimizer checkpoint format."""
    import torch

    receipt = json.loads(parity.read_text())
    if not receipt.get("passed"):
        raise RuntimeError("Nominal dynamics parity has not passed")
    mdp_cls = None
    if args.ascent_clearance or args.world_footholds:
        config = Path(args.motion_config)
        motion = next(m for m in MOTIONS if m.id == config.stem)
        if args.world_footholds and motion.id != "U03":
            raise ValueError("Fixed foothold experiment is restricted to U03")
        if motion.riser <= 0 or "first_riser_x" not in json.loads((config.parent / "references.json").read_text()):
            raise ValueError("Ascent shaping requires the reviewed launch platform and positive stairs")
    restored = None
    if args.warmstart:
        checkpoint = torch.load(args.warmstart, map_location="cpu", weights_only=False)
        reference = Path(args.motion_config)
        manifest = json.loads((reference.parent / "references.json").read_text())
        parent_reference = manifest["motions"][reference.stem]["parent_csv_sha256"]
        verify_checkpoint(checkpoint, parent_reference, args.dynamics_sha256)
        parent = checkpoint["args"]
        if not manifest["base_height_target"] > .30 or args.reference_sha256 == parent_reference:
            raise ValueError("Warm start requires a new, height-retargeted reference")
        if any(parent.get(key) != getattr(args, key) for key in ("recipe", "gamma", "num_envs", "lr_decay_iters")):
            raise ValueError("Warm-start recipe, discount, environment count or decay differs")
        for key in ("world_footholds", "ascent_clearance", "bootstrap_reference"):
            if bool(parent.get(key)) != getattr(args, key):
                raise ValueError(f"Warm-start setting must match the parent: {key}")
        if Path(args.resume or args.warmstart).resolve().is_relative_to(Path(args.log_dir).resolve()):
            raise ValueError("Warm-start output must be separate from its parent checkpoint")
        args.warmstart_provenance = {
            "source": args.warmstart, "checkpoint_sha256": digest(args.warmstart),
            "parent_reference_sha256": parent_reference, "parent_iteration": checkpoint["iteration"],
            "reference_sha256": args.reference_sha256, "base_height_target": manifest["base_height_target"],
            "restored_models": [name for name in ("pi", "wm", "critic") if name in checkpoint],
            "optimizer_state": "fresh", "replay_buffer": "fresh",
        }
        restored = parent.get("stair_curriculum_levels")
        del checkpoint
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        verify_checkpoint(checkpoint, args.reference_sha256, args.dynamics_sha256)
        if bool(checkpoint["args"].get("bootstrap_reference")) != args.bootstrap_reference:
            raise ValueError("Policy initialization does not match the resumed checkpoint")
        if checkpoint["args"].get("recipe") != args.recipe or checkpoint["args"]["gamma"] != args.gamma:
            raise ValueError("Training recipe or discount changed on resume")
        if checkpoint["args"].get("world_footholds") and not args.world_footholds:
            raise ValueError("Cannot silently disable fixed footholds on resume")
        if checkpoint["args"].get("ascent_clearance") and not args.ascent_clearance:
            raise ValueError("Cannot silently disable ascent shaping on resume")
        if ((args.ascent_clearance and not checkpoint["args"].get("ascent_clearance")) or
                (args.world_footholds and not checkpoint["args"].get("world_footholds"))):
            if Path(args.log_dir).resolve() == Path(args.resume).resolve().parent:
                raise ValueError("Use a separate output for ascent fine-tuning")
            args.ascent_source_sha256 = digest(Path(args.resume))
        else:
            args.ascent_source_sha256 = checkpoint["args"].get("ascent_source_sha256")
        args.high_loss_windows = checkpoint["args"]["high_loss_windows"]
        args.initialization = checkpoint["args"].get("initialization")
        restored = checkpoint["args"].get("stair_curriculum_levels")
    if restored is not None and (restored.shape != (args.num_envs,) or restored.dtype != torch.long or
                                 bool(((restored < 0) | (restored > 5)).any())):
        raise ValueError("Stair start curriculum state is malformed or has a different environment count")
    args.launch_probe_fraction = launch_fraction(
        args.launch_probe_fraction, checkpoint["args"] if args.resume else parent if args.warmstart else {},
        Path(args.motion_config).stem, bool(args.resume and Path(args.log_dir).resolve() == Path(args.resume).resolve().parent))
    configured = setup("train", args, trackerlab, Path(args.motion_config), cache, parity, restored_levels=restored)
    app, _, tracking, launch, make_sim = configured
    from trackerTask.supermimic.robots import get_task_cfg
    module = guarded_runner(cache)
    module.flat_task = Path(args.motion_config).stem.startswith("F")
    task = get_task_cfg("go2")
    if module.flat_task:
        task.max_episode_steps = 1000

    if args.bootstrap_reference and not (args.resume or args.warmstart):
        from graduation.experiments.go2_amp_bootstrap import seed_policy

        if not Path(args.motion_config).stem.startswith("F"):
            raise ValueError("Reference policy initialization applies only to the approved flat retries")
        mdp, library, _, _, _ = make_tracking(args, configured, Path(args.motion_config))
        # [教学] 仍用原四周期划分预热样本，避免扩展副本重复进入留出集。
        period = (library.num_frames - 1) // 4
        original = library.goal
        library.goal = lambda f, K: original(period + f % period, K)
        seed_policy(args, mdp, library, receipt["nominal"]["controller"])

    if args.ascent_clearance or args.world_footholds:
        mdp_cls = ascent_mdp(motion.riser, world_feet=args.world_footholds)
    module.train(args, app, time.monotonic(), task_cfg=task, mdp_cls=mdp_cls, simulation_api=(tracking, launch, make_sim))


def verify_checkpoint(checkpoint, reference, parity):
    settings = checkpoint["args"]
    if settings["task"] != "go2" or settings["reference_sha256"] != reference or settings["dynamics_sha256"] != parity:
        raise ValueError("Checkpoint dynamics or single-motion reference identity changed")


def load_warmstart(args, wm, pi, critic, reward_cfg):
    """Restore compatible model weights on a changed reference with fresh optimizers.

    --- [教学导读] ---
    新目标改变了回报与采样分布，统一重置 Adam 和回放池。父权重保留的价值模型
    可以一并加载，发布版没有价值模型时由新训练拟合。轮号沿用父断点以保持调度位置。
    """
    from dataclasses import asdict
    import torch

    checkpoint = torch.load(args.warmstart, map_location="cpu", weights_only=False)
    if checkpoint["reward_cfg"] != asdict(reward_cfg):
        raise ValueError("Warm-start reward must match the parent")
    for key in ("obs_mode", "goal_frames", "hist", "action_limit", "bounded_critic"):
        if checkpoint["args"][key] != getattr(args, key):
            raise ValueError(f"Warm-start architecture must match the parent: {key}")
    wm.load_state_dict(checkpoint["wm"])
    pi.load_state_dict(checkpoint["pi"])
    if "critic" in checkpoint:
        critic.load_state_dict(checkpoint["critic"])
    return checkpoint["iteration"]


def screening_jobs(options):
    """Yield independent checkpoint receipts for one nominal U03 evaluation scene.

    --- [教学导读] ---
    每个模型从独立的标称重置开始。按模型哈希分隔输出，历史报告不覆盖。
    清单只绑定同一动作，物理参数、参考、奖励与观测配置在加载时逐一复核。
    """
    from copy import copy

    manifest = getattr(options, "screen_list", None)
    if manifest is None:
        yield options
        return
    if options.motion_config.stem != "U03" or options.filtered or options.long_flat or options.cyclic_flat_goals:
        raise ValueError("Batch screening requires the nominal U03 evaluation protocol")
    seen = set()
    for source in json.loads(manifest.read_text()):
        path = Path(source)
        identity = digest(path)
        if identity in seen:
            continue
        seen.add(identity)
        folder = options.output / identity
        job = copy(options)
        job.output = folder / "evaluation.json"
        job.checkpoint = path
        if job.output.exists():
            if json.loads(job.output.read_text())["checkpoint_sha256"] != identity:
                raise ValueError("Existing evaluation receipt has a different checkpoint")
            continue
        job.filtered = folder / "filtered"
        job.filtered.mkdir(parents=True, exist_ok=True)
        write_json(folder / "source.json", {"checkpoint": str(path), "sha256": identity})
        yield job


def rollout(options):
    """Load a bound policy into a fresh nominal simulator and evaluate a seeded batch."""
    import torch

    from graduation.experiments.go2_amp_quality import DEFAULT_THRESHOLDS
    from graduation.experiments.go2_amp_rollout import evaluate, long_flat_library

    ck = torch.load(options.checkpoint, map_location="cpu", weights_only=False)
    verify_checkpoint(ck, digest(options.motion_config.with_suffix(".csv")), digest(options.parity))
    options.thresholds = json.loads(options.threshold_file.read_text())["thresholds"]
    options.thresholds_sha256 = digest(options.threshold_file)
    if set(options.thresholds) != set(DEFAULT_THRESHOLDS):
        raise ValueError("Screening thresholds schema changed")
    args = argparse.Namespace(device="cuda:0", num_envs=options.num_envs)
    configured = setup("tracker", args, options.trackerlab, options.motion_config, options.cache, options.parity)
    mdp, library, task, context, tracking = make_tracking(args, configured, options.motion_config, ck["reward_cfg"])
    if options.long_flat:
        library = long_flat_library(library, mdp.kin, args.device, options, ck["args"]["goal_frames"])
        mdp.motion = library
    with context as sim:
        env = tracking(sim.cfg, args.num_envs, library, mdp, task_cfg=task, eval_mode=True)
        for job in screening_jobs(options):
            candidate = ck if job.checkpoint == options.checkpoint else torch.load(
                job.checkpoint, map_location="cpu", weights_only=False)
            verify_checkpoint(candidate, ck["args"]["reference_sha256"], ck["args"]["dynamics_sha256"])
            if candidate["reward_cfg"] != ck["reward_cfg"] or any(
                    candidate["args"][key] != ck["args"][key]
                    for key in ("obs_mode", "goal_frames", "hist", "action_limit", "amp")):
                raise ValueError("Incompatible screening checkpoint")
            # [教学] 上一回合的动作帧缓存由推理模式创建，下一次重置也必须在相同模式内更新。
            with torch.inference_mode():
                report = evaluate(args, env, mdp, library, candidate, job)
            if getattr(options, "screen_list", None):
                print("screen", job.checkpoint, report["rejections"], report["retained"], flush=True)
                if report["retained"] or (options.output / "stop").exists():
                    break


def probe_course(options):
    """Verify one PhysX landing reset and loaded stair geometry without running policy training."""
    import torch

    args = argparse.Namespace(device="cuda:0", num_envs=options.num_envs)
    configured = setup("tracker", args, options.trackerlab, options.motion_config, options.cache, options.parity)
    mdp, library, task, context, tracking = make_tracking(args, configured, options.motion_config)
    with context as sim:
        env = tracking(sim.cfg, args.num_envs, library, mdp, task_cfg=task, eval_mode=True)
        env.reset(frame_ids=torch.zeros(args.num_envs, dtype=torch.long, device=args.device))
        data = env.robot.data
        root = (data.root_link_pos_w[0] - env.env_origins[0]).cpu().tolist()
        feet_ids = [env.robot.body_names.index(f"{leg}_foot") for leg in ("FL", "FR", "RL", "RR")]
        feet = (data.body_link_pos_w[0, feet_ids] - env.env_origins[0]).cpu().tolist()
        velocity = float(data.root_link_lin_vel_w[0].norm())
        if (not env.stair_approach or env.contract["first_riser_x_m"] - root[0] < 1.2 or velocity > .035 or
                len(env.contract["stair_geometry"]) != 7 or max(abs(p[2] - .022) for p in feet) > .005):
            raise RuntimeError("Common dynamics mismatch: invalid PhysX start on the level platform")
        write_json(options.output, {"root_m": root, "feet_m": feet, "initial_speed_m_s": velocity,
            "nominal_friction": env.contract["friction_interval"], "geometry": env.contract["stair_geometry"],
            "reference_sha256": digest(options.motion_config.with_suffix(".csv"))})


def training_args(options):
    """Resolve the shared Go2 gait recipe and smaller explicit pilot resources."""
    n, steps = options.num_envs, options.iterations
    return argparse.Namespace(task="go2", device="cuda:0", headless=True, num_envs=n,
        iterations=steps, seed=options.seed, motion_config=str(options.motion_config.resolve()), motion_dir=None,
        log_dir=str(options.output.resolve()), resume=str(options.resume.resolve()) if options.resume else None,
        warmstart=str(options.warmstart.resolve()) if options.warmstart else None,
        env_spacing=7., obs_mode="relative_orientation", reset_noise=False, friction_range=(.9, 1.1),
        joint_offset_range=0., com_offset_range=(0., 0., 0.), max_minutes=0., stop_file=None,
        buffer_steps=1000 if n == 4096 else 256, utd=.4, horizon=32, goal_frames=10, hist=10,
        wm_window=8, wm_batches=10 if n == 4096 else 2, wm_batch=min(n * 2, 2048), pi_batch=min(n * 2, 4096),
        lr=2e-4, gamma=options.gamma, recipe=RECIPE, high_loss_windows=0, lam=.95, action_noise=.1, action_limit=4., bounded_critic=True,
        critic_epochs=5, critic_minibatches=4, no_critic=False, warmup_steps=64,
        wm_only_iters=options.wm_only_iters, lr_decay_iters=options.lr_decay_iters,
        ckpt_every=options.checkpoint_every, log_every=min(25, steps), amp="bf16", compile=options.compile,
        allow_tf32=True, keep_optimizer_checkpoints=False, dynamics_sha256=digest(options.parity),
        reference_sha256=digest(options.motion_config.with_suffix(".csv")),
        launch_probe_fraction=options.launch_probe_fraction, world_footholds=options.world_footholds,
        bootstrap_reference=options.bootstrap_reference, ascent_clearance=options.ascent_clearance, initialization=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare")
    for field in ("reference", "tracker", "output"):
        compare.add_argument(field, type=Path)
    for name in ("probe", "train", "rollout", "probe-course"):
        sub = commands.add_parser(name)
        for field in ("trackerlab", "motion-config", "cache", "output"):
            sub.add_argument(f"--{field}", type=Path, required=True)
        sub.add_argument("--num-envs", type=int, default={"probe": 1, "train": 4096, "rollout": 12, "probe-course": 1}[name])
    commands.choices["probe-course"].add_argument("--parity", type=Path, required=True)
    sub = commands.choices["probe"]
    sub.add_argument("--reference", action="store_true")
    sub = commands.choices["train"]
    sub.add_argument("--parity", type=Path, required=True)
    source = sub.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--warmstart", type=Path, help="Load parent model weights for a verified height variant")
    sub.add_argument("--checkpoint-every", type=int, default=250)
    sub.add_argument("--wm-only-iters", type=int, default=500)
    sub.add_argument("--iterations", type=int, required=True)
    sub.add_argument("--lr-decay-iters", type=int, default=10000)
    sub.add_argument("--seed", type=int, default=1)
    sub.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    sub.add_argument("--gamma", type=float, choices=(.99, .97), default=.99)
    sub.add_argument("--launch-probe-fraction", type=float)
    shaping = sub.add_mutually_exclusive_group()
    shaping.add_argument("--ascent-clearance", action="store_true")
    shaping.add_argument("--world-footholds", action="store_true")
    sub.add_argument("--bootstrap-reference", action="store_true")
    sub = commands.choices["rollout"]
    for field in ("parity", "checkpoint", "threshold-file"):
        sub.add_argument(f"--{field}", type=Path, required=True)
    sub.add_argument("--seed", type=int, required=True)
    sub.add_argument("--screen-list", type=Path)
    sub.add_argument("--filtered", type=Path)
    sub.add_argument("--long-flat", action="store_true", help="Collect short steady strides from 20 s flat rollouts")
    sub.add_argument("--cyclic-flat-goals", action="store_true",
                     help="Continue the periodic flat gait only for goals beyond the last recorded frame")
    args = parser.parse_args()
    if args.command == "compare":
        check_probe(args.reference, args.tracker, args.output)
    elif args.command == "probe":
        nominal = argparse.Namespace(device="cuda:0", num_envs=args.num_envs)
        probe(nominal, args.output, args.trackerlab, args.motion_config, args.cache, args.reference)
    elif args.command == "train":
        train(training_args(args), args.trackerlab, args.cache, args.parity)
    elif args.command == "probe-course":
        probe_course(args)
    else:
        rollout(args)


if __name__ == "__main__":
    main()
