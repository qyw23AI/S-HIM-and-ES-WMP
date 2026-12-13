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


def train(args, trackerlab, cache, parity):
    """Use the upstream SuperMimic runner and its optimizer checkpoint format."""
    import torch

    receipt = json.loads(parity.read_text())
    if not receipt.get("passed"):
        raise RuntimeError("Nominal dynamics parity has not passed")
    restored = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        verify_checkpoint(checkpoint, args.reference_sha256, args.dynamics_sha256)
        if bool(checkpoint["args"].get("bootstrap_reference")) != args.bootstrap_reference:
            raise ValueError("Policy initialization does not match the resumed checkpoint")
        args.initialization = checkpoint["args"].get("initialization")
        restored = checkpoint["args"].get("stair_curriculum_levels")
        if restored is not None and (restored.shape != (args.num_envs,) or restored.dtype != torch.long or
                                     bool(((restored < 0) | (restored > 5)).any())):
            raise ValueError("Stair start curriculum state is malformed or has a different environment count")
    configured = setup("train", args, trackerlab, Path(args.motion_config), cache, parity, restored_levels=restored)
    app, _, tracking, launch, make_sim = configured
    from trackerLab.algorithms.supermimic.runner import train as run

    if args.bootstrap_reference and not args.resume:
        from graduation.experiments.go2_amp_bootstrap import seed_policy

        if not Path(args.motion_config).stem.startswith("F"):
            raise ValueError("Reference policy initialization applies only to the approved flat retries")
        mdp, library, _, _, _ = make_tracking(args, configured, Path(args.motion_config))
        seed_policy(args, mdp, library, receipt["nominal"]["controller"])

    run(args, app, time.monotonic(), simulation_api=(tracking, launch, make_sim))


def verify_checkpoint(checkpoint, reference, parity):
    settings = checkpoint["args"]
    if settings["task"] != "go2" or settings["reference_sha256"] != reference or settings["dynamics_sha256"] != parity:
        raise ValueError("Checkpoint dynamics or single-motion reference identity changed")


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
        evaluate(args, env, mdp, library, ck, options)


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
        env_spacing=7., obs_mode="relative_orientation", reset_noise=False, friction_range=(.9, 1.1),
        joint_offset_range=0., com_offset_range=(0., 0., 0.), max_minutes=0., stop_file=None,
        buffer_steps=1000 if n == 4096 else 256, utd=.4, horizon=32, goal_frames=10, hist=10,
        wm_window=8, wm_batches=10 if n == 4096 else 2, wm_batch=min(n * 2, 2048), pi_batch=min(n * 2, 4096),
        lr=2e-4, gamma=.99, lam=.95, action_noise=.1, action_limit=4., bounded_critic=True,
        critic_epochs=5, critic_minibatches=4, no_critic=False, warmup_steps=64,
        wm_only_iters=options.wm_only_iters, lr_decay_iters=options.lr_decay_iters,
        ckpt_every=options.checkpoint_every, log_every=min(25, steps), amp="bf16", compile=options.compile,
        allow_tf32=True, keep_optimizer_checkpoints=False, dynamics_sha256=digest(options.parity),
        reference_sha256=digest(options.motion_config.with_suffix(".csv")),
        bootstrap_reference=options.bootstrap_reference, initialization=None)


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
    sub.add_argument("--resume", type=Path)
    sub.add_argument("--checkpoint-every", type=int, default=250)
    sub.add_argument("--wm-only-iters", type=int, default=500)
    sub.add_argument("--iterations", type=int, required=True)
    sub.add_argument("--lr-decay-iters", type=int, default=10000)
    sub.add_argument("--seed", type=int, default=1)
    sub.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    sub.add_argument("--bootstrap-reference", action="store_true")
    sub = commands.choices["rollout"]
    for field in ("parity", "checkpoint", "threshold-file"):
        sub.add_argument(f"--{field}", type=Path, required=True)
    sub.add_argument("--seed", type=int, required=True)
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
