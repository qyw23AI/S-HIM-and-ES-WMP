"""Record nominal closed-loop SuperMimic rollouts and their physical screening evidence.

--- [教学导读] ---
50 Hz 的关节、机身和足端状态用于 AMP 与回放。触地、滑移、限位和力矩在 200 Hz 核验，
避免漏掉两个控制采样之间的撞击。
"""

from collections import Counter
from pathlib import Path

import numpy as np

from graduation.experiments.go2_amp_approach import FIRST_RISER_X
from graduation.experiments.go2_amp_quality import check_motion, full_cycles, shortlist, write_candidate
from graduation.experiments.go2_amp_references import JOINTS, LEGS, MOTIONS, digest, write_json


def evaluate(args, env, mdp, library, checkpoint, options):
    """Measure seeded independent reference starts without action noise or scene perturbations."""
    import torch
    import trackerLab.algorithms.supermimic.networks as networks
    from trackerLab.kinematics.supermimic.rotations import mat_to_quat

    motion = next(m for m in MOTIONS if m.id == options.motion_config.stem)
    settings = checkpoint["args"]
    networks.AMP_DTYPE = torch.bfloat16 if settings["amp"] == "bf16" else None
    policy = networks.Policy(mdp.obs_dim, mdp.kin.robot.goal_frame_dim * settings["goal_frames"],
                             hist=settings["hist"], num_joints=len(JOINTS), action_limit=settings["action_limit"])
    policy.load_state_dict(checkpoint["pi"])
    policy.to(args.device).eval()
    rng = torch.Generator(device=args.device).manual_seed(options.seed)
    starts = torch.randperm(min(29, library.num_frames - 47), generator=rng, device=args.device)[:args.num_envs]
    if env.stair_approach:
        choices = torch.randperm(24, generator=rng, device=args.device) + 1
        starts = torch.cat((torch.zeros(1, dtype=torch.long, device=args.device), choices[:args.num_envs - 1]))
    if len(starts) != args.num_envs:
        raise ValueError("Nominal batch exceeds the number of distinct reference start frames")
    env.reset(frame_ids=starts)
    view = env.robot.root_physx_view
    materials = view.get_material_properties()
    if not torch.all((materials[..., :2] == 1.) | (materials[..., :2] == 0.)) or not torch.all(materials[..., 2] == 0.):
        raise RuntimeError("Common dynamics mismatch after nominal reset")
    robot = env.robot.data
    ordered_feet = [env.robot.body_names.index(f"{leg}_foot") for leg in LEGS]
    contact_feet = [env.contacts.body_names.index(f"{leg}_foot") for leg in LEGS]
    other_bodies = [i for i in range(len(env.contacts.body_names)) if i not in contact_feet]
    body_weight = view.get_masses().sum(-1).to(args.device) * 9.81
    efforts = robot.joint_effort_limits[:, env.joint_ids]
    limits = robot.joint_pos_limits[:, env.joint_ids]
    original_update = env.scene.update
    subsamples = []

    def measure(dt):
        original_update(dt)
        foot_pos = robot.body_link_pos_w[:, ordered_feet] - env.env_origins[:, None, :]
        forces = env.contacts.data.net_forces_w
        feet_forces = forces[:, contact_feet]
        effort = robot.applied_torque[:, env.joint_ids]
        vel = robot.joint_vel[:, env.joint_ids]
        q = robot.joint_pos[:, env.joint_ids]
        body_rotation = robot.projected_gravity_b
        saturation = effort.abs() / efforts >= .995
        hard_limit = ((q < limits[..., 0] - .002) | (q > limits[..., 1] + .002)).any(dim=-1)
        parts = (feet_forces.norm(dim=-1).amax(dim=-1) / body_weight,
                 forces[:, other_bodies].norm(dim=-1).amax(dim=-1),
                 torch.acos((-body_rotation[:, 2]).clamp(-1, 1)), hard_limit,
                 (effort * vel).abs().sum(dim=-1))
        subsamples.append({"substep": torch.stack(parts, -1), "saturated": saturation,
            "support": feet_forces[..., 2].clone(), "foot_physics": foot_pos,
            "slip": robot.body_link_lin_vel_w[:, ordered_feet, :2].norm(dim=-1), "torque": effort.clone(),
            "foot_force": feet_forces.clone()})

    def sample_state(state):
        p, rotation, _, _, q, qd = state
        quat = mat_to_quat(rotation)[:, [1, 2, 3, 0]]
        inverse = rotation.transpose(-1, -2)
        feet = robot.body_link_pos_w[:, ordered_feet] - robot.root_link_pos_w[:, None, :]
        foot_b = (inverse[:, None] @ feet.unsqueeze(-1)).squeeze(-1).flatten(1)
        # [教学] 原 HIMLoco wmp30 的根速度采用质心线速度，在机身姿态下表达。
        linear = (inverse @ robot.root_com_lin_vel_w.unsqueeze(-1)).squeeze(-1)
        angular = (inverse @ robot.root_com_ang_vel_w.unsqueeze(-1)).squeeze(-1)
        ref = library.ref_state(env.f)
        return {"frames": torch.cat((p, quat, q, foot_b, linear, angular, qd), -1),
                "reference": torch.cat((ref[0], ref[4]), -1)}

    def record(state, terminated):
        data = sample_state(state)
        data.update({key: torch.stack([row[key] for row in subsamples], dim=1) for key in subsamples[0]})
        data["terminated"] = terminated.clone()
        data["reset"] = (env.ep_step == 0).clone()
        data["assist"] = torch.full_like(terminated, bool(
            env.robot.instantaneous_wrench_composer.active or env.robot.permanent_wrench_composer.active))
        return {key: value.cpu().numpy() for key, value in data.items()}

    env.scene.update = measure
    history = None
    rows = []
    # [教学] 结束后的环境可以继续物理 step 以保持批处理尺寸，下面按实际结束帧裁掉。
    with torch.inference_mode():
        for _ in range(library.num_frames - 1):
            state = env.state()
            obs = mdp.obs(state, env.a_prev, env.xi, env.f)
            h = settings["hist"]
            history = obs.unsqueeze(1).repeat(1, h, 1) if history is None else torch.cat(
                (history[:, 1:], obs.unsqueeze(1)), dim=1)
            action = policy(history, library.goal(env.f, settings["goal_frames"]))
            subsamples.clear()
            transition = env.step(action)
            rows.append(record(env.state(), transition["terminated"]))
            env.f = torch.minimum(env.f, library.clip_end[0] - 1)
            if bool(env.done_eval.all()):
                break
    env.scene.update = original_update
    if not env.done_eval.all():
        raise RuntimeError("Evaluation exceeded the reference length")
    collected = {key: np.stack([row[key] for row in rows], axis=1) for key in rows[0]}
    lengths = env.ep_step.cpu().tolist()
    checkpoint_hash = digest(options.checkpoint)
    output = Path(options.output)
    qualified, trials = [], []
    discarded = Counter()
    for i, start in enumerate(starts.cpu().tolist()):
        data = {key: values[i, :lengths[i]] for key, values in collected.items()}
        metrics = check_motion(motion, data, options.thresholds, approach=env.stair_approach)
        trials.append({"start_frame": start, **metrics})
        discarded.update(metrics["failures"])
        if options.filtered and metrics["passed"]:
            if env.stair_approach:
                flight = np.flatnonzero(data["frames"][:, 0] >= FIRST_RISER_X - .04)
                data = {key: values[flight[0]:] for key, values in data.items()}
            cut, signature = full_cycles(data)
            if cut is None:
                discarded["incomplete_gait_cycles"] += 1
                continue
            clip_thresholds = {**options.thresholds, "min_control_frames": 36}
            metrics = check_motion(motion, cut, clip_thresholds, approach=env.stair_approach, full_course=False)
            if not metrics["passed"]:
                discarded.update(f"cropped_{reason}" for reason in metrics["failures"])
                continue
            provenance = {"motion": motion.id, "checkpoint_sha256": checkpoint_hash, "iteration": checkpoint["iteration"],
                "seed": options.seed, "start_frame": start, "reference_sha256": settings["reference_sha256"],
                "dynamics_sha256": settings["dynamics_sha256"], "thresholds_sha256": options.thresholds_sha256,
                "stair_approach": env.stair_approach}
            name = write_candidate(options.filtered, cut, signature, metrics, provenance)
            qualified.append({"id": name, **provenance, "metrics": metrics})
    scores = np.asarray([row["ranking"] for row in trials if row["passed"]])
    fraction = len(scores) / len(trials)
    kept = shortlist(options.filtered, qualified, options.thresholds["cycle_duplicate_rad"]) if options.filtered else []
    report = {"motion": motion.id, "iteration": checkpoint["iteration"], "seed": options.seed,
        "checkpoint_sha256": checkpoint_hash, "thresholds_sha256": options.thresholds_sha256,
        "pass_fraction": fraction, "passed": fraction >= options.thresholds["min_pass_fraction"],
        "ranking": [-fraction, *np.median(scores, axis=0).tolist()] if len(scores) else [-fraction],
        "trials": trials, "rejections": dict(discarded), "new_qualifying_candidates": len(qualified),
        "retained": [row["id"] for row in kept], "nominal_material_range": env.contract["friction_interval"],
        "stair_geometry": env.contract.get("stair_geometry")}
    write_json(output, report)
    return report
