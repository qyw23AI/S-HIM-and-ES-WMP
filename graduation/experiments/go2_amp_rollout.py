"""Record nominal closed-loop SuperMimic rollouts and their physical screening evidence.

--- [教学导读] ---
50 Hz 的关节、机身和足端状态用于 AMP 与回放。触地、滑移、限位和力矩在 200 Hz 核验，
避免漏掉两个控制采样之间的撞击。
"""

from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from graduation.experiments.go2_amp_approach import FIRST_RISER_X
from graduation.experiments.go2_amp_quality import check_motion, full_cycles, shortlist, write_candidate
from graduation.experiments.go2_amp_references import DT, JOINTS, LEGS, MOTIONS, digest, write_json
from graduation.rl.amp_motions.common import synthesize_omni


FLAT_GOAL_BOUNDARY = "cyclic_flat_lookahead_v1"
LONG_STEPS = round(20 / DT)


def long_flat_library(library, kin, device, options, width, *, training=False):
    """Extend the verified four-period input with continuous root translation.

    --- [教学导读] ---
    周期拼接仅作用于策略参考。每周期累加机身平移，仿真与观测历史全程连续。
    预留随机起点和未来目标窗口，避免最后一次控制再次遇到静止填充。
    """
    if not options.motion_config.stem.startswith("F") or options.cyclic_flat_goals:
        raise ValueError("Select long flat evaluation alone for a periodic flat motion")
    source = np.loadtxt(options.motion_config.with_suffix(".csv"), delimiter=",")
    period, remainder = divmod(len(source) - 1, 4)
    if remainder or period < 2 or len(source) != library.num_frames:
        raise ValueError("Expected four complete periods")
    index = np.arange(LONG_STEPS + 1 + (0 if training else 29 + width))
    rows = source[index % period].copy()
    rows[:, :2] += (index // period)[:, None] * (source[-1, :2] - source[0, :2]) / 4
    if not np.allclose(rows[:len(source)], source, rtol=0, atol=1e-6):
        raise ValueError("Flat source is not periodic")
    path = options.cache / "continuous_reference.csv"
    np.savetxt(path, rows, delimiter=",", fmt="%.10f")
    options.period_frames = period
    return type(library)([str(path)], kin, device, src_fps=1 / DT)


def eligible_long_episode(metrics, steps):
    """Require a full safe rollout, with accumulated drift checked again on each cut.

    --- [教学导读] ---
    长距离累计位置误差由全程报告原样记录。它只影响整段判定，短片段仍需逐项通过
    原始门槛。任何触地、姿态、终止或速度异常均淘汰整个回合。
    """
    return steps == LONG_STEPS and set(metrics["failures"]) <= {"cross_track_m", "root_rmse_m"}


def stable_window(motion, data, thresholds, period):
    """Choose a scored continuous eight-stride window after two seconds of settling.

    --- [教学导读] ---
    以实测左前足着地为起点，选取约四秒的稳定区间。只用真实步态周期，
    保留绝对采样位置与原始运动速度，拒绝重置、跌倒和异常接触。
    """
    stance = (data["support"][:, :, 0] > 8).sum(1) >= 2
    starts = np.flatnonzero(~stance[:-1] & stance[1:]) + 1
    starts = starts[starts >= round(2 / DT)]
    best = None
    for i, start in enumerate(starts[:-8]):
        end = starts[i + 8]
        if np.any(np.abs(np.diff(starts[i:i + 9]) - period) > period * .25):
            continue
        window = {key: value[start - 1:end + 1] for key, value in data.items()}
        cut, signature = full_cycles(window, period_frames=period)
        if cut is None or len(cut["frames"]) != end - start + 1:
            continue
        metrics = check_motion(motion, cut, thresholds)
        if metrics["passed"] and (best is None or metrics["ranking"] < best[0]):
            best = (metrics["ranking"], cut, signature, [int(start + 1), int(end + 1)])
    return best[1:] if best else (None, None, None)


def flat_goal_lookahead(motion, library, kin, device, reference, cache, width):
    """Continue periodic flat reference goals beyond the scored episode boundary.

    --- [教学导读] ---
    原始平地参考以完整小跑周期结束，末帧仍然有前进速度。把后续目标填成静止会让
    策略在截断前突然刹车并侧翻。只补策略看到的未来目标，保持打分长度、真实轨迹、
    回合起点、参考误差基准和筛选阈值一致。
    """
    import torch

    extension = next(
        frames[:, :19] for name, _, _, frames in synthesize_omni(
            DT, base_height=.30, cycles=5, robot="go2") if name == motion.source
    )
    original = np.loadtxt(reference.with_suffix(".csv"), delimiter=",")
    if (len(original) != library.num_frames or len(extension) < len(original) + width or
            not np.allclose(extension[:len(original)], original, rtol=0, atol=1e-9)):
        raise RuntimeError("Reference snapshot changed while computing periodic flat goals")
    extension_path = cache / "flat_goal_lookahead.csv"
    np.savetxt(extension_path, extension, delimiter=",", fmt="%.10f")
    extended = type(library)([str(extension_path)], kin, device, src_fps=1 / DT)
    offsets = torch.arange(1, width + 1, device=device)
    end = library.num_frames - 1

    def goal(frames):
        original_goals = library.goal(frames, width).reshape(len(frames), width, -1)
        extended_goals = extended.goal(frames, width).reshape_as(original_goals)
        out_of_range = frames[:, None] + offsets > end
        return torch.where(out_of_range[..., None], extended_goals, original_goals).flatten(1)

    return goal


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
    width = settings["goal_frames"]
    goal_boundary = "hold_final_pose"
    period_frames = None
    lookahead = partial(library.goal, K=width)
    long_flat = getattr(options, "long_flat", False)
    if long_flat:
        period_frames = options.period_frames
        goal_boundary = "continuous_flat_20s_v1"
        env.max_episode_steps = LONG_STEPS
    if getattr(options, "cyclic_flat_goals", False):
        if motion.riser:
            raise ValueError("Cyclic goal continuation requires a periodic flat motion")
        goal_boundary = FLAT_GOAL_BOUNDARY
        lookahead = flat_goal_lookahead(
            motion, library, mdp.kin, args.device, options.motion_config, options.cache, width)
        # [教学] 已逐帧校验的周期平地参考包含四个完整周期和一个重复的终点。
        period_frames = (library.num_frames - 1) / 4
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
            action = policy(history, lookahead(env.f))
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
        trials.append({"start_frame": start, "steps": lengths[i], **metrics})
        discarded.update(metrics["failures"])
        eligible = eligible_long_episode(metrics, lengths[i]) if long_flat else metrics["passed"]
        if options.filtered and eligible:
            if env.stair_approach:
                flight = np.flatnonzero(data["frames"][:, 0] >= FIRST_RISER_X - .04)
                data = {key: values[flight[0]:] for key, values in data.items()}
            interval = None
            if long_flat:
                cut, signature, interval = stable_window(motion, data, options.thresholds, period_frames)
            else:
                cut, signature = full_cycles(data, period_frames=period_frames)
            anchor = 0
            if env.stair_approach and motion.riser > 0:
                # [教学] 同一段完整闭环可从不同腿落地开始截取，不移动关节数据和接触力的对应时刻。
                for leg in range(4):
                    trial, cycle = full_cycles(data, leg=leg)
                    if trial is None:
                        continue
                    verdict = check_motion(motion, trial, {**options.thresholds, "min_control_frames": 36},
                                           approach=True, full_course=False)
                    if verdict["passed"]:
                        cut, signature, anchor = trial, cycle, leg
                        break
            if cut is None:
                discarded["no_stable_window" if long_flat else "incomplete_gait_cycles"] += 1
                continue
            clip_thresholds = {**options.thresholds, "min_control_frames": 36}
            metrics = check_motion(motion, cut, clip_thresholds, approach=env.stair_approach, full_course=False)
            if not metrics["passed"]:
                discarded.update(f"cropped_{reason}" for reason in metrics["failures"])
                continue
            provenance = {"motion": motion.id, "checkpoint_sha256": checkpoint_hash, "iteration": checkpoint["iteration"],
                "seed": options.seed, "start_frame": start, "reference_sha256": settings["reference_sha256"],
                "dynamics_sha256": settings["dynamics_sha256"], "thresholds_sha256": options.thresholds_sha256,
                "stair_approach": env.stair_approach, "goal_boundary": goal_boundary,
                "reference_period_frames": period_frames}
            if env.stair_approach and motion.riser > 0:
                provenance["touchdown_leg"] = LEGS[anchor]
            if long_flat:
                provenance["episode_steps_inclusive"] = interval
                provenance["episode_failures"] = trials[-1]["failures"]
                provenance["continuous_reference_sha256"] = digest(options.cache / "continuous_reference.csv")
            name = write_candidate(options.filtered, cut, signature, metrics, provenance)
            qualified.append({"id": name, **provenance, "metrics": metrics})
    scores = np.asarray([row["ranking"] for row in trials if row["passed"]])
    fraction = len(scores) / len(trials)
    kept = shortlist(options.filtered, qualified, options.thresholds["cycle_duplicate_rad"]) if options.filtered else []
    report = {"motion": motion.id, "iteration": checkpoint["iteration"], "seed": options.seed, "goal_boundary": goal_boundary,
        "checkpoint_sha256": checkpoint_hash, "thresholds_sha256": options.thresholds_sha256,
        "pass_fraction": fraction, "passed": fraction >= options.thresholds["min_pass_fraction"],
        "ranking": [-fraction, *np.median(scores, axis=0).tolist()] if len(scores) else [-fraction],
        "trials": trials, "rejections": dict(discarded), "new_qualifying_candidates": len(qualified),
        "retained": [row["id"] for row in kept], "nominal_material_range": env.contract["friction_interval"],
        "stair_geometry": env.contract.get("stair_geometry")}
    write_json(output, report)
    return report
