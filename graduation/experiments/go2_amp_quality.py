"""Filter measured Go2 tracking rollouts and retain a bounded review shortlist.

--- [教学导读] ---
先按物理安全与动作完成度筛选，再按滑移、冲击、摆动和平顺性排名。跟踪奖励不参与门控。
"""

from pathlib import Path
from tempfile import NamedTemporaryFile
import json

import numpy as np

from graduation.experiments.go2_amp_approach import FIRST_RISER_X, STAIR_TOP, levels
from graduation.experiments.go2_amp_references import DT, EDGE, TREAD, digest, write_json


DEFAULT_THRESHOLDS = {
    "min_pass_fraction": .75, "min_control_frames": 45, "max_side_speed_m_s": .16,
    "max_speed_error_m_s": .20, "max_cross_track_m": .28, "max_joint_rmse_rad": .45,
    "max_root_rmse_m": .42, "max_contact_slip_m_s": .34, "max_impact_bodyweights": 8.,
    "max_saturation_fraction": .15, "max_saturation_run_s": .10, "max_tilt_rad": .72,
    "max_nonfoot_force_n": 20., "min_stair_levels": 3, "min_stair_height_scale": .68,
    "cycle_duplicate_rad": .035,
}


def supported_levels(p, loaded, riser, *, approach=False):
    """Find measured tread levels supported by each foot, away from an edge ambiguity.

    --- [教学导读] ---
    脚球接触台阶立面时力传感器也会有信号，因此要求球心高度接近实测踏面加脚球半径，
    且 X 距边缘至少 1 cm。仅在向上支撑力有效时计为登上该级。
    """
    level = np.floor((p[..., 0] - EDGE) / TREAD).astype(np.int32)
    inside = (p[..., 0] - EDGE - level * TREAD)
    surface = (levels(level) if approach else level) * riser
    matched = loaded & (abs(p[..., 2] - (surface + .022)) < .032) & (inside > .01) & (inside < TREAD - .01)
    if approach:
        matched &= (level >= 1) & (level <= STAIR_TOP)
    return level, matched


def consecutive_support(level, matched):
    """Count the longest ascending tread-number sequence actually supported by all four feet."""
    level, matched = (values.reshape(-1, 4) for values in (level, matched))
    per_foot = []
    for i in range(4):
        numbers, count = np.unique(level[:, i][matched[:, i]], return_counts=True)
        per_foot.append({int(number): int(np.flatnonzero(matched[:, i] & (level[:, i] == number))[1])
                         for number, steps in zip(numbers, count) if steps >= 2})
    shared = sorted(set.intersection(*(set(foot) for foot in per_foot)))
    best, run = 0, 0
    for before, now in zip([None, *shared], shared):
        advance = before is not None and now == before + 1 and all(foot[now] > foot[before] for foot in per_foot)
        run = run + 1 if advance else 1
        best = max(best, run)
    return best


def ascent_clearance(data, riser):
    """Inspect each post-entry riser in world coordinates at physics frequency.

    --- [教学导读] ---
    首级豁免只由地形编号决定，裁剪不能改变编号。球心距立面约一个半径且低于上沿时，
    向后的接触力说明脚正在顶墙。另在越过棱边时插值检查球底净空，避免高速跨越漏检。
    以越阶前 0.2 秒内的小腿关节屈曲变化检查收腿，排除仅靠身体整体抬升通过的情况。
    """
    p = data["foot_physics"]
    force = data.get("foot_force")
    if force is None or force.shape != p.shape or not np.isfinite(force).all() or not np.isfinite(p).all():
        return {}, ["missing_ascent_evidence"]
    x, _, z = p.reshape(-1, 4, 3).transpose(2, 0, 1)
    fx = force.reshape(-1, 4, 3)[..., 0]
    knee = -data["frames"][:, 9:19:3]
    hits = np.zeros(4, dtype=int)
    previous = np.zeros(4, dtype=bool)
    repeated = np.zeros(4, dtype=bool)
    longest = 0
    low = stiff = 0
    for level in range(2, STAIR_TOP + 1):
        edge, top = EDGE + level * TREAD, level * riser
        contact = ((x >= edge - .026) & (x < edge) & (z <= top) & (z >= top - riser)
                   & (fx < -10.))
        # [教学] 同一足相邻两级重复撞墙或在一级累计顶墙至少 100 ms 才拒绝，短促擦碰只记录。
        counts = contact.sum(axis=0)
        hits += counts
        longest = max(longest, int(counts.max()))
        touched = counts > 0
        repeated |= previous & touched
        previous = touched
        for i, leg in zip(*np.where((x[:-1] < edge) & (x[1:] >= edge))):
            alpha = (edge - x[i, leg]) / (x[i + 1, leg] - x[i, leg])
            height = z[i, leg] + alpha * (z[i + 1, leg] - z[i, leg])
            low += int(height < top + .022)
            # [教学] 控制帧为子步末状态，只使用过棱前已完成的帧。
            end = (i + 1) // p.shape[1]
            window = knee[max(0, end - 11):end, leg]
            if len(window) >= 3:
                stiff += int(window[-1] - window.min() < .05)
    metrics = {"riser_hit_substeps_FL_FR_RL_RR": hits.tolist(), "low_crossings": low,
               "repeated_riser_legs": np.flatnonzero(repeated).tolist(),
               "max_riser_contact_per_level_ms": longest * 5,
               "unflexed_crossings": stiff}
    return metrics, [key for key, count in (("riser_collision", repeated.any() or longest >= 20),
                     ("low_crossing", low > 1), ("unflexed_crossing", stiff > 1)) if count]


def check_motion(motion, data, thresholds, *, approach=False, full_course=True):
    """Return independent physical and tracking metrics for one uninterrupted rollout."""
    q, p = data["frames"][:, 7:19], data["frames"][:, :3]
    if len(p) < thresholds["min_control_frames"] or not all(np.isfinite(v).all() for v in data.values()):
        return {"passed": False, "failures": ["too_short_or_nonfinite"]}
    sampled = len(p) - 1
    target = np.asarray([motion.vx, motion.vy])
    axis = target / np.linalg.norm(target)
    across = axis[::-1] * [-1, 1]
    travel = p[-1, :2] - p[0, :2]
    velocity = travel / (sampled * DT)
    roll = data["substep"]
    use = data["support"] > 8
    slip = data["slip"][use]
    max_run = 0
    count = np.zeros(12, dtype=int)
    for saturated in data["saturated"].reshape(-1, 12):
        count = (count + 1) * saturated
        max_run = max(max_run, int(count.max()))
    metrics = {"speed_along_m_s": float(velocity @ axis), "side_speed_m_s": float(abs(velocity @ across)),
        "axis_speed_error_m_s": float(abs((velocity - target) @ axis)),
        "cross_track_m": float(np.max(np.abs((p[:, :2] - p[0, :2]) @ across))),
        "root_rmse_m": float(np.sqrt(np.mean(np.sum((p - data["reference"][:, :3]) ** 2, axis=1)))),
        "joint_rmse_rad": float(np.sqrt(np.mean((q - data["reference"][:, 3:]) ** 2))),
        "contact_slip_m_s": float(np.quantile(slip, .95)) if len(slip) else None,
        "impact_bodyweights": float(np.max(roll[..., 0])), "max_nonfoot_force_n": float(np.max(roll[..., 1])),
        "max_tilt_rad": float(np.max(roll[..., 2])), "saturation_fraction": float(data["saturated"].mean()),
        "saturation_run_s": max_run * .005, "body_sway_rad_s": float(np.sqrt(np.mean(data["frames"][:, 34:37]**2))),
        "joint_jerk_rms_rad_s3": float(np.sqrt(np.mean(np.diff(q, n=3, axis=0)**2)) / DT**3),
        "joules_per_m": float(np.sum(roll[..., 4]) * .005 / max(.05, np.linalg.norm(travel))),
        "actual_rise_m": float(p[-1, 2] - p[0, 2])}

    failures = []
    if data["terminated"].any() or data["reset"].any() or data["assist"].any():
        failures.append("termination_reset_or_assistance")
    if (roll[..., 3] > 0).any():
        failures.append("joint_hard_limit")
    for key, maximum in (
        ("axis_speed_error_m_s", "max_speed_error_m_s"), ("cross_track_m", "max_cross_track_m"),
        ("side_speed_m_s", "max_side_speed_m_s"), ("root_rmse_m", "max_root_rmse_m"),
        ("joint_rmse_rad", "max_joint_rmse_rad"), ("contact_slip_m_s", "max_contact_slip_m_s"),
        ("impact_bodyweights", "max_impact_bodyweights"), ("max_nonfoot_force_n", "max_nonfoot_force_n"),
        ("max_tilt_rad", "max_tilt_rad"), ("saturation_fraction", "max_saturation_fraction"),
        ("saturation_run_s", "max_saturation_run_s"),
    ):
        if metrics[key] is None or metrics[key] > thresholds[maximum]:
            failures.append(key)
    if metrics["speed_along_m_s"] <= 0:
        failures.append("movement_direction")
    if motion.riser:
        level, matched = supported_levels(data["foot_physics"], use, motion.riser, approach=approach)
        consecutive = consecutive_support(level, matched)
        metrics["consecutive_supported_levels_all_feet"] = int(consecutive)
        if consecutive < thresholds["min_stair_levels"]:
            failures.append("consecutive_stair_support")
        required = thresholds["min_stair_levels"] * abs(motion.riser) * thresholds["min_stair_height_scale"]
        if metrics["actual_rise_m"] * np.sign(motion.riser) < required:
            failures.append("stair_rise_or_direction")
        if np.any(np.abs(data["foot_physics"][..., 1]) >= .95):
            failures.append("stair_flight_exit")
        if approach and motion.riser > 0:
            clearance, violations = ascent_clearance(data, motion.riser)
            metrics.update(clearance)
            failures.extend(violations)
        if approach and full_course:
            metrics["approach_start_x_m"], metrics["course_end_x_m"] = float(p[0, 0]), float(p[-1, 0])
            if p[0, 0] > FIRST_RISER_X - .60 or p[-1, 0] < 1.62:
                failures.append("launch_platform_to_stair_goal")

    metrics["passed"], metrics["failures"] = not failures, failures
    if not failures:
        metrics["ranking"] = [metrics["contact_slip_m_s"] / .34 + metrics["impact_bodyweights"] / 8
                              + metrics["body_sway_rad_s"] / 1.5 + metrics["joint_jerk_rms_rad_s3"] / 16000,
                              metrics["root_rmse_m"] + metrics["joint_rmse_rad"], metrics["joules_per_m"]]
    return metrics


def full_cycles(data, *, period_frames=None, leg=0):
    """Crop to complete, physically observed gait cycles between repeated touchdowns of one leg.

    --- [教学导读] ---
    周期平地参考给出步频先验。允许实测周期偏离四分之一，取最长的连续同相落脚段，
    避免把摆动中的短暂擦地或最后半步当成周期边界。原始采样时钟与关节状态保持实测值。
    """
    loaded = (data["support"][..., leg] > 8).sum(axis=1) >= 2
    touchdowns = np.flatnonzero(~loaded[:-1] & loaded[1:]) + 1
    # [教学] 制动颤振可在几毫秒内多次改变受力。间隔过短的信号不算一个支撑周期。
    onsets = []
    for step in touchdowns:
        if not onsets or step - onsets[-1] >= 9:
            onsets.append(int(step))
    if period_frames is not None:
        gaps = np.diff(onsets)
        breaks = np.flatnonzero(np.abs(gaps - period_frames) > period_frames * .25) + 1
        touchdowns = max(np.split(np.asarray(onsets, dtype=int), breaks), key=len)
    else:
        touchdowns = onsets
    if len(touchdowns) < 3 or touchdowns[-1] - touchdowns[0] < 35:
        return None, None
    start, end = touchdowns[0], touchdowns[-1]
    cropped = {key: values[start:end + 1] for key, values in data.items()}
    q = data["frames"][start:touchdowns[1] + 1, 7:19]
    coordinate = np.linspace(0., 1., len(q))
    signature = np.stack([np.interp(np.arange(32) / 32, coordinate, joint) for joint in q.T], axis=1)
    return cropped, signature


def write_candidate(directory, data, signature, metrics, provenance):
    """Commit a reconstructible measured rollout and its physical evidence as one file."""
    with NamedTemporaryFile(dir=directory, delete=False) as temporary:
        np.savez_compressed(temporary, **data, cycle_signature=signature,
                            record=json.dumps({**provenance, "metrics": metrics}, allow_nan=False))
    path = Path(temporary.name)
    name = digest(path)
    path.replace(directory / f"{name}.npz")
    return name


def shortlist(directory, candidates, duplicate_threshold):
    """Merge a completed batch with the incumbent shortlist and atomically publish the new index."""
    index = directory / "index.json"
    previous = json.loads(index.read_text())["candidates"] if index.exists() else []
    entries = {entry["id"]: entry for entry in previous + candidates}
    ranked = sorted(entries.values(), key=lambda entry: (entry["metrics"]["ranking"], entry["id"]))
    kept, signatures = [], []
    for entry in ranked:
        path = directory / f"{entry['id']}.npz"
        with np.load(path, allow_pickle=False) as data:
            signature = data["cycle_signature"]
        if any(min(np.sqrt(np.mean((np.roll(signature, phase, axis=0) - other)**2)) for phase in range(len(signature)))
               < duplicate_threshold for other in signatures):
            continue
        signatures.append(signature)
        kept.append(entry)
        if len(kept) == 3:
            break
    write_json(index, {"candidates": kept})
    retained = {entry["id"] for entry in kept}
    for path in directory.glob("*.npz"):
        if path.stem not in retained:
            path.unlink()
    return kept
