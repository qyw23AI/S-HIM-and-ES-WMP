"""Define Go2 native replay suites and summarize paired-trial measurements.

--- [教学导读] ---
标准套件冻结原来的五个场景。扩展套件只增加速度和台阶高度，沿用 16 个配对起点、
前两秒舍弃和 10 N 承重阈值，便于旧结果与扩展结果一起读。
"""

from collections import Counter
import json
from statistics import mean

import numpy as np


FLAT_SPEEDS = (0.3, 0.6, 0.8, 1.2, 1.5)
STAIR_SPEEDS = (0.6, 0.8, 1.0)
STAIR_HEIGHTS = (0.065, 0.085, 0.1, 0.12, 0.14, 0.16, 0.18, 0.20)
STANDARD_CASES = ((0.3, 0.0), (0.6, 0.0), (0.8, 0.0), (0.6, 0.065), (0.6, 0.085))
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def suite_cases(suite, stair_speed=None):
    """Return the ordered (command m/s, riser m) cases for one replay suite.

    --- [教学导读] ---
    默认标准档仍含两种 0.6 m/s 楼梯。扩展档把八种梯高与三种指令做完整交叉，
    所有速度同时用同一台阶几何。指定单档速度时，只覆盖楼梯部分。
    """
    if suite not in ("standard", "extended"):
        raise ValueError(f"Unknown replay suite: {suite}")
    if stair_speed is not None and stair_speed not in STAIR_SPEEDS:
        raise ValueError(f"Unsupported stair speed: {stair_speed}")
    if suite == "standard" and stair_speed is None:
        return STANDARD_CASES
    flat = FLAT_SPEEDS if suite == "extended" else FLAT_SPEEDS[:3]
    heights = STAIR_HEIGHTS if suite == "extended" else STAIR_HEIGHTS[:2]
    speeds = (stair_speed,) if stair_speed is not None else STAIR_SPEEDS
    return tuple((v, 0.0) for v in flat) + tuple((v, h) for h in heights for v in speeds)


def case_name(speed, height):
    """Return the stable key for a scene in the gait report."""
    return f"{speed:g}mps_{height * 100:g}cm"


def _corr(left, right):
    if np.std(left) < 1e-5 or np.std(right) < 1e-5:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def read_replay(directory):
    """Read legacy or current native trials under the original gait conventions.

    --- [教学导读] ---
    保留原来的足端顺序、回合裁剪和中位数汇总。旧记录的 max_x 从车道原点量起，
    补算前移量时减去配对起始偏置；新回放直接记录各起点的实际位移。
    """
    trials = json.loads((directory / "trials.json").read_text())
    with np.load(directory / "gait_trace.npz") as data:
        trace = data["trace"]
        if not np.isfinite(trace).all():
            raise ValueError(f"Non-finite trace: {directory}")
        order = [list(data["foot_names"]).index(name) for name in FEET]
        dt = float(data["dt_s"])
    if len(trials) != 16:
        raise ValueError(f"Expected 16 paired trials in {directory}")
    foot_z = trace[:, :, 4:16].reshape(*trace.shape[:2], 4, 3)[:, :, order, 2]
    contact = trace[:, :, 16:28].reshape(*trace.shape[:2], 4, 3)[:, :, order, 2] > 10
    reps = []
    for index, trial in enumerate(trials):
        segment = slice(100, trial["steps"])
        z, on = foot_z[segment, index], contact[segment, index]
        if len(z) <= 20:
            continue
        fl, fr, rl, rr = z.T
        front, d1, d2 = _corr(fl, fr), _corr(fl, rr), _corr(fr, rl)
        swing = (z - 0.022)[~on]
        reps.append(
            dict(
                vx=float(np.mean(trace[segment, index, 3])),
                flight_frac=float(np.mean(~on.any(axis=1))),
                front_leg_sync=front,
                diag_corr=None if d1 is None or d2 is None else (d1 + d2) / 2,
                diag_gap=None if d1 is None or d2 is None else abs(d1 - d2),
                touchdown_hz=float(np.mean(np.sum(~on[:-1] & on[1:], axis=0)) / ((len(on) - 1) * dt)),
                swing_p95_m=float(np.percentile(swing, 95)) if len(swing) else None,
            )
        )
    metrics = {}
    for key in reps[0] if reps else ():
        values = [r[key] for r in reps]
        metrics[key] = float(np.median(values)) if len(values) >= 8 and None not in values else None
    outcomes = Counter(t["outcome"] for t in trials)
    furthest = [
        t.get("max_forward_displacement_m", max(0.0, t["max_x"] - (t["start"] // 2) * 0.035)) for t in trials
    ]
    return dict(
        metrics=metrics,
        valid_replays=len(reps),
        outcomes=outcomes,
        first_tread=sum(t["all_feet_supported"].get("1", False) for t in trials),
        passes=outcomes["pass"],
        max_forward_displacement_m=max(furthest),
        median_max_forward_displacement_m=float(np.median(furthest)),
        source=str(directory),
    )


def _standard_gates(standard):
    def threshold(metrics, key, check):
        value = metrics.get(key)
        return value is not None and check(value)

    low, mid, high = (standard[v, 0.0]["metrics"] for v in FLAT_SPEEDS[:3])
    stairs = [standard[0.6, h]["passes"] for h in STAIR_HEIGHTS[:2]]
    first = [standard[0.6, h]["first_tread"] for h in STAIR_HEIGHTS[:2]]
    gates = dict(
        low_speed=threshold(low, "vx", lambda v: v > 0.24),
        mid_speed=threshold(mid, "vx", lambda v: 0.54 <= v <= 0.66),
        flight=all(threshold(m, "flight_frac", lambda v: v < 0.05) for m in (mid, high)),
        front_sync=all(threshold(m, "front_leg_sync", lambda v: v < 0.35) for m in (mid, high)),
        diagonal_corr=all(threshold(m, "diag_corr", lambda v: v > 0.75) for m in (mid, high)),
        diagonal_balance=all(threshold(m, "diag_gap", lambda v: v < 0.20) for m in (mid, high)),
        touchdown_frequency=all(threshold(m, "touchdown_hz", lambda v: 1.8 <= v <= 2.8) for m in (mid, high)),
        clearance=all(threshold(m, "swing_p95_m", lambda v: v >= 0.06) for m in (mid, high)),
        both_stairs_nonzero=all(stairs),
    )
    return dict(
        gates=gates,
        stairs=stairs,
        first_tread=first,
        mean_energy_nj_per_decision=mean(d["energy_nj_per_decision"] for d in standard.values()),
    )


def summarize_cases(cases):
    """Keep standard gates and their energy average independent of extended cases.

    --- [教学导读] ---
    老字段中五场景能耗和门槛的分母不变。新增场景单独报告，避免历史分数随档位增加而变化。
    """
    standard = {case: cases[case] for case in STANDARD_CASES if case in cases}
    extended = set(suite_cases("extended"))
    result = dict(
        standard_complete=len(standard) == len(STANDARD_CASES),
        extended_complete=extended.issubset(cases),
        extended_cases_completed=len(extended.intersection(cases)),
        extended_cases_total=len(extended),
        trials={case_name(*case): scenario for case, scenario in sorted(cases.items())},
    )
    if result["standard_complete"]:
        result.update(_standard_gates(standard))
    return result
