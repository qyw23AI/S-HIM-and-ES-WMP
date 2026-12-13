"""Add a level launch platform and a continuous startup to each stair reference.

--- [教学导读] ---
历史片段从楼梯中间开始。这里把前几个虚拟台阶合并成平台，通过足端世界坐标重新求逆解，
使机器人从平地承重，再沿连续轨迹走到指定高度的台阶。历史片段保持原样。
"""

import json
from pathlib import Path
import shutil

import numpy as np

from graduation.experiments.go2_amp_references import ASSET_MJCF, DT, EDGE, JOINTS, LEGS, MOTIONS, TREAD, digest, write_json


APPROACH_FIRST = -6
APPROACH_LAST = 10
STAIR_TOP = 6
FIRST_RISER_X = EDGE + TREAD
STRIDE_FRAMES = 30
PREFIX_CYCLES = 4
START_POSITIONS = (1.14, .84, .54, .25, -.10, -1.20)


def levels(index):
    """Return tread numbers after flattening the approach and the top runout."""
    return np.clip(index, 0, STAIR_TOP)


def plan_view(riser):
    """Yield the exact box plan for the landing and the target-height stairs."""
    bottom = min(0., STAIR_TOP * riser) - .25
    blocks = ((APPROACH_FIRST, 1, 0), *((n, n + 1, n) for n in range(1, STAIR_TOP)),
              (STAIR_TOP, APPROACH_LAST + 1, STAIR_TOP))
    for first, end, level in blocks:
        top = level * riser
        yield first, (EDGE + (first + end) * TREAD / 2., 0., (top + bottom) / 2.), ((end - first) * TREAD, 2., top - bottom)


def approach_reference(source, riser, mjcf):
    """Retarget one signed-height gait to the launch platform and preserve its stair contacts."""
    import mujoco
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation, Slerp

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in JOINTS]
    qpos = model.jnt_qposadr[joints]
    bounds = model.jnt_range[joints].T
    feet = [model.geom(name).id for name in LEGS]

    def foot_pose(row, q):
        data.qpos[:7] = row[[0, 1, 2, 6, 3, 4, 5]]
        data.qpos[qpos] = q
        mujoco.mj_kinematics(model, data)
        return data.geom_xpos[feet].copy()

    prefix = []
    for cycle in range(-PREFIX_CYCLES, 0):
        preceding = source[:STRIDE_FRAMES].copy()
        preceding[:, [0, 2]] += cycle * np.array([TREAD, riser])
        prefix.append(preceding)
    rows = np.vstack((*prefix, source))
    feet_xyz = np.stack([foot_pose(row, row[7:]) for row in rows])
    count = len(rows)
    samples = np.arange(count)
    for leg in range(4):
        target = feet_xyz[:, leg]
        still = np.linalg.norm(np.diff(target, axis=0), axis=1) < 5e-5
        anchors = np.flatnonzero(np.r_[still, False] | np.r_[False, still])
        if anchors.size < 4:
            raise ValueError("The reference has no stationary world foothold anchors")
        level = np.floor((target[anchors, 0] - EDGE) / TREAD)
        correction = (levels(level) - level) * riser
        target[:, 2] += PchipInterpolator(anchors, correction)(samples.clip(anchors[0], anchors[-1]))
        # [教学] 新踏面可能改变摆动脚的净空。在摆动时绕开相邻梯级的球形包络，保持支撑锚点。
        x, z = target[:, 0], target[:, 2]
        tread = np.floor((x - EDGE) / TREAD)
        swing = np.abs(np.gradient(x, DT)) > .04
        radius = .024
        current = levels(tread) * riser
        next_top = levels(tread + 1) * riser
        last_top = levels(tread - 1) * riser
        forward = np.maximum(EDGE + (tread + 1) * TREAD - x - .014, 0.)
        backward = np.maximum(x - EDGE - tread * TREAD - .014, 0.)
        required = current + radius
        for distance, high in ((forward, next_top), (backward, last_top)):
            arc = np.sqrt(np.maximum(radius**2 - distance**2, 0.))
            required = np.where(distance < radius, np.maximum(required, high + arc), required)
        deficit = np.where(swing, np.maximum(required - z, 0.), 0.)
        padded = np.pad(deficit, 3, mode="edge")
        lift = np.maximum.reduce([padded[offset:offset + count] * (.5 + .5 * np.cos((offset - 3) * np.pi / 4))
                                  for offset in range(7)])
        target[:, 2] += np.where(swing, lift, 0.)

    x = rows[:, 0]
    blend = np.clip((x + .27) / .74, 0., 1.)
    blend = blend**2 * (3 - 2 * blend)
    rows[:, 2] = .30 * (1 - blend) + (rows[:, 2] - riser * np.minimum(x / TREAD, 0.)) * blend
    rows[:, 3:7] = Rotation.from_rotvec(Rotation.from_quat(rows[:, 3:7]).as_rotvec() * blend[:, None]).as_quat()
    max_error = 0.
    for row, target in zip(rows, feet_xyz):
        guess = np.clip(row[7:], bounds[0] + 1e-8, bounds[1] - 1e-8)
        solution = least_squares(lambda q: (foot_pose(row, q) - target).ravel(), guess,
                                 bounds=(bounds[0], bounds[1]), gtol=1e-11)
        row[7:] = solution.x
        max_error = max(max_error, float(np.abs(solution.fun).max()))
    if max_error > .008:
        raise ValueError(f"Unreachable launch-platform foot target: {max_error:.4f} m")
    clock = samples * DT
    # Ease the first 0.4 s from a stationary reference instead of spawning with full forward speed.
    transition = .4
    output_clock = np.arange(count + round(transition / (2 * DT))) * DT
    phase = np.where(output_clock < transition, output_clock**2 / (2 * transition),
                     output_clock - transition / 2).clip(0., clock[-1])
    numeric = [0, 1, 2, *range(7, 19)]
    output = np.empty((len(phase), 19))
    output[:, numeric] = PchipInterpolator(clock, rows[:, numeric], axis=0)(phase)
    output[:, 3:7] = Slerp(clock, Rotation.from_quat(rows[:, 3:7]))(phase).as_quat()
    return output, max_error


def prepare_approaches(source, destination, trackerlab):
    """Write immutable new stair references with hashes tied to the old level-start inputs."""
    source, destination, trackerlab = map(Path, (source, destination, trackerlab))
    destination.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / "references.json").read_text())
    receipt = {"frame_duration": DT, "joint_names": JOINTS, "start_platform_m": 1.425,
               "first_riser_x": FIRST_RISER_X, "source_manifest_sha256": digest(source / "references.json"),
               "motions": {}}
    for motion in MOTIONS[6:]:
        csv = source / f"{motion.id}.csv"
        if digest(csv) != manifest["motions"][motion.id]["csv_sha256"]:
            raise ValueError(f"Stair input changed for {motion.id}")
        reference, error = approach_reference(np.loadtxt(csv, delimiter=","), motion.riser, trackerlab / ASSET_MJCF)
        output = destination / csv.name
        np.savetxt(output, reference, delimiter=",", fmt="%.10f")
        settings = destination / f"{motion.id}.json"
        shutil.copyfile(source / settings.name, settings)
        receipt["motions"][motion.id] = {"riser": motion.riser, "frames": len(reference), "source_csv_sha256": digest(csv),
            "csv_sha256": digest(output), "config_sha256": digest(settings), "ik_max_error_m": error,
            "start_x_m": float(reference[0, 0]), "run_up_m": FIRST_RISER_X - float(reference[0, 0])}
    write_json(destination / "references.json", receipt)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--trackerlab", type=Path, required=True)
    args = parser.parse_args()
    prepare_approaches(args.source, args.destination, args.trackerlab)
