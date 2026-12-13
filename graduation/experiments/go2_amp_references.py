"""Freeze the eleven single-motion reference inputs for TrackerLab SuperMimic.

--- [教学导读] ---
这里保存的是跟踪目标。AMP 候选只从闭环仿真的实际状态采集，参考姿态不进入候选目录。
"""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from graduation.rl.amp_motions.go2 import synthesize_go2_procedural_omni


DT = 0.02
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
TREAD = 0.30
EDGE = -0.075
ASSET_MJCF = Path("data/assetslib/unitree/unitree_go2/mjcf/go2.xml")


@dataclass(frozen=True)
class Motion:
    """Identify a single target and the geometry of its physical course.

    --- [教学导读] ---
    平地速度按机器人初始朝向定义；楼梯向世界 X 正方向走，下楼由台阶高度取负表示。
    """

    id: str
    source: str
    vx: float
    vy: float = 0.0
    riser: float = 0.0

    @property
    def group(self):
        return "flat" if not self.riser else "upstairs" if self.riser > 0 else "downstairs"


MOTIONS = (
    Motion("F01", "forward_slow", .55), Motion("F02", "forward_med", 1.05),
    Motion("F03", "forward_fast", 1.55), Motion("F04", "backward_slow", -.55),
    Motion("F05", "strafe_left", 0., .45), Motion("F06", "strafe_right", 0., -.45),
    Motion("U01", "go2_up_06cm", .50, riser=.06), Motion("U02", "go2_up_10cm", .50, riser=.10),
    Motion("U03", "go2_up_14cm", .50, riser=.14), Motion("D01", "go2_down_06cm", .50, riser=-.06),
    Motion("D02", "go2_down_10cm", .50, riser=-.10),
)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """Commit one complete JSON file atomically within its destination directory."""
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        json.dump(value, temporary, indent=2, allow_nan=False)
        temporary.write("\n")
    Path(temporary.name).replace(path)


def stair_14cm(paths, mjcf):
    """Retarget existing ascent footholds to a measured 14 cm riser using bounded Go2 IK.

    --- [教学导读] ---
    先在世界系外推随台阶高度变化的足端目标，再求逆解。这样支撑位置沿 X、Y 不变，
    沿 Z 移到实际新踏面。关节角直接外推会改变落脚点。
    """
    import mujoco
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in JOINTS]
    addresses = model.jnt_qposadr[joints]
    feet = [model.geom(leg).id for leg in LEGS]
    limits = model.jnt_range[joints]

    def forward(row, q):
        data.qpos[:7] = row[[0, 1, 2, 6, 3, 4, 5]]
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        return data.geom_xpos[feet].copy()

    low, high = (np.loadtxt(path, delimiter=",") for path in paths)
    if low.shape != high.shape or low.shape[1] != 19 or not np.allclose(low[:, :2], high[:, :2]):
        raise ValueError("Ascent motion sources have different clocks or horizontal paths")
    result = high.copy()
    # [教学] 将机身降低 2.5 cm，给跨阶后的后腿留出伸展余量。踏面与足端目标不变。
    result[:, 2] = 2 * high[:, 2] - low[:, 2] - .025
    low_rotation, high_rotation = (Rotation.from_quat(rows[:, 3:7]) for rows in (low, high))
    result[:, 3:7] = (high_rotation * low_rotation.inv() * high_rotation).as_quat()
    maximum_error = 0.0
    for lo, hi, row in zip(low, high, result):
        foot = 2 * forward(hi, hi[7:]) - forward(lo, lo[7:])
        solved = least_squares(lambda q: (forward(row, q) - foot).ravel(), hi[7:],
                               bounds=(limits[:, 0], limits[:, 1]), gtol=1e-12)
        row[7:] = solved.x
        maximum_error = max(maximum_error, float(np.abs(solved.fun).max()))
    if maximum_error > .001 or np.max(np.abs(np.diff(result[:, 7:], axis=0))) / DT > 30:
        raise ValueError(f"U03 IK error or joint speed exceeds the geometry gate ({maximum_error:g} m)")
    return result, maximum_error


def prepare(root, stairs, trackerlab):
    """Create a new reference snapshot and return the immutable provenance receipt.

    --- [教学导读] ---
    每项的 JSON 只引用一段，训练与各次标称评测都核验同一个哈希。
    """
    root, stairs, trackerlab = map(Path, (root, stairs, trackerlab))
    root.mkdir(parents=True, exist_ok=False)
    mjcf = trackerlab / ASSET_MJCF
    historical_manifest = json.loads((stairs.parent / "manifest.json").read_text())
    if digest(mjcf) != historical_manifest["mjcf_sha256"]:
        raise ValueError("Stair provenance expects a different Go2 MJCF")
    flat = {name: frames for name, _, _, frames in synthesize_go2_procedural_omni(DT)}
    receipt = {"frame_duration": DT, "joint_names": JOINTS, "tread": TREAD, "edge_x": EDGE,
               "historical_geometry_manifest_sha256": digest(stairs.parent / "manifest.json"), "motions": {}}
    for motion in MOTIONS:
        paths = []
        geometry_error = None
        if not motion.riser:
            frames = flat[motion.source][:, :19]
            source = sha256(flat[motion.source].tobytes()).hexdigest()
        elif motion.id == "U03":
            paths = [stairs / f"go2_up_{height:02d}cm.csv" for height in (6, 10)]
            frames, geometry_error = stair_14cm(paths, mjcf)
            source = "14 cm world-foothold retarget of the 6 and 10 cm climb references"
        else:
            paths = [stairs / f"{motion.source}.csv"]
            frames = np.loadtxt(paths[0], delimiter=",")
            source = "Archived TrackerLab stair IK"
        if frames.ndim != 2 or frames.shape[1] != 19 or not np.isfinite(frames).all():
            raise ValueError(f"Invalid reference frames for {motion.id}")
        seconds = (len(frames) - 1) * DT
        if not np.allclose((frames[-1, :2] - frames[0, :2]) / seconds, (motion.vx, motion.vy), atol=1e-6):
            raise ValueError(f"Reference direction or speed differs for {motion.id}")
        if motion.riser and not np.isclose((frames[-1, 2] - frames[0, 2]) * TREAD / (seconds * motion.vx), motion.riser):
            raise ValueError(f"Reference stair height differs for {motion.id}")
        csv = root / f"{motion.id}.csv"
        if len(paths) == 1:
            csv.write_bytes(paths[0].read_bytes())
        else:
            np.savetxt(csv, frames, delimiter=",", fmt="%.10f")
        write_json(root / f"{motion.id}.json", {"version": 1, "root": ".", "source_fps": 50,
                   "quaternion_order": "xyzw", "joint_names": JOINTS, "files": [csv.name]})
        receipt["motions"][motion.id] = {**vars(motion), "group": motion.group, "frames": len(frames),
            "source_revision_or_description": source, "ik_max_error_m": geometry_error,
            "source_files": {p.name: digest(p) for p in paths}, "csv_sha256": digest(csv),
            "config_sha256": digest(root / f"{motion.id}.json")}
    write_json(root / "references.json", receipt)
    return receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--stairs", type=Path, required=True)
    parser.add_argument("--trackerlab", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output, args.stairs, args.trackerlab)
