"""Replay, explicitly approve and publish measured Go2 AMP trajectories.

--- [教学导读] ---
MuJoCo 只回放 PhysX 记录的真实位置供人工目检。每个动作由验收者给出候选哈希；
只有 11 项齐全、wmp30 loader 回读和全部最优模型复核后才发布清单。
"""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from graduation.experiments.go2_amp_approach import FIRST_RISER_X
from graduation.experiments.go2_amp_dynamics import TASK, configure_imports, exact_kinematics, stair_treads
from graduation.experiments.go2_amp_references import DT, JOINTS, LEGS, MOTIONS, digest, write_json


GROUP_MASS = {"flat": .7, "upstairs": .2, "downstairs": .1}


def read(path):
    return json.loads(path.read_text())


def candidate_paths(root, motion):
    folder = root / "actions" / motion.id / "filtered"
    return folder, read(folder / "index.json")["candidates"]


def get_candidate(root, motion, identity):
    folder, candidates = candidate_paths(root, motion)
    matches = [entry for entry in candidates if entry["id"].startswith(identity)]
    if len(matches) != 1:
        raise ValueError(f"Provide one unambiguous candidate ID for {motion.id}")
    entry = matches[0]
    location = folder / f"{entry['id']}.npz"
    if digest(location) != entry["id"]:
        raise ValueError("Candidate content no longer matches its receipt")
    with np.load(location, allow_pickle=False) as data:
        frames = data["frames"]
        record = json.loads(data["record"].item())
    if (frames.ndim != 2 or frames.shape[1] != 49 or len(frames) < 2 or not np.isfinite(frames).all()
            or not np.allclose(np.linalg.norm(frames[:, 3:7], axis=1), 1, atol=1e-5)
            or record["motion"] != motion.id or not record["metrics"]["passed"]):
        raise ValueError("Invalid measured candidate or provenance")
    return frames, entry


def scene(motion, *, approach=True):
    """Build the matching Go2 and terrain for pose replay."""
    import mujoco
    from graduation.legacy import load_config
    from graduation.sim.himloco import prepare_blind_asset

    legacy, _ = load_config(TASK)
    prepare_blind_asset(legacy)
    with tempfile.TemporaryDirectory() as tmp:
        kinematics = Path(tmp) / "go2.xml"
        exact_kinematics(legacy.asset.file, kinematics)
        spec = mujoco.MjSpec.from_file(str(kinematics))
    if motion.riser:
        add_flight(spec, motion, 0., [.31, .38, .44], approach=approach)
    else:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                               size=[10., 10., .1], rgba=[.27, .34, .39, 1.])
    spec.worldbody.add_light(pos=[0., -2., 4.], dir=[0., .3, -1.])
    for geom in spec.geoms:
        body = geom.parent.name
        if body != "world":
            geom.rgba = [.91, .42, .18, 1.] if "calf" in body else [.72, .77, .80, 1.]
    return spec.compile()


def add_flight(spec, motion, offset, color, *, approach=True):
    """Place the actual stair box dimensions with a display-only lateral translation."""
    import mujoco

    for number, (index, position, size) in enumerate(stair_treads(motion.riser, approach=approach)):
        x, y, z = position
        strength = 1. if index % 2 else 1.27
        spec.worldbody.add_geom(name=f"{motion.id}_tread_{number}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y + offset, z], size=[dim / 2 for dim in size],
            rgba=[*(channel * strength for channel in color), 1.])


def view_courses(only=None):
    """Open the five nominal courses in a local MuJoCo viewer.

    --- [教学导读] ---
    并排显示时只平移 Y 坐标，每条梯道的台阶实体尺寸和上、下楼方向与服务器一致。
    """
    import mujoco
    from mujoco import viewer

    courses = [motion for motion in MOTIONS if motion.riser and (only is None or motion.id == only)]
    if not courses:
        raise ValueError("Choose U01, U02, U03, D01 or D02")
    colors = ([.16, .46, .66], [.22, .56, .50], [.38, .40, .68], [.65, .37, .21], [.59, .48, .22])
    spec = mujoco.MjSpec()
    spec.worldbody.add_light(pos=[0., -5., 8.], dir=[0., .2, -1.])
    spec.worldbody.add_light(pos=[-5., 7., 4.], dir=[.3, -.3, -1.])
    for lane, (motion, color) in enumerate(zip(courses, colors)):
        y = (lane - (len(courses) - 1) / 2.) * 2.6
        add_flight(spec, motion, y, color)
        label = f"{motion.id}  {'UP' if motion.riser > 0 else 'DOWN'}  {abs(motion.riser * 100):.0f} cm  +X"
        spec.worldbody.add_site(name=label, pos=[-1.98, y, .16],
                                size=[.012, .012, .012], rgba=[.95, .95, .95, 1.])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as display:
        display.cam.azimuth, display.cam.elevation = 160, -32
        display.cam.distance = 12.5 if len(courses) > 1 else 5.5
        display.cam.lookat[:] = [.65, 0., 0.]
        display.opt.label = mujoco.mjtLabel.mjLABEL_SITE
        print("MuJoCo stair-course viewer is open", flush=True)
        while display.is_running():
            display.sync()
            time.sleep(.04)


def replay(motion, frames, *, output=None, interactive=False, approach=True):
    """Check every pose in MuJoCo and optionally show or encode the recorded clip."""
    import mujoco

    model = scene(motion, approach=approach)
    data = mujoco.MjData(model)
    addresses = [model.jnt_qposadr[model.joint(name).id] for name in JOINTS]

    def pose(row):
        data.qpos[:7] = row[[0, 1, 2, 6, 3, 4, 5]]
        data.qpos[addresses] = row[7:19]
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.xpos).all():
            raise ValueError("MuJoCo produced a nonfinite body pose")

    for row in frames:
        pose(row)
    if output:
        width, height = 640, 480
        staging = output.with_suffix(".tmp.mp4")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{width}x{height}", "-framerate", "50", "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staging)]
        with mujoco.Renderer(model, height=height, width=width) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            camera = mujoco.MjvCamera()
            camera.azimuth, camera.elevation, camera.distance = 135, -18, 1.8
            for row in frames:
                pose(row)
                camera.lookat[:] = row[:3]
                renderer.update_scene(data, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("MuJoCo preview encoder failed")
        staging.replace(output)
    if interactive:
        from mujoco import viewer

        with viewer.launch_passive(model, data) as display:
            display.cam.azimuth, display.cam.elevation, display.cam.distance = 135, -18, 1.8
            while display.is_running():
                for row in frames:
                    if not display.is_running():
                        break
                    start = time.monotonic()
                    with display.lock():
                        pose(row)
                        display.cam.lookat[:] = row[:3]
                    display.sync()
                    time.sleep(max(0, DT - (time.monotonic() - start)))


def audit_course(root, *, render=False):
    """Verify level landings and kinematic clearance on all five revised courses at 200 Hz."""
    from collections import defaultdict
    import mujoco
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, Slerp

    folder = root / "approach-raw"
    manifest = read(folder / "references.json")
    preview = root / "review-stairs"
    if render:
        preview.mkdir(exist_ok=True)
    records = {}
    for motion in MOTIONS[6:]:
        csv = folder / f"{motion.id}.csv"
        if digest(csv) != manifest["motions"][motion.id]["csv_sha256"]:
            raise ValueError(f"Changed course reference for {motion.id}")
        rows = np.loadtxt(csv, delimiter=",")
        before = rows[0]
        if FIRST_RISER_X - before[0] < 1.2 or np.linalg.norm((rows[1, :3] - before[:3]) / DT) > .035:
            raise ValueError(f"Missing near-stationary flat startup for {motion.id}")
        clock = np.arange(len(rows)) * DT
        sample = np.arange((len(rows) - 1) * 4 + 1) * .005
        poses = CubicSpline(clock, rows[:, [0, 1, 2, *range(7, 19)]], axis=0)(sample)
        quats = Slerp(clock, Rotation.from_quat(rows[:, 3:7]))(sample).as_quat()
        model = scene(motion)
        data = mujoco.MjData(model)
        joints = [model.joint(name).id for name in JOINTS]
        addresses = model.jnt_qposadr[joints]
        peak = defaultdict(float)
        starting_feet = None
        for index, (pose, quaternion) in enumerate(zip(poses, quats)):
            data.qpos[:7] = [*pose[:3], quaternion[3], *quaternion[:3]]
            data.qpos[addresses] = pose[3:]
            mujoco.mj_forward(model, data)
            if index == 0:
                starting_feet = [data.xpos[model.body(f"{leg}_foot").id].tolist() for leg in LEGS]
            for contact in data.contact:
                bodies = [model.body(model.geom_bodyid[g]).name for g in contact.geom if model.geom_bodyid[g]]
                if len(bodies) == 1 and contact.dist < 0.:
                    peak[bodies[0]] = max(peak[bodies[0]], float(-1000 * contact.dist))
        foot_z = np.asarray(starting_feet)[:, 2]
        velocity = float(np.max(np.abs(np.diff(poses[:, 3:], axis=0))) / .005)
        if (max(peak.values(), default=0) > 2. or any(not name.endswith("_foot") for name in peak) or
                np.max(np.abs(foot_z - .022)) > .005 or velocity > 30.):
            raise ValueError(f"Course geometry gate failed for {motion.id}: collision={dict(peak)}, velocity={velocity}, feet={foot_z}")
        record = {"max_penetration_mm_by_body": dict(peak), "sample_count": len(sample), "csv_sha256": digest(csv),
            "run_up_m": FIRST_RISER_X - before[0], "start_foot_centers_m": starting_feet, "max_joint_velocity_rad_s": velocity}
        if render:
            out = preview / f"{motion.id}.mp4"
            replay(motion, np.pad(rows, ((0, 0), (0, 30))), output=out, approach=True)
            record["kinematic_preview_sha256"] = digest(out)
        records[motion.id] = record
    write_json(folder / "stair-mujoco-geometry.json", {"dt": .005, "motions": records,
               "interpolation": "cubic position, spherical quaternion", "max_allowed_foot_penetration_mm": 2.})


def verify_model(root, motion, path, expected):
    """Load the selected best model with the upstream network and execute one finite inference."""
    import torch

    configure_imports(root / "trackerlab")
    from trackerLab.algorithms.supermimic.networks import Policy
    from trackerLab.tracker_env.mdp.supermimic import observation_dim

    if digest(path) != expected:
        raise ValueError(f"Best checkpoint hash differs for {motion.id}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings = checkpoint["args"]
    reference_dir = root / ("approach-raw" if motion.riser and (root / "approach-raw").exists() else "raw")
    reference = digest(reference_dir / f"{motion.id}.csv")
    if (settings["task"] != "go2" or settings["reference_sha256"] != reference or
            settings["dynamics_sha256"] != digest(root / "parity/comparison.json")):
        raise ValueError(f"Best checkpoint belongs to a different action or simulator for {motion.id}")
    hist, goals = settings["hist"], settings["goal_frames"]
    obs = observation_dim(settings["obs_mode"], len(JOINTS))
    goal_width = (15 + 2 * len(JOINTS)) * goals
    policy = Policy(obs, goal_width, hist=hist, num_joints=len(JOINTS), action_limit=settings["action_limit"])
    policy.load_state_dict(checkpoint["pi"])
    with torch.inference_mode():
        action = policy.eval()(torch.zeros(1, hist, obs), torch.zeros(1, goal_width))
    if action.shape != (1, len(JOINTS)) or not torch.isfinite(action).all():
        raise ValueError(f"Best checkpoint failed test inference for {motion.id}")


def approve(root, motion, identity, reviewer):
    """Record an explicit selection, verified model and readable AMP file before cleaning alternatives."""
    from graduation.rl.amp import AmpMotionDataset

    current = read(root / "queue.json")["actions"][motion.id]
    if current["status"] != "auto_pass":
        raise ValueError("This action has not passed automated screening")
    frames, entry = get_candidate(root, motion, identity)
    best = current["best"]["checkpoint_sha256"]
    directory = root / "actions" / motion.id
    model = directory / "best.pt"
    verify_model(root, motion, model, best)
    replay(motion, frames, approach=entry.get("stair_approach", False))
    selected = root / "selected" / motion.group
    selected.mkdir(parents=True, exist_ok=True)
    target = selected / f"{motion.id}.txt"
    selection = selected / f"{motion.id}.json"
    if selection.exists() and read(selection)["candidate_sha256"] != entry["id"]:
        raise ValueError("There is already an explicit approval for this action")
    members = sum(m.group == motion.group for m in MOTIONS)
    write_json(target, {"FrameDuration": DT, "MotionWeight": GROUP_MASS[motion.group] / members,
                        "LoopMode": "Clamp", "Frames": frames.tolist()})
    dataset = AmpMotionDataset([str(target)], obs_mode="wmp30", leg_order="fl_fr_rl_rr", preload_transitions=0)
    expected = np.concatenate((frames[:, 7:19], frames[:, 31:49]), axis=1)
    if not np.array_equal(dataset.trajectories[0].numpy(), expected):
        raise ValueError("AMP reader changed the measured wmp30 channels")
    write_json(selection, {"action": motion.id, "reviewer": reviewer, "candidate_sha256": entry["id"],
        "amp_sha256": digest(target), "best_sha256": best, "candidate_source": entry})
    folder, _ = candidate_paths(root, motion)
    write_json(folder / "index.json", {"candidates": [entry], "selected": entry["id"]})
    for candidate in folder.glob("*.npz"):
        if candidate.stem != entry["id"]:
            candidate.unlink()
    for temporary in directory.glob("train-*/training/*.pt"):
        if temporary.name == "last.pt" or temporary.name.startswith("ckpt_"):
            temporary.unlink()


def publish(root):
    """Verify eleven approvals and write reproducible flat, stair and mixed loader manifests."""
    from graduation.rl.amp import AmpMotionDataset

    final = root / "presets"
    if final.exists():
        raise FileExistsError(final)
    selections = []
    for motion in MOTIONS:
        file = root / "selected" / motion.group / f"{motion.id}.txt"
        record = read(file.with_suffix(".json"))
        model = root / "actions" / motion.id / "best.pt"
        if digest(file) != record["amp_sha256"]:
            raise ValueError(f"Selection changed for {motion.id}")
        verify_model(root, motion, model, record["best_sha256"])
        selections.append({**record, "group": motion.group, "amp": str(file.relative_to(root)),
                           "model": str(model.relative_to(root))})
    stage = Path(tempfile.mkdtemp(prefix=".presets-", dir=root))
    for name, groups in (("flat", {"flat"}), ("stairs", {"upstairs", "downstairs"}), ("mixed", set(GROUP_MASS))):
        records = [r for r in selections if r["group"] in groups]
        paths = [str(root / r["amp"]) for r in records]
        loader = AmpMotionDataset(paths, obs_mode="wmp30", leg_order="fl_fr_rl_rr", preload_transitions=0)
        masses = {group: sum(weight for weight, r in zip(loader.weights, records) if r["group"] == group) for group in groups}
        for group in groups:
            if not np.isclose(masses[group], GROUP_MASS[group] / sum(GROUP_MASS[g] for g in groups)):
                raise RuntimeError(f"Unexpected sampling probabilities in {name}")
        write_json(stage / f"{name}.json", {"format": "wmp30", "leg_order": "fl_fr_rl_rr", "dt": DT,
            "group_probability": masses, "clips": [{**r, "probability": float(w)} for r, w in zip(records, loader.weights)]})
    stage.rename(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("command", choices=("list", "view", "course", "audit-course", "render-course", "render",
                                            "render-ready", "approve", "publish"))
    parser.add_argument("--motion", choices=tuple(m.id for m in MOTIONS))
    parser.add_argument("--candidate")
    parser.add_argument("--reviewer")
    args = parser.parse_args()
    root = args.root
    if args.command == "course":
        view_courses(args.motion)
        return
    if args.command in ("audit-course", "render-course"):
        audit_course(root, render=args.command == "render-course")
        return
    if args.command == "list":
        states = read(root / "queue.json")["actions"]
        for key, state in states.items():
            path = root / "actions" / key / "filtered" / "index.json"
            print(json.dumps({"action": key, "status": state["status"], "reason": state.get("reason"),
                              "candidates": read(path)["candidates"] if path.exists() else []}))
        return
    if args.command == "render-ready":
        states = read(root / "queue.json")["actions"]
        report = {"candidates": [], "missing": {}}
        preview = root / "preview"
        preview.mkdir(exist_ok=True)
        for motion in MOTIONS:
            state = states[motion.id]
            if state["status"] != "auto_pass":
                report["missing"][motion.id] = {"status": state["status"], "reason": state.get("reason")}
                continue
            folder = preview / motion.id
            folder.mkdir(exist_ok=True)
            _, entries = candidate_paths(root, motion)
            for entry in entries:
                frames, item = get_candidate(root, motion, entry["id"])
                output = folder / f"{item['id']}.mp4"
                if not output.exists():
                    replay(motion, frames, output=output, approach=item.get("stair_approach", False))
                report["candidates"].append({**item, "preview": str(output.relative_to(root)),
                                             "preview_sha256": digest(output)})
        write_json(preview / "index.json", report)
        return
    if args.command == "publish":
        with (root / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publish(root)
        return
    if not args.motion or not args.candidate:
        parser.error("Specify --motion and the explicit --candidate ID")
    motion = next(m for m in MOTIONS if m.id == args.motion)
    if args.command == "approve":
        if not args.reviewer or not args.reviewer.strip():
            parser.error("Approval requires --reviewer after manual MuJoCo replay")
        with (root / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            approve(root, motion, args.candidate, args.reviewer)
        return
    frames, entry = get_candidate(root, motion, args.candidate)
    preview = root / "preview" / motion.id
    preview.mkdir(parents=True, exist_ok=True)
    destination = preview / f"{entry['id']}.mp4"
    replay(motion, frames, output=destination if args.command == "render" else None,
           interactive=args.command == "view", approach=entry.get("stair_approach", False))
    print(destination if args.command == "render" else entry["id"])


if __name__ == "__main__":
    main()
