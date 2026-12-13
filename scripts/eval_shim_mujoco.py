#!/usr/bin/env python3
"""Low-RAM (<350 MB, zero-GPU) MuJoCo sim2sim gait + action-spectrum analyzer for S-HIM.

Adds a flat-segment action FFT report so the L6 -> L7 anti-jitter change can be
measured directly: dominant action frequency (Hz) and the fraction of spectral
energy at or above 5 Hz. The control loop runs at 50 Hz (4 x 5 ms substeps).
"""
import argparse
import math
import re
import struct
import sys
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graduation.paths import HIM, ROOT
from graduation.methods.s_him.policy import SHIM

LEGACY_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]

DEFAULT_DOF_POS = np.array([
    -0.1, 0.8, -1.5,   # FR
     0.1, 0.8, -1.5,   # FL
    -0.1, 1.0, -1.5,   # RR
     0.1, 1.0, -1.5,   # RL
], dtype=np.float32)

FOOT_BODY_NAMES = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]

# Go2 URDF depth-first order is FL, FR, RL, RR with hip/thigh/calf inside each leg.
GO2_JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]

GO2_DEFAULT_DOF_POS = np.array([
    0.1, 0.8, -1.5,   # FL
   -0.1, 0.8, -1.5,   # FR
    0.1, 1.0, -1.5,   # RL
   -0.1, 1.0, -1.5,   # RR
], dtype=np.float32)

GO2_FOOT_BODY_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

# URDF effort limits: hip/thigh 23.7 Nm, calf 35.55 Nm.
GO2_TORQUE_LIMITS = np.array([23.7, 23.7, 35.55] * 4, dtype=np.float64)
A1_TORQUE_LIMITS = np.full(12, 33.5, dtype=np.float64)


def save_png(path: Path, rgb: np.ndarray):
    """Pure-stdlib RGB PNG writer (zero PIL dependency)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def build_a1_scene(terrain="stairs", step_height=0.10, step_width=0.31, stair_start_x=1.5, num_steps=10):
    urdf_path = HIM / "legged_gym/resources/robots/a1/urdf/a1.urdf"
    txt = urdf_path.read_text()
    clean_urdf = re.sub(r"<visual>.*?</visual>", "", txt, flags=re.DOTALL)
    clean_urdf = re.sub(r'<link name="base">.*?</link>', "", clean_urdf, flags=re.DOTALL)
    clean_urdf = re.sub(r'<joint name="floating_base".*?</joint>', "", clean_urdf, flags=re.DOTALL)
    clean_urdf = clean_urdf.replace(
        '<robot name="a1_description"',
        '<robot name="a1_description"><mujoco><compiler discardvisual="true" fusestatic="false"/></mujoco>',
    )
    spec = mujoco.MjSpec.from_string(clean_urdf)
    spec.option.timestep = 0.005
    spec.option.gravity = [0.0, 0.0, -9.81]

    trunk = next(b for b in spec.bodies if b.name == "trunk")
    trunk.add_freejoint(name="root")

    # Add motors for all 12 joints in LEGACY_JOINT_NAMES order
    for jname in LEGACY_JOINT_NAMES:
        act = spec.add_actuator(name=f"act_{jname}", target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.ctrllimited = True
        act.ctrlrange = [-33.5, 33.5]

    _add_floor_and_terrain(spec, terrain, step_height, step_width, stair_start_x, num_steps)
    _color_robot(spec)
    return spec.compile()


def _add_floor_and_terrain(spec, terrain, step_height, step_width, stair_start_x, num_steps):
    """Add the checker floor, lights and the optional fixed stair flight."""
    tex = spec.add_texture(
        name="grid_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.86, 0.88, 0.91],
        rgb2=[0.74, 0.77, 0.82],
        width=512,
        height=512,
    )
    mat = spec.add_material(name="grid_mat", texrepeat=[8, 8], texuniform=True, reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"

    wb = spec.worldbody
    wb.add_light(pos=[2, -3, 5], dir=[-0.2, 0.5, -1], diffuse=[0.85, 0.85, 0.85])
    wb.add_light(pos=[4, 3, 5], dir=[-0.4, -0.4, -1], diffuse=[0.5, 0.5, 0.5])
    floor = wb.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[30, 30, 0.05],
        material="grid_mat",
    )
    floor.friction = [1.0, 0.005, 0.0001]

    if terrain == "stairs" and step_height > 0:
        for i in range(num_steps):
            h = (i + 1) * step_height
            x_center = stair_start_x + (i + 0.5) * step_width
            # Extend final landing platform
            half_x = step_width * 0.5 if i < num_steps - 1 else 1.5
            if i == num_steps - 1:
                x_center = stair_start_x + i * step_width + half_x
            g = wb.add_geom(
                name=f"step_{i+1}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[x_center, 0.0, h * 0.5],
                size=[half_x, 2.0, h * 0.5],
                rgba=[0.52, 0.56, 0.62, 1.0] if i % 2 == 0 else [0.42, 0.46, 0.52, 1.0],
            )
            g.friction = [1.0, 0.005, 0.0001]


def _color_robot(spec):
    """Color diagonal pairs: Blue = FL + RR, Orange = FR + RL."""
    for body in spec.bodies:
        bname = body.name or ""
        for geom in body.geoms:
            if "foot" in bname:
                geom.friction = [1.0, 0.005, 0.0001]
            if "FL" in bname or "RR" in bname:
                geom.rgba = [0.18, 0.52, 0.88, 1.0]
            elif "FR" in bname or "RL" in bname:
                geom.rgba = [0.92, 0.42, 0.16, 1.0]
            elif bname in ("trunk", "base"):
                geom.rgba = [0.24, 0.27, 0.32, 1.0]


def build_go2_scene(terrain="stairs", step_height=0.10, step_width=0.31, stair_start_x=1.5, num_steps=10):
    """Build the Go2 MuJoCo scene from the exact URDF copy used by Isaac Lab."""
    from graduation.legacy import load_config
    from graduation.sim.himloco import prepare_blind_asset

    cfg, _ = load_config("s_him_go2_rough")
    prepare_blind_asset(cfg)
    txt = Path(cfg.asset.file).read_text()
    clean_urdf = re.sub(r"<visual>.*?</visual>", "", txt, flags=re.DOTALL)
    clean_urdf = clean_urdf.replace(
        "</robot>",
        '<mujoco><compiler discardvisual="true" fusestatic="false"/></mujoco></robot>',
    )
    spec = mujoco.MjSpec.from_string(clean_urdf)
    spec.option.timestep = 0.005
    spec.option.gravity = [0.0, 0.0, -9.81]

    base = next(b for b in spec.bodies if b.name == "base")
    base.add_freejoint(name="root")

    for jname, limit in zip(GO2_JOINT_NAMES, GO2_TORQUE_LIMITS):
        act = spec.add_actuator(name=f"act_{jname}", target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.ctrllimited = True
        act.ctrlrange = [-float(limit), float(limit)]

    _add_floor_and_terrain(spec, terrain, step_height, step_width, stair_start_x, num_steps)
    _color_robot(spec)
    return spec.compile()


ROBOT_PROFILES = {
    "a1": dict(
        builder=build_a1_scene, joint_names=LEGACY_JOINT_NAMES, default_dof_pos=DEFAULT_DOF_POS,
        foot_names=FOOT_BODY_NAMES, base_body="trunk", spawn_z=0.34, kp=40.0, kd=1.0, action_scale=0.25,
        hip_reduction=1.0, torque_limits=A1_TORQUE_LIMITS,
    ),
    "go2": dict(
        builder=build_go2_scene, joint_names=GO2_JOINT_NAMES, default_dof_pos=GO2_DEFAULT_DOF_POS,
        foot_names=GO2_FOOT_BODY_NAMES, base_body="base", spawn_z=0.42, kp=40.0, kd=1.0, action_scale=0.25,
        hip_reduction=1.0, torque_limits=GO2_TORQUE_LIMITS,
    ),
}


def load_shim_policy(checkpoint_path: Path, expected_robot: str | None = None):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if expected_robot is not None:
        # Old checkpoints predate the robot field and are A1 by construction.
        checkpoint_robot = ckpt.get("robot", "a1")
        if checkpoint_robot != expected_robot:
            raise ValueError(f"Checkpoint robot {checkpoint_robot!r} differs from --robot {expected_robot!r}")
    options = dict(ckpt.get("model_config", {}))
    options["recurrent"] = options.pop("estimator", "grsn") == "grsn"
    # Infer critic dim from checkpoint weights
    critic_w = ckpt["model"]["critic.0.weight"]
    critic_dim = int(critic_w.shape[1])
    policy = SHIM(45, critic_dim, 12, **options).eval()
    policy.load_state_dict(ckpt["model"])
    return policy, int(ckpt.get("iteration", -1))


def quat_rotate_inverse(q_wxyz, v):
    w, x, y, z = q_wxyz
    qvec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qvec, v) * w * 2.0
    c = qvec * np.dot(qvec, v) * 2.0
    return a - b + c


class Sim2SimRunner:
    def __init__(self, model, policy, cmd=(0.6, 0.0, 0.0), kp=40.0, kd=1.0, action_scale=0.25,
                 *, joint_names=None, default_dof_pos=None, foot_names=None, hip_reduction=1.0,
                 torque_limits=None, spawn_z=0.34):
        self.model = model
        self.data = mujoco.MjData(model)
        self.policy = policy
        self.cmd = np.asarray(cmd, dtype=np.float32)
        self.kp = kp
        self.kd = kd
        self.action_scale = action_scale
        self.hip_reduction = float(hip_reduction)
        self.joint_names = list(joint_names or LEGACY_JOINT_NAMES)
        self.default_dof_pos = np.asarray(
            DEFAULT_DOF_POS if default_dof_pos is None else default_dof_pos, dtype=np.float32)
        self.foot_names = list(foot_names or FOOT_BODY_NAMES)
        self.spawn_z = float(spawn_z)
        self.torque_limits = np.asarray(
            A1_TORQUE_LIMITS if torque_limits is None else torque_limits, dtype=np.float64)
        self.qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.joint_names]
        self.qvel_ids = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.joint_names]
        self.foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.foot_names]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, self.spawn_z]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for i, adr in enumerate(self.qpos_ids):
            self.data.qpos[adr] = float(self.default_dof_pos[i])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(12, dtype=np.float32)
        obs = self._current_obs()
        self.history = np.tile(obs[None, :], (self.policy.history, 1))  # Newest frame first.

    def _current_obs(self):
        q = self.data.qpos[3:7]
        # Freejoint qvel[3:6] in MuJoCo is ALREADY in local body frame!
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)
        proj_g = quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0])).astype(np.float32)
        dof_pos = np.array([self.data.qpos[i] for i in self.qpos_ids], dtype=np.float32)
        dof_vel = np.array([self.data.qvel[i] for i in self.qvel_ids], dtype=np.float32)
        cmd_scaled = self.cmd * np.array([2.0, 2.0, 0.25], dtype=np.float32)
        obs = np.concatenate([
            cmd_scaled,
            ang_vel_body * 0.25,
            proj_g,
            (dof_pos - self.default_dof_pos) * 1.0,
            dof_vel * 0.05,
            self.last_action,
        ]).astype(np.float32)
        return np.clip(obs, -100.0, 100.0)

    def step(self):
        inp = torch.from_numpy(self.history.reshape(1, -1))
        with torch.no_grad():
            action = self.policy(inp).squeeze(0).numpy().astype(np.float32)
        action = np.clip(action, -100.0, 100.0)
        self.last_action = action
        actions_scaled = action * self.action_scale
        # Same contract as himloco_lab: hip actions are scaled by hip_reduction.
        actions_scaled[[0, 3, 6, 9]] *= self.hip_reduction
        target = self.default_dof_pos + actions_scaled
        for _ in range(4):
            dof_pos = np.array([self.data.qpos[i] for i in self.qpos_ids], dtype=np.float32)
            dof_vel = np.array([self.data.qvel[i] for i in self.qvel_ids], dtype=np.float32)
            tau = np.clip(self.kp * (target - dof_pos) - self.kd * dof_vel,
                          -self.torque_limits, self.torque_limits)
            self.data.ctrl[:] = tau
            mujoco.mj_step(self.model, self.data)
        obs = self._current_obs()
        self.history = np.concatenate([obs[None, :], self.history[:-1]], axis=0)
        pos = self.data.qpos[0:3].copy()
        vel_body = quat_rotate_inverse(self.data.qpos[3:7], self.data.qvel[0:3])
        foot_z = np.array([self.data.xpos[fid, 2] for fid in self.foot_ids], dtype=np.float32)
        return pos, vel_body, foot_z, action


def analyze_and_render(model, policy, cmd, steps, sheet_path: Path | None, step_height: float,
                       stair_start_x: float, step_width: float, profile: dict | None = None):
    runner_kwargs = {
        key: profile[key] for key in ("kp", "kd", "action_scale", "hip_reduction", "joint_names",
                                      "default_dof_pos", "foot_names", "torque_limits", "spawn_z")
    } if profile else {}
    runner = Sim2SimRunner(model, policy, cmd=cmd, **runner_kwargs)
    renderer = mujoco.Renderer(model, height=320, width=480) if sheet_path else None
    cam = mujoco.MjvCamera()
    cam.azimuth = 128
    cam.elevation = -18
    cam.distance = 2.0

    pos_log, vel_log, fz_log, act_log = [], [], [], []
    capture_steps = set(np.linspace(25, steps - 1, 6, dtype=int).tolist())
    tiles = []

    for s in range(steps):
        pos, vel_b, fz, act = runner.step()
        pos_log.append(pos)
        act_log.append(act)
        vel_log.append(vel_b)
        fz_log.append(fz)
        if renderer is not None and s in capture_steps:
            cam.lookat[:] = [pos[0] + 0.15, pos[1], max(0.25, pos[2] - 0.05)]
            renderer.update_scene(runner.data, camera=cam)
            tiles.append((s, pos.copy(), vel_b.copy(), renderer.render().copy()))

    pos_arr = np.asarray(pos_log)
    vel_arr = np.asarray(vel_log)
    fz_arr = np.asarray(fz_log)  # [FR, FL, RR, RL]
    act_arr = np.asarray(act_log)

    # Flat segment analysis (x < stair_start_x - 0.25 and s >= 40)
    flat_mask = (np.arange(steps) >= 40) & (pos_arr[:, 0] < (stair_start_x - 0.25 if step_height > 0 else 999.0))
    if flat_mask.sum() > 25:
        fz_f = fz_arr[flat_mask] - 0.02  # subtract 2cm foot radius -> clearance above ground
        fr, fl, rr, rl = fz_f[:, 0], fz_f[:, 1], fz_f[:, 2], fz_f[:, 3]  # A1 order; labels below are authoritative
        def corr(a, b):
            if np.std(a) < 1e-5 or np.std(b) < 1e-5:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])
        print(f"FLAT_SEGMENT (n={int(flat_mask.sum())} steps):", flush=True)
        print(f"  mean vx={vel_arr[flat_mask, 0].mean():.3f} m/s (cmd={cmd[0]}), base_z={pos_arr[flat_mask, 2].mean():.3f} m", flush=True)
        labels = [name.removesuffix("_foot") for name in runner.foot_names]
        print(f"  foot clearance p95 {labels} (cm): {np.percentile(fz_f, 95, axis=0) * 100}", flush=True)
        print(f"  foot clearance max {labels} (cm): {fz_f.max(axis=0) * 100}", flush=True)
        print(f"  gait phase corr: diag(FL,RR)={corr(fl, rr):+.3f}, diag(FR,RL)={corr(fr, rl):+.3f}, front(FL,FR)={corr(fl, fr):+.3f}, hind(RL,RR)={corr(rl, rr):+.3f}", flush=True)

        # Spectral analysis of the raw policy action (control rate = 50 Hz).
        act = act_arr[flat_mask].astype(np.float64)
        act = act - act.mean(axis=0, keepdims=True)
        n = act.shape[0]
        if n >= 64:
            spec = np.fft.rfft(act * np.hanning(n)[:, None], axis=0)
            power = (np.abs(spec) ** 2).sum(axis=1)
            freqs = np.fft.rfftfreq(n, d=0.02)
            band = (freqs >= 0.3) & (freqs <= 20.0)
            if band.any():
                peak = float(freqs[band][np.argmax(power[band])])
                total = float(power[band].sum()) or 1.0
                hi = float(power[band & (freqs >= 5.0)].sum()) / total * 100.0
                print(f"  ACTION_SPECTRUM: dominant={peak:.2f} Hz, >=5Hz energy={hi:.1f}% "
                      f"(n={n}, df={freqs[1]:.3f} Hz)", flush=True)

    max_x = float(pos_arr[:, 0].max())
    max_z = float(pos_arr[:, 2].max())
    steps_climbed = max(0.0, (max_x - stair_start_x) / step_width) if step_height > 0 else 0.0
    fell = bool((pos_arr[:, 2] < 0.14).any())
    print(f"OVERALL: max_x={max_x:.2f}m, final_x={pos_arr[-1, 0]:.2f}m, max_z={max_z:.2f}m, final_z={pos_arr[-1, 2]:.2f}m, stairs_climbed={steps_climbed:.1f}, fell={fell}", flush=True)

    if renderer is not None and tiles:
        rows, cols = 2, 3
        h, w, _ = tiles[0][3].shape
        sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for idx, (s, p, v, img) in enumerate(tiles[:6]):
            r, c = divmod(idx, cols)
            sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
        save_png(sheet_path, sheet)
        print(f"SAVED_SHEET {sheet_path}", flush=True)
        renderer.close()


def _quat_rotate_forward(q_wxyz, v):
    """Rotate a base-frame vector into the world frame (MuJoCo wxyz quaternion)."""
    w, x, y, z = q_wxyz
    qvec = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qvec, v)
    return v + w * t + np.cross(qvec, t)


def validate_amp_replay(robot="go2", clip_filter=None, json_out=None, use_bias=False, legacy=False):
    """Replay synthetic AMP clips on a horizontal virtual gantry and report feasibility.

    The clips are kinematic constructions, so the open question is whether the
    actuators can follow them while carrying the body. The replay keeps the same
    control rate (50 Hz, 4 x 5 ms substeps), PD gains, per-joint torque limits and
    joint order as training. A horizontal spring-damper force tracks the reference
    root trajectory while roll/pitch/yaw follow the reference attitude; the
    vertical axis stays free so the legs carry the body weight and ground contact
    forces are physical. Stance feet are therefore not dragged by a kinematically
    forced base.

    Reported metrics:
      ref_slip : max per-frame world displacement of a stance foot in the clip (mm)
      j_rmse / j_p95 : open-loop joint tracking error, deg
      tau_pk   : peak torque as a fraction of the URDF limit
      drift    : max net stance-foot world drift over a stance interval, mm
      base_z   : settled body height, m
      lift_p95 : 95th percentile foot clearance above the ground, mm
    """
    from graduation.rl.amp import synthesize_a1_procedural_omni, synthesize_go2_procedural_omni, synthesize_go2_mixed

    profile = ROBOT_PROFILES[robot]
    synthesize = (synthesize_go2_procedural_omni if legacy else synthesize_go2_mixed) if robot == "go2" else synthesize_a1_procedural_omni
    clips = synthesize()
    if robot == "go2" and not legacy:
        print("Flat gantry check excludes stair clips. Use a matching step profile for dynamics.")
        clips = clips[:9]
    model = profile["builder"](terrain="flat")
    joint_names = profile["joint_names"]
    kp, kd = profile["kp"], profile["kd"]
    torque_limits = np.asarray(profile["torque_limits"], dtype=np.float64)
    foot_names = profile["foot_names"]
    foot_radius = 0.022
    control_dt, substeps = 0.02, 4
    gantry_kp, gantry_kd = 400.0, 40.0

    qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names]
    vadr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names]
    foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in foot_names]
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, profile["base_body"])
    mass = float(mujoco.mj_getTotalmass(model))

    def stance_mask(feet_ref):
        """Stance frames only; an isolated lowest-z frame is a swing endpoint."""
        lowest = feet_ref[:, :, 2] <= feet_ref[:, :, 2].min(axis=0) + 1e-6
        mask = lowest.copy()
        for k in range(len(lowest)):
            for leg in range(4):
                if lowest[k, leg]:
                    prev = lowest[k - 1, leg] if k > 0 else True
                    nxt = lowest[k + 1, leg] if k + 1 < len(lowest) else True
                    mask[k, leg] = prev or nxt
        return mask

    # [教学] 合成片段只含运动学目标，不含重力前馈。可选地先在“竖直自由、水平/姿态锁定”
    # 的站立姿态下测量 PD 静态误差，作为常值前馈加入关节目标（策略在训练中也会学到它）。
    gravity_bias = np.zeros(12)
    if use_bias:
        calib = mujoco.MjData(model)
        mujoco.mj_resetData(model, calib)
        calib.qpos[0:3] = [0.0, 0.0, profile["spawn_z"]]
        calib.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        calib.qpos[qadr] = profile["default_dof_pos"]
        mujoco.mj_forward(model, calib)
        hold = np.asarray(profile["default_dof_pos"], dtype=np.float64)
        bias_samples = []
        for step in range(150):
            calib.qpos[0:2] = [0.0, 0.0]
            calib.qvel[0:2] = 0.0
            calib.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            calib.qvel[3:6] = 0.0
            for _ in range(substeps):
                tau = np.clip(kp * (hold - calib.qpos[qadr]) - kd * calib.qvel[vadr],
                              -torque_limits, torque_limits)
                calib.ctrl[:] = tau
                mujoco.mj_step(model, calib)
            if step > 120:
                bias_samples.append(hold - calib.qpos[qadr])
        gravity_bias = np.mean(bias_samples, axis=0) if bias_samples else np.zeros(12)

    action_authority_deg = float(np.degrees(0.25))
    print(f"AMP_REPLAY robot={robot} clips={len(clips)} kp={kp} kd={kd} "
          f"torque_limits={torque_limits.tolist()} gantry={gantry_kp}/{gantry_kd} "
          f"action_authority={action_authority_deg:.1f}deg "
          f"gravity_bias_deg={np.round(np.degrees(gravity_bias), 2).tolist()}", flush=True)
    print(f"{'clip':16s} {'ref_slip':>8s} {'j_rmse':>7s} {'j_p95':>7s} {'tau_pk':>6s} "
          f"{'drift':>7s} {'base_z':>7s} {'lift95':>7s}  verdict", flush=True)

    rows = []
    for name, dt, weight, frames in clips:
        if clip_filter and clip_filter not in name:
            continue
        frames = np.asarray(frames, dtype=np.float64)
        n = len(frames)
        feet_ref = frames[:, 19:31].reshape(n, 4, 3)

        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = frames[0, 0:3]
        q0 = frames[0, 3:7]
        data.qpos[3:7] = [q0[3], q0[0], q0[1], q0[2]]
        data.qpos[qadr] = frames[0, 7:19]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        joint_err, torques, actuals, heights = [], [], [], []
        base_prev = frames[0, 0:3].copy()
        for k in range(1, n):
            q = frames[k, 3:7]
            quat_k = np.array([q[3], q[0], q[1], q[2]])
            base_target = frames[k, 0:3]
            base_vel = (frames[k, 0:3] - base_prev) / control_dt
            target = frames[k, 7:19] + gravity_bias
            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                pos_ref = base_prev + alpha * (base_target - base_prev)
                # [教学] 只约束水平与姿态：竖直方向自由，让四条腿真正承重，
                # 接触力与摩擦才是物理的；水平方向用弹簧-阻尼虚拟龙门架跟踪参考轨迹。
                data.qpos[3:7] = quat_k
                data.qvel[3:6] = 0.0
                data.xfrc_applied[base_id, :2] = mass * (
                    gantry_kp * (pos_ref[:2] - data.qpos[:2]) + gantry_kd * (base_vel[:2] - data.qvel[:2]))
                data.xfrc_applied[base_id, 2:] = 0.0
                tau = np.clip(kp * (target - data.qpos[qadr]) - kd * data.qvel[vadr],
                              -torque_limits, torque_limits)
                data.ctrl[:] = tau
                mujoco.mj_step(model, data)
            data.xfrc_applied[base_id, :] = 0.0
            base_prev = base_target.copy()
            joint_err.append(target - data.qpos[qadr])
            torques.append(np.clip(kp * (target - data.qpos[qadr]) - kd * data.qvel[vadr],
                                   -torque_limits, torque_limits))
            actuals.append(data.xpos[foot_ids].copy())
            heights.append(float(data.qpos[2]))

        joint_err = np.abs(np.asarray(joint_err))
        torques = np.abs(np.asarray(torques))
        actuals = np.asarray(actuals)
        core_mask = stance_mask(feet_ref)
        mask = core_mask[1:] & core_mask[:-1]

        world_ref = np.empty((n, 4, 3))
        for kk in range(n):
            qq = frames[kk, 3:7]
            quat_kk = np.array([qq[3], qq[0], qq[1], qq[2]])
            for leg in range(4):
                world_ref[kk, leg] = _quat_rotate_forward(quat_kk, feet_ref[kk, leg]) + frames[kk, 0:3]
        ref_steps = np.linalg.norm(np.diff(world_ref, axis=0), axis=2)
        ref_slip_mm = float(ref_steps[mask].max() * 1000) if mask.any() else 0.0

        drifts = []
        for leg in range(4):
            k = 0
            while k < len(mask):
                if not mask[k, leg]:
                    k += 1
                    continue
                j = k
                while j < len(mask) and mask[j, leg]:
                    j += 1
                if j - k >= 6:
                    drifts.append(float(np.linalg.norm(
                        actuals[j - 3, leg, :2] - actuals[k + 2, leg, :2])))
                k = j
        drift_mm = max(drifts) * 1000 if drifts else 0.0

        clearance = actuals[:, :, 2] - foot_radius
        lift_p95 = float(np.percentile(clearance, 95)) * 1000
        base_z = float(np.mean(heights[20:])) if len(heights) > 20 else float(np.mean(heights))

        rmse = float(np.sqrt(np.mean(joint_err ** 2)))
        p95 = float(np.percentile(joint_err, 95))
        tau_ratio = float(np.max(torques / torque_limits))
        # Feasible = actuators never saturate, the body is still carried, the clip
        # itself is slip-free and the swing arc clears usefully above the ground.
        verdict = ("PASS" if (tau_ratio <= 1.0 and base_z >= 0.20
                              and ref_slip_mm <= 2.0 and lift_p95 >= 25.0) else "CHECK")
        print(f"{name:16s} {ref_slip_mm:8.3f} {np.degrees(rmse):7.2f} {np.degrees(p95):7.2f} "
              f"{tau_ratio:6.3f} {drift_mm:7.2f} {base_z:7.3f} {lift_p95:7.1f}  {verdict}", flush=True)
        rows.append(dict(clip=name, reference_slip_mm=ref_slip_mm,
                         joint_rmse_deg=float(np.degrees(rmse)), joint_p95_deg=float(np.degrees(p95)),
                         torque_peak_ratio=tau_ratio, stance_drift_mm=drift_mm,
                         base_height_m=base_z, lift_p95_mm=lift_p95, verdict=verdict))

    if rows:
        worst_joint = max(rows, key=lambda r: r["joint_p95_deg"])
        worst_tau = max(rows, key=lambda r: r["torque_peak_ratio"])
        worst_drift = max(rows, key=lambda r: r["stance_drift_mm"])
        worst_lift = min(rows, key=lambda r: r["lift_p95_mm"])
        passed = sum(1 for r in rows if r["verdict"] == "PASS")
        print("AMP_REPLAY_SUMMARY "
              f"pass={passed}/{len(rows)} "
              f"worst_joint={worst_joint['clip']}:{worst_joint['joint_p95_deg']:.2f}deg "
              f"worst_tau={worst_tau['clip']}:{worst_tau['torque_peak_ratio']:.3f} "
              f"worst_drift={worst_drift['clip']}:{worst_drift['stance_drift_mm']:.2f}mm "
              f"worst_lift={worst_lift['clip']}:{worst_lift['lift_p95_mm']:.1f}mm", flush=True)
        if json_out is not None:
            import json
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps({"robot": robot, "rows": rows}, indent=2))
            print(f"AMP_REPLAY_JSON {json_out}", flush=True)


def view_amp_live(robot="go2", clip_filter=None, dynamics=False, legacy=False):
    """Open a MuJoCo window and play the synthetic AMP clips in real time.

    Kinematic mode (default) moves the reference pose directly, which is exactly
    the data the discriminator sees. Dynamics mode runs the same PD + virtual
    gantry replay used by ``--validate-amp`` so the open-loop sag is visible.
    Close the window to stop; clips loop until then.
    """
    import time
    import mujoco.viewer
    from graduation.rl.amp import synthesize_a1_procedural_omni, synthesize_go2_procedural_omni, synthesize_go2_mixed

    profile = ROBOT_PROFILES[robot]
    clips = (synthesize_go2_procedural_omni if legacy else synthesize_go2_mixed)() if robot == "go2" else synthesize_a1_procedural_omni()
    if dynamics and robot == "go2" and not legacy:
        clips = clips[:9]
    if clip_filter:
        clips = [c for c in clips if clip_filter in c[0]]
    if not clips:
        raise ValueError("No matching clip for this replay mode")
    model = profile["builder"](terrain="flat")
    data = mujoco.MjData(model)
    joint_names = profile["joint_names"]
    kp, kd = profile["kp"], profile["kd"]
    torque_limits = np.asarray(profile["torque_limits"], dtype=np.float64)
    qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names]
    vadr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names]
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, profile["base_body"])
    mass = float(mujoco.mj_getTotalmass(model))
    gantry_kp, gantry_kd = 400.0, 40.0

    print(f"AMP_LIVE robot={robot} clips={len(clips)} mode={'dynamics' if dynamics else 'kinematic'}", flush=True)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18
        viewer.cam.distance = 1.9
        while viewer.is_running():
            for name, dt, weight, frames in clips:
                if not viewer.is_running():
                    return
                frames = np.asarray(frames, dtype=np.float64)
                print(f"CLIP {name}", flush=True)
                if not dynamics and robot == "go2":
                    # [教学] 运动学演示按参考的台阶边界绘制台面；不参与接触动力学。
                    with viewer.lock():
                        scene = viewer.user_scn
                        scene.ngeom = 0
                        model.geom("floor").group = 5 if name.startswith("go2_") else 0
                        viewer.opt.geomgroup[5] = 0
                        if name.startswith("go2_"):
                            rise = float(frames[-1, 2] - frames[0, 2]) / 6
                            for index in range(-4, 12):
                                top = index * rise
                                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                    np.array([.15, .9, .7]), np.array([-.075 + (index + .5)*.30, 0., top - .7]),
                                    np.eye(3).ravel(), np.array([.5 + .1*(index%2), .56, .63, 1.], dtype=np.float32))
                                scene.ngeom += 1
                data.qpos[0:3] = frames[0, 0:3]
                q0 = frames[0, 3:7]
                data.qpos[3:7] = [q0[3], q0[0], q0[1], q0[2]]
                data.qpos[qadr] = frames[0, 7:19]
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                target_prev = frames[0, 7:19]
                for k in range(1, len(frames)):
                    q = frames[k, 3:7]
                    data.qpos[3:7] = [q[3], q[0], q[1], q[2]]
                    if dynamics:
                        data.qpos[0:3] = frames[k - 1, 0:3]
                        target = frames[k, 7:19]
                        for _ in range(4):
                            tau = np.clip(kp * (target - data.qpos[qadr]) - kd * data.qvel[vadr],
                                          -torque_limits, torque_limits)
                            data.ctrl[:] = tau
                            mujoco.mj_step(model, data)
                        target_prev = target
                    else:
                        data.qpos[0:3] = frames[k, 0:3]
                        data.qpos[qadr] = frames[k, 7:19]
                        data.qvel[:] = 0.0
                        mujoco.mj_forward(model, data)
                    viewer.cam.lookat[:] = [data.qpos[0] + 0.15, data.qpos[1], data.qpos[2]]
                    viewer.sync()
                    time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--method", choices=("s-him", "fully-snn"), default="s-him")
    parser.add_argument("--spawn-z", type=float, help="Override the policy replay spawn height in meters")
    parser.add_argument("--robot", choices=("a1", "go2"), default="a1")
    parser.add_argument("--validate-amp", action="store_true",
                        help="Replay synthetic AMP clips through PD dynamics instead of loading a policy.")
    parser.add_argument("--amp-legacy", action="store_true", help="Replay the historical 11 Go2 motions")
    parser.add_argument("--amp-clip", default=None, help="Substring filter for a single AMP clip.")
    parser.add_argument("--amp-json-out", type=Path, default=None)
    parser.add_argument("--amp-bias", action="store_true",
                        help="Add a calibrated constant gravity feedforward to the joint targets.")
    parser.add_argument("--amp-live", action="store_true", help="Open a MuJoCo window playing the AMP clips.")
    parser.add_argument("--amp-live-dynamics", action="store_true",
                        help="With --amp-live, simulate PD + gantry instead of kinematic playback.")
    parser.add_argument("--terrain", choices=("flat", "stairs"), default="stairs")
    parser.add_argument("--step-height", type=float, default=0.10)
    parser.add_argument("--command", type=float, nargs=3, default=[0.6, 0.0, 0.0])
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--live-seconds", type=float, default=45.0)
    args = parser.parse_args()

    if args.amp_live or args.amp_live_dynamics:
        view_amp_live(args.robot, args.amp_clip, dynamics=args.amp_live_dynamics, legacy=args.amp_legacy)
        return
    if args.validate_amp:
        validate_amp_replay(args.robot, args.amp_clip, args.amp_json_out, args.amp_bias, legacy=args.amp_legacy)
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --validate-amp is given")

    profile = ROBOT_PROFILES[args.robot].copy()
    if args.spawn_z is not None:
        if not 0 < args.spawn_z < float("inf"):
            parser.error("--spawn-z must be finite and positive")
        profile["spawn_z"] = args.spawn_z
    if args.method == "fully-snn":
        from graduation.methods.fully_snn.rma import load_rma_policy

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (checkpoint.get("robot", "a1") != args.robot
                or checkpoint.get("joint_names", profile["joint_names"]) != profile["joint_names"]):
            raise ValueError("RMA checkpoint robot or joint order mismatch")
        policy, iteration = load_rma_policy(checkpoint, 45, 238, 270, 12, "cpu")
    else:
        policy, iteration = load_shim_policy(args.checkpoint, expected_robot=args.robot)
    print(f"LOADED {args.method} iter={iteration} robot={args.robot} from {args.checkpoint}", flush=True)
    model = profile["builder"](terrain=args.terrain, step_height=args.step_height)

    analyze_and_render(model, policy, args.command, args.steps, args.sheet, args.step_height, 1.5, 0.31,
                       profile=profile)

    if args.live:
        import mujoco.viewer
        runner = Sim2SimRunner(model, policy, cmd=args.command,
                               **{key: profile[key] for key in ("kp", "kd", "action_scale", "hip_reduction",
                                                                "joint_names", "default_dof_pos", "foot_names",
                                                                "torque_limits", "spawn_z")})
        print("LIVE_VIEWER_OPENING (Blue=FL+RR, Orange=FR+RL; Space=pause, mouse=orbit/zoom)", flush=True)
        with mujoco.viewer.launch_passive(model, runner.data) as viewer:
            viewer.cam.azimuth = 128
            viewer.cam.elevation = -18
            viewer.cam.distance = 2.1
            t0 = time.monotonic()
            step_in_ep = 0
            while viewer.is_running() and (time.monotonic() - t0) < args.live_seconds:
                tick = time.monotonic()
                pos, _, _, _ = runner.step()
                viewer.cam.lookat[:] = [pos[0] + 0.15, pos[1], max(0.25, pos[2] - 0.05)]
                viewer.sync()
                step_in_ep += 1
                if step_in_ep >= args.steps or pos[2] < 0.12:
                    time.sleep(0.6)
                    runner.reset()
                    step_in_ep = 0
                dt_left = 0.02 - (time.monotonic() - tick)
                if dt_left > 0:
                    time.sleep(dt_left)


if __name__ == "__main__":
    main()
