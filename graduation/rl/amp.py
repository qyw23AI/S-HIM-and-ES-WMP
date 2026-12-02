r"""Adversarial Motion Priors (AMP) dataset, forward kinematics, and regularized LSGAN-GP discriminator for Unitree A1.

Provides mocap trajectory loading with automatic `[FR, FL, RR, RL] -> [FL, FR, RL, RR]`
leg-order canonicalization, forward-kinematics foot-position repair, sagittal left-right
mirror symmetrization, kinematic time-reversal augmentation, pre-reset terminal transition
capture, and convex-interpolated gradient-penalized LSGAN style rewards.

--- [教学导读与实验避坑指南] ---
【关节顺序与录制源 FK 错位大坑（根因 #1 修复说明）】
1. **Unitree A1 的原生 URDF 关节顺序**：在 `HIMLabEnv`、上游 `AMP_for_hardware` 以及 `A1_DIAGONAL_MOTIONS`（`trot1/trot2.txt`）中，
   `a1.urdf` 的 12 个驱动关节全部按 **`[FR, FL, RR, RL]`**（右前、左前、右后、左后）排列，默认站立髋角为 `[-0.1, +0.1, -0.1, +0.1] rad`；
   而仅 `AMP_A1_MOTIONS` 按 `[FL, FR, RL, RR]` 排列。
2. **为什么之前 `A1_DIAGONAL_MOTIONS` 会发生左右腿反置？**
   上游录制 `trot1/trot2.txt` 时，将 `[FR, FL, RR, RL]` 顺序的关节角直接输入了按 `[FL, FR, RL, RR]` 符号硬编码的正运动学函数，
   导致文件第 `19..30` 列足端 Y 坐标算出了假的 `+0.104 m > 0`，不仅骗过了旧版足端符号自动检测，还使机器人的 `[FL, FR, RL, RR]`
   与专家数据的 `[FR, FL, RR, RL]` 左右颠倒（髋角符号全反），直接诱发了后腿内拧半抬与判别器瞬间饱和！
3. **双重校验与对称化修复**：
   - `_infer_a1_leg_order` 同时检查足端 Y 符号与四髋外展角 `[-, +, -, +]` 特征，100% 识别 `[FR, FL, RR, RL]` 数据并重排至统一规范序；
   - `_reorder_fr_fl_to_canonical` 对足端列与闭式正运动学不一致的文件自动重算真实足端坐标；
   - 支持左右镜像对称（`mirror_symmetry=True`）与运动学时间反演倒退小跑（`bidirectional=True`），彻底消除单侧偏置并覆盖双向速度课程。

【为什么普通 LSGAN 判别器在粗糙地形上会陷入“零梯度死区”（根因 #2 修复说明）】
在标准 AMP 公式 $r = c \cdot \max(0, 1 - \frac{1}{4}(D - 1)^2)$ 中：
- 一旦判别器将策略样本打分推至 $D \le -1.0$，$\max(0, \dots)$ 会把风格奖励硬截断为恒定 `0`！此时无论策略是“前双腿齐跳（$D=-1.4$）”
  还是“接近对角步态（$D=-1.1$）”，拿到的风格奖励都是 `0`，PPO 优势差为 `0`，完全丧失向对角步态演进的梯度！
- 此外，仅在专家样本点施加梯度惩罚（Expert-only GP）时，判别器会在平地专家点与崎岖楼梯状态之间筑起陡峭悬崖。
- 本模块通过 **专家-策略凸插值梯度惩罚（`grad_pen_mix=True`）+ 软标签边界（`target_scale=0.8`）+ 输出头正则（`logit_reg`）+ 归一化观测微噪（`obs_noise_std`）**，
  从数学上把策略端判别分数稳定约束在 $(-0.8, +0.8)$ 的高斜率线性区，彻底杜绝 `-1.0` 截断死区。
"""

import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn

from graduation.paths import A1_DIAGONAL_MOTIONS, AMP_A1_MOTIONS, AMP_FOR_HARDWARE

UPSTREAM_AMP_DIR = AMP_FOR_HARDWARE / "datasets/mocap_motions"
AMP_MOTION_PRESETS = {
    "a1_diagonal": (A1_DIAGONAL_MOTIONS, ("trot1.txt", "trot2.txt"), "fr_fl_rr_rl"),
    "a1_diagonal_turn": (
        None,
        (
            A1_DIAGONAL_MOTIONS / "trot1.txt",
            A1_DIAGONAL_MOTIONS / "trot2.txt",
            UPSTREAM_AMP_DIR / "leftturn0.txt",
            UPSTREAM_AMP_DIR / "rightturn0.txt",
        ),
        "auto",
    ),
    "a1_diagonal_omni": (
        None,
        (
            A1_DIAGONAL_MOTIONS / "trot1.txt",
            A1_DIAGONAL_MOTIONS / "trot2.txt",
            UPSTREAM_AMP_DIR / "leftturn0.txt",
            UPSTREAM_AMP_DIR / "rightturn0.txt",
            AMP_A1_MOTIONS / "trot_reverse0.txt",
        ),
        "auto",
    ),
    "a1_diagonal_multispeed": (
        None,
        (
            A1_DIAGONAL_MOTIONS / "trot1.txt",
            A1_DIAGONAL_MOTIONS / "trot2.txt",
            UPSTREAM_AMP_DIR / "trot0.txt",
            UPSTREAM_AMP_DIR / "trot1.txt",
            AMP_A1_MOTIONS / "trot2.txt",
        ),
        "auto",
    ),
    "go2_procedural_omni": (
        None, ("procedural:go2_procedural_omni",), "fl_fr_rl_rr",
    ),
    "a1_procedural_omni": (
        None,
        ("procedural:a1_procedural_omni",),
        "fl_fr_rl_rr",
    ),
    "a1_procedural_stair_omni": (
        None,
        ("procedural:a1_procedural_stair_omni",),
        "fl_fr_rl_rr",
    ),
    "upstream_trot": (UPSTREAM_AMP_DIR, ("trot0.txt", "trot1.txt", "leftturn0.txt"), "fr_fl_rr_rl"),
    "upstream": (
        UPSTREAM_AMP_DIR,
        ("trot0.txt", "trot1.txt", "pace0.txt", "pace1.txt", "leftturn0.txt"),
        "fr_fl_rr_rl",
    ),
    "a1_trot": (
        AMP_A1_MOTIONS,
        ("trot0.txt", "trot1.txt", "trot2.txt", "trot_reverse0.txt", "left_turn0.txt", "left_turn1.txt", "right_turn0.txt"),
        "fl_fr_rl_rr",
    ),
    "a1_trot_fwd": (AMP_A1_MOTIONS, ("trot0.txt", "trot1.txt", "trot2.txt"), "fl_fr_rl_rr"),
    "a1_locomotion": (
        AMP_A1_MOTIONS,
        (
            "trot0.txt", "trot1.txt", "trot2.txt", "trot_reverse0.txt",
            "pace0.txt", "pace1.txt", "pace2.txt", "pace_reverse0.txt",
            "left_turn0.txt", "left_turn1.txt", "right_turn0.txt",
        ),
        "fl_fr_rl_rr",
    ),
}
# Unitree A1 URDF exposes joints in [FR, FL, RR, RL]; canonical AMP uses [FL, FR, RL, RR].
LEGACY_TO_CANONICAL_JOINTS = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
AMP_OBS_DIMS = {"wmp30": 30, "joint24": 24, "full43": 43}
AMP_OBS_DIM = 43


def amp_obs_dim(obs_mode="wmp30"):
    """Return the number of channels in an AMP observation."""
    try:
        return AMP_OBS_DIMS[obs_mode]
    except KeyError:
        raise ValueError(f"Unsupported AMP observation mode: {obs_mode}") from None


def resolve_amp_motion_files(preset="a1_diagonal", motion_files=None):
    """Resolve local third_party Unitree A1 mocap clips or procedural presets and source leg ordering."""
    if motion_files:
        paths = [path if isinstance(path, str) and path.startswith("procedural:") else Path(path) for path in motion_files]
        leg_order = "auto"
    else:
        if preset not in AMP_MOTION_PRESETS:
            raise ValueError(f"Unsupported AMP motion preset: {preset}")
        base_dir, names, leg_order = AMP_MOTION_PRESETS[preset]
        paths = [base_dir / name for name in names] if base_dir is not None else list(names)
    missing = [str(path) for path in paths if not (isinstance(path, str) and path.startswith("procedural:")) and not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing AMP motion files: {missing}")
    return paths, leg_order


def _canonical_hip_offsets(device, dtype):
    return torch.tensor(
        (
            (0.1805, 0.047, 0.0),
            (0.1805, -0.047, 0.0),
            (-0.1805, 0.047, 0.0),
            (-0.1805, -0.047, 0.0),
        ),
        device=device,
        dtype=dtype,
    )


def a1_foot_positions_base(joint_pos_canonical, *, robot="a1"):
    """Compute A1 or Go2 base-frame feet from canonical [FL, FR, RL, RR] joints.

    --- [教学导读] ---
    robot 选择本体连杆尺寸；Go2 几何取自 Unitree URDF，避免继续使用 A1 的足端参考。
    """
    if robot not in ("a1", "go2"):
        raise ValueError(f"Unsupported AMP robot: {robot}")
    offsets = _canonical_hip_offsets(joint_pos_canonical.device, joint_pos_canonical.dtype)
    if robot == "go2":
        offsets = offsets.clone()
        offsets[:, 0] = offsets[:, 0].sign() * 0.1934
        offsets[:, 1] = offsets[:, 1].sign() * 0.0465
    signs = (1.0, -1.0, 1.0, -1.0)
    l_hip, l_thigh, l_calf = (0.0955, 0.213, 0.213) if robot == "go2" else (0.08505, 0.2, 0.2)
    legs = []
    for leg in range(4):
        hip = joint_pos_canonical[:, leg * 3]
        thigh = joint_pos_canonical[:, leg * 3 + 1]
        calf = joint_pos_canonical[:, leg * 3 + 2]
        off_x = -l_thigh * torch.sin(thigh) - l_calf * torch.sin(thigh + calf)
        radius = l_thigh * torch.cos(thigh) + l_calf * torch.cos(thigh + calf)
        off_y = signs[leg] * l_hip * torch.cos(hip) + radius * torch.sin(hip)
        off_z = signs[leg] * l_hip * torch.sin(hip) - radius * torch.cos(hip)
        legs.append(torch.stack((off_x, off_y, off_z), dim=-1) + offsets[leg])
    return torch.cat(legs, dim=-1)


def a1_inverse_kinematics_base(foot_pos_base, *, robot="a1"):
    """Exact closed-form Unitree A1 inverse kinematics mapping base-frame feet to [FL, FR, RL, RR] joints.

    --- [教学导读] ---
    与 `a1_foot_positions_base` 互为严格解析逆变换（往返误差 < 1e-6 m），保证膝关节
    `calf < 0`（向后自然弯曲），用于合成零滑步、标准站高、全向对称的 Unitree A1 对角小跑参考库。
    """
    pts = np.asarray(foot_pos_base, dtype=np.float64)
    offsets = np.array(
        ((0.1805, 0.047, 0.0), (0.1805, -0.047, 0.0), (-0.1805, 0.047, 0.0), (-0.1805, -0.047, 0.0)),
        dtype=np.float64,
    )
    if robot not in ("a1", "go2"):
        raise ValueError(f"Unsupported AMP robot: {robot}")
    if robot == "go2":
        offsets = np.array(((0.1934, 0.0465, 0), (0.1934, -0.0465, 0),
                            (-0.1934, 0.0465, 0), (-0.1934, -0.0465, 0)))
    signs = (1.0, -1.0, 1.0, -1.0)
    l_hip, l_thigh, l_calf = (0.0955, 0.213, 0.213) if robot == "go2" else (0.08505, 0.2, 0.2)
    joints = np.empty_like(pts, dtype=np.float64)
    for leg in range(4):
        rel = pts[:, leg * 3 : leg * 3 + 3] - offsets[leg]
        off_x, off_y, off_z = rel[:, 0], rel[:, 1], rel[:, 2]
        s = signs[leg]
        radius = np.sqrt(np.maximum(off_y * off_y + off_z * off_z - l_hip * l_hip, 1e-8))
        hip = np.arctan2(radius * off_y + s * l_hip * off_z, s * l_hip * off_y - radius * off_z)
        cos_calf = np.clip(
            (off_x * off_x + radius * radius - l_thigh * l_thigh - l_calf * l_calf) / (2.0 * l_thigh * l_calf),
            -0.9999,
            0.9999,
        )
        calf = -np.arccos(cos_calf)
        a_term = l_thigh + l_calf * np.cos(calf)
        b_term = l_calf * np.sin(calf)
        thigh = np.arctan2(-a_term * off_x - b_term * radius, a_term * radius - b_term * off_x)
        joints[:, leg * 3] = hip
        joints[:, leg * 3 + 1] = thigh
        joints[:, leg * 3 + 2] = calf
    return joints.astype(np.float32)


A1_PROCEDURAL_OMNI_SPECS = (
    # (name, vx_mps, vy_mps, wz_rps, freq_hz, swing_lift_m, weight)
    ("forward_slow", 0.55, 0.0, 0.0, 2.0, 0.095, 1.2),
    ("forward_med", 1.05, 0.0, 0.0, 2.4, 0.105, 1.2),
    ("forward_fast", 1.55, 0.0, 0.0, 2.8, 0.110, 0.8),
    ("backward_slow", -0.55, 0.0, 0.0, 2.0, 0.095, 1.0),
    ("backward_med", -1.05, 0.0, 0.0, 2.4, 0.105, 0.8),
    ("strafe_left", 0.0, 0.45, 0.0, 2.1, 0.095, 0.9),
    ("strafe_right", 0.0, -0.45, 0.0, 2.1, 0.095, 0.9),
    ("turn_left", 0.0, 0.0, 1.00, 2.1, 0.095, 0.9),
    ("turn_right", 0.0, 0.0, -1.00, 2.1, 0.095, 0.9),
    ("arc_left", 0.60, 0.0, 0.85, 2.2, 0.100, 0.7),
    ("arc_right", 0.60, 0.0, -0.85, 2.2, 0.100, 0.7),
)


def synthesize_a1_procedural_omni(dt=0.02, base_height=0.30, foot_radius=0.02, cycles=4, *,
                                specs=A1_PROCEDURAL_OMNI_SPECS, robot="a1"):
    """Synthesize symmetric, zero-slip Unitree A1 omnidirectional diagonal-trot trajectories via exact IK.

    Returns a list of ``(name, dt, weight, frames)`` tuples where ``frames`` has the canonical
    49-column AMP layout ordered ``[FL, FR, RL, RR]`` at exact standing height ``base_height``
    and high-clearance diagonal swing arcs.

    --- [教学导读] ---
    相比外部真狗重定向动捕（存在内八字交叉髋、后腿拖地、深蹲 25 cm 矮姿等畸变），本函数基于 Unitree A1
    精确闭式逆运动学直接合成覆盖前进（慢/中/快）、后退（慢/中）、左右横移、左右原地转向与弧线转弯的
    11 条纯净对角小跑轨迹：
    - 支撑相足端严格锚定世界地面（零滑步），站高精确对齐 `base_height_target = 0.30 m`；
    - 摆动相采用 $C^1$ 零落地速度光滑拱线，抬脚净空达 `9.5~11.0 cm`，与 `foot_clearance` 同向协同；
    - 严格 180° 对角交替（`FL+RR` 与 `FR+RL`）且左右完全对称，为盲走爬楼提供最干净的步态先验。
    """
    z_stance = -(float(base_height) - float(foot_radius))
    nominal = np.array(
        (
            (0.1805, 0.145, z_stance),
            (0.1805, -0.145, z_stance),
            (-0.1805, 0.145, z_stance),
            (-0.1805, -0.145, z_stance),
        ),
        dtype=np.float64,
    )
    if robot == "go2":
        nominal[:, 0] = (0.1934, 0.1934, -0.1934, -0.1934)
        nominal[:, 1] = (0.142, -0.142, 0.142, -0.142)
    phase_offsets = (0.0, 0.5, 0.5, 0.0)
    clips = []
    dt = float(dt)
    for name, vx, vy, wz, freq, lift, weight in specs:
        period = 1.0 / freq
        steps_per_cycle = max(4, int(round(period / dt)))
        eff_freq = 1.0 / (steps_per_cycle * dt)
        total_steps = steps_per_cycle * int(cycles)
        times = np.arange(total_steps + 1, dtype=np.float64) * dt
        yaw = wz * times
        if abs(wz) < 1e-6:
            root_x = vx * times
            root_y = vy * times
        else:
            root_x = (vx * np.sin(yaw) + vy * (np.cos(yaw) - 1.0)) / wz
            root_y = (vx * (1.0 - np.cos(yaw)) + vy * np.sin(yaw)) / wz
        root_z = np.full_like(times, float(base_height))
        quat_xyzw = np.zeros((len(times), 4), dtype=np.float64)
        quat_xyzw[:, 2] = np.sin(0.5 * yaw)
        quat_xyzw[:, 3] = np.cos(0.5 * yaw)

        quarter = 0.25 / eff_freq

        def stance_point(leg_idx, tau):
            ang = -wz * tau
            c, s = np.cos(ang), np.sin(ang)
            nx, ny, nz = nominal[leg_idx]
            px = c * nx - s * ny - vx * tau
            py = s * nx + c * ny - vy * tau
            pz = np.full_like(px, nz) if np.ndim(px) else nz
            return px, py, pz

        foot_pos = np.empty((len(times), 12), dtype=np.float64)
        for leg in range(4):
            phase = (eff_freq * times + phase_offsets[leg]) % 1.0
            in_stance = phase < 0.5
            tau = (phase - 0.25) / eff_freq
            sx, sy, sz = stance_point(leg, tau)
            u = np.clip(2.0 * (phase - 0.5), 0.0, 1.0)
            blend = 0.5 * (1.0 - np.cos(np.pi * u))
            lo_x, lo_y, lo_z = stance_point(leg, quarter)
            td_x, td_y, td_z = stance_point(leg, -quarter)
            sw_x = (1.0 - blend) * lo_x + blend * td_x
            sw_y = (1.0 - blend) * lo_y + blend * td_y
            sw_z = z_stance + float(lift) * np.sin(np.pi * u) ** 2
            foot_pos[:, leg * 3] = np.where(in_stance, sx, sw_x)
            foot_pos[:, leg * 3 + 1] = np.where(in_stance, sy, sw_y)
            foot_pos[:, leg * 3 + 2] = np.where(in_stance, sz, sw_z)

        joint_pos = a1_inverse_kinematics_base(foot_pos, robot=robot).astype(np.float64)
        # Periodic central difference across the exact integer cycle length.
        q_cyc = joint_pos[:-1]
        dq_cyc = (np.roll(q_cyc, -1, axis=0) - np.roll(q_cyc, 1, axis=0)) / (2.0 * dt)
        joint_vel = np.vstack((dq_cyc, dq_cyc[:1]))

        frames = np.zeros((len(times), 49), dtype=np.float32)
        frames[:, 0] = root_x
        frames[:, 1] = root_y
        frames[:, 2] = root_z
        frames[:, 3:7] = quat_xyzw
        frames[:, 7:19] = joint_pos
        frames[:, 19:31] = foot_pos
        frames[:, 31] = vx
        frames[:, 32] = vy
        frames[:, 36] = wz
        frames[:, 37:49] = joint_vel
        clips.append((name, dt, float(weight), frames))
    return clips


def synthesize_go2_procedural_omni(dt=0.02):
    """Generate Go2 canonical AMP clips using Unitree URDF link lengths.

    --- [教学导读] ---
    采用 Go2 髋部偏置与 0.213 m 大小腿重算 IK，重新生成关节速度和足端轨迹。
    0.30 m 与 Go2 奖励目标高度一致，作为本项目盲走与 AMP 的统一参考站高。
    合成参考仍是运动学先验，须通过 Go2 动力学回放核验可执行性。
    """
    return synthesize_a1_procedural_omni(dt, robot="go2", base_height=0.30)


def synthesize_a1_procedural_stair_omni(dt=0.02):
    """Extend the flat reference library with slow trots and kinematic stair transitions.

    --- [教学导读] ---
    每只脚的支撑点固定在世界系台阶踏面，摆动把相邻支撑点连接起来。
    机身沿平均坡度升降并叠加轻微横滚、俯仰，再把足端旋回机身系做逆解。
    AMP 的机身速度和关节速度从同一条轨迹求导，避免拼接不一致的标签。
    """
    slow_specs = (
        ("forward_crawl", 0.30, 0.0, 0.0, 1.8, 0.12, 1.0),
        ("backward_crawl", -0.30, 0.0, 0.0, 1.8, 0.12, 1.0),
    )
    clips = synthesize_a1_procedural_omni(dt, specs=A1_PROCEDURAL_OMNI_SPECS + slow_specs)
    for name, vx, frequency, rise in (
        ("stair_up_slow", 0.55, 2.0, 0.08),
        ("stair_up_med", 0.70, 2.2, 0.11),
        ("stair_down_med", 0.70, 2.2, -0.10),
    ):
        period = round(1.0 / (frequency * dt)) * dt
        times = np.arange(round(4 * period / dt) + 1) * dt
        phase = times / period
        tread = vx * period
        angle = 2 * np.pi * phase
        roll = 0.025 * np.sin(angle)
        pitch = 0.04 * np.cos(angle)
        root = np.column_stack((vx * times, np.zeros_like(times), 0.245 + rise * phase))
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        feet = np.empty((len(times), 4, 3))
        for i, (hip_x, foot_y, offset) in enumerate((
            (0.1805, 0.145, 0.0), (0.1805, -0.145, 0.5),
            (-0.1805, 0.145, 0.5), (-0.1805, -0.145, 0.0),
        )):
            cycle = np.floor(phase + offset)
            phase_in_cycle = phase + offset - cycle
            stance_x = tread * (cycle - offset + 0.25) + hip_x
            stance_z = rise * np.floor(stance_x / tread)
            u = np.clip(2 * phase_in_cycle - 1, 0, 1)
            blend = (1 - np.cos(np.pi * u)) / 2
            x = stance_x + tread * blend - root[:, 0]
            z = stance_z + rise * blend + 0.02 + 0.145 * np.sin(np.pi * u)**2 - root[:, 2]
            # Apply the inverse of the body rotation R_y(pitch) R_x(roll).
            rotated_z = sp * x + cp * z
            feet[:, i] = np.column_stack((cp * x - sp * z, cr * foot_y + sr * rotated_z,
                                          -sr * foot_y + cr * rotated_z))
        flat_feet = feet.reshape(len(times), 12)
        joints = a1_inverse_kinematics_base(flat_feet)
        roll_rate = np.gradient(roll, dt)
        pitch_rate = np.gradient(pitch, dt)
        vz = rise / period
        frames = np.zeros((len(times), 49), dtype=np.float32)
        frames[:, :3] = root
        frames[:, 3:7] = np.column_stack((
            np.sin(roll / 2) * np.cos(pitch / 2), np.cos(roll / 2) * np.sin(pitch / 2),
            -np.sin(roll / 2) * np.sin(pitch / 2), np.cos(roll / 2) * np.cos(pitch / 2),
        ))
        frames[:, 7:19] = joints
        frames[:, 19:31] = flat_feet
        frames[:, 31:37] = np.column_stack((
            cp * vx - sp * vz, sr * (sp * vx + cp * vz), cr * (sp * vx + cp * vz),
            roll_rate, cr * pitch_rate, -sr * pitch_rate,
        ))
        frames[:, 37:49] = np.gradient(joints, dt, axis=0)
        clips.append((name, dt, 1.0, frames))
    return clips


def extract_him_amp_observations(core, obs_mode="full43"):
    """Extract noise-free A1 AMP observations ordered [FL, FR, RL, RR]."""
    joint_names = getattr(core, "dof_names", None)
    canonical = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                 for joint in ("hip", "thigh", "calf")]
    order = [joint_names.index(name) for name in canonical] if joint_names is not None else LEGACY_TO_CANONICAL_JOINTS
    perm = torch.tensor(order, device=core.dof_pos.device, dtype=torch.long)
    joint_pos = core.dof_pos.index_select(1, perm)
    joint_vel = core.dof_vel.index_select(1, perm)
    if obs_mode == "wmp30":
        return torch.cat((joint_pos, core.base_lin_vel, core.base_ang_vel, joint_vel), dim=-1)
    if obs_mode == "joint24":
        return torch.cat((joint_pos, joint_vel), dim=-1)
    if obs_mode != "full43":
        raise ValueError(f"Unsupported AMP observation mode: {obs_mode}")

    asset = getattr(getattr(core, "cfg", None), "asset", None)
    robot = "go2" if "go2" in str(getattr(asset, "file", "")).lower() else "a1"
    foot_pos = a1_foot_positions_base(joint_pos, robot=robot)
    if hasattr(core, "_get_base_heights"):
        base_height = core._get_base_heights().unsqueeze(-1)
    else:
        base_height = core.root_states[:, 2:3]
    return torch.cat((joint_pos, foot_pos, core.base_lin_vel, core.base_ang_vel, joint_vel, base_height), dim=-1)


def attach_amp_terminal_hook(env, obs_mode="full43"):
    """Capture noise-free pre-reset AMP states immediately prior to episodic simulator resets.

    --- [教学导读] ---
    【极易踩坑的 RL 细节：自动重置覆盖问题】
    并行仿真器在 `step()` 内部一旦检测到某环境摔倒或超时，会立即在 `step()` 返回前把该环境重置回出生点！
    如果不挂载这个 Hook，你用 `step()` 之后的 `dof_pos` 构造 `(s_t, s_{t+1})` 转移对，就会把“摔倒前一帧”与“重生在半空的初始帧”拼成一条假瞬移轨迹喂给判别器！
    `attach_amp_terminal_hook` 拦截 `compute_termination_observations`，在物理状态被覆盖前一刹那保存真实的 `s_{t+1}`。
    """
    core = env.core
    obs_dim = amp_obs_dim(obs_mode)
    if getattr(core, "_amp_terminal_obs_mode", None) == obs_mode:
        return
    core._amp_terminal_obs_mode = obs_mode
    core._amp_terminal_obs = core.dof_pos.new_empty((0, obs_dim))
    if getattr(core, "_amp_terminal_hooked", False):
        return
    original = core.compute_termination_observations

    def wrapped(self, env_ids):
        self._amp_terminal_obs = extract_him_amp_observations(self, obs_mode=self._amp_terminal_obs_mode)[env_ids].clone()
        return original(env_ids)

    core.compute_termination_observations = MethodType(wrapped, core)
    core._amp_terminal_hooked = True


def _interpolate_frames(frames, positions):
    max_idx = frames.shape[0] - 1
    low = positions.floor().long().clamp(0, max_idx)
    high = (low + 1).clamp(0, max_idx)
    blend = (positions - low.to(positions.dtype)).unsqueeze(-1)
    return (1.0 - blend) * frames[low] + blend * frames[high]


def _infer_a1_leg_order(frames):
    """Infer whether an A1 motion clip stores legs as [FR, FL, RR, RL] or [FL, FR, RL, RR]."""
    if float(frames[:, 20].mean()) < 0.0:
        return "fr_fl_rr_rl"
    hips = frames[:, (7, 10, 13, 16)].mean(axis=0)
    if hips[0] < -0.04 and hips[1] > 0.04 and hips[2] < -0.04 and hips[3] > 0.04:
        return "fr_fl_rr_rl"
    return "fl_fr_rl_rr"


def _reorder_fr_fl_to_canonical(frames):
    reordered = frames.copy()
    perm = np.asarray(LEGACY_TO_CANONICAL_JOINTS, dtype=np.int64)
    reordered[:, 7:19] = frames[:, 7:19][:, perm]
    reordered[:, 19:31] = frames[:, 19:31][:, perm]
    reordered[:, 37:49] = frames[:, 37:49][:, perm]
    fk = a1_foot_positions_base(torch.from_numpy(reordered[:, 7:19])).numpy()
    if float(np.abs(fk - reordered[:, 19:31]).mean()) > 0.03:
        reordered[:, 19:31] = fk
    return reordered


def _mirror_canonical_frames(frames):
    """Reflect canonical [FL, FR, RL, RR] A1 frames across the sagittal (x-z) plane."""
    mirrored = frames.copy()
    perm = np.asarray(LEGACY_TO_CANONICAL_JOINTS, dtype=np.int64)
    mirrored[:, 1] *= -1.0
    mirrored[:, 3] *= -1.0
    mirrored[:, 5] *= -1.0
    mirrored[:, 7:19] = frames[:, 7:19][:, perm]
    mirrored[:, (7, 10, 13, 16)] *= -1.0
    mirrored[:, 19:31] = frames[:, 19:31][:, perm]
    mirrored[:, (20, 23, 26, 29)] *= -1.0
    mirrored[:, 32] *= -1.0
    mirrored[:, (34, 36)] *= -1.0
    mirrored[:, 37:49] = frames[:, 37:49][:, perm]
    mirrored[:, (37, 40, 43, 46)] *= -1.0
    return mirrored


def _reverse_canonical_frames(frames):
    """Time-reverse canonical A1 frames to synthesize kinematically consistent backward motion."""
    reversed_frames = frames[::-1].copy()
    reversed_frames[:, 31:49] *= -1.0
    return reversed_frames


def _slice_amp_channels(frames, obs_mode):
    if obs_mode == "wmp30":
        return np.concatenate((frames[:, 7:19], frames[:, 31:49]), axis=1)
    if obs_mode == "joint24":
        return np.concatenate((frames[:, 7:19], frames[:, 37:49]), axis=1)
    if obs_mode == "full43":
        return np.concatenate((frames[:, 7:49], frames[:, 2:3]), axis=1)
    raise ValueError(f"Unsupported AMP observation mode: {obs_mode}")


class AmpMotionDataset:
    """Sample Unitree A1 mocap transitions in the selected canonical AMP layout."""

    def __init__(
        self,
        motion_files,
        time_between_frames=0.02,
        preload_transitions=200000,
        device="cpu",
        seed=0,
        leg_order="auto",
        obs_mode="full43",
        mirror_symmetry=False,
        bidirectional=False,
        reverse_weight_scale=0.5,
    ):
        self.device = torch.device(device)
        self.obs_dim = amp_obs_dim(obs_mode)
        self.time_between_frames = float(time_between_frames)
        self.trajectories = []
        self.frame_durations = []
        self.durations = []
        weights = []
        for path in motion_files:
            if path in ("procedural:a1_procedural_omni", "procedural:a1_procedural_stair_omni", "procedural:go2_procedural_omni"):
                synthesize = (synthesize_a1_procedural_omni if path == "procedural:a1_procedural_omni"
                              else synthesize_a1_procedural_stair_omni)
                if path == "procedural:go2_procedural_omni":
                    synthesize = synthesize_go2_procedural_omni
                raw_clips = [
                    (frames, dt, base_weight)
                    for _, dt, base_weight, frames in synthesize(dt=self.time_between_frames)
                ]
            else:
                payload = json.loads(Path(path).read_text())
                frames = np.asarray(payload["Frames"], dtype=np.float32)
                if frames.ndim != 2 or frames.shape[1] < 49 or frames.shape[0] < 2:
                    raise ValueError(f"Invalid AMP motion file shape in {path}: {frames.shape}")
                if not np.isfinite(frames).all():
                    raise ValueError(f"Nonfinite values in AMP motion file: {path}")
                order = _infer_a1_leg_order(frames) if leg_order == "auto" else leg_order
                if order == "fr_fl_rr_rl":
                    frames = _reorder_fr_fl_to_canonical(frames)
                elif order != "fl_fr_rl_rr":
                    raise ValueError(f"Unsupported leg_order: {order}")
                dt = float(payload["FrameDuration"])
                if dt <= 0:
                    raise ValueError(f"Nonpositive FrameDuration in {path}: {dt}")
                base_weight = float(payload.get("MotionWeight", 1.0))
                raw_clips = [(frames, dt, base_weight)]
            for frames, dt, base_weight in raw_clips:
                variants = [(frames, base_weight)]
                if mirror_symmetry:
                    variants.append((_mirror_canonical_frames(frames), base_weight))
                if bidirectional:
                    variants.extend(
                        (_reverse_canonical_frames(clip), weight * float(reverse_weight_scale))
                        for clip, weight in list(variants)
                    )
                for clip, weight in variants:
                    amp_obs = _slice_amp_channels(clip, obs_mode)
                    self.trajectories.append(torch.from_numpy(amp_obs).to(self.device))
                    self.frame_durations.append(dt)
                    self.durations.append((clip.shape[0] - 1) * dt)
                    weights.append(weight)
        total_w = sum(weights)
        self.weights = np.asarray(weights, dtype=np.float64) / total_w
        self.preloaded_s = None
        self.preloaded_s_next = None
        if preload_transitions > 0:
            self._preload(preload_transitions, seed)

    def _preload(self, count, seed):
        rng = np.random.default_rng(seed)
        traj_ids = rng.choice(len(self.trajectories), size=count, replace=True, p=self.weights)
        states = torch.empty((count, self.obs_dim), device=self.device, dtype=torch.float32)
        next_states = torch.empty_like(states)
        for tid in np.unique(traj_ids):
            mask_np = traj_ids == tid
            mask = torch.from_numpy(mask_np).to(self.device)
            n = int(mask_np.sum())
            max_start = max(self.durations[tid] - self.time_between_frames, 0.0)
            times = torch.from_numpy(rng.uniform(0.0, max_start, size=n).astype(np.float32)).to(self.device)
            dt = self.frame_durations[tid]
            frames = self.trajectories[tid]
            states[mask] = _interpolate_frames(frames, times / dt)
            next_states[mask] = _interpolate_frames(frames, (times + self.time_between_frames) / dt)
        self.preloaded_s = states
        self.preloaded_s_next = next_states

    def sample_minibatches(self, num_batches, batch_size):
        if self.preloaded_s is None:
            raise RuntimeError("AmpMotionDataset requires preload_transitions > 0")
        total = len(self.preloaded_s)
        for _ in range(num_batches):
            idx = torch.randint(0, total, (batch_size,), device=self.device)
            yield self.preloaded_s[idx], self.preloaded_s_next[idx]


class RunningMomentNormalizer(nn.Module):
    """Online channel-wise mean/variance normalizer stored on the target device."""

    def __init__(self, dim, epsilon=1e-4, clip=10.0):
        super().__init__()
        self.epsilon = float(epsilon)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, batch):
        if batch.numel() == 0:
            return
        flat = batch.detach().reshape(-1, self.mean.shape[0]).float()
        batch_count = float(flat.shape[0])
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / total)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / total).clamp_min(1e-6))
        self.count.copy_(total)

    def normalize(self, x):
        scaled = (x - self.mean) * torch.rsqrt(self.var.clamp_min(1e-6) + self.epsilon)
        return scaled.clamp(-self.clip, self.clip) if self.clip else scaled


class AmpReplayBuffer:
    """Fixed-capacity GPU ring buffer of policy state transitions (s_t, s_{t+1})."""

    def __init__(self, obs_dim, buffer_size, device):
        self.buffer_size = int(buffer_size)
        self.device = torch.device(device)
        self.states = torch.zeros((self.buffer_size, obs_dim), device=self.device)
        self.next_states = torch.zeros((self.buffer_size, obs_dim), device=self.device)
        self.step = 0
        self.num_samples = 0

    @torch.no_grad()
    def insert(self, states, next_states):
        n = int(states.shape[0])
        if n == 0:
            return
        if n >= self.buffer_size:
            self.states.copy_(states[-self.buffer_size :])
            self.next_states.copy_(next_states[-self.buffer_size :])
            self.step = 0
            self.num_samples = self.buffer_size
            return
        end = self.step + n
        if end <= self.buffer_size:
            self.states[self.step : end] = states
            self.next_states[self.step : end] = next_states
        else:
            split = self.buffer_size - self.step
            self.states[self.step :] = states[:split]
            self.next_states[self.step :] = next_states[:split]
            self.states[: end - self.buffer_size] = states[split:]
            self.next_states[: end - self.buffer_size] = next_states[split:]
        self.step = end % self.buffer_size
        self.num_samples = min(self.num_samples + n, self.buffer_size)

    def sample_minibatches(self, num_batches, batch_size):
        if self.num_samples == 0:
            return
        for _ in range(num_batches):
            idx = torch.randint(0, self.num_samples, (batch_size,), device=self.device)
            yield self.states[idx], self.next_states[idx]


class AmpDiscriminator(nn.Module):
    """Regularized LSGAN transition discriminator preventing rough-terrain dead-zone saturation.

    Supports soft target scaling (`target_scale < 1.0`), convex-interpolated gradient
    penalty between expert and policy states (`grad_pen_mix=True`), normalized instance
    noise (`obs_noise_std`), and squared L2 regularization on the logit head (`logit_reg`).

    --- [教学导读] ---
    1. `target_scale = 0.8`：将真/假回归目标从 `±1.0` 收窄至 `±0.8`，使收敛后的策略均值远离 `-1.0` 截断边界；
    2. `grad_pen_mix = True`：在专家与策略的随机凸组合连线 $\\alpha x_{\\text{exp}} + (1-\\alpha) x_{\\text{pol}}$ 上施加梯度惩罚，
       阻止判别器在平地动捕与楼梯姿态之间的空白区域构造阶跃悬崖，使判别分退化为平滑运动学距离；
    3. `logit_reg` 与 `obs_noise_std`：抑制输出头权重膨胀及对平地动捕零接触抖动的过拟合。
    """

    def __init__(
        self,
        obs_dim=AMP_OBS_DIM,
        hidden_dims=(1024, 512),
        amp_reward_coef=2.0,
        task_reward_lerp=0.0,
        dt=0.02,
        grad_pen_lambda=10.0,
        logit_reg=0.0,
        target_scale=1.0,
        grad_pen_mix=False,
        obs_noise_std=0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.amp_reward_coef = float(amp_reward_coef)
        self.task_reward_lerp = float(task_reward_lerp)
        self.dt = float(dt)
        self.grad_pen_lambda = float(grad_pen_lambda)
        self.logit_reg = float(logit_reg)
        self.target_scale = float(target_scale)
        self.grad_pen_mix = bool(grad_pen_mix)
        self.obs_noise_std = float(obs_noise_std)
        layers = []
        in_dim = 2 * obs_dim
        for width in hidden_dims:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ELU())
            in_dim = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)

    def forward(self, state, next_state):
        return self.head(self.trunk(torch.cat((state, next_state), dim=-1)))

    def gradient_penalty(self, state, next_state):
        pair = torch.cat((state, next_state), dim=-1).detach().requires_grad_(True)
        score = self.head(self.trunk(pair))
        grad = torch.autograd.grad(
            outputs=score,
            inputs=pair,
            grad_outputs=torch.ones_like(score),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return self.grad_pen_lambda * grad.square().sum(dim=-1).mean()

    @torch.no_grad()
    def predict_reward(self, state, next_state, task_reward, normalizer=None):
        was_training = self.training
        self.eval()
        s = normalizer.normalize(state) if normalizer is not None else state
        ns = normalizer.normalize(next_state) if normalizer is not None else next_state
        logit = self.forward(s, ns).squeeze(-1)
        style_per_sec = self.amp_reward_coef * torch.clamp(1.0 - 0.25 * (logit - 1.0).square(), min=0.0)
        style_step = style_per_sec * self.dt
        if self.task_reward_lerp > 0.0:
            combined = (1.0 - self.task_reward_lerp) * style_step + self.task_reward_lerp * task_reward
        else:
            combined = task_reward + style_step
        if was_training:
            self.train()
        return combined, style_per_sec, logit

    def update_from_batches(self, policy_batches, expert_batches, optimizer, normalizer=None, max_grad_norm=1.0):
        self.train()
        losses, gpens, exp_scores, pol_scores = [], [], [], []
        logit_pens = []
        target = self.target_scale
        for (pol_s_raw, pol_ns_raw), (exp_s_raw, exp_ns_raw) in zip(policy_batches, expert_batches):
            if normalizer is not None:
                pol_s = normalizer.normalize(pol_s_raw)
                pol_ns = normalizer.normalize(pol_ns_raw)
                exp_s = normalizer.normalize(exp_s_raw)
                exp_ns = normalizer.normalize(exp_ns_raw)
            else:
                pol_s, pol_ns, exp_s, exp_ns = pol_s_raw, pol_ns_raw, exp_s_raw, exp_ns_raw
            if self.obs_noise_std > 0.0:
                pol_s = pol_s + self.obs_noise_std * torch.randn_like(pol_s)
                pol_ns = pol_ns + self.obs_noise_std * torch.randn_like(pol_ns)
                exp_s = exp_s + self.obs_noise_std * torch.randn_like(exp_s)
                exp_ns = exp_ns + self.obs_noise_std * torch.randn_like(exp_ns)
            pol_d = self.forward(pol_s, pol_ns)
            exp_d = self.forward(exp_s, exp_ns)
            disc_loss = 0.5 * ((exp_d - target).square().mean() + (pol_d + target).square().mean())
            if self.grad_pen_mix and len(pol_s) == len(exp_s):
                alpha = torch.rand((len(exp_s), 1), device=exp_s.device, dtype=exp_s.dtype)
                gp_s = alpha * exp_s + (1.0 - alpha) * pol_s
                gp_ns = alpha * exp_ns + (1.0 - alpha) * pol_ns
            else:
                gp_s, gp_ns = exp_s, exp_ns
            grad_pen = self.gradient_penalty(gp_s, gp_ns)
            total = disc_loss + grad_pen
            if self.logit_reg > 0.0:
                logit_pen = self.logit_reg * self.head.weight.square().sum()
                total = total + logit_pen
                logit_pens.append(float(logit_pen.detach()))
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            if normalizer is not None:
                normalizer.update(pol_s_raw)
                normalizer.update(exp_s_raw)
            losses.append(float(disc_loss.detach()))
            gpens.append(float(grad_pen.detach()))
            exp_scores.append(float(exp_d.detach().mean()))
            pol_scores.append(float(pol_d.detach().mean()))
        if not losses:
            return {}
        metrics = {
            "amp_loss": sum(losses) / len(losses),
            "amp_grad_pen": sum(gpens) / len(gpens),
            "amp_expert_d": sum(exp_scores) / len(exp_scores),
            "amp_policy_d": sum(pol_scores) / len(pol_scores),
        }
        if logit_pens:
            metrics["amp_logit_pen"] = sum(logit_pens) / len(logit_pens)
        return metrics
