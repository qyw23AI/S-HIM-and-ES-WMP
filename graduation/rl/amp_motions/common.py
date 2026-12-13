"""Shared gait sampling and inverse kinematics.

--- [教学导读] ---
共用步态时间表，按指定本体的几何尺寸解算关节角，不能直接互换关节轨迹。
"""

import numpy as np


def inverse_kinematics_base(foot_pos_base, *, robot):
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


OMNI_SPECS = (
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


def synthesize_omni(dt=0.02, base_height=0.30, foot_radius=0.02, cycles=4, *,
                                specs=OMNI_SPECS, robot):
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

        joint_pos = inverse_kinematics_base(foot_pos, robot=robot).astype(np.float64)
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
