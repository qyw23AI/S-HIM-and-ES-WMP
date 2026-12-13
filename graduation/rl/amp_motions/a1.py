"""A1 reference motion libraries and legacy signatures.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

import numpy as np

from .common import OMNI_SPECS as A1_PROCEDURAL_OMNI_SPECS, inverse_kinematics_base, synthesize_omni


def a1_inverse_kinematics_base(foot_pos_base, *, robot="a1"):
    return inverse_kinematics_base(foot_pos_base, robot=robot)


def synthesize_a1_procedural_omni(dt=0.02, base_height=0.30, foot_radius=0.02, cycles=4, *,
                                specs=A1_PROCEDURAL_OMNI_SPECS, robot="a1"):
    return synthesize_omni(dt, base_height, foot_radius, cycles, specs=specs, robot=robot)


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
