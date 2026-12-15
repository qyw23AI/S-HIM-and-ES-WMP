"""Go2 reference motion library.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from .common import synthesize_omni


def synthesize_go2_procedural_omni(dt=0.02, *, base_height=0.30):
    """Generate Go2 canonical AMP clips using Unitree URDF link lengths.

    --- [教学导读] ---
    采用 Go2 髋部偏置与 0.213 m 大小腿重算 IK，重新生成关节速度和足端轨迹。
    0.30 m 与 Go2 奖励目标高度一致，作为本项目盲走与 AMP 的统一参考站高。
    合成参考仍是运动学先验，须通过 Go2 动力学回放核验可执行性。
    """
    return synthesize_omni(dt, robot="go2", base_height=base_height)


STAIRS = {
    "go2_up_06cm": ("12-go2_up_06cm.txt",
                         "34472e52fc27fa658b19691f4ad78f058dd1efb42c9f331f4b8ec4abe2bd82fd"),
    "go2_up_08cm": ("13-go2_up_08cm.txt",
                         "4d4c436a82c99839c2b7138530cf9fdc79de88962978a4e8a82a6259148d6df5"),
    "go2_up_10cm": ("14-go2_up_10cm.txt",
                         "a6b7d74bd9bb31e15f2e5a332fe10e1f719d7cca2754538a33509903e3bb89a0"),
    "go2_down_06cm": ("15-go2_down_06cm.txt",
                         "4abbf52021ab9f4ccbd360dd22f8da9dddb8c983f8de2088a6a41725f42794a7"),
    "go2_down_08cm": ("16-go2_down_08cm.txt",
                         "6fbb2641b9c8c1f23177f6db739910bc2594a41891bae9794a31c604a171f186"),
    "go2_down_10cm": ("17-go2_down_10cm.txt",
                         "f30ff047bf98a18f14a03d744f60edd474dc463ffccfca63464c4bbbdac5479c"),
}


def synthesize_go2_mixed(dt=0.02):
    """Combine nine planar motions with six fixed-rate stair references.

    --- [教学导读] ---
    按组先分配概率质量，再在组内归一。楼梯保留原始 50 Hz 采样时钟，
    控制周期只决定采样的两帧间隔，不应改变台阶上升和下降速度。
    """
    import hashlib
    import json
    from pathlib import Path
    import numpy as np

    flat = [c for c in synthesize_go2_procedural_omni(dt) if c[0] not in ("arc_left", "arc_right")]
    total = sum(c[2] for c in flat)
    result = [(name, period, .5 * w / total, frames) for name, period, w, frames in flat]
    folder = Path(__file__).with_name("stairs")
    for direction, mass in (("up", .35), ("down", .15)):
        for height in (6, 8, 10):
            name = f"go2_{direction}_{height:02d}cm"
            filename, expected = STAIRS[name]
            path = folder / filename
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Stair asset hash mismatch: {path}")
            data = json.loads(raw)
            frames = np.asarray(data["Frames"], dtype=np.float32)
            if frames.shape != (181, 49) or not np.isfinite(frames).all() or data["FrameDuration"] != .02:
                raise ValueError(f"Invalid stair reference: {path}")
            result.append((name, .02, mass / 3, frames))
    return result
