"""Go2 reference motion library.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from .common import synthesize_omni


def synthesize_go2_procedural_omni(dt=0.02):
    """Generate Go2 canonical AMP clips using Unitree URDF link lengths.

    --- [教学导读] ---
    采用 Go2 髋部偏置与 0.213 m 大小腿重算 IK，重新生成关节速度和足端轨迹。
    0.30 m 与 Go2 奖励目标高度一致，作为本项目盲走与 AMP 的统一参考站高。
    合成参考仍是运动学先验，须通过 Go2 动力学回放核验可执行性。
    """
    return synthesize_omni(dt, robot="go2", base_height=0.30)
