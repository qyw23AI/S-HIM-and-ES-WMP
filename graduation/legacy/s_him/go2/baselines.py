"""Go2 B0 comparison configurations.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from ..common.rough import RoughCfg
from .robot import SHIMGo2RoughCfg, SHIMGo2RoughCfgPPO


class SHIMGo2B0Cfg(SHIMGo2RoughCfg):
    """B0 new-round baseline on Go2: dual clearance, climb-aware curriculum, clean commands.

    --- [教学导读] ---
    本体为 Go2（A1 对齐的执行器：KP/KD=40/1.0、hip_reduction=1.0、出生 0.42 m、自碰撞关闭）。
    B0 只改变训练契约，不改机制：
      1. 指令 15 s 重采样、从 ±1.0/±0.5 起步，上限仍 ±2.0/±1.0，由 tracking 课程逐级 +0.2；
      2. 地形晋级使用 `curriculum_climb_bonus=1.0`（1 m 爬升折算 1 m 水平位移）；
      3. 净空改为 `l1_dual`：平地 0.08 m、前方台阶余量 0.03 m、总上限 0.20 m，权重 -1.0；
      4. 松绑爬楼垂向/高度惩罚（`lin_vel_z=-0.5, base_height=-0.5`）并加 `stumble=-0.5`；
      5. 算法 `desired_kl=0.07`、`entropy=0.002`，S-HIM 继承 `lr_min=5e-5`。
    AMP 只能使用 Go2 版本 `go2_procedural_omni`（暂无 Go2 台阶专用参考库）。
    """

    class commands(RoughCfg.commands):
        curriculum_init_x = 1.0
        curriculum_init_y = 0.5

    class terrain(SHIMGo2RoughCfg.terrain):
        curriculum_climb_bonus = 1.0
        curriculum_min_downgrade_distance = 4.2

    class rewards(SHIMGo2RoughCfg.rewards):
        swing_clearance_mode = "l1_dual"
        swing_clearance_target = 0.08
        swing_clearance_step_margin = 0.03
        swing_clearance_max_height = 0.20

        class scales(SHIMGo2RoughCfg.rewards.scales):
            swing_clearance = -1.0
            stumble = -0.5
            lin_vel_z = -0.5
            base_height = -0.5


class SHIMGo2B0CfgPPO(SHIMGo2RoughCfgPPO):
    """S-HIM policy on Go2 B0 with the wider KL budget and hidden-layer feedback."""

    class policy(SHIMGo2RoughCfgPPO.policy):
        actor_intra_feedback = True

    class algorithm(SHIMGo2RoughCfgPPO.algorithm):
        desired_kl = 0.07
        entropy_coef = 0.002

    class runner(SHIMGo2RoughCfgPPO.runner):
        experiment_name = "s_him_go2_b0_reflex_climb"


class HIMLocoGo2B0Cfg(SHIMGo2B0Cfg):
    """HIMLoco ANN baseline sharing the exact Go2 B0 environment, rewards and AMP."""


class HIMLocoGo2B0CfgPPO(SHIMGo2B0CfgPPO):
    """Select the native HIMLoco ANN on Go2 B0 with a fixed learning rate.

    --- [教学导读] ---
    上游 HIMPPO 的 KL 下限硬编码为 1e-5 且不可配置，冷启动容易被连续 /1.5 砍死；
    ANN 基线改用固定 8e-4，S-HIM 仍用自适应 + 5e-5，差异在实验记录中注明。
    """

    class algorithm(SHIMGo2B0CfgPPO.algorithm):
        schedule = "fixed"

    class runner(SHIMGo2B0CfgPPO.runner):
        experiment_name = "himloco_go2_b0_reflex_climb"

    class policy(SHIMGo2B0CfgPPO.policy):
        method = "himloco"
