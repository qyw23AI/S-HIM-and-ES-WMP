"""Go2 B0 comparison configurations.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from ..common.base import BlindBaseCfg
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
    AMP 只能使用 Go2 版本 `go2_omni_stairs_v1`（九段平地与六段楼梯）。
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


class SHIMGo2UpstreamCfg(SHIMGo2B0Cfg):
    """Use the upstream reward scales with the Go2 B0 terrain and commands.

    --- [教学导读] ---
    只替换奖励尺度。出生姿态、指令采样、地形课程和观测沿用现有 Go2，
    避免把奖励对照与机型适配混在一起。
    """

    class rewards(SHIMGo2B0Cfg.rewards):
        class scales(BlindBaseCfg.rewards.scales):
            pass


class SHIMGo2B0DiagCfg(SHIMGo2B0Cfg):
    """Add weak diagonal support shaping to Go2 B0.

    --- [教学导读] ---
    平地权重 0.3，明显起伏区域降到四分之一。
    """

    class rewards(SHIMGo2B0Cfg.rewards):
        class scales(SHIMGo2B0Cfg.rewards.scales):
            diagonal_trot = 0.3


class SHIMGo2B0Linz15Cfg(SHIMGo2B0Cfg):
    """Increase the vertical base velocity penalty on Go2 B0.

    --- [教学导读] ---
    由 -0.5 改为 -1.5，单独检查上下弹跳是否减少。
    """

    class rewards(SHIMGo2B0Cfg.rewards):
        class scales(SHIMGo2B0Cfg.rewards.scales):
            lin_vel_z = -1.5


class SHIMGo2B0ClearSoftCfg(SHIMGo2B0Cfg):
    """Reduce the flat clearance target and the shortfall penalty.

    --- [教学导读] ---
    平地净空目标降到 6 cm，惩罚减半，台阶前瞻余量不变。
    """

    class rewards(SHIMGo2B0Cfg.rewards):
        swing_clearance_target = 0.06

        class scales(SHIMGo2B0Cfg.rewards.scales):
            swing_clearance = -0.5


class SHIMGo2UpstreamDiagCfg(SHIMGo2UpstreamCfg):
    """Add the same diagonal support shaping to the upstream reward scales.

    --- [教学导读] ---
    与 B0 对角组使用同一门槛和权重，保留上游尺度作为奖励底盘。
    """

    class rewards(SHIMGo2UpstreamCfg.rewards):
        class scales(SHIMGo2UpstreamCfg.rewards.scales):
            diagonal_trot = 0.3


# [教学] ANN 与 S-HIM 共用环境；每类方法仍使用自己原来的 B0 优化器。
HIMLocoGo2UpstreamCfg = SHIMGo2UpstreamCfg
HIMLocoGo2B0DiagCfg = SHIMGo2B0DiagCfg
HIMLocoGo2B0Linz15Cfg = SHIMGo2B0Linz15Cfg
HIMLocoGo2B0ClearSoftCfg = SHIMGo2B0ClearSoftCfg
HIMLocoGo2UpstreamDiagCfg = SHIMGo2UpstreamDiagCfg

SHIMGo2UpstreamCfgPPO = SHIMGo2B0CfgPPO
SHIMGo2B0DiagCfgPPO = SHIMGo2B0CfgPPO
SHIMGo2B0Linz15CfgPPO = SHIMGo2B0CfgPPO
SHIMGo2B0ClearSoftCfgPPO = SHIMGo2B0CfgPPO
SHIMGo2UpstreamDiagCfgPPO = SHIMGo2B0CfgPPO

HIMLocoGo2UpstreamCfgPPO = HIMLocoGo2B0CfgPPO
HIMLocoGo2B0DiagCfgPPO = HIMLocoGo2B0CfgPPO
HIMLocoGo2B0Linz15CfgPPO = HIMLocoGo2B0CfgPPO
HIMLocoGo2B0ClearSoftCfgPPO = HIMLocoGo2B0CfgPPO
HIMLocoGo2UpstreamDiagCfgPPO = HIMLocoGo2B0CfgPPO
