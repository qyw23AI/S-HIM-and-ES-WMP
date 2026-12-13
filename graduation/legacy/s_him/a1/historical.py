"""Historical A1 D1 through D6 variants.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from .rough import SHIMA1RoughCmdCurCfg, SHIMA1RoughCmdCurCfgPPO


# --- [教学导读] ---
# 各方向继承当前粗糙地形基线。只覆盖表中列出的变量，三项速度相关奖励锁定。
class SHIMStairAmpCfg(SHIMA1RoughCmdCurCfg):
    """Use the rough-terrain baseline environment for the stair reference experiment."""


class SHIMStairAmpCfgPPO(SHIMA1RoughCmdCurCfgPPO):
    class amp(SHIMA1RoughCmdCurCfgPPO.amp):
        motion_set = "a1_procedural_stair_omni"
        obs_noise_std = 0.03


class SHIMLookaheadCfg(SHIMA1RoughCmdCurCfg):
    """Dual-target swing clearance: 10 cm lift plus a 3 cm riser margin, capped at 20 cm.

    --- [教学导读] ---
    历史 D2/D6 曾用“前瞻 + 0.115 m 抬脚目标”，等价于要求 12 cm 台阶抬 23.5 cm、
    16 cm 台阶抬 29.5 cm，超出正常摆动流形。现改为 l1_dual：
    平地抬 0.10 m；前方有台阶时只需比踏面再高 0.03 m；总需求硬上限 0.20 m。
    """

    class rewards(SHIMA1RoughCmdCurCfg.rewards):
        swing_clearance_mode = "l1_dual"
        swing_clearance_target = 0.08
        swing_clearance_step_margin = 0.03
        swing_clearance_max_height = 0.20

        class scales(SHIMA1RoughCmdCurCfg.rewards.scales):
            swing_clearance = -1.0
            stumble = -0.5


class SHIMLookaheadCfgPPO(SHIMA1RoughCmdCurCfgPPO):
    pass


class SHIMLinearSwingCfg(SHIMA1RoughCmdCurCfg):
    """Dual-target swing clearance shared by the airtime/curriculum/multiscale directions."""

    class rewards(SHIMA1RoughCmdCurCfg.rewards):
        swing_clearance_mode = "l1_dual"
        swing_clearance_target = 0.08
        swing_clearance_step_margin = 0.03
        swing_clearance_max_height = 0.20

        class scales(SHIMA1RoughCmdCurCfg.rewards.scales):
            swing_clearance = -1.0
            lin_vel_z = -0.5


class SHIMAirtimeCfg(SHIMLinearSwingCfg):
    class rewards(SHIMLinearSwingCfg.rewards):
        air_time_target = 0.24

        class scales(SHIMLinearSwingCfg.rewards.scales):
            lin_vel_z = -0.4
            base_height = -0.4
            orientation = -0.08
            feet_air_time = 0.25


class SHIMAirtimeCfgPPO(SHIMA1RoughCmdCurCfgPPO):
    pass


class SHIMOutboundCfg(SHIMLinearSwingCfg):
    class commands(SHIMA1RoughCmdCurCfg.commands):
        curriculum_init_x = 0.4
        # hold_episode_commands=True 时该值不生效，保留 20 s 仅作语义标注。
        resampling_time = 20.0
        hold_episode_commands = True

    class terrain(SHIMA1RoughCmdCurCfg.terrain):
        curriculum_min_downgrade_distance = 4.2


class SHIMOutboundCfgPPO(SHIMA1RoughCmdCurCfgPPO):
    pass


class SHIMMultiscaleCfg(SHIMLinearSwingCfg):
    class env(SHIMLinearSwingCfg.env):
        num_observations = 45 * 12


class SHIMMultiscaleCfgPPO(SHIMA1RoughCmdCurCfgPPO):
    class estimator(SHIMA1RoughCmdCurCfgPPO.estimator):
        history = 12
        width = 128
        multiscale_beta = True
        dual_spike_trace_readout = True


class SHIMReflexCfg(SHIMLookaheadCfg):
    commands = SHIMOutboundCfg.commands
    terrain = SHIMOutboundCfg.terrain

    class rewards(SHIMLookaheadCfg.rewards):
        class scales(SHIMLookaheadCfg.rewards.scales):
            lin_vel_z = -0.5
            base_height = -0.5


class SHIMReflexCfgPPO(SHIMStairAmpCfgPPO):
    class policy(SHIMA1RoughCmdCurCfgPPO.policy):
        actor_intra_feedback = True
        actor_proprio_error = False
