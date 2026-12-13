"""Go2 history, terrain and clearance ablations.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from .baselines import SHIMGo2B0Cfg, SHIMGo2B0CfgPPO


class SHIMGo2B0H8Cfg(SHIMGo2B0Cfg):
    """B0 variant R2: widen the proprio history from 6 to 8 frames (160 ms).

    --- [教学导读] ---
    唯一变量是记忆长度：环境观测由 270 维扩到 360 维，GRSN 的 `history` 同步改为 8。
    这样 S-HIM 与 ANN 看到完全相同的历史窗口，避免“S-HIM 用 8 帧、ANN 用 6 帧”的
    隐性不公平。其余奖励、课程、AMP、净空与 B0 逐项一致。
    """

    class env(SHIMGo2B0Cfg.env):
        num_observations = 45 * 8


class SHIMGo2B0H8CfgPPO(SHIMGo2B0CfgPPO):
    class estimator(SHIMGo2B0CfgPPO.estimator):
        history = 8

    class runner(SHIMGo2B0CfgPPO.runner):
        experiment_name = "s_him_go2_b0_h8"


class HIMLocoGo2B0H8Cfg(SHIMGo2B0H8Cfg):
    """HIMLoco ANN control for R2 with the same 8-frame observation window."""


class HIMLocoGo2B0H8CfgPPO(SHIMGo2B0H8CfgPPO):
    class algorithm(SHIMGo2B0H8CfgPPO.algorithm):
        schedule = "fixed"

    class runner(SHIMGo2B0H8CfgPPO.runner):
        experiment_name = "himloco_go2_b0_h8"

    class policy(SHIMGo2B0H8CfgPPO.policy):
        method = "himloco"


class SHIMGo2B0H12Cfg(SHIMGo2B0Cfg):
    """B0 variant R6: widen the proprio history from 6 to 12 frames (240 ms).

    --- [教学导读] ---
    与 R2 同构，只把窗口拉到 12 帧（540 维）。该变体依赖 R2 的正向收益才启动，
    否则更长窗口只会放大能耗（实测 h12 比 h6 高约 45%）而不改善楼梯通过率。
    """

    class env(SHIMGo2B0Cfg.env):
        num_observations = 45 * 12


class SHIMGo2B0H12CfgPPO(SHIMGo2B0CfgPPO):
    class estimator(SHIMGo2B0CfgPPO.estimator):
        history = 12

    class runner(SHIMGo2B0CfgPPO.runner):
        experiment_name = "s_him_go2_b0_h12"


class HIMLocoGo2B0H12Cfg(SHIMGo2B0H12Cfg):
    """HIMLoco ANN control for R6 with the same 12-frame observation window."""


class HIMLocoGo2B0H12CfgPPO(SHIMGo2B0H12CfgPPO):
    class algorithm(SHIMGo2B0H12CfgPPO.algorithm):
        schedule = "fixed"

    class runner(SHIMGo2B0H12CfgPPO.runner):
        experiment_name = "himloco_go2_b0_h12"

    class policy(SHIMGo2B0H12CfgPPO.policy):
        method = "himloco"


class SHIMGo2B0Stairs40Cfg(SHIMGo2B0Cfg):
    """B0 variant R3: raise the up-stairs share from 30% to 40% of terrain columns.

    --- [教学导读] ---
    地形比例 `[smooth, rough, stairs_up, stairs_down, discrete]` 由 `[0.1,0.2,0.3,0.3,0.1]`
    改为 `[0.1,0.2,0.4,0.2,0.1]`：上楼梯列由 6/20 增到 8/20（+33%），下楼梯相应减少。
    主表仍用 B0 原比例，R3 只进附录，避免用“更多楼梯环境”冒充算法改进。
    """

    class terrain(SHIMGo2B0Cfg.terrain):
        terrain_proportions = [0.1, 0.2, 0.4, 0.2, 0.1]


class SHIMGo2B0Stairs40CfgPPO(SHIMGo2B0CfgPPO):
    class runner(SHIMGo2B0CfgPPO.runner):
        experiment_name = "s_him_go2_b0_stairs40"


class HIMLocoGo2B0Stairs40Cfg(SHIMGo2B0Stairs40Cfg):
    """HIMLoco ANN control for R3 with the identical 40% up-stairs terrain."""


class HIMLocoGo2B0Stairs40CfgPPO(SHIMGo2B0Stairs40CfgPPO):
    class algorithm(SHIMGo2B0Stairs40CfgPPO.algorithm):
        schedule = "fixed"

    class runner(SHIMGo2B0Stairs40CfgPPO.runner):
        experiment_name = "himloco_go2_b0_stairs40"

    class policy(SHIMGo2B0Stairs40CfgPPO.policy):
        method = "himloco"


class SHIMGo2B0Swing09Cfg(SHIMGo2B0Cfg):
    """B0 variant R9: raise the flat swing target to 0.09 m with weight -1.5.

    --- [教学导读] ---
    R9 在 R8（q_err）基础上只改净空：目标 0.08 -> 0.09 m，权重 -1.0 -> -1.5。
    目的是验证 B0 抬腿偏低是否由“净空信号太弱”导致；`max_height=0.20` 保持不变，
    因此 12 cm 台阶的需求仍是 `min(0.12+0.03, 0.20)=0.15 m`，不会被过度放大。
    """

    class rewards(SHIMGo2B0Cfg.rewards):
        swing_clearance_target = 0.09

        class scales(SHIMGo2B0Cfg.rewards.scales):
            swing_clearance = -1.5


class SHIMGo2B0Swing09CfgPPO(SHIMGo2B0CfgPPO):
    class runner(SHIMGo2B0CfgPPO.runner):
        experiment_name = "s_him_go2_b0_swing09"
