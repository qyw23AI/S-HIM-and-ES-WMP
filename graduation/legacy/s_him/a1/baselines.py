"""A1 B0 comparison configurations.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from .historical import SHIMReflexCfg, SHIMReflexCfgPPO
from .rough import SHIMA1RoughCmdCurCfg


class SHIMB0Cfg(SHIMReflexCfg):
    """B0 new-round baseline: D6 mechanisms with clean commands and climb-aware curriculum.

    --- [教学导读] ---
    B0 以 D6（台阶 AMP + 层内反馈 + l1_dual 净空 + stumble -0.5 + 松绑垂向/高度惩罚）
    为底，只改三处“训练契约”而不改机制：
      1. 指令改回主线节奏：`resampling_time=15 s`、整回合不 hold、从 ±1.0/±0.5 起步，
         上限仍是 ±2.0/±1.0（由 tracking 课程逐级 +0.2）；
      2. 地形晋级使用 `curriculum_climb_bonus=1.0`：1 m 爬升折算 1 m 水平位移；
      3. 去掉 12 维 `q_err`（它是观测的确定性函数，无新信息）。
    算法侧把 `desired_kl` 提到 0.07、`entropy_coef` 降到 0.002，避免 D6 后期把 lr
    连续砍到 2e-5 的平台；`lr_min=5e-5` 由 A1 主线继承。
    """

    class commands(SHIMA1RoughCmdCurCfg.commands):
        resampling_time = 15.0
        curriculum_init_x = 1.0
        curriculum_init_y = 0.5

    class terrain(SHIMReflexCfg.terrain):
        curriculum_climb_bonus = 1.0


class SHIMB0CfgPPO(SHIMReflexCfgPPO):
    """S-HIM policy on B0 with a wider KL budget and lower entropy pressure."""

    class algorithm(SHIMReflexCfgPPO.algorithm):
        desired_kl = 0.07
        entropy_coef = 0.002

    class runner(SHIMReflexCfgPPO.runner):
        experiment_name = "s_him_a1_b0_reflex_climb"


class HIMLocoB0Cfg(SHIMB0Cfg):
    """HIMLoco ANN baseline sharing the exact same B0 environment, rewards and AMP.

    --- [教学导读] ---
    与 B0 的 S-HIM 任务共用本体、奖励、课程与 AMP，只切换策略方法，
    用于“同条件 ANN 对照”。12 维误差输入与层内反馈属于 S-HIM 专属字段，ANN 路径忽略。
    """


class HIMLocoB0CfgPPO(SHIMB0CfgPPO):
    """Select the native HIMLoco ANN inside the shared B0 task.

    --- [教学导读] ---
    上游 HIMPPO 的自适应 KL 调度把下限硬编码为 1e-5，且无配置项；在 4096 环境冷启动时
    容易一轮内被连续 /1.5 砍到 1e-5。为保证 ANN 基线可训练，B0 的 ANN 改用固定学习率
    8e-4；S-HIM 仍用自适应调度 + 5e-5 下限。两者差异在实验记录中单独说明。
    """

    class algorithm(SHIMB0CfgPPO.algorithm):
        schedule = "fixed"

    class runner(SHIMB0CfgPPO.runner):
        experiment_name = "himloco_a1_b0_reflex_climb"

    class policy(SHIMB0CfgPPO.policy):
        method = "himloco"
