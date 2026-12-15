"""Go2 geometry, controller, rough terrain and AMP.

--- [教学导读] ---
机型专属配置显式绑定本体与参考动作，历史任务保持原参数。
"""

from graduation.paths import ROOT

from ..common.rough import RoughCfg, RoughCfgPPO


class SHIMGo2HeightCfg(RoughCfg):
    """Stage the project Go2 reward height before robot asset integration.

    --- [教学导读] ---
    目标高度 0.30 m 为本项目明确选定值，与 Go2 AMP 参考站高一致。
    抬腿奖励与 A1 主线完全对齐（`swing_clearance = 0.0`，目标 0.10 m）：
    两套本体使用同一奖励口径，才能把差异只归因到机器人几何与执行器。
    """

    class rewards(RoughCfg.rewards):
        base_height_target = 0.30
        swing_clearance_target = 0.10

        class scales(RoughCfg.rewards.scales):
            swing_clearance = 0.0


class SHIMGo2HeightCfgPPO(RoughCfgPPO):
    """Pair the staged Go2 height with geometry-matched AMP references.

    --- [教学导读] ---
    AMP 与机身目标高度使用同一 0.30 m 标准；Go2 参考片段的髋偏置与大小腿长度
    由 URDF 重算，但奖励、观测与判别器超参保持与 A1 主线逐项一致。
    """

    class amp(RoughCfgPPO.amp):
        motion_set = "go2_omni_stairs_v1"

class SHIMGo2RoughCfg(SHIMGo2HeightCfg):
    """Configure Go2 geometry and A1-aligned actuators with the S-HIM observation contract.

    --- [教学导读] ---
    Go2 URDF 深度优先顺序为 FL/FR/RL/RR，各腿按 hip/thigh/calf 排列；AMP 按关节名重排。
    默认关节角数值与宇树官方一致（髋左+0.1/右-0.1，前腿大腿0.8、后腿1.0、小腿-1.5），
    也与 A1 主线完全相同，因此零点不需要重映射。

    【为什么 PD、出生高度、自碰撞都对齐 A1？】
    宇树官方 Go2 训练用 KP=20/KD=0.5、出生高度 0.42 m、关闭自碰撞；本项目要回答的是
    “同一奖励/课程/训练预算下，S-HIM 与 HIMLoco 在 A1 与 Go2 上的相对表现”，
    因此**本体间只允许几何与关节限幅不同**，执行器与初始化必须同口径：
    - `stiffness = 40 / damping = 1.0`：与 A1 主线一致；Go2 关节力矩上限 23.7/35.55 Nm
      由 URDF 提供，实际会被力矩裁剪，因此不会因为高刚度而无限出力；
    - `hip_reduction = 1.0`：A1 主线为 1.0；WTW 的 0.5 属于另一套动作约定，不混用；
    - `action_scale = 0.25 / decimation = 4`：两者本来就与官方相同；
    - 出生高度 `0.42 m`：与 A1 主线一致，落地后由高度奖励收敛到 0.30 m 目标站高。
    官方 20/0.5 与 0.34 m 的记录保留在 `docs/S-HIM/go2/migration_notes.md`，便于真机部署时回查。
    """

    class asset(SHIMGo2HeightCfg.asset):
        file = str(ROOT / "third_party/upstream/unitree_rl_gym/resources/robots/go2/urdf/go2.urdf")
        name = "go2"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        # [教学] 与 A1 主线一致：1 表示关闭自碰撞。官方 Go2 同样为 1。
        self_collisions = 1

    class control(SHIMGo2HeightCfg.control):
        stiffness = {"joint": 40.0}
        damping = {"joint": 1.0}
        hip_reduction = 1.0
        action_scale = 0.25
        decimation = 4

    class init_state(SHIMGo2HeightCfg.init_state):
        pos = [0.0, 0.0, 0.42]


class SHIMGo2RoughCfgPPO(SHIMGo2HeightCfgPPO):
    """Keep the S-HIM policy contract and swap in Go2 kinematic AMP references.

    --- [教学导读] ---
    策略与 A1 主线完全同构：45维单帧观测 ×6帧历史、GRSN(width=64)、
    Actor 隐藏层 256/128；仅 AMP 参考片段换成 Go2 几何合成版（站高 0.30 m）。
    判据观测沿用主线的 `wmp30`（12 关节角 + 机体系线/角速度 + 12 关节速度，仅判别器可见）。
    """

    class runner(SHIMGo2HeightCfgPPO.runner):
        experiment_name = "s_him_go2_rough"


class HIMLocoGo2RoughCfg(SHIMGo2RoughCfg):
    """Share Go2 dynamics, rewards and AMP for the ANN control experiment.

    --- [教学导读] ---
    与脉冲任务共用本体配置，便于同训练预算的算法比较。
    """


class HIMLocoGo2RoughCfgPPO(SHIMGo2RoughCfgPPO):
    """Select the native HIMLoco ANN within the shared Go2 task.

    --- [教学导读] ---
    仅切换策略方法，保留Go2任务的奖励、课程与AMP数据。
    """

    class policy(SHIMGo2RoughCfgPPO.policy):
        method = "himloco"
