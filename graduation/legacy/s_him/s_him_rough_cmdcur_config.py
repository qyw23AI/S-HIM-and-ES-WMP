"""S-HIM rough-terrain configuration with membrane readout and body-velocity AMP.

--- [教学导读] ---
当前主线已关闭 swing_clearance，D2/D6 关闭前瞻奖励；D6 不再添加12维关节误差。
下文 L7 记录保留历史参数背景，当前生效值以类定义为准。
前进和侧移速度指令的半幅均从 0.2 m/s 开始。每五个环境分配一个高速样本，使其分布在各地形列。
当有数据的高、低速组平均单步线速度追踪得分均超过上限的 0.70 时，半幅增加 0.2 m/s，
最终范围为 vx ∈ [-2.0, 2.0]、vy ∈ [-1.0, 1.0] m/s。

【L7：针对 L6 两个已验证根因的定向修正】
L6 复盘（MuJoCo 闭环 + FFT 实测）定位到两个问题：① 动作主频 7.80 Hz、79.4% 能量在 5 Hz 以上，
二阶抖动 smoothness raw = 6.050（理想 2.5 Hz 小跑仅 0.471，差 12.8 倍），根源是 L6 把
`action_rate=0.0, smoothness=0.0` 且 `dof_acc=-5e-8` 放得过松；② 平地抬脚仅 2.9~4.1 cm，
卡在 8 cm 楼梯立面前，而旧 `foot_clearance` 用机身系高度平方，88.2% 惩罚落在支撑脚，
反而奖励蹲姿。因此 L7：
- 恢复一阶/二阶防抖：`action_rate=-0.008`、`smoothness=-0.01`，并把 `dof_acc` 收紧到 `-1.0e-7`
  （仍比原版 `-2.5e-7` 轻 2.5 倍，避免压制爬楼爆发力矩）；
- 关闭有支撑脚偏置的旧 `foot_clearance`（置 0.0），改用新增的世界系地形相对单边抬腿项
  `swing_clearance = -4.0`（`target = 0.10 m`，超过目标零惩罚，支撑脚因水平速度近零零偏置）；
- 任务总分从 3.0 收缩到 2.2（`tracking_lin_vel=1.5, tracking_ang_vel=0.7`），
  于是 `stand_still` 按 `2.2/3.0` 缩放为 `-0.35`，AMP 模仿系数同步缩放为 `0.75`，
  保持 AMP/Task ≈ 28% 的配比不变。
其余：竖直速度、横滚和俯仰角速度、机身姿态代价为 `-1.5、-0.03、-0.2`；
关节功率 `-1.0e-5`（比原版 `-2e-5` 轻 2 倍）；机身目标高度 0.30 m、高度误差权重 -1.0；
对齐原版 HIMLoco 关闭绊脚与大小腿碰撞惩罚（`stumble=0.0, collision=0.0`，保留机身触地终止兜底）。

AMP 使用基于 Unitree A1 解析逆运动学合成的全向对称对角小跑库 `a1_procedural_omni`（覆盖前/后/横移/转向/弧线，
标准站高 0.30 m、抬脚净空 9.5~11 cm、零滑步），`wmp30` 在关节角和关节速度之外加入机身系线速度和角速度，
让 AMP 判别器能区分近似原地的关节动作与伴随机身位移的步态。
模仿奖励系数为 0.75，`task_lerp=0.0` 时将模仿奖励加到任务奖励上。判别器隐藏层宽度为 [512, 256]，
学习率为 3e-5，每轮更新两次，权重衰减为 1e-4，输出头正则系数为 0.05，软目标尺度为 0.8。

动作网络隐藏层宽度为 256、128，在八个微步内通过 NLIF 膜电位读出动作，训练时使用矩形替代梯度。
架构方案 A 设置 `actor_intra_feedback=False`，关闭相邻微步之间的二值脉冲反馈。估计器有两层，
每层宽度为 64，GRSN 放电阈值为 0.70，使用六帧历史。`target_mode="himloco"` 从后继观测的
第 4 个分量开始截取目标编码器输入，跳过前三个速度指令分量。辅助更新期间冻结 CaReBN 统计，
每五轮跨环境和微步均衡采样，重新校准统计量。
"""

from graduation.paths import ROOT

from ..base.s_him_base_config import SHIMBaseCfg, SHIMBaseCfgPPO


class SHIMA1RoughCmdCurCfg(SHIMBaseCfg):
    class commands(SHIMBaseCfg.commands):
        progressive_curriculum = True
        # [教学] 指令保持整个 20 s 回合不变，避免中途反号让“回合末位移”判据失真。
        resampling_time = 15.0
        curriculum_init_x = 0.2
        curriculum_init_y = 0.2
        curriculum_threshold = 0.70
        curriculum_stratify = True

        class ranges(SHIMBaseCfg.commands.ranges):
            lin_vel_x = [-2.0, 2.0]
            lin_vel_y = [-1.0, 1.0]

    class rewards(SHIMBaseCfg.rewards):
        base_height_target = 0.30
        swing_clearance_target = 0.10

        class scales(SHIMBaseCfg.rewards.scales):
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.7
            lin_vel_z = -1.5
            ang_vel_xy = -0.03
            orientation = -0.2
            dof_acc = -1.0e-7
            joint_power = -1.0e-5
            base_height = -1.0
            foot_clearance = 0.0
            swing_clearance = 0.0
            action_rate = -0.008
            smoothness = -0.01
            stumble = 0.0
            collision = 0.0
            stand_still = -0.35


class SHIMA1RoughCmdCurCfgPPO(SHIMBaseCfgPPO):
    class policy(SHIMBaseCfgPPO.policy):
        method = "s-him"
        actor_norm = "none"
        actor_readout_mode = "nlif"
        actor_surrogate = "rect"
        actor_threshold = 0.5
        actor_intra_feedback = False
        ticks = 8
        actor_widths = [256, 128]
        max_action_std = 0.55

    class estimator(SHIMBaseCfgPPO.estimator):
        width = 64
        layers = 2
        history = 6
        grsn_threshold = 0.70
        target_mode = "himloco"
        freeze_aux_estimator_stats = True
        balanced_calibration = True
        calibration_interval = 5

    class algorithm(SHIMBaseCfgPPO.algorithm):
        learning_rate = 8e-4
        aux_learning_rate = 3e-4
        desired_kl = 0.045
        lr_min = 5e-5
        max_lr = 8e-4
        max_grad_norm = 5.0
        entropy_coef = 0.003
        separate_grad_clip = True
        log_std_lr_scale = 0.05
        actor_weight_decay = 1e-4
        paper_training = True
        ppo_rollout_features = True

    class amp(SHIMBaseCfgPPO.amp):
        enabled = True
        motion_set = "a1_procedural_omni"
        obs_mode = "wmp30"
        reward_coef = 0.75
        task_lerp = 0.0
        discr_widths = [512, 256]
        discr_lr = 3e-5
        discr_updates = 2
        discr_weight_decay = 1e-4
        logit_reg = 0.05
        target_scale = 0.8
        grad_pen_mix = True
        obs_noise_std = 0.02
        mirror_symmetry = False
        bidirectional = False

    class runner(SHIMBaseCfgPPO.runner):
        diagnostics_interval = 10
        checkpoint_interval = 250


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


class SHIMGo2HeightCfg(SHIMA1RoughCmdCurCfg):
    """Stage the project Go2 reward height before robot asset integration.

    --- [教学导读] ---
    目标高度 0.30 m 为本项目明确选定值，与 Go2 AMP 参考站高一致。
    抬腿奖励与 A1 主线完全对齐（`swing_clearance = 0.0`，目标 0.10 m）：
    两套本体使用同一奖励口径，才能把差异只归因到机器人几何与执行器。
    """

    class rewards(SHIMA1RoughCmdCurCfg.rewards):
        base_height_target = 0.30
        swing_clearance_target = 0.10

        class scales(SHIMA1RoughCmdCurCfg.rewards.scales):
            swing_clearance = 0.0


class SHIMGo2HeightCfgPPO(SHIMA1RoughCmdCurCfgPPO):
    """Pair the staged Go2 height with geometry-matched AMP references.

    --- [教学导读] ---
    AMP 与机身目标高度使用同一 0.30 m 标准；Go2 参考片段的髋偏置与大小腿长度
    由 URDF 重算，但奖励、观测与判别器超参保持与 A1 主线逐项一致。
    """

    class amp(SHIMA1RoughCmdCurCfgPPO.amp):
        motion_set = "go2_procedural_omni"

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
    官方 20/0.5 与 0.34 m 的记录保留在 `docs/Go2迁移待确认.md`，便于真机部署时回查。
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

    class commands(SHIMA1RoughCmdCurCfg.commands):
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
