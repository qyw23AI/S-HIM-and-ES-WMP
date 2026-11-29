"""L5-matched S-HIM rough-terrain configuration with binary population spike readout (L2 profile).

--- [教学导读] ---
前进和侧移速度指令的半幅均从 0.2 m/s 开始。每五个环境分配一个高速样本，使其分布在各地形列。
当有数据的高、低速组平均单步线速度追踪得分均超过上限的 0.70 时，半幅增加 0.2 m/s，
最终范围为 vx ∈ [-2.0, 2.0]、vy ∈ [-1.0, 1.0] m/s。
线速度和偏航角速度追踪权重分别为 2.0、1.0。竖直速度、横滚和俯仰角速度、机身姿态的代价权重分别为
-1.5、-0.03、-0.2。关节加速度和关节功率的权重分别为 -5e-8、-5e-6，机身目标高度为 0.30 m，
高度误差权重为 -1.0。足尖净空权重为 -0.05，动作变化率和动作平滑项的权重均为 0.0。对齐原版 HIMLoco 关闭绊脚与
大小腿碰撞惩罚（`stumble=0.0, collision=0.0`，保留机身触地终止兜底），静止指令下关节偏离默认姿态权重为 -0.5。
AMP 使用基于 Unitree A1 解析逆运动学合成的全向对称对角小跑库 `a1_procedural_omni`（覆盖前/后/横移/转向/弧线，
标准站高 0.30 m、抬脚净空 9.5~11 cm、零滑步），`joint24` 只输入关节角和关节速度。
模仿奖励系数为 1.0，`task_lerp=0.0` 时将模仿奖励加到任务奖励上。判别器隐藏层宽度为 [512, 256]，
学习率为 3e-5，每轮更新两次，权重衰减为 1e-4，输出头正则系数为 0.05，软目标尺度为 0.8。

与膜电位读出配置共享训练设置，采用全二值脉冲输出与分组卷积群体解码，用于比较越障性能和突触能耗。
架构方案 A 设置 `actor_intra_feedback=False`，关闭相邻微步之间的二值脉冲反馈。估计器有两层，
每层宽度为 64，GRSN 放电阈值为 0.70，使用六帧历史。`target_mode="himloco"` 从后继观测的
第 4 个分量开始截取目标编码器输入，跳过前三个速度指令分量。辅助更新期间冻结 CaReBN 统计，
每五轮跨环境和微步均衡采样，重新校准统计量。
"""

from ..base.s_him_base_config import SHIMBaseCfg, SHIMBaseCfgPPO


class SHIMA1SpikeRoughCmdCurCfg(SHIMBaseCfg):
    class commands(SHIMBaseCfg.commands):
        progressive_curriculum = True
        curriculum_init_x = 0.2
        curriculum_init_y = 0.2
        curriculum_threshold = 0.70
        curriculum_stratify = True

        class ranges(SHIMBaseCfg.commands.ranges):
            lin_vel_x = [-2.0, 2.0]
            lin_vel_y = [-1.0, 1.0]

    class rewards(SHIMBaseCfg.rewards):
        base_height_target = 0.30

        class scales(SHIMBaseCfg.rewards.scales):
            tracking_lin_vel = 2.0
            tracking_ang_vel = 1.0
            lin_vel_z = -1.5
            ang_vel_xy = -0.03
            orientation = -0.2
            dof_acc = -5e-8
            joint_power = -5e-6
            base_height = -1.0
            foot_clearance = -0.05
            action_rate = 0.0
            smoothness = 0.0
            stumble = 0.0
            collision = 0.0
            stand_still = -0.5


class SHIMA1SpikeRoughCmdCurCfgPPO(SHIMBaseCfgPPO):
    class policy(SHIMBaseCfgPPO.policy):
        method = "s-him"
        actor_norm = "none"
        actor_readout_mode = "spike"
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
        obs_mode = "joint24"
        reward_coef = 1.0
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
