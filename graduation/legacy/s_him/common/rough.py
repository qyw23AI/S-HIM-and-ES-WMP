"""Shared rough terrain curriculum and PPO settings.

--- [教学导读] ---
只定义两种机型相同的指令、奖励和优化器参数，具体资产和动作库由各自机型绑定。
"""

from .base import BlindBaseCfg, BlindBaseCfgPPO


class RoughCfg(BlindBaseCfg):
    class commands(BlindBaseCfg.commands):
        progressive_curriculum = True
        # [教学] 指令保持整个 20 s 回合不变，避免中途反号让“回合末位移”判据失真。
        resampling_time = 15.0
        curriculum_init_x = 0.2
        curriculum_init_y = 0.2
        curriculum_threshold = 0.70
        curriculum_stratify = True

        class ranges(BlindBaseCfg.commands.ranges):
            lin_vel_x = [-2.0, 2.0]
            lin_vel_y = [-1.0, 1.0]

    class rewards(BlindBaseCfg.rewards):
        base_height_target = 0.30
        swing_clearance_target = 0.10

        class scales(BlindBaseCfg.rewards.scales):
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


class RoughCfgPPO(BlindBaseCfgPPO):
    class policy(BlindBaseCfgPPO.policy):
        method = "s-him"
        actor_norm = "none"
        actor_readout_mode = "nlif"
        actor_surrogate = "rect"
        actor_threshold = 0.5
        actor_intra_feedback = False
        ticks = 8
        actor_widths = [256, 128]
        max_action_std = 0.55

    class estimator(BlindBaseCfgPPO.estimator):
        width = 64
        layers = 2
        history = 6
        grsn_threshold = 0.70
        target_mode = "himloco"
        freeze_aux_estimator_stats = True
        balanced_calibration = True
        calibration_interval = 5

    class algorithm(BlindBaseCfgPPO.algorithm):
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

    class amp(BlindBaseCfgPPO.amp):
        enabled = True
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

    class runner(BlindBaseCfgPPO.runner):
        diagnostics_interval = 10
        checkpoint_interval = 250
