"""Noise-free, domain-randomization-disabled Unitree A1 configuration for deterministic stair/panel evaluation."""

from ..base.s_him_base_config import SHIMBaseCfg


class SHIMA1StairEvalCfg(SHIMBaseCfg):
    """Two-flight evaluation layout with a nominal spawn and fixed commands."""

    class terrain(SHIMBaseCfg.terrain):
        num_rows = 1
        max_init_terrain_level = 0
        terrain_length = 7.5
        terrain_width = 2.4
        horizontal_scale = 0.03
        reset_xy_jitter = 0.1

    class commands(SHIMBaseCfg.commands):
        curriculum = False
        resampling_time = SHIMBaseCfg.env.episode_length_s + 1.0

        class ranges(SHIMBaseCfg.commands.ranges):
            heading = [0.0, 0.0]
            lin_vel_y = [0.0, 0.0]

    class domain_rand(SHIMBaseCfg.domain_rand):
        push_robots = False
        disturbance = False

    class init_state(SHIMBaseCfg.init_state):
        reset_at_nominal_pose = True


class SHIMA1FlatEvalCfg(SHIMBaseCfg):
    """Flat panel with the same fixed-command evaluation conditions."""

    commands = SHIMA1StairEvalCfg.commands
    domain_rand = SHIMA1StairEvalCfg.domain_rand
    init_state = SHIMA1StairEvalCfg.init_state

    class terrain(SHIMBaseCfg.terrain):
        mesh_type = "plane"
        curriculum = False
        reset_xy_jitter = 0.0


def configure_eval_robot(legacy, robot="a1"):
    """Apply the training robot contract to an existing evaluation layout.

    --- [教学导读] ---
    评测保留固定地形与无随机重置，仅替换资产、PD、动作倍率和站高。
    Go2与A1按各自URDF关节名映射；禁止用A1资产评测Go2权重。
    """
    from copy import deepcopy
    from .s_him_rough_cmdcur_config import SHIMGo2RoughCfg

    if robot == "go2":
        go2 = SHIMGo2RoughCfg()
        legacy.asset = deepcopy(go2.asset)
        legacy.control = deepcopy(go2.control)
        legacy.init_state.default_joint_angles = deepcopy(go2.init_state.default_joint_angles)
        legacy.init_state.pos = list(go2.init_state.pos)
        legacy.rewards.base_height_target = go2.rewards.base_height_target
    elif robot != "a1":
        raise ValueError(f"Unsupported evaluation robot: {robot}")
    return legacy
