"""Simulator-free task configuration registry and stage-curriculum loader for Unitree A1 benchmarks.

--- [教学导读] ---
允许在不启动笨重的 Isaac Sim（0 秒延迟、纯 CPU）的前提下直接加载和检查任意任务的环境与 PPO 超参数字典（`load_config(task)`）。
"""

from copy import deepcopy
from importlib import import_module


TASKS = {
    "s_him_a1_b0_reflex_climb": ("s_him.a1.baselines", "SHIMB0Cfg"),
    "himloco_a1_b0_reflex_climb": ("s_him.a1.baselines", "HIMLocoB0Cfg"),
    "s_him_go2_b0_reflex_climb": ("s_him.go2.baselines", "SHIMGo2B0Cfg"),
    "himloco_go2_b0_reflex_climb": ("s_him.go2.baselines", "HIMLocoGo2B0Cfg"),
    "s_him_go2_b0_upstream": ("s_him.go2.baselines", "SHIMGo2UpstreamCfg"),
    "himloco_go2_b0_upstream": ("s_him.go2.baselines", "HIMLocoGo2UpstreamCfg"),
    "s_him_go2_b0_diag": ("s_him.go2.baselines", "SHIMGo2B0DiagCfg"),
    "himloco_go2_b0_diag": ("s_him.go2.baselines", "HIMLocoGo2B0DiagCfg"),
    "s_him_go2_b0_linz15": ("s_him.go2.baselines", "SHIMGo2B0Linz15Cfg"),
    "himloco_go2_b0_linz15": ("s_him.go2.baselines", "HIMLocoGo2B0Linz15Cfg"),
    "s_him_go2_b0_clear_soft": ("s_him.go2.baselines", "SHIMGo2B0ClearSoftCfg"),
    "himloco_go2_b0_clear_soft": ("s_him.go2.baselines", "HIMLocoGo2B0ClearSoftCfg"),
    "s_him_go2_b0_upstream_diag": ("s_him.go2.baselines", "SHIMGo2UpstreamDiagCfg"),
    "himloco_go2_b0_upstream_diag": ("s_him.go2.baselines", "HIMLocoGo2UpstreamDiagCfg"),
    "s_him_go2_b0_h8": ("s_him.go2.ablations", "SHIMGo2B0H8Cfg"),
    "himloco_go2_b0_h8": ("s_him.go2.ablations", "HIMLocoGo2B0H8Cfg"),
    "s_him_go2_b0_h12": ("s_him.go2.ablations", "SHIMGo2B0H12Cfg"),
    "himloco_go2_b0_h12": ("s_him.go2.ablations", "HIMLocoGo2B0H12Cfg"),
    "s_him_go2_b0_swing09": ("s_him.go2.ablations", "SHIMGo2B0Swing09Cfg"),
    "s_him_go2_b0_stairs40": ("s_him.go2.ablations", "SHIMGo2B0Stairs40Cfg"),
    "himloco_go2_b0_stairs40": ("s_him.go2.ablations", "HIMLocoGo2B0Stairs40Cfg"),
    "s_him_go2_rough": ("s_him.go2.robot", "SHIMGo2RoughCfg"),
    "himloco_go2_amp_rough": ("s_him.go2.robot", "HIMLocoGo2RoughCfg"),
    "s_him_a1_d1_amp_stair30": ("s_him.a1.historical", "SHIMStairAmpCfg"),
    "s_him_a1_d2_lookahead_l1_swing": ("s_him.a1.historical", "SHIMLookaheadCfg"),
    "s_him_a1_d3_climb_unshackle_airtime": ("s_him.a1.historical", "SHIMAirtimeCfg"),
    "s_him_a1_d4_curriculum_outbound": ("s_him.a1.historical", "SHIMOutboundCfg"),
    "s_him_a1_d5_long_multiscale_shim": ("s_him.a1.historical", "SHIMMultiscaleCfg"),
    "s_him_a1_d6_reflex_synergy_allstar": ("s_him.a1.historical", "SHIMReflexCfg"),
    "s_him_a1_rough_cmdcur": ("s_him.a1.rough", "SHIMA1RoughCmdCurCfg"),
    "s_him_a1_spike_rough_cmdcur": ("s_him.a1.spike", "SHIMA1SpikeRoughCmdCurCfg"),
    "himloco_a1_amp_rough_cmdcur": ("s_him.a1.ann", "HIMLocoA1AmpRoughCmdCurCfg"),
    "es_wmp_a1_mixed": ("es_wmp.es_wmp_config", "ESWMPA1MixedCfg"),
    "es_wmp_a1_flat": ("es_wmp.es_wmp_config", "ESWMPA1FlatCfg"),
    "es_wmp_a1_parkour": ("es_wmp.es_wmp_config", "ESWMPA1ParkourCfg"),
    "es_wmp_a1_parkour_soft": ("es_wmp.es_wmp_config", "ESWMPA1ParkourSoftCfg"),
    "es_wmp_a1_parkour_strict": ("es_wmp.es_wmp_config", "ESWMPA1ParkourStrictCfg"),
}


def class_to_dict(obj):
    """Convert public data attributes and nested sections to plain containers."""
    if isinstance(obj, dict):
        return {key: class_to_dict(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [class_to_dict(value) for value in obj]
    if not hasattr(obj, "__dict__"):
        return obj
    fields = (name for name in dir(obj) if not name.startswith("_"))
    values = ((name, getattr(obj, name)) for name in fields)
    return {name: class_to_dict(value) for name, value in values if not callable(value)}


def list_tasks():
    """Return the registered task names in declaration order."""
    return list(TASKS)


def load_config(task, num_envs=None, stage=4):
    """Return a fresh environment config and its training dictionary."""
    module, name = TASKS[task]
    config_module = import_module(f".{module}", __package__)
    cfg = deepcopy(getattr(config_module, name)())
    train = class_to_dict(getattr(config_module, f"{name}PPO")())

    if num_envs is not None:
        cfg.env.num_envs = num_envs
        if hasattr(cfg, "depth"):
            cfg.depth.camera_num_envs = num_envs
    if stage < 4:
        cfg.terrain.mesh_type = "plane"
        cfg.terrain.selected = None
        cfg.terrain.curriculum = False
    if stage == 1:
        cfg.noise.add_noise = False
        cfg.noise.noise_level = 0.0
        for key, value in vars(cfg.domain_rand).items():
            if isinstance(value, bool):
                setattr(cfg.domain_rand, key, False)
        cfg.commands.curriculum = False
        if hasattr(cfg.commands, "progressive_curriculum"):
            cfg.commands.progressive_curriculum = False
    return cfg, train
