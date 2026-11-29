"""Curated ES-WMP architecture, ablation, and distillation presets for single-GPU (<15 GB VRAM) training.

Defines controlled experimental families (`E0`..`E4`, long-horizon `v2`, and Stop-and-Go
memory-locking `v3` blackout recipes) sharing unified environment and optimizer budgets.

--- [教学导读：如何选择实验预设（Preset）与设计论文消融表？】 ---
本文件将复杂的命令行参数打包为一键可复现的命名实验组（配合 `scripts/run_es_wmp_exp.sh <预设名>` 使用）：
- **`E1` / `E1v2` / `E1v3`（主力推荐架构）**：`spatial` 4×4 空间网格脉冲视觉 + `dual_rate` 异步双速率 `GRSN` 世界模型记忆 + `NLIF` 膜电位读出；其中 `E1v3` 开启了 `event_gated_vision=True` 与 `15%` 连续多帧黑障增强（专攻 `Stop-and-Go` 静止记忆保持）；
- **`E2` / `E2v2`（全二值脉冲极限节能版）**：`sew` 二值 SEW-OR 残差骨干 + `spike` 全二值群体解码输出；
- **`E3` / `E3v2` / `E3v3`（无门控 LIF 记忆消融对照）**：把世界模型 `GRSN` 换成无门控普通 `LIF`，用于证明 `GRSN` 遗忘门在静止黑障下锁定障碍物记忆的必要性；
- **`E3b` / `E3bv2`（连续 GRU 记忆上界对照）**：脉冲视觉 + 连续 `GRUCell` 记忆，检验脉冲记忆相对于连续循环单元的性能差距；
- **`E4` / `E4v2`（超轻量紧凑版 `wmp70`）**：对齐原版 WMP Actor 紧凑输入维度；
- **`E0` / `E0v2`（旧版全局池化基线对照）**：复现早期全局平均池化结构，作为验证空间网格与双速率改进有效性的 Baseline。
"""

from copy import deepcopy

COMMON_SHORT_RUN = {
    "task": "es_wmp_a1_mixed",
    "num_envs": 128,
    "iterations": 400,
    "warmup_iterations": 60,
    "dagger_iterations": 160,
    "rollout_steps": 40,
    "bptt_steps": 20,
    "lr": 1e-3,
    "min_lr": 1e-4,
    "lr_schedule": "cosine",
    "max_grad_norm": 1.0,
    "threshold": 0.08,
    "flow_mode": "analytical",
    "normalization": "care",
    "calibration_interval": 10,
    "checkpoint_interval": 100,
    "diagnostics_interval": 10,
    "action_path": "end-to-end",
    "action_loss_type": "huber",
    "world_weight": 1.0,
    "cosine_weight": 0.2,
    "deter_aux_weight": 0.25,
    "prop_weight": 0.5,
    "vel_weight": 0.5,
    "yaw_weight": 0.2,
    "rew_adv_weight": 0.25,
    "smoothness_weight": 0.002,
    "fr_reg_weight": 0.05,
    "fr_target": 0.20,
}

PRESETS = {
    "E1": {
        **COMMON_SHORT_RUN,
        "preset_name": "E1_spatial_dual_nlif",
        "arch": "spatial",
        "channels": [16, 32, 64, 64],
        "vision_ticks": 2,
        "vision_threshold": 0.5,
        "vision_surrogate": "atan",
        "spatial_grid": 4,
        "dual_rate": True,
        "memory": "grsn",
        "memory_width": 256,
        "grsn_threshold": 0.60,
        "wm_latent_dim": 32,
        "prop_memory": "grsn",
        "prop_memory_width": 64,
        "prop_latent_dim": 35,
        "actor_input_mode": "full",
        "actor_widths": [256, 128],
        "actor_population": 10,
        "actor_ticks": 8,
        "actor_norm": "none",
        "actor_readout_mode": "nlif",
        "actor_surrogate": "rect",
        "actor_threshold": 0.5,
    },
    "E2": {
        **COMMON_SHORT_RUN,
        "preset_name": "E2_sew_dual_allspike",
        "arch": "sew",
        "channels": [16, 32, 64, 64],
        "vision_ticks": 4,
        "vision_threshold": 0.5,
        "vision_surrogate": "atan",
        "spatial_grid": 4,
        "dual_rate": True,
        "memory": "grsn",
        "memory_width": 256,
        "grsn_threshold": 0.60,
        "wm_latent_dim": 32,
        "prop_memory": "grsn",
        "prop_memory_width": 64,
        "prop_latent_dim": 35,
        "actor_input_mode": "full",
        "actor_widths": [256, 128],
        "actor_population": 10,
        "actor_ticks": 8,
        "actor_norm": "none",
        "actor_readout_mode": "spike",
        "actor_surrogate": "rect",
        "actor_threshold": 0.5,
    },
    "E3": {
        **COMMON_SHORT_RUN,
        "preset_name": "E3_spatial_dual_lif_nomem",
        "arch": "spatial",
        "channels": [16, 32, 64, 64],
        "vision_ticks": 2,
        "vision_threshold": 0.5,
        "vision_surrogate": "atan",
        "spatial_grid": 4,
        "dual_rate": True,
        "memory": "lif",
        "memory_width": 256,
        "grsn_threshold": 0.60,
        "wm_latent_dim": 32,
        "prop_memory": "grsn",
        "prop_memory_width": 64,
        "prop_latent_dim": 35,
        "actor_input_mode": "full",
        "actor_widths": [256, 128],
        "actor_population": 10,
        "actor_ticks": 8,
        "actor_norm": "none",
        "actor_readout_mode": "nlif",
        "actor_surrogate": "rect",
        "actor_threshold": 0.5,
    },
    "E3b": {
        **COMMON_SHORT_RUN,
        "preset_name": "E3b_spatial_dual_gru_hybrid",
        "arch": "spatial",
        "channels": [16, 32, 64, 64],
        "vision_ticks": 2,
        "vision_threshold": 0.5,
        "vision_surrogate": "atan",
        "spatial_grid": 4,
        "dual_rate": True,
        "memory": "gru",
        "memory_width": 256,
        "grsn_threshold": 0.60,
        "wm_latent_dim": 32,
        "prop_memory": "grsn",
        "prop_memory_width": 64,
        "prop_latent_dim": 35,
        "actor_input_mode": "full",
        "actor_widths": [256, 128],
        "actor_population": 10,
        "actor_ticks": 8,
        "actor_norm": "none",
        "actor_readout_mode": "nlif",
        "actor_surrogate": "rect",
        "actor_threshold": 0.5,
    },
    "E4": {
        **COMMON_SHORT_RUN,
        "preset_name": "E4_wmp70_ultralight_nlif",
        "arch": "spatial",
        "channels": [16, 32, 64, 64],
        "vision_ticks": 1,
        "vision_threshold": 0.5,
        "vision_surrogate": "atan",
        "spatial_grid": 4,
        "dual_rate": True,
        "memory": "grsn",
        "memory_width": 256,
        "grsn_threshold": 0.60,
        "wm_latent_dim": 32,
        "prop_memory": "grsn",
        "prop_memory_width": 64,
        "prop_latent_dim": 35,
        "actor_input_mode": "wmp70",
        "actor_widths": [256, 128],
        "actor_population": 5,
        "actor_ticks": 8,
        "actor_norm": "none",
        "actor_readout_mode": "nlif",
        "actor_surrogate": "rect",
        "actor_threshold": 0.5,
    },
    "E0": {
        **COMMON_SHORT_RUN,
        "preset_name": "E0_legacy_avgpool_ctrl",
        "arch": "legacy",
        "channels": [16, 32, 64],
        "vision_ticks": 1,
        "vision_threshold": 0.5,
        "vision_surrogate": "atan",
        "spatial_grid": 4,
        "dual_rate": False,
        "memory": "grsn",
        "memory_width": 128,
        "grsn_threshold": 1.0,
        "wm_latent_dim": 32,
        "prop_memory": "none",
        "prop_memory_width": 64,
        "prop_latent_dim": 35,
        "actor_input_mode": "full",
        "actor_widths": [256, 128],
        "actor_population": 5,
        "actor_ticks": 4,
        "actor_norm": "care",
        "actor_readout_mode": "spike",
        "actor_surrogate": "atan",
        "actor_threshold": 1.0,
        "flow_mode": "random",
        "action_loss_type": "mse",
        "world_weight": 1.0,
        "cosine_weight": 0.1,
        "deter_aux_weight": 0.0,
        "prop_weight": 0.0,
        "vel_weight": 0.0,
        "yaw_weight": 0.0,
        "rew_adv_weight": 0.0,
        "smoothness_weight": 0.0,
        "fr_reg_weight": 0.0,
    },
}

# Upgraded v2 short-run recipe derived from E1 (128 envs) empirical diagnosis:
# 1) Trajectory-level env DAgger (prevents 20ms teacher-rescue masking & Iter-220 cliff)
# 2) Optimizer step per 20-step BPTT chunk (3 updates/iter = 1,200 updates in 400 iters)
# 3) Higher batch & capacity (num_envs=256, rollout_steps=60, prop_memory_width=192, min_lr=2e-4)
COMMON_V2_OVERRIDES = {
    "num_envs": 256,
    "iterations": 400,
    "warmup_iterations": 40,
    "dagger_iterations": 120,
    "dagger_mode": "env",
    "step_per_chunk": True,
    "rollout_steps": 60,
    "bptt_steps": 20,
    "lr": 1e-3,
    "min_lr": 2e-4,
    "prop_memory_width": 192,
}

for _base_key in ("E1", "E2", "E3", "E3b", "E4", "E0"):
    _v2_cfg = deepcopy(PRESETS[_base_key])
    _v2_cfg.update(COMMON_V2_OVERRIDES)
    if _base_key == "E0":
        _v2_cfg["prop_memory_width"] = 64
    _v2_cfg["preset_name"] = f"{_v2_cfg['preset_name']}_v2"
    PRESETS[f"{_base_key}v2"] = _v2_cfg

# Upgraded v3 Stop-and-Go memory-locking recipe derived from E1v2 eval_stop_and_go diagnosis:
# 1) True event-driven zero-frame silence (eliminates 22.5% CaRe-BN phantom spikes on empty frames)
# 2) Contiguous multi-tick event blackout augmentation (trains GRSN forget gate to lock obstacle memory)
COMMON_V3_OVERRIDES = {
    **COMMON_V2_OVERRIDES,
    "event_gated_vision": True,
    "event_dropout_prob": 0.15,
    "event_dropout_ticks": 3,
}

for _base_key in ("E1", "E3"):
    _v3_cfg = deepcopy(PRESETS[_base_key])
    _v3_cfg.update(COMMON_V3_OVERRIDES)
    _v3_cfg["preset_name"] = f"{_v3_cfg['preset_name']}_v3_blackout"
    PRESETS[f"{_base_key}v3"] = _v3_cfg

# Medium-long validation presets (800-iter closed-loop scaling & parkour Stop-and-Go specialization)
_e1v3_mid = deepcopy(PRESETS["E1v3"])
_e1v3_mid.update(
    preset_name="E1_spatial_dual_nlif_v3_mid800",
    iterations=800,
    warmup_iterations=40,
    dagger_iterations=120,
    min_lr=1e-4,
    checkpoint_interval=200,
)
PRESETS["E1v3_mid"] = _e1v3_mid

_e1v3_parkour = deepcopy(PRESETS["E1v3"])
_e1v3_parkour.update(
    preset_name="E1_spatial_dual_nlif_v3_parkour",
    task="es_wmp_a1_parkour",
    iterations=400,
    warmup_iterations=30,
    dagger_iterations=90,
    min_lr=1.5e-4,
    event_dropout_prob=0.18,
    event_dropout_ticks=4,
    checkpoint_interval=100,
)
PRESETS["E1v3_parkour"] = _e1v3_parkour


def get_preset(name: str) -> dict:
    if name not in PRESETS:
        raise KeyError(f"Unknown ES-WMP preset {name!r}; choose from {sorted(PRESETS)}")
    return deepcopy(PRESETS[name])


def list_presets() -> tuple[str, ...]:
    return tuple(PRESETS.keys())
