"""Paper-faithful ES-Parkour (ICME 2025) short-run reproduction and ablation presets.

Provides controlled presets for single-GPU (<15 GB VRAM) execution covering:
1. Same-teacher (`FrozenWMP`) fair comparison against `ES-WMP` on `es_wmp_a1_mixed`:
   - `P1` (`sew-add` + `tdbn`, full `11.18M` Spiking ResNet-18 `T=4` + `0.26M` IF-MLP `T=4`);
   - `P2` (`sew-or` + `tdbn`, strictly binary `{0, 1}` residual spikes matching Eq. 10 pure AC);
   - `P1_feat` (`P1` + Fig. 3 auxiliary SNN-to-teacher feature MSE alignment);
   - `P0` (`if` + `batch` at `V_th=1.0`, naive post-addition IF baseline quantifying deep spike death);
   - `P1_parkour` / `P2_parkour` (Stage-2 parkour-course fine-tuning counterparts to `E1v3_parkour`).
2. Standalone two-stage native `ES-Parkour` (`Scandots ANN Teacher -> ESStudent`):
   - `T_soft` -> `T_strict` (privileged 187-D scandots + oracle-yaw PPO teacher curriculum);
   - `P3_native` (closed-loop distillation from native scandots teacher with Fig. 3 feature loss).

--- [教学导读：如何严格且公平地复现 `ES-Parkour` 并与 `ES-WMP` 对比？】 ---
在论文实验设计中，同代视觉脉冲基线 `ES-Parkour`（Zhang et al., ICME 2025）必须回答两个层面的问题：
1. **同教师公平架构对决（`P1` / `P2` vs `ES-WMP E1v3`）**：
   使用完全相同的 `15k` `WMP` Oracle 教师、完全相同的 `es_wmp_a1_mixed` 地形、完全相同的 `400` 轮迭代预算与解析光流事件相机，
   严格还原 `ES-Parkour` 原论文的 `11.19M` 脉冲 ResNet-18（`base=64, T=4, IF`）+ `GRU` + `0.26M` 3 层脉冲 MLP（`[512,256,128], T=4`）及动作/航向蒸馏损失（Eq. 8 & Eq. 9, Adam `lr=0.001`）。
   这样得到的性能差异与能耗差异（`18` 层帧级重编码 vs `ES-WMP` 4 层空间网格 + 事件门控双速率 `GRSN` 世界模型）100% 归因于方法本身！
2. **原生两阶段全自包含复现（`T_soft -> T_strict -> P3_native`）**：
   不借助任何 `WMP` 权重，完全按 `ES-Parkour` 原论文两阶段流程从零训练 `187` 维地形扫描点（Scandots）特权 ANN 教师再蒸馏脉冲学生，
   既验证原生两阶段跑酷复现效果，又直接暴露 2.5D 高程图教师在三维悬空钻杆（`crawl`）地形上的固有物理盲区。
"""

from copy import deepcopy

COMMON_DISTILL_SHORT = {
    "mode": "distill",
    "teacher_type": "auto",
    "task": "es_wmp_a1_mixed",
    "num_envs": 128,
    "iterations": 400,
    "warmup_iterations": 40,
    "dagger_iterations": 120,
    "dagger_mode": "env",
    "steps": 60,
    "bptt_steps": 15,
    "step_per_chunk": True,
    "base_channels": 64,
    "student_latent": 128,
    "student_ticks": 4,
    "actor_widths": [512, 256, 128],
    "threshold": 0.08,
    "flow_mode": "analytical",
    "lr": 1e-3,
    "min_lr": 2e-4,
    "lr_schedule": "cosine",
    "max_grad_norm": 1.0,
    "yaw_weight": 1.0,
    "feat_weight": 0.0,
    "mts_threshold": 0.6,
    "calibration_interval": 10,
    "checkpoint_interval": 100,
    "diagnostics_interval": 10,
    "visual_response_probe": True,
}

PRESETS = {
    "P1": {
        **COMMON_DISTILL_SHORT,
        "preset_name": "P1_es_parkour_resnet18_sew_tdbn",
        "student_normalization": "tdbn",
        "student_threshold": 0.5,
        "student_residual": "sew-add",
    },
    "P2": {
        **COMMON_DISTILL_SHORT,
        "preset_name": "P2_es_parkour_resnet18_sewor_ac",
        "student_normalization": "tdbn",
        "student_threshold": 0.5,
        "student_residual": "sew-or",
    },
    "P1_feat": {
        **COMMON_DISTILL_SHORT,
        "preset_name": "P1_feat_es_parkour_resnet18_sew_tdbn",
        "student_normalization": "tdbn",
        "student_threshold": 0.5,
        "student_residual": "sew-add",
        "feat_weight": 0.5,
    },
    "P0": {
        **COMMON_DISTILL_SHORT,
        "preset_name": "P0_es_parkour_resnet18_vanilla_bn",
        "student_normalization": "batch",
        "student_threshold": 1.0,
        "student_residual": "if",
    },
    "T_soft": {
        "mode": "teacher",
        "preset_name": "T_soft_es_parkour_scandots_ppo",
        "task": "es_wmp_a1_parkour_soft",
        "num_envs": 512,
        "minimal_camera": True,
        "iterations": 500,
        "steps": 40,
        "paper_teacher": True,
        "teacher_lr": 1e-3,
        "ppo_epochs": 5,
        "ppo_minibatches": 4,
        "ppo_microbatch": 5120,
        "desired_kl": 0.01,
        "entropy_coef": 0.01,
        "max_log_std": -0.2,
        "max_grad_norm": 1.0,
        "checkpoint_interval": 100,
        "diagnostics_interval": 10,
    },
    "T_strict": {
        "mode": "teacher",
        "preset_name": "T_strict_es_parkour_scandots_ppo",
        "task": "es_wmp_a1_parkour_strict",
        "num_envs": 512,
        "minimal_camera": True,
        "iterations": 300,
        "steps": 40,
        "paper_teacher": True,
        "teacher_lr": 5e-4,
        "ppo_epochs": 5,
        "ppo_minibatches": 4,
        "ppo_microbatch": 5120,
        "desired_kl": 0.01,
        "entropy_coef": 0.005,
        "max_log_std": -0.35,
        "max_grad_norm": 1.0,
        "checkpoint_interval": 100,
        "diagnostics_interval": 10,
    },
    "P3_native": {
        **COMMON_DISTILL_SHORT,
        "preset_name": "P3_native_es_parkour_scandots_sewor",
        "teacher_type": "scandots",
        "task": "es_wmp_a1_parkour_strict",
        "student_normalization": "tdbn",
        "student_threshold": 0.5,
        "student_residual": "sew-or",
        "feat_weight": 0.5,
    },
}

for _pk_base in ("P1", "P2"):
    _pk_cfg = deepcopy(PRESETS[_pk_base])
    _pk_cfg.update(
        preset_name=f"{_pk_cfg['preset_name']}_parkour",
        task="es_wmp_a1_parkour",
        iterations=400,
        warmup_iterations=30,
        dagger_iterations=90,
        min_lr=1.5e-4,
        checkpoint_interval=100,
    )
    PRESETS[f"{_pk_base}_parkour"] = _pk_cfg


def get_parkour_preset(name: str) -> dict:
    """Return an isolated copy of a named ES-Parkour short-run preset."""
    if name not in PRESETS:
        raise KeyError(f"Unknown ES-Parkour preset {name!r}; choose from {sorted(PRESETS)}")
    return deepcopy(PRESETS[name])


def list_parkour_presets() -> tuple[str, ...]:
    """List all registered ES-Parkour short-run preset identifiers."""
    return tuple(PRESETS.keys())
