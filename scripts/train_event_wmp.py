#!/usr/bin/env python3
"""CLI entry point for closed-loop Event-Spiking-WMP student distillation and ablation experiments.

--- [教学导读：常用实验命令速查】 ---
1. 使用命名预设一键启动（强烈推荐，预设详见 `graduation/methods/es_wmp/presets.py`）：
   `bash scripts/run_es_wmp_exp.sh E1v3 --seed 1 --eval-after`
2. 手动覆盖超参数做单因素消融（`--preset` 加载基底后，显式传入的 CLI 参数优先级更高）：
   `python scripts/train_event_wmp.py --preset E1v3 --world-weight 0.0 --teacher artifacts/teachers/wmp-a1-15000.pt --headless --energy --out runs/ablation_no_wm`
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.experiments.event_wmp import run
from graduation.legacy import list_tasks, load_config
from graduation.legacy.cli import apply_defaults, parse_overrides, visual_defaults
from graduation.methods.es_wmp.presets import get_preset, list_presets
from graduation.paths import WMP
from graduation.sim.launch import launch


EXTRA_DEFAULTS = {
    "preset": None,
    "init_from": None,
    "resume_auto": False,
    "total_iterations": None,
    "dagger_iterations": 0,
    "dagger_mode": "step",
    "step_per_chunk": False,
    "bptt_steps": 0,
    "min_lr": 1e-4,
    "lr_schedule": "constant",
    "max_grad_norm": 1.0,
    "weight_decay": 0.0,
    "flow_mode": "random",
    "event_gated_vision": False,
    "event_dropout_prob": 0.0,
    "event_dropout_ticks": 3,
    "arch": "legacy",
    "vision_ticks": 1,
    "vision_threshold": 0.5,
    "vision_surrogate": "atan",
    "spatial_grid": 4,
    "dual_rate": False,
    "grsn_threshold": 1.0,
    "wm_latent_dim": 32,
    "prop_memory": "grsn",
    "prop_memory_width": 64,
    "prop_latent_dim": 35,
    "actor_input_mode": "full",
    "actor_widths": [256, 128],
    "actor_population": 5,
    "actor_ticks": 4,
    "actor_norm": None,
    "actor_readout_mode": "spike",
    "actor_surrogate": "atan",
    "actor_threshold": 1.0,
    "action_loss_type": "mse",
    "deter_aux_weight": 0.0,
    "prop_weight": 0.0,
    "vel_weight": 0.0,
    "yaw_weight": 0.0,
    "rew_adv_weight": 0.0,
    "smoothness_weight": 0.0,
    "fr_reg_weight": 0.0,
    "fr_target": 0.20,
    "checkpoint_interval": 0,
    "diagnostics_interval": 10,
    "goal_distance": 3.0,
    "energy": False,
}


def parse_args(argv=None):
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list_presets(), help="Short-run ES-WMP architecture/distillation preset")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path, help="Initialize student weights from checkpoint with fresh optimizer/schedule")
    parser.add_argument("--resume-auto", action="store_true")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--total-iterations", type=int)
    parser.add_argument("--warmup-iterations", type=int)
    parser.add_argument("--dagger-iterations", type=int)
    parser.add_argument("--dagger-mode", choices=("env", "step"))
    parser.add_argument("--step-per-chunk", action=argparse.BooleanOptionalAction)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--bptt-steps", type=int)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--terrain", choices=("parkour", "mixed", "flat"))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--flow-mode", choices=("random", "analytical"))
    parser.add_argument("--event-gated-vision", action=argparse.BooleanOptionalAction)
    parser.add_argument("--event-dropout-prob", type=float)
    parser.add_argument("--event-dropout-ticks", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--min-lr", type=float)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"))
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--arch", choices=("legacy", "spatial", "sew"))
    parser.add_argument("--channels", type=int, nargs="+")
    parser.add_argument("--vision-ticks", type=int)
    parser.add_argument("--vision-threshold", type=float)
    parser.add_argument("--vision-surrogate", choices=("atan", "rect"))
    parser.add_argument("--spatial-grid", type=int)
    parser.add_argument("--dual-rate", action=argparse.BooleanOptionalAction)
    parser.add_argument("--memory-width", type=int)
    parser.add_argument("--memory", choices=("grsn", "lif", "gru"))
    parser.add_argument("--grsn-threshold", type=float)
    parser.add_argument("--wm-latent-dim", type=int)
    parser.add_argument("--prop-memory", choices=("grsn", "lif", "none"))
    parser.add_argument("--prop-memory-width", type=int)
    parser.add_argument("--prop-latent-dim", type=int)
    parser.add_argument("--actor-input-mode", choices=("full", "wmp70"))
    parser.add_argument("--actor-widths", type=int, nargs="+")
    parser.add_argument("--actor-population", type=int)
    parser.add_argument("--actor-ticks", type=int)
    parser.add_argument("--actor-norm", choices=("care", "tdbn", "none", "ln"))
    parser.add_argument("--actor-readout-mode", choices=("nlif", "spike", "linear"))
    parser.add_argument("--actor-surrogate", choices=("rect", "atan"))
    parser.add_argument("--actor-threshold", type=float)
    parser.add_argument("--normalization", choices=("care", "tdbn", "none"))
    parser.add_argument("--action-loss-type", choices=("mse", "huber"))
    parser.add_argument("--world-weight", type=float)
    parser.add_argument("--cosine-weight", type=float)
    parser.add_argument("--deter-aux-weight", type=float)
    parser.add_argument("--prop-weight", type=float)
    parser.add_argument("--vel-weight", type=float)
    parser.add_argument("--yaw-weight", type=float)
    parser.add_argument("--rew-adv-weight", type=float)
    parser.add_argument("--smoothness-weight", type=float)
    parser.add_argument("--fr-reg-weight", type=float)
    parser.add_argument("--fr-target", type=float)
    parser.add_argument("--action-path", choices=("end-to-end", "actor"))
    parser.add_argument("--calibration-interval", type=int)
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--diagnostics-interval", type=int)
    parser.add_argument("--goal-distance", type=float)
    parser.add_argument("--energy", action="store_true")
    parser.add_argument("--task", choices=[task for task in list_tasks() if task.startswith("es_wmp_")])
    AppLauncher.add_app_launcher_args(parser)

    default_task = "es_wmp_a1_mixed"
    base_defaults = {**EXTRA_DEFAULTS, **visual_defaults(*load_config(default_task)), "task": None}
    args = parse_overrides(parser, base_defaults, argv)

    preset_cfg = get_preset(args.preset) if getattr(args, "preset", None) else {}
    resolved_task = getattr(args, "task", None) or preset_cfg.get("task") or default_task
    merged_defaults = {
        **EXTRA_DEFAULTS,
        **visual_defaults(*load_config(resolved_task)),
        **preset_cfg,
        "task": getattr(args, "task", None) or preset_cfg.get("task"),
    }
    apply_defaults(args, merged_defaults)

    if min(
        args.num_envs, args.iterations, args.rollout_steps, args.memory_width,
        args.calibration_interval, args.vision_ticks, args.spatial_grid,
        args.actor_population, args.actor_ticks, *args.channels, *args.actor_widths,
    ) <= 0:
        parser.error("counts and widths must be positive")
    if min(
        args.world_weight, args.cosine_weight, args.warmup_iterations, args.dagger_iterations,
        args.deter_aux_weight, args.prop_weight, args.vel_weight, args.yaw_weight,
        args.rew_adv_weight, args.smoothness_weight, args.fr_reg_weight,
    ) < 0:
        parser.error("loss weights and warm-up/dagger iterations must be nonnegative")
    return args


def main():
    sys.path[:0] = [str(WMP), str(WMP / "isaaclab_migration")]
    from isaaclab.app import AppLauncher

    launch(AppLauncher, parse_args(), run)


if __name__ == "__main__":
    main()
