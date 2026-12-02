#!/usr/bin/env python3
"""CLI entry point for privileged parkour teacher PPO, ES-Parkour distillation, and WMP event capture.

--- [教学导读：ES-Parkour 严格论文复现命令速查】 ---
1. 同教师（`WMP` 15k Oracle）公平复现主力版 `P1`（`SEW-ADD + tdBN`）或纯二值 `P2`（`SEW-OR + tdBN`，对齐原论文 Eq. 10）：
   `bash scripts/run_es_parkour_exp.sh P1 --seed 1 --eval-after`
   `bash scripts/run_es_parkour_exp.sh P2 --seed 1 --eval-after`
2. 原生两阶段全自包含复现（Scandots 特权 ANN 教师 `T_soft -> T_strict` -> 脉冲学生 `P3_native`）：
   `bash scripts/run_es_parkour_exp.sh native-chain --seed 1 --eval-after`
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.experiments.parkour import run
from graduation.legacy import list_tasks, load_config
from graduation.legacy.cli import apply_defaults, parse_overrides, visual_defaults
from graduation.methods.es_parkour.presets import get_parkour_preset, list_parkour_presets
from graduation.paths import WMP
from graduation.sim.launch import launch


EXTRA_DEFAULTS = {
    "preset": None,
    "init_from": None,
    "resume_auto": False,
    "total_iterations": None,
    "teacher_type": "auto",
    "dagger_iterations": 0,
    "dagger_mode": "step",
    "bptt_steps": 0,
    "step_per_chunk": False,
    "flow_mode": "random",
    "student_latent": 64,
    "student_ticks": 4,
    "actor_widths": [512, 256, 128],
    "static_stem": True,
    "static_actor_first": True,
    "min_lr": 2e-4,
    "lr_schedule": "constant",
    "max_grad_norm": 1.0,
    "yaw_weight": 1.0,
    "feat_weight": 0.0,
    "mts_threshold": 0.0,
    "calibration_interval": 10,
    "checkpoint_interval": 0,
    "diagnostics_interval": 10,
    "goal_distance": 3.0,
    "minimal_camera": False,
    "paper_teacher": False,
    "teacher_lr": 3e-4,
    "ppo_epochs": 4,
    "ppo_minibatches": 4,
    "ppo_microbatch": None,
    "desired_kl": None,
    "entropy_coef": 0.01,
    "max_log_std": 2.0,
    "visual_response_probe": False,
    "energy": False,
}


def parse_args(argv=None):
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("teacher", "distill", "eval", "wmp-events"))
    parser.add_argument("--preset", choices=list_parkour_presets(), help="Paper-faithful ES-Parkour short-run preset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--init-from", type=Path, help="Initialize weights from checkpoint with fresh optimizer/schedule")
    parser.add_argument("--resume-auto", action="store_true")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--teacher-type", choices=("auto", "scandots", "wmp"))
    parser.add_argument("--terrain", choices=("parkour", "mixed", "flat"))
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--total-iterations", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup-iterations", type=int)
    parser.add_argument("--dagger-iterations", type=int)
    parser.add_argument("--dagger-mode", choices=("env", "step"))
    parser.add_argument("--bptt-steps", type=int)
    parser.add_argument("--step-per-chunk", action=argparse.BooleanOptionalAction)
    parser.add_argument("--base-channels", type=int)
    parser.add_argument("--student-latent", type=int)
    parser.add_argument("--student-ticks", type=int)
    parser.add_argument("--actor-widths", type=int, nargs="+")
    parser.add_argument("--static-stem", action=argparse.BooleanOptionalAction)
    parser.add_argument("--static-actor-first", action=argparse.BooleanOptionalAction)
    parser.add_argument("--student-normalization", choices=("batch", "tdbn", "care"))
    parser.add_argument("--student-threshold", type=float)
    parser.add_argument("--student-residual", choices=("if", "sew-add", "sew-or"))
    parser.add_argument("--visual-response-probe", action=argparse.BooleanOptionalAction)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--flow-mode", choices=("random", "analytical"))
    parser.add_argument("--lr", type=float, help="Student distillation learning rate")
    parser.add_argument("--min-lr", type=float)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"))
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--yaw-weight", type=float)
    parser.add_argument("--feat-weight", type=float)
    parser.add_argument("--mts-threshold", type=float)
    parser.add_argument("--calibration-interval", type=int)
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--diagnostics-interval", type=int)
    parser.add_argument("--goal-distance", type=float)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--reward-profile", choices=("soft", "strict"))
    parser.add_argument("--minimal-camera", action=argparse.BooleanOptionalAction)
    parser.add_argument("--paper-teacher", action=argparse.BooleanOptionalAction)
    parser.add_argument("--teacher-lr", type=float)
    parser.add_argument("--ppo-epochs", type=int)
    parser.add_argument("--ppo-minibatches", type=int)
    parser.add_argument("--ppo-microbatch", type=int)
    parser.add_argument("--desired-kl", type=float)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--max-log-std", type=float)
    parser.add_argument("--energy", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--task", choices=[task for task in list_tasks() if task.startswith("es_wmp_")])
    AppLauncher.add_app_launcher_args(parser)

    base_visual = visual_defaults(*load_config("es_wmp_a1_parkour_soft"), parkour=True)
    parse_defaults = {**EXTRA_DEFAULTS, **base_visual, "task": None}
    args = parse_overrides(parser, parse_defaults, argv)

    architecture = (
        "student_normalization",
        "student_threshold",
        "student_residual",
        "student_latent",
        "student_ticks",
        "actor_widths",
    )
    architecture_override = any(hasattr(args, name) for name in architecture)

    preset_cfg = get_parkour_preset(args.preset) if getattr(args, "preset", None) else {}
    preset_mode = preset_cfg.pop("mode", None)
    preset_cfg.pop("preset_name", None)
    if args.mode is None:
        args.mode = preset_mode
    if args.mode is None:
        parser.error("mode is required when --preset is omitted")

    explicit_task = getattr(args, "task", None)
    resolved_task = explicit_task or preset_cfg.get("task")
    defaults = dict(EXTRA_DEFAULTS)
    if resolved_task:
        defaults.update(visual_defaults(*load_config(resolved_task), parkour=True))
    else:
        defaults.update(base_visual)
        if args.mode == "wmp-events":
            defaults["terrain"] = "mixed"
            args.reward_profile = None
    defaults.update(preset_cfg)
    defaults["task"] = resolved_task
    apply_defaults(args, defaults)

    if args.mode in ("eval", "wmp-events") and args.checkpoint is None:
        parser.error("evaluation and frozen WMP require --checkpoint")
    if args.mode == "distill" and args.teacher is None:
        parser.error("distill requires --teacher")
    if (
        min(args.steps, args.iterations, args.num_envs, args.base_channels, args.student_latent, args.student_ticks) < 1
        or min(args.episode_seconds, args.lr) <= 0
    ):
        parser.error("counts, channels, episode length and learning rate must be positive")
    if args.student_threshold is not None and not 0 < args.student_threshold < float("inf"):
        parser.error("--student-threshold must be positive and finite")
    if architecture_override:
        if args.mode != "distill" or args.checkpoint:
            parser.error("Student architecture switches require fresh distillation")
    if args.visual_response_probe and args.mode not in ("distill", "eval"):
        parser.error("--visual-response-probe requires distill or eval")
    if args.energy and args.mode not in ("distill", "eval", "wmp-events"):
        parser.error("--energy requires distill, eval or wmp-events")
    return args


def main():
    sys.path[:0] = [str(WMP), str(WMP / "isaaclab_migration")]
    from isaaclab.app import AppLauncher

    args = parse_args()
    launch(AppLauncher, args, run)


if __name__ == "__main__":
    main()
