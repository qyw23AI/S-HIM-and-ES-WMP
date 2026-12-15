#!/usr/bin/env python3
"""Low-level blind benchmark entry point for named tasks.

--- [教学导读] ---
正式实验使用 train_shim.py，统一记录机型、实验、权重与输出目录。
本脚本保留原有评测和调试接口，训练时也核验任务与本体。
"""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.experiments.blind import run
from graduation.legacy import list_tasks
from graduation.legacy.cli import configure_blind_cli
from graduation.paths import HIM
from graduation.sim.launch import launch


def parse_args(argv=None, *, simulator=True):

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[name for name in list_tasks() if name.startswith(("s_him_", "himloco_"))],
                        help="Load a named environment and training profile")
    parser.add_argument("--rma-phase", choices=("joint", "policy", "adaptation"), default="joint")
    parser.add_argument("--success-distance-m", type=float, default=None,
                        help="Evaluation gate relative to the episode spawn along world +X")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--stage", type=int, choices=(4,), default=4, help="Native mixed-terrain training stage")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--steps", type=int, help="Rollout steps per update or evaluation length")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--terrain", choices=("rough", "flat"), help="Terrain layout (default: rough)")
    parser.add_argument("--terrain-adaptive-lin-vel-z", action=argparse.BooleanOptionalAction,
                        help="Relax the vertical velocity penalty only on locally rough ground")
    parser.add_argument("--diagonal-trot", type=float, help="Override the diagonal support reward weight")
    parser.add_argument("--stumble", type=float, help="Override the vertical foot contact penalty weight")
    parser.add_argument("--base-height-target", type=float, help="Override the Go2 base-height reward target in meters")
    parser.add_argument("--cmd-curriculum-init-x", type=float,
                        help="Enable progressive velocity commands with this initial x half-range (m/s)")
    parser.add_argument("--cmd-curriculum-init-y", type=float,
                        help="Initial y half-range (m/s), defaults to min(init-x, 1.0), zero disables lateral commands")
    parser.add_argument("--cmd-curriculum-max-x", type=float,
                        help="Maximum x half-range (m/s), defaults to the A1 limit of 2.0")
    parser.add_argument("--cmd-curriculum-step", type=float,
                        help="Increase in velocity half-range per promotion (m/s)")
    parser.add_argument("--cmd-curriculum-threshold", type=float,
                        help="Tracking reward fraction that each sampled group must exceed for promotion")
    parser.add_argument("--cmd-curriculum-stratify", action=argparse.BooleanOptionalAction,
                        help="Spread high-speed environments across terrain columns")
    parser.add_argument("--normalization", choices=("care", "tdbn", "none"))
    parser.add_argument("--swap-weight", type=float)
    parser.add_argument("--history", type=int, choices=range(1, 17))
    parser.add_argument("--multiscale-beta", action=argparse.BooleanOptionalAction)
    parser.add_argument("--dual-spike-trace-readout", action=argparse.BooleanOptionalAction)
    parser.add_argument("--actor-proprio-error", action=argparse.BooleanOptionalAction)
    parser.add_argument("--estimator-width", type=int)
    parser.add_argument("--estimator-layers", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--en-pop-dim", type=int, help="PopSAN Gaussian receptive field encoder width")
    parser.add_argument("--en-mean-range", type=float, nargs=2,
                        help="Initial [min, max] receptive field centers for PopEncoder")
    parser.add_argument("--en-std", type=float,
                        help="Initial Gaussian receptive field width for PopEncoder")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Freeze PopEncoder mean and std parameters inside PopSANActor")
    parser.add_argument("--actor-intra-feedback", action=argparse.BooleanOptionalAction,
                        help="Enable feedback between consecutive ticks in a LIF or PopSAN actor")
    parser.add_argument("--actor-weight-decay", type=float,
                        help="Optional decoupled weight decay on S-HIM actor parameters")
    parser.add_argument("--ticks", type=int, help="SNN actor simulation ticks per control step")
    parser.add_argument("--actor-widths", type=int, nargs="+",
                        help="Hidden widths for S-HIM actor MLP/LIF backbone")
    parser.add_argument("--estimator", choices=("grsn", "lif"))
    grsn = parser.add_mutually_exclusive_group()
    grsn.add_argument("--grsn-threshold", type=float)
    grsn.add_argument("--grsn-bias", type=float, help="Initial GRSN normalization bias for a fresh run")
    parser.add_argument("--grsn-diagnostics", action="store_true")
    parser.add_argument("--legacy-actor-projection", action="store_true")
    parser.add_argument("--imu-noise", type=float, default=0.0, help="Additional uniform noise in normalized gyro channels")
    parser.add_argument("--impulse", type=float, default=0.0, help="Lateral body-frame impulse in N s")
    parser.add_argument("--impulse-step", type=int, default=5)
    parser.add_argument("--paper-training", action=argparse.BooleanOptionalAction, help="Use the S-HIM thesis optimizer and critic settings")
    parser.add_argument("--actor-output-bias-offset", type=float,
                        help="Optional initialization offset for the final LIF current")
    parser.add_argument("--actor-output-norm", action="store_true",
                        help="Apply CaRe-BN to the output population layer before spiking")
    parser.add_argument("--actor-norm", choices=("inherit", "care", "tdbn", "ln", "none"),
                        help="Normalization layer inside LIFActor (defaults to --normalization)")
    parser.add_argument("--actor-threshold", type=float, help="LIFActor firing threshold")
    parser.add_argument("--actor-readout-mode", choices=("spike", "nlif", "linear"),
                        help="Final layer mode: spiking LIF (spike), non-spiking LIF membrane (nlif), or rate-linear")
    parser.add_argument("--actor-surrogate", choices=("atan", "rect"),
                        help="Surrogate gradient shape inside LIFActor")
    parser.add_argument("--actor-type", choices=("lif", "elu", "popsan"),
                        help="Actor architecture (lif default, elu positive control, or FullySNN-style popsan)")
    parser.add_argument("--freeze-aux-estimator-stats", action=argparse.BooleanOptionalAction,
                        help="Freeze CaRe-BN running buffers during auxiliary estimator updates")
    parser.add_argument("--balanced-calibration", action=argparse.BooleanOptionalAction,
                        help="Use balanced random sampling across envs and ticks for calibration")
    parser.add_argument("--learning-rate", type=float, help="PPO optimizer learning rate")
    parser.add_argument("--aux-learning-rate", type=float, help="Auxiliary estimator learning rate")
    parser.add_argument("--aux-max-grad-norm", type=float,
                        help="Independent estimator gradient limit (S-HIM default 1.0, ANN keeps its own default)")
    parser.add_argument("--snn-fusion", choices=("off", "grsn", "lif", "both"), default="off",
                        help="Opt into FP32 CUDA training kernels (requires Triton, default off)")
    parser.add_argument("--snn-temporal", action="store_true", help="Fuse the NLIF readout across ticks")
    parser.add_argument("--snn-cuda-graphs", action="store_true", help="Replay fixed-shape S-HIM subgraphs")
    parser.add_argument("--snn-defer-sync", action="store_true", help="Batch S-HIM validation and metric transfers")
    parser.add_argument("--aux-samples", type=int, default=None,
                        help="Distinct S-HIM transitions per rollout (default all, 0 = all, 8192 = old cap). "
                             "Explicit selection resets automatic grouping unless --aux-accumulation is given.")
    parser.add_argument("--aux-epochs", type=int, default=None,
                        help="Passes over the same sampled S-HIM transitions (default 1)")
    parser.add_argument("--aux-accumulation", type=int, default=None,
                        help="Override microbatches per estimator step. Paper training defaults to at most "
                             "four balanced steps per pass. Resume restores saved settings.")
    parser.add_argument("--lr-schedule", choices=("fixed", "adaptive"),
                        help="PPO optimizer LR schedule")
    parser.add_argument("--desired-kl", type=float, help="Target KL for adaptive PPO LR schedule")
    parser.add_argument("--lr-min", type=float, help="Floor for the adaptive PPO learning rate")
    parser.add_argument("--terrain-climb-bonus", type=float,
                        help="Weight of vertical climb in terrain curriculum progress (0 keeps upstream).")
    parser.add_argument("--max-lr", type=float,
                        help="Upper bound for adaptive PPO learning rate schedule")
    parser.add_argument("--max-grad-norm", type=float, help="PPO gradient clip norm")
    parser.add_argument("--separate-grad-clip", action=argparse.BooleanOptionalAction,
                        help="Clip actor, critic, and log_std gradient norms independently")
    parser.add_argument("--log-std-lr-scale", type=float,
                        help="Relative LR multiplier for log_std parameter group")
    parser.add_argument("--entropy-coef", type=float,
                        help="Entropy regularization coefficient in PPO")
    parser.add_argument("--max-action-std", type=float,
                        help="Optional upper bound on Gaussian action std")
    parser.add_argument("--no-max-action-std", dest="max_action_std", action="store_const", const=None,
                        help="Disable the task's Gaussian action std cap")
    parser.add_argument("--swap-temperature", type=float, help="SwAV softmax temperature")
    parser.add_argument("--swap-reduction", choices=("sum", "mean"),
                        help="SwAV cross-entropy reduction across prototypes")
    parser.add_argument("--target-mode", choices=("obs", "zero_cmd", "himloco", "priv_vel_cmd"),
                        help="Successor input layout for SwAV target network")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction,
                        help="Enable training-time Adversarial Motion Priors (AMP) style reward")
    parser.add_argument("--amp-motion-set",
                        choices=("a1_diagonal", "a1_diagonal_turn", "a1_diagonal_omni", "a1_diagonal_multispeed",
                                 "a1_procedural_omni", "a1_procedural_stair_omni", "go2_procedural_omni", "go2_omni_stairs_v1", "go2_supermimic_v1",
                                 "upstream_trot", "upstream", "a1_trot", "a1_trot_fwd", "a1_locomotion"),
                        help="Preset local third_party A1 mocap subset or procedural omni gait when --amp-motions is omitted")
    parser.add_argument("--amp-obs-mode", choices=("wmp30", "joint24", "full43"), default="wmp30",
                        help="Observation layout for policy and expert AMP transitions")
    parser.add_argument("--amp-motions", type=Path, nargs="+", default=None,
                        help="Explicit AMP mocap .txt files overriding --amp-motion-set")
    parser.add_argument("--amp-reward-coef", type=float,
                        help="AMP style reward scale per second (scaled by dt to match HIMLoco)")
    parser.add_argument("--amp-task-lerp", type=float,
                        help="0 gives additive task + style; in (0, 1] interpolates (1-lerp)*style + lerp*task")
    parser.add_argument("--amp-discr-lr", type=float, help="AMP discriminator Adam LR")
    parser.add_argument("--amp-discr-weight-decay", type=float, help="AMP discriminator Adam weight decay")
    parser.add_argument("--amp-logit-reg", type=float, help="Squared L2 penalty coefficient on AMP logit weights")
    parser.add_argument("--amp-target-scale", type=float, help="LSGAN target magnitude (e.g. 0.8 avoids -1.0 clamp)")
    parser.add_argument("--amp-grad-pen-mix", action=argparse.BooleanOptionalAction,
                        help="Evaluate AMP gradient penalty on convex interpolations of expert and policy states")
    parser.add_argument("--amp-obs-noise-std", type=float,
                        help="Gaussian instance noise std applied to normalized AMP discriminator inputs")
    parser.add_argument("--amp-mirror-symmetry", action=argparse.BooleanOptionalAction,
                        help="Augment expert AMP clips with left-right sagittal mirror reflections")
    parser.add_argument("--amp-bidirectional", action=argparse.BooleanOptionalAction,
                        help="Augment expert AMP clips with time-reversed backward trajectories")
    parser.add_argument("--amp-discr-updates", type=int, help="Discriminator steps per PPO iteration")
    parser.add_argument("--amp-batch-size", type=int, help="AMP discriminator minibatch size")
    parser.add_argument("--amp-replay-size", type=int, help="AMP policy replay capacity")
    parser.add_argument("--amp-preload", type=int, help="Preloaded expert transitions")
    parser.add_argument("--amp-discr-widths", type=int, nargs="+",
                        help="AMP discriminator hidden widths")
    parser.add_argument("--warmstart-teacher", type=Path, help="Existing HIMLoco A1 checkpoint for action warm-start")
    parser.add_argument("--warmstart-iterations", type=int, default=0)
    parser.add_argument("--ppo-rollout-features", action=argparse.BooleanOptionalAction,
                        help="Use the estimator features recorded when PPO rollout actions were sampled")
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--diagnostics-interval", type=int)
    parser.add_argument("--calibration-interval", type=int)
    parser.add_argument("--checkpoint", type=Path, help="Load weights for evaluation or resume optimization")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--energy", action="store_true", help="Profile an evaluation rollout")
    parser.add_argument("--out", type=Path, required=True)
    if simulator:
        from isaaclab.app import AppLauncher

        # AppLauncher probes sys.argv before adding its own options.
        original = sys.argv
        try:
            if argv is not None:
                sys.argv = [original[0], *argv]
            AppLauncher.add_app_launcher_args(parser)
        finally:
            sys.argv = original
    else:
        parser.add_argument("--headless", action="store_true")
        parser.add_argument("--device")
    parser.add_argument("method", nargs="?", choices=("himloco", "ppo-mlp", "fully-snn", "s-him"))
    args, smoke, default_max_x = configure_blind_cli(parser, argv)
    # [教学] 显式调整辅助学习率时，避免续训载入的 Adam 参数组悄悄覆盖新值。
    explicit_flags = {token.split("=", 1)[0] for token in (sys.argv[1:] if argv is None else argv)}
    args.override_aux_lr = "--aux-learning-rate" in explicit_flags
    # [教学] 旧 ANN 任务沿用原生下限。只有显式覆盖才接管小批量内部的下限。
    args.override_lr_min = "--lr-min" in explicit_flags
    if any(value is not None and not math.isfinite(value) for value in (args.diagonal_trot, args.stumble)):
        parser.error("Reward overrides must be finite")
    if args.base_height_target is not None and not 0 < args.base_height_target < math.inf:
        parser.error("--base-height-target must be positive and finite")
    init_x = args.cmd_curriculum_init_x
    init_y = args.cmd_curriculum_init_y
    max_x = args.cmd_curriculum_max_x
    if init_x is not None and not 0 < init_x < float("inf"):
        parser.error("--cmd-curriculum-init-x must be positive and finite")
    if init_y is not None and not 0 <= init_y < float("inf"):
        parser.error("--cmd-curriculum-init-y must be non-negative and finite")
    if max_x is not None and not 0 < max_x < float("inf"):
        parser.error("--cmd-curriculum-max-x must be positive and finite")
    if init_x is not None and init_x > (default_max_x if max_x is None else max_x):
        parser.error(f"--cmd-curriculum-max-x (A1 default {default_max_x}) must be at least --cmd-curriculum-init-x")
    if not 0 < args.cmd_curriculum_step < float("inf"):
        parser.error("--cmd-curriculum-step must be positive and finite")
    if not 0 < args.cmd_curriculum_threshold <= 1:
        parser.error("--cmd-curriculum-threshold must be in (0, 1]")
    if not 0 < args.lr_min < math.inf:
        parser.error("--lr-min must be positive and finite")
    if args.override_lr_min and args.lr_min > args.max_lr:
        parser.error("--lr-min cannot exceed --max-lr")
    if not args.max_lr > 0:
        parser.error("--max-lr must be positive")
    if min(args.num_envs, args.steps, args.iterations, args.calibration_interval,
           args.estimator_width, args.estimator_layers, args.population, args.en_pop_dim, args.ticks) < 1:
        parser.error("counts and widths must be positive")
    if args.actor_widths is not None and min(args.actor_widths) < 1:
        parser.error("--actor-widths entries must be positive")
    if not 0 < args.actor_threshold < float("inf"):
        parser.error("--actor-threshold must be positive and finite")
    if (args.grsn_threshold is not None or args.grsn_bias is not None):
        if args.method != "s-him" or args.estimator != "grsn":
            parser.error("GRSN tuning requires a fresh S-HIM GRSN run")
        if args.grsn_threshold is not None and not 0 < args.grsn_threshold < float("inf"):
            parser.error("--grsn-threshold must be positive and finite")
        if args.grsn_bias is not None and (
                args.normalization == "none" or not abs(args.grsn_bias) < float("inf")):
            parser.error("--grsn-bias requires active normalization and a finite value")
    if args.actor_output_bias_offset and (
            not args.paper_training or args.checkpoint or not abs(args.actor_output_bias_offset) < float("inf")):
        parser.error("Actor output bias offset requires a fresh paper-training run and a finite offset")
    if args.warmstart_iterations < 0 or (args.warmstart_iterations > args.iterations and not args.checkpoint):
        parser.error("warm-start iterations must be within the run length")
    if bool(args.warmstart_teacher) != bool(args.warmstart_iterations):
        parser.error("warm-start requires a teacher checkpoint and positive warm-start iterations")
    if args.warmstart_teacher and not args.paper_training:
        parser.error("warm-start requires paper training")
    if args.ppo_rollout_features and not args.paper_training:
        parser.error("--ppo-rollout-features requires --paper-training")
    if args.paper_training and (args.method != "s-him" or args.eval):
        parser.error("--paper-training requires S-HIM training")
    if (args.snn_fusion != "off" or args.snn_temporal or args.snn_cuda_graphs or args.snn_defer_sync) and (
            args.method != "s-him" or args.eval):
        parser.error("Spiking kernel and synchronization options require S-HIM training")
    if args.snn_temporal and args.snn_fusion not in ("lif", "both"):
        parser.error("--snn-temporal requires --snn-fusion lif or both")
    if args.snn_cuda_graphs and not (args.paper_training and args.ppo_rollout_features and args.freeze_aux_estimator_stats):
        parser.error("--snn-cuda-graphs requires paper training with rollout features and frozen auxiliary statistics")
    if any(x is not None for x in (args.aux_samples, args.aux_epochs, args.aux_accumulation)):
        if args.method != "s-him" or args.eval:
            parser.error("Estimator sampling options require S-HIM training")
        if args.aux_samples is not None and args.aux_samples < 0:
            parser.error("--aux-samples must be nonnegative")
        if any(x is not None and x < 1 for x in (args.aux_epochs, args.aux_accumulation)):
            parser.error("--aux-epochs and --aux-accumulation must be positive")
    if args.aux_max_grad_norm is not None:
        if args.method not in ("s-him", "himloco") or args.eval:
            parser.error("--aux-max-grad-norm requires estimator training")
        if not 0 < args.aux_max_grad_norm < float("inf"):
            parser.error("--aux-max-grad-norm must be positive and finite")
    shim_only = (
        "actor_output_norm", "actor_type", "freeze_aux_estimator_stats", "balanced_calibration", "separate_grad_clip",
        "log_std_lr_scale", "swap_temperature", "swap_reduction", "target_mode", "ticks", "en_pop_dim",
        "actor_widths", "actor_norm", "actor_threshold", "actor_readout_mode", "actor_surrogate", "en_mean_range",
        "en_std", "freeze_encoder", "actor_intra_feedback", "actor_weight_decay",
        "multiscale_beta", "dual_spike_trace_readout", "actor_proprio_error",
    )
    if args.method != "s-him" and (
        any(getattr(args, key) != smoke[key] for key in shim_only if key != "en_std")
        or abs(args.en_std - smoke["en_std"]) > 1e-9
        or (args.method != "himloco" and args.lr_schedule != smoke["lr_schedule"])
    ):
        parser.error("S-HIM variant flags require method s-him")
    if args.actor_intra_feedback and args.actor_type not in ("lif", "popsan"):
        parser.error("--actor-intra-feedback requires --actor-type lif or popsan")
    if args.freeze_encoder and args.actor_type != "popsan":
        parser.error("--freeze-encoder requires --actor-type popsan")
    if args.en_mean_range[0] >= args.en_mean_range[1] or args.en_std <= 0:
        parser.error("--en-mean-range must be strictly increasing and --en-std must be positive")
    if args.actor_weight_decay < 0:
        parser.error("--actor-weight-decay must be non-negative")
    if args.amp:
        if args.eval:
            parser.error("--amp is a training option and cannot be used with --eval")
        if not math.isfinite(args.amp_reward_coef) or args.amp_reward_coef < 0 or not 0.0 <= args.amp_task_lerp <= 1.0:
            parser.error("--amp-reward-coef must be finite and >= 0 and --amp-task-lerp must be in [0, 1]")
        if min(args.amp_discr_lr, args.amp_discr_updates, args.amp_batch_size, args.amp_replay_size, args.amp_preload) <= 0:
            parser.error("AMP discriminator LR, updates, batch, replay, and preload counts must be positive")
        if min(args.amp_discr_widths) < 1:
            parser.error("--amp-discr-widths entries must be positive")
        if not 0 <= args.amp_discr_weight_decay < float("inf") or not 0 <= args.amp_logit_reg < float("inf"):
            parser.error("--amp-discr-weight-decay and --amp-logit-reg must be non-negative and finite")
    if not 0 < args.log_std_lr_scale < math.inf:
        parser.error("--log-std-lr-scale must be positive and finite")
    if min(args.learning_rate, args.aux_learning_rate, args.desired_kl, args.max_grad_norm,
           args.swap_temperature) <= 0:
        parser.error("learning rates, clip norm, KL target, and temperature must be positive")
    if args.checkpoint_interval < 0 or args.diagnostics_interval < 1:
        parser.error("invalid checkpoint or diagnostics interval")
    if args.energy and not args.eval:
        parser.error("--energy requires --eval")
    if args.success_distance_m is not None and (not args.eval or args.success_distance_m <= 0):
        parser.error("--success-distance-m requires evaluation and a positive distance")
    if args.rma_phase != "joint" and args.method != "fully-snn":
        parser.error("--rma-phase requires fully-snn")
    if args.rma_phase == "adaptation" and not args.checkpoint:
        parser.error("adaptation requires a trained base policy as --checkpoint")
    if args.impulse and not 0 <= args.impulse_step < args.steps:
        parser.error("the impulse control step must lie in the rollout")
    if args.eval and not args.checkpoint:
        parser.error("--eval requires --checkpoint")
    return args


def execute(args, workflow=run):
    """Launch a blind locomotion workflow inside the simulation lifecycle.

    --- [教学导读] ---
    受管训练把回执和输出目录的收尾放进仿真回调。Isaac Sim 关闭时可能直接退出
    整个进程，因此在调用应用关闭前必须落盘任务状态。
    """
    sys.path[:0] = [str(HIM / "isaaclab_migration"), str(HIM / "rsl_rl")]
    from isaaclab.app import AppLauncher

    launch(AppLauncher, args, workflow)


def main():
    args = parse_args()
    if not args.eval:
        from graduation.experiments.shim_runs import inspect_task
        from graduation.paths import ROOT

        if not args.task:
            raise ValueError("Training requires an explicit --task. Use train_shim.py.")
        if args.out.resolve().is_relative_to((ROOT / "runs/s_him").resolve()):
            raise ValueError("Managed directories require train_shim.py")
        robot = next(name for name in ("go2", "a1") if f"_{name}_" in args.task)
        print(inspect_task(args, robot)[0], flush=True)
    execute(args)


if __name__ == "__main__":
    main()
