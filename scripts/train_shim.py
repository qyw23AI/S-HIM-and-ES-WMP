#!/usr/bin/env python3
"""Run a named Go2 or A1 experiment with a verified identity and canonical run layout.

--- [教学导读] ---
主平台为 Go2，仍要求显式选择机型、类别、专题与实验目的。
新实验一律落入标准五级目录：
    runs/s_him/<robot>/<category>/<topic>/<YYYYMMDD>_<tag>__<method>__<amp_tag>__s<seed>[__<mode>][__r<k>]/
旧的 `--experiment e01..e06` 参数仍向后兼容，自动映射到对应的规范类别与专题。
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.experiments.shim_runs import check_existing, inspect_task, record_run, snapshot
from graduation.paths import ROOT
from scripts.bench_blind import execute, parse_args, run

METHODS = {"ann": "himloco", "shim": "s-him", "fully-snn": "fully-snn", "ppo-mlp": "ppo-mlp"}
CATEGORIES = {
    "amp_data": "01_amp_data",
    "01_amp_data": "01_amp_data",
    "ann_alignment": "02_ann_alignment",
    "02_ann_alignment": "02_ann_alignment",
    "baselines": "03_baselines",
    "03_baselines": "03_baselines",
    "ablations": "04_ablations",
    "04_ablations": "04_ablations",
    "eval_diagnostics": "05_eval_diagnostics",
    "05_eval_diagnostics": "05_eval_diagnostics",
    "infra_smoke": "06_infra_smoke",
    "06_infra_smoke": "06_infra_smoke",
}
TASK_VARIANTS = (
    "reflex_climb", "h8", "h12", "stairs40", "swing09",
    "upstream", "b0_diag", "b0_linz15", "b0_clear_soft", "upstream_diag",
)
EXPERIMENTS = {
    "e01_aux_budget": ("02_ann_alignment", "e01_aux_budget", "reflex_climb"),
    "e02_main_baselines": ("03_baselines", "e02_main_baselines", "reflex_climb"),
    "e03_history_h8": ("04_ablations", "e03_history_h8", "h8"),
    "e04_history_h12": ("04_ablations", "e04_history_h12", "h12"),
    "e05_stairs40": ("04_ablations", "e05_stairs40", "stairs40"),
    "e06_swing09": ("04_ablations", "e06_swing09", "swing09"),
}
AMP_TAGS = {
    "go2_supermimic_v1": "amp-smv1",
    "go2_omni_stairs_v1": "amp-omni15",
    "go2_procedural_omni": "amp-proc11",
    "a1_procedural_stair_omni": "amp-a1s16",
}
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _amp_tag(amp_enabled, motion_set):
    if not amp_enabled:
        return "noamp"
    return AMP_TAGS.get(motion_set, "amp-custom")


def _allocate_run_dir(topic_dir, base_name, repeat):
    candidate = topic_dir / base_name
    if not candidate.exists():
        return candidate
    if not repeat:
        return candidate
    idx = 2
    while (topic_dir / f"{base_name}__r{idx}").exists():
        idx += 1
    return topic_dir / f"{base_name}__r{idx}"


def plan(argv, runs=None):
    """Construct an explicit task and a human-readable canonical output directory without writing.

    --- [教学导读] ---
    续训轮数为追加轮数，评测单独归档。新接口强制填写 `--purpose`（实验目的），
    确保每条运行都自带清晰的目录名与实验身份证（manifest.json）。
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--robot", required=True, choices=("go2", "a1"))
    parser.add_argument("--category", choices=tuple(CATEGORIES))
    parser.add_argument("--topic", help="Short English topic folder name under the category")
    parser.add_argument("--tag", help="Short experiment variant tag used in the readable run directory name")
    parser.add_argument("--purpose", help="One-sentence purpose of this run (required with --category/--topic)")
    parser.add_argument("--change", help="Summary of changes compared to the reference baseline")
    parser.add_argument("--task-variant", choices=TASK_VARIANTS, default=None,
                        help="Task suffix variant under <method>_<robot>_b0_<variant> (default reflex_climb)")
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS),
                        help="Legacy alias mapping e01..e06 onto canonical category/topic/task-variant")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--amp", required=True, choices=("on", "off"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--amp-motion-set", choices=("go2_procedural_omni", "go2_omni_stairs_v1", "go2_supermimic_v1"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-config", type=Path, help="Write the resolved preflight configuration to this file")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", type=int, choices=(4,), default=4)
    parser.add_argument("--rma-phase", choices=("policy", "adaptation", "joint"), default="joint")
    parser.add_argument("--snn-fusion", choices=("off", "lif", "grsn", "both"), default="off")
    parser.add_argument("--actor-widths", nargs="+", help="Actor hidden widths separated by spaces or commas")
    ints = ("steps", "num-envs", "checkpoint-interval", "diagnostics-interval", "aux-samples",
            "aux-epochs", "aux-accumulation", "estimator-width")
    floats = ("learning-rate", "aux-learning-rate", "max-grad-norm", "aux-max-grad-norm", "swap-temperature",
              "desired-kl", "entropy-coef", "amp-reward-coef", "lr-min", "max-lr", "diagonal-trot", "stumble",
              "log-std-lr-scale", "base-height-target")
    strings = ("lr-schedule", "swap-reduction", "target-mode")
    bool_opts = ("actor-intra-feedback", "ppo-rollout-features", "terrain-adaptive-lin-vel-z")
    flags = ("snn-temporal", "snn-cuda-graphs", "snn-defer-sync", "no-max-action-std", "eval")
    for name in ints:
        parser.add_argument("--" + name, type=int)
    for name in floats:
        parser.add_argument("--" + name, type=float)
    for name in strings:
        parser.add_argument("--" + name)
    for name in bool_opts:
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction, default=None)
    for name in flags[:-1]:
        parser.add_argument("--" + name, action="store_true")
    opts = parser.parse_args(argv)

    if opts.seed < 0 or opts.iterations < 1 or any(x is not None and x < 1 for x in (opts.num_envs, opts.steps)):
        parser.error("Expected nonnegative seed and positive run sizes")
    if opts.eval and opts.amp == "on":
        parser.error("Evaluation requires --amp off")
    if opts.dry_run_config and not opts.dry_run:
        parser.error("--dry-run-config requires --dry-run")

    if opts.experiment:
        default_cat, default_topic, default_variant = EXPERIMENTS[opts.experiment]
        category = CATEGORIES[opts.category] if opts.category else default_cat
        topic = opts.topic or default_topic
        variant = opts.task_variant or default_variant
        exp_tag = opts.tag or opts.experiment
        purpose = opts.purpose or f"Managed {opts.experiment} run ({opts.robot}, {opts.method}, amp={opts.amp})"
    else:
        if not opts.category or not opts.topic:
            parser.error("Specify --category and --topic (or legacy --experiment)")
        if not opts.purpose or not opts.purpose.strip():
            parser.error("--purpose is required when launching a managed run with --category/--topic")
        category = CATEGORIES[opts.category]
        topic = opts.topic
        variant = opts.task_variant or "reflex_climb"
        exp_tag = opts.tag or topic
        purpose = opts.purpose.strip()

    for label_name, value in (("topic", topic), ("tag", exp_tag)):
        if not SLUG_RE.match(value):
            parser.error(f"Invalid {label_name} '{value}': use ASCII letters, digits, '_' or '-'")

    if opts.robot != "go2" and variant != "reflex_climb":
        parser.error("This task variant is Go2 only")
    if (opts.experiment in ("e01_aux_budget", "e06_swing09") or variant == "swing09") and opts.method != "shim":
        parser.error("This experiment requires shim")

    prefix = "s_him" if opts.method == "shim" else "himloco"
    task = f"{prefix}_{opts.robot}_b0_{variant.removeprefix('b0_')}"
    method_label = opts.method.replace("-", "_")
    if opts.method == "fully-snn":
        method_label += "_" + opts.rma_phase

    # Resolve effective AMP motion set for the readable run_id before writing anything
    probe_raw = [METHODS[opts.method], "--task", task, "--out", str((runs or ROOT / "runs") / "_probe"),
                 "--seed", str(opts.seed), "--iterations", str(opts.iterations),
                 "--amp" if opts.amp == "on" else "--no-amp",
                 "--rma-phase", opts.rma_phase, "--snn-fusion", opts.snn_fusion,
                 "--headless", "--device", opts.device, "--stage", str(opts.stage)]
    if opts.amp_motion_set:
        probe_raw += ["--amp-motion-set", opts.amp_motion_set]
    if opts.checkpoint:
        probe_raw += ["--checkpoint", str(opts.checkpoint.resolve(strict=True))]
    if opts.actor_widths:
        # [教学] 管理入口接受逗号简写，低层入口统一解析为空格分隔的整数。
        widths = [width for token in opts.actor_widths for width in token.split(",")]
        probe_raw += ["--actor-widths", *widths]
    for name in (*ints, *floats, *strings):
        value = getattr(opts, name.replace("-", "_"))
        if value is not None:
            probe_raw += ["--" + name, str(value)]
    for name in bool_opts:
        value = getattr(opts, name.replace("-", "_"))
        if value is True:
            probe_raw.append("--" + name)
        elif value is False:
            probe_raw.append("--no-" + name)
    probe_raw += ["--" + name for name in flags if getattr(opts, name.replace("-", "_"))]

    args = parse_args(probe_raw, simulator=not opts.dry_run)
    args.managed = True
    info, cfg, train = inspect_task(args, opts.robot)

    amp_tag = _amp_tag(opts.amp == "on", info.get("motion_set"))
    date_prefix = datetime.now().strftime("%Y%m%d")
    mode_suffix = "__eval" if opts.eval else ("__resume" if opts.checkpoint else "")
    # [教学] 奖励快筛沿用定稿的 s42 标识，既有专题保留三位种子命名。
    seed_tag = str(opts.seed) if topic == "reward_screen_v2" else f"{opts.seed:03d}"
    base_name = f"{date_prefix}_{exp_tag}__{method_label}__{amp_tag}__s{seed_tag}{mode_suffix}"

    topic_dir = (runs or ROOT / "runs") / "s_him" / opts.robot / category / topic
    out = _allocate_run_dir(topic_dir, base_name, opts.repeat)
    if out.resolve() != out:
        parser.error("Refusing a redirected run path")

    args.out = out
    args.expected_joints = info["joints"]
    info.update(
        route="s_him",
        category=category,
        topic=topic,
        exp_tag=exp_tag,
        experiment=opts.experiment or topic,
        purpose=purpose,
        change_vs_baseline=opts.change,
        amp_motion_set=info.get("motion_set"),
        amp_reward_coef=args.amp_reward_coef if args.amp else None,
        stage=opts.stage,
        output=str(out),
    )
    check_existing(out.parent, info, opts.repeat)
    return opts, args, info, cfg, train


def main():
    opts, args, info, cfg, train = plan(sys.argv[1:])
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
    if opts.dry_run:
        if opts.dry_run_config:
            snapshot(args, cfg, train, "dry-run", path=opts.dry_run_config)
        return

    def managed_run(runtime_args):
        # [教学] Isaac Sim 可能在 close 时直接结束进程，先关闭回执上下文。
        with record_run(runtime_args, info, cfg, train, opts.repeat):
            run(runtime_args)

    execute(args, workflow=managed_run)


if __name__ == "__main__":
    main()
