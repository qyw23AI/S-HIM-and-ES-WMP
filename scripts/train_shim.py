#!/usr/bin/env python3
"""Run a named Go2 or A1 experiment with a verified training identity.

--- [教学导读] ---
主平台为 Go2，仍要求显式选择机型。实验编号只决定实验组，机型与算法共同
确定任务；参数沿用原训练解析器，避免两套默认值逐渐偏离。
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.experiments.shim_runs import check_existing, inspect_task, record_run
from graduation.paths import ROOT
from scripts.bench_blind import execute, parse_args

METHODS = {"ann": "himloco", "shim": "s-him", "fully-snn": "fully-snn", "ppo-mlp": "ppo-mlp"}
EXPERIMENTS = {"e02_main_baselines": "reflex_climb", "e03_history_h8": "h8", "e04_history_h12": "h12",
               "e05_stairs40": "stairs40", "e06_swing09": "swing09", "e01_aux_budget": "reflex_climb"}


def plan(argv, runs=None):
    """Construct an explicit task and a unique output directory without writing.

    --- [教学导读] ---
    续训轮数为追加轮数，评测单独归档。禁止通过附加参数覆盖机型、任务和保存路径。
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--robot", required=True, choices=("go2", "a1"))
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--amp", required=True, choices=("on", "off"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--amp-motion-set", choices=("go2_procedural_omni", "go2_omni_stairs_v1", "go2_supermimic_v1"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rma-phase", choices=("policy", "adaptation", "joint"), default="joint")
    parser.add_argument("--snn-fusion", choices=("off", "lif", "grsn", "both"), default="off")
    ints = ("steps", "num-envs", "checkpoint-interval", "diagnostics-interval", "aux-samples",
            "aux-epochs", "aux-accumulation")
    flags = ("snn-temporal", "snn-cuda-graphs", "snn-defer-sync", "eval")
    for name in ints:
        parser.add_argument("--" + name, type=int)
    for name in flags[:-1]:
        parser.add_argument("--" + name, action="store_true")
    opts = parser.parse_args(argv)
    if opts.seed < 0 or opts.iterations < 1 or any(x is not None and x < 1 for x in (opts.num_envs, opts.steps)):
        parser.error("Expected nonnegative seed and positive run sizes")
    if opts.eval and opts.amp == "on":
        parser.error("Evaluation requires --amp off")
    if opts.robot != "go2" and opts.experiment != "e02_main_baselines":
        parser.error("This variant is Go2 only")
    if opts.experiment in ("e01_aux_budget", "e06_swing09") and opts.method != "shim":
        parser.error("This experiment requires shim")
    prefix = "s_him" if opts.method == "shim" else "himloco"
    task = f"{prefix}_{opts.robot}_b0_{EXPERIMENTS[opts.experiment]}"
    label = opts.method.replace("-", "_") + ("_amp" if opts.amp == "on" else "")
    if opts.method == "fully-snn":
        label += "_" + opts.rma_phase
    if opts.eval:
        label += "_eval"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:10]
    base = (runs or ROOT / "runs") / "s_him" / opts.robot
    out = base / opts.experiment / label / f"seed_{opts.seed:03d}" / run_id
    if out.resolve() != out:
        parser.error("Refusing a redirected run path")
    raw = [METHODS[opts.method], "--task", task, "--out", str(out), "--seed", str(opts.seed),
           "--iterations", str(opts.iterations), "--amp" if opts.amp == "on" else "--no-amp",
           "--rma-phase", opts.rma_phase, "--snn-fusion", opts.snn_fusion, "--headless", "--device", opts.device]
    if opts.amp_motion_set:
        raw += ["--amp-motion-set", opts.amp_motion_set]
    if opts.checkpoint:
        raw += ["--checkpoint", str(opts.checkpoint.resolve(strict=True))]
    for name in ints:
        value = getattr(opts, name.replace("-", "_"))
        if value is not None:
            raw += ["--" + name, str(value)]
    raw += ["--" + name for name in flags if getattr(opts, name.replace("-", "_"))]
    args = parse_args(raw, simulator=not opts.dry_run)
    args.managed = True
    info, cfg, train = inspect_task(args, opts.robot)
    args.expected_joints = info["joints"]
    info.update(experiment=opts.experiment, output=str(out))
    check_existing(out.parent, info, opts.repeat)
    return opts, args, info, cfg, train


def main():
    opts, args, info, cfg, train = plan(sys.argv[1:])
    print(json.dumps(info, indent=2), flush=True)
    if not opts.dry_run:
        with record_run(args, info, cfg, train, opts.repeat):
            execute(args)


if __name__ == "__main__":
    main()
