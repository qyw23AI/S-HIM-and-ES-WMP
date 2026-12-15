#!/usr/bin/env python3
"""Run standard or extended Go2 Isaac Lab replays from a managed checkpoint.

--- [教学导读] ---
默认标准套件沿用原五档。每档在独立 Isaac Sim 进程启动，避免场景清理影响下一个档位；
断点哈希相同且完整的原生结果可复用，新增档位不会覆盖旧轨迹。
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.evaluation.go2_native_protocol import (
    FLAT_SPEEDS,
    STAIR_HEIGHTS,
    STAIR_SPEEDS,
    read_replay,
    suite_cases,
    summarize_cases,
)
from graduation.paths import HIM, ROOT

CATEGORY = "05_eval_diagnostics"
RUNS = ROOT / "runs/s_him/go2" / CATEGORY
REPLAY_FILES = ("energy.json", "trials.json", "gait_trace.npz")


def parse_args(argv=None):
    """Validate one suite or a single explicitly selected scene."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--suite", choices=("standard", "extended"), default="standard")
    parser.add_argument("--topic", help="Canonical diagnostics topic (defaults to training topic)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stair-speed", type=float, choices=STAIR_SPEEDS)
    parser.add_argument("--speed", type=float, choices=sorted(set(FLAT_SPEEDS + STAIR_SPEEDS)))
    parser.add_argument("--height", "--step-height", type=float, choices=(0.0, *STAIR_HEIGHTS))
    parser.add_argument("--case-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.speed is None) != (args.height is None):
        parser.error("--speed and --height must be supplied together")
    if args.case_worker and args.speed is None:
        parser.error("A case worker requires --speed and --height")
    if args.speed is not None:
        if args.stair_speed is not None:
            parser.error("--stair-speed applies to suites")
        speeds = STAIR_SPEEDS if args.height else FLAT_SPEEDS
        if args.speed not in speeds:
            parser.error("Speed is unsupported for the selected height")
    if args.topic and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.topic):
        parser.error("--topic must be a canonical topic slug")
    return args


def source_info(checkpoint):
    """Require the managed manifest and checkpoint to identify the same Go2 policy.

    --- [教学导读] ---
    ANN 与 S-HIM 的动作维度相同，所以还核对方法、任务、运行 ID 和关节名称。
    """
    import torch
    from graduation.legacy import load_config

    train = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if train["robot"] != "go2" or train["method"] not in ("himloco", "s-him"):
        raise ValueError("Expected a managed Go2 ANN or S-HIM checkpoint")
    if any(state[key] != train[key] for key in ("robot", "method", "task", "run_id")):
        raise ValueError("Checkpoint differs from the training manifest")
    cfg, _ = load_config(train["task"])
    joints = state["joint_names"]
    if len(joints) != 12 or set(joints) != set(cfg.init_state.default_joint_angles):
        raise ValueError("Unexpected Go2 joint names")
    tag = train["exp_tag"]
    if tag == "s4_full" and train["method"] == "himloco":
        tag = "s4_ann"
    if re.match(r"^h[123]_", tag):
        tag = tag.partition("_")[0]
    return train, tag, int(state["iteration"]), joints


def _write(path, content):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content)
    pending.replace(path)


def _save_json(path, data):
    _write(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _case_complete(manifest_path, digest, speed, height, device):
    existing = json.loads(manifest_path.read_text())
    return (
        existing.get("status") == "completed"
        and existing.get("checkpoint_sha256") == digest
        and existing.get("speed_mps") == speed
        and existing.get("height_m") == height
        and existing.get("device", "cuda:0").startswith("cpu") == device.startswith("cpu")
        and all((manifest_path.parent / name).is_file() for name in REPLAY_FILES)
    )


def run_case(args, train, tag, iteration, joints, topic, digest):
    """Run one scenario, retaining any older records or interrupted attempts."""
    folder = RUNS / topic
    for path in sorted(folder.glob("*/manifest.json")):
        if _case_complete(path, digest, args.speed, args.height, args.device):
            print(f"Reused {path.parent}", flush=True)
            return
    date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    model = "ann" if train["method"] == "himloco" else "shim"
    amp = train.get("amp_motion_set")
    amp_tag = "noamp" if not amp else ("amp-smv1" if amp == "go2_supermimic_v1" else "amp-custom")
    name = (
        f"{date}_{tag}_at{iteration}_{round(args.speed * 100):03d}cms_{round(args.height * 1000):03d}mm"
        f"__{model}__{amp_tag}__s{train['seed']:03d}__isaaclab"
    )
    out = folder / name
    repeat = 1
    while out.exists():
        repeat += 1
        out = folder / f"{name}__r{repeat}"
    out.mkdir(parents=True)
    args.output_dir, args.joint_names, args.iteration = out, joints, iteration
    args.robot, args.method = "go2", train["method"]
    receipt = out / "manifest.json"
    manifest = dict(
        purpose="Measure Go2 gait, staircase traversal, and theoretical synaptic energy in Isaac Lab.",
        change_vs_baseline="Use the same paired starts and scoring across base and limit cases.",
        robot="go2",
        route="s_him",
        category=CATEGORY,
        topic=topic,
        method=args.method,
        seed=train["seed"],
        amp_motion_set=amp,
        hostname=socket.gethostname(),
        device=args.device,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_tag=tag,
        source_run_id=train["run_id"],
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=digest,
        suite=args.suite,
        iteration=iteration,
        speed_mps=args.speed,
        height_m=args.height,
        starts=16,
        steps=800,
        tread_m=0.31,
        rises=10,
        geometry="main",
        status="initializing",
    )
    _save_json(receipt, manifest)
    (out / "README.md").write_text(
        f"# Go2 {tag} @{iteration} native replay\n\n{manifest['purpose']} {manifest['change_vs_baseline']}\n\n"
        f"Go2 · {CATEGORY}/{topic} · AMP {amp} · Host {manifest['hostname']} · Git {manifest['git_commit']}\n\n"
        f"Command {args.speed:g} m/s · riser {args.height * 100:g} cm · 16 paired starts\n"
    )
    sys.path[:0] = [str(HIM / "isaaclab_migration"), str(HIM / "rsl_rl")]
    app = None
    try:
        from isaaclab.app import AppLauncher

        app_args = SimpleNamespace(headless=True, device=args.device, enable_cameras=False)
        app = AppLauncher(vars(app_args), multi_gpu=False).app
        from graduation.evaluation.go2_native_replay import evaluate

        manifest["status"] = "running"
        _save_json(receipt, manifest)
        trials, energy = evaluate(args, args.height)
        _save_json(out / "trials.json", trials)
        _save_json(out / "energy.json", energy)
        manifest["status"] = "completed"
        print(f"Completed {out} ({energy['energy_nj_per_decision']:.3f} nJ/dec)", flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        _save_json(receipt, manifest)
        if app is not None:
            app.close()


def _number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def write_reports(folder):
    """Write replay summaries, including prior five-case results in the topic.

    --- [教学导读] ---
    当扩展场景逐一完成时更新报告。历史五档门槛和五档能耗均值始终只按原档位计算。
    """
    grouped = {}
    for path in sorted(folder.glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m.get("status") != "completed" or not all((path.parent / name).is_file() for name in REPLAY_FILES):
            continue
        if "speed_mps" not in m or "height_m" not in m or m.get("geometry", "main") != "main":
            continue
        base = f"{m['source_tag']}@{m['iteration']}"
        key = base
        digest = m["checkpoint_sha256"]
        if key in grouped and grouped[key][0] != digest:
            key += f" {digest[:8]}"
        _, cases = grouped.setdefault(key, (digest, {}))
        sample = read_replay(path.parent)
        energy = json.loads((path.parent / "energy.json").read_text())
        sample["energy_nj_per_decision"] = energy["energy_nj_per_decision"]
        cases.setdefault((m["speed_mps"], m["height_m"]), sample)

    runs = {key: summarize_cases(cases) for key, (_, cases) in sorted(grouped.items())}
    lines = [
        "# Go2 native Isaac Lab evaluation",
        "",
        "Each case uses 16 paired starts and at most 800 control steps. Flat-gait metrics exclude the first 2 s "
        "and use a 10 N support threshold.",
        "The stairs have ten vertical risers and 31 cm treads. Displacement is relative to each trial's starting "
        "position. Synaptic energy uses the 45 nm theoretical model.",
        "",
        "|Policy|Standard suite|Extended suite|Standard stair passes at 6.5 / 8.5 cm|Standard mean nJ/dec|",
        "|---|---|---|---:|---:|",
    ]
    for key, run in runs.items():
        stairs = " / ".join(f"{n}/16" for n in run.get("stairs", ())) or "—"
        lines.append(
            f"|{key}|{'Complete' if run['standard_complete'] else 'Pending'}|"
            f"{run['extended_cases_completed']}/{run['extended_cases_total']}|{stairs}|"
            f"{_number(run.get('mean_energy_nj_per_decision'))}|"
        )
    lines.extend(
        [
            "",
            "## Flat ground",
            "",
            "|Policy|Command m/s|vx|Flight fraction|Front-leg sync|Diagonal correlation|"
            "Diagonal gap|Touchdown Hz|Swing clearance p95 m|nJ/dec|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, (_, cases) in sorted(grouped.items()):
        for (speed, height), row in sorted(cases.items()):
            if not height:
                metrics = row["metrics"]
                values = " | ".join(
                    _number(metrics.get(k))
                    for k in (
                        "vx",
                        "flight_frac",
                        "front_leg_sync",
                        "diag_corr",
                        "diag_gap",
                        "touchdown_hz",
                        "swing_p95_m",
                    )
                )
                lines.append(f"|{key}|{speed:g}|{values}|{_number(row['energy_nj_per_decision'])}|")
    lines.extend(
        [
            "",
            "## Staircases",
            "",
            "|Policy|Riser cm|Command m/s|Four-foot first-tread support|Stair passes|"
            "Furthest displacement m|Median furthest displacement m|nJ/dec|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, (_, cases) in sorted(grouped.items()):
        for (speed, height), row in sorted(cases.items(), key=lambda item: item[0][::-1]):
            if height:
                lines.append(
                    f"|{key}|{height * 100:g}|{speed:g}|{row['first_tread']}/16|{row['passes']}/16|"
                    f"{_number(row['max_forward_displacement_m'])}|"
                    f"{_number(row['median_max_forward_displacement_m'])}|"
                    f"{_number(row['energy_nj_per_decision'])}|"
                )
    _save_json(folder / "gait_gate.json", dict(protocol="go2_exact_stairs", runs=runs))
    _write(folder / "summary.md", "\n".join(lines) + "\n")


def main():
    args = parse_args()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    train, tag, iteration, joints = source_info(args.checkpoint)
    topic = args.topic or train["topic"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", topic):
        raise ValueError("Invalid diagnostics topic in training manifest")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.case_worker:
        run_case(args, train, tag, iteration, joints, topic, digest)
        return

    cases = ((args.speed, args.height),) if args.speed is not None else suite_cases(args.suite, args.stair_speed)
    for speed, height in cases:
        # [教学] Kit SDK 关闭时可能直接结束进程，因此每档在独立子进程落盘后退出。
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(args.checkpoint),
            "--case-worker",
            "--suite",
            args.suite,
            "--topic",
            topic,
            "--device",
            args.device,
            "--speed",
            str(speed),
            "--height",
            str(height),
        ]
        subprocess.run(command, check=True, cwd=ROOT)
        manifest_paths = (RUNS / topic).glob("*/manifest.json")
        if not any(_case_complete(p, digest, speed, height, args.device) for p in manifest_paths):
            raise RuntimeError(f"No complete replay for {speed} m/s and {height} m")
        write_reports(RUNS / topic)


if __name__ == "__main__":
    main()
