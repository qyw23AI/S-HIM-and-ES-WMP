#!/usr/bin/env python3
"""Run the S-HIM direction queue sequentially and apply CPU checkpoint gates.

--- [教学导读] ---
及时读取原子落盘的检查点，用上楼梯列 6–11 的均值判定。训练与评测
是独立进程，未达标时只向本监督器启动的训练进程组发送 SIGINT。
既有训练从进程退出后接管，资源不会重复占用。
"""

import argparse
import ast
import fcntl
import json
import math
import os
from datetime import datetime
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = (
    "d2_lookahead_l1_swing",
    "d3_climb_unshackle_airtime",
    "d6_reflex_synergy_allstar",
    "d1_amp_stair30",
    "d4_curriculum_outbound",
    "d5_long_multiscale_shim",
)
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:nan|inf)(?![\w.])", re.IGNORECASE)
HARD_ERROR = re.compile(r"Traceback \(most recent call last\)|CUDA out of memory", re.IGNORECASE)
FREQUENCY = re.compile(r"dominant=([\d.]+) Hz")
CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "disable",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def emit(run, event, **fields):
    """Append a timestamped decision or supervision observation."""
    entry = {"time": datetime.now().astimezone().isoformat(), "run": run.name, "event": event, **fields}
    encoded = json.dumps(entry, ensure_ascii=True)
    with (run / "gate_events.jsonl").open("a") as log:
        print(encoded, file=log)
    print(encoded, flush=True)


def read_checkpoint(path, num_envs):
    """Read exact stair group membership without opening a simulation app."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    levels = state["terrain_levels"].flatten().to(torch.float64)
    if len(levels) != num_envs or not torch.isfinite(levels).all():
        raise ValueError(f"Invalid terrain levels in {path}")
    columns = torch.arange(num_envs) * 20 // num_envs
    stairs = levels[(columns >= 6) & (columns <= 11)]
    return {"iteration": int(state["iteration"]), "stairs_up": float(stairs.mean()), "stairs_envs": len(stairs)}


def inspect_checkpoint(path, args):
    command = [str(args.cpu_python), str(Path(__file__).resolve()), "--measure", str(path),
               "--num-envs", str(args.num_envs)]
    return json.loads(subprocess.check_output(command, env=CPU_ENV, text=True, timeout=45))


def replay(run, checkpoint, args):
    """Run exact checkpoint replays and return the flat action spectrum."""
    with (run / f"mujoco_{checkpoint.stem}.log").open("w") as log:
        flat = None
        for terrain, height, steps in (("flat", 0.0, 450), ("stairs", 0.08, 500), ("stairs", 0.12, 500)):
            print(f"--- {terrain} {height:.2f} m ---", file=log, flush=True)
            command = [str(args.cpu_python), str(ROOT / "scripts/eval_shim_mujoco.py"),
                       "--checkpoint", str(checkpoint), "--terrain", terrain, "--step-height", str(height),
                       "--steps", str(steps), "--command", "0.6", "0", "0"]
            result = subprocess.run(command, cwd=ROOT, env=CPU_ENV, check=False, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            print(result.stdout, file=log, flush=True)
            if result.returncode:
                raise RuntimeError(f"MuJoCo {terrain} failed, see {log.name}")
            if terrain == "flat":
                found = FREQUENCY.search(result.stdout)
                if found is None:
                    raise RuntimeError(f"Missing flat spectrum, see {log.name}")
                flat = float(found[1])
    return flat


def check_gate(run, iteration, args, row, initial_x, terminate):
    """Measure one gate and interrupt an owned process if a stop rule fires."""
    checkpoint = run / f"model_{iteration:06d}.pt"
    stats = inspect_checkpoint(checkpoint, args)
    if stats["iteration"] != iteration:
        raise ValueError(f"Wrong iteration in {checkpoint}")
    stairs = stats["stairs_up"]
    if iteration == 500:
        stuck = row is not None and row.get("command_range_x") == [-initial_x, initial_x]
        stop = stairs < 0.60 and stuck
    elif iteration == 1000:
        stop = stairs < 1.60
    else:
        stop = stairs < 3.0
    if stop:
        terminate()
    if iteration == 1000:
        try:
            stats["dominant_hz"] = replay(run, checkpoint, args)
        except (RuntimeError, subprocess.SubprocessError) as error:
            terminate()
            emit(run, "evaluation_error", iteration=iteration, error=str(error), **{
                key: value for key, value in stats.items() if key != "iteration"
            })
            return False
        if stats["dominant_hz"] > 5.0:
            stop = True
            terminate()
    emit(run, "gate", passed=not stop, **stats)
    return not stop


def parse_row(line):
    """Return a training diagnostics row and any hard failure it identifies."""
    if HARD_ERROR.search(line):
        return None, line.strip()
    if not line.startswith("{'iteration':"):
        return None, None
    if NUMBER.search(line):
        return None, "Nonfinite training diagnostic"
    row = ast.literal_eval(line)
    ratios = row.get("actor_layer_silent_ratios") or []
    if any(not math.isfinite(value) or value > 0.25 for value in ratios):
        return row, "Silent-layer threshold exceeded"
    return row, None


def watch(run, args, alive, terminate, initial_x, gates, *, log_name="train.log"):
    """Observe a training process until completion or a gate failure."""
    rows = {}
    offset = 0
    status_due = time.monotonic()
    for gate in gates:
        ckpt = run / f"model_{gate:06d}.pt"
        while True:
            log = run / log_name
            if log.exists():
                with log.open(errors="replace") as stream:
                    stream.seek(offset)
                    while line := stream.readline():
                        if not line.endswith("\n"):
                            break
                        offset = stream.tell()
                        row, failure = parse_row(line)
                        if failure:
                            terminate()
                            emit(run, "training_error", reason=failure)
                            return False
                        if row is not None:
                            rows[row["iteration"]] = row
            if ckpt.is_file():
                if not check_gate(run, gate, args, rows.get(gate), initial_x, terminate):
                    return False
                break
            if not alive():
                if ckpt.is_file():
                    continue
                emit(run, "missing_checkpoint", iteration=gate)
                return False
            if time.monotonic() >= status_due:
                latest = rows[max(rows)] if rows else {}
                emit(run, "progress", iteration=latest.get("iteration", 0),
                     terrain_level=latest.get("terrain_level"),
                     command_range_x=latest.get("command_range_x"))
                status_due = time.monotonic() + 1800
            time.sleep(5)
    return True


def run_training(run, args, task, iterations, *, start=0, initial_x=0.2, resume=None):
    """Launch one local systemd scope and supervise it before releasing the queue."""
    run.mkdir(parents=True, exist_ok=resume is not None)
    log_name = "train.log" if resume is None else "continuation.log"
    gates = tuple(gate for gate in (500, 1000, 2000) if start < gate <= start + iterations)
    command = ["systemd-run", "--user", "--scope", "--quiet", "env", "MALLOC_ARENA_MAX=2",
               "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4", "PYTHONUNBUFFERED=1",
               str(args.train_python), str(ROOT / "scripts/bench_blind.py"), "s-him",
               "--task", task, "--num-envs", str(args.num_envs), "--steps", "100", "--seed", "1",
               "--iterations", str(iterations), "--checkpoint-interval", "250",
               "--diagnostics-interval", "10", "--headless", "--out", str(run)]
    if resume is not None:
        command.extend(("--checkpoint", str(resume)))
    with (run / log_name).open("x") as log:
        train = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        emit(run, "started", pid=train.pid, task=task, iterations=iterations, start=start)
        interrupted = False

        def terminate():
            nonlocal interrupted
            if not interrupted and train.poll() is None:
                os.killpg(train.pid, signal.SIGINT)
                interrupted = True

        try:
            success = watch(run, args, lambda: train.poll() is None, terminate, initial_x, gates, log_name=log_name)
        except BaseException:
            terminate()
            train.wait(timeout=180 if interrupted else None)
            raise
        if not success:
            terminate()
        train.wait(timeout=180 if interrupted else None)
        emit(run, "finished", accepted=success, returncode=train.returncode)
        return success and train.returncode == 0


def wait_for_l8(args):
    """Let the existing capped L8 process exit, then evaluate its original checkpoint."""
    run = args.l8
    process = Path(f"/proc/{args.l8_pid}/cmdline")

    def alive():
        try:
            command = process.read_bytes().split(b"\0")
        except FileNotFoundError:
            return False
        return any(item.endswith(b"bench_blind.py") for item in command) and any(
            item.endswith(os.fsencode(run.name)) for item in command
        )

    # [教学] L8 已用 1000 轮上限启动；尊重自然结束。若通过，只能用原检查点续跑。
    passed = watch(run, args, alive, lambda: None, 0.2, (1000,))
    while alive():
        time.sleep(5)
    emit(run, "finished_existing", accepted=passed)
    if passed:
        run_training(run, args, "s_him_a1_rough_cmdcur", 1000, start=1000,
                     resume=run / "model_001000.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--train-python", type=Path)
    parser.add_argument("--cpu-python", type=Path)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--l8", type=Path)
    parser.add_argument("--l8-pid", type=int)
    parser.add_argument("--directions", nargs="+", choices=DIRECTIONS, default=DIRECTIONS)
    parser.add_argument("--measure", type=Path)
    args = parser.parse_args()
    if args.measure is not None:
        print(json.dumps(read_checkpoint(args.measure, args.num_envs)))
        return
    if not all((args.out, args.train_python, args.cpu_python)) or bool(args.l8) != bool(args.l8_pid):
        parser.error("--out, --train-python and --cpu-python are required, with both L8 options or neither")
    for name in ("out", "train_python", "cpu_python", "l8"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.l8:
            wait_for_l8(args)
        for direction in args.directions:
            initial_x = 0.4 if direction.startswith(("d4_", "d6_")) else 0.2
            name = direction[:2].upper() + direction[2:]
            run_training(args.out / name, args, "s_him_a1_" + direction, 2000, initial_x=initial_x)


if __name__ == "__main__":
    main()
