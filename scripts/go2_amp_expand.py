"""Extend a live two-GPU collection while its existing trainer children finish their slice.

--- [教学导读] ---
只冻结负责发任务的旧调度进程，两路仿真子进程继续训练到原定断点。新增的两路马上开训。
旧子进程退出后，四卡调度器接管原断点和新增动作的租约。
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from go2_amp_queue import load

from graduation.experiments.go2_amp_references import digest, write_json


def processes():
    return {int(pid): (int(parent), state) for pid, parent, state in
            (line.split() for line in subprocess.check_output(["ps", "-eo", "pid=,ppid=,stat="], text=True).splitlines())}


def old_controller(root, checkout, active):
    """Resolve the one scheduler and the exact children belonging to this experiment."""
    parents = []
    table = processes()
    for pid in table:
        proc = Path(f"/proc/{pid}")
        try:
            command = (proc / "cmdline").read_bytes().split(b"\0")
            cwd = (proc / "cwd").resolve(strict=True)
        except OSError:
            continue
        if (cwd == checkout and len(command) > 3 and command[1].endswith(b"/go2_amp_queue.py") and
                command[2] == os.fsencode(root) and all(os.fsencode(gpu) in command for gpu in active)):
            parents.append(pid)
    if len(parents) != 1:
        raise RuntimeError(f"Expected exactly one old queue controller; found {parents}")
    return parents[0]


def expand(root, gpus, previous, release):
    """Transfer the orchestration lease while preserving each active training process."""
    capability = root / "capacity-expansion.json"
    while not capability.is_file():
        exit_path = root / "expansion-pilot.exit"
        if exit_path.is_file() and exit_path.read_text().strip() != "0":
            raise RuntimeError("Additional GPU pilot failed; existing two lanes continue")
        time.sleep(5)
    info = load(capability)
    if (info["initial_gpus"] + info["added_gpus"] != gpus or not info["measurements"]["overlap_samples"] or
            info["parity_sha256"] != digest(root / "parity/comparison.json")):
        raise ValueError("Expansion receipt does not match the live run")
    queue = root / "queue.json"
    script = Path(__file__).with_name("go2_amp_queue.py")
    parent = old_controller(root, previous, gpus[:2])
    claims = root / "expansion-claims.json"
    if claims.exists():
        raise FileExistsError(claims)
    os.kill(parent, signal.SIGSTOP)
    replaced = False
    try:
        frozen = load(queue)
        if frozen["worker_gpus"] != gpus[:2] or frozen["paused"]:
            raise ValueError("The existing queue is not eligible for in-flight expansion")
        expected = {action: job for action, state in frozen["actions"].items()
                    if (job := state.get("inflight")) and job["stage"] == "train" and job["gpu"] in gpus[:2]}
        child_pids = {}
        for pid, (ppid, state) in processes().items():
            if ppid != parent or state.startswith("Z"):
                continue
            try:
                command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                continue
            for action, job in expected.items():
                if os.fsencode(root / "actions" / action / job["key"] / "training") in command:
                    child_pids[action] = pid
        if set(child_pids) != set(expected) or len(child_pids) != 2:
            raise RuntimeError("Wait for both original workers to enter a training slice before extending")
        shutil.copyfile(queue, root / "queue-before-expansion.json")
        write_json(root / "expansion-handoff.json", {"quiesced_controller": parent, "uninterrupted_trainers": child_pids,
            "targets": {action: job["target"] for action, job in expected.items()}, "priority": gpus,
            "created_utc": datetime.now(timezone.utc).isoformat()})
        command = [sys.executable, str(script), str(root), "--release", release, "--gpus", *gpus]
        extra = [] if info["compile"] else ["--no-compile"]
        with (root / "expansion-priming.log").open("x") as stream:
            prime = subprocess.Popen([*command, *extra, "--prime-expansion"], stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        while not claims.exists():
            if prime.poll() is not None:
                raise RuntimeError("Additional production workers could not start")
            time.sleep(1.)
        print("Extra action claims committed", load(claims), flush=True)
        while True:
            table = processes()
            if not any(pid in table and not table[pid][1].startswith("Z") for pid in child_pids.values()):
                break
            time.sleep(5.)
        if old_controller(root, previous, gpus[:2]) != parent:
            raise RuntimeError("The old controller process changed during the handoff")
        os.kill(parent, signal.SIGTERM)
        os.kill(parent, signal.SIGCONT)
        replaced = True
        for _ in range(12):
            if parent not in processes():
                break
            time.sleep(1.)
        print("Original training slices exited naturally; starting four-lane scheduler", flush=True)
        subprocess.run([*command, *extra, "--expand"], check=True)
        subprocess.run([sys.executable, str(script.with_name("go2_amp_review.py")), str(root), "render-ready"],
                       env={**os.environ, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": gpus[0]}, check=True)
    finally:
        if not replaced and not claims.exists():
            os.kill(parent, signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("--previous", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--release", required=True)
    parser.add_argument("--gpus", nargs=4, required=True)
    args = parser.parse_args()
    if len(set(args.gpus)) != 4:
        parser.error("Supply four distinct GPU UUIDs")
    expand(args.root, args.gpus, args.previous, args.release)


if __name__ == "__main__":
    main()
