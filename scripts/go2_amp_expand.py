"""Extend a live two-GPU collection while its existing trainer children finish their slice.

--- [教学导读] ---
只冻结负责发任务的旧调度进程，两路仿真子进程继续训练到原定断点。新增的两路马上开训。
旧子进程退出后，四卡调度器接管原断点和新增动作的租约。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from go2_amp_queue import backend, gpu_ready, load, run_command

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


def update_stair_course(root, gpus, previous, release, *, flat_bootstrap=False):
    """Change the unstarted stair phase after the currently running flat slices exit."""
    receipts = root / "approach-raw"
    manifest = load(receipts / "references.json")
    audit = load(receipts / "stair-mujoco-geometry.json")
    if (len(manifest["motions"]) != 5 or set(manifest["motions"]) != set(audit["motions"]) or
            any(audit["motions"][key]["csv_sha256"] != row["csv_sha256"] for key, row in manifest["motions"].items())):
        raise ValueError("Revised stair geometry does not match the five source references")
    if flat_bootstrap:
        review = load(root / "flat-bootstrap-review.json")
        if (review.get("decision") != "approved" or review.get("method") != "reference_joint_target_initialization" or
                review.get("raw_reference_manifest_sha256") != digest(root / "raw" / "references.json")):
            raise ValueError("The flat retry initialization was not approved for this reference manifest")
    parent = old_controller(root, previous, gpus)
    queue = root / "queue.json"
    os.kill(parent, signal.SIGSTOP)
    replaced = False
    try:
        state = load(queue)
        if (state["paused"] or state["worker_gpus"] != gpus or any(
                row["status"] != "pending" or row["history"] or row["inflight"]
                for key, row in state["actions"].items() if key.startswith(("U", "D")))):
            raise ValueError("The running queue has already entered stairs or is paused")
        workers = []
        for pid, (ppid, status) in processes().items():
            if ppid != parent or status.startswith("Z"):
                continue
            try:
                command = Path(f"/proc/{pid}/cmdline").read_bytes()
            except FileNotFoundError:
                continue
            if b"go2_amp_backend.py" in command and os.fsencode(root / "actions") in command:
                workers.append(pid)
        shutil.copyfile(queue, root / f"queue-before-{release}.json")
        write_json(root / f"course-handoff-{release}.json", {"old_controller_pid": parent,
            "finishing_backend_pids": workers, "approach_sha256": digest(receipts / "references.json"),
            "created_utc": datetime.now(timezone.utc).isoformat()})
        while True:
            table = processes()
            if not any(pid in table and not table[pid][1].startswith("Z") for pid in workers):
                break
            time.sleep(5.)
        layout = root / f"course-layout-{release}"
        layout.mkdir()
        with (layout / "layout.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def check(case):
                action, gpu = case
                folder = layout / action
                folder.mkdir()
                result = folder / "layout.json"
                for prior in sorted(root.glob(f"course-layout-*/{action}/layout.json")):
                    identity = manifest["motions"][action]["csv_sha256"]
                    if load(prior).get("reference_sha256") == identity:
                        shutil.copyfile(prior, result)
                        print(f"Reused matching scene-only receipt: {prior}", flush=True)
                        return
                deadline = time.monotonic() + 45
                while True:
                    try:
                        gpu_ready(gpu)
                        break
                    except RuntimeError:
                        compute = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                                           "--format=csv,noheader,nounits"], text=True).split()
                        # [教学] 系统进程结束和驱动清空 CUDA 上下文之间可能有短暂间隔。
                        if time.monotonic() >= deadline or set(compute) - {str(pid) for pid in workers}:
                            raise
                        time.sleep(3.)
                command = backend(root, action, "probe-course", folder, result, "--num-envs", 2)
                if run_command(command, root, gpu, folder / "run.log", lock_fd=lease.fileno()) or not result.is_file():
                    raise RuntimeError(f"PhysX scene-only check failed: {folder}")

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(check, zip(("U03", "D02"), gpus[:2])))
        if old_controller(root, previous, gpus) != parent:
            raise RuntimeError("The queue controller changed during the stair-course handoff")
        os.kill(parent, signal.SIGTERM)
        os.kill(parent, signal.SIGCONT)
        replaced = True
        with (root / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        script = Path(__file__).with_name("go2_amp_queue.py")
        switches = [] if state["compile"] else ["--no-compile"]
        release_kind = "--bootstrap-release" if flat_bootstrap else "--stair-release"
        print("Previous flat slices exited naturally; starting the revised queue", flush=True)
        subprocess.run([sys.executable, str(script), str(root), "--release", release, release_kind,
                        *switches, "--gpus", *gpus], check=True)
        subprocess.run([sys.executable, str(script.with_name("go2_amp_review.py")), str(root), "render-ready"],
                       env={**os.environ, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": gpus[0]}, check=True)
    finally:
        if not replaced:
            os.kill(parent, signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("--previous", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--release", required=True)
    parser.add_argument("--gpus", nargs=4, required=True)
    parser.add_argument("--update-stair-course", action="store_true")
    parser.add_argument("--enable-flat-bootstrap", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != 4:
        parser.error("Supply four distinct GPU UUIDs")
    if args.update_stair_course or args.enable_flat_bootstrap:
        update_stair_course(args.root, args.gpus, args.previous, args.release, flat_bootstrap=args.enable_flat_bootstrap)
    else:
        expand(args.root, args.gpus, args.previous, args.release)


if __name__ == "__main__":
    main()
