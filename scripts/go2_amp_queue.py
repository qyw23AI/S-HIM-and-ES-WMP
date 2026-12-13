"""Coordinate two single-GPU TrackerLab workers through the flat and stair phases.

--- [教学导读] ---
队列只在当前阶段领取动作。每张卡先完成当前动作的一轮训练、评测或采集，再领取队首。
动作失败移到队尾，共用动力学或 GPU 资源异常则暂停整个队列。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from uuid import uuid4

from graduation.experiments.go2_amp_references import MOTIONS, digest, write_json


BACKEND = Path(__file__).with_name("go2_amp_backend.py")
END_STATES = {"auto_pass", "skipped"}


def load(path):
    return json.loads(Path(path).read_text())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def gpu_ready(gpu):
    """Allocate only an idle device with capacity proven adequate by the pilot."""
    def query(kind):
        return subprocess.check_output(["nvidia-smi", "-i", gpu, kind, "--format=csv,noheader,nounits"],
                                       text=True).strip()

    values = query("--query-gpu=uuid,memory.free,utilization.gpu").split(",")
    processes = query("--query-compute-apps=pid")
    if len(values) != 3 or values[0].strip() != gpu or int(values[1]) < 16000 or int(values[2]) > 10 or processes:
        raise RuntimeError(f"GPU unavailable or occupied ({gpu}): {values}, compute PIDs {processes!r}")
    return {"uuid": gpu, "free_mib": int(values[1]), "utilization_percent": int(values[2])}


def backend(root, action, operation, folder, output, *fields):
    """Construct a process command with an isolated converter and per-action inputs."""
    command = [sys.executable, str(BACKEND), operation, "--trackerlab", str(root / "trackerlab"),
        "--motion-config", str(root / "raw" / f"{action}.json"), "--cache", str(folder / "cache"),
        "--output", str(output), "--parity", str(root / "parity" / "comparison.json")]
    return [*command, *map(str, fields)]


def run_command(command, root, gpu, log, *, lock_fd):
    """Keep the queue lease during the child and never reclaim an occupied GPU."""
    hardware = gpu_ready(gpu)
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1",
                       XDG_CACHE_HOME=str(root / "xdg-cache" / gpu),
                       TORCHINDUCTOR_CACHE_DIR=str(root / "xdg-cache" / gpu / "torchinductor"))
    with log.open("x") as stream:
        stream.write(json.dumps({"gpu": hardware, "command": command, "time": utc_now()}) + "\n")
        stream.flush()
        result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                               pass_fds=(lock_fd,), timeout=6 * 3600, check=False)
    with log.open(errors="replace") as stream:
        shared_failures = ("Common dynamics mismatch", "Reference snapshot changed",
                           "Checkpoint dynamics or single-motion reference identity changed", "CUDA out of memory")
        if any(any(fragment in line for fragment in shared_failures) for line in stream):
            raise RuntimeError(f"Shared runtime gate failed: {log}")
    return result.returncode


def copy_atomic(source, target):
    staging = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    shutil.copyfile(source, staging)
    staging.replace(target)


class Queue:
    """Persist action states, checkpoint identities and retry counts on a local filesystem."""

    def __init__(self, args, lease):
        self.root, self.lease = args.root, lease
        self.path = self.root / "queue.json"
        self.active = set()
        self.lock = threading.Lock()
        self.thresholds = self.root / "thresholds.json"
        self.compile = args.compile
        gate_paths = (self.root / "capability.json", self.root / "parity/comparison.json", self.thresholds,
                      self.root / "raw/references.json", self.root / "trackerlab-sources.sha256",
                      self.root / "project-sources.sha256", self.root / "project-revision.txt")
        identity = {file.name: digest(file) for file in gate_paths}
        for inventory in gate_paths[4:6]:
            subprocess.run(["sha256sum", "--quiet", "-c", str(inventory)], check=True)
        capability = load(gate_paths[0])
        if (not capability["passed"] or capability["parallel_4096"] != args.gpus or
                not capability.get("simultaneous_capacity", {}).get("overlap_samples") or
                capability["compile"] != args.compile or not load(gate_paths[1])["passed"] or
                capability["parity_sha256"] != identity["comparison.json"]):
            raise ValueError("Parity or dedicated two-GPU 4096-environment pilot receipt is missing")
        if self.path.exists():
            self.state = load(self.path)
            if self.state["inputs"] != identity or self.state["compile"] != self.compile:
                raise ValueError("A frozen queue input changed")
        else:
            self.state = {"inputs": identity, "compile": self.compile, "paused": None,
                "project_revision": gate_paths[-1].read_text().strip(), "worker_gpus": args.gpus,
                "pending": [m.id for m in MOTIONS], "actions": {m.id: {"status": "pending", "stage": "train",
                    "iteration": 0, "latest": None, "best": None, "qualified_best": None, "streak": 0,
                    "budget": 5000 if not m.riser else 10000, "train_retries": 0, "collect_count": 0,
                    "inflight": None, "history": []} for m in MOTIONS}}
            self.save()
        if args.resume_paused:
            self.state["paused"] = None
            self.save()

    def save(self):
        self.state["updated_utc"] = utc_now()
        write_json(self.path, self.state)

    def claim(self):
        with self.lock:
            if self.state["paused"]:
                return None
            actions = self.state["actions"]
            flat_done = all(actions[m.id]["status"] in END_STATES for m in MOTIONS if not m.riser)
            if flat_done and not self.state.get("stair_pilot"):
                if "stairs-pilot" in self.active:
                    return None
                self.active.add("stairs-pilot")
                return "stairs-pilot"
            for action in self.state["pending"]:
                if action in self.active or (not flat_done and not action.startswith("F")):
                    continue
                self.active.add(action)
                return action
        return None

    def stair_pilot(self, gpu):
        from go2_amp_pilot import test_collection, test_run

        folder = self.root / f"stairs-pilot-{uuid4().hex[:8]}"
        folder.mkdir()
        records = {}
        for action in ("U01", "D01", "U03"):
            model, _ = test_run(self.root, folder, gpu, action, self.lease, count=32, iterations=2)
            report = test_collection(self.root, folder, gpu, action, model, self.thresholds, self.lease)
            result = load(report)
            if len(result["stair_geometry"]) != 13 or result["nominal_material_range"] != [1., 1.]:
                raise RuntimeError(f"Stair pilot did not record measured geometry and nominal friction: {action}")
            records[action] = {"report": str(report), "sha256": digest(report)}
        receipt = folder / "calibration.json"
        write_json(receipt, {"trials": records, "threshold_sha256": digest(self.thresholds),
            "scope": "Nominal geometry, contact scoring and rejection tested with short policies for both directions and 14 cm."})
        with self.lock:
            self.state["stair_pilot"] = {"path": str(receipt), "sha256": digest(receipt)}
            self.save()

    def folder(self, action):
        folder = self.root / "actions" / action
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def begin(self, action, gpu):
        with self.lock:
            current = self.state["actions"][action]
            stage = current["stage"]
            milestone = max(1000 if action.startswith("F") else 2000, (current["iteration"] // 250 + 1) * 250)
            milestone = min(milestone, current["budget"])
            key = f"{stage}-{len(current['history']):04d}-{uuid4().hex[:8]}"
            stage_path = self.folder(action) / key
            stage_path.mkdir()
            event = {"key": key, "stage": stage, "gpu": gpu, "started_utc": utc_now(), "target": milestone,
                     "seed": int(action[1:]) * 100000 + (ord(action[0]) - 65) * 1000000 + len(current["history"]) + 1}
            if current["inflight"]:
                current["history"].append({**current["inflight"], "result": "interrupted_before_receipt"})
            current["inflight"] = event
            current["status"] = {"train": "training", "evaluate": "checking", "collect": "collecting"}[stage]
            self.save()
            return event, stage_path

    def train_retry(self, current, reason):
        if current["train_retries"] >= 2:
            current.update(status="skipped", reason=reason)
            return False
        current.update(train_retries=current["train_retries"] + 1, stage="train", streak=0, status="pending")
        if current["iteration"] >= current["budget"]:
            current["budget"] += 1000 if current["budget"] < 10000 else 2000
        return True

    def recover_train(self, current, directory, event):
        last = directory / "training/last.pt"
        if last.is_file():
            import torch

            ck = torch.load(last, map_location="cpu", weights_only=False)
            if {"iteration", "opt_pi", "opt_wm", "opt_v"} <= ck.keys() and ck["iteration"] > current["iteration"]:
                current.update(iteration=ck["iteration"], latest=str(last))
                if ck["iteration"] == event["target"]:
                    current.update(stage="evaluate", status="pending")
                    return True
        return False

    def process(self, action, gpu):
        current = self.state["actions"][action]
        directory = self.folder(action)
        inflight = current["inflight"]
        if inflight and inflight["stage"] == "train":
            with self.lock:
                self.recover_train(current, directory / inflight["key"], inflight)
        event, folder = self.begin(action, gpu)
        stage, seed = event["stage"], event["seed"]
        if stage == "train":
            extra = ["--resume", current["latest"]] if current["latest"] else []
            command = backend(self.root, action, "train", folder, folder / "training", *extra,
                "--iterations", event["target"], "--seed", seed, "--checkpoint-every", 50,
                "--compile" if self.compile else "--no-compile")
        else:
            picked = current["latest"] if stage == "evaluate" else current["qualified_best"]["path"]
            if stage == "collect" and digest(picked) != current["qualified_best"]["checkpoint_sha256"]:
                raise RuntimeError("Selected checkpoint hash changed before collection")
            filtered = directory / "filtered"
            filtered.mkdir(exist_ok=True)
            extra = ["--filtered", filtered] if stage == "collect" else []
            command = backend(self.root, action, "rollout", folder, folder / "evaluation.json", *extra,
                "--checkpoint", picked, "--threshold-file", self.thresholds, "--seed", seed,
                "--num-envs", 16 if stage == "collect" else 12)
        code = run_command(command, self.root, gpu, folder / "run.log", lock_fd=self.lease)
        with self.lock:
            outcome, requeue = self.transition(action, current, directory, event, folder, code)
            current["history"].append({**event, "result": outcome, "ended_utc": utc_now()})
            current["inflight"] = None
            if current["status"] in END_STATES or requeue:
                self.state["pending"].remove(action)
                if requeue:
                    self.state["pending"].append(action)
            self.save()
        return requeue

    def transition(self, action, current, directory, event, folder, code):
        stage = event["stage"]
        if stage == "train":
            if self.recover_train(current, folder, event):
                return "checkpoint_saved", False
            return f"training_exit_{code}", self.train_retry(current, f"training_exit_{code}")
        evaluation = folder / "evaluation.json"
        if stage == "evaluate" and not evaluation.exists():
            retries = current.get("eval_retries", 0) + 1
            current["eval_retries"] = retries
            if retries > 2:
                current.update(status="skipped", reason=f"evaluation_exit_{code}")
            return f"evaluation_exit_{code}", retries <= 2
        result = load(evaluation) if evaluation.exists() else None
        if stage == "evaluate":
            current["eval_retries"] = 0
            if (result["checkpoint_sha256"] != digest(current["latest"]) or
                    result["thresholds_sha256"] != digest(self.thresholds)):
                raise RuntimeError("Evaluation receipt identity changed")
            entry = {key: result[key] for key in ("iteration", "ranking", "checkpoint_sha256")}
            entry["evaluation"] = str(evaluation)
            entry["path"] = current["latest"]
            if current["best"] is None or entry["ranking"] < current["best"]["ranking"]:
                copy_atomic(Path(current["latest"]), directory / "best.pt")
                current["best"] = entry
            if result["passed"] and (current["qualified_best"] is None or entry["ranking"] < current["qualified_best"]["ranking"]):
                current["qualified_best"] = entry
            current["streak"] = current["streak"] + 1 if result["passed"] else 0
            if current["streak"] >= 3:
                current.update(stage="collect", status="pending")
            elif current["iteration"] >= current["budget"]:
                return "budget_without_convergence", self.train_retry(current, "budget_without_convergence")
            else:
                current.update(stage="train", status="pending")
            return "evaluation_passed" if result["passed"] else "evaluation_failed", False
        current["collect_count"] += 1
        if result and len(result["retained"]) >= 3:
            current.update(status="auto_pass", final_evaluation=str(evaluation))
            return "ready_for_mujoco_review", False
        if current["collect_count"] >= 4:
            current.update(status="skipped", reason="candidate_budget_exhausted")
            return "candidate_budget_exhausted", False
        if result and not result["passed"]:
            return "collection_tracking_failed", self.train_retry(current, "collection_tracking_failed")
        return "collection_incomplete" if result else f"collection_exit_{code}", True

    def worker(self, gpu):
        while True:
            action = self.claim()
            if action is None:
                with self.lock:
                    if self.state["paused"] or not self.state["pending"]:
                        return
                time.sleep(2)
                continue
            try:
                if action == "stairs-pilot":
                    self.stair_pilot(gpu)
                else:
                    while self.state["actions"][action]["status"] not in END_STATES and not self.state["paused"]:
                        if self.process(action, gpu):
                            break
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                with self.lock:
                    self.state["paused"] = {"action": action, "gpu": gpu, "message": str(exc), "time": utc_now()}
                    self.save()
                raise
            finally:
                with self.lock:
                    self.active.remove(action)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("--gpus", nargs=2, required=True, metavar="GPU_UUID")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-paused", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != 2 or any(not gpu.startswith("GPU-") for gpu in args.gpus):
        parser.error("Supply two distinct physical GPU UUIDs")
    with (args.root / "queue.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue(args, lease.fileno())
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(queue.worker, args.gpus))


if __name__ == "__main__":
    main()
