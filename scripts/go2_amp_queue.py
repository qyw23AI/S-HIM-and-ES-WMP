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

    for attempt in range(6):
        values = query("--query-gpu=uuid,memory.free,utilization.gpu").split(",")
        processes = query("--query-compute-apps=pid")
        if len(values) == 3 and values[0].strip() == gpu and int(values[1]) >= 16000 and not processes:
            if int(values[2]) <= 10:
                return {"uuid": gpu, "free_mib": int(values[1]), "utilization_percent": int(values[2])}
            # [教学] NVML 的利用率含刚结束的采样窗口。进程表已空且显存已释放时先等窗口刷新。
            if attempt < 5:
                time.sleep(2)
                continue
        break
    raise RuntimeError(f"GPU unavailable or occupied ({gpu}): {values}, compute PIDs {processes!r}")


def backend(root, action, operation, folder, output, *fields):
    """Construct a process command with an isolated converter and per-action inputs."""
    approach = root / "approach-raw"
    references = approach if action.startswith(("U", "D")) and approach.is_dir() else root / "raw"
    command = [sys.executable, str(BACKEND), operation, "--trackerlab", str(root / "trackerlab"),
        "--motion-config", str(references / f"{action}.json"), "--cache", str(folder / "cache"),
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
        self.gpus = args.gpus
        scientific_paths = (self.root / "capability.json", self.root / "parity/comparison.json", self.thresholds,
                            self.root / "raw/references.json", self.root / "trackerlab-sources.sha256")
        suffix = "" if args.release is None else f"-{args.release}"
        inventory = self.root / f"project-sources{suffix}.sha256"
        revision = self.root / f"project-revision{suffix}.txt"
        gate_paths = (*scientific_paths, inventory, revision)
        expansion_path = self.root / "capacity-expansion.json"
        if len(args.gpus) == 4:
            gate_paths = (*gate_paths, expansion_path)
        approach = self.root / "approach-raw"
        self.approach = (approach / "references.json").exists()
        if self.approach:
            gate_paths = (*gate_paths, approach / "references.json", approach / "stair-mujoco-geometry.json")
        bootstrap_review = self.root / "flat-bootstrap-review.json"
        self.bootstrap_allowed = bootstrap_review.is_file()
        if self.bootstrap_allowed:
            gate_paths = (*gate_paths, bootstrap_review)
        identity = {("approach/" + file.name if file.parent == approach else file.name): digest(file)
                    for file in gate_paths}
        if self.bootstrap_allowed:
            approval = load(bootstrap_review)
            if (approval.get("decision") != "approved" or approval.get("method") != "reference_joint_target_initialization" or
                    approval.get("raw_reference_manifest_sha256") != identity["references.json"]):
                raise ValueError("Flat retry approval does not match this reference snapshot")
        for manifest in (scientific_paths[-1], inventory):
            subprocess.run(["sha256sum", "--quiet", "-c", str(manifest)], check=True)
        capability = load(gate_paths[0])
        if (not capability["passed"] or capability["parallel_4096"] != args.gpus[:2] or
                not capability.get("simultaneous_capacity", {}).get("overlap_samples") or
                capability["compile"] != args.compile or not load(gate_paths[1])["passed"] or
                capability["parity_sha256"] != identity["comparison.json"]):
            raise ValueError("Parity or dedicated two-GPU 4096-environment pilot receipt is missing")
        if len(args.gpus) == 4:
            expansion = load(expansion_path)
            if (expansion["initial_gpus"] + expansion["added_gpus"] != args.gpus or
                    expansion["compile"] != args.compile or not expansion["measurements"]["overlap_samples"] or
                    expansion["initial_capacity_sha256"] != identity["capability.json"] or
                    expansion["parity_sha256"] != identity["comparison.json"]):
                raise ValueError("Four-GPU capacity expansion has not passed")
        if self.path.exists():
            self.state = load(self.path)
            if self.state["inputs"] != identity or self.state["compile"] != self.compile:
                previous = self.state["inputs"]
                expand = args.expand and len(args.gpus) == 4 and self.state["worker_gpus"] == args.gpus[:2]
                repair = (args.repair_release and self.state["worker_gpus"] == args.gpus and self.state["paused"] and
                          (len(args.gpus) != 4 or previous.get(expansion_path.name) == identity[expansion_path.name]))
                prepare_stairs = (args.stair_release and self.approach and self.state["worker_gpus"] == args.gpus and
                                  not self.state["paused"] and "approach/references.json" not in previous and
                                  all(row["status"] == "pending" and not row["inflight"] and not row["history"]
                                      for key, row in self.state["actions"].items() if key.startswith(("U", "D"))) and
                                  (len(args.gpus) != 4 or previous.get(expansion_path.name) == identity[expansion_path.name]))
                enable_bootstrap = (args.bootstrap_release and self.bootstrap_allowed and not self.state["paused"] and
                                    self.state["worker_gpus"] == args.gpus and bootstrap_review.name not in previous and
                                    all(previous.get(key) == identity.get(key) for key in previous if
                                        key.startswith("approach/") or key == expansion_path.name))
                if ((not expand and not repair and not prepare_stairs and not enable_bootstrap) or self.state["compile"] != self.compile or
                        any(previous.get(file.name) != identity[file.name] for file in scientific_paths)):
                    raise ValueError("A frozen queue input changed")
                saved_release = {key: self.state[key] for key in ("inputs", "project_revision", "worker_gpus")}
                if repair:
                    saved_release["repair_reason"] = self.state["paused"]
                self.state.setdefault("previous_releases", []).append(saved_release)
                if expand:
                    self.adopt_expansion(args.gpus[2:])
                self.state.update(inputs=identity, worker_gpus=args.gpus, project_revision=revision.read_text().strip())
                self.save()
        else:
            self.state = {"inputs": identity, "compile": self.compile, "paused": None,
                "project_revision": revision.read_text().strip(), "worker_gpus": args.gpus,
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

    def adopt_expansion(self, cards):
        """Bind already-running additional actions without claiming or repeating their training."""
        claims = self.root / "expansion-claims.json"
        if not claims.exists():
            return
        rows = load(claims)
        for (action, event), gpu in zip(rows.items(), cards, strict=True):
            current = self.state["actions"][action]
            if current["status"] != "pending" or current["history"] or event["gpu"] != gpu or not event["external_lease"]:
                raise ValueError("Expansion attempted to replace an existing action")
            current.update(status="training", inflight=event)

    def claim(self, gpu=None):
        with self.lock:
            if self.state["paused"]:
                return None
            actions = self.state["actions"]
            flat_done = all(actions[m.id]["status"] in END_STATES for m in MOTIONS if not m.riser)
            if flat_done and self.approach and not self.state.get("stair_review"):
                review = self.root / "stair-review.json"
                if not review.is_file():
                    if not self.state.get("awaiting_stair_review"):
                        self.state["awaiting_stair_review"] = True
                        self.save()
                    return None
                approval = load(review)
                if (approval.get("approach_sha256") != self.state["inputs"]["approach/references.json"] or
                        approval.get("decision") != "approved" or not approval.get("reviewer")):
                    return None
                self.state["stair_review"] = approval
                self.state.pop("awaiting_stair_review", None)
                self.save()
            if flat_done and not self.state.get("stair_pilot"):
                if "stairs-pilot" in self.active:
                    return None
                self.active.add("stairs-pilot")
                return "stairs-pilot"
            for action in self.state["pending"]:
                if action in self.active or (not flat_done and not action.startswith("F")):
                    continue
                # [教学] 外部卡独占首段，整份优化器断点原子转入后才允许本地接手。
                if actions[action].get("external_first_slice"):
                    checkpoint = self.root / "actions" / action / "external" / "training" / "last.pt"
                    if not checkpoint.is_file():
                        continue
                job = actions[action].get("inflight")
                if gpu and job and job["gpu"] != gpu and job["gpu"] in self.gpus:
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
            if len(result["stair_geometry"]) != (7 if self.approach else 13) or result["nominal_material_range"] != [1., 1.]:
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
                previous_result = current["inflight"].pop("handoff_result", "interrupted_before_receipt")
                current["history"].append({**current["inflight"], "result": previous_result})
            current["inflight"] = event
            current["status"] = {"train": "training", "evaluate": "checking", "collect": "collecting"}[stage]
            self.save()
            return event, stage_path

    def train_retry(self, action, current, reason):
        if current["train_retries"] >= 2:
            current.update(status="skipped", reason=reason)
            return False
        current.update(train_retries=current["train_retries"] + 1, stage="train", streak=0, status="pending")
        if (self.bootstrap_allowed and action.startswith("F") and reason == "budget_without_convergence" and
                not current.get("bootstrap_reference")):
            current.setdefault("previous_initializations", []).append({"method": "cold_start", "iterations": current["iteration"],
                "latest": current["latest"], "latest_sha256": digest(current["latest"]), "best": current["best"],
                "qualification": current["qualified_best"]})
            current.update(iteration=0, latest=None, budget=5000, qualified_best=None, bootstrap_reference=True)
            return True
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
        if inflight and inflight["stage"] != "train":
            prior = directory / inflight["key"]
            if (prior / "evaluation.json").is_file():
                return self.commit_transition(action, current, directory, inflight, prior, 0)
        if inflight and inflight["stage"] == "train":
            prior = directory / inflight["key"]
            if (prior / "training/diverged.json").is_file():
                return self.commit_transition(action, current, directory, inflight, prior, 0)
            if inflight.get("external_lease"):
                with (directory / inflight["key"] / "worker.lock").open("a") as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX)
            with self.lock:
                if self.recover_train(current, directory / inflight["key"], inflight):
                    inflight["handoff_result"] = "checkpoint_recovered_at_worker_handoff"
        event, folder = self.begin(action, gpu)
        stage, seed = event["stage"], event["seed"]
        if stage == "train":
            extra = ["--resume", current["latest"]] if current["latest"] else []
            if current.get("bootstrap_reference"):
                extra.append("--bootstrap-reference")
            command = backend(self.root, action, "train", folder, folder / "training", *extra,
                "--iterations", event["target"], "--seed", seed, "--checkpoint-every", 50,
                "--compile" if self.compile else "--no-compile")
        else:
            picked = current["latest"] if stage == "evaluate" else current["qualified_best"]["path"]
            if stage == "collect" and digest(picked) != current["qualified_best"]["checkpoint_sha256"]:
                raise RuntimeError("Selected checkpoint hash changed before collection")
            filtered = directory / "filtered"
            filtered.mkdir(exist_ok=True)
            extra = ["--filtered", filtered]
            if action.startswith("F"):
                extra.append("--long-flat")
            command = backend(self.root, action, "rollout", folder, folder / "evaluation.json", *extra,
                "--checkpoint", picked, "--threshold-file", self.thresholds, "--seed", seed,
                "--num-envs", 29 if action.startswith("F") else 16)
        code = run_command(command, self.root, gpu, folder / "run.log", lock_fd=self.lease)
        return self.commit_transition(action, current, directory, event, folder, code)

    def commit_transition(self, action, current, directory, event, folder, code):
        """Make review of a durable backend receipt idempotent across a scheduler restart."""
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
            if (folder / "training/diverged.json").is_file():
                # [教学] 失稳断点留作诊断，独立重试禁止从污染的优化器恢复。
                current.setdefault("unstable_runs", []).append(str(folder))
                current.update(iteration=0, latest=None, qualified_best=None, streak=0)
                return "divergence", self.train_retry(action, current, "divergence")
            if self.recover_train(current, folder, event):
                return "checkpoint_saved", False
            return f"training_exit_{code}", self.train_retry(action, current, f"training_exit_{code}")
        evaluation = folder / "evaluation.json"
        if stage == "evaluate" and not evaluation.exists():
            retries = current.get("eval_retries", 0) + 1
            current["eval_retries"] = retries
            if retries > 2:
                current.update(status="skipped", reason=f"evaluation_exit_{code}")
            return f"evaluation_exit_{code}", retries <= 2
        result = load(evaluation) if evaluation.exists() else None
        if result and (result["motion"] != action or result["seed"] != event["seed"] or
                       result["thresholds_sha256"] != digest(self.thresholds)):
            raise RuntimeError("Evaluation receipt identity changed")
        if stage == "evaluate":
            current["eval_retries"] = 0
            if result["checkpoint_sha256"] != digest(current["latest"]):
                raise RuntimeError("Evaluation receipt identity changed")
            entry = {key: result[key] for key in ("iteration", "ranking", "checkpoint_sha256")}
            entry["evaluation"] = str(evaluation)
            entry["path"] = current["latest"]
            if current["best"] is None or entry["ranking"] < current["best"]["ranking"]:
                copy_atomic(Path(current["latest"]), directory / "best.pt")
                current["best"] = entry
            # [教学] 整段漂移仍在报告中保留。独立裁剪片段通过完整物理门槛即可送审。
            if result.get("retained") and result.get("new_qualifying_candidates"):
                candidates = load(directory / "filtered/index.json")["candidates"]
                if not any(c["id"] in result["retained"] and c["checkpoint_sha256"] == entry["checkpoint_sha256"]
                           and c["metrics"]["passed"] and digest(directory / "filtered" / (c["id"] + ".npz")) == c["id"]
                           for c in candidates):
                    raise RuntimeError("No verified clip for this checkpoint")
                copy_atomic(Path(current["latest"]), directory / "best.pt")
                current.update(best=entry, qualified_best=entry, status="auto_pass", final_evaluation=str(evaluation))
                return "ready_for_mujoco_review", False
            if result["passed"] and (current["qualified_best"] is None or entry["ranking"] < current["qualified_best"]["ranking"]):
                current["qualified_best"] = entry
            current["streak"] = current["streak"] + 1 if result["passed"] else 0
            if current["streak"] >= 3 and "new_qualifying_candidates" not in result:
                current.update(stage="collect", status="pending")
            elif current["iteration"] >= current["budget"]:
                return "budget_without_convergence", self.train_retry(action, current, "budget_without_convergence")
            else:
                current.update(stage="train", status="pending")
            return "evaluation_passed" if result["passed"] else "evaluation_failed", False
        if result and result["checkpoint_sha256"] != current["qualified_best"]["checkpoint_sha256"]:
            raise RuntimeError("Collection checkpoint identity changed")
        current["collect_count"] += 1
        if result and result["retained"]:
            current.update(status="auto_pass", final_evaluation=str(evaluation))
            return "ready_for_mujoco_review", False
        if current["collect_count"] >= 4:
            current.update(status="skipped", reason="candidate_budget_exhausted")
            return "candidate_budget_exhausted", False
        if result and not result["passed"]:
            return "collection_tracking_failed", self.train_retry(action, current, "collection_tracking_failed")
        return "collection_incomplete" if result else f"collection_exit_{code}", True

    def worker(self, gpu):
        while True:
            action = self.claim(gpu)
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


def prime_expansion(args):
    """Start the extra flat lanes while the original training children finish their current segment."""
    root = args.root
    if len(args.gpus) != 4:
        raise ValueError("Expansion priming requires the original and added GPU pairs")
    receipt = load(root / "capacity-expansion.json")
    state = load(root / "queue.json")
    if (receipt["initial_gpus"] + receipt["added_gpus"] != args.gpus or receipt["compile"] != args.compile or
            receipt["initial_capacity_sha256"] != digest(root / "capability.json") or
            receipt["parity_sha256"] != digest(root / "parity/comparison.json") or
            not receipt["measurements"]["overlap_samples"] or state["worker_gpus"] != args.gpus[:2]):
        raise ValueError("Expansion capacity or live queue identity does not match")
    destination = root / "expansion-claims.json"
    if destination.exists():
        raise FileExistsError(destination)
    candidates = [action for action in state["pending"] if action.startswith("F") and
                  state["actions"][action]["status"] == "pending" and not state["actions"][action]["history"]][:2]
    if len(candidates) != 2:
        raise ValueError("Two unclaimed flat jobs are needed to overlap the handoff")
    jobs = {}
    leases = {}
    for action, gpu in zip(candidates, args.gpus[2:]):
        event = {"key": f"train-expansion-{uuid4().hex[:8]}", "stage": "train", "gpu": gpu,
            "started_utc": utc_now(), "target": 1000, "external_lease": True,
            "seed": int(action[1:]) * 100000 + (ord(action[0]) - 65) * 1000000 + 1}
        folder = root / "actions" / action / event["key"]
        folder.mkdir(parents=True)
        lease = (folder / "worker.lock").open("a")
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs[action], leases[action] = event, lease
    write_json(destination, jobs)

    def run(action):
        job = jobs[action]
        folder = root / "actions" / action / job["key"]
        with leases[action] as lease:
            command = backend(root, action, "train", folder, folder / "training",
                "--iterations", job["target"], "--seed", job["seed"], "--checkpoint-every", 50,
                "--compile" if args.compile else "--no-compile")
            code = run_command(command, root, job["gpu"], folder / "run.log", lock_fd=lease.fileno())
            write_json(folder / "expansion_train_exit.json", {"returncode": code, "ended_utc": utc_now()})

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("--gpus", nargs="+", required=True, metavar="GPU_UUID")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-paused", action="store_true")
    parser.add_argument("--release", help="Version suffix on the deployed source manifests")
    parser.add_argument("--expand", action="store_true", help="Record one verified extension of an existing two-GPU queue")
    parser.add_argument("--repair-release", action="store_true", help="Change orchestration code for a paused queue without changing scientific inputs")
    parser.add_argument("--stair-release", action="store_true", help="Adopt reviewed-course inputs before any stair action begins")
    parser.add_argument("--bootstrap-release", action="store_true", help="Enable the separately approved flat retry initialization")
    parser.add_argument("--prime-expansion", action="store_true", help="Start extra workers while the old supervisor is quiesced")
    args = parser.parse_args()
    if len(args.gpus) not in (2, 4) or len(set(args.gpus)) != len(args.gpus) or any(
            not gpu.startswith("GPU-") for gpu in args.gpus):
        parser.error("Supply two or four distinct physical GPU UUIDs")
    if args.prime_expansion:
        prime_expansion(args)
        return
    with (args.root / "queue.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue(args, lease.fileno())
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(queue.worker, args.gpus))


if __name__ == "__main__":
    main()
