"""Validate restart, closed-loop measurement and single/dual 4096-environment capacity.

--- [教学导读] ---
用少量迭代先验证基础设施。未收敛的试跑数据只用来检查物理记录与拒收逻辑。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import time

from go2_amp_queue import backend, load, run_command

from graduation.experiments.go2_amp_quality import DEFAULT_THRESHOLDS
from graduation.experiments.go2_amp_references import digest, write_json


def test_run(root, output, gpu, action, lease, *, count, iterations, resume=None, compile_model=False):
    folder = output / f"{action}-{iterations}-{count}-{gpu[4:12]}"
    folder.mkdir()
    training = folder / "training"
    extra = ["--resume", resume] if resume else []
    command = backend(root, action, "train", folder, training, *extra, "--num-envs", count,
        "--iterations", iterations, "--wm-only-iters", 1, "--checkpoint-every", 1, "--seed", 20261213,
        "--compile" if compile_model else "--no-compile")
    if run_command(command, root, gpu, folder / "train.log", lock_fd=lease) or not (training / "run_summary.json").is_file():
        raise RuntimeError(f"Pilot did not complete: {folder / 'train.log'}")
    summary = load(training / "run_summary.json")
    if summary["completed_iterations"] != iterations or summary["start_iteration"] != (2 if resume else 0):
        raise RuntimeError("TrackerLab checkpoint restart did not retain the expected iteration")
    contract = load(training / "simulator_contract.json")
    if not (.9 - 1e-6 <= min(contract["friction_interval"]) <= max(contract["friction_interval"]) <= 1.1 + 1e-6
            and min(contract["friction_interval"]) < 1 < max(contract["friction_interval"])):
        raise RuntimeError("Training friction does not bracket the nominal value")
    return Path(summary["checkpoint"]), summary


def test_collection(root, output, gpu, action, checkpoint, threshold, lease):
    folder = output / f"{action}-nominal"
    folder.mkdir()
    filtered = folder / "filtered"
    filtered.mkdir()
    report = folder / "evaluation.json"
    command = backend(root, action, "rollout", folder, report, "--checkpoint", checkpoint,
                      "--threshold-file", threshold, "--seed", 928117, "--num-envs", 8, "--filtered", filtered)
    if run_command(command, root, gpu, folder / "rollout.log", lock_fd=lease) or not report.exists():
        raise RuntimeError(f"Nominal rollout failed: {folder / 'rollout.log'}")
    result = load(report)
    if len(result["trials"]) != 8 or result["checkpoint_sha256"] != digest(checkpoint):
        raise RuntimeError("Pilot rollout did not retain independent evidence")
    return report


def confirm_overlap(root, output, gpus, lease, compile_model, *, alongside=(), actions=("F01", "F02")):
    """Measure simultaneous GPU activity while every newly allocated worker trains."""
    hardware = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(test_run, root, output, gpu, motion, lease, count=4096,
                                   iterations=30, compile_model=compile_model)
                   for gpu, motion in zip(gpus, actions)]
        while not all(future.done() for future in futures):
            output_csv = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu",
                                                  "--format=csv,noheader,nounits"], text=True)
            probes = {}
            for line in output_csv.splitlines():
                gpu, memory, load_pct = (part.strip() for part in line.split(","))
                if gpu in (*gpus, *alongside):
                    probes[gpu] = {"used_mib": int(memory), "utilization_percent": int(load_pct)}
            hardware.append({"unix_time": time.time(), "gpus": probes})
            time.sleep(1.)
        summaries = [f.result()[1] for f in futures]
    write_json(output / "hardware.json", hardware)
    overlap = sum(all(state["gpus"].get(gpu, {}).get("used_mib", 0) >= 6000 and
                      state["gpus"][gpu]["utilization_percent"] >= 10 for gpu in (*gpus, *alongside)) for state in hardware)
    if overlap < 3:
        raise RuntimeError(f"Simultaneous active 4096 workers were not verified: {output}")
    return {"overlap_samples": overlap, "sample_seconds": 1., "hardware_sha256": digest(output / "hardware.json"),
            "dual_4096": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("--gpus", nargs=2, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--confirm-overlap", action="store_true")
    parser.add_argument("--alongside", nargs=2, metavar="ACTIVE_GPU_UUID",
                        help="Validate two additional cards while the first two remain in production")
    args = parser.parse_args()
    root, gpus = args.root, args.gpus
    if len(set(gpus)) != 2:
        parser.error("Supply two different GPUs")
    parity = root / "parity/comparison.json"
    if not load(parity)["passed"]:
        raise SystemExit("Physical parity has not passed")
    if args.alongside and len(set(gpus + args.alongside)) != 4:
        parser.error("Capacity expansion requires four distinct GPUs")
    lease_name = "expansion-pilot.lock" if args.alongside else "queue.lock"
    with (root / lease_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lease = lock.fileno()
        folder = root / f"pilot-{args.trial:02d}"
        folder.mkdir()
        if args.alongside:
            baseline = load(root / "capability.json")
            if baseline["parallel_4096"] != args.alongside or not baseline["simultaneous_capacity"]["overlap_samples"]:
                raise ValueError("The existing GPU pair must match the previous capacity receipt")
            measurement = confirm_overlap(root, folder, gpus, lease, args.compile,
                                          alongside=args.alongside, actions=("F03", "F04"))
            write_json(root / "capacity-expansion.json", {"added_gpus": gpus, "initial_gpus": args.alongside,
                "compile": args.compile, "parity_sha256": digest(parity), "measurements": measurement,
                "initial_capacity_sha256": digest(root / "capability.json")})
            return
        if args.confirm_overlap:
            path = root / "capability.json"
            receipt = load(path)
            if receipt["parallel_4096"] != gpus or receipt["compile"] != args.compile or receipt["parity_sha256"] != digest(parity):
                raise ValueError("Confirm overlap with the same GPU pair, compile mode, and parity receipt")
            write_json(path, {**receipt, "simultaneous_capacity": confirm_overlap(root, folder, gpus, lease, args.compile)})
            return
        trial_thresholds = folder / "thresholds.json"
        write_json(trial_thresholds, {"thresholds": DEFAULT_THRESHOLDS, "stage": "pilot"})
        start, _ = test_run(root, folder, gpus[0], "F01", lease, count=32, iterations=2)
        resumed, resume_summary = test_run(root, folder, gpus[0], "F01", lease, count=32, iterations=4, resume=start)
        measured = test_collection(root, folder, gpus[0], "F01", resumed, trial_thresholds, lease)
        _, single = test_run(root, folder, gpus[0], "F01", lease, count=4096, iterations=2, compile_model=args.compile)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(test_run, root, folder, gpu, motion, lease, count=4096,
                                       iterations=3, compile_model=args.compile)
                       for gpu, motion in zip(gpus, ("F01", "F02"))]
            parallel = [f.result()[1] for f in futures]
        write_json(root / "thresholds.json", {"thresholds": DEFAULT_THRESHOLDS,
            "seeded_measurement_sha256": digest(measured), "pilot_evaluation": str(measured),
            "basis": "Physical screening limits from the protocol, exercised in a nominal pilot. "
                     "Four iterations validate measurement and rejection; trained gait quality remains to be measured.",
            "target_effective_friction": [.95, 1.05], "robot_material_friction": [.9, 1.1],
            "combine_mode": "average"})
        write_json(root / "capability.json", {"passed": True, "parallel_4096": gpus, "compile": args.compile,
            "parity_sha256": digest(parity), "pilot_folder": str(folder), "resumed": resume_summary,
            "single_4096": single, "dual_4096": parallel, "nominal_rollout_sha256": digest(measured)})


if __name__ == "__main__":
    main()
