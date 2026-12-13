"""Resolve registered AMP defaults and recover evidence from saved runs.

--- [教学导读] ---
配置表回答“重新启动会用什么”，实跑记录回答“当时选择了什么”。
历史配置可能漂移，禁止用当前默认值补齐缺失的来源。
"""
import gzip
import pickle
import json
import shlex
import sys
from pathlib import Path

from amp_catalog import ROOT, REPOS, write

sys.path[:0] = [str(p) for p in REPOS.values()] + [str(REPOS[r] / "isaaclab_migration") for r in ("MyHIMLoco","WMP")]


def tasks():
    """Use each local registry and loader without launching a simulator.

    --- [教学导读] ---
    按各自入口的优先级解析文件，保留留出集边界，避免把目录中的候选片段混入默认池。
    """
    from graduation.legacy.config import TASKS, load_config
    from graduation.rl.amp import AmpMotionDataset, resolve_amp_motion_files, AMP_MOTION_PRESETS
    from himloco_lab.config import TASKS as him
    from legacy import list_tasks, load_task_config
    from amp_supermimic import legacy as tracker
    from amp_supermimic.isaaclab_migration.references import audit_manifest, prepare_pool
    from graduation.rl.amp_manifest import file_clips

    rows, distributions = [], []
    for task in TASKS:
        if task.startswith("es_wmp"):
            rows.append(("ES-WMP", task, "a1", "off", "student/teacher PPO", "scripts/bench_parkour.py"))
            continue
        cfg, tr = load_config(task)
        opt = tr.get("amp", {})
        pool = opt.get("motion_set") if opt.get("enabled") else "off"
        rows.append(("S-HIM", task, cfg.asset.name, pool, "task default", "scripts/bench_blind.py"))
    for pool in AMP_MOTION_PRESETS:
        paths, order = resolve_amp_motion_files(pool)
        data = AmpMotionDataset(paths, leg_order=order, preload_transitions=0)
        for c, prob in zip(data.clips, data.weights):
            distributions.append(("S-HIM", pool, c["name"], c["frames"], prob, c["sha256"]))
    from graduation.paths import FULLY_SNN_AMP
    author = file_clips(sorted((FULLY_SNN_AMP / "datasets/mocap_motions").glob("*.txt")))
    for c in author:
        distributions.append(("main", "a1_author", c["name"], c["frames"],
                              c["weight"]/sum(i["weight"] for i in author), c["sha256"]))
    for task in him:
        robot = task.split("_crouch")[0].split("_bridge")[0].split("_task_gait")[0]
        rows.append(("MyHIMLoco", task, robot, "off", "stage 3-4" if task.endswith("task_gait") else "stage 1-4", "isaaclab_migration/scripts/train.py"))
    for task in list_tasks():
        env, tr = load_task_config(task)
        paths = tr.runner.amp_motion_files or env.env.amp_motion_files
        robot = task.removesuffix("_amp")
        for tag in (["", " --walk_turn_amp_only"] if robot == "gogowblwbl" else [""]):
            selected = [p for p in paths if not tag or Path(p).name in
                        ("trot1.txt", "trot2.txt", "turn_left.txt", "turn_right.txt")]
            clips = file_clips(selected)
            rows.append(("WMP", task+tag, robot, task+tag, len(clips), "isaaclab_migration/scripts/train.py"))
            for c in clips:
                distributions.append(("WMP", task+tag, str(Path(c["source"]).relative_to(REPOS["WMP"])),
                                      c["frames"], c["weight"]/sum(i["weight"] for i in clips), c["sha256"]))
    for task in tracker.list_tasks():
        env, _ = tracker.load_task_config(task)
        cfg = env.amp
        path = tracker.resolve_repo_path(cfg.motion_config)
        if path is None:
            base = tracker.resolve_repo_path(cfg.motion_root)
            first = base / cfg.clips[0] / "train.json"
            joints = tuple(json.loads(first.read_text())["joint_names"])
            data = prepare_pool(base, cfg.clips, cfg.heldout, joints, cfg.amp_history)["train"]
            pool = "split:" + task
        else:
            joints = tuple(json.loads(path.read_text())["joint_names"])
            data = audit_manifest(path, joints, cfg.amp_history)
            pool = str(path.relative_to(tracker.ROOT))
        asset = getattr(env.robot, "urdf", None) or getattr(env.robot, "mjcf", "")
        rows.append(("supermimic", task, env.robot.name, pool, len(data), asset))
        for item, info in data.items():
            distributions.append(("supermimic", pool, str(Path(item).relative_to(tracker.ROOT)),
                                  info["frames"], "valid_windows", info["sha256"]))
    for directory in sorted(REPOS["robocon2027_sim_control"].glob("deploy_cpp/skills/**/*.amp_clips")):
        clips = [p for p in directory.iterdir() if p.suffix in (".csv", ".txt", ".npz", ".npy")]
        rows.append(("robocon2027_sim_control", directory.stem, directory.parent.name, "replay",
                     len(clips), str(directory.relative_to(REPOS["robocon2027_sim_control"]))))
    rows.append(("WMP", "a1_amp (Gym)", "a1", "a1_amp", 4, "legged_gym/scripts/train.py"))
    rows.extend([("main", "bench_fully_snn_amp", "a1", "a1_author", "author preset", "scripts/bench_fully_snn_amp.py"),
                 ("ES-WMP", "event_student", "a1", "off", "frozen teacher", "scripts/train_event_wmp.py"),
                 ("robocon2027_sim_control", "all_course_env", "wblwbl_dog_v1", "reference",
                  "policy rollout", "train_isaaclab/data/himloco_motions.npz")])
    for name, root in REPOS.items():
        if name != "main":
            write(root / "amp_tasks.csv", "task robot pool count_or_mode entry_or_asset",
                  [row[1:] for row in rows if row[0] == name])
            guide = root / "AMP_README.md"
            marker = "## Task lookup"
            if guide.exists() and marker in guide.read_text():
                header = guide.read_text().split(marker, 1)[0]
                table = "| Task | Robot | Default pool | Count or mode |\n|---|---|---|---|\n"
                for repo, task, robot, pool, mode, _ in rows:
                    if repo == name:
                        table += f"| `{task}` | {robot} | `{pool}` | {mode} |\n"
                guide.write_text(header + marker + "\n\n" + table)
            if name in ("S-HIM", "WMP", "supermimic"):
                write(root / "amp_pools.csv", "pool clip frames probability sha256",
                      sorted({row[1:] for row in distributions if row[0] == name}))
    write(ROOT / "docs/amp/tasks.csv", "repo task robot pool count_or_mode entry_or_asset", rows)
    write(ROOT / "docs/amp/pools.csv", "repo pool clip frames probability sha256", sorted(set(distributions)))


def history():
    """Keep evidence types distinct, even for duplicate or incomplete snapshots.

    --- [教学导读] ---
    日志中的启动参数、归档的配置和实际加载清单可信度不同，按证据文件逐条登记。
    多条记录可能对应同一次实验，不能把文件条数当作实验次数。
    """
    rows = []
    def add(repo, path, task, pool, kind):
        rows.append((repo, task or "unknown", pool or "unknown", kind if pool else "unknown",
                     str(path.relative_to(REPOS[repo]))))

    for p in sorted((ROOT/"runs").rglob("*.json")):
        if p.is_symlink() or not p.is_file() or p.name not in (
                "validation.json", "arguments.json", "config_snapshot.json", "manifest.json", "amp_manifest.json"):
            continue
        d = json.loads(p.read_text())
        if not isinstance(d, dict):
            continue
        if p.name == "amp_manifest.json":
            add("main", p, d.get("task"), d.get("pool") or "off", "receipt")
        elif p.name == "config_snapshot.json":
            opt = d.get("resolved_agent_config", {}).get("amp", {})
            add("main", p, d.get("task"), opt.get("motion_set") if opt.get("enabled") else
                "off" if opt.get("enabled") is False else None, "snapshot")
        elif p.name == "manifest.json":
            if d.get("sources") and not any((p.parent/n).is_file() for n in ("validation.json","arguments.json","config_snapshot.json")):
                import torch
                # [教学] 旧权重只读元数据。没有判别器字段不足以证明当时关闭了 AMP。
                checkpoint = next(iter(sorted((p.parent / "checkpoints").glob("*.pt"))), None)
                state = {}
                if checkpoint and checkpoint.is_file():
                    try:
                        state = torch.load(checkpoint, map_location="meta", weights_only=True)
                    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
                        pass
                label = state.get("task") or d.get("method")
                if state.get("amp"):
                    add("main", checkpoint, label, state.get("amp_motion_set") or "enabled_pool_unknown", "checkpoint")
                else:
                    add("main", p, label, None, "unknown")
        else:
            a = d if p.name == "arguments.json" else d.get("arguments") or {}
            if not isinstance(a, dict) or a.get("eval") or d.get("mode") == "eval":
                continue
            if "amp" in a or a.get("task"):
                pool = a.get("amp_motions") or a.get("amp_motion_set") if a.get("amp") else "off" if a.get("amp") is False else None
                add("main", p, a.get("task"), pool, "run_args" if p.name == "validation.json" else "snapshot")
    for p in sorted((ROOT/"runs").rglob("srv*.json.gz")):
        if p.is_symlink():
            continue
        with gzip.open(p) as stream:
            for job, data in json.load(stream).get("jobs", {}).items():
                args = shlex.split(data.get("cmd", ""))
                if "--task" in args:
                    pool = "off" if "--no-amp" in args else args[args.index("--amp-motion-set")+1] if "--amp-motion-set" in args else None
                    add("main", p, args[args.index("--task")+1]+" "+job, pool, "launch")
    for repo in ("WMP", "MyHIMLoco"):
        root = REPOS[repo]
        for p in sorted((root / "isaaclab_migration").rglob("config.json")):
            d = json.loads(p.read_text())
            args = d.get("args", {})
            if args.get("play") or not d.get("train"):
                continue
            files = d["train"].get("runner", {}).get("amp_motion_files", [])
            add(repo, p, args.get("task"), "|".join("/".join(Path(f).parts[-2:]) for f in files)
                or ("off" if repo == "MyHIMLoco" else None), "snapshot")
    base = REPOS["supermimic"] / "amp_supermimic/outputs"
    for p in sorted(base.rglob("legacy_task_config.json")):
        if not (p.parent/"run_config.json").exists():
            d = json.loads(p.read_text())
            add("supermimic", p, d.get("task"), d.get("env_cfg", {}).get("amp", {}).get("motion_config"), "snapshot")
    for p in sorted(base.rglob("run_config.json")):
        d = json.loads(p.read_text())
        task = d.get("task", {})
        path = (d.get("style") or {}).get("motion_config")
        add("supermimic", p, task.get("id") if isinstance(task,dict) else task,
            str(path).replace(str(REPOS["supermimic"])+"/","") if path else None, "runtime_config")
    for p in sorted(REPOS["robocon2027_sim_control"].glob("deploy_cpp/skills/**/*.amp_clips/manifest.yaml")):
        add("robocon2027_sim_control", p, p.parent.stem, p.parent.name, "bundled_replay")
    for repo in ("WMP", "MyHIMLoco", "supermimic"):
        for p in sorted(REPOS[repo].rglob("amp_manifest.json")):
            d = json.loads(p.read_text())
            if "signature" in d:
                add(repo, p, d["task"], d["pool"] or "off", "receipt")
    write(ROOT / "docs/amp/history.csv", "repo task pool evidence source", rows)


if __name__ == "__main__":
    tasks()
    history()
