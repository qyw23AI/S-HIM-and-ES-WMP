"""Index frozen local and server results using verified relative links.

--- [教学导读] ---
总仓归档工具只读原始目录。历史数据按证据归类，逐文件创建相对软链接，不移动
源文件，不将当前配置写成历史配置。服务器模式只接受明确列出的已完成批次。
"""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re

INDEX = Path("runs/s_him")
DOCS = Path("docs/S-HIM")
A1 = Path("runs/a1-progress-20261213-1415")
LABELS = {"ann-off": "ann", "ann-amp": "ann_amp", "shim-off": "shim",
          "shim-amp": "shim_amp", "ppo-mlp": "ppo_mlp"}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def link(source, dest):
    if not source.is_file() or not source.resolve().is_relative_to(Path.cwd()):
        raise ValueError(source)
    if dest.parent.resolve() != dest.parent.absolute():
        raise ValueError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_symlink():
        dest.symlink_to(os.path.relpath(source, dest.parent))
    if dest.resolve(strict=True) != source.resolve():
        raise FileExistsError(dest)


def create(path, data):
    content = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if path.is_symlink():
        raise ValueError(path)
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(path)
    else:
        with path.open("x") as stream:
            stream.write(content)


def known_group(robot, label, seed):
    if robot == "go2":
        return INDEX / robot / "e01_aux_budget" / ("shim_amp_" + label) / f"seed_{seed:03}" / "archive_pilot"
    return INDEX / robot / "e02_main_baselines" / LABELS[label] / f"seed_{seed:03}" / "archive_reflex"


def destination(row):
    p = Path(row["path"])
    robot = row["robot"]
    if p.parts[1] == "aux-pilot-d8d2b2a":
        return known_group(robot, p.parent.name, 2 if "seed2" in p.parts else 1)
    if p.parts[1].startswith("a1-progress-"):
        label = p.stem.split("-model_")[0] if p.parent.name == "weights" else p.parent.name
        return known_group(robot, label, 1)
    if p.parent.name in {"SHIM_B0_go2", "ANN_B0_go2"}:
        method = p.parent.name.split("_")[0].lower() + "_amp"
        return INDEX / robot / "e00_b0" / method / "seed_001" / "archive_b0"
    stem = re.sub(r"[^a-zA-Z0-9_.-]", "_", p.parent.name)[:70]
    suffix = sha256(str(p.parent).encode()).hexdigest()[:12]
    return INDEX / robot / "historical" / p.parts[1] / "seed_unknown" / f"{stem}_{suffix}"


def batches(rows):
    """Select only the twelve verified, completed remote runs.

    --- [教学导读] ---
    只从盘点表选出末轮权重，排除在训的两个阶段和临时文件。
    """
    jobs = {}
    for row in rows:
        p = Path(row["path"])
        if p.parts[1] == "aux-pilot-d8d2b2a" and p.name == "model_002100.pt":
            src = Path("go2-training/runs/aux-pilot-go2") / Path(*p.parts[2:])
        elif p.parts[1] == A1.name and p.name.endswith("-model_005000.pt"):
            src = Path("a1-training/runs/reflex-a1/seed1-v1") / p.name.split("-model_")[0] / "model_005000.pt"
        else:
            continue
        jobs[str(src)] = row
    if len(jobs) != 12:
        raise ValueError("Incomplete archive")
    return jobs


def server(jobs):
    """Verify matching final digests and expose only passed runs.

    --- [教学导读] ---
    入口从服务器部署根目录运行，原训练目录之外只增加只读用途的索引链接。
    """
    if Path.cwd().name != "exp-go2-d8d2b2a":
        raise ValueError("Unexpected deployment")
    reports = {}
    for path, row in jobs.items():
        file = Path(path)
        if not file.exists():
            continue
        validation = file.parent / "validation.json"
        data = json.loads(validation.read_text())
        args = data["arguments"]
        out = destination(row)
        if (data["status"] != "passed" or data["mode"] != "train" or
                data["results"][-1]["iteration"] != int(row["iteration"]) or
                f'_{row["robot"]}_' not in args["task"] or args["method"] != row["method"] or
                out.parent.name != f'seed_{args["seed"]:03}' or
                ("_amp" in out.parent.parent.name) != args["amp"] or digest(file) != row["sha256"]):
            raise ValueError(path)
        link(validation, out / "validation.json")
        for src in sorted(file.parent.glob("*.pt")):
            if src.name.startswith("model") or src.name == "policy.pt":
                link(src, out / ("exports" if src.name == "policy.pt" else "checkpoints") / src.name)
        reports[path] = dict(arguments=args, final_sha256=row["sha256"], output=str(out),
                             last_iteration=int(row["iteration"]))
    print(json.dumps(reports))


def local(rows, reports):
    """Recheck every source before linking it into the local archive.

    --- [教学导读] ---
    若原权重内容发生变化就停止。对混合目录只按文件建立链接，不将整个目录归给单一机器人。
    """
    groups = defaultdict(list)
    for row in rows:
        if digest(Path(row["path"])) != row["sha256"]:
            raise ValueError(row["path"])
        if row["robot"] in ("a1", "go2"):
            groups[destination(row)].append(row)
    by_out = {d["output"]: d for d in reports.values()}
    for out, items in groups.items():
        first = items[0]
        root = Path(first["path"]).parent
        methods = sorted({row["method"] for row in items if row["method"]})
        info = dict(robot=first["robot"], experiment=out.parts[3], method=",".join(methods) or "unknown",
                    status="archived", sources=items, run_id=out.name)
        for row in items:
            src = Path(row["path"])
            name = src.name.split("-model_")[-1] if "-model_" in src.name else None
            link(src, out / ("exports" if src.name == "policy.pt" else "checkpoints") /
                 ("model_" + name if name else src.name))
        if str(out) in by_out:
            record = by_out[str(out)]
            args = record["arguments"]
            if record["final_sha256"] not in {r["sha256"] for r in items}:
                raise ValueError(out)
            create(out / "arguments.json", args)
            info.update(task=args["task"], seed=args["seed"], amp=args["amp"], status="completed")
        for name in ("config_snapshot.json", "validation.json", "train.log", "terrain_checkpoint_summary.json"):
            if (root / name).is_file() and root.name != "single-stage-audit":
                link(root / name, out / name)
        if (out / "config_snapshot.json").exists():
            saved = json.loads((out / "config_snapshot.json").read_text())
            info.update(task=saved.get("task"), seed=saved.get("run_arguments", {}).get("seed"))
        if out.name == "archive_reflex":
            label = next(k for k, v in LABELS.items() if v == out.parent.parent.name)
            for src in (A1 / "replay").glob(label + "-*.json"):
                link(src, out / "evaluation" / src.name)
            for src in (A1 / "report").glob("*.csv"):
                link(src, out / "evaluation" / src.name)
        if out.name == "archive_pilot":
            summary = root.parent / ("evaluation/summary.csv" if "seed2" in root.parts else "summary.csv")
            link(summary, out / "evaluation/summary.csv")
        create(out / "manifest.json", info)
    print(f"Verified {len(rows)} files. Linked {sum(map(len,groups.values()))} across {len(groups)} groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-jobs", type=json.loads)
    parser.add_argument("--reports", type=Path, nargs="+")
    opts = parser.parse_args()
    if opts.server_jobs:
        server(opts.server_jobs)
    else:
        rows = list(csv.DictReader((DOCS / "weights.csv").open()))
        reports = {}
        for path in opts.reports or []:
            reports.update(json.loads(path.read_text()))
        if set(reports) != set(batches(rows)):
            parser.error("Supply the two verified server reports with --reports")
        local(rows, reports)
