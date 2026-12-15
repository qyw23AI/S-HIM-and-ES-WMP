"""Build lightweight run reports from recorded evidence, without simulator imports.

--- [教学导读] ---
只使用实验自身的日志和快照画曲线，每个点保留真实轮次。缺失的指标留空，
不会用今天的任务默认值填补历史记录。历史日志末轮和最后保存的权重可能不同。
"""

import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys

from graduation.legacy import TASKS

METRICS = ("mean_reward", "terrain_level")
A1_LABELS = dict(ann="ANN", ann_amp="ANN + AMP", shim="S-HIM", shim_amp="S-HIM + AMP", ppo_mlp="PPO-MLP")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def records(out):
    """Read a single source of iteration metrics in descending order of fidelity.

    --- [教学导读] ---
    先读完整验证报告，再读逐轮日志；旧版 A1 汇总表按方法过滤，避免混入其他策略。
    """
    validation = out / "validation.json"
    if validation.exists():
        yield from read(validation).get("results", [])
    elif (out / "logs/metrics.jsonl").is_file():
        with (out / "logs/metrics.jsonl").open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)
    elif out.name == "archive_reflex":
        for source in (out / "evaluation").glob("04_*.csv"):
            with source.open(encoding="utf-8-sig") as stream:
                for row in csv.reader(stream):
                    if len(row) >= 7 and row[0] == A1_LABELS[out.parent.parent.name]:
                        yield dict(iteration=row[1], mean_reward=row[2], terrain_level=row[6])
    elif (out / "train.log").exists():
        pattern = re.compile(r"""['"](iteration|mean_reward|terrain_level)['"]: *([-+0-9.eE]+)""")
        with (out / "train.log").open(errors="replace") as stream:
            for line in stream:
                if "iteration" in line:
                    yield dict(pattern.findall(line))


def replace(path, content):
    if path.is_symlink() or path.parent.resolve() != path.parent.absolute():
        raise ValueError(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("x") as stream:
        stream.write(content)
    tmp.replace(path)


def graph(out, data):
    """Draw reward and terrain on independent labelled axes.

    --- [教学导读] ---
    奖励与地形等级的量纲不同，分别按自身范围显示，横轴为记录的迭代轮次。
    """
    elements = []
    for name, points in data.items():
        if not points:
            continue
        ys = list(points.values())
        x0, x1, low, high = min(points), max(points), min(ys), max(ys)
        xy = " ".join(f"{90+655*(x-x0)/max(1,x1-x0):.2f},{160-120*(y-low)/(high-low or 1):.2f}"
                      for x, y in sorted(points.items()))
        elements.append(f'<g transform="translate(0,{len(elements)*200})"><text x="90" y="22">{name}</text>'
                        f'<path d="M90 40 V160 H745" fill="none" stroke="#94a3b8"/>'
                        f'<text x="5" y="45">{high:.4g}</text><text x="5" y="160">{low:.4g}</text>'
                        f'<text x="89" y="181">{x0}</text><text x="370" y="181">iteration</text>'
                        f'<text x="745" y="181" text-anchor="end">{x1}</text>'
                        f'<polyline fill="none" stroke="#007a73" stroke-width="1.5" points="{xy}"/></g>')
    if elements:
        (out / "plots").mkdir(exist_ok=True)
        replace(out / "plots/training.svg",
                f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{len(elements)*200}" '
                'font-family="sans-serif" font-size="14" fill="#17334b"><rect width="100%" height="100%" '
                'fill="white"/>' + "".join(elements) + "</svg>\n")


def _robot_dir(out, robot):
    for parent in out.parents:
        if parent.name == robot:
            return parent
    raise ValueError(f"Robot mismatch in {out}")


def report(out):
    """Link a run to its effective parameters, checkpoints and current source.

    --- [教学导读] ---
    源码链接用于定位实现。复现时应以对应历史权重、启动参数和代码版本为准。
    支持新版五级分层目录（<robot>/<category>/<topic>/<run_id>）并兼容旧归档路径。
    """
    info = read(out / "manifest.json")
    robot_dir = _robot_dir(out, info["robot"])
    rel_parts = out.relative_to(robot_dir).parts
    args = read(out / "arguments.json") or read(out / "validation.json").get("arguments", {})
    saved = read(out / "config_snapshot.json")
    amp = saved.get("resolved_agent_config", {}).get("amp", {}).get("enabled", "unknown")
    task = info.get("task") or args.get("task")
    if task and f'_{info["robot"]}_' not in task:
        raise ValueError(f"Task mismatch in {out}")
    header_parts = [info["robot"].upper(), *rel_parts]
    lines = [f'# {" / ".join(header_parts)}', "",
             f'Status **{info["status"]}** · method **{info["method"]}** · seed {info.get("seed", args.get("seed", "unknown"))}',
             "", f'Task `{task or "unknown"}` · mode {info.get("mode", "historical")} · '
             f'AMP {info.get("amp", args.get("amp", amp))}'
             + (f' (`{info["motion_set"]}`)' if info.get("motion_set") else ""), ""]
    if info.get("purpose"):
        lines.extend([f'**Purpose**: {info["purpose"]}', ""])
    if info.get("resume_from"):
        # [教学] 续训说明直接展示父权重位置，便于对照初始轮次和清单哈希。
        lines.extend([f'**Resume from**: `{info["resume_from"]}`', ""])
    if info.get("change_vs_baseline"):
        lines.extend([f'**Change vs baseline**: {info["change_vs_baseline"]}', ""])
    if info.get("hostname") and info.get("git_commit"):
        lines.extend([f'Host `{info["hostname"]}` · Git `{info["git_commit"]}`', ""])
    if info["robot"] == "a1" and out.name == "archive_reflex":
        lines.extend(["Historical A1 contact target: base. Body collision: trunk. Reset counts are not fall rates.", ""])
    if task in TASKS:
        module, cls = TASKS[task]
        source = Path(__file__).parents[1] / "legacy" / Path(*module.split(".")).with_suffix(".py")
        lines.extend([f'Current source [{cls}]({os.path.relpath(source, out)}) (may differ from archived settings).', ""])
    for name in ("manifest.json", "config_resolved.json", "config_snapshot.json", "arguments.json", "command.txt",
                 "environment.txt", "git_commit.txt", "logs/metrics.jsonl", "train.log", "validation.json",
                 "terrain_checkpoint_summary.json", "evaluation", "exports"):
        if (out / name).exists():
            lines.append(f"- [{name}]({name})")
    weights = sorted((out / "checkpoints").glob("*.pt"))
    lines.extend(["", "## Checkpoints", "", " · ".join(f"[{p.name}](checkpoints/{p.name})" for p in weights)
                  or "No saved checkpoints.", ""])
    data = {name: {} for name in METRICS}
    for row in records(out):
        if not str(row.get("iteration", "")).isdigit():
            continue
        for name, series in data.items():
            value = row.get(name)
            if value not in (None, "") and math.isfinite(float(value)):
                series[int(row["iteration"])] = float(value)
    if any(data.values()):
        graph(out, data)
        lines.extend(["## Last logged metrics", ""])
        for name, series in data.items():
            if series:
                lines.append(f"- {name} at iteration {max(series)} = {series[max(series)]:.6g}")
        lines.extend(["", "![Training curves](plots/training.svg)", ""])
    replace(out / "README.md", "\n".join(lines) + "\n")


def index(robot_dir):
    """Refresh links for one robot, serializing concurrent writers.

    --- [教学导读] ---
    不同种子或变体可以并行运行。仅在更新机型目录页时加短锁，不占用训练循环。
    同时扫描新版五级分层目录与旧版四级归档目录。
    """
    with (robot_dir / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = [f"# {robot_dir.name.upper()} runs", "",
                 "|Category|Topic|Run|Method|AMP|Seed|Status|Purpose|",
                 "|---|---|---|---|---|---|---|---|"]
        seen = set()
        manifests = sorted(set(robot_dir.glob("*/*/*/manifest.json")) | set(robot_dir.glob("*/*/*/*/manifest.json")))
        for path in manifests:
            run_dir = path.parent
            if run_dir in seen or not (run_dir / "README.md").exists():
                continue
            seen.add(run_dir)
            info = read(path)
            rel = run_dir.relative_to(robot_dir)
            parts = rel.parts
            cat = info.get("category") or parts[0]
            topic = info.get("topic") or (parts[1] if len(parts) >= 3 else "")
            amp_txt = info.get("amp_motion_set") or info.get("motion_set") or ("on" if info.get("amp") else "off")
            seed = info.get("seed", "-")
            purpose = str(info.get("purpose", "")).replace("|", "/")
            lines.append(
                f'|{cat}|{topic}|[{run_dir.name}]({rel.as_posix()}/README.md)|{info.get("method", "-")}'
                f'|{amp_txt}|{seed}|{info.get("status", "-")}|{purpose}|'
            )
        replace(robot_dir / "README.md", "\n".join(lines) + "\n")


def refresh(out):
    try:
        report(out)
        info = read(out / "manifest.json")
        index(_robot_dir(out, info["robot"]))
    except Exception as error:
        print(f"Could not update report for {out}: {error}", file=sys.stderr)
