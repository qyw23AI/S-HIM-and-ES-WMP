#!/usr/bin/env python3
"""Scan runs/ and build global + per-robot index pages with compliance checks.

--- [教学导读] ---
本脚本仅保留在毕设总控仓（不同步至独立开源仓），用于：
1. 自动扫描 runs/<route>/<robot>/<category>/<topic>/<run_id>/manifest.json；
2. 刷新 runs/INDEX.md 及各路线/机型 README.md；
3. `--check` 巡检模式：核验根目录封口、0 断链、非归档目录无散落 zip、且每次运行必填 purpose。
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
ALLOWED_ROOT_ENTRIES = {"s_him", "es_wmp", "es_parkour", "_archive", "INDEX.md", ".cache"}
ROUTES = ("s_him", "es_wmp", "es_parkour")
CATEGORIES = (
    "01_amp_data",
    "02_ann_alignment",
    "03_baselines",
    "04_ablations",
    "05_eval_diagnostics",
    "06_infra_smoke",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def scan_runs() -> list[dict]:
    entries = []
    for route in ROUTES:
        rdir = RUNS / route
        if not rdir.is_dir():
            continue
        for robot_dir in sorted(p for p in rdir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for cat_dir in sorted(p for p in robot_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                for topic_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                    for run_dir in sorted(p for p in topic_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                        mf_path = run_dir / "manifest.json"
                        info = read_json(mf_path)
                        entries.append({
                            "route": route,
                            "robot": robot_dir.name,
                            "category": cat_dir.name,
                            "topic": topic_dir.name,
                            "run_id": run_dir.name,
                            "rel": run_dir.relative_to(RUNS).as_posix(),
                            "has_manifest": mf_path.is_file(),
                            "has_readme": (run_dir / "README.md").is_file(),
                            "info": info,
                        })
    return entries


def write_robot_readme(route: str, robot: str, entries: list[dict]):
    robot_dir = RUNS / route / robot
    if not robot_dir.is_dir():
        return
    rows = [e for e in entries if e["route"] == route and e["robot"] == robot]
    lines = [
        f"# {route.upper()} / {robot.upper()} 实验运行索引",
        "",
        f"> 自动生成于 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · 返回 [全局 runs 索引](../../INDEX.md) · [毕设全局进度](../../../docs/PROGRESS.md)",
        "",
        "|类别 (`01~06`)|专题 (`topic`)|运行 (`run_id`)|方法|AMP 池|状态|实验目的 (`purpose`)|",
        "|---|---|---|---|---|---|---|",
    ]
    for e in rows:
        info = e["info"]
        rel_from_robot = f"{e['category']}/{e['topic']}/{e['run_id']}"
        target = f"{rel_from_robot}/README.md" if e["has_readme"] else f"{rel_from_robot}/"
        method = str(info.get("method", "-"))
        amp = info.get("amp_motion_set") or info.get("motion_set") or ("on" if info.get("amp") else "off")
        status = str(info.get("status", "unknown"))
        purpose = str(info.get("purpose", "")).replace("|", "/")
        lines.append(f"|`{e['category']}`|`{e['topic']}`|[{e['run_id']}]({target})|`{method}`|`{amp}`|`{status}`|{purpose}|")
    if not rows:
        lines.append("|—|—|*(暂无记录)*|—|—|—|—|")
    (robot_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_global_index(entries: list[dict]):
    lines = [
        "# 毕设总仓 `runs/` 全局实验索引",
        "",
        f"> 由 `python3 scripts/index_runs.py` 自动生成（{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}）。  ",
        "> **进度总控**：[docs/PROGRESS.md](../docs/PROGRESS.md) · **S-HIM 活跃推进**：[docs/S-HIM/progress.md](../docs/S-HIM/progress.md) · **清理台账**：[_archive/maintenance/pruned_20261214.json](_archive/maintenance/pruned_20261214.json)",
        "",
        "## 目录导航",
        "",
        "- `s_him/`：[Go2 索引](s_him/go2/README.md) · [A1 索引](s_him/a1/README.md)",
        "- `es_wmp/`：[A1 索引](es_wmp/a1/README.md)",
        "- `es_parkour/`：[A1 索引](es_parkour/a1/README.md)",
        "- `_archive/`：冻结历史原件与清理台账（只读归档，不新写）",
        "",
        "## 全仓规范化运行总表",
        "",
        "|路线|机型|类别|专题|运行 (`run_id`)|方法|AMP|状态|实验目的|",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        info = e["info"]
        target = f"{e['rel']}/README.md" if e["has_readme"] else f"{e['rel']}/"
        method = str(info.get("method", "-"))
        amp = info.get("amp_motion_set") or info.get("motion_set") or ("on" if info.get("amp") else "off")
        status = str(info.get("status", "unknown"))
        purpose = str(info.get("purpose", "")).replace("|", "/")
        lines.append(
            f"|`{e['route']}`|`{e['robot']}`|`{e['category']}`|`{e['topic']}`"
            f"|[{e['run_id']}]({target})|`{method}`|`{amp}`|`{status}`|{purpose}|"
        )
    (RUNS / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_compliance(entries: list[dict]) -> list[str]:
    issues = []
    # 1. Top-level runs/ cleanliness
    for item in sorted(RUNS.iterdir()):
        if item.name not in ALLOWED_ROOT_ENTRIES:
            issues.append(f"Disallowed top-level entry in runs/: {item.name}")
    # 2. Broken symlinks anywhere in runs/
    for p in RUNS.rglob("*"):
        if p.is_symlink() and not p.exists():
            issues.append(f"Broken symlink: {p.relative_to(ROOT)}")
    # 3. Loose .zip files outside _archive/
    for route in ROUTES:
        rdir = RUNS / route
        if rdir.is_dir():
            for z in rdir.rglob("*.zip"):
                issues.append(f"Archive zip outside runs/_archive/: {z.relative_to(ROOT)}")
    # 4. Canonical category + manifest + purpose checks
    for e in entries:
        if e["category"] not in CATEGORIES:
            issues.append(f"Non-canonical category '{e['category']}' at runs/{e['rel']}")
        if not e["has_manifest"]:
            issues.append(f"Missing manifest.json at runs/{e['rel']}")
        elif not str(e["info"].get("purpose", "")).strip():
            issues.append(f"Missing non-empty 'purpose' in manifest.json at runs/{e['rel']}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any layout/purpose violation exists")
    args = parser.parse_args()

    entries = scan_runs()
    write_global_index(entries)
    for route in ROUTES:
        rdir = RUNS / route
        if not rdir.is_dir():
            continue
        for robot_dir in sorted(p for p in rdir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            write_robot_readme(route, robot_dir.name, entries)

    print(f"Indexed {len(entries)} runs into runs/INDEX.md and per-robot README.md files.")
    if args.check:
        issues = check_compliance(entries)
        if issues:
            print(f"[RUNS CHECK FAILED] {len(issues)} issue(s):", file=sys.stderr)
            for item in issues:
                print(f"  - {item}", file=sys.stderr)
            sys.exit(1)
        print("[RUNS CHECK PASSED] 0 violations, 0 broken symlinks.")


if __name__ == "__main__":
    main()
