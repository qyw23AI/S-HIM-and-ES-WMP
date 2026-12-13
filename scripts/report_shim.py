"""Rebuild local experiment pages from manifests and run logs.

--- [教学导读] ---
索引只扫描指定机型。不会启动仿真、重写训练日志或更改检查点。
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graduation.experiments.shim_reports import index, report
from graduation.paths import ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("go2", "a1", "all"), default="go2")
    opts = parser.parse_args()
    for robot in (("go2", "a1") if opts.robot == "all" else (opts.robot,)):
        parent = ROOT / "runs" / "s_him" / robot
        files = list(parent.glob("*/*/*/*/manifest.json"))
        for path in files:
            report(path.parent)
        if files:
            index(parent)
        print(f"{robot}: {len(files)} report(s)")
