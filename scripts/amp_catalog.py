"""Index motion content and resolved task defaults across local checkouts.

--- [教学导读] ---
总仓负责关联，各仓独立训练。相同的字节不等价于相同的抽样概率；
硬链接仅在同一仓同类静态文件之间建立，保留加载器所见的全部路径。
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
REPOS = {"main": ROOT, "S-HIM": ROOT / "repos/S-HIM", "ES-WMP": ROOT / "repos/ES-WMP",
         **{name: ROOT.parent / name for name in ("MyHIMLoco", "WMP", "supermimic", "robocon2027_sim_control")}}
SOURCES = {
    "main": ["third_party", "graduation/rl/amp_motions", "runs/**/go2-amp-library-*/amp",
             "runs/**/go2-amp-library-*/trackerlab", "runs/**/go2-trackerlab-stairs-*/amp",
             "runs/**/go2-trackerlab-stairs-*/trackerlab"],
    "S-HIM": ["third_party", "s_him/rl/amp_motions"], "ES-WMP": ["third_party"],
    "MyHIMLoco": ["IsaacGymEnvs"], "WMP": ["datasets"],
    "supermimic": ["amp_supermimic/data", "third_party", "amp_supermimic/outputs/**/references", "amp_supermimic/outputs/**/repro-warp-amp-pool"],
    "robocon2027_sim_control": ["deploy_cpp/skills", "train_isaaclab/data"],
}


def walk(folder):
    for base, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in ("rubbish", ".git", "__pycache__"))
        for filename in sorted(names):
            yield Path(base) / filename


def files(repo):
    """Select trajectories, excluding plots, model weights and configuration JSON.

    --- [教学导读] ---
    只在动作目录按格式筛选。原始二进制数据按字节读取，不反序列化未知对象。
    """
    root = REPOS[repo]
    for pattern in SOURCES[repo]:
        for folder in sorted(root.glob(pattern)):
            for path in walk(folder):
                ext = path.suffix.lower()
                if ext not in {".csv", ".txt", ".json", ".npz", ".npy", ".hdf5", ".pkl"} or not path.is_file():
                    continue
                rel = path.relative_to(root).as_posix()
                if path.name.endswith("_stance.csv"):
                    continue
                if ext in (".txt", ".json"):
                    with path.open("rb") as stream:
                        if b'"Frames"' not in stream.read(8192):
                            continue
                elif "/repro-warp-amp-pool/" not in rel and "/references/" not in rel and not any(x in rel.lower() for x in ("amp_supermimic/data/", "amp_clips/", "motion",
                                                         "references/", "trackerlab/", "shared_amp_datasets/")):
                    continue
                yield path


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def merge(source, dest):
    """Replace one byte-identical alias atomically, preserving path identity.

    --- [教学导读] ---
    文件名仍然独立，避免配置中的重复引用失效。修改动作时必须写新文件再替换，
    不要原地写入共享 inode。Git 只跟踪内容，克隆后需重新运行去重。
    """
    if source.samefile(dest) or source.is_symlink() or dest.is_symlink():
        return
    a, b = source.stat(), dest.stat()
    if (a.st_dev, a.st_mode, a.st_uid, a.st_gid) != (b.st_dev, b.st_mode, b.st_uid, b.st_gid):
        return
    if source.read_bytes() != dest.read_bytes():
        raise ValueError(dest)
    tmp = dest.with_name(".merge-" + uuid4().hex)
    os.link(source, tmp)
    try:
        if dest.stat().st_mtime_ns != b.st_mtime_ns or dest.stat().st_ino != b.st_ino:
            raise RuntimeError(f"Concurrent write: {dest}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, header, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def catalog(apply=False, split=False):
    """Group exact matches and flag naming-based relatives for review.

    --- [教学导读] ---
    跨格式、裁剪、重定向只标为可能相关。哈希一致才考虑合并，训练输出与
    上游子仓保留独立历史。索引中的路径均相对所属仓库。
    """
    rows, groups, similar = [], defaultdict(list), defaultdict(set)
    lineage = {}
    base = REPOS["supermimic"] / "amp_supermimic/data"
    for manifest in walk(base):
        if manifest.name not in ("manifest.json", "action_index.json"):
            continue
        doc = json.loads(manifest.read_text())
        if not isinstance(doc, dict):
            continue
        for item in doc.get("motions", []) or doc.get("files", []):
            if not isinstance(item, dict):
                continue
            name = item.get("file") or item.get("motion")
            source = item.get("source_file") or item.get("source")
            if name and source and "rubbish" not in str(source) and "rubbish" not in str(name):
                lineage[manifest.parent / name] = str(source).replace(str(REPOS["supermimic"]) + "/", "").replace(str(ROOT.parent) + "/", "../")
    for repo, root in REPOS.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        first = {}
        for path in files(repo):
            key = digest(path)
            rel = str(path.relative_to(root))
            stem = path.parent.name if path.stem == "motion" else path.stem.split("__")[-1]
            family = re.sub(r"^(?:\d+-|retargeted_|go2_|procedural_)+", "", stem.lower())
            scope = ("archive" if rel.startswith("runs/") or "/outputs/" in rel else
                     "vendor" if rel.startswith(("third_party/upstream/", "third_party/AMP/", "IsaacGymEnvs/")) else
                     "raw" if "/raw/" in rel else "asset")
            source = first.setdefault((key, scope), path)
            if split and scope != "vendor" and path != source and source.samefile(path):
                tmp = path.with_name(".separate-" + uuid4().hex)
                shutil.copy2(path, tmp)
                os.replace(tmp, path)
            if apply and scope != "vendor":
                merge(source, path)
            if digest(path) != key:
                raise ValueError(path)
            groups[key].append(repo)
            similar[family].add(key)
            rows.append([repo, rel, scope, key, str(source.relative_to(root)),
                         "primary" if path == source else "linked" if source.samefile(path) else "copy", family, lineage.get(path, "")])
    header = "repo path scope sha256 primary storage family derived_from related_by_name same_hash_repositories"
    for row in rows:
        row.extend([len(similar[row[-2]]) > 1, "|".join(sorted(set(groups[row[3]])))])
    for repo, root in REPOS.items():
        selected = [r[1:-1] for r in rows if r[0] == repo]
        print(repo, len(selected), len({r[2] for r in selected}), sum(r[4]=="linked" for r in selected))
        write(root / "amp_index.csv", " ".join(header.split()[1:-1]), selected)
    write(ROOT / "docs/amp/all.csv", header, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--merge", action="store_true")
    mode.add_argument("--split", action="store_true")
    args = parser.parse_args()
    catalog(args.merge, args.split)
