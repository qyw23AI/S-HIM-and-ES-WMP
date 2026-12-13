"""Record resolved expert distributions without importing a simulator.

--- [教学导读] ---
同一文件可在多个任务中承担不同概率。逐项记录内容哈希与归一化权重，
使路径迁移、动作变化和重复引用可以分别核查。
"""
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4


def file_clips(paths):
    """Read weighted motion JSON files in loader order.

    --- [教学导读] ---
    权重按片段归一化，长度只影响片段内的采样时刻。
    """
    rows = []
    for path in paths:
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        rows.append(dict(name=Path(path).name, source=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                         frames=len(data["Frames"]), dt=float(data["FrameDuration"]),
                         weight=float(data["MotionWeight"])))
    if not rows:
        raise ValueError("Empty AMP library")
    return rows


def save_manifest(directory, robot, task, pool, clips, checkpoint=None, previous=None, **settings):
    """Persist a versioned receipt and warn on distribution drift.

    --- [教学导读] ---
    续训优先读取权重内嵌记录，旧权重只提供目录清单时标注证据来源。
    每次启动单独留档，防止覆盖同目录中上一次实验的证据。
    """
    directory = Path(directory)
    rows = [dict(c) for c in clips]
    if pool and not rows:
        raise ValueError("Empty AMP pool")
    for row in rows:
        if row["frames"] < 2 or not (0 < row["dt"] < math.inf) or not (0 <= row["weight"] < math.inf):
            raise ValueError(f"Invalid AMP metadata: {row['name']}")
    total = math.fsum(c["weight"] for c in rows)
    if rows and (not math.isfinite(total) or total <= 0):
        raise ValueError("Invalid AMP weights")
    for row in rows:
        row["probability"] = row["weight"] / total
    signature = [(c["sha256"], c["dt"], c["probability"]) for c in rows]
    digest = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    evidence = "checkpoint" if previous else "unknown"
    if checkpoint and not previous:
        parent = Path(checkpoint).parent
        if parent.name == "checkpoints":
            parent = parent.parent
        path = parent / "amp_manifest.json"
        if path.is_file():
            try:
                candidate = json.loads(path.read_text())
                if isinstance(candidate, dict) and candidate.get("signature"):
                    previous, evidence = candidate, "directory (unverified)"
            except (ValueError, OSError):
                pass
    old = previous or {}
    if evidence == "checkpoint" and old.get("robot", robot) != robot:
        raise ValueError("AMP checkpoint robot mismatch")
    status = "fresh"
    if checkpoint:
        status = ("unknown" if not old.get("signature") else
                  "same" if old["signature"] == digest and old.get("pool") == pool else "changed")
        if status != "same" or evidence != "checkpoint":
            print(f"[AMP WARNING] resume {status}: {old.get('pool')} -> {pool} ({evidence}), continuing", flush=True)
    receipt = dict(version=1, robot=robot, task=task, enabled=bool(rows), pool=pool, clips=rows,
                   signature=digest, settings=settings, checkpoint=str(checkpoint) if checkpoint else None,
                   resume=status, previous=dict(evidence=evidence, pool=old.get("pool"),
                                                signature=old.get("signature"), clips=old.get("clips", [])))
    data = json.dumps(receipt, indent=2, allow_nan=False, default=str) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "amp_manifest.json"
    tmp = directory / f".amp-{uuid4().hex}.tmp"
    tmp.write_text(data)
    if target.exists():
        archive = directory / "amp_history"
        archive.mkdir(exist_ok=True)
        saved = target.read_bytes()
        (archive / (hashlib.sha256(saved).hexdigest() + ".json")).write_bytes(saved)
    os.replace(tmp, target)
    print(f"[AMP] robot={robot} task={task} pool={pool} clips={len(rows)} resume={status} {target}", flush=True)
    return receipt
