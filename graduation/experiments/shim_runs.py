"""Validate experiment identity and keep reproducible run records.

--- [教学导读] ---
机型来自明确选择的任务与资产。策略张量维度相同也不能说明关节顺序相同。
命令行、启动前配置、实际运行时配置分别保存，续训有独立目录。
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timezone

from graduation.legacy import class_to_dict, load_config
from graduation.paths import HIM, ROOT


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")
    tmp.replace(path)


def digest(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_checkpoint(state, robot, joints, args):
    """Require positive evidence of checkpoint compatibility before simulation.

    --- [教学导读] ---
    旧权重若缺本体或关节序列，只保留用于档案查询，不能用文件名推断兼容性。
    """
    for key, expected in (("robot", robot), ("joint_names", joints), ("method", args.method)):
        if state.get(key) != expected:
            raise ValueError(f"Checkpoint {key} missing or inconsistent with {expected}")
    if state.get("task", args.task) != args.task:
        raise ValueError("Checkpoint task mismatch")
    if not args.eval and bool(state.get("amp")) != args.amp:
        raise ValueError("Checkpoint AMP mode mismatch")
    if args.amp and state.get("amp_motion_set", args.amp_motion_set) != args.amp_motion_set:
        print("[AMP WARNING] Checkpoint motion library mismatch, continuing", flush=True)
    if args.method == "fully-snn" and not args.eval:
        permitted = {"adaptation", "policy"} if args.rma_phase == "adaptation" else {args.rma_phase}
        if state.get("rma_phase") not in permitted:
            raise ValueError("Invalid FullySNN phase transition")


def inspect_task(args, robot):
    """Check task, physical links, motion library and optional resume point.

    --- [教学导读] ---
    触地复位依赖碰撞体，检查名称存在仍可能漏掉空壳连杆。这里在启动前读原始
    URDF，运行时再与仿真器实际采用的关节顺序核对。
    """
    from graduation.sim.blind_logic import configure_blind_rewards

    if not args.task or f"_{robot}_" not in args.task:
        raise ValueError("Explicit task and matching robot required")
    cfg, train = load_config(args.task, args.num_envs)
    if getattr(args, "terrain", None) == "flat":
        cfg.terrain.mesh_type = "plane"
        cfg.terrain.curriculum = False
    configure_blind_rewards(cfg, args)
    if cfg.asset.name != robot or args.amp_motions or args.warmstart_teacher:
        raise ValueError("Unverified robot, motion override or teacher")
    if args.amp and (args.amp_motion_set not in {train["amp"]["motion_set"], "go2_procedural_omni", "go2_supermimic_v1"}
                     or not args.amp_motion_set.startswith(robot + "_")):
        raise ValueError("AMP library does not match the task")
    asset = Path(cfg.asset.file.replace("{LEGGED_GYM_ROOT_DIR}", str(HIM / "legged_gym")))
    xml = ET.parse(asset).getroot()
    if xml.get("name") not in (robot, robot + "_description"):
        raise ValueError(f"Unexpected URDF robot in {asset}")
    joints = [j.get("name") for j in xml.findall("joint") if j.get("type") != "fixed"]
    if len(joints) != cfg.env.num_actions or set(joints) != set(cfg.init_state.default_joint_angles):
        raise ValueError("Joint names do not match the task")
    contacts = cfg.asset.terminate_after_contacts_on
    for link in contacts:
        if xml.find(f"link[@name='{link}']/collision/geometry") is None and not args.eval:
            raise ValueError(f"{robot} termination link {link} has no collision geometry. Historical evaluation only.")
    info = dict(robot=robot, task=args.task, method=args.method, seed=args.seed, asset=str(asset),
                asset_sha256=digest(asset), joints=joints, termination_contacts=contacts,
                amp=args.amp, motion_set=args.amp_motion_set if args.amp else None,
                iterations=args.iterations, num_envs=args.num_envs, steps=args.steps,
                mode="eval" if args.eval else "resume" if args.checkpoint else "fresh",
                phase=args.rma_phase if args.method == "fully-snn" else None)
    scales = cfg.rewards.scales
    adaptive = getattr(cfg.rewards, "terrain_adaptive_lin_vel_z", False)
    info.update(
        checkpoint_interval=args.checkpoint_interval,
        base_height_target=cfg.rewards.base_height_target,
        actor_observation=dict(frame=cfg.env.num_one_step_observations, stacked=cfg.env.num_observations),
        reward_scales=dict(diagonal_trot=getattr(scales, "diagonal_trot", 0.0),
                           stumble=getattr(scales, "stumble", 0.0), lin_vel_z=scales.lin_vel_z),
        terrain_adaptive_lin_vel_z=adaptive,
        ppo=dict(learning_rate=args.learning_rate, entropy_coef=args.entropy_coef, schedule=args.lr_schedule,
                 desired_kl=args.desired_kl, max_lr=args.max_lr, max_grad_norm=args.max_grad_norm,
                 max_action_std=args.max_action_std,
                 log_std_lr_scale=args.log_std_lr_scale, separate_grad_clip=args.separate_grad_clip,
                 actor_weight_decay=args.actor_weight_decay,
                 lr_min=1e-5 if args.method == "himloco" and not getattr(args, "override_lr_min", False)
                 else args.lr_min),
    )
    if args.method == "s-him":
        info.update(actor_widths=list(args.actor_widths or train["policy"]["default_actor_widths"]),
                    estimator_width=args.estimator_width)
    if adaptive:
        info["reward_scales"]["lin_vel_z_rough"] = -0.8
    if args.checkpoint:
        import torch

        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        verify_checkpoint(state, robot, joints, args)
        info.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest(args.checkpoint),
                    initial_iteration=state.get("iteration"), source_amp=bool(state.get("amp")))
        if not args.eval:
            # [教学] 另外记录可跨机器定位的备份路径，保留绝对路径和内容哈希供诊断。
            source = args.checkpoint.resolve()
            info["resume_from"] = str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source)
    return info, cfg, train


def snapshot(args, cfg, train, stage, *, path=None):
    """Persist defaults separately from actual runtime overrides.

    --- [教学导读] ---
    记录应用命令行和检查点覆盖后的参数，避免用当前源码替代历史实验设置。
    预检可将同样的结构写入显式路径，不提前占用正式运行目录。
    """
    write_json(path if path is not None else args.out / "config_resolved.json", dict(
        stage=stage, environment=class_to_dict(cfg), training_defaults=train, arguments=vars(args)))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def _lock_key(info):
    tag = info.get("exp_tag") or info.get("experiment") or "run"
    method = str(info.get("method", "unknown")).replace("-", "_")
    amp_part = "amp" if info.get("amp") else "noamp"
    seed = int(info.get("seed", 0))
    return f"{tag}__{method}__{amp_part}__s{seed:03d}"


def check_existing(folder, info, repeat):
    keys = ("mode", "checkpoint_sha256", "phase", "exp_tag", "method", "amp", "motion_set", "seed")
    for path in folder.glob("*/manifest.json"):
        entry = json.loads(path.read_text())
        same_identity = all(entry.get(key) == info.get(key) for key in ("exp_tag", "method", "amp", "seed"))
        if entry.get("status") == "running" and same_identity:
            raise ValueError(f"Run marked active, inspect {path}")
        if (not repeat and entry.get("status") == "completed" and
                all(entry.get(key) == info.get(key) for key in keys)):
            raise ValueError(f"Duplicate experiment, see {path}. Use --repeat for a new run.")


@contextmanager
def record_run(args, info, cfg, train, repeat=False):
    """Reserve one local run per variant and seed, exposing interrupted runs for review.

    --- [教学导读] ---
    同一专题下按“变体 + 方法 + AMP + 种子”独立加锁，使 A0/A6/A9 同种子可并行启动；
    相同配置重复实验必须新建目录，绝不覆盖已有检查点。
    """
    from .shim_reports import refresh

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / f".lock.{_lock_key(info)}").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_existing(out.parent, info, repeat)
        out.mkdir()
        for sub in ("checkpoints", "logs", "evaluation", "plots", "exports"):
            (out / sub).mkdir()
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                  text=True, capture_output=True).stdout.strip() or "unknown"
        info.update(git_commit=revision, hostname=socket.gethostname(), pid=os.getpid(),
                    started=timestamp(), status="running", run_id=out.name)
        write_json(out / "manifest.json", info)
        try:
            (out / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")
            (out / "git_commit.txt").write_text(revision + "\n")
            (out / "environment.txt").write_text(
                f"{platform.platform()}\n{sys.executable}\n{sys.version}\n"
                f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', 'unset')}\n")
            snapshot(args, cfg, train, "preflight")
            refresh(out)
            yield
            if not (out / "validation.json").is_file():
                raise RuntimeError("Missing final validation report")
            info["status"] = "completed"
        except BaseException as error:
            info.update(status="failed", error=str(error))
            raise
        finally:
            info.update(ended=timestamp())
            write_json(out / "manifest.json", info)
            refresh(out)
