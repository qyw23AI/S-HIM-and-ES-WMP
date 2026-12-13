"""Privileged teacher PPO training, paper-faithful ES-Parkour distillation, and WMP rollout capture.

Supports both two-stage native `ES-Parkour` (`bench_parkour.py teacher` -> `bench_parkour.py distill`)
and fair same-teacher comparison against `ES-WMP` using frozen `FrozenWMP` (`--teacher-type wmp`),
with truncated BPTT, scheduled trajectory-level DAgger, `[7] Extreme Parkour` MTS heading gating,
analytical ego-motion event generation, and exact 45 nm `SynapticMeter` energy accounting.

--- [教学导读：ES-Parkour 严格论文复现核心流程】 ---
本模块完整复现 Zhang et al. (ICME 2025) 的两阶段与同教师蒸馏流程（通过 `scripts/bench_parkour.py` 或 `scripts/run_es_parkour_exp.sh` 启动）：
1. **第一阶段特权教师训练（`mode == "teacher"`）**：
   使用微批次 KL 自适应 PPO 训练读取 `187` 维高程扫描点（`scandots`）+ 真值航向偏角（`heading`）+ 特权动力学状态的稠密 ELU MLP 教师（支持 `soft -> strict` 碰撞惩罚课程）；
2. **第二阶段闭环脉冲蒸馏（`mode == "distill"`）**：
   - 支持无缝对接原生 `Teacher`（`--teacher-type scandots`）或 `15k` 轮 `FrozenWMP`（`--teacher-type wmp`，保证与 `ES-WMP` 100% 同教师公平对比）；
   - 严格执行原论文 Eq. (8) 动作均方误差 $L_{\\text{action}} = \\|\\hat{a} - a^*\\|_2^2$ + Eq. (9) 航向均方误差 $L_{\\text{yaw}} = \\|\\hat{\\psi} - \\psi^*\\|_2^2$（及可选 Fig. 3 潜特征对齐损失）；
   - 采用分段截断反向传播（Truncated BPTT）与三阶段 `Warmup -> Trajectory DAgger -> Pure Student` 课程，使 `11.19M` 参数的 18 层脉冲 ResNet（`T=4`）在单张 15 GB 显存 GPU 上高效无 OOM 收敛。
"""

import json
import math
import random
import time
from contextlib import nullcontext

from graduation.methods.es_parkour.teacher import Teacher
from graduation.methods.wmp.rollout import frozen_wmp
from graduation.sim.wmp import make_visual_env


def _scheduled_lr(base_lr, min_lr, step_idx, total_steps, schedule="constant"):
    if schedule != "cosine" or total_steps <= 1:
        return float(base_lr)
    progress = min(max(step_idx / max(total_steps - 1, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (base_lr - min_lr) * cosine)


def _find_latest_checkpoint(out_dir, prefix="student"):
    import torch

    candidates = sorted(out_dir.glob(f"{prefix}_*.pt"))
    if (out_dir / f"{prefix}.pt").is_file():
        candidates.append(out_dir / f"{prefix}.pt")
    best_iter, best_path = -1, None
    for path in candidates:
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            it = int(saved.get("iteration", -1))
            if it > best_iter:
                best_iter, best_path = it, path
        except Exception:
            continue
    return best_path


def run(args):
    import numpy as np
    import torch
    from torch import nn
    from torch.distributions import Normal
    from torch.nn import functional as F

    from graduation.evaluation.energy import SynapticMeter
    from graduation.evaluation.episodes import CourseEpisodes
    from graduation.methods.es_parkour.student import ESStudent, es_spike_inputs
    from graduation.methods.es_parkour.task import course_waypoints, heading_error
    from graduation.methods.wmp.teacher import FrozenWMP
    from graduation.rl.ppo import ppo_update, returns
    from graduation.sensors.events import event_frame
    from graduation.sim.event_camera import EventCamera

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    console_path = args.out / "console.log"

    flow_mode = getattr(args, "flow_mode", "random")
    capture_outcomes = args.mode in ("teacher", "distill", "eval")
    env, adapter, _ = make_visual_env(
        args, reward_profile=args.reward_profile, capture_outcomes=capture_outcomes
    )
    try:
        observation, _ = adapter.reset()
        core = env.core
        period = core.cfg.depth.update_interval
        proprio_dim = 44
        scan_dim = core.height_dim
        actions = core.num_actions
        waypoints = course_waypoints(core)
        widths = list(env.terrain.column_types) if env.terrain is not None else ["flat"]
        goal_distance = float(getattr(args, "goal_distance", 3.0))

        def observations(priv_extra_dim=0, *, use_stripped_yaw=False):
            offset = core.privileged_dim
            local = core.obs_buf[:, offset:-scan_dim]
            # Retain body observation and linear velocity commands; yaw channel local[:, 8:9] is predicted from vision.
            proprio = torch.cat((local[:, :8], local[:, 9:]), dim=-1)
            heading = heading_error(core, waypoints)[:, None]
            # Match extreme-parkour/on_policy_runner.py:262: WMP consumes local[:, 8:9], whereas ParkourCore uses heading.
            target_yaw = local[:, 8:9] if use_stripped_yaw else heading
            scan = core.obs_buf[:, -scan_dim:]
            if priv_extra_dim > 0:
                extra = core.obs_buf[:, :priv_extra_dim]
                return proprio, target_yaw, torch.cat((extra, scan, heading), dim=1)
            return proprio, target_yaw, torch.cat((scan, heading), dim=1)

        def legacy_events():
            near, far = core.cfg.depth.near_clip, core.cfg.depth.far_clip
            depth = (core.depth_buffer[:, -1] + 0.5) * (far - near) + near
            return event_frame(depth, threshold=args.threshold)

        if args.mode == "wmp-events":
            report = frozen_wmp(args, env, adapter, observation, legacy_events)
        elif args.mode == "teacher":
            resume_path = args.checkpoint
            if resume_path is None and getattr(args, "resume_auto", False):
                resume_path = _find_latest_checkpoint(args.out, prefix="teacher")
            if args.mode in ("teacher", "distill"):
                from graduation.rl.amp_manifest import save_manifest
                save_manifest(args.out, "a1", args.mode, None, [], resume_path)
            saved = torch.load(resume_path, map_location=env.device, weights_only=True) if resume_path else None
            init_saved = (
                torch.load(args.init_from, map_location=env.device, weights_only=True)
                if (saved is None and getattr(args, "init_from", None))
                else None
            )

            paper_teacher = bool(getattr(args, "paper_teacher", False))
            max_log_std = float(getattr(args, "max_log_std", 2.0))
            if saved and "teacher_config" in saved:
                teacher_config = dict(saved["teacher_config"])
            elif init_saved and "teacher_config" in init_saved:
                teacher_config = dict(init_saved["teacher_config"])
            elif paper_teacher:
                teacher_config = {
                    "priv_extra_dim": int(core.privileged_dim),
                    "scan_widths": [128, 64, 32],
                    "priv_widths": [64, 20],
                    "actor_widths": [512, 256, 128],
                    "critic_widths": [512, 256, 128],
                    "scan_out_tanh": True,
                    "init_log_std": min(0.0, max_log_std),
                }
            else:
                teacher_config = {}

            priv_extra_dim = int(teacher_config.get("priv_extra_dim", 0))
            teacher = Teacher(proprio_dim, scan_dim, actions, **teacher_config).to(env.device)
            teacher_lr = float(getattr(args, "teacher_lr", None) or 3e-4)
            optimizer = torch.optim.Adam(teacher.parameters(), lr=teacher_lr)
            completed = 0
            if saved:
                teacher.load_state_dict(saved["teacher"])
                optimizer.load_state_dict(saved["optimizer"])
                completed = int(saved.get("iteration", 0))
            elif init_saved:
                teacher.load_state_dict(init_saved["teacher"])

            total_target_iters = (
                int(args.total_iterations)
                if getattr(args, "total_iterations", None) is not None
                else completed + args.iterations
            )
            run_iters = (
                max(0, total_target_iters - completed)
                if getattr(args, "total_iterations", None) is not None
                else args.iterations
            )
            ppo_epochs = int(getattr(args, "ppo_epochs", 4))
            ppo_minibatches = int(getattr(args, "ppo_minibatches", 4))
            ppo_microbatch = getattr(args, "ppo_microbatch", None)
            desired_kl = getattr(args, "desired_kl", None)
            entropy_coef = float(getattr(args, "entropy_coef", 0.01))
            max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))
            checkpoint_interval = int(getattr(args, "checkpoint_interval", 0))

            actor_params = list(teacher.scan.parameters()) + list(teacher.actor.parameters())
            if teacher.priv_encoder is not None:
                actor_params += list(teacher.priv_encoder.parameters())
            critic_params = list(teacher.critic.parameters())

            report = {"preset": getattr(args, "preset", None), "teacher_config": teacher_config, "updates": []}
            for iteration in range(completed, completed + run_iters):
                t0 = time.perf_counter()
                terrain_id = core.terrain_types if env.terrain is not None else torch.zeros_like(core.terrain_levels)
                ep_tracker = CourseEpisodes(core.root_states[:, 0], terrain_id, core.terrain_levels, widths, goal_distance)
                trajectory = []
                fwd_speeds = []
                with torch.no_grad():
                    for _ in range(args.steps):
                        prop, _, privileged = observations(priv_extra_dim)
                        old = teacher.value(prop, privileged).squeeze(-1)
                        mu = teacher.mean(prop, privileged)
                        sigma = teacher.log_std.clamp(-5, max_log_std).exp().expand_as(mu)
                        distribution = Normal(mu, sigma)
                        action = distribution.sample()
                        target_speed = core.commands[:, 0].clone()
                        _, _, reward, done, info, *_ = adapter.step(action)
                        fwd_speeds.append(float(env.transition_speed.mean()))
                        terrain_id = core.terrain_types if env.terrain is not None else torch.zeros_like(core.terrain_levels)
                        ep_tracker.advance(
                            env.transition_x,
                            target_speed - env.transition_speed,
                            torch.ones_like(done, dtype=torch.bool),
                            env.transition_failed,
                            done,
                            core.root_states[:, 0],
                            terrain_id,
                            core.terrain_levels,
                        )
                        next_prop, _, next_privileged = observations(priv_extra_dim)
                        next_val_raw = teacher.value(next_prop, next_privileged).squeeze(-1)
                        time_outs = info.get("time_outs", torch.zeros_like(done)) if isinstance(info, dict) else torch.zeros_like(done)
                        # Bootstrap timeouts from pre-reset value estimate; zero out true fall terminations.
                        next_value = torch.where(done, torch.where(time_outs, old, torch.zeros_like(old)), next_val_raw)
                        trajectory.append(
                            (
                                prop,
                                privileged,
                                action,
                                distribution.log_prob(action).sum(-1),
                                old,
                                reward.clone(),
                                next_value,
                                done.clone(),
                                mu,
                                sigma,
                            )
                        )
                prop, prv, action, logp, old, rewards, nxt, done, mu_t, sigma_t = map(torch.stack, zip(*trajectory))
                target, advantage = returns(rewards, old, nxt, done)
                loss, ppo_metrics = ppo_update(
                    teacher.mean,
                    teacher.value,
                    teacher.log_std,
                    optimizer,
                    tuple(t.flatten(0, 1) for t in (prop, prv, action, logp, old, target, advantage)),
                    epochs=ppo_epochs,
                    minibatches=ppo_minibatches,
                    microbatch=ppo_microbatch,
                    old_mu=mu_t.flatten(0, 1),
                    old_sigma=sigma_t.flatten(0, 1),
                    desired_kl=desired_kl,
                    lr_min=1e-5,
                    lr_max=5e-3,
                    max_grad_norm=max_grad_norm,
                    actor_params=actor_params,
                    critic_params=critic_params,
                    std_params=[teacher.log_std],
                    return_metrics=True,
                    entropy_coef=entropy_coef,
                    max_log_std=max_log_std,
                )
                ep_rows = ep_tracker.finish()
                n_speed = sum(r["speed_sq_error"] for r in ep_rows)
                n_speed_cnt = sum(r["speed_samples"] for r in ep_rows)
                n_fin = sum(r["completed"] for r in ep_rows)
                n_suc = sum(r["success"] for r in ep_rows)
                row = {
                    "iteration": iteration + 1,
                    "ppo_loss": loss,
                    "mean_reward": float(rewards.mean()),
                    "reward_std": float(rewards.std(unbiased=False)),
                    "forward_vel_mps": float(np.mean(fwd_speeds)),
                    "tracking_rmse_mps": (n_speed / n_speed_cnt) ** 0.5 if n_speed_cnt else None,
                    "terrain_level": float(core.terrain_levels.float().mean()) if env.terrain is not None else None,
                    "finished_episodes": n_fin,
                    "success_rate": (n_suc / n_fin) if n_fin else None,
                    "falls": sum(r["fall"] for r in ep_rows),
                    "learning_rate": ppo_metrics["learning_rate"],
                    "explained_variance": ppo_metrics["explained_variance"],
                    "ppo_kl_mean": ppo_metrics["ppo_kl_mean"],
                    "action_std_mean": float(teacher.log_std.detach().clamp(-5, max_log_std).exp().mean()),
                    "iteration_seconds": round(time.perf_counter() - t0, 3),
                }
                report["updates"].append(row)
                line = repr(row)
                print(line, flush=True)
                with console_path.open("a", encoding="utf-8") as cf:
                    cf.write(line + "\n")
                if checkpoint_interval > 0 and (iteration + 1) % checkpoint_interval == 0:
                    torch.save(
                        {
                            "teacher": teacher.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "teacher_config": teacher_config,
                            "iteration": iteration + 1,
                        },
                        args.out / f"teacher_{iteration + 1:06d}.pt",
                    )
            final_iter = completed + run_iters
            torch.save(
                {
                    "teacher": teacher.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "teacher_config": teacher_config,
                    "iteration": final_iter,
                },
                args.out / "teacher.pt",
            )
            report["iteration"] = final_iter
        else:
            is_distill = args.mode == "distill"
            wmp_teacher = None
            scandots_teacher = None
            scandots_priv_extra = 0
            teacher_feat_dim = 32
            if is_distill:
                teacher_type = getattr(args, "teacher_type", "auto")
                if teacher_type == "auto":
                    peek = torch.load(args.teacher, map_location="cpu", weights_only=False)
                    teacher_type = "scandots" if "teacher" in peek else "wmp"
                    del peek
                if teacher_type == "wmp":
                    wmp_teacher = FrozenWMP(args.teacher, env, adapter, args.out, lightweight=True)
                    teacher_feat_dim = int(wmp_teacher.wm_latent_size)
                else:
                    t_saved = torch.load(args.teacher, map_location=env.device, weights_only=True)
                    t_cfg = t_saved.get("teacher_config", {})
                    scandots_priv_extra = int(t_cfg.get("priv_extra_dim", 0))
                    scandots_teacher = Teacher(proprio_dim, scan_dim, actions, **t_cfg).to(env.device)
                    scandots_teacher.load_state_dict(t_saved["teacher"])
                    scandots_teacher.eval().requires_grad_(False)
                    teacher_feat_dim = int(scandots_teacher.scan_latent_dim)

            # Match eval_visual.py pure FP32 Conv2d/Linear arithmetic after FrozenWMP signature check.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

            resume_path = args.checkpoint
            if resume_path is None and is_distill and getattr(args, "resume_auto", False):
                resume_path = _find_latest_checkpoint(args.out, prefix="student")
            if args.mode in ("teacher", "distill"):
                from graduation.rl.amp_manifest import save_manifest
                save_manifest(args.out, "a1", args.mode, None, [], resume_path)
            saved = torch.load(resume_path, map_location=env.device, weights_only=True) if resume_path else None
            init_saved = (
                torch.load(args.init_from, map_location=env.device, weights_only=True)
                if (saved is None and is_distill and getattr(args, "init_from", None))
                else None
            )

            if saved:
                channels = int(saved["base_channels"])
                student_config = dict(saved.get("student_config", {}))
            elif init_saved:
                channels = int(init_saved["base_channels"])
                student_config = dict(init_saved.get("student_config", {}))
            else:
                channels = int(args.base_channels)
                student_config = {
                    "normalization": args.student_normalization,
                    "threshold": float(args.student_threshold),
                    "residual": args.student_residual,
                }
                if int(getattr(args, "student_latent", 64)) != 64:
                    student_config["latent"] = int(args.student_latent)
                if int(getattr(args, "student_ticks", 4)) != 4:
                    student_config["ticks"] = int(args.student_ticks)
                actor_w = [int(w) for w in getattr(args, "actor_widths", (512, 256, 128))]
                if actor_w != [512, 256, 128]:
                    student_config["actor_widths"] = actor_w
                if not bool(getattr(args, "static_stem", True)):
                    student_config["static_stem"] = False
                if not bool(getattr(args, "static_actor_first", True)):
                    student_config["static_actor_first"] = False

            student = ESStudent(proprio_dim, actions, base=channels, **student_config).to(env.device)
            feat_weight = float(getattr(args, "feat_weight", 0.0))
            feat_proj = (
                nn.Linear(student.fuse.hidden_size, teacher_feat_dim).to(env.device)
                if (is_distill and feat_weight > 0.0)
                else None
            )
            params = list(student.parameters()) + (list(feat_proj.parameters()) if feat_proj is not None else [])
            optimizer = torch.optim.Adam(params, lr=args.lr)

            completed = 0
            if saved:
                student.load_state_dict(saved["student"])
                if feat_proj is not None and "feat_proj" in saved:
                    feat_proj.load_state_dict(saved["feat_proj"])
                if is_distill and "optimizer" in saved:
                    optimizer.load_state_dict(saved["optimizer"])
                completed = int(saved.get("iteration", 0))
            elif init_saved:
                student.load_state_dict(init_saved["student"])
                if feat_proj is not None and "feat_proj" in init_saved:
                    feat_proj.load_state_dict(init_saved["feat_proj"])

            meter = None
            if not is_distill:
                student.eval().requires_grad_(False)
                if args.energy:
                    meter = SynapticMeter(student, es_spike_inputs(student), event_inputs={"stem"})

            camera = EventCamera(env, threshold=args.threshold, seed=args.seed, flow_mode=flow_mode)
            memory = torch.zeros(args.num_envs, student.fuse.hidden_size, device=env.device)

            total_target_iters = (
                int(args.total_iterations)
                if (is_distill and getattr(args, "total_iterations", None) is not None)
                else completed + (args.iterations if is_distill else 1)
            )
            run_iters = (
                max(0, total_target_iters - completed)
                if (is_distill and getattr(args, "total_iterations", None) is not None)
                else (args.iterations if is_distill else 1)
            )
            dagger_iters = int(getattr(args, "dagger_iterations", 0))
            dagger_mode = getattr(args, "dagger_mode", "step")
            bptt_steps = int(getattr(args, "bptt_steps", 0) or args.steps)
            bptt_steps = max(1, min(bptt_steps, args.steps))
            step_per_chunk = bool(getattr(args, "step_per_chunk", False))
            lr_schedule = getattr(args, "lr_schedule", "constant")
            min_lr = float(getattr(args, "min_lr", args.lr))
            max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))
            yaw_weight = float(getattr(args, "yaw_weight", 1.0))
            mts_threshold = float(getattr(args, "mts_threshold", 0.0))
            calibration_interval = max(1, int(getattr(args, "calibration_interval", 10)))
            checkpoint_interval = int(getattr(args, "checkpoint_interval", 0))
            diagnostics_interval = max(1, int(getattr(args, "diagnostics_interval", 10)))

            probe_inputs = None
            probe_has_events = False
            saved_event_npy = False
            last_frame = None
            last_prop = None
            obs = observation
            global_step = 0

            report = {
                "preset": getattr(args, "preset", None),
                "teacher_type": ("wmp" if wmp_teacher is not None else "scandots") if is_distill else None,
                "flow_mode": flow_mode,
                "base_channels": channels,
                "student_params": int(sum(p.numel() for p in student.parameters())),
                "bptt_steps": bptt_steps if is_distill else None,
                "step_per_chunk": step_per_chunk if is_distill else None,
                "dagger_mode": dagger_mode if is_distill else None,
                "mts_threshold": mts_threshold if is_distill else None,
                "yaw_weight": yaw_weight if is_distill else None,
                "feat_weight": feat_weight if is_distill else None,
                "updates": [],
                "resets": 0,
                "event_frames": 0,
                "spike_pixels": 0,
                "student_config": student_config,
            }

            with meter if meter else nullcontext():
                for offset_iter in range(run_iters):
                    iteration = completed + offset_iter
                    t0 = time.perf_counter()
                    if is_distill:
                        current_lr = _scheduled_lr(args.lr, min_lr, iteration, max(total_target_iters, 1), lr_schedule)
                        for group in optimizer.param_groups:
                            group["lr"] = current_lr
                        if iteration < args.warmup_iterations:
                            phase = "teacher_rollout"
                            teacher_prob = 1.0
                        elif dagger_iters > 0 and iteration < args.warmup_iterations + dagger_iters:
                            phase = "dagger_rollout"
                            progress = (iteration - args.warmup_iterations + 1) / dagger_iters
                            teacher_prob = max(0.0, 1.0 - progress)
                        else:
                            phase = "student_rollout"
                            teacher_prob = 0.0
                    else:
                        current_lr = 0.0
                        phase = "eval"
                        teacher_prob = 0.0

                    record_diag = is_distill and (
                        ((iteration + 1) % diagnostics_interval == 0)
                        or (offset_iter == 0)
                        or (offset_iter + 1 == run_iters)
                    )
                    stem_before = student.stem.weight.detach().clone() if is_distill else None
                    actor_before = student.actor[0].weight.detach().clone() if is_distill else None

                    terrain_id = core.terrain_types if env.terrain is not None else torch.zeros_like(core.terrain_levels)
                    ep_tracker = CourseEpisodes(core.root_states[:, 0], terrain_id, core.terrain_levels, widths, goal_distance)

                    if is_distill:
                        optimizer.zero_grad(set_to_none=True)
                    env_teacher_mask = (
                        torch.rand((args.num_envs, 1), device=env.device) < teacher_prob
                        if (is_distill and dagger_mode == "env" and 0.0 < teacher_prob < 1.0)
                        else None
                    )

                    chunk_losses = []
                    grad_norms = []
                    act_vals, yaw_vals, feat_vals, mts_fracs = [], [], [], []
                    step_rewards, fwd_speeds = [], []
                    vis_rates_acc, actor_rates_acc, actor_silent_acc = [], [], []
                    iter_pixels = 0
                    iter_resets = 0

                    for step_in_iter in range(args.steps):
                        due = global_step % period == 0
                        prop, heading, privileged = observations(
                            scandots_priv_extra, use_stripped_yaw=(wmp_teacher is not None and waypoints is None)
                        )
                        last_prop = prop

                        target_action = None
                        target_feat = None
                        if is_distill:
                            with torch.no_grad():
                                if wmp_teacher is not None:
                                    t_out = wmp_teacher.act_with_targets(obs, global_step)
                                    target_action = t_out["action"]
                                    target_feat = t_out["wm_latent"]
                                else:
                                    target_action = scandots_teacher.mean(prop, privileged)
                                    target_feat = scandots_teacher.scan_features(privileged)

                        if due:
                            frame = camera.capture()
                            last_frame = frame
                            has_ev = bool(frame.any())
                            if not saved_event_npy and (has_ev or global_step >= period):
                                np.save(args.out / "event_frame.npy", frame[0].cpu().numpy())
                                saved_event_npy = True
                            if args.visual_response_probe and (probe_inputs is None or (not probe_has_events and has_ev)):
                                probe_inputs = (frame.detach().clone(), prop.detach().clone(), memory.detach().clone())
                                probe_has_events = has_ev
                            if record_diag:
                                memory, b_rates = student.observe(frame, prop, memory, return_stats=True)
                                vis_rates_acc.append(b_rates)
                            else:
                                memory = student.observe(frame, prop, memory)
                            px = int(frame.sum())
                            iter_pixels += px
                            report["event_frames"] += args.num_envs
                            report["spike_pixels"] += px

                        yaw_override = None
                        if is_distill and mts_threshold > 0.0:
                            with torch.no_grad():
                                yaw_det = student.direction(memory)
                                accurate = (yaw_det - heading).abs() < mts_threshold
                                yaw_override = torch.where(accurate, yaw_det, heading)
                                mts_fracs.append(float(accurate.float().mean()))

                        if record_diag:
                            action, predicted_heading, a_rates, a_silent = student(
                                prop, memory, yaw_override=yaw_override, return_stats=True
                            )
                            actor_rates_acc.append(a_rates)
                            actor_silent_acc.append(a_silent)
                        else:
                            action, predicted_heading = student(prop, memory, yaw_override=yaw_override)

                        if is_distill:
                            act_loss = F.mse_loss(action, target_action.detach())
                            yaw_loss = F.mse_loss(predicted_heading, heading.detach())
                            step_total = act_loss + yaw_weight * yaw_loss
                            act_vals.append(float(act_loss.detach()))
                            yaw_vals.append(float(yaw_loss.detach()))
                            if feat_proj is not None and due and target_feat is not None:
                                f_loss = F.mse_loss(feat_proj(memory), target_feat.detach())
                                step_total = step_total + feat_weight * f_loss
                                feat_vals.append(float(f_loss.detach()))
                            chunk_losses.append(step_total)

                            if teacher_prob >= 1.0:
                                executed = target_action
                            elif teacher_prob <= 0.0:
                                executed = action.detach()
                            elif env_teacher_mask is not None:
                                executed = torch.where(env_teacher_mask, target_action, action.detach())
                            else:
                                mask = torch.rand((args.num_envs, 1), device=env.device) < teacher_prob
                                executed = torch.where(mask, target_action, action.detach())
                        else:
                            executed = action.detach()

                        if not torch.isfinite(executed).all():
                            raise RuntimeError("Nonfinite inference action")

                        target_speed = core.commands[:, 0].clone()
                        obs, _, step_rew, done, *_ = adapter.step(executed.detach())
                        if wmp_teacher is not None:
                            wmp_teacher.advance(executed.detach(), done)

                        step_rewards.append(float(step_rew.detach().mean()))
                        fwd_speeds.append(float(env.transition_speed.mean()))
                        terrain_id = core.terrain_types if env.terrain is not None else torch.zeros_like(core.terrain_levels)
                        ep_tracker.advance(
                            env.transition_x,
                            target_speed - env.transition_speed,
                            torch.ones_like(done, dtype=torch.bool),
                            env.transition_failed,
                            done,
                            core.root_states[:, 0],
                            terrain_id,
                            core.terrain_levels,
                        )

                        if env_teacher_mask is not None and bool(done.any()):
                            new_mask = torch.rand((args.num_envs, 1), device=env.device) < teacher_prob
                            env_teacher_mask = torch.where(done[:, None], new_mask, env_teacher_mask)
                        memory = memory * (~done[:, None])
                        camera.reset(done)
                        d_cnt = int(done.sum())
                        iter_resets += d_cnt
                        report["resets"] += d_cnt
                        global_step += 1

                        if is_distill and (
                            (step_in_iter + 1) % bptt_steps == 0 or (step_in_iter + 1) == args.steps
                        ):
                            if step_per_chunk:
                                chunk_obj = torch.stack(chunk_losses).mean()
                                chunk_obj.backward()
                                grad_norms.append(
                                    float(nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True))
                                )
                                optimizer.step()
                                optimizer.zero_grad(set_to_none=True)
                            else:
                                chunk_obj = torch.stack(chunk_losses).sum() / args.steps
                                chunk_obj.backward()
                            chunk_losses.clear()
                            memory = memory.detach()

                    if not saved_event_npy and last_frame is not None:
                        np.save(args.out / "event_frame.npy", last_frame[0].cpu().numpy())
                        saved_event_npy = True

                    if is_distill:
                        if step_per_chunk:
                            grad_val = float(np.mean(grad_norms)) if grad_norms else 0.0
                        else:
                            grad_val = float(nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True))
                            optimizer.step()

                        if (
                            student.normalization == "care"
                            and (iteration + 1) % calibration_interval == 0
                            and last_frame is not None
                            and last_prop is not None
                        ):
                            with torch.no_grad():
                                cal_mem = student.observe(last_frame, last_prop, memory.detach(), statistics="calibrate")
                                student(last_prop, cal_mem, statistics="calibrate")
                                student.commit_norms()

                        memory = memory.detach()
                        ep_rows = ep_tracker.finish()
                        n_speed = sum(r["speed_sq_error"] for r in ep_rows)
                        n_speed_cnt = sum(r["speed_samples"] for r in ep_rows)
                        n_fin = sum(r["completed"] for r in ep_rows)
                        n_suc = sum(r["success"] for r in ep_rows)
                        row = {
                            "iteration": iteration + 1,
                            "phase": phase,
                            "teacher_prob": round(float(teacher_prob), 4),
                            "lr": round(current_lr, 7),
                            "action_mse": float(np.mean(act_vals)),
                            "yaw_mse": float(np.mean(yaw_vals)),
                            "feat_mse": float(np.mean(feat_vals)) if feat_vals else None,
                            "mts_self_fraction": round(float(np.mean(mts_fracs)), 4) if mts_fracs else None,
                            "mean_task_reward": float(np.mean(step_rewards)),
                            "forward_vel_mps": float(np.mean(fwd_speeds)),
                            "tracking_rmse_mps": (n_speed / n_speed_cnt) ** 0.5 if n_speed_cnt else None,
                            "terrain_level": float(core.terrain_levels.float().mean()) if env.terrain is not None else None,
                            "finished_episodes": n_fin,
                            "success_rate": (n_suc / n_fin) if n_fin else None,
                            "falls": sum(r["fall"] for r in ep_rows),
                            "resets": iter_resets,
                            "active_event_pixels": iter_pixels,
                            "gradient_norm": grad_val,
                            "stem_weight_max_change": float((student.stem.weight.detach() - stem_before).abs().max()),
                            "actor_weight_max_change": float((student.actor[0].weight.detach() - actor_before).abs().max()),
                            "iteration_seconds": round(time.perf_counter() - t0, 3),
                        }
                        if record_diag:
                            if vis_rates_acc:
                                row["vision_block_firing_rates"] = [
                                    round(float(x), 4) for x in np.mean(vis_rates_acc, axis=0)
                                ]
                            if actor_rates_acc:
                                row["actor_firing_rates"] = [
                                    round(float(x), 4) for x in np.mean(actor_rates_acc, axis=0)
                                ]
                                row["actor_silent_ratios"] = [
                                    round(float(x), 4) for x in np.mean(actor_silent_acc, axis=0)
                                ]
                        report["updates"].append(row)
                        line = repr(row)
                        print(line, flush=True)
                        with console_path.open("a", encoding="utf-8") as cf:
                            cf.write(line + "\n")

                        if checkpoint_interval > 0 and (iteration + 1) % checkpoint_interval == 0:
                            payload = {
                                "student": student.state_dict(),
                                "optimizer": optimizer.state_dict(),
                                "base_channels": channels,
                                "student_config": student_config,
                                "iteration": iteration + 1,
                            }
                            if feat_proj is not None:
                                payload["feat_proj"] = feat_proj.state_dict()
                            torch.save(payload, args.out / f"student_{iteration + 1:06d}.pt")

            if probe_inputs is not None:
                report["visual_response"] = student.visual_response(*probe_inputs)

            if is_distill:
                final_iter = completed + run_iters
                payload = {
                    "student": student.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "base_channels": channels,
                    "student_config": student_config,
                    "iteration": final_iter,
                }
                if feat_proj is not None:
                    payload["feat_proj"] = feat_proj.state_dict()
                torch.save(payload, args.out / "student.pt")
                report["iteration"] = final_iter

                if getattr(args, "energy", False) and last_frame is not None and last_prop is not None:
                    student.eval()
                    e_mem = torch.zeros(args.num_envs, student.fuse.hidden_size, device=env.device)
                    e_meter = SynapticMeter(student, es_spike_inputs(student), event_inputs={"stem"})
                    e_steps = max(period * 2, 10)
                    with torch.no_grad(), e_meter:
                        for s in range(e_steps):
                            if s % period == 0:
                                e_mem = student.observe(last_frame, last_prop, e_mem)
                            student(last_prop, e_mem)
                    report["energy"] = e_meter.report(args.num_envs * e_steps, 1 / env.step_dt)
            elif meter:
                report["energy"] = meter.report(args.steps * args.num_envs, 1 / env.step_dt)

        report.update(
            mode=args.mode,
            status="passed",
            terrain=args.terrain,
            seed=args.seed,
            num_envs=args.num_envs,
            steps=args.steps,
            policy_hz=1 / env.step_dt,
            event_hz=1 / (period * env.step_dt),
            reward_profile=args.reward_profile,
        )
        (args.out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            "VALIDATION",
            {k: v for k, v in report.items() if k not in ("updates", "energy", "visual_response")},
            flush=True,
        )
    finally:
        env.close()
