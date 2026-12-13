"""Closed-loop online distillation and scheduled DAgger training loop for Event-Spiking-WMP.

Trains `EventSpikingWMP` students against a frozen `FrozenWMP` DreamerV3 teacher on parallel
Isaac Lab visual courses using truncated BPTT, scheduled teacher-to-student rollout mixing
(DAgger), multi-tick event blackout augmentation, firing-rate regularization, and periodic
CaRe-BN population recalibration.

--- [教学导读：ES-WMP 在线闭环蒸馏三大阶段（Warmup -> DAgger -> Pure Student）】 ---
如果只用离线录制好的 Teacher 轨迹做纯行为克隆（Behavior Cloning），一旦 Student 部署时稍微偏离中心线 5cm，
看到的事件画面脱离训练集分布，误差就会滚雪球导致掉沟（Compounding Error）！因此本训练流程采用三段式在线闭环课程：
1. **阶段一：教师引导预热（`0 .. warmup_iterations`）**：由 Teacher 动作驱动物理环境前进，让脉冲视觉与 `GRSN` 先在健康的跨障轨迹上快速对齐潜空间表征（`world_weight` + `cosine_weight` + `deter_aux_weight`）；
2. **阶段二：平滑切换在线纠偏（DAgger，`warmup .. warmup + dagger_iterations`）**：按线性衰减概率把环境控制权逐步交给 Student 自己走，但每一步仍实时查询 Teacher 在当前真实偏航状态下“应该怎么救回来”的最优动作作为监督标签！
3. **阶段三：全闭环学生自驾微调（后续轮次）**：100% 由 Student 动作驱动环境，配合优势加权动作蒸馏（`rew_adv_weight`）、发放率稀疏正则（`fr_target=0.20`）以及连续多帧随机视觉黑障（`event_dropout_prob`），锤炼极限抗干扰与静止记忆锁定能力。
"""

import json
import math
import random
import time
from contextlib import nullcontext

from graduation.sim.wmp import make_visual_env


def _scheduled_lr(base_lr, min_lr, step_idx, total_steps, schedule="constant"):
    if schedule != "cosine" or total_steps <= 1:
        return float(base_lr)
    progress = min(max(step_idx / max(total_steps - 1, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (base_lr - min_lr) * cosine)


def _find_latest_checkpoint(out_dir):
    candidates = sorted(out_dir.glob("student_*.pt"))
    if (out_dir / "student.pt").is_file():
        candidates.append(out_dir / "student.pt")
    best_iter, best_path = -1, None
    import torch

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
    from torch.nn import functional as F

    from graduation.evaluation.energy import SynapticMeter
    from graduation.evaluation.episodes import CourseEpisodes
    from graduation.methods.es_parkour.task import course_waypoints, heading_error
    from graduation.methods.es_wmp.student import EventSpikingWMP, distillation_losses
    from graduation.methods.wmp.teacher import FrozenWMP
    from graduation.sim.a1_observations import body_observation
    from graduation.sim.event_camera import EventCamera

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    console_path = args.out / "console.log"

    flow_mode = getattr(args, "flow_mode", "random")
    env, adapter, _ = make_visual_env(args, capture_outcomes=True)
    try:
        obs, _ = adapter.reset()
        core = env.core
        waypoints = course_waypoints(core)
        teacher = FrozenWMP(args.teacher, env, adapter, args.out)
        # Use FP32 for the student so that nearest-threshold spikes match after BN fusion.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        prop_dim = body_observation(env, obs).shape[-1]

        arch = getattr(args, "arch", "legacy")
        dual_rate = bool(getattr(args, "dual_rate", False))
        deter_aux_weight = float(getattr(args, "deter_aux_weight", 0.0))
        yaw_weight = float(getattr(args, "yaw_weight", 0.0))
        prop_weight = float(getattr(args, "prop_weight", 0.0))
        vel_weight = float(getattr(args, "vel_weight", 0.0))
        rew_adv_weight = float(getattr(args, "rew_adv_weight", 0.0))
        smoothness_weight = float(getattr(args, "smoothness_weight", 0.0))
        fr_reg_weight = float(getattr(args, "fr_reg_weight", 0.0))
        fr_target = float(getattr(args, "fr_target", 0.20))

        if arch == "legacy" and not dual_rate:
            config = dict(
                proprio_dim=prop_dim,
                latent_dim=teacher.latent_size,
                actions=adapter.num_actions,
                memory_width=args.memory_width,
                memory=args.memory,
                channels=tuple(args.channels),
                normalization=args.normalization,
            )
            grsn_threshold = getattr(args, "grsn_threshold", 1.0)
            if grsn_threshold != 1.0:
                config["grsn_threshold"] = float(grsn_threshold)
        else:
            config = dict(
                proprio_dim=prop_dim,
                latent_dim=teacher.latent_size,
                actions=adapter.num_actions,
                memory_width=args.memory_width,
                memory=args.memory,
                channels=tuple(args.channels),
                normalization=args.normalization,
                grsn_threshold=float(getattr(args, "grsn_threshold", 0.60)),
                arch=arch,
                vision_ticks=int(getattr(args, "vision_ticks", 2)),
                vision_threshold=float(getattr(args, "vision_threshold", 0.5)),
                vision_surrogate=getattr(args, "vision_surrogate", "atan"),
                spatial_grid=int(getattr(args, "spatial_grid", 4)),
                dual_rate=dual_rate,
                wm_latent_dim=int(getattr(args, "wm_latent_dim", teacher.wm_latent_size)),
                prop_latent_dim=int(getattr(args, "prop_latent_dim", teacher.prop_latent_size)),
                prop_memory=getattr(args, "prop_memory", "grsn"),
                prop_memory_width=int(getattr(args, "prop_memory_width", 64)),
                actor_input_mode=getattr(args, "actor_input_mode", "full"),
                actor_widths=tuple(getattr(args, "actor_widths", (256, 128))),
                actor_population=int(getattr(args, "actor_population", 10)),
                actor_ticks=int(getattr(args, "actor_ticks", 8)),
                actor_norm=getattr(args, "actor_norm", "none"),
                actor_readout_mode=getattr(args, "actor_readout_mode", "nlif"),
                actor_surrogate=getattr(args, "actor_surrogate", "rect"),
                actor_threshold=float(getattr(args, "actor_threshold", 0.5)),
                aux_deter_head=deter_aux_weight > 0.0,
                aux_yaw_head=yaw_weight > 0.0,
            )
            if bool(getattr(args, "event_gated_vision", False)):
                config["event_gated_vision"] = True

        resume_path = args.resume
        if resume_path is None and getattr(args, "resume_auto", False):
            resume_path = _find_latest_checkpoint(args.out)

        from graduation.rl.amp_manifest import save_manifest
        save_manifest(args.out, "a1", "event_student", None, [], resume_path,
                      teacher=str(args.teacher), role="frozen teacher, no student AMP")
        saved = torch.load(resume_path, map_location=env.device, weights_only=True) if resume_path else None
        if saved and saved["config"] != config:
            raise ValueError("Resume requires the saved student architecture")

        student = EventSpikingWMP(**config).to(env.device)
        optimizer = torch.optim.AdamW(
            student.parameters(),
            lr=args.lr,
            weight_decay=float(getattr(args, "weight_decay", 1e-4 if dual_rate else 0.0)),
        )
        completed = 0
        if saved:
            student.load_state_dict(saved["student"])
            optimizer.load_state_dict(saved["optimizer"])
            completed = int(saved["iteration"])
        elif getattr(args, "init_from", None):
            init_saved = torch.load(args.init_from, map_location=env.device, weights_only=True)
            if init_saved["config"] != config:
                raise ValueError("init_from requires matching student architecture")
            student.load_state_dict(init_saved["student"])

        camera = EventCamera(env, threshold=args.threshold, seed=args.seed, flow_mode=flow_mode)
        state, visual = student.initial(args.num_envs)
        prev_action = torch.zeros(args.num_envs, adapter.num_actions, device=env.device)
        prev_valid = torch.zeros(args.num_envs, dtype=torch.bool, device=env.device)

        total_target_iters = (
            int(args.total_iterations)
            if getattr(args, "total_iterations", None) is not None
            else completed + args.iterations
        )
        run_iters = max(0, total_target_iters - completed) if getattr(args, "total_iterations", None) is not None else args.iterations
        dagger_iters = int(getattr(args, "dagger_iterations", 0))
        dagger_mode = getattr(args, "dagger_mode", "step")
        step_per_chunk = bool(getattr(args, "step_per_chunk", False))
        event_dropout_prob = float(getattr(args, "event_dropout_prob", 0.0))
        event_dropout_ticks = max(1, int(getattr(args, "event_dropout_ticks", 3)))
        blackout_left = torch.zeros(args.num_envs, dtype=torch.long, device=env.device)
        bptt_steps = int(getattr(args, "bptt_steps", 0) or args.rollout_steps)
        bptt_steps = max(1, min(bptt_steps, args.rollout_steps))
        lr_schedule = getattr(args, "lr_schedule", "constant")
        min_lr = float(getattr(args, "min_lr", args.lr))
        max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))
        action_loss_type = getattr(args, "action_loss_type", "mse")
        checkpoint_interval = int(getattr(args, "checkpoint_interval", 0))
        diagnostics_interval = max(1, int(getattr(args, "diagnostics_interval", 10)))
        goal_distance = float(getattr(args, "goal_distance", 3.0))

        global_step = 0
        updates = []
        probe_sample = None
        frame = None
        prop = body_observation(env, obs)

        report = {
            "preset": getattr(args, "preset", None),
            "actions": adapter.num_actions,
            "teacher_latent": teacher.latent_size,
            "teacher_wm_latent": teacher.wm_latent_size,
            "teacher_prop_latent": teacher.prop_latent_size,
            "teacher_iteration": teacher.iteration,
            "checkpoint_verified": teacher.checkpoint_verified,
            "camera_hz": 1 / (teacher.period * env.step_dt),
            "policy_hz": 1 / env.step_dt,
            "steps_per_update": args.rollout_steps,
            "bptt_steps": bptt_steps,
            "dagger_mode": dagger_mode,
            "step_per_chunk": step_per_chunk,
            "envs": args.num_envs,
            "flow_mode": flow_mode,
            "config": config,
            "seed": args.seed,
            "updates": updates,
            "action_path": args.action_path,
            "action_loss_type": action_loss_type,
            "world_weight": args.world_weight,
            "cosine_weight": args.cosine_weight,
            "deter_aux_weight": deter_aux_weight,
            "prop_weight": prop_weight,
            "vel_weight": vel_weight,
            "yaw_weight": yaw_weight,
            "rew_adv_weight": rew_adv_weight,
            "smoothness_weight": smoothness_weight,
            "fr_reg_weight": fr_reg_weight,
            "resets": 0,
        }

        widths = list(env.terrain.column_types) if env.terrain is not None else ["flat"]

        for iteration in range(completed, completed + run_iters):
            t0 = time.perf_counter()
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

            record_diag = ((iteration + 1) % diagnostics_interval == 0) or (iteration == completed) or (iteration + 1 == completed + run_iters)
            first_conv_before = student.convs[0].weight.detach().clone()
            first_actor_before = student.actor.layers[0].weight.detach().clone()

            terrain_id = core.terrain_types if env.terrain is not None else torch.zeros_like(core.terrain_levels)
            ep_tracker = CourseEpisodes(core.root_states[:, 0], terrain_id, core.terrain_levels, widths, goal_distance)

            optimizer.zero_grad(set_to_none=True)
            chunk_losses = []
            grad_norms = []
            env_teacher_mask = (
                torch.rand((args.num_envs, 1), device=env.device) < teacher_prob
                if (dagger_mode == "env" and 0.0 < teacher_prob < 1.0)
                else None
            )

            act_vals, lat_mse_vals, lat_cos_vals = [], [], []
            deter_vals, prop_vals, vel_vals, yaw_vals, smooth_vals, fr_vals = [], [], [], [], [], []
            step_rewards, fwd_speeds = [], []
            vis_rates_acc, wm_rates_acc, prop_rates_acc, actor_rates_acc, actor_silent_acc = [], [], [], [], []
            active_pixels = 0
            iter_resets = 0

            for step_in_iter in range(args.rollout_steps):
                due = (global_step % teacher.period == 0)
                targets = teacher.act_with_targets(obs, global_step)
                target_action = targets["action"]

                vis_fr_loss = obs.new_zeros(())
                if due:
                    frame = camera.capture()
                    active_pixels += int(frame.sum())
                    if probe_sample is None and bool(frame.any()):
                        probe_sample = (frame.detach().clone(), body_observation(env, obs).detach().clone(), state.detach().clone())
                    student_frame = frame
                    if event_dropout_prob > 0.0:
                        start_p = min(1.0, event_dropout_prob / event_dropout_ticks)
                        new_bo = (blackout_left == 0) & (torch.rand(args.num_envs, device=env.device) < start_p)
                        if bool(new_bo.any()):
                            durations = torch.randint(1, event_dropout_ticks + 1, (args.num_envs,), device=env.device)
                            blackout_left = torch.where(new_bo, durations, blackout_left)
                        bo_mask = blackout_left > 0
                        if bool(bo_mask.any()):
                            student_frame = frame.masked_fill(bo_mask[:, None, None, None], 0.0)
                            blackout_left = (blackout_left - 1).clamp_min(0)
                    if record_diag:
                        visual, v_rates, _ = student.encode_with_stats(student_frame, "adapt")
                        vis_rates_acc.append(v_rates)
                    else:
                        visual = student.encode(student_frame, "adapt")
                    if fr_reg_weight > 0.0:
                        vis_fr_loss = (visual.mean() - fr_target).square()

                prop = body_observation(env, obs)
                action, state, aux = student.forward_train(
                    prop,
                    visual,
                    state,
                    statistics="adapt",
                    detach_action=args.action_path == "actor",
                    update_wm=(due if dual_rate else True),
                    record_stats=record_diag,
                )

                if record_diag:
                    if aux["wm_firing_rate"] is not None:
                        wm_rates_acc.append(aux["wm_firing_rate"])
                    if aux["prop_firing_rate"] is not None:
                        prop_rates_acc.append(aux["prop_firing_rate"])
                    if aux["actor_firing_rates"]:
                        actor_rates_acc.append(aux["actor_firing_rates"])
                        actor_silent_acc.append(aux["actor_silent_ratios"])

                if teacher_prob >= 1.0:
                    executed = target_action
                elif teacher_prob <= 0.0:
                    executed = action.detach()
                elif env_teacher_mask is not None:
                    executed = torch.where(env_teacher_mask, target_action, action.detach())
                else:
                    mask = torch.rand((args.num_envs, 1), device=env.device) < teacher_prob
                    executed = torch.where(mask, target_action, action.detach())

                if not torch.isfinite(executed).all():
                    raise RuntimeError("Nonfinite distillation action")

                target_speed = core.commands[:, 0].clone()
                obs, _, step_rew, done, *_ = adapter.step(executed)
                teacher.advance(executed, done)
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

                # Compute per-step distillation & regularization objective
                if action_loss_type == "huber":
                    per_env_act = F.smooth_l1_loss(action, target_action.detach(), reduction="none", beta=0.5).mean(dim=-1)
                else:
                    per_env_act = (action - target_action.detach()).square().mean(dim=-1)

                if rew_adv_weight > 0.0 and teacher_prob < 1.0:
                    r_det = step_rew.detach()
                    r_norm = (r_det - r_det.mean()) / (r_det.std(unbiased=False) + 1e-5)
                    adv_w = 1.0 + rew_adv_weight * torch.sigmoid(r_norm)
                    adv_w = adv_w / adv_w.mean().clamp_min(1e-5)
                    act_loss = (per_env_act * adv_w).mean()
                else:
                    act_loss = per_env_act.mean()

                if dual_rate:
                    wm_pred = aux["wm_latent"]
                    wm_tgt = targets["wm_latent"].detach()
                    lat_mse = F.mse_loss(wm_pred, wm_tgt)
                    lat_cos = (1.0 - F.cosine_similarity(wm_pred, wm_tgt, dim=-1)).mean()
                else:
                    deter_pred = aux["deter"]
                    deter_tgt = targets["deter"].detach()
                    lat_mse = F.mse_loss(deter_pred, deter_tgt)
                    lat_cos = (1.0 - F.cosine_similarity(deter_pred, deter_tgt, dim=-1)).mean()

                step_total = act_loss + args.world_weight * (lat_mse + args.cosine_weight * lat_cos)
                act_vals.append(float(act_loss.detach()))
                lat_mse_vals.append(float(lat_mse.detach()))
                lat_cos_vals.append(float(lat_cos.detach()))

                if dual_rate and due and deter_aux_weight > 0.0 and aux["deter"] is not None:
                    d_tgt = targets["deter"].detach()
                    d_loss = F.mse_loss(aux["deter"], d_tgt) + args.cosine_weight * (
                        1.0 - F.cosine_similarity(aux["deter"], d_tgt, dim=-1)
                    ).mean()
                    step_total = step_total + deter_aux_weight * d_loss
                    deter_vals.append(float(d_loss.detach()))

                if dual_rate and aux["prop_latent"] is not None and (prop_weight > 0.0 or vel_weight > 0.0):
                    p_pred = aux["prop_latent"]
                    p_tgt = targets["prop_latent"].detach()
                    p_loss = F.mse_loss(p_pred, p_tgt)
                    v_loss = F.mse_loss(p_pred[:, -3:], targets["lin_vel"].detach())
                    step_total = step_total + prop_weight * p_loss + vel_weight * v_loss
                    prop_vals.append(float(p_loss.detach()))
                    vel_vals.append(float(v_loss.detach()))

                if dual_rate and due and yaw_weight > 0.0 and aux["yaw"] is not None:
                    oracle_yaw = heading_error(core, waypoints)[:, None].detach()
                    y_loss = F.mse_loss(aux["yaw"], oracle_yaw)
                    step_total = step_total + yaw_weight * y_loss
                    yaw_vals.append(float(y_loss.detach()))

                if smoothness_weight > 0.0 and bool(prev_valid.any()):
                    sm_loss = (action[prev_valid] - prev_action[prev_valid]).square().mean()
                    step_total = step_total + smoothness_weight * sm_loss
                    smooth_vals.append(float(sm_loss.detach()))

                if due and fr_reg_weight > 0.0:
                    step_total = step_total + fr_reg_weight * vis_fr_loss
                    fr_vals.append(float(vis_fr_loss.detach()))

                chunk_losses.append(step_total)

                prev_action = action.detach()
                prev_valid = ~done
                if env_teacher_mask is not None and bool(done.any()):
                    new_mask = torch.rand((args.num_envs, 1), device=env.device) < teacher_prob
                    env_teacher_mask = torch.where(done[:, None], new_mask, env_teacher_mask)
                if event_dropout_prob > 0.0 and bool(done.any()):
                    blackout_left[done] = 0
                state = state * (~done[:, None])
                visual = visual * (~done[:, None])
                camera.reset(done)
                d_cnt = int(done.sum())
                iter_resets += d_cnt
                report["resets"] += d_cnt
                global_step += 1

                if (step_in_iter + 1) % bptt_steps == 0 or (step_in_iter + 1) == args.rollout_steps:
                    if step_per_chunk:
                        chunk_obj = torch.stack(chunk_losses).mean()
                        chunk_obj.backward()
                        grad_norms.append(
                            float(torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm, error_if_nonfinite=True))
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        chunk_obj = torch.stack(chunk_losses).sum() / args.rollout_steps
                        chunk_obj.backward()
                    chunk_losses.clear()
                    state = state.detach()
                    visual = visual.detach()

            if step_per_chunk:
                grad = torch.tensor(float(np.mean(grad_norms)) if grad_norms else 0.0)
            else:
                grad = torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm, error_if_nonfinite=True)
                optimizer.step()

            with torch.no_grad():
                if (iteration + 1) % args.calibration_interval == 0 and frame is not None:
                    calibration_visual = student.encode(frame, "calibrate")
                    student(prop, calibration_visual, state.detach(), "calibrate", update_wm=True)
                    student.commit_norms()

            state, visual = state.detach(), visual.detach()
            ep_rows = ep_tracker.finish()
            n_speed = sum(r["speed_sq_error"] for r in ep_rows)
            n_speed_cnt = sum(r["speed_samples"] for r in ep_rows)
            n_fin = sum(r["completed"] for r in ep_rows)
            n_suc = sum(r["success"] for r in ep_rows)
            terrain_lvl = float(core.terrain_levels.float().mean()) if env.terrain is not None else None

            row = {
                "iteration": iteration + 1,
                "phase": phase,
                "teacher_prob": round(float(teacher_prob), 4),
                "lr": round(current_lr, 7),
                "action_mse": float(np.mean(act_vals)),
                "latent_mse": float(np.mean(lat_mse_vals)),
                "latent_cosine_distance": float(np.mean(lat_cos_vals)),
                "vel_mse": float(np.mean(vel_vals)) if vel_vals else None,
                "prop_mse": float(np.mean(prop_vals)) if prop_vals else None,
                "deter_aux_loss": float(np.mean(deter_vals)) if deter_vals else None,
                "yaw_mse": float(np.mean(yaw_vals)) if yaw_vals else None,
                "smoothness_loss": float(np.mean(smooth_vals)) if smooth_vals else None,
                "mean_task_reward": float(np.mean(step_rewards)),
                "forward_vel_mps": float(np.mean(fwd_speeds)),
                "tracking_rmse_mps": (n_speed / n_speed_cnt) ** 0.5 if n_speed_cnt else None,
                "terrain_level": terrain_lvl,
                "finished_episodes": n_fin,
                "success_rate": (n_suc / n_fin) if n_fin else None,
                "falls": sum(r["fall"] for r in ep_rows),
                "resets": iter_resets,
                "active_event_pixels": active_pixels,
                "gradient_norm": float(grad),
                "visual_weight_max_change": float((student.convs[0].weight.detach() - first_conv_before).abs().max()),
                "actor_weight_max_change": float((student.actor.layers[0].weight.detach() - first_actor_before).abs().max()),
                "iteration_seconds": round(time.perf_counter() - t0, 3),
            }
            if record_diag:
                if vis_rates_acc:
                    row["vision_firing_rates"] = [round(float(x), 4) for x in np.mean(vis_rates_acc, axis=0)]
                if wm_rates_acc:
                    row["wm_firing_rate"] = round(float(np.mean(wm_rates_acc)), 4)
                if prop_rates_acc:
                    row["prop_firing_rate"] = round(float(np.mean(prop_rates_acc)), 4)
                if actor_rates_acc:
                    row["actor_firing_rates"] = [round(float(x), 4) for x in np.mean(actor_rates_acc, axis=0)]
                    row["actor_silent_ratios"] = [round(float(x), 4) for x in np.mean(actor_silent_acc, axis=0)]

            updates.append(row)
            line = repr(row)
            print(line, flush=True)
            with console_path.open("a", encoding="utf-8") as cf:
                cf.write(line + "\n")

            if checkpoint_interval > 0 and (iteration + 1) % checkpoint_interval == 0:
                ckpt_path = args.out / f"student_{iteration + 1:06d}.pt"
                torch.save(
                    {
                        "config": config,
                        "student": student.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "iteration": iteration + 1,
                    },
                    ckpt_path,
                )

        if frame is None:
            frame = camera.capture()
        student.eval()
        fused = student.fused()
        def _assert_fused_close(a, b, label):
            diff = (a - b).abs().flatten()
            p95 = float(torch.quantile(diff, 0.95))
            mean = float(diff.mean())
            if p95 > 1e-4 or mean > 5e-3:
                raise AssertionError(
                    f"CaRe-BN fusion mismatch on {label}: p95={p95:.3e}, mean={mean:.3e}, max={float(diff.max()):.3e}"
                )

        with torch.no_grad():
            fused_visual = fused.encode(frame)
            regular = student(prop, student.encode(frame), state, update_wm=True)
            combined = fused(prop, fused_visual, state, update_wm=True)
            errors = [float((a - b).abs().max()) for a, b in zip(regular, combined)]
            for idx, (a, b) in enumerate(zip(regular, combined)):
                _assert_fused_close(a, b, f"forward[{idx}]")

            trace_methods = {"forward": (prop, fused_visual, state), "encode": (frame,)}
            preserved = ["encode"]
            if student.dual_rate:
                regular_fast = student.step_fast(prop, student.encode(frame), combined[2])
                combined_fast = fused.step_fast(prop, fused_visual, combined[2])
                for idx, (a, b) in enumerate(zip(regular_fast, combined_fast)):
                    _assert_fused_close(a, b, f"step_fast[{idx}]")
                trace_methods["step_fast"] = (prop, fused_visual, combined[2])
                preserved.append("step_fast")

            traced = torch.jit.freeze(
                torch.jit.trace_module(fused, trace_methods, check_trace=False),
                preserved_attrs=preserved,
            )
            output = traced(prop[:1], traced.encode(frame[:1]), state[:1])
            for cached, value in zip(output, combined):
                torch.testing.assert_close(cached, value[:1], rtol=1e-5, atol=1e-5)
            traced.save(str(args.out / "policy.pt"))

            if probe_sample is not None:
                report["visual_response"] = student.visual_response(*probe_sample)

            if getattr(args, "energy", False):
                e_state, e_vis = fused.initial(args.num_envs)
                meter = SynapticMeter(fused, fused.spike_layers(), event_inputs={"convs.0"})
                e_steps = max(teacher.period * 2, 10)
                with meter:
                    for s in range(e_steps):
                        e_due = (s % teacher.period == 0)
                        if e_due:
                            e_vis = fused.encode(frame)
                        _, _, e_state = fused(prop, e_vis, e_state, update_wm=(e_due if fused.dual_rate else True))
                report["energy"] = meter.report(args.num_envs * e_steps, 1 / env.step_dt)

        final_iter = completed + run_iters
        torch.save(
            {
                "config": config,
                "student": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": final_iter,
            },
            args.out / "student.pt",
        )
        report.update(status="passed", iteration=final_iter, fusion_max_errors=errors)
        (args.out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()
