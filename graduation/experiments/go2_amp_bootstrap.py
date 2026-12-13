"""Initialize a standard SuperMimic actor from the fixed reference joint targets.

--- [教学导读] ---
仅用于冷启动耗尽预算后的平地补训。预热拟合参考驱动的关节目标，随后沿用原学习器采集
真实仿真转移并更新策略。物理验收和数据导出仍由独立标称回合完成。
"""

from pathlib import Path

from graduation.experiments.go2_amp_references import digest, write_json


def reference_actions(q, qd, neutral, kp, kd, scale, limit):
    """Map a reference position and velocity feedforward to the original normalized action."""
    return ((q + (kd / kp) * qd - neutral) / scale).clamp(-limit, limit)


def seed_policy(args, mdp, library, contract, *, updates=400, batch_size=256):
    """Fit a normal actor to reference actions, then supply its weights to the upstream runner.

    --- [教学导读] ---
    把期望速度补偿写入目标角，实际控制仍逐物理步执行同一条 PD 律。只替换网络初始权重，
    SuperMimic 的世界模型、评论家、采样和优化器从本轮重新初始化。
    """
    import torch
    from trackerLab.algorithms.supermimic import networks

    device = args.device
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    frames = torch.arange(library.num_frames, device=device)
    previous = (frames - 1).clamp_min(0)
    future = (frames + 1).clamp_max(library.num_frames - 1)
    context = torch.zeros(len(frames), library.num_joints + 4, device=device)
    context[:, 0] = 1.
    scales = torch.tensor(mdp.kin.robot.action_scale, device=device)
    desired = reference_actions(library.q[future], library.qd[future], mdp.default_q,
                                contract["kp"], contract["kd"], scales, args.action_limit)
    observations = mdp.obs(library.ref_state(frames), desired[previous], context, frames)
    histories = observations[(frames[:, None] - torch.arange(args.hist - 1, -1, -1, device=device)).clamp_min(0)]
    goals = library.goal(frames, args.goal_frames)
    base_policy = networks.Policy
    model = base_policy(mdp.obs_dim, goals.shape[-1], hist=args.hist, num_joints=library.num_joints,
                        action_limit=args.action_limit).to(device)
    train_mask = frames % 5 != 0
    training = frames[train_mask]
    validation = frames[~train_mask]
    model.obs_norm.update(observations[training])
    model.goal_norm.update(goals[training])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(updates):
        ids = training[torch.randint(len(training), (batch_size,), generator=rng, device=device)]
        predicted = model(histories[ids], goals[ids])
        loss = (predicted - desired[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        error = float((model(histories[validation], goals[validation]) - desired[validation]).abs().mean())
    if not torch.isfinite(torch.tensor(error)) or error > .25:
        raise RuntimeError(f"Reference target initializer did not fit the frozen input (mean action error {error:.4f})")
    initialized = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    receipt = Path(args.log_dir) / "bootstrap.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, {"method": "reference_joint_target_initialization", "seed": args.seed,
        "optimizer_updates": updates, "batch_size": batch_size, "fit_frames": len(training),
        "validation_frames": len(validation), "held_frame_action_mae": error,
        "reference_sha256": args.reference_sha256, "nominal_dynamics_sha256": args.dynamics_sha256})
    args.initialization = {"method": "reference_joint_target_initialization", "receipt": str(receipt),
                           "sha256": digest(receipt)}

    def initialized_policy(*policy_args, **policy_kwargs):
        instance = base_policy(*policy_args, **policy_kwargs)
        instance.load_state_dict(initialized)
        return instance

    networks.Policy = initialized_policy
