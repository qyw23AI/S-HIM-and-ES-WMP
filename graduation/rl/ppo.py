"""Generalized Advantage Estimation (GAE) and microbatched KL-adaptive PPO updates.

Supports gradient accumulation across arbitrary `microbatch` slices so 4096-environment
spiking rollouts fit comfortably within single-GPU (<16 GB) VRAM budgets while preserving
exact large-minibatch gradients and RSL-RL-compatible adaptive KL learning-rate scheduling.

--- [教学导读与训练诊断指南] ---
【为什么 SNN 强化学习特别需要 `microbatch` 和 `separate_grad_clip`？】
1. **显存瓶颈突破（Microbatching）**：`4096 环境 × 100 步 = 409,600` 条样本，切 4 个 minibatch 每个仍有 `102,400` 条样本。SNN 还要在时间轴展开 $T=5$ 步，一次性前向会把 16 GB 显存撑爆！通过 `rows.split(microbatch)` 分片前向并乘权重 `len(indices) / len(rows)` 累加梯度，数学上与整块 `102,400` 大 batch 更新 **100% 等价**，但峰值显存骤降！
2. **关键监控指标怎么看（调参必读）**：
   - `ppo_kl_mean`：当开启 `desired_kl=0.045`（L4 配置）时，若 `kl > 2 * desired_kl` 学习率自动除以 1.5，若 `kl < 0.5 * desired_kl` 学习率自动乘以 1.5（封顶 `lr_max`）；
   - `explained_variance`：Critic 价值预测解释方差，越接近 `1.0` 越好（正常收敛后应 `> 0.90`；若长期 `< 0.2` 说明奖励突变或 Critic 学习率异常）；
   - `max_log_std`：脉冲策略离散跳变较大，若不限制探索标准差上限（`max_action_std=0.55`），策略可能靠不断放大高斯噪声骗熵奖励，加上 `log_std.clamp_(max=max_log_std)` 可彻底根治方差发散。
"""
import torch
from torch.distributions import Normal
from torch.nn import functional as F


def returns(reward, value, next_value, done, gamma=0.99, lam=0.95):
    """Compute GAE($\\gamma, \\lambda$) value targets `(T, N)` and globally normalized advantages `(T, N)`.

    --- [教学导读] ---
    输入张量形状均为 `(T, N)`（`T` 为 rollout 步数，`N` 为并行环境数）：
    - `next_value` 已经融合了超时截断自举（Time-out Bootstrapping）：只有真正摔倒终止时未来价值才为 0，正常到时截断仍保留 Critic 估值；
    - 返回 `(targets, normalized_advantages)`，优势函数已做全 batch 零均值单位方差标准化。
    """
    advantage = torch.zeros_like(reward)
    carry = torch.zeros_like(reward[0])
    for tick in reversed(range(len(reward))):
        delta = reward[tick] + gamma * next_value[tick] - value[tick]
        carry = delta + gamma * lam * carry * (~done[tick])
        advantage[tick] = carry
    return advantage + value, (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)


def ppo_update(mean, value, log_std, optimizer, batch, epochs=4, minibatches=4, microbatch=None, *,
               old_mu=None, old_sigma=None, desired_kl=None, lr_min=1e-5, lr_max=1e-2,
               max_grad_norm=1.0, separate_grad_clip=False, actor_params=None, critic_params=None,
               std_params=None, return_metrics=False, entropy_coef=0.01, max_log_std=2.0,
               clip_param=0.2, value_loss_coef=1.0, use_clipped_value_loss=True, defer_metrics=False):
    """Execute PPO with optional batched distribution checks and deferred logging.

    --- [教学导读] ---
    每个微批构造正态分布和计算 log_prob 时，默认会分别检查均值、标准差和动作。
    在 GPU 上将这些布尔值逐个转回 Python 会多次等待队列。开启 defer_metrics 时，
    每个优化器步先在设备上汇总这三类检查，更新前统一判定。KL 调参和非有限梯度
    拒绝仍在原步骤执行。只用于日志的标量在整轮结束时一起传回，仍按原顺序用
    Python 双精度计算相对更新量与平均值，不改变损失、梯度累积或裁剪。
    """
    obs, critic, action, old_logp, old_value, target, advantage = batch
    loss_total = torch.zeros((), device=obs.device)
    updates = 0
    kl_means, kl_p95s, clip_fracs, entropies = [], [], [], []
    actor_gns, critic_gns, std_gns = [], [], []
    actor_upds, critic_upds, std_upds = [], [], []
    preds_all, targets_all = [], []
    pending, scalars = [], []

    def _record(series, value, baseline=None):
        if defer_metrics:
            pending.append((series, baseline is not None))
            scalars.append(value.detach())
            if baseline is not None:
                scalars.append(baseline.detach())
        else:
            series.append(float(value) if baseline is None else float(value) / max(float(baseline), 1e-12))

    def _norm(params):
        vals = [p.detach().square().sum() for p in params]
        return torch.stack(vals).sum().sqrt() if vals else loss_total.new_zeros(())

    def _grad_norm(params):
        vals = [p.grad.detach().square().sum() for p in params if p.grad is not None]
        return torch.stack(vals).sum().sqrt() if vals else loss_total.new_zeros(())

    def _relative_update(series, params, before):
        delta = torch.stack([(p - b).square().sum() for p, b in zip(params, before)]).sum().sqrt()
        _record(series, delta, _norm(before))

    for _ in range(epochs):
        for rows in torch.randperm(len(obs), device=obs.device).chunk(minibatches):
            optimizer.zero_grad(set_to_none=True)
            mb_kls, mb_clips, mb_ents = [], [], []
            valid = []
            for indices in rows.split(microbatch or len(rows)):
                distribution = Normal(mean(obs[indices], critic[indices]), log_std.clamp(-5, max_log_std).exp(),
                                      validate_args=False if defer_metrics else None)
                actions = action[indices]
                if defer_metrics:
                    # [教学] 复用原分布的约束，先留在 GPU 上，避免每个微批都等待三次。
                    valid.extend((Normal.arg_constraints["loc"].check(distribution.loc).all(),
                                  Normal.arg_constraints["scale"].check(distribution.scale).all(),
                                  Normal.support.check(actions).all()))
                ratio = (distribution.log_prob(actions).sum(-1) - old_logp[indices]).exp()
                clipped_ratio = ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
                policy_loss = -torch.minimum(ratio * advantage[indices], clipped_ratio * advantage[indices]).mean()
                prediction = value(obs[indices], critic[indices]).reshape(-1)
                value_error = (prediction - target[indices]).square()
                if use_clipped_value_loss:
                    clipped = old_value[indices] + (prediction - old_value[indices]).clamp(-clip_param, clip_param)
                    value_error = torch.maximum(value_error, (clipped - target[indices]).square())
                entropy_val = distribution.entropy().sum(-1)
                loss = policy_loss + value_loss_coef * value_error.mean() - entropy_coef * entropy_val.mean()
                # Scale microbatch loss by slice fraction so accumulated gradients equal the full minibatch mean.
                weighted = loss * (len(indices) / len(rows))
                weighted.backward()
                loss_total += weighted.detach()
                if return_metrics or desired_kl is not None:
                    with torch.no_grad():
                        if old_mu is not None and old_sigma is not None:
                            mu_b = distribution.mean
                            sigma_b = distribution.stddev
                            kl_b = (
                                torch.log(sigma_b / old_sigma[indices] + 1e-5)
                                + (old_sigma[indices].square() + (old_mu[indices] - mu_b).square())
                                / (2.0 * sigma_b.square())
                                - 0.5
                            ).sum(-1)
                            mb_kls.append(kl_b)
                        if return_metrics:
                            mb_clips.append(((ratio - 1.0).abs() > clip_param).float())
                            mb_ents.append(entropy_val)
                            preds_all.append(prediction.detach())
                            targets_all.append(target[indices].detach())
            if valid and not torch.stack(valid).all():
                raise ValueError("Invalid Normal location, scale or action in PPO minibatch")
            if mb_kls:
                kl_all = torch.cat(mb_kls)
                if desired_kl is not None:
                    kl_mean = float(kl_all.mean())
                    kl_means.append(kl_mean)
                else:
                    _record(kl_means, kl_all.mean())
                if return_metrics:
                    _record(kl_p95s, torch.quantile(kl_all.float(), 0.95))
                if desired_kl is not None:
                    base_lr = optimizer.param_groups[0]["lr"] / optimizer.param_groups[0].get("lr_scale", 1.0)
                    if kl_mean > desired_kl * 2.0:
                        base_lr = max(lr_min, base_lr / 1.5)
                    elif 0.0 < kl_mean < desired_kl / 2.0:
                        base_lr = min(lr_max, base_lr * 1.5)
                    for group in optimizer.param_groups:
                        group["lr"] = base_lr * group.get("lr_scale", 1.0)
            if return_metrics:
                if actor_params:
                    _record(actor_gns, _grad_norm(actor_params))
                if critic_params:
                    _record(critic_gns, _grad_norm(critic_params))
                if std_params:
                    _record(std_gns, _grad_norm(std_params))
                before_a = [p.detach().clone() for p in (actor_params or ())]
                before_c = [p.detach().clone() for p in (critic_params or ())]
                before_s = [p.detach().clone() for p in (std_params or ())]
            if separate_grad_clip and (actor_params or critic_params or std_params):
                # [教学] 独立梯度裁剪：防止 Critic 初期巨大的 TD 误差梯度把脉冲 Actor 的精细替代梯度压成 0！
                for group_params in (actor_params or (), critic_params or (), std_params or ()):
                    if group_params:
                        torch.nn.utils.clip_grad_norm_(group_params, max_grad_norm, error_if_nonfinite=True)
            else:
                parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            if max_log_std < 2.0:
                with torch.no_grad():
                    log_std.clamp_(max=max_log_std)
            if return_metrics:
                if mb_clips:
                    _record(clip_fracs, torch.cat(mb_clips).mean())
                if mb_ents:
                    _record(entropies, torch.cat(mb_ents).mean())
                with torch.no_grad():
                    if actor_params:
                        _relative_update(actor_upds, actor_params, before_a)
                    if critic_params:
                        _relative_update(critic_upds, critic_params, before_c)
                    if std_params:
                        _relative_update(std_upds, std_params, before_s)
            updates += 1
    avg_loss = float(loss_total / updates)
    if not return_metrics:
        return avg_loss
    if pending:
        # [教学] 保留原来的浮点除法和累加顺序，只把分散的小传输变为一次传输。
        values = iter(torch.stack(scalars).tolist())
        for series, relative in pending:
            scalar = next(values)
            series.append(scalar / max(next(values), 1e-12) if relative else scalar)
    explained_var = None
    if preds_all:
        p_cat, t_cat = torch.cat(preds_all).float(), torch.cat(targets_all).float()
        t_var = float(t_cat.var(unbiased=False))
        explained_var = float(1.0 - (t_cat - p_cat).var(unbiased=False) / t_var) if t_var > 1e-12 else 0.0
    metrics = {
        "ppo_kl_mean": float(sum(kl_means) / len(kl_means)) if kl_means else None,
        "ppo_kl_p95": float(sum(kl_p95s) / len(kl_p95s)) if kl_p95s else None,
        "clip_fraction": float(sum(clip_fracs) / len(clip_fracs)) if clip_fracs else None,
        "entropy": float(sum(entropies) / len(entropies)) if entropies else None,
        "explained_variance": explained_var,
        "actor_grad_norm": float(sum(actor_gns) / len(actor_gns)) if actor_gns else None,
        "critic_grad_norm": float(sum(critic_gns) / len(critic_gns)) if critic_gns else None,
        "std_grad_norm": float(sum(std_gns) / len(std_gns)) if std_gns else None,
        "actor_rel_update": float(sum(actor_upds) / len(actor_upds)) if actor_upds else None,
        "critic_rel_update": float(sum(critic_upds) / len(critic_upds)) if critic_upds else None,
        "std_rel_update": float(sum(std_upds) / len(std_upds)) if std_upds else None,
        "learning_rate": float(optimizer.param_groups[0]["lr"] / optimizer.param_groups[0].get("lr_scale", 1.0)),
    }
    return avg_loss, metrics
