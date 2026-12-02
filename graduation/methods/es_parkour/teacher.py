"""Privileged terrain-scan and oracle-heading ANN teacher (`Teacher`) for two-stage ES-Parkour.

Supports both the compact legacy 2-layer configuration and the full `[7] Extreme Parkour` /
`ES-Parkour` Table III architecture (`[128, 64, 32]` scandots encoder + optional privileged
physics encoder + `[512, 256, 128]` 3-layer actor/critic MLPs).

--- [教学导读] ---
`ES-Parkour` 原论文（Section II-B & Fig. 3）采用两阶段训练范式：
1. **第一阶段（特权 ANN 教师 PPO）**：教师直接读取 2.5D 地形高度扫描点（`scandots`，187 维）、航向点偏角真值（`heading`，1 维）以及特权物理状态（真实线速度、足端接触力、摩擦系数与负载质量，`priv_extra_dim`），通过稠密 ELU MLP 快速学会越障动作；
2. **第二阶段（脉冲视觉学生在线蒸馏）**：冻结该 ANN 教师（或同场对比时使用更强的 3D 深度世界模型教师 `FrozenWMP`），监督 `ESStudent` 同时拟合动作（Eq. 8）、目标航向角（Eq. 9）以及可选的地形编码特征（Fig. 3）。
- 注意局限性：由于 `Teacher` 依赖 2.5D 地面高度采样点（`scandots`），它只能感知沟壑、台阶和矮栏，**无法感知悬空的 3D 低矮横梁（`crawl` 钻杆地形）**！这也是 `ES-WMP` 引入 3D 事件世界模型的重要物理动机之一。
"""

import torch
from torch import nn


def _mlp(in_dim, hidden_widths, out_dim, *, out_tanh=False):
    layers = []
    prev = in_dim
    for width in hidden_widths:
        layers.extend((nn.Linear(prev, width), nn.ELU()))
        prev = width
    layers.append(nn.Linear(prev, out_dim))
    if out_tanh:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Teacher(nn.Module):
    """Privileged scandots + oracle-yaw ANN actor-critic for ES-Parkour Stage-1 PPO."""

    def __init__(
        self,
        proprio_dim,
        scan_dim,
        actions,
        *,
        priv_extra_dim=0,
        scan_widths=(128, 32),
        priv_widths=(64, 20),
        actor_widths=(256, 128),
        critic_widths=None,
        scan_out_tanh=False,
        init_log_std=0.0,
    ):
        super().__init__()
        self.scan_dim = int(scan_dim)
        self.priv_extra_dim = int(priv_extra_dim)
        scan_hidden = tuple(int(w) for w in scan_widths[:-1])
        scan_latent = int(scan_widths[-1])
        self.scan_latent_dim = scan_latent
        self.scan = _mlp(self.scan_dim, scan_hidden, scan_latent, out_tanh=scan_out_tanh)

        if self.priv_extra_dim > 0:
            priv_hidden = tuple(int(w) for w in priv_widths[:-1])
            priv_latent = int(priv_widths[-1])
            self.priv_encoder = _mlp(self.priv_extra_dim, priv_hidden, priv_latent, out_tanh=False)
        else:
            priv_latent = 0
            self.priv_encoder = None

        actor_h = tuple(int(w) for w in actor_widths)
        critic_h = tuple(int(w) for w in (critic_widths if critic_widths is not None else actor_widths))
        self.actor = _mlp(proprio_dim + scan_latent + priv_latent + 1, actor_h, actions)
        self.critic = _mlp(proprio_dim + self.priv_extra_dim + self.scan_dim + 1, critic_h, 1)
        self.log_std = nn.Parameter(torch.full((actions,), float(init_log_std)))

    def _split_privileged(self, privileged):
        if self.priv_extra_dim > 0:
            extra = privileged[:, : self.priv_extra_dim]
            scan = privileged[:, self.priv_extra_dim : self.priv_extra_dim + self.scan_dim]
            heading = privileged[:, -1:]
            return extra, scan, heading
        return None, privileged[:, :-1], privileged[:, -1:]

    def scan_features(self, privileged):
        """Return encoded scandots latent `(B, scan_latent_dim)` for Fig. 3 feature alignment."""
        _, scan, _ = self._split_privileged(privileged)
        return self.scan(scan)

    def mean(self, proprio, privileged):
        """Compute deterministic teacher action mean `(B, actions)`."""
        extra, scan, heading = self._split_privileged(privileged)
        parts = [proprio, self.scan(scan)]
        if self.priv_encoder is not None and extra is not None:
            parts.append(self.priv_encoder(extra))
        parts.append(heading)
        return self.actor(torch.cat(parts, dim=-1))

    def value(self, proprio, privileged):
        """Compute privileged state value estimate `(B, 1)`."""
        return self.critic(torch.cat((proprio, privileged), dim=-1))
