"""Feed-forward continuous ELU MLP actor-critic baseline without explicit state estimation.

--- [教学导读] ---
最基础的无内模连续 MLP 对照组（`--method ppo-mlp`）：与 `HIMLoco` / `S-HIM` 对比可直观验证“显式速度 + 隐式地形内模估计器”在盲走楼梯与崎岖坡上的决定性作用。
"""

import torch
from torch import nn


def build_mlp(obs_dim, critic_dim, actions, device):
    model = nn.Module()
    model.actor = nn.Sequential(nn.Linear(obs_dim, 256), nn.ELU(), nn.Linear(256, 128),
                                nn.ELU(), nn.Linear(128, actions))
    model.critic = nn.Sequential(nn.Linear(critic_dim, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
    model.log_std = nn.Parameter(torch.zeros(actions))
    model.to(device)
    return model
