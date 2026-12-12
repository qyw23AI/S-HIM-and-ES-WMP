"""Two-stage Rapid Motor Adaptation (RMA) spiking baseline adapter (`FullySNNforLeggedRobots`).

--- [教学导读] ---
两阶段脉冲盲走对照基线（`--method fully-snn`）：包含特权环境因子编码器 `env_factor_encoder`、本体历史适应模块 `adaptation_module` 与高斯群体编码 `PopSpikeActor`，支持 `--rma-phase {joint,policy,adaptation}` 分阶段或联合训练。
"""

import importlib.util

import torch
from torch import nn
from torch.nn import functional as F

from graduation.paths import FULLY_SNN_RMA_SOURCE as SOURCE


def build_rma(obs_dim, critic_dim, history_dim, actions, device):
    """Construct the authors' population actor with the benchmark observation widths.

    --- [教学导读] ---
    当前帧已占特权观测的前段，只把其余通道交给环境编码器，避免重复计入本体信息。
    """
    spec = importlib.util.spec_from_file_location("fully_snn_upstream_actor", SOURCE)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    actor_critic = upstream.ActorCritic(obs_dim, critic_dim - obs_dim, history_dim, actions)
    actor_critic.actor.encoder.device = device
    actor_critic.actor.snn.device = device
    return RMA(actor_critic, obs_dim).to(device)


class RMA(nn.Module):
    """Keep privileged teaching and history-only deployment on separate paths.

    --- [教学导读] ---
    训练策略时使用环境因子，适应与部署时只能由本体历史估计同维度的向量。
    """

    def __init__(self, upstream, obs_dim):
        super().__init__()
        self.upstream = upstream
        self.obs_dim = obs_dim

    @property
    def log_std(self):
        return self.upstream.actor.log_std

    @property
    def history(self):
        return self.upstream.adaptation_module[0].in_features // self.obs_dim

    def forward(self, obs):
        """Infer actions without access to any privileged observation.

        --- [教学导读] ---
        固定调用历史适应模块。部署时不允许引入高程、真速度或推扰真值。
        """
        return self.mean(obs)

    def mean(self, obs, critic=None):
        current = obs[:, :self.obs_dim]
        factor = (self.upstream.adaptation_module(obs) if critic is None
                  else self.upstream.env_factor_encoder(critic[:, self.obs_dim:]))
        return self.upstream.actor(torch.cat((current, factor), dim=-1))[0]

    def value(self, obs, critic):
        return self.upstream.evaluate(obs[:, :self.obs_dim], critic[:, self.obs_dim:])

    def adaptation_loss(self, obs, critic):
        with torch.no_grad():
            target = self.upstream.env_factor_encoder(critic[:, self.obs_dim:])
        return F.mse_loss(self.upstream.adaptation_module(obs), target)


def load_rma_policy(checkpoint, width, critic_dim, history_dim, actions, device):
    """Restore a deployable RMA policy with the requested observation contract.

    --- [教学导读] ---
    第一阶段的适应网络尚未训练，直接拿来比较会低估基线。旧权重没有阶段标识，
    只在适应器确实完成过优化时允许进入评测。
    """
    if checkpoint.get("method") != "fully-snn":
        raise ValueError("Expected a FullySNN RMA checkpoint")
    phase = checkpoint.get("rma_phase")
    if phase == "policy" or (phase is None and not (checkpoint.get("aux_optimizer") or {}).get("state")):
        raise ValueError("RMA deployment requires a trained adaptation module")
    policy = build_rma(width, critic_dim, history_dim, actions, device)
    policy.load_state_dict(checkpoint["model"])
    return policy.eval(), int(checkpoint.get("iteration", -1))
