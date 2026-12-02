"""Single-stage Spiking Hybrid Internal Model (S-HIM) estimator, SwAV loss, and actor-critic.

Unifies multi-step GRSN temporal proprioception encoding, explicit linear velocity regression,
SwAV prototype contrastive latent estimation, and LIF/PopSAN spiking motor control in a
single-stage end-to-end architecture without teacher policies or privileged distillation.

--- [教学导读] ---
【S-HIM 的核心学术贡献与数据流全景（单阶段盲走越障）】
传统盲走四足控制（如 RMA / FullySNN）必须分两阶段训练：第一阶段用特权地形高度图训 Teacher，第二阶段冻结 Teacher 做监督回归训 Student（脉冲网络很难拟合连续特权隐向量，且受限于 Teacher 上限）。
`S-HIM` 继承并脉冲化了 `HIMLoco` 的单阶段自监督内模思想，数据流如下：
1. **输入观测历史** `obs`：形状 `(B, 270)`（默认 `H+1 = 6` 帧 × 每帧 `45` 维本体观测，按 `[t, t-1, ..., t-5]` 最新在前排列）；
2. **脉冲时序状态估计器** `estimate_history()`：取最近 `history=5` 帧翻转为时间正序 `[t-4 -> t]`，流经 `estimator_layers=2` 层 `GRSN`，仅用最后一帧二值脉冲过单层 `Linear(64 -> 19)` 输出：
   - `speed` `(B, 3)`：显式预测的机身线速度 $(\\hat{v}_x, \\hat{v}_y, \\hat{v}_z)$（用真实特权速度做 MSE 回归）；
   - `latent` `(B, 16)`：单位球面归一化后的隐式地形/接触响应表征（与下一时刻后继观测通过 32 个原型向量 `prototypes` 做 Sinkhorn 最优传输互换预测 `swap_loss`，无需任何地形高程真值即可涌现台阶/斜坡感知！）；
3. **梯度截断与策略控制** `actor_input()`：注意第 96 行的 `with torch.no_grad():`！估计器只靠辅助损失 `auxiliary_loss` 独立更新，不让早期嘈杂的 PPO 策略梯度倒灌破坏速度与地形表征；随后拼接 `[当前观测 45D, 估计速度 3D, 隐状态 16D] = 64D` 送入 `LIFActor` 输出 12 维关节目标！
"""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from graduation.snn.neurons import GRSN
from graduation.snn.normalization import CaReBN
from graduation.snn.population_actor import LIFActor, PopSANActor


class ELUActor(nn.Module):
    """Equal-width continuous ELU positive control sharing the S-HIM estimator interface."""

    def __init__(self, inputs, actions, widths):
        super().__init__()
        layers = []
        for a, b in zip((inputs, *widths), widths):
            layers.extend((nn.Linear(a, b), nn.ELU()))
        layers.append(nn.Linear(widths[-1], actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs, statistics="fixed"):
        return self.net(obs)


class SHIM(nn.Module):
    def __init__(self, obs_dim, critic_dim, actions, normalization="care", history=5,
                 estimator_width=64, estimator_layers=2, actor_widths=(128, 64),
                 population=5, ticks=4, recurrent=True, grsn_threshold=1.0, grsn_bias=None, critic_widths=(256, 128),
                 actor_output_norm=False, actor_type="lif", swap_temperature=0.1,
                 swap_reduction="sum", target_mode="obs", actor_norm=None,
                 actor_threshold=1.0, actor_output_spike=True, en_pop_dim=10,
                 actor_readout_mode=None, actor_surrogate="atan",
                 en_mean_range=(-5.0, 5.0), en_std=0.3872983346,
                 freeze_encoder=False, actor_intra_feedback=False, multiscale_beta=False,
                 dual_spike_trace_readout=False, actor_proprio_error=False):
        super().__init__()
        self.obs_dim = obs_dim
        self.history = history
        self.actor_output_norm = actor_output_norm
        self.actor_type = actor_type
        self.actor_norm = actor_norm
        self.actor_threshold = actor_threshold
        self.actor_output_spike = actor_output_spike
        self.actor_readout_mode = actor_readout_mode
        self.actor_surrogate = actor_surrogate
        self.en_pop_dim = en_pop_dim
        self.en_mean_range = tuple(en_mean_range)
        self.en_std = float(en_std)
        self.freeze_encoder = freeze_encoder
        self.actor_intra_feedback = actor_intra_feedback
        self.swap_temperature = swap_temperature
        self.swap_reduction = swap_reduction
        self.target_mode = target_mode
        self.estimator = nn.ModuleList(
            GRSN(obs_dim if index == 0 else estimator_width, estimator_width, normalization, recurrent,
                 threshold=grsn_threshold, initial_bias=grsn_bias)
            for index in range(estimator_layers)
        )
        self.dual_spike_trace_readout = dual_spike_trace_readout
        self.actor_proprio_error = actor_proprio_error
        if multiscale_beta:
            with torch.no_grad():
                for layer in self.estimator:
                    layer.beta.copy_(torch.linspace(-0.5, 2.2, estimator_width, device=layer.beta.device))
        self.estimate = nn.Linear(estimator_width, 19)
        self.estimate_trace = nn.Linear(estimator_width, 19, bias=False) if dual_spike_trace_readout else None
        self.target = nn.Sequential(nn.Linear(obs_dim, 64), nn.ELU(), nn.Linear(64, 16))
        self.prototypes = nn.Parameter(torch.randn(32, 16))
        actor_dim = obs_dim + 19 + (actions if actor_proprio_error else 0)
        if actor_proprio_error and (obs_dim != 45 or actions != 12):
            raise ValueError("Proprioceptive error requires the 45-channel A1 observation and 12 joints")
        if actor_type == "elu":
            self.actor = ELUActor(actor_dim, actions, actor_widths)
        elif actor_type == "popsan":
            self.actor = PopSANActor(actor_dim, actions, actor_widths, population=population,
                                     ticks=ticks, en_pop_dim=en_pop_dim,
                                     mean_range=self.en_mean_range, std=self.en_std,
                                     threshold=actor_threshold,
                                     freeze_encoder=freeze_encoder,
                                     intra_feedback=actor_intra_feedback)
        else:
            effective_actor_norm = normalization if actor_norm is None else actor_norm
            self.actor = LIFActor(
                actor_dim, actions, actor_widths, population, ticks, effective_actor_norm,
                output_norm=actor_output_norm, threshold=actor_threshold,
                output_spike=actor_output_spike, readout_mode=actor_readout_mode,
                surrogate=actor_surrogate, intra_feedback=actor_intra_feedback,
            )
        critic = []
        for inputs, outputs in zip((critic_dim, *critic_widths), critic_widths):
            critic.extend((nn.Linear(inputs, outputs), nn.ELU()))
        self.critic = nn.Sequential(*critic, nn.Linear(critic_widths[-1], 1))
        self.log_std = nn.Parameter(torch.zeros(actions))

    def estimate_history(self, obs, statistics="fixed"):
        sequence = obs.reshape(obs.shape[0], -1, self.obs_dim)[:, :self.history].flip(1)
        for layer in self.estimator:
            sequence = layer(sequence, statistics)
        state = self.estimate(sequence[:, -1])
        if self.estimate_trace is not None:
            # [教学] W·mean(S) = mean(W·S)。把归一化移到突触累加后，
            # 使两个线性头都接收二值脉冲，且等价于拼接 [S_T, mean(S)]。
            state = state + self.estimate_trace(sequence).mean(dim=1)
        return state[:, :3], F.normalize(state[:, 3:], dim=-1)

    def actor_input(self, obs, statistics="fixed"):
        with torch.no_grad():
            speed, latent = self.estimate_history(obs, statistics)
        latest = obs[:, :self.obs_dim]
        if self.actor_proprio_error:
            # [教学] A1 观测的关节角已减去默认姿态，且角度缩放为 1。
            error = 0.25 * latest[:, 33:45] - latest[:, 9:21]
            return torch.cat((latest, speed, latent, error), dim=-1)
        return torch.cat((latest, speed, latent), dim=-1)

    def forward(self, obs, statistics="fixed"):
        return self.actor(self.actor_input(obs, statistics), statistics)

    @torch.no_grad()
    def estimator_diagnostics(self, obs):
        sequence = obs.reshape(obs.shape[0], -1, self.obs_dim)[:, :self.history].flip(1)
        rows = []
        for index, cell in enumerate(self.estimator):
            sequence, voltages = cell.sequence(sequence, "fixed", record_voltage=True)
            voltage = torch.stack(voltages).float().flatten()
            quantiles = torch.quantile(voltage, voltage.new_tensor([.05, .5, .95]))
            rows.append({"layer": index, "threshold": cell.threshold, "firing_rate": float(sequence.mean()),
                         "membrane_p05_p50_p95": quantiles.tolist()})
        return rows

    def _target_input(self, successor):
        if self.target_mode == "zero_cmd":
            target_obs = successor[:, :self.obs_dim].clone()
            target_obs[:, :3] = 0
            return target_obs
        if self.target_mode == "himloco":
            return successor[:, 3:self.obs_dim + 3]
        if self.target_mode == "priv_vel_cmd":
            target_obs = successor[:, :self.obs_dim].clone()
            target_obs[:, :3] = successor[:, self.obs_dim:self.obs_dim + 3]
            return target_obs
        return successor[:, :self.obs_dim]

    def auxiliary_loss(self, obs, successor, swap_weight, estimator_stats="adapt", return_metrics=False):
        """Compute joint velocity-regression MSE and Sinkhorn-balanced SwAV prototype swap loss.

        Args:
            obs: Flattened proprioceptive history `(B, (H+1) * obs_dim)`, newest frame first.
            successor: Privileged next-step observation `(B, critic_dim)` providing ground-truth
                base velocity at slice `[obs_dim : obs_dim + 3]` and successor proprioception.
            swap_weight: Scalar weighting coefficient $\\lambda_{\\text{swap}}$ on the contrastive loss.
            estimator_stats: Normalization mode passed to GRSN `CaReBN` layers (`"adapt"` or `"fixed"`).
            return_metrics: If `True`, also returns prototype entropy and active prototype ratio.

        --- [教学导读：监控指标怎么看是否发生表征坍缩（Collapse）？】 ---
        - `velocity_loss`：机身三轴线速度预测 MSE，随训练应稳步下降至 `< 0.20`；
        - `swap_loss`：32 个原型的交叉熵互换损失（Sinkhorn-Knopp 3 次迭代强制均匀分配防止全聚到同一个原型）；
        - `prototype_entropy`：32 个原型的最大理论熵为 $\\ln(32) \\approx 3.4657$，训练日志中若保持在 `3.40 ~ 3.46` 且 `prototype_active_ratio == 1.0`，说明全部 32 个运动学/地形模式原型均健康激活、零坍缩！
        """
        speed, latent = self.estimate_history(obs, estimator_stats)
        target = F.normalize(self.target(self._target_input(successor)), dim=-1)
        prototypes = F.normalize(self.prototypes, dim=-1)
        student, teacher = latent @ prototypes.T, target @ prototypes.T

        def assignments(logits):
            with torch.no_grad():
                matrix = (logits.float() / 0.05).exp().T
                matrix /= matrix.sum().clamp_min(1e-12)
                for _ in range(3):
                    matrix /= matrix.sum(dim=1, keepdim=True).clamp_min(1e-12) * matrix.shape[0]
                    matrix /= matrix.sum(dim=0, keepdim=True).clamp_min(1e-12) * matrix.shape[1]
                return matrix.T * matrix.shape[1]

        temp = self.swap_temperature
        term_a = assignments(teacher) * (student / temp).log_softmax(-1)
        term_b = assignments(student) * (teacher / temp).log_softmax(-1)
        if self.swap_reduction == "mean":
            swap = -0.5 * (term_a.mean() + term_b.mean())
        else:
            swap = -0.5 * (term_a.sum(-1).mean() + term_b.sum(-1).mean())
        regression = F.mse_loss(speed, successor[:, self.obs_dim:self.obs_dim + 3])
        loss = regression + swap_weight * swap
        if not return_metrics:
            return loss, regression.detach(), swap.detach()
        with torch.no_grad():
            probs = (student / temp).softmax(-1).mean(0)
            proto_entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum())
            proto_active = float((probs > 1.0 / (2.0 * probs.numel())).float().mean())
        return loss, regression.detach(), swap.detach(), {"prototype_entropy": proto_entropy,
                                                          "prototype_active_ratio": proto_active}

    def calibrate(self, obs, commit=True):
        with torch.no_grad():
            self(obs, "calibrate")
            if commit:
                for item in self.modules():
                    if isinstance(item, CaReBN):
                        item.commit()

    def fused(self):
        model = copy.deepcopy(self).eval()
        for block in model.estimator:
            block.norm.fuse(block.projection)
        if hasattr(model.actor, "layers") and hasattr(model.actor, "norms"):
            for layer, norm in zip(model.actor.layers, model.actor.norms):
                if isinstance(norm, CaReBN):
                    norm.fuse(layer)
        return model


def shim_spike_inputs(model):
    """Return the set of `SHIM` submodule names receiving strictly binary `{0, 1}` spike tensors.

    --- [教学导读] ---
    供 `SynapticMeter` 统计能耗使用：
    - `estimator.0.projection` 接收连续 45D 本体观测，属于稠密乘法（MAC），**不在** 此集合中；
    - `estimator.1.projection`、所有 `forget`/`input_gate`、`estimate` 线性头，以及 `actor.layers.1..L` 均接收纯 `{0, 1}` 二值脉冲，全部按超低功耗稀疏累加（AC，0.9 pJ）精确计费！
    """
    names = set()
    if hasattr(model.actor, "layers"):
        start = 0 if hasattr(model.actor, "encoder") else 1
        names.update(f"actor.layers.{index}" for index in range(start, len(model.actor.layers)))
    recurrent = getattr(model.actor, "recurrent", None)
    if recurrent is not None:
        names.update(f"actor.recurrent.{index}" for index in range(len(recurrent)))
    names.add("estimate")
    if model.estimate_trace is not None:
        names.add("estimate_trace")
    for index, block in enumerate(model.estimator):
        if index:
            names.add(f"estimator.{index}.projection")
        if block.forget is not None:
            names.update((f"estimator.{index}.forget", f"estimator.{index}.input_gate"))
    return names
