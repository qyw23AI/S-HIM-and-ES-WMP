"""Population-coded and membrane-readout spiking actors for continuous motor control.

Provides `LIFActor` (supporting binary spike rate decoding, non-spiking LIF membrane
integration, and linear ablation readout) and `PopSANActor` (Gaussian receptive-field
population encoding with current-decaying LIF dynamics).

--- [教学导读] ---
【核心问题：二值脉冲 $\\{0, 1\\}$ 怎么精确控制四足机器人 12 个连续关节角度？】
四足机器人关节目标变化需要毫米/毫弧度级平滑分辨率。如果只用 1 个神经元跑 $T=5$ 步，输出发放率只有
$\\{0, 0.2, 0.4, 0.6, 0.8, 1.0\\}$ 六个离散台阶，会导致腿部剧烈高频抖动！
本模块实现两种高分辨率连续解码机制：
1. **群体解码（Population Decoding，`readout_mode="spike"`）**：每个关节分配 $P$ 个（如 $P=5$ 或 $10$）脉冲神经元组成一个神经元群，最后通过分组一维卷积 `Conv1d(groups=actions)` 加权求和，将分辨率提升 $P$ 倍且全程保持纯脉冲隐藏层 + 输出层！
2. **非脉冲膜电位读出（Non-spiking LIF Readout，`readout_mode="nlif"`）**：所有隐藏层严格保持二值脉冲（享受绝大部分突触的 AC 节能），仅最后一层 LIF 神经元只积分漏电、不截断发放，用连续膜电位均值解码动作——在单阶段冷启动盲走越障（`S-HIM L1/L4`）与事件跑酷（`ES-WMP E1`）中均展现出极高的梯度信噪比与收敛速度！
"""

import torch
from torch import nn

from .neurons import spike
from .normalization import CaReBN


def _encoder_spike(voltage, threshold=0.999):
    """Threshold spike with straight-through identity surrogate gradient for Gaussian population encoders."""
    return (voltage > threshold).to(voltage.dtype) + (voltage - voltage.detach())


def _rect_spike(voltage, threshold=0.5, window=0.5):
    """Threshold spike with rectangular boxcar surrogate gradient $\\mathbb{I}(|V - V_{\\text{th}}| \\le w)$."""
    surrogate = voltage.clamp(threshold - window, threshold + window)
    return (voltage > threshold).to(voltage.dtype) + (surrogate - surrogate.detach())


class LIFActor(nn.Module):
    """Multi-tick Leaky Integrate-and-Fire actor with grouped population readout.

    Args:
        inputs: Input feature dimension $D_{\\text{in}}$ (e.g., concatenated proprioception + latent vector).
        actions: Continuous action dimension $A$ (12 joint position targets for Unitree A1).
        widths: Tuple of hidden spiking layer widths, e.g., `(256, 128)`.
        population: Number of output neurons per action dimension $P$.
        ticks: Number of SNN simulation ticks $T$ per control decision.
        normalization: Normalization mode (`"care"`, `"tdbn"`, `"ln"`, or `"none"`).
        output_norm: Whether to normalize the pre-spike current of the final population layer in `"spike"` mode.
        threshold: LIF firing threshold $V_{\\text{th}}$.
        output_spike: Legacy boolean alias when `readout_mode` is `None`.
        readout_mode: Decoding head mode (`"spike"`, `"nlif"`, or `"linear"`).
        surrogate: Surrogate gradient shape (`"atan"` or `"rect"`).
        intra_feedback: Whether hidden layers receive recurrent current from the previous tick.

    --- [教学导读与计算优化细节] ---
    递归电流由同一隐藏层上一微步的二值脉冲产生。递归权重从零开始，保持前馈模型的初始动力学。

    注意第 80 行的 `self.static_projection = True`（静态首层投影复用优化）：
    - 在单次控制周期（如 20 ms）内，传给 Actor 的输入向量 `obs` 在 $T$ 个脉冲仿真微步（ticks）上是恒定不变的！
    - 如果傻瓜式地把 `obs` 复制 $T$ 份再过第一层 `Linear`，第一层的稠密乘法（MAC）就会白白算 $T$ 遍（浪费 $T$ 倍能耗与训练耗时）！
    - 开启 `static_projection=True` 后，第一层 `layer(obs)` 只算 **1 次**，再将得到的突触电流广播到 $T$ 个时间步进入脉冲动力学环路——前向数值与反向梯度 **100% 严格等价**（由 `tests/test_model_variants.py` 验证），但首层 MAC 能耗直接降低 $T$ 倍！
    """

    def __init__(self, inputs, actions, widths, population, ticks, normalization,
                 output_norm=False, threshold=1.0, output_spike=True,
                 readout_mode=None, surrogate="atan", *, intra_feedback=False):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(
            (inputs, *widths), (*widths, actions * population)
        ))
        resolved_mode = ("spike" if output_spike else "linear") if readout_mode is None else readout_mode
        if resolved_mode not in ("spike", "nlif", "linear"):
            raise ValueError(f"Unsupported readout_mode: {resolved_mode}")
        if surrogate not in ("atan", "rect"):
            raise ValueError(f"Unsupported surrogate: {surrogate}")
        self.normalization = normalization
        self.output_norm = output_norm
        self.threshold = threshold
        self.output_spike = resolved_mode == "spike"
        self.readout_mode = resolved_mode
        self.surrogate = surrogate
        norm_widths = (*widths, actions * population) if (output_norm and resolved_mode == "spike") else widths
        if normalization == "ln":
            self.norms = nn.ModuleList(nn.LayerNorm(width) for width in norm_widths)
        else:
            self.norms = nn.ModuleList(CaReBN(width, normalization) for width in norm_widths)
        # Grouped 1D convolution aggregates each action's P-neuron sub-population independently.
        # [教学] groups=actions 表示第 j 个关节只由专属于它的 P 个神经元线性加权解码，互不串扰
        self.readout = nn.Conv1d(actions, actions, population, groups=actions)
        self.actions = actions
        self.ticks = ticks
        self.static_projection = True
        self.intra_feedback = bool(intra_feedback)
        self.recurrent = None
        if self.intra_feedback:
            self.recurrent = nn.ModuleList(nn.Linear(width, width, bias=False) for width in widths)
            for layer in self.recurrent:
                nn.init.zeros_(layer.weight)

    def _apply_norm(self, index, current, statistics):
        if index >= len(self.norms):
            return current
        norm = self.norms[index]
        return norm(current) if isinstance(norm, nn.LayerNorm) else norm(current, statistics)

    def _run(self, obs, statistics="fixed", record_stats=False):
        value = obs[:, None].expand(-1, self.ticks, -1)
        rates, silent = [], []
        last = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            if index == last and self.readout_mode == "linear":
                projected = layer(value.mean(dim=1)).reshape(obs.shape[0], self.actions, -1)
                return self.readout(projected).squeeze(-1), rates, silent
            if index == 0 and self.static_projection:
                # Apply LayerNorm on the single frame cleanly, while keeping repeated ticks visible to CaReBN calibration.
                if index < len(self.norms) and isinstance(self.norms[index], nn.LayerNorm):
                    current = self.norms[index](layer(obs))[:, None].expand(-1, self.ticks, -1)
                else:
                    current = self._apply_norm(
                        index, layer(obs)[:, None].expand(-1, self.ticks, -1), statistics
                    )
            else:
                current = self._apply_norm(index, layer(value), statistics)
            if index == last and self.readout_mode == "nlif":
                # Non-spiking LIF readout integrates binary hidden spikes across ticks without firing or resetting.
                # [教学] NLIF 输出头：膜电位按 0.5 衰减积分隐藏层传来的二值脉冲电流，对 T 个微步膜电位取均值后解码连续动作
                fused_nlif = getattr(self, "_fused_nlif", None)
                if fused_nlif is not None and not record_stats and statistics == "fixed":
                    membrane_sequence = fused_nlif(current)
                else:
                    voltage = torch.zeros_like(current[:, 0])
                    membranes = []
                    for tick in current.unbind(1):
                        voltage = 0.5 * voltage + tick
                        membranes.append(voltage)
                    membrane_sequence = torch.stack(membranes, dim=1)
                membrane_mean = membrane_sequence.mean(dim=1)
                return self.readout(membrane_mean.reshape(obs.shape[0], self.actions, -1)).squeeze(-1), rates, silent
            recurrent = self.recurrent[index] if self.recurrent is not None and index < last else None
            fused = getattr(self, "_fused_sequence", None)
            if fused is not None and not record_stats and statistics == "fixed":
                value = fused(current, recurrent, self.threshold)
                continue
            voltage = torch.zeros_like(current[:, 0])
            pulses = []
            prev_fired = None
            for tick in current.unbind(1):
                if recurrent is not None and prev_fired is not None:
                    tick = tick + recurrent(prev_fired)
                voltage = 0.5 * voltage + tick
                fired = (
                    _rect_spike(voltage, self.threshold, 0.5)
                    if self.surrogate == "rect" else spike(voltage - self.threshold)
                )
                voltage = voltage - self.threshold * fired
                prev_fired = fired
                pulses.append(fired)
            value = torch.stack(pulses, dim=1)
            if record_stats:
                with torch.no_grad():
                    # [教学] 监控诊断指标：rates 理想区间约为 0.10~0.35；若 silent（死神经元比例）> 0.3 说明阈值过高或归一化偏置失调
                    rates.append(float(value.mean()))
                    silent.append(float((value.mean(dim=(0, 1)) == 0).float().mean()))
        rate = value.mean(dim=1).reshape(obs.shape[0], self.actions, -1)
        return self.readout(rate).squeeze(-1), rates, silent

    def forward_with_stats(self, obs, statistics="fixed"):
        """Compute continuous actions `(B, actions)` alongside per-layer `(firing_rates, silent_ratios)`."""
        return self._run(obs, statistics=statistics, record_stats=True)

    def forward(self, obs, statistics="fixed"):
        """Compute continuous action means `(B, actions)` from input feature vector `obs` `(B, inputs)`."""
        return self._run(obs, statistics=statistics, record_stats=False)[0]


class PopEncoder(nn.Module):
    """Learnable Gaussian receptive-field population spike encoder.

    Expands each scalar input channel $x_i$ into `en_pop_dim` bell-curve responses
    $a_{i,k} = \\exp\\!\\left(-\\frac{(x_i - \\mu_{i,k})^2}{2\\sigma_{i,k}^2}\\right)$ integrated over `ticks` steps.

    --- [教学导读] ---
    源自神经科学中的位置细胞/调谐曲线（Tuning Curves）：将单个连续实数维度（如关节角速度）展开成 `en_pop_dim=10` 个
    覆盖 `[-5, 5]` 不同感受野中心的脉冲神经元，使后续纯脉冲层无需浮点乘法即可感知输入幅值区间。
    """

    def __init__(self, obs_dim, en_pop_dim=10, ticks=5, mean_range=(-5.0, 5.0), std=0.3872983346):
        super().__init__()
        self.obs_dim = obs_dim
        self.en_pop_dim = en_pop_dim
        self.ticks = ticks
        centers = torch.linspace(mean_range[0], mean_range[1], en_pop_dim).view(1, 1, en_pop_dim)
        self.mean = nn.Parameter(centers.expand(1, obs_dim, en_pop_dim).clone())
        self.std = nn.Parameter(torch.full((1, obs_dim, en_pop_dim), float(std)))

    def forward(self, obs):
        """Encode continuous observations `(B, obs_dim)` into a length-`ticks` list of spike tensors `(B, obs_dim * en_pop_dim)`."""
        std = self.std.abs().clamp_min(1e-4)
        activity = torch.exp(-0.5 * ((obs.unsqueeze(-1) - self.mean) / std).pow(2)).reshape(obs.shape[0], -1)
        volt = torch.zeros_like(activity)
        pulses = []
        for _ in range(self.ticks):
            volt = volt + activity
            fired = _encoder_spike(volt)
            volt = volt - fired * 0.999
            pulses.append(fired)
        return pulses


class PopSANActor(nn.Module):
    """Population-coded Spiking Actor Network (PopSAN) with dual current/voltage decay.

    Implements coupled synaptic current decay ($\\alpha_I = 0.5$) and hard-reset membrane
    decay ($\\alpha_V = 0.75$) with optional intra-group recurrent feedback on the output population.

    --- [教学导读] ---
    本类复现并改进了 `FullySNNforLeggedRobots` / `PopSAN` 的群体编码脉冲 Actor，用于与 `LIFActor` 进行同环境横向消融：
    - 注意：在 `S-HIM` 短训对比实验（见 `docs/_archive/S-HIM-early/S-HIM第一次大范围短训方向总结.md`）中发现，当输入已经包含 `GRSN` 二值潜变量时，再套一层高斯 `PopEncoder` 会引入维度膨胀与梯度衰减，因此在单阶段 `S-HIM` 主线中 `LIFActor` 表现显著优于 `PopSANActor`，但保留 `PopSANActor` 作为关键消融对照。
    """

    def __init__(self, inputs, actions, widths, population=10, ticks=5, en_pop_dim=10,
                 mean_range=(-5.0, 5.0), std=0.3872983346, threshold=0.5, window=0.5,
                 freeze_encoder=False, intra_feedback=False):
        super().__init__()
        self.encoder = PopEncoder(inputs, en_pop_dim=en_pop_dim, ticks=ticks,
                                  mean_range=mean_range, std=std)
        if freeze_encoder:
            self.encoder.mean.requires_grad_(False)
            self.encoder.std.requires_grad_(False)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(
            (inputs * en_pop_dim, *widths), (*widths, actions * population)
        ))
        self.readout = nn.Conv1d(actions, actions, population, groups=actions)
        self.actions = actions
        self.population = population
        self.ticks = ticks
        self.threshold = threshold
        self.window = window
        self.intra_feedback = intra_feedback
        if intra_feedback:
            self.intra_weight = nn.Parameter(torch.zeros(actions, population, population))
            self.intra_bias = nn.Parameter(torch.zeros(actions, population))
        else:
            self.register_parameter("intra_weight", None)
            self.register_parameter("intra_bias", None)

    def _run(self, obs, record_stats=False):
        in_pulses = self.encoder(obs)
        batch = obs.shape[0]
        currents = [obs.new_zeros(batch, layer.out_features) for layer in self.layers]
        volts = [obs.new_zeros(batch, layer.out_features) for layer in self.layers]
        prev_spikes = [obs.new_zeros(batch, layer.out_features) for layer in self.layers]
        spike_sums = [obs.new_zeros(batch, layer.out_features) for layer in self.layers] if record_stats else None
        out_sum = obs.new_zeros(batch, self.layers[-1].out_features)
        last = len(self.layers) - 1
        for step in range(self.ticks):
            pre = in_pulses[step]
            for index, layer in enumerate(self.layers):
                trans = layer(pre)
                if index == last and step > 0 and self.intra_weight is not None and self.intra_bias is not None:
                    prev_group = prev_spikes[index].reshape(batch, self.actions, self.population)
                    trans = trans + (
                        torch.einsum("bjp,jqp->bjq", prev_group, self.intra_weight) + self.intra_bias
                    ).reshape(batch, -1)
                currents[index] = currents[index] * 0.5 + trans
                volts[index] = volts[index] * 0.75 * (1.0 - prev_spikes[index]) + currents[index]
                spk = _rect_spike(volts[index], self.threshold, self.window)
                prev_spikes[index] = spk
                pre = spk
                if spike_sums is not None:
                    spike_sums[index] = spike_sums[index] + spk.detach()
            out_sum = out_sum + prev_spikes[-1]
        rates, silent = [], []
        if spike_sums is not None:
            with torch.no_grad():
                for total in spike_sums:
                    mean_rate = total / self.ticks
                    rates.append(float(mean_rate.mean()))
                    silent.append(float((mean_rate.mean(dim=0) == 0).float().mean()))
        rate = (out_sum / self.ticks).reshape(batch, self.actions, -1)
        return self.readout(rate).squeeze(-1), rates, silent

    def forward_with_stats(self, obs, statistics="fixed"):
        """Compute continuous actions `(B, actions)` alongside per-layer `(firing_rates, silent_ratios)`."""
        return self._run(obs, record_stats=True)

    def forward(self, obs, statistics="fixed"):
        """Compute continuous action means `(B, actions)` from continuous observation `obs`."""
        return self._run(obs, record_stats=False)[0]
