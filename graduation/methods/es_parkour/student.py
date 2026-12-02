"""Event-driven Integrate-and-Fire ResNet-18 student (`ESStudent`) implementing ES-Parkour (ICME 2025).

Implements the two-stream perception-and-control student from Zhang et al. (*ES-Parkour:
Event-driven Spiking Neural Networks for Quadruped Robot Parkour*, ICME 2025):
- 10 Hz event-frame visual backbone: Spiking ResNet-18 (`base=64`, `T=4` IF ticks, `11.18M` params)
  supporting post-addition IF (`"if"`), Spike-Element-Wise addition (`"sew-add"`, Fang et al.,
  NeurIPS 2021), and strictly binary Spike-Element-Wise OR (`"sew-or"`, `A + B - A*B` in `{0, 1}`);
- Temporal fusion & heading head: dense `GRUCell` fusing pooled visual spike rates with 44-D
  proprioception (yaw command stripped), plus linear target-yaw predictor `direction`;
- 50 Hz motor head: 3-layer Spiking IF MLP (`[512, 256, 128] -> 12`, `T=4` ticks, `0.26M` params)
  with static first-layer projection reuse matching Eq. (10) first-layer FLOP accounting.

--- [教学导读] ---
作为 `ES-WMP` 论文最核心的同代视觉脉冲基线（ICME 2025 `ES-Parkour` 严格论文复现版）：
1. **严格的论文架构对齐**：
   - 视觉骨干采用 `base=64` 的 18 层脉冲残差网络（`stem 7x7 + 4 stages x 2 BasicBlocks = 11.18M` 参数，完全对齐原论文 Table III 的 `11.19M`），时间步 `T=4`，神经元为硬重置无漏电 `IF`（Integrate-and-Fire）；
   - 控制头采用 3 层脉冲 `IF-MLP [512, 256, 128] -> 12`（`0.26M` 参数，完全对齐原论文 Table III 的 `0.26M`），将 `[本体44维, GRU隐状态, 预测航向角yaw]` 映射为 12 维关节目标角。
2. **首层静态投影复用（对齐原论文 Eq. 10 能耗公式）**：
   - 原论文 Eq. (10) 明确指出首层事件卷积能耗为 $E_{\\text{MAC}} \\cdot \\text{FLOP}_1^{\\text{SNNConv}}$（不乘时间步 $T$），因为单帧事件图在 $T=4$ 个脉冲微步内恒定不变；`static_stem=True` 与 `static_actor_first=True` 仅计算 1 次首层投影再沿时间维广播，数学输出与反向梯度 100% 等价，训练提速近 4 倍且严格对齐原论文能耗统计口径。
3. **残差连接模式（`sew-add` vs `sew-or` vs `if`）**：
   - 朴素 `if + batch` 在 18 层硬重置 IF 网络中会出现深层脉冲消失（`blocks.4..7` 全静默）；
   - 原论文引用的 `[27] SEW-ResNet` 提供相加门 `sew-add`（激活值 $\\in \\{0, 1, 2\\}$）与逻辑或门 `sew-or`（$A + B - AB \\in \\{0, 1\\}$，严格保持纯二值脉冲，使第 $2..N$ 层卷积 100% 享受 `0.9 pJ` 纯加法 AC 能耗！）。
"""

import torch
from torch import nn
from torch.nn import functional as F

from graduation.snn.neurons import if_sequence, sequence_layer
from graduation.snn.normalization import CaReBN


def make_norm(channels, normalization, threshold):
    """Instantiate spatial/channel normalization (`BatchNorm2d` or `CaReBN` in `tdbn`/`care` mode)."""
    if normalization == "batch":
        return nn.BatchNorm2d(channels)
    norm = CaReBN(channels, normalization, threshold)
    if normalization == "tdbn":
        with torch.no_grad():
            norm.bias.fill_(threshold / 2)
    return norm


def normalize_spatial(norm, current, statistics=None):
    """Apply `norm` across `(T, B, C, H, W)` pre-synaptic currents."""
    if isinstance(norm, CaReBN):
        mode = statistics if statistics is not None else ("adapt" if norm.training else "fixed")
        return norm(current.movedim(2, -1), mode).movedim(-1, 2)
    return sequence_layer(norm, current)


class SpikeBlock(nn.Module):
    """Two-convolution spiking residual block supporting `if`, `sew-add`, and binary `sew-or` gates.

    --- [教学导读] ---
    对应 Fang et al. (NeurIPS 2021) 的 Spike-Element-Wise BasicBlock：
    - `sew-add`：$O = S_{\\text{main}} + S_{\\text{shortcut}} \\in \\{0, 1, 2\\}$，恒等梯度直通但下游卷积输入含 `2`；
    - `sew-or`：$O = S_{\\text{main}} + S_{\\text{shortcut}} - S_{\\text{main}} \\odot S_{\\text{shortcut}} \\in \\{0, 1\\}$，既保留恒等捷径梯度（当 $S_{\\text{main}}=0$ 时导数为 1），又严格保证输出为 `{0, 1}` 纯二值脉冲！
    """

    def __init__(self, inputs, channels, stride, normalization="batch", threshold=1.0, residual="if"):
        super().__init__()
        if residual not in ("if", "sew-add", "sew-or"):
            raise ValueError(f"Unsupported residual mode: {residual!r}")
        self.threshold = threshold
        self.residual = residual
        self.first = nn.Conv2d(inputs, channels, 3, stride, 1, bias=False)
        self.norm1 = make_norm(channels, normalization, threshold)
        self.second = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.norm2 = make_norm(channels, normalization, threshold)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(inputs, channels, 1, stride, bias=False),
                make_norm(channels, normalization, threshold),
            )
            if stride != 1 or inputs != channels
            else nn.Identity()
        )

    def forward(self, value, statistics=None):
        pulses = if_sequence(normalize_spatial(self.norm1, sequence_layer(self.first, value), statistics), self.threshold)
        current = normalize_spatial(self.norm2, sequence_layer(self.second, pulses), statistics)
        shortcut = value
        if isinstance(self.shortcut, nn.Sequential):
            shortcut = normalize_spatial(self.shortcut[1], sequence_layer(self.shortcut[0], value), statistics)
            if self.residual in ("sew-add", "sew-or"):
                shortcut = if_sequence(shortcut, self.threshold)
        if self.residual == "sew-add":
            return if_sequence(current, self.threshold) + shortcut
        if self.residual == "sew-or":
            post = if_sequence(current, self.threshold)
            return post + shortcut - post * shortcut
        return if_sequence(current + shortcut, self.threshold)


class ESStudent(nn.Module):
    """Event-driven Spiking ResNet-18 + GRU + Spiking IF-MLP student policy from ES-Parkour.

    Args:
        proprio: Proprioceptive vector dimension without yaw command (44 for Unitree A1).
        actions: Continuous joint action dimension (12 for Unitree A1).
        base: Stem channel width of Spiking ResNet-18 (`64` in ES-Parkour Table III = `11.18M` params).
        latent: Recurrent `GRUCell` hidden state dimension (`64` legacy default, `128` paper preset).
        ticks: Number of IF simulation timesteps $T$ (`4` in ES-Parkour Section III-A).
        normalization: Normalization mode (`"batch"`, `"tdbn"`, or `"care"`).
        threshold: Integrate-and-Fire membrane threshold $V_{\\text{th}}$.
        residual: Residual block spike combination (`"if"`, `"sew-add"`, or `"sew-or"`).
        actor_widths: Hidden widths of the 3-layer Spiking IF MLP (`(512, 256, 128)` in Table III).
        static_stem: Compute `stem(events)` once before broadcasting across `ticks` (Eq. 10 exact).
        static_actor_first: Compute `actor[0](state)` once before broadcasting across `ticks`.

    --- [教学导读] ---
    与 `ES-WMP` 的核心机制差异：
    - `ES-Parkour` 采用 **深层帧级重编码架构**（18 层 ResNet 每帧重跑 + 连续 `GRUCell` 融合 + 纯动作/航向蒸馏），参数量达 `11.5M`，且在 `Stop-and-Go` 急停无事件黑障下缺乏世界模型重构监督与零帧静默门控；
    - `yaw_override` 参数专门用于在闭环蒸馏训练早期支持 `[7] Extreme Parkour` 的 MTS 航向门控（当 $|\\hat{\\psi} - \\psi^*| \\ge 0.6$ 时用真值航向稳定策略输入，而在 `eval` 阶段始终为 `None`，100% 使用学生自身预测的 `yaw`）。
    """

    def __init__(
        self,
        proprio,
        actions,
        base=64,
        latent=64,
        ticks=4,
        normalization="batch",
        threshold=1.0,
        residual="if",
        actor_widths=(512, 256, 128),
        static_stem=True,
        static_actor_first=True,
    ):
        super().__init__()
        self.ticks = int(ticks)
        self.threshold = float(threshold)
        self.residual = residual
        self.normalization = normalization
        self.actor_widths = tuple(int(w) for w in actor_widths)
        self.static_stem = bool(static_stem)
        self.static_actor_first = bool(static_actor_first)

        self.stem = nn.Conv2d(2, base, 7, 2, 3, bias=False)
        self.stem_norm = make_norm(base, normalization, self.threshold)
        blocks = []
        width = base
        for stage in range(4):
            out = base * 2 ** stage
            opts = (normalization, self.threshold, residual)
            blocks.extend((SpikeBlock(width, out, 2 if stage else 1, *opts), SpikeBlock(out, out, 1, *opts)))
            width = out
        self.blocks = nn.Sequential(*blocks)
        self.fuse = nn.GRUCell(width + proprio, latent)
        self.direction = nn.Linear(latent, 1)
        widths = self.actor_widths
        self.actor = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip((proprio + latent + 1, *widths), (*widths, actions))
        )
        self.actor_norms = (
            nn.ModuleList(make_norm(w, normalization, self.threshold) for w in widths)
            if normalization != "batch"
            else nn.ModuleList()
        )

    def observe(self, events, proprio, memory, trace=None, *, statistics=None, return_stats=False):
        """Encode one 10 Hz `(B, 2, H, W)` event frame and update the recurrent `GRUCell` state."""
        if self.static_stem:
            # Project static binary event frame once (matches Eq. 10 FLOP_1^SNNConv), then broadcast over T ticks.
            stem_proj = self.stem(events)[None].expand(self.ticks, -1, -1, -1, -1)
        else:
            stem_proj = sequence_layer(self.stem, events[None].expand(self.ticks, -1, -1, -1, -1))
        current = normalize_spatial(self.stem_norm, stem_proj, statistics)
        pulses = if_sequence(current, self.threshold)
        if trace is not None:
            trace["stem"] = pulses
        pulses = F.max_pool2d(pulses.flatten(0, 1), 3, 2, 1).unflatten(0, pulses.shape[:2])
        block_rates = [float((pulses != 0).float().mean())] if return_stats else None
        for index, block in enumerate(self.blocks):
            pulses = block(pulses, statistics=statistics)
            if trace is not None:
                trace[f"blocks.{index}"] = pulses
            if return_stats:
                with torch.no_grad():
                    block_rates.append(float((pulses != 0).float().mean()))
        features = pulses.mean(dim=(0, 3, 4))
        updated = self.fuse(torch.cat((features, proprio), dim=-1), memory)
        return (updated, block_rates) if return_stats else updated

    def forward(self, proprio, memory, trace=None, *, yaw_override=None, statistics=None, return_stats=False):
        """Decode continuous 50 Hz joint actions `(B, actions)` and predicted yaw `(B, 1)`."""
        yaw = self.direction(memory)
        yaw_in = yaw if yaw_override is None else yaw_override
        state = torch.cat((proprio, memory, yaw_in), dim=-1)
        pulse = None
        actor_rates, actor_silent = ([], []) if return_stats else (None, None)
        for index, layer in enumerate(self.actor[:-1]):
            if index == 0 and self.static_actor_first:
                current = layer(state)[None].expand(self.ticks, -1, -1)
            else:
                if index == 0:
                    pulse = state[None].expand(self.ticks, -1, -1)
                current = layer(pulse)
            if len(self.actor_norms):
                norm = self.actor_norms[index]
                mode = statistics if statistics is not None else ("adapt" if self.training else "fixed")
                current = norm(current, mode)
            pulse = if_sequence(current, self.threshold)
            if trace is not None:
                trace[f"actor.{index + 1}.input"] = pulse
            if return_stats:
                with torch.no_grad():
                    actor_rates.append(float(pulse.mean()))
                    actor_silent.append(float((pulse.mean(dim=(0, 1)) == 0).float().mean()))
        action = self.actor[-1](pulse).mean(dim=0)
        return (action, yaw, actor_rates, actor_silent) if return_stats else (action, yaw)

    @torch.no_grad()
    def commit_norms(self):
        """Commit accumulated `"calibrate"` population statistics on all `CaReBN` layers."""
        for module in self.modules():
            if isinstance(module, CaReBN):
                module.commit()

    @torch.no_grad()
    def visual_response(self, event, proprio, memory):
        """Hold proprioception and memory fixed while replacing only the event frame with zeros."""
        training = self.training
        self.eval()
        try:
            traces = [{}, {}]
            hidden, action = [], []
            for frame, trace in zip((event, torch.zeros_like(event)), traces):
                hidden.append(self.observe(frame, proprio, memory, trace))
                action.append(self(proprio, hidden[-1], trace)[0])
            layers = {}
            for name, actual in traces[0].items():
                zero = traces[1][name]
                layers[name] = {
                    "active_fraction": float((actual != 0).float().mean()),
                    "zero_frame_active_fraction": float((zero != 0).float().mean()),
                    "max_abs_delta": float((actual - zero).abs().max()),
                }
            return {
                "active_event_pixels": int(event.sum()),
                "gru_max_abs_delta": float((hidden[0] - hidden[1]).abs().max()),
                "action_max_abs_delta": float((action[0] - action[1]).abs().max()),
                "layers": layers,
            }
        finally:
            self.train(training)


def es_spike_inputs(model):
    """Return affine module names receiving strictly binary `{0, 1}` spikes for `SynapticMeter`."""
    names = {f"actor.{i}" for i in range(1, len(model.actor))}
    for i, block in enumerate(model.blocks):
        names.add(f"blocks.{i}.second")
        # SEW-ADD produces {0, 1, 2} activations after its first block; IF and SEW-OR remain strictly {0, 1}.
        if i == 0 or block.residual != "sew-add":
            names.add(f"blocks.{i}.first")
            if isinstance(block.shortcut, nn.Sequential):
                names.add(f"blocks.{i}.shortcut.0")
    return names
