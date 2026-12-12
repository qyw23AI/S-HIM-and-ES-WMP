"""Spiking neuron dynamics, surrogate-gradient Heaviside activation, and gated recurrent spiking cells.

Implements the arctangent surrogate spike function and the Gated Recurrent Spiking
Neuron (GRSN) state transition used for temporal proprioceptive and world-model memory.

--- [教学导读] ---
【核心痛点：为什么脉冲神经网络（SNN）不能直接用反向传播训练？】
脉冲神经元前向传播使用阶跃函数 $S = H(V - V_{\\text{th}}) \\in \\{0, 1\\}$，导数在除 $V = V_{\\text{th}}$（无穷大）外处处为 0，
导致链式法则梯度消失（Dead Neuron Problem）。本模块通过“直通估计器技巧（Straight-Through Estimator, STE）”优雅解决该问题。
"""

import math

import torch
from torch import nn

from .normalization import CaReBN


def spike(voltage):
    """Apply the Heaviside step threshold at zero with an arctangent surrogate gradient.

    Forward pass computes $s = \\mathbb{I}(v \\ge 0) \\in \\{0, 1\\}$.
    Backward pass substitutes $\\frac{\\partial s}{\\partial v} = \\frac{1}{1 + (\\pi v)^2}$.

    Args:
        voltage: Shifted membrane potential tensor $v = V - V_{\\text{th}}$ of arbitrary shape.

    Returns:
        Binary spike tensor in $\\{0.0, 1.0\\}$ matching `voltage.shape` and `voltage.dtype`.

    --- [教学导读与公式拆解] ---
    注意第 40 行的 PyTorch 经典技巧：`hard + (surrogate - surrogate.detach())`：
    1. **前向数值（Forward）**：`surrogate - surrogate.detach()` 在数值上恒等于 `0`，因此前向输出严格等于硬二值阶跃 `(voltage >= 0)`（只含 0 或 1，确保神经形态硬件 AC 纯加法性质不被破坏！）。
    2. **反向梯度（Backward）**：`(voltage >= 0)` 和 `surrogate.detach()` 对 `voltage` 的梯度均为 `0`，只有 `+ surrogate` 项保留计算图！
       对 $\\frac{1}{\\pi}\\arctan(\\pi v)$ 求导正好得到平滑钟形曲线 $\\frac{1}{1 + (\\pi v)^2}$：当膜电位接近阈值（$v \\approx 0$）时梯度最大为 $1$，远离阈值时平滑衰减但永不为 0，使深层/多时间步 SNN 也能稳定收敛。
    """
    surrogate = torch.atan(math.pi * voltage) / math.pi
    # [教学] STE 核心写法：前向走硬二值 {0, 1}，反向走反正切平滑导数 1 / (1 + (pi * v)^2)
    return (voltage >= 0).to(voltage.dtype) + (surrogate - surrogate.detach())


class GRSN(nn.Module):
    """Gated Recurrent Spiking Neuron (GRSN) layer with soft membrane reset and CaRe-BN input normalization.

    Maintains a 3-tuple recurrent state $(V_t, I_t, S_t) \\in \\mathbb{R}^{B \\times 3D}$ comprising
    post-reset membrane potential $V_t$, gated recurrent synaptic current $I_t$, and binary spike $S_t$.

    Args:
        inputs: Input feature dimension $D_{\\text{in}}$.
        width: Hidden spiking state width $D$.
        normalization: Normalization mode passed to `CaReBN` (`"care"`, `"tdbn"`, `"batch"`, or `"none"`).
        recurrent: If `True`, enables spike-driven forget and input gates over previous spikes $S_{t-1}$.
        threshold: Firing threshold $V_{\\text{th}} > 0$ (default: `1.0`).
        initial_bias: Optional scalar override for initial normalization bias.

    --- [教学导读与实验调参指南] ---
    【为什么盲走地形估计和事件世界模型不用普通 LIF，而用 GRSN？】
    普通 LIF 神经元的衰减率是固定常数，面对“机器人站在障碍物前暂停 25 步（事件相机全黑无输入）”的场景，
    膜电位会指数衰减归零而遗忘障碍物！GRSN 引入了由上一时刻脉冲 $S_{t-1}$ 驱动的遗忘门 `forget` 与输入门 `input_gate`：
    - 当 `recurrent=True` 时，`forget` 与 `input_gate` 的输入 `previous` 是纯二值脉冲 $S_{t-1} \\in \\{0, 1\\}^D$，在硬件上依然可以用稀疏累加（AC）高效计算；
    - 可学习参数 `self.beta` 经 Sigmoid 映射后控制每个神经元各自独立的膜时间常数 $\\beta_i \\in (0, 1)$。

    【关键调参经验】
    - `threshold`：在 `S-HIM` 粗糙地形长训（L4 配置）中，将 `grsn_threshold` 从 `1.0` 调至 `0.70` 能显著提升冷启动初期特征脉冲活性，加速速度估计收敛。
    """

    def __init__(self, inputs, width, normalization, recurrent=True, threshold=1.0, initial_bias=None):
        super().__init__()
        self.projection = nn.Linear(inputs, width)
        self.forget = nn.Linear(width, width) if recurrent else None
        self.input_gate = nn.Linear(width, width) if recurrent else None
        self.beta = nn.Parameter(torch.zeros(width))  # [教学] 初始为 0，经 sigmoid(0)=0.5 即默认半衰期为 1 步
        self.norm = CaReBN(width, normalization)
        self.threshold = threshold
        if initial_bias is not None:
            if normalization == "none":
                raise ValueError("GRSN normalization bias requires an active normalization")
            with torch.no_grad():
                self.norm.bias.fill_(initial_bias)

    def empty_state(self, batch):
        """Allocate a zero-initialized packed state tensor `[V_0, I_0, S_0]` of shape `(B, 3 * width)`."""
        # [教学] 将 (voltage, current, previous_spike) 沿最后一维拼成 3*width 的单一张量，方便与环境 done 掩码直接相乘清零
        return self.beta.new_zeros(batch, 3 * self.beta.numel())

    def step(self, value, state):
        """Advance recurrent state by one step given pre-normalized input current `value` `(B, width)`."""
        pulse, state, _ = self.transition(value, state)
        return pulse, state

    def transition(self, value, state):
        """Compute one GRSN state update, returning `(pulse, next_state, pre_reset_voltage)`.

        --- [教学导读：状态转移四步曲】 ---
        1. 拆包上一时刻状态：`voltage` ($V_{t-1}$)、`current` ($I_{t-1}$)、`previous` ($S_{t-1}$)，形状均为 `(B, D)`；
        2. 门控突触电流更新：$f_t = \\sigma(W_f S_{t-1} + b_f)$，$I_t = f_t \\odot I_{t-1} + (1 - f_t) \\odot \\text{ReLU}(W_i S_{t-1} + b_i)$；
        3. 膜电位漏电积分：$V_t^- = \\beta \\odot V_{t-1} + (1 - \\beta) \\odot (x_t + I_t)$；
        4. 发放与软重置（Soft Reset）：$S_t = H(V_t^- - V_{\\text{th}})$，重置后电位保留超调余量 $V_t = V_t^- - V_{\\text{th}} S_t$（软重置比硬归零保留更多幅值信息，控制精度更高）。
        """
        voltage, current, previous = state.chunk(3, dim=-1)
        if self.forget is not None:
            forget = self.forget(previous).sigmoid()
            current = forget * current + (1 - forget) * self.input_gate(previous).relu()
        beta = self.beta.sigmoid()
        voltage = beta * voltage + (1 - beta) * (value + current)
        pulse = spike(voltage - self.threshold)
        # Soft reset subtracts `threshold` on spike rather than zeroing membrane residual.
        return pulse, torch.cat((voltage - self.threshold * pulse, current, pulse), dim=-1), voltage

    def forward(self, sequence, statistics):
        """Unroll GRSN across a temporal sequence `(B, T, D_in)` and return spikes `(B, T, width)`."""
        return self.sequence(sequence, statistics)[0]

    def sequence(self, sequence, statistics, record_voltage=False):
        """Project, normalize, and unroll a chronological input sequence `(B, T, D_in)`.

        --- [教学导读] ---
        注意时间轴顺序约定：传入 `sequence` 的第 1 维必须按 **从旧到新（oldest-first: $t-H+1 \\to t$）** 排列，
        这样循环展开完最后一个时间步 `[:, -1]` 恰好对应当前时刻 $t$ 聚合了全部历史上下文的脉冲表征！
        """
        # Unroll one cell update per historical control frame, oldest first.
        state = self.empty_state(sequence.shape[0])
        rows = []
        voltages = []
        # [教学] 先对整段序列一次性做线性投影 + CaReBN 归一化（矩阵并行极快），再沿时间步循环更新门控状态
        input_current = self.norm(self.projection(sequence), statistics)
        fused = getattr(self, "_fused_sequence", None)
        if fused is not None and not record_voltage and statistics in ("fixed", "batch"):
            return fused(self, input_current), voltages
        for value in input_current.unbind(1):
            pulse, state, voltage = self.transition(value, state)
            rows.append(pulse)
            if record_voltage:
                voltages.append(voltage)
        return torch.stack(rows, dim=1), voltages


def if_sequence(current, threshold=1.0):
    """Integrate-and-Fire (IF) neuron unrolled along leading time axis `(T, B, ...)` with hard reset.

    --- [教学导读] ---
    用于 `ES-Parkour` 视觉基线：无漏电（$\\beta=1$）积分发放，使用 `1 - fired.detach()` 实现硬重置（发放后膜电位归零，且重置操作不截断前序梯度）。
    """
    voltage = torch.zeros_like(current[0])
    result = []
    for tick in current.unbind(0):
        voltage = voltage + tick
        fired = spike(voltage - threshold)
        voltage = voltage * (1 - fired.detach())
        result.append(fired)
    return torch.stack(result)


def sequence_layer(layer, sequence):
    """Apply a spatial/channel module `layer` independently across leading `(T, B)` dimensions."""
    return layer(sequence.flatten(0, 1)).unflatten(0, sequence.shape[:2])
