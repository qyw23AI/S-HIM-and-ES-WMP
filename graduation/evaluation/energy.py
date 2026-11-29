"""Hardware-agnostic synaptic operation (MAC / AC) and theoretical energy accounting.

Hooks affine PyTorch modules (`Linear`, `Conv1d`, `Conv2d`, `GRUCell`) during live
rollouts to count dense multiply-accumulates (MAC, 4.6 pJ in 45 nm CMOS) and sparse
spike-driven accumulates (AC, 0.9 pJ in 45 nm CMOS) per control decision.

--- [教学导读] ---
【论文审稿人最关心的能耗公平性问题：你们是怎么算 SNN 能耗的？有没有虚标？】
在 SNN 顶会审稿中，最常见的质疑就是“把实数层也当成脉冲 AC 算”或“忽略了卷积边缘 padding 和 stride 的真实扇出”。
`SynapticMeter` 采用 **极其严苛且防作弊** 的统计机制：
1. **运行时二值强制断言**（第 56 行）：凡被声明为 `spike_inputs` 或 `event_inputs` 的层，前向 Hook 会实时检查输入张量是否 **严格只含 `{0, 1}`**！一旦混入任何非 0/1 浮点数（例如漏折了 BN 或用了 SEW 相加残差变成 `{0, 1, 2}`），立刻抛出 `ValueError` 拒绝按 AC 计费！
2. **精确卷积扇出计数**：对于脉冲卷积层，构造全 1 卷积核直接跑一次真实 `stride`/`padding`/`dilation`/`groups` 的卷积，精确算出每一个输入脉冲真实触发了多少次下游加法，绝不用粗略均值近似！
3. **双口径透明报告**：同时输出 `conservative_first_layer_mac`（保守口径：把事件相机首层卷积按稠密 MAC 算）与 `strict_event_ac`（异步事件流口径：首层按有事件像素触发的稀疏 AC 算），让审稿人无可挑剔。
"""
from collections import defaultdict
from contextlib import AbstractContextManager

import torch
from torch import nn
from torch.nn import functional as F


class SynapticMeter(AbstractContextManager):
    """Context manager counting exact dense MACs and spike-triggered ACs across registered modules.

    Args:
        model: `nn.Module` to instrument via forward hooks (typically fused prior to metering).
        spike_inputs: Iterable of module names receiving strictly binary `{0, 1}` hidden spikes.
        event_inputs: Iterable of stem module names receiving binary `{0, 1}` event-camera frames.

    --- [教学导读] ---
    典型用法：
    ```python
    fused_model = model.fused()  # 必须先将 CaReBN 折叠进权重！
    with SynapticMeter(fused_model, spike_inputs=fused_model.spike_layers(), event_inputs={"convs.0"}) as meter:
        action = fused_model(...)
    energy_report = meter.report(decisions=num_envs * steps, policy_hz=50)
    ```
    """

    def __init__(self, model, spike_inputs=(), event_inputs=()):
        self.model = model
        self.spike_inputs = set(spike_inputs)
        self.event_inputs = set(event_inputs)
        self.handles = []
        self.rows = defaultdict(lambda: {"mac": 0, "ac": 0, "spikes": 0, "sites": 0,
                                         "calls": 0, "event_dense_mac": 0})

    @torch.no_grad()
    def _count(self, name, module, inputs, output):
        source = inputs[0].detach()
        if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.GRUCell)):
            raise TypeError(f"Unrecognized affine layer {name}: {type(module)}")
        row = self.rows[name]
        row["calls"] += 1
        if isinstance(module, nn.GRUCell):
            # Dense 3-gate GRUCell (reset, update, new) over input and recurrent hidden vectors.
            row["mac"] += output.numel() * 3 * (module.input_size + module.hidden_size)
            return
        connections = output.numel() * module.weight[0].numel()
        if name not in self.spike_inputs and name not in self.event_inputs:
            row["mac"] += connections
            return
        if name in self.event_inputs:
            row["event_dense_mac"] += connections
        # Enforce strict binary {0, 1} contract on all layers billed as spike/event AC.
        if not torch.all((source == 0) | (source == 1)):
            raise ValueError(f"Declared spike input {name} contains nonbinary values")
        row["spikes"] += int(torch.count_nonzero(source))
        row["sites"] += source.numel()
        if isinstance(module, nn.Linear):
            row["ac"] += int(torch.count_nonzero(source)) * module.out_features
        else:
            operation = F.conv2d if isinstance(module, nn.Conv2d) else F.conv1d
            # Count every reached connection, with exact stride, padding and groups.
            weights = torch.ones_like(module.weight[:1]).expand(module.groups, -1, *module.weight.shape[2:]).contiguous()
            reached = operation(source.float(), weights.float(), stride=module.stride, padding=module.padding,
                                dilation=module.dilation, groups=module.groups)
            row["ac"] += int(reached.sum(dtype=torch.int64)) * (module.out_channels // module.groups)

    def __enter__(self):
        supported = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.GRUCell)
        registered = {name for name, m in self.model.named_modules() if isinstance(m, supported)}
        unknown = (self.spike_inputs | self.event_inputs) - registered
        if unknown:
            raise ValueError(f"Unknown spike layers: {sorted(unknown)}")
        for name, module in self.model.named_modules():
            if name in registered:
                self.handles.append(module.register_forward_hook(
                    lambda mod, args, output, name=name: self._count(name, mod, args, output)))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @staticmethod
    def totals(rows, decisions, policy_hz, *, conservative):
        """Aggregate per-decision MACs, ACs, energy (pJ), and continuous synaptic power (W)."""
        mac = sum(row["mac"] + (row["event_dense_mac"] if conservative else 0) for row in rows) / decisions
        ac = sum(row["ac"] for row in rows if not (conservative and row["event_dense_mac"])) / decisions
        # 45nm CMOS standard energy constants: E_MAC = 4.6 pJ, E_AC = 0.9 pJ (Horowitz, ISSCC 2014).
        pj = mac * 4.6 + ac * 0.9
        return {"mac_per_decision": mac, "ac_per_decision": ac, "energy_pj_per_decision": pj,
                "synaptic_power_w": pj * policy_hz * 1e-12}

    def report(self, decisions, policy_hz):
        """Compile per-layer firing statistics and dual-mode (`conservative` / `strict`) energy summaries."""
        if decisions <= 0 or policy_hz <= 0:
            raise ValueError("decisions and policy_hz must be positive")
        layers = {}
        for key, values in self.rows.items():
            rate = values["spikes"] / values["sites"] if values["sites"] else None
            layers[key] = {**values, "input_firing_rate": rate}
        conservative = self.totals(layers.values(), decisions, policy_hz, conservative=True)
        strict = self.totals(layers.values(), decisions, policy_hz, conservative=False)
        return {"decisions": decisions, "policy_hz": policy_hz, **conservative, "layers": layers,
                "conservative_first_layer_mac": conservative, "strict_event_ac": strict}
