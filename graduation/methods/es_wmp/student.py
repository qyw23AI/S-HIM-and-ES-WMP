"""Event-Spiking World Model Perception (ES-WMP) student architectures and distillation losses.

Implements three event-driven visual backbones (`"legacy"` global-pooled SCNN, `"spatial"`
grid-preserving SCNN, and `"sew"` binary SEW-OR residual SCNN), asynchronous dual-rate
world/proprioceptive recurrent spiking memory (`GRSN`, `LIF`, or `GRU` control), optional
event-gated zero-frame silence, and exact CaRe-BN folding with auxiliary-head pruning.

--- [教学导读与架构演进脉络] ---
【ES-WMP 为什么要从 `legacy` 升级到 `spatial` / `sew` + `dual_rate` 双速率架构？】
1. **解决空间几何丢失（`arch="spatial"` / `"sew"`）**：
   - 早期 `legacy` 架构在卷积末端做了全局平均池化（Global AvgPool），把整个画面的事件压缩成一维均值向量，导致机器人分不清沟壑在脚尖前 10cm 还是 1m 外！
   - `spatial` 保留 `4×4` 空间网格（`spatial_grid=4`），`sew` 进一步引入严格二值残差门 `sew_or()`（保证残差相加后依然是 `{0, 1}` 而不退化为 `{0, 1, 2}` 多值整数，使下游卷积 100% 保持纯加法 AC！）。
2. **异步双速率解耦（`dual_rate=True`）—— 对齐真实硬件传感器频率**：
   - 事件视觉与世界模型记忆（`self.memory`，如 256 维 `GRSN`）仅在相机到达帧周期（`update_wm=True`，10 Hz，每 5 个控制步一次）时才更新一次，平时保持潜状态零功耗驻留；
   - 本体高频分支（`self.prop_memory`，50 Hz，每 20 ms 控制步更新）实时跟踪关节与姿态微调；
   - 部署折叠 `fused()` 时自动剪除仅训练期使用的辅助预测头（`world_aux` 512D RSSM 确定性状态头与 `yaw_head` 航向辅助头），做到推理零冗余！
3. **空帧零脉冲门控（`event_gated_vision=True`，v3 关键改进）**：
   - 当机器人在障碍物前停稳、`events` 全为 0 时，`CaReBN` 的正初始偏置原本仍会产生约 22.5% 的“幻觉背景脉冲”，不断冲刷 `GRSN` 记忆；开启 `event_gated_vision` 后，一旦检测到全零事件帧直接将视觉脉冲精确门控为 `0`，真正实现神经形态硬件“无事件即零视觉功耗 + 零噪声记忆保持”！
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from graduation.snn.neurons import GRSN, spike
from graduation.snn.normalization import CaReBN
from graduation.snn.population_actor import LIFActor, _rect_spike


def _norm2d(norm, current, statistics="fixed"):
    return norm(current.movedim(1, -1), statistics).movedim(-1, 1)


def _lif_ticks(current_bt, threshold=0.5, surrogate="atan"):
    """Integrate [B, T, ...] input current with 0.5 leak and soft reset, returning binary spikes."""
    voltage = torch.zeros_like(current_bt[:, 0])
    pulses = []
    for tick in current_bt.unbind(1):
        voltage = 0.5 * voltage + tick
        fired = (
            _rect_spike(voltage, threshold, 0.5)
            if surrogate == "rect" else spike(voltage - threshold)
        )
        voltage = voltage - threshold * fired
        pulses.append(fired)
    return torch.stack(pulses, dim=1)


def sew_or(primary, shortcut):
    """Binary SEW-OR residual gate: strictly `{0, 1}` forward with smooth probabilistic-OR surrogate backward.

    Forward: $\\mathbb{I}(p + s > 0.5) \\in \\{0, 1\\}$.
    Backward surrogate: $\\frac{\\partial}{\\partial (p, s)}(p + s - p \\cdot s)$.

    --- [教学导读] ---
    普通 SEW-ResNet 若使用 `ADD` 残差（`primary + shortcut`），当主分支和捷径同时发脉冲时输出为 `2`！
    输入一旦出现 `{0, 1, 2}`，下一层卷积就必须做乘法（或者拆两次加法），会被 `SynapticMeter` 严格判定为非二值并退化为稠密 MAC！
    `sew_or` 用逻辑或（OR）保证前向严格属于 `{0, 1}`，反向用概率或 $p + s - ps$ 提供平滑非零导数，鱼与熊掌兼得。
    """
    soft = primary + shortcut - primary * shortcut
    hard = ((primary + shortcut) > 0.5).to(primary.dtype)
    return hard + (soft - soft.detach())


class SEWOrBlock(nn.Module):
    """Spiking residual block using binary SEW-OR so downstream convolutions stay pure AC."""

    def __init__(self, in_channels, out_channels, stride=2, normalization="care",
                 threshold=0.5, surrogate="atan"):
        super().__init__()
        self.threshold = threshold
        self.surrogate = surrogate
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=True)
        self.norm1 = CaReBN(out_channels, normalization, threshold=threshold)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=True)
        self.norm2 = CaReBN(out_channels, normalization, threshold=threshold)
        if stride != 1 or in_channels != out_channels:
            self.down_conv = nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=True)
            self.down_norm = CaReBN(out_channels, normalization, threshold=threshold)
        else:
            self.down_conv = None
            self.down_norm = None

    def forward(self, pulses, statistics="fixed"):
        b, t = pulses.shape[:2]
        flat = pulses.flatten(0, 1)
        cur1 = _norm2d(self.norm1, self.conv1(flat), statistics).unflatten(0, (b, t))
        spk1 = _lif_ticks(cur1, self.threshold, self.surrogate)
        cur2 = _norm2d(self.norm2, self.conv2(spk1.flatten(0, 1)), statistics).unflatten(0, (b, t))
        spk2 = _lif_ticks(cur2, self.threshold, self.surrogate)
        if self.down_conv is not None:
            sc_cur = _norm2d(self.down_norm, self.down_conv(flat), statistics).unflatten(0, (b, t))
            sc = _lif_ticks(sc_cur, self.threshold, self.surrogate)
        else:
            sc = pulses
        return sew_or(spk2, sc)

    def fuse_norms(self):
        self.norm1.fuse(self.conv1)
        self.norm2.fuse(self.conv2)
        if self.down_conv is not None:
            self.down_norm.fuse(self.down_conv)


class EventSpikingWMP(nn.Module):
    def __init__(
        self,
        proprio_dim=45,
        latent_dim=512,
        actions=12,
        memory_width=128,
        channels=(16, 32, 64),
        normalization="care",
        memory="grsn",
        grsn_threshold=1.0,
        grsn_bias=None,
        *,
        arch="legacy",
        vision_ticks=1,
        vision_threshold=0.5,
        vision_surrogate="atan",
        spatial_grid=4,
        dual_rate=False,
        wm_latent_dim=32,
        prop_latent_dim=35,
        prop_memory="grsn",
        prop_memory_width=64,
        actor_input_mode="full",
        actor_widths=(256, 128),
        actor_population=5,
        actor_ticks=4,
        actor_norm=None,
        actor_readout_mode="spike",
        actor_surrogate="atan",
        actor_threshold=1.0,
        aux_deter_head=False,
        aux_yaw_head=False,
        event_gated_vision=False,
    ):
        super().__init__()
        if arch not in ("legacy", "spatial", "sew"):
            raise ValueError(f"Unsupported arch: {arch}")
        if vision_ticks <= 0 or spatial_grid <= 0:
            raise ValueError("vision_ticks and spatial_grid must be positive")
        if memory not in ("grsn", "lif", "gru"):
            raise ValueError(f"Unsupported memory: {memory}")
        if prop_memory not in ("grsn", "lif", "none"):
            raise ValueError(f"Unsupported prop_memory: {prop_memory}")
        if actor_input_mode not in ("wmp70", "full"):
            raise ValueError(f"Unsupported actor_input_mode: {actor_input_mode}")

        self.arch = arch
        self.dual_rate = bool(dual_rate)
        self.proprio_dim = int(proprio_dim)
        self.latent_dim = int(latent_dim)
        self.actions = int(actions)
        self.memory_type = memory
        self.memory_width = int(memory_width)
        self.channels = tuple(int(c) for c in channels)
        self.vision_ticks = int(vision_ticks)
        self.vision_threshold = float(vision_threshold)
        self.vision_surrogate = vision_surrogate
        self.spatial_grid = int(spatial_grid)
        self.wm_latent_dim = int(wm_latent_dim)
        self.prop_latent_dim = int(prop_latent_dim)
        self.prop_memory_type = prop_memory if self.dual_rate else "none"
        self.prop_memory_width = int(prop_memory_width)
        self.actor_input_mode = actor_input_mode
        self.event_gated_vision = bool(event_gated_vision)

        if arch == "legacy":
            self.convs = nn.ModuleList(
                nn.Conv2d(inputs, outputs, 3, 2, 1)
                for inputs, outputs in zip((2, *self.channels[:-1]), self.channels)
            )
            self.conv_norms = nn.ModuleList(CaReBN(width, normalization) for width in self.channels)
            self.sew_blocks = nn.ModuleList()
            self.vision_feature_dim = self.channels[-1]
            self.vision_dim = self.vision_feature_dim
        elif arch == "spatial":
            self.convs = nn.ModuleList(
                nn.Conv2d(inputs, outputs, 3, 2, 1, bias=True)
                for inputs, outputs in zip((2, *self.channels[:-1]), self.channels)
            )
            self.conv_norms = nn.ModuleList(
                CaReBN(width, normalization, threshold=self.vision_threshold) for width in self.channels
            )
            self.sew_blocks = nn.ModuleList()
            self.vision_feature_dim = self.channels[-1] * self.spatial_grid * self.spatial_grid
            self.vision_dim = self.vision_ticks * self.vision_feature_dim
        else:
            self.convs = nn.ModuleList([nn.Conv2d(2, self.channels[0], 3, 2, 1, bias=True)])
            self.conv_norms = nn.ModuleList([
                CaReBN(self.channels[0], normalization, threshold=self.vision_threshold)
            ])
            self.sew_blocks = nn.ModuleList(
                SEWOrBlock(
                    in_ch, out_ch, stride=2, normalization=normalization,
                    threshold=self.vision_threshold, surrogate=self.vision_surrogate,
                )
                for in_ch, out_ch in zip(self.channels[:-1], self.channels[1:])
            )
            self.vision_feature_dim = self.channels[-1] * self.spatial_grid * self.spatial_grid
            self.vision_dim = self.vision_ticks * self.vision_feature_dim

        resolved_actor_norm = normalization if actor_norm is None else actor_norm
        if not self.dual_rate:
            self.vis_proj = None
            self.gru_norm = None
            wm_in_dim = self.vision_dim + self.proprio_dim
            self.memory = (
                nn.GRUCell(wm_in_dim, self.memory_width)
                if memory == "gru" else GRSN(
                    wm_in_dim, self.memory_width, normalization,
                    recurrent=memory == "grsn", threshold=grsn_threshold, initial_bias=grsn_bias,
                )
            )
            self.world = nn.Linear(self.memory_width, self.latent_dim)
            self.wm_head = None
            self.world_aux = None
            self.yaw_head = None
            self.prop_memory = None
            self.prop_head = None
            self.actor = LIFActor(
                self.latent_dim + self.proprio_dim, self.actions, tuple(actor_widths),
                actor_population, actor_ticks, resolved_actor_norm,
                threshold=actor_threshold, readout_mode=actor_readout_mode, surrogate=actor_surrogate,
            )
        else:
            self.vis_proj = nn.Linear(self.vision_feature_dim, self.memory_width, bias=False)
            if memory == "gru":
                self.wm_prop_proj = nn.Linear(self.proprio_dim, self.memory_width, bias=True)
                self.gru_norm = CaReBN(self.memory_width, normalization, threshold=1.0)
                self.memory = nn.GRUCell(self.memory_width, self.memory_width)
            else:
                self.wm_prop_proj = None
                self.gru_norm = None
                self.memory = GRSN(
                    self.proprio_dim, self.memory_width, normalization,
                    recurrent=memory == "grsn", threshold=grsn_threshold, initial_bias=grsn_bias,
                )
            self.world = None
            self.wm_head = nn.Linear(self.memory_width, self.wm_latent_dim)
            self.world_aux = nn.Linear(self.memory_width, self.latent_dim) if aux_deter_head else None
            self.yaw_head = nn.Linear(self.memory_width, 1) if aux_yaw_head else None

            if self.prop_memory_type in ("grsn", "lif"):
                self.prop_memory = GRSN(
                    self.proprio_dim - 3, self.prop_memory_width, normalization,
                    recurrent=self.prop_memory_type == "grsn",
                    threshold=grsn_threshold, initial_bias=grsn_bias,
                )
                self.prop_head = nn.Linear(self.prop_memory_width, self.prop_latent_dim)
                actor_in_dim = (
                    self.prop_latent_dim + 3 + self.wm_latent_dim
                    if self.actor_input_mode == "wmp70"
                    else self.proprio_dim + self.prop_latent_dim + self.wm_latent_dim
                )
            else:
                self.prop_memory = None
                self.prop_head = None
                actor_in_dim = self.proprio_dim + self.wm_latent_dim

            self.actor = LIFActor(
                actor_in_dim, self.actions, tuple(actor_widths),
                actor_population, actor_ticks, resolved_actor_norm,
                threshold=actor_threshold, readout_mode=actor_readout_mode, surrogate=actor_surrogate,
            )

    @property
    def _wm_state_dim(self):
        return 3 * self.memory_width if isinstance(self.memory, GRSN) else self.memory_width

    @property
    def _prop_state_dim(self):
        return 3 * self.prop_memory_width if self.prop_memory is not None else 0

    def _parameter_proto(self):
        return next(self.parameters())

    def initial(self, batch):
        proto = self._parameter_proto()
        if not self.dual_rate:
            if isinstance(self.memory, GRSN):
                state = self.memory.empty_state(batch)
            else:
                state = proto.new_zeros(batch, self.memory_width)
            return state, proto.new_zeros(batch, self.vision_dim)
        total_state_dim = self._wm_state_dim + self.wm_latent_dim + self._prop_state_dim
        return proto.new_zeros(batch, total_state_dim), proto.new_zeros(batch, self.vision_dim)

    def _pool_spatial_spikes(self, pulses):
        h, w = pulses.shape[-2:]
        if (h, w) == (self.spatial_grid, self.spatial_grid):
            return pulses
        b, t, c = pulses.shape[:3]
        pooled = F.adaptive_max_pool2d(pulses.flatten(0, 1), (self.spatial_grid, self.spatial_grid))
        return pooled.unflatten(0, (b, t))

    def encode_with_stats(self, events, statistics="fixed"):
        if self.arch == "legacy":
            value = events
            rates, silent = [], []
            for conv, norm in zip(self.convs, self.conv_norms):
                current = conv(value).movedim(1, -1)
                value = spike(norm(current, statistics) - 0.5).movedim(-1, 1)
                with torch.no_grad():
                    rates.append(float(value.mean()))
                    silent.append(float((value.mean(dim=(0, 2, 3)) == 0).float().mean()))
            return value.mean(dim=(2, 3)), rates, silent

        b = events.shape[0]
        t = self.vision_ticks
        stem_raw = self.convs[0](events)[:, None].expand(-1, t, -1, -1, -1)
        stem_cur = _norm2d(self.conv_norms[0], stem_raw.flatten(0, 1), statistics).unflatten(0, (b, t))
        pulses = _lif_ticks(stem_cur, self.vision_threshold, self.vision_surrogate)
        rates = [float(pulses.detach().mean())]
        silent = [float((pulses.detach().mean(dim=(0, 1, 3, 4)) == 0).float().mean())]

        if self.arch == "spatial":
            for conv, norm in zip(self.convs[1:], self.conv_norms[1:]):
                cur = _norm2d(norm, conv(pulses.flatten(0, 1)), statistics).unflatten(0, (b, t))
                pulses = _lif_ticks(cur, self.vision_threshold, self.vision_surrogate)
                rates.append(float(pulses.detach().mean()))
                silent.append(float((pulses.detach().mean(dim=(0, 1, 3, 4)) == 0).float().mean()))
        else:
            for block in self.sew_blocks:
                pulses = block(pulses, statistics=statistics)
                rates.append(float(pulses.detach().mean()))
                silent.append(float((pulses.detach().mean(dim=(0, 1, 3, 4)) == 0).float().mean()))

        pulses = self._pool_spatial_spikes(pulses)
        out = pulses.reshape(b, self.vision_dim)
        if self.event_gated_vision:
            has_event = (events.abs().amax(dim=(1, 2, 3)) > 0).to(out.dtype)
            out = out * has_event[:, None]
        return out, rates, silent

    def encode(self, events, statistics="fixed"):
        if self.arch == "legacy":
            value = events
            for conv, norm in zip(self.convs, self.conv_norms):
                current = conv(value).movedim(1, -1)
                value = spike(norm(current, statistics) - 0.5).movedim(-1, 1)
            return value.mean(dim=(2, 3))

        b = events.shape[0]
        t = self.vision_ticks
        stem_raw = self.convs[0](events)[:, None].expand(-1, t, -1, -1, -1)
        stem_cur = _norm2d(self.conv_norms[0], stem_raw.flatten(0, 1), statistics).unflatten(0, (b, t))
        pulses = _lif_ticks(stem_cur, self.vision_threshold, self.vision_surrogate)
        if self.arch == "spatial":
            for conv, norm in zip(self.convs[1:], self.conv_norms[1:]):
                cur = _norm2d(norm, conv(pulses.flatten(0, 1)), statistics).unflatten(0, (b, t))
                pulses = _lif_ticks(cur, self.vision_threshold, self.vision_surrogate)
        else:
            for block in self.sew_blocks:
                pulses = block(pulses, statistics=statistics)
        out = self._pool_spatial_spikes(pulses).reshape(b, self.vision_dim)
        if self.event_gated_vision:
            has_event = (events.abs().amax(dim=(1, 2, 3)) > 0).to(out.dtype)
            out = out * has_event[:, None]
        return out

    def _run_dual_rate(self, proprio, visual, state, statistics="fixed",
                       detach_action=False, update_wm=True, record_stats=False):
        b = proprio.shape[0]
        wm_dim = self._wm_state_wm_slice_end()
        wm_state = state[:, :self._wm_state_dim]
        z_wm = state[:, self._wm_state_dim:wm_dim]
        prop_state = state[:, wm_dim:]

        wm_fr = None
        deter_pred = None
        yaw_pred = None
        if update_wm:
            vis_bt = visual.reshape(b * self.vision_ticks, self.vision_feature_dim)
            vis_cur = self.vis_proj(vis_bt).reshape(b, self.vision_ticks, self.memory_width).mean(dim=1)
            if isinstance(self.memory, GRSN):
                cur = self.memory.norm(vis_cur + self.memory.projection(proprio), statistics)
                wm_feat, wm_state = self.memory.step(cur, wm_state)
                if record_stats:
                    wm_fr = float(wm_feat.detach().mean())
            else:
                cur = self.gru_norm(vis_cur + self.wm_prop_proj(proprio), statistics)
                wm_state = self.memory(cur, wm_state)
                wm_feat = wm_state
            z_wm = self.wm_head(wm_feat)
            if self.world_aux is not None:
                deter_pred = self.world_aux(wm_feat)
            if self.yaw_head is not None:
                yaw_pred = self.yaw_head(wm_feat)

        prop_fr = None
        z_prop = None
        if self.prop_memory is not None:
            no_cmd = torch.cat((proprio[:, :6], proprio[:, 9:]), dim=-1)
            p_cur = self.prop_memory.norm(self.prop_memory.projection(no_cmd), statistics)
            p_spk, prop_state = self.prop_memory.step(p_cur, prop_state)
            if record_stats:
                prop_fr = float(p_spk.detach().mean())
            z_prop = self.prop_head(p_spk)

        actor_wm = z_wm.detach() if detach_action else z_wm
        if z_prop is not None:
            actor_prop = z_prop.detach() if detach_action else z_prop
            if self.actor_input_mode == "wmp70":
                actor_in = torch.cat((actor_prop, proprio[:, 6:9], actor_wm), dim=-1)
            else:
                actor_in = torch.cat((proprio, actor_prop, actor_wm), dim=-1)
        else:
            actor_in = torch.cat((proprio, actor_wm), dim=-1)

        if record_stats:
            action, actor_rates, actor_silent = self.actor.forward_with_stats(actor_in, statistics)
        else:
            action = self.actor(actor_in, statistics)
            actor_rates, actor_silent = [], []

        next_state = torch.cat(
            (wm_state, z_wm, prop_state) if self.prop_memory is not None else (wm_state, z_wm),
            dim=-1,
        )
        aux = {
            "wm_latent": z_wm,
            "prop_latent": z_prop,
            "deter": deter_pred,
            "yaw": yaw_pred,
            "wm_firing_rate": wm_fr,
            "prop_firing_rate": prop_fr,
            "actor_firing_rates": actor_rates,
            "actor_silent_ratios": actor_silent,
        }
        return action, z_wm, next_state, aux

    def _wm_state_wm_slice_end(self):
        return self._wm_state_dim + self.wm_latent_dim

    def forward_train(self, proprio, visual, state, statistics="adapt",
                      detach_action=False, update_wm=True, record_stats=False):
        if not self.dual_rate:
            inputs = torch.cat((visual, proprio), dim=-1)
            wm_fr = None
            if isinstance(self.memory, GRSN):
                current = self.memory.norm(self.memory.projection(inputs), statistics)
                feature, state = self.memory.step(current, state)
                if record_stats:
                    wm_fr = float(feature.detach().mean())
            else:
                state = self.memory(inputs, state)
                feature = state
            latent = self.world(feature)
            actor_latent = latent.detach() if detach_action else latent
            actor_in = torch.cat((proprio, actor_latent), dim=-1)
            if record_stats:
                action, actor_rates, actor_silent = self.actor.forward_with_stats(actor_in, statistics)
            else:
                action = self.actor(actor_in, statistics)
                actor_rates, actor_silent = [], []
            return action, state, {
                "wm_latent": None,
                "prop_latent": None,
                "deter": latent,
                "yaw": None,
                "wm_firing_rate": wm_fr,
                "prop_firing_rate": None,
                "actor_firing_rates": actor_rates,
                "actor_silent_ratios": actor_silent,
            }
        action, _, next_state, aux = self._run_dual_rate(
            proprio, visual, state, statistics=statistics,
            detach_action=detach_action, update_wm=update_wm, record_stats=record_stats,
        )
        return action, next_state, aux

    def forward(self, proprio, visual, state, statistics="fixed", detach_action=False, update_wm=True):
        if not self.dual_rate:
            inputs = torch.cat((visual, proprio), dim=-1)
            if isinstance(self.memory, GRSN):
                current = self.memory.norm(self.memory.projection(inputs), statistics)
                feature, state = self.memory.step(current, state)
            else:
                state = self.memory(inputs, state)
                feature = state
            latent = self.world(feature)
            actor_latent = latent.detach() if detach_action else latent
            action = self.actor(torch.cat((proprio, actor_latent), dim=-1), statistics)
            return action, latent, state

        action, z_wm, next_state, _ = self._run_dual_rate(
            proprio, visual, state, statistics=statistics,
            detach_action=detach_action, update_wm=update_wm, record_stats=False,
        )
        return action, z_wm, next_state

    def step_fast(self, proprio, visual, state):
        """50 Hz control step reusing the 10 Hz world-model latent cached in state."""
        return self.forward(proprio, visual, state, statistics="fixed", detach_action=False, update_wm=False)

    def commit_norms(self):
        for layer in self.modules():
            if isinstance(layer, CaReBN):
                layer.commit()

    @torch.no_grad()
    def fused(self):
        model = copy.deepcopy(self).eval()
        for conv, norm in zip(model.convs, model.conv_norms):
            norm.fuse(conv)
        for block in model.sew_blocks:
            block.fuse_norms()

        if not model.dual_rate:
            if isinstance(model.memory, GRSN):
                model.memory.norm.fuse(model.memory.projection)
        else:
            # Prune training-only auxiliary heads so deployment executes strictly control-relevant ops.
            model.world_aux = None
            model.yaw_head = None
            if isinstance(model.memory, GRSN):
                norm = model.memory.norm
                if norm.mode != "none":
                    scale = norm.weight * torch.rsqrt(norm.variance + 1e-5)
                    model.vis_proj.weight.mul_(scale[:, None])
                norm.fuse(model.memory.projection)
            else:
                norm = model.gru_norm
                if norm.mode != "none":
                    scale = norm.weight * torch.rsqrt(norm.variance + 1e-5)
                    model.vis_proj.weight.mul_(scale[:, None])
                norm.fuse(model.wm_prop_proj)
            if model.prop_memory is not None:
                model.prop_memory.norm.fuse(model.prop_memory.projection)

        for layer, norm in zip(model.actor.layers, model.actor.norms):
            if isinstance(norm, CaReBN):
                norm.fuse(layer)
        return model

    def spike_layers(self):
        names = set()
        if self.arch in ("legacy", "spatial"):
            names.update(f"convs.{index}" for index in range(1, len(self.convs)))
            if self.arch == "legacy":
                names.add("convs.0")
        else:
            for index, block in enumerate(self.sew_blocks):
                names.update((f"sew_blocks.{index}.conv1", f"sew_blocks.{index}.conv2"))
                if block.down_conv is not None:
                    names.add(f"sew_blocks.{index}.down_conv")

        names.update(f"actor.layers.{index}" for index in range(1, len(self.actor.layers)))

        if not self.dual_rate:
            if isinstance(self.memory, GRSN):
                names.add("world")
                if self.memory.forget is not None:
                    names.update(("memory.forget", "memory.input_gate"))
        else:
            names.add("vis_proj")
            if isinstance(self.memory, GRSN):
                names.add("wm_head")
                if self.world_aux is not None:
                    names.add("world_aux")
                if self.yaw_head is not None:
                    names.add("yaw_head")
                if self.memory.forget is not None:
                    names.update(("memory.forget", "memory.input_gate"))
            if self.prop_memory is not None:
                names.add("prop_head")
                if self.prop_memory.forget is not None:
                    names.update(("prop_memory.forget", "prop_memory.input_gate"))
        return names

    @torch.no_grad()
    def visual_response(self, event, proprio, state):
        """Measure sensitivity to replacing real event frames with an all-zero frame."""
        was_training = self.training
        self.eval()
        try:
            vis_real = self.encode(event, "fixed")
            vis_zero = self.encode(torch.zeros_like(event), "fixed")
            act_real, lat_real, state_real = self.forward(proprio, vis_real, state, "fixed", update_wm=True)
            act_zero, lat_zero, state_zero = self.forward(proprio, vis_zero, state, "fixed", update_wm=True)
            return {
                "active_event_pixels": int(event.sum()),
                "visual_firing_rate": float(vis_real.mean()),
                "zero_frame_visual_firing_rate": float(vis_zero.mean()),
                "latent_max_abs_delta": float((lat_real - lat_zero).abs().max()),
                "state_max_abs_delta": float((state_real - state_zero).abs().max()),
                "action_max_abs_delta": float((act_real - act_zero).abs().max()),
            }
        finally:
            self.train(was_training)


def distillation_losses(action, teacher_action, latent, teacher_latent, *, action_loss_type="mse", huber_beta=0.5):
    if action_loss_type == "huber":
        action_loss = F.smooth_l1_loss(action, teacher_action.detach(), beta=huber_beta)
    else:
        action_loss = F.mse_loss(action, teacher_action.detach())
    mse_loss = F.mse_loss(latent, teacher_latent.detach())
    cosine_loss = (1 - F.cosine_similarity(latent, teacher_latent.detach(), dim=-1)).mean()
    return action_loss, mse_loss, cosine_loss
