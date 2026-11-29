"""Confidence-recalibrated batch normalization (CaRe-BN) and zero-overhead affine weight folding.

Supports four execution statistics modes (`"fixed"`, `"batch"`, `"adapt"`, `"calibrate"`)
and exact algebraic folding into preceding `Linear` or `Conv` layers for deployment.

--- [教学导读] ---
【为什么脉冲强化学习必须专门设计归一化层（CaReBN）？】
1. **SNN 对输入尺度极度敏感**：膜电位一旦偏小（全低于阈值）神经元全静默，偏大则全饱和为 1，梯度双双消失；
2. **RL 数据分布非平稳（Non-stationary）**：随着机器人学会走路、速度课程解锁新速度档，输入观测的均值和方差不断漂移。普通固定动量 BN（如 `tdBN` 的 0.1 动量）在策略更新阶段（PPO 多个 epoch）会导致旧动作概率比 `ratio` 剧烈失真（KL 爆炸）！
3. **部署无乘法要求**：在线推理时如果保留 BN 的除法与乘法，就会破坏 SNN 纯加法（AC）优势。`CaReBN.fuse()` 将训练好的均值、方差、缩放与偏置精确合并进前一层线性权重与偏置中，实现 **数学零误差（$<10^{-5}$）且部署零额外计算开销**！
"""

import torch
from torch import nn


class CaReBN(nn.Module):
    """Confidence-weighted moving-estimate normalization with exact population recalibration.

    Args:
        width: Feature/channel dimension $C$.
        mode: Normalization variant (`"care"`, `"tdbn"`, `"batch"`, or `"none"`).
        threshold: Reference spike threshold $V_{\\text{th}}$ used to initialize affine scale/bias to $V_{\\text{th}}/2$.

    --- [教学导读：四种运行统计模式 `statistics` 详解】 ---
    在阅读 `blind.py` 和 `event_wmp.py` 时，你会频繁看到传入不同的 `statistics` 字符串，含义如下：
    - `"fixed"`（**PPO 梯度更新与正式评测默认**）：完全冻结 `self.mean` 和 `self.variance`，保证 PPO 重要性采样比率 $r(\\theta) = \\pi_\\theta / \\pi_{\\theta_{\\text{old}}}$ 前后一致，绝不引发额外策略漂移！
    - `"adapt"`（**Rollout 采样阶段在线跟踪**）：在 `care` 模式下根据样本漂移量 `drift` 与统计不确定度 `uncertainty` 的卡尔曼式置信度权重自适应更新运行均值/方差；在 `tdbn` 模式下按固定 0.1 指数滑动平均更新。
    - `"calibrate"` + `commit()`（**周期性精确总体校准**）：用 Welford 并行方差合并公式在多批数据上无偏累积总体均值 `cal_mean` 与总体方差 `cal_var`，随后调用 `commit()` 一次性写入 `mean`/`variance`。
    - `"batch"`：仅使用当前小批次瞬时统计量，不更新任何缓存。
    """

    def __init__(self, width, mode="care", threshold=1.0):
        super().__init__()
        self.mode = mode
        # Initialize scale and bias to V_th / 2 so ~50% of zero-centered inputs cross threshold at init.
        # [教学] 初始 weight=0.5*V_th, bias=0.5*V_th 是 CaRe-BN 的精髓：避免冷启动第 0 轮全静默！
        # 但注意在事件相机全零空帧输入时，正偏置可能诱发空帧假脉冲，因此 ES-WMP v3 引入了 event_gated_vision 门控清零。
        self.weight = nn.Parameter(torch.full((width,), threshold / 2))
        self.bias = nn.Parameter(torch.full((width,), threshold / 2 if mode == "care" else 0.0))
        for name in ("mean", "variance", "mean_drift", "var_drift", "cal_mean", "cal_var"):
            self.register_buffer(name, torch.ones(width) if name == "variance" else torch.zeros(width))
        self.count = 0

    def forward(self, current, statistics="fixed"):
        """Normalize last-dimension channels of `current` `(..., width)` under the requested `statistics` mode."""
        if self.mode == "none":
            return current
        if statistics == "calibrate" and self.mode != "care":
            statistics = "fixed"
        if statistics == "fixed":
            mean, var = self.mean, self.variance
        elif statistics == "batch":
            data = current.reshape(-1, current.shape[-1])
            var, mean = torch.var_mean(data, dim=0, unbiased=False)
        else:
            data = current.reshape(-1, current.shape[-1])
            var, mean = torch.var_mean(data, dim=0, unbiased=False)
            with torch.no_grad():
                if statistics == "calibrate":
                    # Parallel Welford variance merge across calibration minibatches.
                    # [教学] Welford 分块方差精确合并公式，避免把几十万帧全塞进显存也能算出精确全局均值和方差
                    n = data.shape[0]
                    ratio = n / (self.count + n)
                    delta = mean - self.cal_mean
                    self.cal_var.lerp_(var, ratio).add_(delta.square() * ratio * (1 - ratio))
                    self.cal_mean.lerp_(mean, ratio)
                    self.count += n
                elif self.mode == "tdbn":
                    self.mean.lerp_(mean, 0.1)
                    self.variance.lerp_(var, 0.1)
                else:
                    # Confidence-weighted Kalman-like gain: drift / (drift + sampling_uncertainty).
                    # [教学] 当分布真的剧烈漂移（drift 大）时快速跟进；当只是小批量采样噪声（uncertainty 大）时保持稳健
                    degrees = max(data.shape[0] - 1, 1)
                    for running, observed, drift, uncertainty in (
                        (self.mean, mean, self.mean_drift, var / degrees),
                        (self.variance, var, self.var_drift, 2 * var.square() / degrees),
                    ):
                        delta = observed - running
                        drift.lerp_(delta.square(), 0.2)
                        running.add_(delta * drift / (drift + uncertainty).clamp_min(1e-12))
            if statistics == "calibrate":
                return (current - self.cal_mean) * self.weight * torch.rsqrt(self.cal_var + 1e-5) + self.bias
        return (current - mean) * self.weight * torch.rsqrt(var + 1e-5) + self.bias

    @torch.no_grad()
    def commit(self):
        """Promote accumulated `"calibrate"` population statistics to active inference buffers."""
        if self.count:
            self.mean.copy_(self.cal_mean)
            self.variance.copy_(self.cal_var)
            self.count = 0

    @torch.no_grad()
    def fuse(self, layer):
        """Fold affine normalization parameters into preceding `nn.Linear` or `nn.Conv*` `layer` in place.

        Transforms $y = \\gamma \\frac{W x + b - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} + \\beta$ into
        $y = W' x + b'$ with $W' = s W$ and $b' = s(b - \\mu) + \\beta$, where $s = \\gamma / \\sqrt{\\sigma^2 + \\epsilon}$,
        then disables normalization (`self.mode = "none"`).

        --- [教学导读] ---
        调用 `model.fused()` 时内部正是逐层调用本方法！折叠完成后，该 `CaReBN` 退化为恒等映射（`mode="none"`），
        导出 TorchScript 后计算图中只剩单层 `Linear` 或 `Conv`，在神经形态芯片上直接作为突触权重矩阵烧录。
        """
        scale = self.weight * torch.rsqrt(self.variance + 1e-5)
        if self.mode != "none":
            layer.weight.mul_(scale.reshape(-1, *([1] * (layer.weight.ndim - 1))))
            layer.bias.copy_(scale * (layer.bias - self.mean) + self.bias)
        self.mode = "none"
