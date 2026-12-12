"""Opt-in FP32 Triton kernels for the pointwise parts of recurrent spiking cells.

--- [教学导读] ---
融合门控电流、漏电积分、脉冲和软复位的逐元素操作。矩阵乘法仍调用原网络的层，
不修改时间步、反馈连接、参数、归一化或替代梯度。禁用乘加收缩以保留原舍入点。
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _lif_fwd(X, V, R, Z, S, U, N, STRIDE, W: tl.constexpr, TH: tl.constexpr,
             FEEDBACK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    tick = tl.load(X + (i // W) * STRIDE + i % W, mask, 0.)
    if FEEDBACK:
        tick = tick + tl.load(R + i, mask, 0.)
    voltage = 0.5 * tl.load(V + i, mask, 0.) + tick
    pulse = (voltage > TH).to(tl.float32)
    tl.store(Z + i, voltage - TH * pulse, mask)
    tl.store(S + i, pulse, mask)
    tl.store(U + i, voltage, mask)


@triton.jit
def _lif_bwd(U, DZ, DS, DX, DV, N, SZ, SS, W: tl.constexpr, TH: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    voltage = tl.load(U + i, mask, 0.)
    dz = tl.load(DZ + (i // W) * SZ + i % W, mask, 0.)
    ds = tl.load(DS + (i // W) * SS + i % W, mask, 0.)
    active = (voltage >= TH - 0.5) & (voltage <= TH + 0.5)
    dx = dz + tl.where(active, ds - dz * TH, 0.)
    tl.store(DX + i, dx, mask)
    tl.store(DV + i, dx * 0.5, mask)


def _rows(x):
    """Keep time slices strided and materialize only non-unit inner strides.

    --- [教学导读] ---
    从批次优先的时间序列切出的帧通常跨行不连续。保留行间距能避免每步多一次拷贝。
    """
    return x if x.stride(1) == 1 else x.contiguous()


class _LIF(torch.autograd.Function):
    """Fuse a rectangular-surrogate LIF tick and its first derivative.

    --- [教学导读] ---
    正向严格大于阈值才放电，反向保留 clamp 两端点，反馈与输入获得相同的电流梯度。
    """
    @staticmethod
    def forward(ctx, x, v, feedback, threshold):
        x = _rows(x)
        z, s, u = (torch.empty_like(v) for _ in range(3))
        n = v.numel()
        ctx.threshold = threshold
        ctx.feedback = feedback is not None
        _lif_fwd[(triton.cdiv(n, 512),)](x, v, feedback, z, s, u, n, x.stride(0), x.shape[1],
                                          threshold, ctx.feedback, 512, enable_fp_fusion=False)
        ctx.save_for_backward(u)
        return z, s

    @staticmethod
    @once_differentiable
    def backward(ctx, dz, ds):
        u, = ctx.saved_tensors
        dz, ds = _rows(dz), _rows(ds)
        dx, dv = torch.empty_like(u), torch.empty_like(u)
        n = u.numel()
        _lif_bwd[(triton.cdiv(n, 512),)](u, dz, ds, dx, dv, n, dz.stride(0), ds.stride(0),
                                          u.shape[1], ctx.threshold, 512, enable_fp_fusion=False)
        return dx, dv, dx if ctx.feedback else None, None


@triton.jit
def _grsn_fwd(X, V, I, F, G, Beta, Z, J, P, U, N, STRIDE, W: tl.constexpr,
              TH: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    x = tl.load(X + (i // W) * STRIDE + i % W, mask, 0.)
    v = tl.load(V + i, mask, 0.)
    cur = tl.load(I + i, mask, 0.)
    f = tl.load(F + i, mask, 0.)
    g = tl.load(G + i, mask, 0.)
    beta = tl.load(Beta + i % W, mask, 0.)
    new = f * cur + (1. - f) * tl.maximum(g, 0.)
    u = beta * v + (1. - beta) * (x + new)
    p = (u - TH >= 0.).to(tl.float32)
    tl.store(Z + i, u - TH * p, mask)
    tl.store(J + i, new, mask)
    tl.store(P + i, p, mask)
    tl.store(U + i, u, mask)


@triton.jit
def _grsn_bwd(X, V, I, F, G, Beta, J, U, DZ, DJ, DP, DX, DV, DI, DF, DG, DB1, DB2,
              N, STRIDE, SP, W: tl.constexpr, TH: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    x = tl.load(X + (i // W) * STRIDE + i % W, mask, 0.)
    v = tl.load(V + i, mask, 0.)
    cur = tl.load(I + i, mask, 0.)
    f = tl.load(F + i, mask, 0.)
    g = tl.load(G + i, mask, 0.)
    beta = tl.load(Beta + i % W, mask, 0.)
    new = tl.load(J + i, mask, 0.)
    voltage = tl.load(U + i, mask, 0.)
    dz = tl.load(DZ + i, mask, 0.)
    dj = tl.load(DJ + i, mask, 0.)
    dp = tl.load(DP + (i // W) * SP + i % W, mask, 0.)
    a = (voltage - TH) * 3.141592653589793
    gp = (dp - dz * TH) * 0.31830987334251404
    du = dz + tl.math.div_rn(gp, 1. + a * a) * 3.141592653589793
    dx = du * (1. - beta)
    dcur = dx + dj
    tl.store(DX + i, dx, mask)
    tl.store(DV + i, du * beta, mask)
    tl.store(DI + i, dcur * f, mask)
    tl.store(DF + i, dcur * cur - dcur * tl.maximum(g, 0.), mask)
    tl.store(DG + i, tl.where(g > 0., dcur * (1. - f), 0.), mask)
    tl.store(DB1 + i, du * v, mask)
    tl.store(DB2 + i, du * (x + new), mask)


class _GRSN(torch.autograd.Function):
    """Fuse recurrent current integration with an arctangent surrogate.

    --- [教学导读] ---
    原图中的两个 beta 分支分别求和后再相减。反传保留除以圆周率和乘回的操作顺序，
    避免数学等价变形使阈值附近发生浮点偏差。
    """
    @staticmethod
    def forward(ctx, x, v, current, forget, gate, beta, threshold):
        x = _rows(x)
        z, j, p, u = (torch.empty_like(v) for _ in range(4))
        n = x.numel()
        _grsn_fwd[(triton.cdiv(n, 256),)](x, v, current, forget, gate, beta, z, j, p, u, n,
                                            x.stride(0), x.shape[1], threshold, 256, enable_fp_fusion=False)
        ctx.save_for_backward(x, v, current, forget, gate, beta, j, u)
        ctx.threshold = threshold
        return z, j, p

    @staticmethod
    @once_differentiable
    def backward(ctx, dz, dj, dp):
        x, v, current, forget, gate, beta, j, u = ctx.saved_tensors
        dp = _rows(dp)
        dx, dv, di, df, dg, db1, db2 = (torch.empty_like(v) for _ in range(7))
        n = x.numel()
        _grsn_bwd[(triton.cdiv(n, 256),)](
            x, v, current, forget, gate, beta, j, u, dz.contiguous(), dj.contiguous(), dp,
            dx, dv, di, df, dg, db1, db2, n, x.stride(0), dp.stride(0), x.shape[1], ctx.threshold,
            256, enable_fp_fusion=False)
        return dx, dv, di, df, dg, db1.sum(0) - db2.sum(0), None


def _check_inputs(inputs):
    """Reject mixed precision and a mismatched active device before a kernel launch.

    --- [教学导读] ---
    组内多卡机器可先用 CUDA_VISIBLE_DEVICES 选择分配的卡。AMP 动作先验奖励与
    自动混合精度是两件事，这组对照保留前者，所有数值仍然使用 FP32。
    """
    if (not inputs.is_cuda or inputs.dtype != torch.float32 or torch.is_autocast_enabled()
            or inputs.device.index != torch.cuda.current_device()):
        raise ValueError("Training fusion requires FP32 inputs on the current CUDA device without autocast")


def grsn_sequence(layer, inputs):
    """Run a normalized temporal sequence with the original dense feedback layers.

    --- [教学导读] ---
    各帧仍然读取上一帧脉冲，固定重置初始状态，两门的权重与激活函数保持不变。
    """
    _check_inputs(inputs)
    v = inputs.new_zeros(inputs.shape[0], inputs.shape[-1])
    j = p = v
    pulses = []
    for x in inputs.unbind(1):
        # [教学] 与原先的状态拆包保持同一梯度汇合点，先合并两门的反馈梯度，
        # 再与通向下一层的直接脉冲梯度相加。视图本身不复制数据。
        previous = p.view_as(p)
        f = layer.forget(previous).sigmoid()
        g = layer.input_gate(previous)
        v, j, p = _GRSN.apply(x, v, j, f, g, layer.beta.sigmoid(), layer.threshold)
        pulses.append(p)
    return torch.stack(pulses, dim=1)


def lif_sequence(inputs, recurrent, threshold):
    """Preserve the recurrent matrix products and fuse each tick's local arithmetic.

    --- [教学导读] ---
    第一微步无层内反馈，之后用原有线性层读取上一微步脉冲。保留所有微步输出。
    """
    _check_inputs(inputs)
    v = inputs.new_zeros(inputs.shape[0], inputs.shape[-1])
    pulses = []
    for x in inputs.unbind(1):
        feedback = recurrent(pulses[-1]) if recurrent is not None and pulses else None
        v, p = _LIF.apply(x, v, feedback, threshold)
        pulses.append(p)
    return torch.stack(pulses, dim=1)


@triton.jit
def _nlif_scan(X, Y, N, SB, ST, SW, T: tl.constexpr, W: tl.constexpr,
               REVERSE: tl.constexpr, BLOCK: tl.constexpr):
    """Integrate one complete non-spiking readout trajectory per lane.

    --- [教学导读] ---
    每条线程沿一个神经元的时间轴递推，彼此之间无需通信。正向从第一步到最后一步，
    反向按相反顺序传播。每次都先乘以 0.5 再加当前值，保留原来的 FP32 舍入点。
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    batch, channel = i // W, i % W
    state = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(T):
        tick = T - 1 - k if REVERSE else k
        x = tl.load(X + batch * SB + tick * ST + channel * SW, mask, 0.)
        state = 0.5 * state + x
        tl.store(Y + (batch * T + tick) * W + channel, state, mask)


def _scan_readout(x, reverse):
    """Write a contiguous time sequence from a possibly strided current or adjoint.

    --- [教学导读] ---
    逐维传入步长，使广播或非连续的电流和上游梯度无须先复制。输出布局与原先
    torch.stack 的结果一致，后续仍按原次序对微步求均值。
    """
    batch, ticks, width = x.shape
    n = batch * width
    y = x.new_empty(x.shape)
    if n:
        _nlif_scan[(triton.cdiv(n, 256),)](x, y, n, *x.stride(), ticks, width, reverse, 256,
                                             enable_fp_fusion=False)
    return y


class _NLIF(torch.autograd.Function):
    """Integrate the temporal readout and its exact first-order adjoint.

    --- [教学导读] ---
    读出层没有发放与复位，故 V[t] = 0.5 V[t-1] + X[t]。若 g[t] 表示均值回传
    给各步的直接梯度，电流梯度满足 d[t] = g[t] + 0.5 d[t+1]，末步之后为零。
    雅可比与膜电位无关，反向不必存储正向状态。隐藏层的反馈矩阵仍逐步计算。
    """
    @staticmethod
    def forward(ctx, x):
        _check_inputs(x)
        return _scan_readout(x, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _scan_readout(grad, True)


def configure_fusion(model, mode, *, temporal=False):
    """Select training kernels without replacing modules, parameters, or state keys.

    --- [教学导读] ---
    融合仅接管训练期的普通序列前向与一阶反传。校准、内部统计和导出使用原路径。
    出现未验证的替代函数、设备或精度时显式报错，避免得到未实际使用融合的对照。
    """
    from graduation.snn.population_actor import LIFActor

    if mode not in ("off", "grsn", "lif", "both"):
        raise ValueError("Unknown fusion mode")
    cells = list(model.estimator)
    use_grsn, use_lif = mode in ("grsn", "both"), mode in ("lif", "both")
    if mode != "off" and any(not p.is_cuda or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Training fusion requires CUDA float32")
    if use_grsn and any(c.forget is None for c in cells):
        raise ValueError("GRSN fusion requires recurrent cells")
    if use_lif and (not isinstance(model.actor, LIFActor) or model.actor.surrogate != "rect"):
        raise ValueError("LIF fusion requires a rectangular surrogate")
    if temporal and (not use_lif or model.actor.readout_mode != "nlif"):
        raise ValueError("Temporal fusion requires LIF fusion and an NLIF readout")
    for cell in cells:
        cell._fused_sequence = grsn_sequence if use_grsn else None
    model.actor._fused_sequence = lif_sequence if use_lif else None
    model.actor._fused_nlif = _NLIF.apply if temporal else None
