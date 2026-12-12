"""Replay fixed-shape FP32 policy and estimator subgraphs with live parameters.

--- [教学导读] ---
只记录确定性的网络运算，不在图中抽取动作、推进仿真、更新参数或改变归一化缓存。
参数地址固定，原优化器原地更新参数后，下一次重放读取的就是新值。每个子图只缓存
一种形状，尾批直接走原实现，避免不断为小批占用显存。训练仍按一次前向紧接一次反向。
"""

import torch


def _capture(fn, params, args):
    """Record separate forward and vector-Jacobian products on private input storage.

    --- [教学导读] ---
    重放前把新输入复制到固定地址。反向计算只产生当前微批的梯度，由外部 Autograd
    负责和之前的梯度相加。必须隔离静态梯度地址，尤其是第一次梯度可能被直接接管，
    否则第二次重放可能先把累计值覆盖，再把本批错误地加两遍。
    """
    samples = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in args)
    surface = (*samples, *params)
    targets = tuple(x for x in surface if x.requires_grad)

    def forward():
        values = fn(*samples)
        return values if isinstance(values, tuple) else (values,)

    def vjp(values, seed):
        return torch.autograd.grad(values[0], targets, seed, allow_unused=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            values = forward()
            if targets:
                vjp(values, torch.ones_like(values[0]))
        seed = torch.empty_like(values[0]) if targets else None
    stream.synchronize()
    fwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd, stream=stream):
        outputs = forward()
    if targets:
        bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(bwd, stream=stream):
            derivatives = vjp(outputs, seed)

    class Replay(torch.autograd.Function):
        """Bridge the static CUDA buffers to the ordinary gradient accumulator.

        --- [教学导读] ---
        第一个输出是需要求导的动作或损失，附带的速度损失与互换损失只供记录。
        对图内梯度做副本，不能让普通优化器持有会在下一批被覆盖的地址。
        """
        @staticmethod
        def forward(ctx, *inputs):
            for static, value in zip(samples, inputs):
                static.copy_(value)
            fwd.replay()
            result = tuple(y.detach() for y in outputs)
            ctx.mark_non_differentiable(*result[1:])
            return result

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad, *unused):
            seed.copy_(grad)
            bwd.replay()
            grads = iter(derivatives)
            result = []
            for x in surface:
                g = next(grads) if x.requires_grad else None
                result.append(None if g is None else g.detach().clone())
            return tuple(result)

    def call(*inputs):
        out = Replay.apply(*inputs, *params)
        return out[0] if len(out) == 1 else out

    return call


class _Replay:
    """Capture one input signature and replay only matching calls.

    --- [教学导读] ---
    样例张量必须用私有副本，防止后面的重放改写第一批训练数据。训练图的反向梯度
    也使用静态地址，累积时须避免第一批梯度和第二批输出共用同一块存储。
    """

    def __init__(self, fn, params=()):
        self.fn = fn
        self.params = tuple(params)
        self.signature = None
        self.replays = 0

    def __call__(self, *args):
        if torch.is_autocast_enabled() or any(x.dtype != torch.float32 or not x.is_cuda for x in args):
            raise ValueError("CUDA graph inputs must be FP32 without autocast")
        if self.params and not torch.is_grad_enabled():
            return self.fn(*args)
        signature = tuple((x.shape, x.device, x.dtype, x.requires_grad) for x in args)
        if self.signature is None:
            self.captured = _capture(self.fn, self.params, args)
            self.signature = signature
        if signature != self.signature:
            return self.fn(*args)
        self.replays += 1
        return self.captured(*args)


class TrainingGraphs:
    """Provide three independently captured functions for single-device policy training.

    --- [教学导读] ---
    采样图仅读取固定统计量，PPO 图读取行为特征，辅助图使用本批统计量。
    每个图的预热只在首次调用发生，返回结果会随下一次调用覆盖，轨迹按步复制。
    """

    def __init__(self, model, swap_weight):
        first = next(model.parameters())
        if not first.is_cuda or first.device.index != torch.cuda.current_device() or first.dtype != torch.float32:
            raise ValueError("CUDA graphs require FP32 parameters on the current CUDA device")

        @torch.no_grad()
        def rollout(obs):
            features = model.actor_input(obs)
            return features, model.actor(features)

        def auxiliary(obs, successor):
            return model.auxiliary_loss(obs, successor, swap_weight, estimator_stats="batch")

        params = [*model.estimator.parameters(), *model.estimate.parameters(),
                  *model.target.parameters(), model.prototypes]
        if model.estimate_trace is not None:
            params.extend(model.estimate_trace.parameters())
        self.rollout = _Replay(rollout)
        self.actor = _Replay(lambda x: model.actor(x), model.actor.parameters())
        self.auxiliary = _Replay(auxiliary, params)
