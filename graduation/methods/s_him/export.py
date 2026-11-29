"""CaRe-BN weight-folding verification and frozen TorchScript policy export.

Verifies numerical equivalence ($\\|f_{\\text{fused}}(x) - f_{\\text{eval}}(x)\\|_\\infty \\le 10^{-5}$)
under IEEE FP32 precision (TF32 disabled) before tracing and freezing a standalone deployment `.pt` artifact.

--- [教学导读] ---
【为什么要关掉 TF32 再校验 `1e-5` 误差？】
Ampere / Ada 架构 GPU 默认开启 TensorFloat-32（尾数仅 10 bit），矩阵乘舍入误差可达 `1e-3`，会掩盖真实的折叠公式 Bug 或误报假阳性失败。
这里临时切换 `highest` FP32 精度验证 `CaReBN.fuse()` 数学等价性，随后导出无需 Python 源码即可跨仓库（如 `ES-WMP` 的 `blind-jit` 基线或 C++ 实机推理）直接加载的 `torch.jit` 冻结模型。
"""

import torch


@torch.no_grad()
def check_and_export(model, observations, path):
    """Export a verified fused policy or preserve the original normalization."""
    previous_precision = torch.get_float32_matmul_precision()
    previous_conv_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        fused = model.fused()
        expected = model(observations)
        error = float((fused(observations) - expected).abs().max())
        result = {"fusion_max_error": error, "fusion_verified": error <= 1e-5}
        if path is None:
            return result
        deploy = fused if result["fusion_verified"] else model.eval()
        compiled = torch.jit.freeze(torch.jit.trace(deploy, observations, check_trace=False))
        torch.testing.assert_close(compiled(observations), expected, rtol=1e-5, atol=1e-5)
        compiled.save(str(path))
        result["deployment"] = "fused" if result["fusion_verified"] else "unfused"
        return result
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cudnn.allow_tf32 = previous_conv_tf32
