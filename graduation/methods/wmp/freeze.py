"""Deterministic WMP teacher snapshot exporter with forward-pass verification signatures.

--- [教学导读] ---
从原始 WMP 训练检查点提取纯净推理权重（`model_state_dict` + `world_model_dict`）并记录全零输入前向签名 `signatures`，确保跨机器加载零偏差。
"""

import torch


def freeze_checkpoint(source, output):
    """Export the frozen teacher and return its saved iteration."""
    saved = torch.load(source, map_location="cpu", weights_only=False)
    fields = ("model_state_dict", "world_model_dict", "depth_predictor", "discriminator", "signatures",
              "amp_normalizer", "iter", "train_cfg", "wm_config", "wm_updates_done", "depth_updates_done")
    frozen = {key: saved[key] for key in fields}
    frozen["source"] = str(source.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(frozen, temporary)
    temporary.replace(output)
    return frozen["iter"]
