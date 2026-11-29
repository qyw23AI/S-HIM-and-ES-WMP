"""Bipolar ON/OFF event-frame synthesis from metric depth and rigid-body optical flow.

Implements spatial Sobel log-inverse-depth gradients coupled with either EOLO-style
random planar flow or exact analytical camera ego-motion flow with z-buffer occlusion rejection.

--- [教学导读] ---
【如何在 Isaac Lab 高速并行仿真（4096 环境）中零开销合成真实感的双极性事件帧？】
如果逐毫秒渲染 RGB 再用 v2e 差分，显存和渲染帧率会慢 100 倍以上。本模块提供两种物理自洽的极速 GPU 张量化事件合成模式：
1. `flow_mode="random"`（默认随机方向微位移，源自 EOLO / ES-Parkour Eq. 4）：训练期作为数据增强，迫使网络关注几何边缘结构而非固定运动方向；
2. `flow_mode="analytical"`（精确解析自我运动光流 `analytical_flow`）：利用前后两帧相机真实位姿 $(R_t, p_t), (R_{t-1}, p_{t-1})$ 与内参 $K$，将当前深度反投影到三维世界再重投影回上一帧像素平面，算出精确像素光流 $\\Delta u, \\Delta v$！
   **关键优势**：当机器人完全静止（$p_t = p_{t-1}, R_t = R_{t-1}$）时，`analytical_flow` 精确输出全 `0` 光流，事件帧自然全黑为 `0`——完美复现真实 DVS 事件相机“静则无脉冲”的物理定律！
"""
import math

import torch
from torch.nn import functional as F


def image_gradient(log_intensity):
    """Compute spatial `(dx, dy)` Sobel gradients `(B, 2, H, W)` on replicate-padded `[B, H, W]` log intensity."""
    sobel = log_intensity.new_tensor(((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))) / 8
    kernels = torch.stack((sobel, sobel.T)).unsqueeze(1)
    return F.conv2d(F.pad(log_intensity[:, None], (1, 1, 1, 1), mode="replicate"), kernels)


def event_frame(depth_m, threshold=0.08, displacement=1.0, flow_pixels=None, generator=None):
    """Synthesize binary bipolar ON/OFF event frames `(B, 2, H, W)` from `[B, H, W]` metric depth.

    Maps depth $d \\in [0.02, 2.0]$ m to pseudo-log-luminance $L = \\ln(0.05 + 1/d)$, estimates
    temporal brightness change $\\Delta L \\approx -\\nabla L \\cdot \\mathbf{u}$, and thresholds
    ON ($\\Delta L \\ge C$) and OFF ($\\Delta L \\le -C$) polarities into `{0.0, 1.0}`.

    --- [教学导读] ---
    输出张量形状为 `(B, 2, H, W)`：
    - 第 0 通道 `[:, 0]` 为正极性（ON events，靠近近处障碍物边缘时触发）；
    - 第 1 通道 `[:, 1]` 为负极性（OFF events，远离前景边缘时触发）；
    - 所有元素严格属于 `{0.0, 1.0}`，可直接送入脉冲卷积首层做纯加法（AC）特征提取。
    """
    if depth_m.ndim != 3 or threshold <= 0 or displacement < 0:
        raise ValueError("Expected [B,H,W] depth, positive threshold and nonnegative displacement")
    depth = torch.nan_to_num(depth_m, nan=2.0, posinf=2.0, neginf=0.02).clamp_min(0.02)
    gradient = image_gradient((0.05 + depth.reciprocal()).log())
    if flow_pixels is None:
        angle = torch.rand(depth.shape, device=depth.device, dtype=depth.dtype, generator=generator) * (2 * math.pi)
        flow_pixels = torch.stack((angle.cos(), angle.sin()), dim=1) * displacement
    if flow_pixels.shape != gradient.shape:
        raise ValueError("Optical flow must have shape [B,2,H,W]")
    change = -(gradient * flow_pixels).sum(dim=1)
    return torch.stack((change >= threshold, change <= -threshold), dim=1).to(depth.dtype)


def analytical_flow(depth, intrinsics, position, rotation, previous_depth, previous_intrinsics,
                    previous_position, previous_rotation, near, far):
    """Compute rigid-scene forward image displacement `(B, 2, H, W)` in pixels from camera ego-motion.

    Back-projects valid pixels at half-integer centers `(x + 0.5, y + 0.5)` from the current
    ROS optical frame into world coordinates, transforms into the preceding camera pose, and
    rejects occluded or out-of-frustum correspondences via a depth-consistency check.
    """
    batch, height, width = depth.shape
    y, x = torch.meshgrid(torch.arange(height, device=depth.device, dtype=depth.dtype) + .5,
                          torch.arange(width, device=depth.device, dtype=depth.dtype) + .5, indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1).expand(batch, -1, -1)
    valid = torch.isfinite(depth) & (depth >= near) & (depth < far)
    z = torch.where(valid, depth, 0.).reshape(batch, 1, -1)
    current_points = torch.linalg.solve(intrinsics, pixels) * z
    inverse = previous_rotation.transpose(1, 2)
    previous_points = inverse @ (rotation @ current_points + (position - previous_position).unsqueeze(-1))
    projected = previous_intrinsics @ previous_points
    previous_z = projected[:, 2]
    previous_xy = projected[:, :2] / previous_z[:, None].clamp_min(1e-6)
    px, py = previous_xy.unbind(1)
    in_view = (px >= .5) & (px <= width - .5) & (py >= .5) & (py <= height - .5)
    grid = torch.stack((2 * px / width - 1, 2 * py / height - 1), dim=-1).reshape(batch, height, width, 2)
    sampled = F.grid_sample(previous_depth[:, None], grid, mode="nearest", align_corners=False).flatten(1)
    visible = torch.isfinite(sampled) & (sampled >= near) & (sampled < far)
    # Reject points hidden behind the preceding depth surface; allow a small rasterization margin.
    visible &= previous_z <= sampled + (.02 + .02 * sampled)
    valid = valid.flatten(1) & (previous_z >= near) & (previous_z < far) & in_view & visible
    stationary = ((position == previous_position).all(dim=1)
                  & (rotation == previous_rotation).all(dim=(1, 2))
                  & (intrinsics == previous_intrinsics).all(dim=(1, 2)))
    flow = pixels[:, :2] - previous_xy
    return torch.where((valid & ~stationary[:, None])[:, None], flow, 0.).reshape(batch, 2, height, width)
