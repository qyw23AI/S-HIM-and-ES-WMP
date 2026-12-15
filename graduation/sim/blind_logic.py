"""Training-only reward terms for blind locomotion.

--- [教学导读] ---
这里读取仿真接触力和训练用高程。策略的输入与历史缓冲区保持原样。
"""

import torch


def configure_blind_rewards(cfg, args):
    """Apply optional reward overrides to a single task configuration.

    --- [教学导读] ---
    干预限定在奖励计算。CLI 与运行时共用该入口，预检记录的权重就是仿真使用的权重。
    开启垂向地形适配时，平地基准固定为 -2.0，台阶放宽由奖励函数逐环境计算。
    站高覆盖只改变基座高度的奖励目标，不改复位高度和策略输入。
    """
    scales = cfg.rewards.scales
    for name in ("diagonal_trot", "stumble"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(scales, name, value)
    height = getattr(args, "base_height_target", None)
    if height is not None:
        if cfg.asset.name != "go2":
            raise ValueError("Base-height target override is supported only for Go2")
        cfg.rewards.base_height_target = height
    adaptive = getattr(args, "terrain_adaptive_lin_vel_z", None)
    if adaptive is not None:
        cfg.rewards.terrain_adaptive_lin_vel_z = adaptive
    if getattr(cfg.rewards, "terrain_adaptive_lin_vel_z", False):
        if cfg.terrain.mesh_type != "plane" and not cfg.terrain.measure_heights:
            raise ValueError("Terrain-adaptive lin_vel_z requires privileged height measurements")
        scales.lin_vel_z = -2.0


def terrain_adaptive_lin_vel_z(self):
    """Scale squared vertical body velocity in locally rough terrain.

    The configured coefficient is -2.0. A local height span of at least
    0.03 m selects the multiplier 0.4, yielding an effective -0.8.

    --- [教学导读] ---
    使用特权网格的最大最小高差识别台阶及明显起伏。平坦台阶平台仍维持原惩罚，
    跨阶时乘以 0.4 允许机身抬升；奖励汇总仍负责乘控制周期 dt。
    高程只参与训练奖励，Actor 始终使用原有盲走历史。
    """
    cost = self.base_lin_vel[:, 2].square()
    if self.cfg.terrain.mesh_type == "plane":
        return cost
    heights = self.measured_heights
    rough = heights.amax(dim=1) - heights.amin(dim=1) >= 0.03
    return torch.where(rough, 0.4 * cost, cost)


def diagonal_trot(self):
    """Score diagonal support while moving, with a quarter weight on rough ground.

    --- [教学导读] ---
    首次调用按足端名称绑定索引，避开 URDF 与 PhysX 刚体排列差异。
    两条对角腿各自同着地，同时两组对角腿一组承重一组摆动时得满分。
    用机器人周围的特权高程跨度连续降权，超过 3 cm 后保留四分之一，
    允许跨阶时打破平地脚序。平方速度门槛等价于速度模长大于 0.15 m/s。
    """
    if not hasattr(self, "_diagonal_trot_indices"):
        names = [f"{leg}_{self.cfg.asset.foot_name}" for leg in ("FL", "FR", "RL", "RR")]
        self._diagonal_trot_indices = [self.body_names.index(name) for name in names]
    force = self.contact_forces[:, self._diagonal_trot_indices, 2]
    fl, fr, rl, rr = (force > 1.0).to(force.dtype).unbind(dim=1)
    same_diag = 1.0 - 0.5 * ((fl - rr).abs() + (fr - rl).abs())
    alt_pair = 0.5 * ((fl - fr).abs() + (rl - rr).abs())
    moving = self.commands[:, :2].square().sum(dim=1) > 0.15 ** 2

    if self.cfg.terrain.mesh_type == "plane":
        return same_diag * alt_pair * moving
    heights = self.measured_heights
    span = heights.amax(dim=1) - heights.amin(dim=1)
    roughness = ((span - 0.01) / 0.02).clamp(0.0, 1.0)
    return same_diag * alt_pair * moving * (1.0 - 0.75 * roughness)
