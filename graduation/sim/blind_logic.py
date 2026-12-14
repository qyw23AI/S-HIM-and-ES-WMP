"""Training-only reward terms for blind locomotion.

--- [教学导读] ---
这里读取仿真接触力和训练用高程。策略的输入与历史缓冲区保持原样。
"""

import torch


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
