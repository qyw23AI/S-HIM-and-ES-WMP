"""Proprioceptive slice extraction and WMP-to-HIM frame re-scaling adapters for visual benchmarks.

--- [教学导读] ---
注意 WMP 与 HIMLoco 虽然都控制 Unitree A1，但 45D 本体观测的通道顺序与缩放系数不同：
- WMP 顺序：`[角速度×0.25 (3), 重力投影 (3), 速度指令×(1,1,0.25) (3), 关节角差 (12), 关节角速度×0.05 (12), 上一动作 (12)]`；
- HIMLoco 顺序：`[速度指令×(2,2,0.25) (3), 角速度×0.25 (3), 重力投影 (3), 关节角差 (12), 关节角速度×0.05 (12), 上一动作 (12)]`！
`ShimObservation` 精确完成通道换位与默认站立角零点校准，保证盲走策略放到视觉赛道评测时观测帧 100% 物理对齐。
"""


def body_observation(env, observation):
    core = env.core
    return observation[:, core.privileged_dim:-core.height_dim]


def shim_observation_converter(core):
    """Build the WMP-to-HIM observation transform from the two A1 configs."""
    from himloco_lab.config import asset_contract as him_asset_contract
    from graduation.legacy.base.s_him_base_config import SHIMBaseCfg
    from wmp_lab.config import asset_contract as wmp_asset_contract

    him = SHIMBaseCfg()
    _, him_joints, _, _ = him_asset_contract(him)
    _, wmp_joints, _, _ = wmp_asset_contract(core.cfg)
    if him_joints != wmp_joints:
        raise ValueError("A1 policy and simulator joint orders differ")
    if him.control.action_scale != core.cfg.control.action_scale:
        raise ValueError("A1 policy and simulator action scales differ")
    source = core.cfg.normalization.obs_scales
    target = him.normalization.obs_scales
    defaults = [core.cfg.init_state.default_joint_angles[j] - him.init_state.default_joint_angles[j]
                for j in him_joints]
    return ShimObservation(source, target, defaults)


class ShimObservation:
    """Convert WMP's normalized A1 frame to the HIM policy convention."""

    def __init__(self, source, target, default_offsets):
        self.source = source
        self.target = target
        self.default_offsets = default_offsets

    def __call__(self, body, physical_commands):
        import torch

        target = self.target
        commands = physical_commands[:, :3] * body.new_tensor((target.lin_vel, target.lin_vel, target.ang_vel))
        gyro = body[:, :3] * (target.ang_vel / self.source.ang_vel)
        position = (body[:, 9:21] / self.source.dof_pos + body.new_tensor(self.default_offsets)) * target.dof_pos
        velocity = body[:, 21:33] * (target.dof_vel / self.source.dof_vel)
        return torch.cat((commands, gyro, body[:, 3:6], position, velocity, body[:, 33:45]), dim=1)
