"""S-HIM rough-terrain configuration with membrane readout and body-velocity AMP.

--- [教学导读] ---
当前主线已关闭 swing_clearance，D2/D6 关闭前瞻奖励；D6 不再添加12维关节误差。
下文 L7 记录保留历史参数背景，当前生效值以类定义为准。
前进和侧移速度指令的半幅均从 0.2 m/s 开始。每五个环境分配一个高速样本，使其分布在各地形列。
当有数据的高、低速组平均单步线速度追踪得分均超过上限的 0.70 时，半幅增加 0.2 m/s，
最终范围为 vx ∈ [-2.0, 2.0]、vy ∈ [-1.0, 1.0] m/s。

【L7：针对 L6 两个已验证根因的定向修正】
L6 复盘（MuJoCo 闭环 + FFT 实测）定位到两个问题：① 动作主频 7.80 Hz、79.4% 能量在 5 Hz 以上，
二阶抖动 smoothness raw = 6.050（理想 2.5 Hz 小跑仅 0.471，差 12.8 倍），根源是 L6 把
`action_rate=0.0, smoothness=0.0` 且 `dof_acc=-5e-8` 放得过松；② 平地抬脚仅 2.9~4.1 cm，
卡在 8 cm 楼梯立面前，而旧 `foot_clearance` 用机身系高度平方，88.2% 惩罚落在支撑脚，
反而奖励蹲姿。因此 L7：
- 恢复一阶/二阶防抖：`action_rate=-0.008`、`smoothness=-0.01`，并把 `dof_acc` 收紧到 `-1.0e-7`
  （仍比原版 `-2.5e-7` 轻 2.5 倍，避免压制爬楼爆发力矩）；
- 关闭有支撑脚偏置的旧 `foot_clearance`（置 0.0），改用新增的世界系地形相对单边抬腿项
  `swing_clearance = -4.0`（`target = 0.10 m`，超过目标零惩罚，支撑脚因水平速度近零零偏置）；
- 任务总分从 3.0 收缩到 2.2（`tracking_lin_vel=1.5, tracking_ang_vel=0.7`），
  于是 `stand_still` 按 `2.2/3.0` 缩放为 `-0.35`，AMP 模仿系数同步缩放为 `0.75`，
  保持 AMP/Task ≈ 28% 的配比不变。
其余：竖直速度、横滚和俯仰角速度、机身姿态代价为 `-1.5、-0.03、-0.2`；
关节功率 `-1.0e-5`（比原版 `-2e-5` 轻 2 倍）；机身目标高度 0.30 m、高度误差权重 -1.0；
对齐原版 HIMLoco 关闭绊脚与大小腿碰撞惩罚（`stumble=0.0, collision=0.0`，保留机身触地终止兜底）。

AMP 使用基于 Unitree A1 解析逆运动学合成的全向对称对角小跑库 `a1_procedural_omni`（覆盖前/后/横移/转向/弧线，
标准站高 0.30 m、抬脚净空 9.5~11 cm、零滑步），`wmp30` 在关节角和关节速度之外加入机身系线速度和角速度，
让 AMP 判别器能区分近似原地的关节动作与伴随机身位移的步态。
模仿奖励系数为 0.75，`task_lerp=0.0` 时将模仿奖励加到任务奖励上。判别器隐藏层宽度为 [512, 256]，
学习率为 3e-5，每轮更新两次，权重衰减为 1e-4，输出头正则系数为 0.05，软目标尺度为 0.8。

动作网络隐藏层宽度为 256、128，在八个微步内通过 NLIF 膜电位读出动作，训练时使用矩形替代梯度。
架构方案 A 设置 `actor_intra_feedback=False`，关闭相邻微步之间的二值脉冲反馈。估计器有两层，
每层宽度为 64，GRSN 放电阈值为 0.70，使用六帧历史。`target_mode="himloco"` 从后继观测的
第 4 个分量开始截取目标编码器输入，跳过前三个速度指令分量。辅助更新期间冻结 CaReBN 统计，
每五轮跨环境和微步均衡采样，重新校准统计量。
"""

from ..common.rough import RoughCfg, RoughCfgPPO
from .robot import SHIMBaseCfg, SHIMBaseCfgPPO


class SHIMA1RoughCmdCurCfg(RoughCfg, SHIMBaseCfg):
    asset = SHIMBaseCfg.asset


class SHIMA1RoughCmdCurCfgPPO(RoughCfgPPO, SHIMBaseCfgPPO):
    class amp(RoughCfgPPO.amp):
        motion_set = "a1_procedural_omni"

    class runner(RoughCfgPPO.runner):
        experiment_name = SHIMBaseCfgPPO.runner.experiment_name
