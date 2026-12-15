# A1 FullySNN 第 5000 轮复核

2026-12-14 · [总记录](../progress.md#fully) · [六项对照](e02_main_baselines.md) · [原协议结果](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/replay/summary.csv) · [本轮回执](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/)

**平地全摔受起步时序和跨仿真差异影响。直角楼梯上不去，在 Isaac Lab 里就能复现。** 暂时将这个模型记为「FullySNN-RMA 项目适配版，A1，单种子，AMP 关」。保留这条失败记录，暂不把它作为论文原版复现或唯一的 SNN 基线。

![A1 原生课程 5 厘米低阶网格剖面及同权重对照](fullysnn-step-profile-20261214.png)

## 1　先验证加载和原生环境

- 取 [最终权重](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/fully-adapt/model_005000.pt)，A1，`himloco_a1_b0_reflex_climb`，种子 1。SHA-256 为 `de21a21e7fbb7ce44598e937664a2ce369a9e8882cb880dcae28e5b4a5a8b141`。3750 轮特权策略训练、1250 轮历史适应。后者只改了适应模块的 6 个张量。[阶段核验](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/verification.json)
- 部署时用六帧本体历史估计环境信息。教师对照保留同一个脉冲 Actor，换用特权编码器，额外输入真速度、扰动和 187 个高程点。教师只用于定位问题。抽取 16 个起点的前 16 个控制步，共 256 条实际历史。项目 CPU 推理、作者同一 Actor 的 `act_inference` 和 Isaac Lab GPU 记录的动作逐项一致，最大绝对差 0。这个检查只验证相同输入下的推理路径。[推理核验](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/inference.json) · [加载实现](../../../graduation/methods/fully_snn/rma.py)
- 原生入口在本机 GPU 无窗口执行。混合 B0 的 4096 环境尝试在初始化时被终止，原因未确认。改用 256 环境跑完 800 步，XY 跟踪 RMSE 为 0.511 m/s，平均每步奖励 0.0240，15 次复位。当前入口有持续倾斜终止，且未还原 4096 个环境的历史等级分布，不能据此比较训练末轮课程等级。[原生混合评测](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/b0_256/validation.json)
- 原有平地面板在 0.6 m/s 指令下，15/16 在 16 秒内净前进至少 1 米，机身前向均速中位数 0.612 m/s。该面板保留观测噪声、时延和多项物理随机化，且不限制横移。A1 历史 `base` 触地存在漏判。下文以位姿和足端判据另算。[平地面板](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/panel_flat.json) · [面板配置](../../../graduation/legacy/s_him/evaluation_config.py)

## 2　为什么以前 MuJoCo 平地全摔

在 Isaac Lab 的 A1 B0 环境和 MuJoCo 3.16.0 用相同的名义关节角、零初速、42 cm 起始高度、0.6 m/s 前进指令和零偏航角速度指令。关闭噪声、随机化、推扰和航向纠偏。每 20 ms 给一次动作，4 个 5 ms 物理步，PD 增益 40 和 1，动作缩放 0.25。16 个起点为 8 个纵向位置乘 2 个初始偏航角，平地上许多轨迹高度相关。**全篇只有一个训练种子。**

|平地部署策略|直接起步|先执行 20 ms 零动作，再用当前帧重填六帧历史|
|---|---:|---:|
|Isaac Lab 平面|14/16，另 2 次越界|13/16，另 3 次越界|
|MuJoCo 平面|0/16，16 次跌倒|16/16|
|MuJoCo 改为按关节限矩|0/16|16/16|

终线为机身 x ≥ 5.13 m 且四足 x > 4.29 m、足高 > −3.5 cm。先判机身高度 < 14 cm 或机身向上轴的世界 z 分量 < 0.3，再判横移绝对值 > 1.5 m，再判完赛。取最早事件。零动作仍有站姿 PD。Isaac Lab 预步计入 800 步，MuJoCo 预步后另有 800 步，差 20 ms，表中无超时。终点成绩和持续直行分开看。

1. **起步时序影响很大。** [原生适配器](../../../third_party/MyHIMLoco/isaaclab_migration/himloco_lab/adapter.py)复位时先走一步零动作。历史 MuJoCo 直接让策略接管。MuJoCo 起点 0 改动前后前 7 个动作完全相同，第 7 步末接触数从 0 变为 3，第 8 步动作开始分开。落地时机改变了后面的步态。30 cm 起步时加预步仍只过 8/16，不能把 20 ms 当成通用修复。
2. **两个物理引擎在接地前已经分开。** 直接起步的起点 0，首帧观测和首个动作相同。第一个 20 ms 后机身坐标的最大差约 0.205 mm，关节速度最大差 0.233 rad/s，下一步关节目标最大差 0.0306 rad。第 7 步末 PhysX 已记录足端竖直力，MuJoCo 接触数仍为 0。具体来自惯量、积分、接触等参数的比例尚未分离。[逐步比较](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/divergence.csv)
3. **限矩没有解释这批失败。** MuJoCo 旧软件上限统一为 33.5 N·m，URDF 还限制髋为 20 N·m。改用 20/55/55 N·m，平地结果不变。全程平地非髋峰值 23.36 N·m，直梯补测峰值 25.54 N·m。
4. **持续走直仍然差。** 走过终线后继续记录到窗口结束，原生直接起步最终横移绝对值中位数 5.23 m，MuJoCo 预步组 3.13 m，两组均有 16/16 在窗口内越过侧线，均未几何跌倒。原生同场 ANN＋AMP 和 S-HIM＋AMP 也有横漂，中位数分别为 2.68 和 2.32 m。原生 0.3 m/s 指令下，42 cm 组净前进中位数只有 0.074 m，低速响应还需单独检查。

[原生平面](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/flat/summary.csv) · [原生完整窗口](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/window.csv) · [MuJoCo 起步消融](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/mujoco_probe/summary.csv) · [MuJoCo 完整窗口](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/mujoco_probe/window16_trials.csv)

## 3　在原生训练地形中单改台阶边缘

使用原生 B0 的 10 行 × 20 列课程地图，取从 0 开始计数的第 8 列、前四个等级，从中央低处向 +x 行走。未改变高度采样表。网格横向间距 10 cm，竖向精度 0.5 cm。名义 31 cm 踏深离散后为 30 cm，共 9 级。默认 `slope_treshold=0.75` 使相邻格点高度差超过 7.5 cm 的面竖直化。实际顶点显示前两档每级都有 10 cm 水平过渡，后两档为直角。另在进程内改为 0.40，使四档均为直角。未写回训练配置。[地形生成器](../../../third_party/MyHIMLoco/isaaclab_migration/himloco_lab/terrain/rough.py) · [高度场转换](../../../third_party/MyHIMLoco/isaaclab_migration/himloco_lab/terrain/heightfield.py) · [网格剖面](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/b0_sharp/profiles.json)

下表每格分母 16，指令 0.6 m/s，直接起步。终点为机身相对中心 x ≥ 3.80 m，且高于顶面 14 cm，横移和姿态判据同上。它衡量机身到顶，不要求四脚在顶面持续承重。训练的自动晋级规则、后文十级直梯完赛规则另计。

|高度、边缘|FullySNN 部署|特权教师|S-HIM 无 AMP|ANN 无 AMP|S-HIM＋AMP|ANN＋AMP|
|---|---:|---:|---:|---:|---:|---:|
|5 cm，原生斜面|16|16|16|16|16|16|
|5 cm，改直角|0|0|13|16|13|16|
|6.5 cm，原生斜面|8|12|16|16|16|16|
|6.5 cm，改直角|0|0|5|13|3|15|
|8.5 cm，原生直角|0|0|0|7|0|14|
|10 cm，原生直角|0|0|0|1|0|6|

- **第一道直边就卡住。** 5 cm 改直角后，部署策略和教师各 16 次都超时。机身最远 x 中位数分别为 1.45 和 1.47 m。首阶边缘在 1.30 m，部署策略有 4 次至少一只前足中心到达这条线，教师有 11 次，两组均无四足同时越线。提高指令至 1.0 m/s，两组仍各 0/16。只改善历史适应器难以补足整梯能力。
- **接近首阶时抬脚余量很小。** 取机身相对中心 x 在 0.35 至 0.95 m 的片段，前足中心高度减去 [URDF 碰撞球半径](../../../third_party/MyHIMLoco/legged_gym/resources/robots/a1/urdf/a1.urdf) 2 cm。每回合取两只前足中最高一次，再取 16 个起点的中位数。5 cm 直角组依次为部署 5.47、教师 5.90、S-HIM 无 AMP 8.95、ANN 无 AMP 10.25 cm。峰值不保证正好出现在越沿时刻。还需分离抬脚幅度、落脚时机和触阶后的再次抬腿。
- **保留不确定性。** 阈值改变会重建整张物理网格。8.5 和 10 cm 的中心线剖面保持直角，个别对照的计数仍会变化，例如 8.5 cm 无 AMP ANN 从 7 次变为 2 次。不能把每一个小差值归因于边缘或网络。在两档低阶、两个速度与额外直梯中，FullySNN 对垂直立面的失败一致。

[默认 B0](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/b0_up/summary.csv) · [直角 B0](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/b0_sharp/summary.csv) · [逐组足端数据](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/feet.csv)

## 4　独立十级直梯复查

沿用旧场景的首阶 x = 1.50 m、踏深 31 cm、10 级、0.6 m/s、42 cm 起点。Isaac Lab 中用自定义固定碰撞网格复建同尺寸几何，调用原生环境和控制链。按第 2 节的终线，足高阈值改为高于顶面减 3.5 cm。失稳高度相对四足所处最低一级计算。

- 原生固定网格的平地通道直接起步通过 15/16，与独立平面 14/16 分开存档。5、6.5、8.5、10、12、14、16 cm 共七档，FullySNN 部署和教师直接起步或先走零动作，各档均为 0/16，所有回合都超时。ANN＋AMP 在 5 cm 为 16/16，10 cm 为 7/16。[原生直梯](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/stairs/summary.csv)
- MuJoCo 增加零动作后，112 次都能撞到首阶，完赛 0/112。5 cm 有 7/16 至少一只前足在首阶持续承重，2/16 四足各自到过至少第一级，1/16 到过至少第五级。6.5 cm 起其余 96 次均无前足在首阶持续承重。正面撞沿用法向力 ≥ 5 N、法向 x 绝对值 > 0.8，踏面承重用 ≥ 10 N、法向 z 绝对值 > 0.9 且持续 4 个物理步。各档复用接近段，112 次不代表 112 个独立样本。[接触汇总](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/mujoco_probe/stairs_reset_summary.csv) · [逐回合](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/mujoco_probe/stairs_reset_trials.csv) · [判据](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/mujoco_probe/stairs_reset_verification.json)

## 5　论文与基线怎么写

Zotero 条目 `KBW3HN6C`，附件 `MX575FYP`，Jiang 等《Fully Spiking Neural Network for Legged Robots》，arXiv:2310.05022v3。[图 5 和 A1 实验](https://arxiv.org/pdf/2310.05022#page=3)描述 Isaac Gym 中速度跟踪偏差在 17% 内。未给出与本试验一致的直行时长、台阶截面、终止规则和十级成功率。图 6 的楼梯展示对象是 Cassie。不能把 17% 换成楼梯成功率，也不能用一条窗口均速宣布论文已复现。

|需要区分的内容|作者公开 RMA 代码快照|当前 A1 权重|
|---|---|---|
|动作控制|[步态发生器](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py)接收 4 个相位变化和 12 个关节残差|脉冲 Actor 直接给出 12 个关节目标偏移，需自行学会周期抬脚|
|输入与控制|[A1 配置](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/a1/a1_config.py)指定历史 40 帧、起始 36 cm、PD 20 和 0.5|历史 6 帧 × 45 维，起始 42 cm，PD 40 和 1|
|频率与宽度|[基础配置](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot_config.py)指定物理步 2 ms、4 步一次动作、隐藏层 512/256/128|物理步 5 ms、4 步一次动作，按权重核对为 256/256/256、群体大小 10、5 个内部微步|
|训练时序|[公开 PPO](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/algorithms/ppo.py)在 PPO 小批次中穿插适应器训练|[项目训练器](../../../graduation/experiments/blind.py)分开训练特权策略与部署适应器，最后 1250 轮不再优化 Actor|

公开快照为 [a57791b](https://github.com/thisisnotahuman/FullySNNforLeggedRobots/tree/a57791b4494452b8836c2a90df6ffe1a828d56f8)。论文报告 500 Hz 控制，公开配置推算策略调用 125 Hz，本项目为 50 Hz。公开快照不足以确定论文实际运行配置。[论文方法](https://arxiv.org/pdf/2310.05022#page=2)还描述了时间压缩和多阶段辅助优化，[图 8](https://arxiv.org/pdf/2310.05022#page=4)分列 PopSAN 和作者方法。当前只验证了 RMA 路径的群体编码脉冲 Actor，未核实上述两项完整实现。适应模块本身是普通 MLP。

**下一轮优先顺序**

1. 固定部署评测协议，预先写明直接起步和预步两项，统一仿真总时长。持续报告跌倒、横漂和低速响应。旧协议结果保留。低阶斜面和直角分列，先看触阶、前足持续承重、后足跟上，再看整梯。
2. 先测试特权教师。保留同一套无 AMP 条件，单改直角低阶课程，先看教师能否完成 5 cm 首阶。若要检验步态发生器，另设独立分支。历史训练的非空回合长度全是 1001 步，核实 `trunk` 与倾斜终止后再跑。[特权训练日志](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/fully-policy/validation.json)末 500 轮平均 KL 0.165、裁剪比例 63.94%，后续可单独对照较低学习率，现有数据无法确定其因果贡献。
3. 论文复现先核实作者的实际配置、方法分支和图 5 指令，复核速度响应。毕设同任务对照另保留 S-HIM 内部的 ANN、常规 SNN 和混合网络，统一训练预算、数据池及评测。当前这一组可报告为外部方法的迁移结果，不能据此宣称超过论文或证明 SNN 表达能力不足。

本轮只做评测，未训练或更改权重、训练源码及默认配置。原生测量有肩部视觉节点引用告警，关节、足端、动作和有限值检查通过。完整回执、测量程序文本快照和复核命令保存在本机 [evidence](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/evidence/commands.txt)，可按 [SHA-256 清单](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/native/SHA256SUMS)核验。`runs/` 由 Git 忽略，换机需另行保存。
