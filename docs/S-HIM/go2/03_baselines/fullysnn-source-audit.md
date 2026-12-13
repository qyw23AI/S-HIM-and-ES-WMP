# FullySNN 论文、公开实现与项目适配版逐项核对

2026-12-14 · [Go2 实施与验收方案](fullysnn-reproduction.md) · [历史运行记录](../../progress.md#fully)

**证据边界**　本文记录 A1 源码的实际行为，供 Go2 移植时查证。没有用 A1 新开实验。网络和 PPO 做过纯 CPU 检查。作者 Isaac Gym 完整训练、Go2 Isaac Lab 任务及跨引擎一致性尚未验证。静态配置、已执行的代码、同源补件和论文推测分别标注。

## 一　核对的是哪些版本

- Jiang 等，[Fully Spiking Neural Network for Legged Robots，v3](https://arxiv.org/abs/2310.05022v3)，2024-09-16。Zotero 条目 `KBW3HN6C`，附件 `MX575FYP`，PDF SHA-256 为 `e4021a2db60a5792dd1fb5f6cec3f4be8d68c79e2ed1650d4479382e649d39b8`。
- [作者仓库固定提交](https://github.com/thisisnotahuman/FullySNNforLeggedRobots/tree/a57791b4494452b8836c2a90df6ffe1a828d56f8)与[本地快照](../../../../third_party/upstream/FullySNNforLeggedRobots)均为 `a57791b4494452b8836c2a90df6ffe1a828d56f8`。下文源码链接相对总仓，需检出相应的上游目录。
- [项目适配器](../../../../graduation/methods/fully_snn/rma.py#L16)与[训练实现](../../../../graduation/experiments/blind.py)以总仓 `672fdbc` 为核对点。历史权重、运行目录和末轮验收以[原运行记录](../../a1/fullysnn-native-20261214.md)为准。

### 三个入口不能混用

|上游入口|实际路径和参数|可用于什么|
|---|---|---|
|RMA 下的 `a1`|[训练](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/scripts/train.py#L50) → [选择环境](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/utils/helpers.py#L204) → [构造环境](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/utils/task_registry.py#L112) → [机型覆盖](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/a1/a1_config.py#L55)与[基类](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot_config.py#L278)。4096 × 24 × 6000，2 ms × 4，16 维步态调制|以此为 Go2 移植主线，关闭 AMP。训练入口关掉手柄、取消固定命令并随机初始化回合长度|
|AMP 目录下的 `a1`|[注册](../../../../third_party/upstream/FullySNNforLeggedRobots/AMP/AMP_for_hardware-main/legged_gym/envs/__init__.py)和[配置](../../../../third_party/upstream/FullySNNforLeggedRobots/AMP/AMP_for_hardware-main/legged_gym/envs/a1/a1_config.py)。普通 PPO，235 维，含真速度和可见高程，5480 × 36 × 1500，2 ms × 4|独立校准 PopSAN。目录名不等于启用了判别器|
|AMP 目录下的 `a1_amp`|[AMP 配置](../../../../third_party/upstream/FullySNNforLeggedRobots/AMP/AMP_for_hardware-main/legged_gym/envs/a1/a1_amp_config.py#L37)。42 维策略、48 维特权、平地、PD 80/1、2 ms × 6，约 83.3 Hz，六段作者参考。配置上限 500000 轮|另一条实验路径。上限不能当作论文实训轮数，也不能直接沿用这套 A1 动作|

### 论文与公开实现能对上多少

|论文出处|核对结果|实验处理|
|---|---|---|
|[第 II 节，式 1–3](https://arxiv.org/pdf/2310.05022v3#page=2)|描述可学习的时间缩减和阶段辅助损失。[RMA Actor](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/modules/actor_critic.py#L437)与 [AMP 目录 Actor](../../../../third_party/upstream/FullySNNforLeggedRobots/AMP/AMP_for_hardware-main/rsl_rl/rsl_rl/modules/actor_critic.py)实际用固定五步。该提交未定位到对应的分段缩减和辅助头|先对齐固定五步。参考[文献 31 的原公式](https://ojs.aaai.org/index.php/AAAI/article/download/29066/30019#page=3)重建时另开实验。[仓库问题 2](https://github.com/thisisnotahuman/FullySNNforLeggedRobots/issues/2)也提出此疑问，核查时未见作者给出实现|
|[图 3、图 5、图 6](https://arxiv.org/pdf/2310.05022v3#page=3)|区分特权策略和适应部署。公开训练器实际交替更新。图 5 为 A1 跟踪示例，图 6 为 Cassie。未找到图 5 对应的具体训练入口、权重及 17% 误差统计定义|图 5 只能做近似指令回放。没有固定十级直角梯通过率可作论文门槛|
|[图 8、图 9、表 I](https://arxiv.org/pdf/2310.05022v3#page=4)|学习曲线分别列出 PPO、PPO＋PopSAN、PPO＋作者方法。表 I 给出分阶段能耗计算，无法反推图 5 使用哪一组微步。论文提到 500 Hz，RMA 的策略实际每四个物理步调用一次|公开配置先用 125 Hz 策略，单独验证 500 Hz 假设。区分脉冲微步、策略调用和仿真子步|

## 二　公开 RMA 与旧 B0 的关键差别

|项目|公开 RMA|项目历史适配版|
|---|---|---|
|控制|4 个相位偏移和 12 个关节残差，在预定步态上修正|12 个关节目标偏移，无原步态发生器|
|输入|当前 320 维，40 帧，教师另见 54 维。学生能读带噪机身线速度|当前 45 维，六帧，部署无真线速度|
|宽度|[训练器](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/runners/on_policy_runner.py#L69)传入 512、256、128|[构造调用](../../../../graduation/methods/fully_snn/rma.py#L25)未传宽度，沿用类默认的 256、256、256|
|每次采集|4096 × 24，8 ms 一次决策|4096 × 100，20 ms 一次决策|
|适应训练|教师采集，每个 PPO 小批后立即更新学生|3750 轮特权策略，随后 1250 轮独立适应|

这几项同时改变了网络容量、能看到的信息和要学会的控制问题。要判断某一项的独立影响，需用相同 Go2 资产、种子、课程和预算做单变量比较。旧权重与新输入输出均不兼容。

### 观测与历史

[环境拼接](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L439)和[噪声向量](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L945)按下表处理。切片从零开始，右端不含。普通和特权观测最后均裁至 ±100。

|切片|输入|比例与噪声|
|---|---|---|
|0–3、3–6、6–9、9–12|命令、RPY、机身系线速度、角速度|缩放均为 1，叠加均匀噪声半宽依次为 0、0.5、0.1、0.2。仿真路径未开速度估计|
|12–24、24–36|绝对关节角、关节速度|缩放为 1 和 0.1，缩放后噪声半宽为 0.01 和 0.15|
|36–72、72–96、96–120|三帧角度、两帧速度、两帧 PMTG 关节目标|按角度和速度原比例，从旧到新，拼接后不再加噪|
|120–133|四个相位修正、四个余弦、四个正弦、一个基频|按原量纲输入|
|133–320|187 个高程槽|仍采样地形，特定机型的观测与噪声缩放均为零。须保留输入宽度|

[教师额外 54 维](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L493)由 4 个足接触标志、12 个足力分量、12 个法线分量、4 个摩擦系数、12 个腿部碰撞标志、6 个外力与力矩、4 个腾空时间组成。缩放依次为 1、0.1、1、1、30、1、3。足接触用水平传感器力范数大于 1 N，腿部用净接触力范数大于 0.1 N。足端世界系约束求解力和刚体净接触力要分开核对。原机型按名称匹配 `thigh` 时还会选中肩部，Go2 须显式映射。

**历史模块的缺口。** 作者快照的 RMA 子树缺少 `rsl_rl/rsl_rl/env`。找到[同源工程的 HistoryWrapper](https://gitee.com/HUAWEI-ASCEND/quadruped-robot/blob/339d5592b489bc88e7755000432415f39b397d0f/rl-robotics/rsl_rl/rsl_rl/env/history_env.py#L62)，提交 `339d5592b489bc88e7755000432415f39b397d0f`，文件 SHA-256 为 `dd1ace89fc5aa1626ce5464f5cfaa69c9163fb9f48eb2602186c789d2262cffb`。该提交的训练入口、机型配置、PMTG、地形、PPO 和采样缓存六个文件与作者版逐字节相同。基础配置的步长仍为 3 ms，作者版本已改为 2 ms。只把缺失封装的行为作为高可信候选，不整仓替换。

- 按候选实现，40 × 320 展平为 12800，最旧在前。全量 reset 清零历史，[环境复位](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/base_task.py#L145)内部用零策略输出走一步。训练器首次取观测又会追加一次，预期是 39 帧零加一个当前帧。此后每个 step 追加一次，额外调用取观测也会推动窗口。
- [环境内部的局部复位](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L269)可能绕过外层封装，上一回合历史会留在窗口中。先用编号帧和错峰结束的两个环境验证调用链。保留同源行为与显式清零版的单独记录，两者不得混报。

## 三　网络和训练器的逐步核验

**网络。** 见[构造函数](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/modules/actor_critic.py#L373)、[脉冲编码](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/modules/actor_critic.py#L48)、[神经元更新](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/modules/actor_critic.py#L225)和[实际动作分布](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/modules/actor_critic.py#L549)。

1. 特权编码器为 54 → 256 → 128 → 18，学生为 12800 → 256 → 32 → 18，隐藏层用 ELU。Actor 接收 320 ＋ 18，Critic 输入当前帧及教师编码，连续网络为 338 → 512 → 256 → 128 → 1。只有策略中的部分计算使用脉冲。
2. 每个输入对应十个高斯神经元，可学均值初始化均匀覆盖 [−5, 5]，可学标准差初始为 √0.15。编码器积分超过 0.999 时发放并减去阈值，反传用恒等近似。3380 → 512 → 256 → 128 → 160。每次前向清空电流和膜电位，同一决策内循环五步。
3. 电流为 `c = 0.5 c_prev + Wx + b`，膜电位为 `v = 0.75 v_prev (1 − s_prev) + c`。仅在 `v > 0.5` 发放。替代梯度窗口为 `abs(v − 0.5) < 0.5`。五步发放率经分组一维卷积输出 16 个均值，解码器末端未调用 ELU。标准差取 `exp(actor.log_std)`，对数初值 −0.001，外层同名用途的 `std` 未参与分布。
4. `act_expert` 返回的元组要取均值，`act_inference` 用历史学生。单独导出脉冲 Actor 无法处理完整历史和步态发生器。部署需另存历史更新、归一化、适应器和控制器。训练器原有日志初始化须隔离，恢复时补存两个优化器、真实更新计数、学习率、随机状态和课程等级。

**每轮顺序。** 见 [PPO](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/algorithms/ppo.py#L46)和[采样缓存](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/storage/rollout_storage.py)。

1. 教师使用特权编码采集 24 步，超时用当前价值估计补偿。全批计算 GAE 并标准化优势。γ 为 0.99，λ 为 0.95。一次随机打乱供五遍复用，每遍四个小批，每批 24576 条。
2. [先算 PPO](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/algorithms/ppo.py#L155)。策略与价值裁剪均为 0.2，价值权重 1，熵权重 0.01，梯度范数上限 1。Adam 从 0.001 开始，每小批按 KL 调整。超过 0.02 除以 1.5，在 (0, 0.005) 乘以 1.5，限于 [1e−5, 1e−2]。
3. [再算历史适应](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl/rsl_rl/algorithms/ppo.py#L197)。用刚更新的教师无梯度重算目标，学生用单独 Adam、固定 0.001 学习 18 维 MSE，单独更新一次，无额外梯度裁剪。每轮两者各 20 次，各看完全量数据五遍。此 MSE 训练历史适应器，不能替代论文的阶段辅助头。

### 实际执行的 CPU 检查

本机 `himloco`，PyTorch 2.7.0+cu128 走 CPU 单线程，Torch 和 NumPy 种子 2022。直接导入作者 RMA 模块，显式传入配置宽度并将编码器和脉冲层分配设备改到 CPU。4 个环境、24 步，每步依次取标准正态 133 维加零 187 维、标准正态 54 维，零初始历史向左移 320 位再追加当前帧。教师采样后取标准正态奖励，全部未终止。末帧用最后一对观测求回报。该测试不经过缺失的环境封装。

|检查项|实测值|
|---|---|
|参数和历史缓存|5,595,997 个参数，含未使用的 16 个外层标准差参数。缓存形状为 (24, 4, 12800)|
|首个样本|前三个动作均值为 −0.14459182、0.26066941、−0.09477825，价值 0.18194541，动作标准差 0.99900049|
|单轮更新|价值损失 4.92292123，策略替代损失 −0.05711279，适应 MSE 0.06172878。两个 Adam 的步数均为 20，更新后参数均有限|
|两条上游 Actor 路径|同尺寸、同权重条件下，RMA 和 AMP 目录的 Actor 输出、输入梯度、13 个参数张量梯度完全相同。只能证明所测 Actor 的数值一致|

这些数值用于复查上游导入路径与算法顺序。尚未完成 Go2 迁移代码与参考端的前向、梯度和更新对齐。

**优化器实测。** 公开代码给两个 Adam 都传入了全模型参数。当前 PyTorch 下，用更新前钩子检查，第一次 PPO 有梯度的共 27 个张量、2,310,107 个参数，第一次适应更新仅涉及学生的 6 个张量、3,285,874 个参数。整轮结束两个 Adam 拥有状态的参数交集为零。移植时显式验证无梯度和零梯度的区别，避免共享参数被另一个优化器的动量推走。本轮末尾 PPO 学习率为 1e−5，适应器为 0.001。这是随机输入下的数值记录，不建议据此改初始学习率。

在相同软件和设备上按注册顺序拼接连续 FP32 原始字节，得到以下 SHA-256。首批梯度取优化器更新前非空梯度，PPO 已裁剪。跨平台先比较实际数组容差，不要求哈希相同。

|对象|SHA-256|
|---|---|
|初始参数|`3e391f7730f31415fd5b63cc675772fa487d1a1b5ee1aba98a0111798e15ab4c`|
|首次 PPO 梯度|`e527c75b65a87d4bdcc8b116c8ef52f0525835392147ab84f645a20ef1cd43b1`|
|首次适应梯度|`d3b5b57814164437e370a20b111b1ced7243783b80338d84218ba161afdea4aa`|
|整轮后参数|`98a42cfeb548ee5ecd975721427ee2cee4196f4a80c8e58766cddb37a49f351c`|

<details>
<summary>展开查看复核命令。仅在总仓运行上游张量模块，使用合成数据，无仿真和权重写入</summary>

```bash
"$HOME/miniconda3/envs/himloco/bin/python" -B - <<'PY'
import sys, torch, numpy as np, io, contextlib, json
sys.path.insert(0,'third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/rsl_rl')
from rsl_rl.modules import ActorCritic
from rsl_rl.algorithms import PPO
torch.set_num_threads(1);torch.manual_seed(2022);np.random.seed(2022)
with contextlib.redirect_stdout(io.StringIO()):
 m=ActorCritic(320,54,12800,16,actor_hidden_dims=[512,256,128],critic_hidden_dims=[512,256,128],activation='elu',init_noise_std=1.)
m.actor.encoder.device=m.actor.snn.device='cpu'
a=PPO(m,num_learning_epochs=5,num_mini_batches=4,entropy_coef=.01,gamma=.99,schedule='adaptive',desired_kl=.01,device='cpu')
a.init_storage(4,24,[320],[54],[12800],[16])
print('count',sum(p.numel() for p in m.parameters()),'version',torch.__version__)
h=torch.zeros(4,12800)
with torch.inference_mode():
 for t in range(24):
  x=torch.cat([torch.randn(4,133),torch.zeros(4,187)],dim=1)
  v=torch.randn(4,54)
  h=torch.cat([h[:,320:],x],dim=1)
  acts=a.act(x,v,h)
  if not t:print('sample check',a.transition.action_mean[0,:3].tolist(),a.transition.values[0].item(),a.transition.action_sigma[0,0].item())
  a.process_env_step(torch.randn(4),torch.zeros(4,dtype=torch.bool),{})
 a.compute_returns(x,v)
print('storage',a.storage.observation_histories.shape,'first reward',a.storage.rewards[0,0].item())
import hashlib
def fingerprint(arrays):
 h=hashlib.sha256()
 for p in arrays:
  h.update(p.detach().contiguous().numpy().tobytes())
 return h.hexdigest()
print('init',fingerprint(m.parameters()))
def observe(name):
 def before(opt,args,kwargs):
  if opt.state:return
  active=[(n,p) for n,p in m.named_parameters() if p.grad is not None]
  print(name,len(active),sum(p.numel() for _,p in active),[n for n,p in active if not (n.startswith('actor.') or n.startswith('critic.'))],fingerprint(p.grad for _,p in active))
 return before
a.optimizer.register_step_pre_hook(observe('PPO'))
a.adaptation_optimizer.register_step_pre_hook(observe('adaptation'))
print('losses',a.update())
print('end',fingerprint(m.parameters()))
print('both',len(set(a.optimizer.state) & set(a.adaptation_optimizer.state)))
print('ppo_steps',int(a.optimizer.state[m.actor.log_std]['step']),'adapt_steps',int(a.adaptation_optimizer.state[m.adaptation_module[0].weight]['step']),'lr',a.learning_rate,'adapt_lr',a.adaptation_optimizer.param_groups[0]['lr'])
print('finite',all(torch.isfinite(p).all() for p in m.parameters()))
PY
```

</details>

## 四　控制、地形和复位

- [控制子步](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L151)和[步态发生器](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/PMTrajectoryGenerator.py#L175)将 16 维策略输出拆为相位与关节残差，分别乘 0.2。相位修正加到基准时钟相位，不跨步累加。初相位 (0, π, π, 0)，复位交换左右相位。经[足端轨迹与逆解](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/PMTrajectoryGenerator.py#L294)加关节残差后，将绝对角度裁至 ±3 rad。[PD](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L733)计算 `20(q* − q) − 0.5 dq`，再限力矩。配置的 `action_scale=0.25` 在此路径不再乘一次。
- **纯函数对照。** 用上游原始几何常量，首次复位、水平姿态、零命令和零输出，t=0 时第一腿角度约 (0.01052, 0.77606, −1.58416) rad。t=0.2 s 时约 (0.02252, 1.20033, −2.46885)，髋系四足 z 为 (−0.13, −0.28, −0.28, −0.13) m。这只能说明名义摆幅 15 cm。Go2 采用[独立几何预检](fullysnn-reproduction.md)，不沿用上述关节角。
- [地形构造](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/utils/terrain.py#L101)为 10 行 × 20 列，每格 8 m，最高初始级 2。平滑坡、粗糙坡、从中心上梯、从中心下梯、离散平台、梅花桩、波浪依次为 15%、15%、15%、0%、20%、20%、15%。零起始列号 6–8 是中心低、向外爬升的楼梯。按几何判断方向，不能照抄分支注释。
- **网格实测只对指定版本成立。** 名义踏深 0.30 m，阶高为 `0.02 + 0.1 i / 10` m。本机 Isaac Gym Preview 4 的地形函数文件 SHA-256 为 `03a565cbb324d007e987055df562855c9a929bb4d24572a6b008392a8cd09f67`。CPU 生成时 `int(0.3 / 0.1)` 取 2，实际踏深 20 cm，单侧 13 级。2–7 cm 为 10 cm 过渡带，8–11 cm 为直沿。重新导入后必须从网格切片复测。作者回放脚本另设地形，不能替代训练分布。
- [奖励](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/a1/a1_config.py#L88)保留负值，按控制周期 0.008 s 缩放。线速度与角速度跟踪权重 2、1，竖向速度 −2，横滚俯仰角速度 −0.5，姿态 −5，机身高度 −1，力矩 −0.0002，关节加速度 −1.25e−7，目标平滑 −0.01，碰撞 −1，关节限位 −10，腾空 1，绊脚 −0.3，静站 −0.5，足高 −3，相位和残差各 −0.1，回合长度 0.1。对齐时比较每项原值、缩放值、总和和累计值。
- [指令与终止](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L293)方面，三轴各取 ±0.5 范围，10 秒重采，平移模长 ≤ 0.2 时清零平移。原 base 或肩部接触力范数大于 1 N 触发，超时用严格大于 2500 步。Go2 终止差异单列。复位时水平位置偏移 ±1 m，关节角乘 [0.5, 1.5]，根速度各分量 ±0.5。摩擦 64 桶、0.5–1.25，质量增量 ±3 kg，质心每轴偏移 ±0.05 m。特权路径每 15 秒[施加外力与力矩](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L826)，各分量幅度 10 N 与 10 N·m。
- **待验证的源码行为。** [环境初始化](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L1120)可能令摩擦特权回退为 1。[课程统计复位](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L326)对高级索引结果执行 `.zero_()`，有只改临时副本的风险。[降级公式](../../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py#L871)除以偏航指令，零指令要单测。先固定输入记录原行为，再单独评估修正，禁止悄悄合并到参考配方。

### Go2 资产指纹

- [原始 URDF](../../../../third_party/upstream/unitree_rl_gym/resources/robots/go2/urdf/go2.urdf)来自 `unitree_rl_gym` 提交 `276801e46c5d433564f24658bac64f254b7d2d4b`，SHA-256 为 `4f306754e9b3d73930ac8362aa456eb8912f2e886665618e7eced9627c1704a4`。
- 本机 `runs/.cache/go2/go2_blind.urdf` 为 `61d34432ca7b1ef753342b515e6c81aad70553cc8df92cd773071fa9d4f3e70c`。预处理去掉零质量的 IMU、雷达和八个小腿叶节点，涉及碰撞几何。跨机路径变动时比对规范化后的几何、惯量和链接集合。须明确区分源资产与实际生成场景。
- [Go2 解析逆解](../../../../graduation/rl/amp_motions/common.py#L10)用 `robot="go2"`。几何检查采用摆相 s 从 0 到 1，x 偏移 −0.05 sin(2πs)，z 为 −0.28 加 0.15 乘原三次抬脚曲线。测得三关节名义峰值角速度约为 0、9.69、8.87 rad/s。结果仅涵盖无残差的名义轨迹。
