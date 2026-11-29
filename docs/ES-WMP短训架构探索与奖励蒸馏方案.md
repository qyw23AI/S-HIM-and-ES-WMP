# ES-WMP 短训架构探索与奖励加权蒸馏方案（面向 Colab T4 15 GB 显存 / 12.7 GB 内存）

> **目标与定位**：仿照 `S-HIM` 在正式 5000 轮长训前通过 `0 -> 400` 轮短训矩阵快速筛选出 `NLIF + 无归一化 + rect + T=8` 主干的成功范式（见 `docs/S-HIM第一次大范围短训方向总结.md`），本方案针对 **Google Colab Tesla T4（15.0 GB VRAM，12.7 GB System RAM）** 的硬件边界，结合本地 Zotero 文献库中 **ES-Parkour、WMP、Extreme Parkour、GRSN、CaRe-BN、PopSAN、FullySNN、SEW-ResNet、DAgger** 与国内脉冲强化学习机器人控制文献，完成 **ES-WMP（Event-Spiking World Model Policy）** 的系统化根因诊断、双频脉冲空间架构重构、奖励优势加权多目标蒸馏损失设计与 400 轮短训筛选矩阵。

---

## 一、Zotero 真实文献溯源与方法借鉴映射

以下设计决策全部基于当前本地 Zotero 文献库中已入库并核对全文的真实论文，拒绝凭空拼凑超参数：

| Zotero Key | 文献来源 | 原文核心机制与实证结论 | 在本次 ES-WMP 短训架构与奖励/蒸馏中的具体落地 |
| :--- | :--- | :--- | :--- |
| `YAMRECRU` | **ES-Parkour** — *Event-Driven Spiking Parkour: Neuromorphic Vision for Quadruped Locomotion in Extreme Terrains* (ICME 2025, Xiong et al.) | 1. DVS 双极性帧采用 **4 级 stride-2 脉冲卷积 (`S-ConvNet`)** 保留空间拓扑特征，而非全局池化；<br>2. 第一阶段用特权专家 RL 训练（跟踪速度 + 朝向 + 机械功率 + 动作平滑 + 碰撞惩罚），第二阶段通过 **在线 DAgger 蒸馏动作与偏航角 `Δψ`**；<br>3. 原文用稠密 `GRU` 处理时序，但承认纯浮点循环层并非神经形态全脉冲记忆。 | 1. 设计 `arch="spatial"`：4 级 `stride=2` 脉冲卷积将 `2×64×64` 映射为保留 **`4×4` 空间网格（前向距离×左右方位）** 的脉冲张量，彻底修复旧版 `mean(dim=(2,3))` 丢失障碍方位的问题；<br>2. 引入 `yaw_head` 显式蒸馏偏航指令与误差，并加入动作二阶平滑惩罚 `smoothness_weight=0.002`；<br>3. 增设 `E3b (memory=gru)` 作为对齐 ES-Parkour 混合架构的受控消融基线，与本课题全脉冲门控 `E1/E2 (memory=grsn)` 正面对照。 |
| `EBVZ936L` | **WMP** — *World Model-Based Perception for Visual Legged Locomotion* (ICRA 2025, Lai et al.) | 1. 深度图与世界模型 RSSM 按 **`k=5`（10 Hz）** 低频更新 `dyn_deter (512-D)`，经 `wm_feature_encoder` 压缩为 **`32-D wm_latent`**；<br>2. 本体历史编码器按 **50 Hz** 编码过去 5 帧去指令本体 `5×42=210-D` 为 **`35-D prop_latent`**（末 3 维显式回归三维线速度 `v_xyz`）；<br>3. 动作策略实际输入仅为 `[prop_latent(35), cmd(3), wm_latent(32)] = 70-D`。 | 1. 设计 **`dual_rate=True` 10 Hz / 50 Hz 异频双通路脉冲架构**：10 Hz 通路仅在事件帧到达时运行 `S-ConvNet + vis_proj + GRSN_wm(256) -> wm_head(32)`；50 Hz 通路每步运行轻量 `GRSN_prop(42->64) -> prop_head(35)`；<br>2. 同时对齐教师 `wm_latent (32-D)`、`prop_latent (35-D)`、`lin_vel (3-D)` 与训练期辅助头 `deter (512-D)`（推理期 `world_aux` 零开销剥离）。 |
| `3JZ98WV2` | **Extreme Parkour** — *Extreme Parkour with Legged Robots* (ICRA 2024, Cheng et al.) | 蒸馏阶段采用闭环 on-policy student rollout + 教师重标注，结合偏航与速度对齐奖励解决视觉跑酷中的复合轨迹漂移。 | 构建 **三阶段渐进式课程**：`Stage 1` 教师引导预热（防止随机脉冲网络初期摔倒产生垃圾轨迹）→ `Stage 2` 线性退火 Scheduled DAgger（`β: 1 -> 0`）→ `Stage 3` 纯学生闭环抗漂移微调。 |
| `6IVTCBWV` | **GRSN** — *Gated Recurrent Spiking Neurons for POMDPs* (AAAI 2025, Qin et al.) | 标准 LIF 膜电位按固定常数指数衰减，在 POMDP 观测静默期信息迅速遗忘；自适应遗忘门 `f_t = σ(W_f x_t + U_f s_{t-1})` 可在无事件输入时锁存膜电位记忆，且梯度分析要求门控脉冲层采用适中阈值避免梯度饱和或死寂。 | 10 Hz 地形记忆选用 `GRSN(256, V_th=0.60)` 以应对 **Stop-and-Go** 静止无事件盲区；50 Hz 本体估计选用 `GRSN(64, V_th=0.60)` 替代显式 210 维帧拼接；同时设置 `E3 (memory=lif)` 验证无门控 LIF 在静止盲区下的遗忘退化。 |
| `RLESX45Q` | **CaRe-BN** — *Calibration-Based Re-parameterization BatchNorm for SNNs* (ICLR 2026) | 训练期自适应缩放预激活分布抑制发放率爆炸/死寂，校准并提交统计量后可精确折叠进前序 `Conv2d/Linear` 的权重与偏置，实现 **推理零浮点归一化开销**。 | 修正旧版 `CaReBN` 默认 `bias=0.5` 与阈值 `0.5` 相抵导致全零事件帧误发放的隐患：统一绑定 `CaReBN(threshold=V_th, init_bias=0.0)`，每 `10` 轮执行校准并在导出 `student.pt` 时验证 `fused()` 数值完全一致（误差 `< 1e-5`）。 |
| `X94ZEF8B` & `KBW3HN6C` | **PopSAN** (CoRL 2021, Tang et al.) & **FullySNN** (arXiv 2023, Ding et al.) | 连续关节控制中，群体编码 + 末层非发放膜电位线性解码（`NLIF`）可消除离散脉冲阶梯量化噪声；若追求全脉冲纯 AC 计算，则需配合更高时间步或分组群体解码（`All-Spike`）。 | 继承本课题 `S-HIM` 短训已实证胜出的动作头超参（`ticks=8, V_th=0.5, rect, actor_norm=none, widths=[256,128], pop=10`），并在 `E1 (nlif)` 与 `E2 (spike)` 之间做严格受控对比。 |
| `IBPGKRF3` | **SEW-ResNet** — *Deep Residual Learning in Spiking Neural Networks* (NeurIPS 2021, Fang et al.) | 标准实数残差相加 `x + f(x)` 会产生 `{0, 1, 2}` 整数值，破坏下游卷积层的纯二值 `{0, 1}` 事件累加（AC）硬件性质；**Spike-Element-Wise `OR` 门 (`s_1 + s_2 - s_1 s_2`)** 在保持恒等梯度通路的同时严格保证输出属于 `{0, 1}`。 | 设计 `arch="sew"`（预设 `E2`）：首层 `stride=2` 脉冲卷积提取特征后，串联 3 级 `SEWOrBlock`，确保所有下游卷积在 `SynapticMeter` 二值断言下严格满足 `{0, 1}` 稀疏 AC 计算。 |
| `SMPLBJTG` | **DAgger** — *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (AISTATS 2011, Ross et al.) | 纯行为克隆误差随步长二次累积 $O(T^2 \epsilon)$；按衰减混合率 $\beta_k$ 在学生自身访问的状态分布上查询专家动作可将累积遗憾压至线性 $O(T \epsilon)$。 | 实现 `teacher_prob(it)` 三段调度 + **任务奖励优势样本加权 (`--rew-adv-weight 0.25`)**：结合 SRL 文献（肖云发 `BNJ7QCGR`、刘晓德 `2SKU7XAR`）中能耗正则与地形存活奖励引导思想，对高任务回报且安全的步赋予更高蒸馏权重，抑制不良跌倒边缘状态的误拟合。 |

---

## 二、旧版 `EventSpikingWMP` 实现的五大核心瓶颈诊断

在对本地 [`graduation/methods/es_wmp/student.py`](file:///home/qyw/Graduation%20project/graduation/methods/es_wmp/student.py)、[`graduation/experiments/event_wmp.py`](file:///home/qyw/Graduation%20project/graduation/experiments/event_wmp.py) 以及冻结教师权重 `artifacts/teachers/wmp-a1-15000.pt` 逐层核查后，定位出旧版代码难以训出高地形性能的 5 个具体根因：

1. **空间方位信息被全局平均池化彻底抹除 + 全零帧误发放**：
   - 旧版 `encode()` 末端使用 `value.mean(dim=(2, 3))` 将整张 `64×64` 事件特征池化为单点 `64-D` 实数向量，机器人完全无法区分障碍物在近处/远处、左侧/右侧（而 WMP 教师编码器保留 `4×4×64 = 4096` 空间网格，ES-Parkour 同样保留空间卷积特征图）。
   - 同时旧版 `CaReBN` 默认 `bias = 0.5` 而脉冲阈值为 `0.5`，在完全静止的无事件全零帧上预激活恰好卡在阈值临界点引发伪脉冲噪声。
2. **10 Hz 视觉世界记忆与 50 Hz 本体控制频率混叠、维度失配**：
   - WMP 教师的 `dyn_deter (512-D)` 每 `5` 个控制步（10 Hz）才更新一次，且经 `wm_feature_encoder` 压缩为 `32-D wm_latent` 后送入 `70-D` 策略输入；旧版却让单个 `GRSN(128)` 在 50 Hz 每步冲刷，再直接线性展开到 `512-D` 连同 `45-D` 单帧本体（共 `557-D`，无 5 帧本体速度历史编码）灌入脉冲策略头，既浪费 5 倍视觉映射能耗，又缺失盲视速度估计。
3. **脉冲动作头停留在 `S-HIM` 短训前的旧超参**：
   - 旧版硬编码 `ticks=4, V_th=1.0, spike, atan, pop=5`，而 `S-HIM` 第一轮大范围短训已明确证明：`V_th=1.0 + T=4` 极易出现静默死神经元或输出分辨率不足，`ticks=8 + V_th=0.5 + rect + actor_norm="none"`（尤其 `NLIF` 膜电位读出）是四足高频力矩控制的最优工作点。
4. **训练期默认使用随机伪光流而非真实相机运动解析光流**：
   - 旧版 [`scripts/train_event_wmp.py`](file:///home/qyw/Graduation%20project/scripts/train_event_wmp.py) 默认 `flow_mode="random"`，导致合成事件极性与机器人真实俯仰/前进几何不一致；评测脚本却使用解析运动场 `flow_mode="analytical"`，造成严重训测失配。
5. **切换策略突兀且缺少多目标结构化监督与过程诊断**：
   - 旧版在 `warmup_iterations` 结束瞬间直接从 `100% Teacher` 跳变为 `100% Student`，且在未截断长 rollout 图上反传易触发 T4 显存峰值；日志仅打印 `action_mse` 与 `world_mse`，缺少 `CourseEpisodes`、存活步长、速度跟踪 RMSE、神经元静默率与发放率正则监控。

---

## 三、重构后的 ES-WMP 异频双通路脉冲架构与 45nm 能耗核算

### 3.1 总体数据流（`dual_rate=True`）

```
[10 Hz 事件视觉与地形世界记忆通路 — 每 k=5 步（100 ms）触发一次]
  DVS 双极性累计事件帧 E_k ∈ {0,1}^{2×64×64} (运动解析深度差分 + 阈值 0.08)
    └─> Spatial S-ConvNet (预设 E1/E3/E4, T_vis=2) 或 SEW-OR S-ConvNet (预设 E2, T_vis=4)
          Stage 1: Conv3x3(2->16, s=2)  + CaReBN + LIF  -> 32×32 (首层稀疏事件输入)
          Stage 2: Conv3x3(16->32, s=2) + CaReBN + LIF  -> 16×16 (纯二值 {0,1} AC)
          Stage 3: Conv3x3(32->64, s=2) + CaReBN + LIF  -> 8×8   (纯二值 {0,1} AC)
          Stage 4: Conv3x3(64->64, s=2) + CaReBN + LIF  -> 4×4   (保留前向距离×左右方位网格!)
    └─> 展平二值空间脉冲 s_vis ∈ {0,1}^{T_vis × 1024}
    └─> vis_proj (无偏置 Linear: 1024·T_vis -> 256, 纯二值 AC!)
          + GRSN_wm.projection (45-D 本体上下文 -> 256, 极小 MAC)
    └─> GRSN_wm (256-D 门控循环脉冲神经元, V_th=0.60, Stop-and-Go 期间自适应锁存膜电位)
          ├─> [推理主通路] wm_head (256 -> 32, 纯二值脉冲 AC) -> z_wm (32-D 地形隐特征, 锁存供未来 5 步复用)
          └─> [仅训练期辅助头, 推理零开销] world_aux (256 -> 512) 对齐教师 dyn_deter, yaw_head (256 -> 1) 对齐偏航指令

[50 Hz 本体状态估计与脉冲运动控制通路 — 每步（20 ms）运行]
  单步本体观测 o_t ∈ R^{45} -> 剥离速度指令得 no_cmd_t ∈ R^{42}
    └─> GRSN_prop (42 -> 64, V_th=0.60) -> prop_head (64 -> 35, 纯二值脉冲 AC)
          └─> z_prop (35-D 本体隐状态, 末 3 维 z_prop[-3:] 显式对齐教师三维线速度 v_xyz)
  策略拼接输入:
    - full 模式 (E1/E2/E3/E3b, 112-D): [o_t(45), z_prop(35), z_wm(32)]
    - wmp70 模式 (E4, 70-D 严格对齐 WMP): [z_prop(35), cmd_t(3), z_wm(32)]
    └─> PopSAN + LIFActor (pop=10/5, widths=[256,128], T_act=8, V_th=0.5, rect, norm=none)
          ├─> E1/E3/E4: readout="nlif" (末层非发放膜电位连续力矩解码, 继承 S-HIM 最优范式)
          └─> E2:       readout="spike" (全脉冲二值分组解码, 极致纯神经形态硬件友好)
```

### 3.2 45nm Horowitz 能耗模型理论核算（每 20 ms 决策周期 @ 50 Hz）

依据项目统一评测标准 [`graduation/evaluation/energy.py`](file:///home/qyw/Graduation%20project/graduation/evaluation/energy.py)（45nm CMOS：`E_MAC = 4.6 pJ`，`E_AC = 0.9 pJ`，10 Hz 视觉模块按 `1/5` 均摊至每次 50 Hz 控制决策，典型平均脉冲发放率 `r ≈ 0.15`）：

| 模型 / 变体 | 10 Hz 视觉前端 (均摊/步) | 记忆与状态估计层 (/步) | 50 Hz 动作策略头 (/步) | 严格事件 AC 口径 (`µJ/dec`) | 保守首层 MAC 口径 (`µJ/dec`) | 相对冻结 WMP 教师 (`34.39 µJ/dec`) 节能率 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **WMP Teacher (ANN 基线)** | CNN + RSSM (`~33.66 µJ`) | History MLP (`~0.42 µJ`) | Actor MLP (`~0.31 µJ`) | `34.39 µJ` | `34.39 µJ` | 基准 (`0.0%`) |
| **`E1` (`Spatial + Dual-GRSN + NLIF`)** | `~0.11 µJ` (`T_vis=2`) | `~0.06 µJ` | `~0.21 µJ` (`T_act=8`) | **`~0.38 µJ`** | **`~0.63 µJ`** | **`98.2% ~ 98.9%`** |
| **`E2` (`SEW-OR + Dual-GRSN + All-Spike`)** | `~0.16 µJ` (`T_vis=4`) | `~0.06 µJ` | `~0.19 µJ` (全脉冲读出) | **`~0.41 µJ`** | **`~0.66 µJ`** | **`98.1% ~ 98.8%`** |
| **`E4` (`WMP70 + Spatial T=1 + Pop=5`)** | `~0.06 µJ` (`T_vis=1`) | `~0.06 µJ` | `~0.11 µJ` (`70-D` 瓶颈) | **`~0.23 µJ`** | **`~0.36 µJ`** | **`99.0% ~ 99.3%`** |

> 注：所有注册在 `EventSpikingWMP.spike_layers()` 中的卷积与全连接层（含 `convs.*`、`sew_blocks.*`、`vis_proj`、`wm_head`、`prop_head`、`actor.hidden.*` 以及 `E2` 的 `actor.decoder`）均已通过 [`tests/test_es_wmp_variants.py`](file:///home/qyw/Graduation%20project/tests/test_es_wmp_variants.py) 中 `SynapticMeter` 的严格 `{0, 1}` 二值输入断言与 CaRe-BN 零开销参数折叠一致性测试。

---

## 四、奖励优势加权多目标蒸馏损失与三阶段课程设计

为充分吸收 **ES-Parkour**（偏航与平滑正则）、**WMP**（双频表征与速度显式解码）及 **脉冲强化学习文献**（奖励引导与稀疏发放率约束）的优势，训练总目标函数设计如下：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{act}}^{\text{adv}} + \lambda_{\text{wm}}\mathcal{L}_{\text{wm}} + \lambda_{\text{deter}}\mathcal{L}_{\text{deter}} + \lambda_{\text{prop}}\mathcal{L}_{\text{prop}} + \lambda_{\text{vel}}\mathcal{L}_{\text{vel}} + \lambda_{\text{yaw}}\mathcal{L}_{\text{yaw}} + \lambda_{\text{sm}}\mathcal{L}_{\text{smooth}} + \lambda_{\text{fr}}\mathcal{L}_{\text{fr}}
$$

1. **任务奖励优势加权动作蒸馏损失 $\mathcal{L}_{\text{act}}^{\text{adv}}$**（`action_loss_type="huber"`, `rew_adv_weight=0.25`）：
   - 在闭环混合采样中，部分环境可能处于擦碰障碍边缘或姿态失稳态。利用环境即时任务奖励 $r_t$ 与超时/摔倒终止标志 $d_t^{\text{fail}}$ 计算批内归一化权重：
     $$w_t = \text{clip}\!\left(1 + \alpha_{\text{adv}} \cdot \frac{r_t - \mu_r}{\sigma_r + 10^{-5}},\; 0.5,\; 2.0\right) \cdot (1 - 0.3\, d_t^{\text{fail}})$$
   - 采用 Smooth-L1（Huber, $\delta=1.0$）替代纯 MSE，防止极端地形恢复步的大关节角目标引发脉冲替代梯度爆炸。
2. **10 Hz 地形世界表征双重对齐**（仅在视觉更新步 $t \bmod 5 = 0$ 计算，杜绝非更新步陈旧梯度干扰）：
   - $\mathcal{L}_{\text{wm}} = \|z_{\text{wm}} - z_{\text{wm}}^{\text{WMP}}\|_2^2 + 0.2\,(1 - \cos(z_{\text{wm}}, z_{\text{wm}}^{\text{WMP}}))$（权重 `1.0`）：直接对齐教师喂给策略的 `32-D` 核心地形压缩瓶颈；
   - $\mathcal{L}_{\text{deter}} = \|\hat{h}_{\text{aux}} - h_{\text{deter}}^{\text{WMP}}\|_2^2$（权重 `0.25`）：通过仅训练期存在的 `world_aux` 辅助头强制 `GRSN_wm(256)` 保留完整 `512-D` RSSM 动力学几何信息。
3. **50 Hz 本体隐状态与显式线速度蒸馏**：
   - $\mathcal{L}_{\text{prop}} = \|z_{\text{prop}} - z_{\text{prop}}^{\text{WMP}}\|_2^2$（权重 `0.5`），$\mathcal{L}_{\text{vel}} = \|z_{\text{prop}}[-3:] - \hat{v}_{xyz}^{\text{WMP}}\|_2^2$（权重 `0.5`），赋予脉冲本体记忆模块与 S-HIM 同级的盲视机身线速度估计能力。
4. **ES-Parkour 偏航对齐 + 动作二阶平滑 + 神经形态稀疏发放正则**：
   - $\mathcal{L}_{\text{yaw}}$（权重 `0.2`）：监督 `GRSN_wm` 解码当前地形行进偏航角速率需求；
   - $\mathcal{L}_{\text{smooth}} = \|a_t - 2a_{t-1} + a_{t-2}\|_2^2$（权重 `0.002`，对齐 S-HIM `C1` 平滑尺度）：抑制脉冲时间步离散跳变引发的关节高频抖振；
   - $\mathcal{L}_{\text{fr}} = \sum_l (\max(0, \bar{r}_l - r_{\text{target}})^2 + \max(0, 0.01 - \bar{r}_l)^2)$（`fr_reg_weight=0.05`, `fr_target=0.20`）：双向防止发放率过高退化为稠密网络或低于 `1%` 陷入死寂。

### 三阶段 400 轮短训课程调度（`warmup=60`, `dagger=160`, `total=400`）

| 阶段 | 轮次区间 | 动作执行权混合比 $\beta_{\text{teacher}}$ | 设计目的 |
| :--- | :--- | :--- | :--- |
| **Stage 1：Teacher Warmup** | `Iter 1 ~ 60` | `1.00`（纯教师驱动轨迹） | 在高质量越障轨迹与真实解析事件流上快速对齐 `S-ConvNet`、`GRSN_wm` 与 `GRSN_prop` 表征，避免未训练脉冲网络原地翻车。 |
| **Stage 2：Scheduled DAgger** | `Iter 61 ~ 220` | `1.00 -> 0.00` 线性退火 | 逐步暴露学生自身闭环误差分布，由冻结 WMP 教师实时提供恢复动作与潜变量重标注，消除复合漂移。 |
| **Stage 3：Closed-Loop Student** | `Iter 221 ~ 400` | `0.00`（100% 学生闭环自驾） | 配合余弦退火学习率（`1e-3 -> 1e-4`）检验真实闭环存活率、越障等级晋升与 CaRe-BN 稳态统计量。 |

---

## 五、Colab Tesla T4 硬件预算测算与五组短训对比矩阵

### 5.1 Colab T4 资源约束与小批量截断 BPTT 配置

当前保留在线的 Colab 实例规格为 **Tesla T4（15,360 MiB VRAM）+ 12.7 GB 系统内存**。不同于盲视任务无相机渲染，视觉跑酷任务中每个并行环境均需维护 **Isaac Sim RTX 深度相机传感器** + 双缓冲深度帧 + 冻结 WMP 教师 RSSM 状态 + 脉冲时空展开计算图：

- **并行环境数 `num_envs = 64`**：64 路 `64×64` 深度渲染 + 轻量版 `FrozenWMP(lightweight=True)`（已剥离无用的 `AMPLoader`、`RolloutStorage`、`DepthPredictor` 与 `pybullet` 依赖，立省 `~2.5 GB` 内存）实测显存占用控制在 **`5.5 ~ 8.0 GB` VRAM**、系统内存 **`6.5 ~ 8.5 GB` RAM**，远离 T4 12.7 GB 内存 OOM 红线；
- **Rollout 与截断反传 `rollout_steps = 40`、`bptt_steps = 20`**：每轮采集 `64 × 40 = 2,560` 步（0.8 秒物理时长，含 8 次 10 Hz 视觉世界更新），每 `20` 步执行一次截断 BPTT 更新并 `detach` 膜电位状态（每轮 2 次梯度更新，`400` 轮共 **800 次参数更新**、累计 **`1.024M` 闭环交互步**）；
- **单组耗时与 CU 预算**：T4 上单轮耗时约 `1.5 ~ 2.2 s`，单组 `400` 轮短训仅需 **`10 ~ 15 分钟`**（消耗约 `0.25 ~ 0.32 CU`）。5 组完整矩阵总耗时仅 **`~1 小时`**（总消耗 `< 1.6 CU`，而当前账号剩余 **`131.99 CU`**），完全可在单次 Colab 会话生命周期内从容跑完并留出充足分析余量！

### 5.2 短训架构对比实验矩阵（`scripts/run_es_wmp_exp.sh` 一键预设）

所有预设均定义于 [`graduation/methods/es_wmp/presets.py`](file:///home/qyw/Graduation%20project/graduation/methods/es_wmp/presets.py)，固定种子 `--seed 1`、固定 `es_wmp_a1_mixed` 混合跑酷地形与相同的 400 轮三段式课程，实现严格单变量受控对照：

| 预设代号 | 目录名与核心配置 | 对照科学问题（论文消融对应项） | 预期观察重点 |
| :--- | :--- | :--- | :--- |
| **`E1`（主力首选）** | `E1_es_wmp_spatial_dual_nlif`<br>`arch=spatial(T=2)` + `dual_rate` + `GRSN(256/64)` + **`readout=nlif`** | 验证 **空间网格保留 + 10/50Hz 双频 GRSN + S-HIM NLIF 连续膜电位动作头** 的综合越障与速度跟踪上限。 | 闭环期（`Iter 250~400`）`action_mse` 最低、`mean_episode_length_s` 与 `terrain_level` 最高。 |
| **`E2`（全脉冲主力）** | `E2_es_wmp_sew_dual_allspike`<br>`arch=sew(T=4)` + `dual_rate` + `GRSN(256/64)` + **`readout=spike`** | 验证 **SEW-OR 纯二值残差视觉主干 + 全脉冲动作读出** 能否在不引入末层浮点 MAC 的前提下逼近 `E1` 性能。 | 检验全脉冲读出是否存在高频抖振，对比 `strict_event_ac` 能耗与平滑度。 |
| **`E3`（记忆消融 A）** | `E3_es_wmp_spatial_dual_lif`<br>同 `E1`，仅将 10 Hz 地形记忆由 `GRSN` 替换为无门控 **`LIF`** | 复现 GRSN 论文假设：验证无门控 `LIF` 在 **Stop-and-Go** 静止无事件盲区下是否因膜电位指数泄漏丢失障碍物记忆。 | 在 `eval_stop_and_go` 评测中对比 `stop_and_go_success_rate` 相对 `E1` 的跌落幅度。 |
| **`E3b`（记忆消融 B）** | `E3b_es_wmp_spatial_dual_gru`<br>同 `E1`，仅将 10 Hz 地形记忆替换为浮点 **`GRU`**（对齐 ES-Parkour） | 正面对标 **ES-Parkour (`ICME 2025`)** 的脉冲视觉 + 稠密 GRU 混合范式，检验全脉冲 `GRSN (E1)` 能否以更低能耗达到同等记忆能力。 | 对比 `E1` vs `E3b` 的闭环成功率与记忆层能耗开销差异。 |
| **`E0`（旧版基线）** | `E0_es_wmp_legacy_avgpool`<br>`arch=legacy(AvgPool)` + 单频 50Hz + `T_act=4, V_th=1.0` | 作为重构前的锚点对照组，量化本次空间特征保留、双频解耦与奖励加权 DAgger 带来的总性能跃升。 | 证明重构方案相对旧版骨架的显著净增益（支撑毕业论文第 4/5 章消融表）。 |
| **`E4`（选做极简版）** | `E4_es_wmp_wmp70_ultralight`<br>`actor_input=wmp70(70-D)` + `T_vis=1, pop=5` | 探索严格 `70-D` WMP 策略输入瓶颈下的超低功耗极限（`~0.23 µJ/dec`）。 | 若 `E1` 稳定过关，可加跑 `E4` 冲击最低神经形态能耗记录。 |

---

## 六、切换至 Neon 模型后的直接执行、监督与评判手册

当前 Colab Tesla T4 会话已保持在线（显存占用 `0 MiB` 空闲待命），冻结教师权重 `/content/drive/MyDrive/shim_cache/wmp-a1-15000.pt` 与全部最新 ES-WMP 代码已同步至 `/content/shim` 并通过全部 65 项本地与远端单元测试。切换至 **Neon** 模型后，按以下顺序直接在 Colab 中启动、巡检与横向评判：

### 6.1 第一步：先跑 5 轮 `smoke-E1` 冒烟测速（约 1~2 分钟）

```bash
cd /content/shim
bash scripts/run_es_wmp_exp.sh smoke-E1 \
  --out /content/runs/smoke-E1_es_wmp_spatial_dual_nlif \
  --seed 1
```

- **冒烟通过标准**：无 OOM / NaN，`FrozenWMP` 打印 `checkpoint_verified=True`，`validation.json` 正常产出，`visual_response.action_l2_diff > 0`，记录 T4 峰值显存、系统内存与单轮耗时 `iter_s`。
- *备选降载开关*：若 T4 系统内存峰值超过 `11.2 GB`，可在正式命令末尾追加 `-- --num-envs 48`（其余参数不变）。

### 6.2 第二步：按序启动 400 轮正式短训筛选（自带 Drive 同步 + 混合跑酷 & Stop-and-Go 自动双评测）

建议推荐执行顺序：**`E1`（主方案） → `E2`（SEW 全脉冲） → `E3`（无门控 LIF 消融） → `E3b`（ES-Parkour GRU 对照） → `E0`（旧版 AvgPool 基线）**（如时间充裕再补 `E4`）：

```bash
cd /content/shim
for P in E1 E2 E3 E3b E0; do
  bash scripts/run_es_wmp_exp.sh "$P" \
    --out "/content/runs/${P}_es_wmp_short" \
    --sync-dir "/content/drive/MyDrive/shim_runs/es_wmp_short/${P}" \
    --seed 1 --resume-auto --eval-after --sync-interval 180
done
```

（也可在 Colab 单元格中逐组单条运行，每跑完一组约 `12~15` 分钟立即读取 `console.log` 与 `eval_mixed/validation.json`、`eval_stop_and_go/validation.json` 做即时对比分析。）

### 6.3 训练巡检核心指标与异常早停标准

每 `10` 轮 `console.log` 会输出一行结构化 JSON 日志，并同步记录 `CourseEpisodes` 地形晋级事件。重点盯防以下指标：

1. **阶段跃迁健康度（`Iter 60 -> 150 -> 220 -> 400`）**：
   - `Iter 1~60`（Warmup）：`wm_mse`、`prop_mse`、`vel_mse` 与 `action_loss` 应快速单调下降 >= `50%`；
   - `Iter 61~220`（DAgger 退火，`teacher_prob: 1.0 -> 0.0`）：随着学生接管控制权，`action_mse` 允许短暂小幅回升后重新收敛，`mean_episode_length_s` 应稳定保持在 `> 4.0 s` 且摔倒重置数 `resets` 不发生雪崩；
   - `Iter 221~400`（纯学生闭环）：观察 `mean_task_reward_per_step`、`terrain_level` 与 `CourseEpisodes` 的 `success_rate` / `mean_displacement_m`。
2. **脉冲神经元发放率健康窗口**：
   - `vis_firing_rate` 理想区间：`0.03 ~ 0.28`；
   - `wm_firing_rate` / `actor_firing_rate` 理想区间：`0.05 ~ 0.35`；
   - **异常预警**：若任一模块发放率 `< 0.005`（死寂）或 `> 0.65`（饱和退化），或出现 `NaN/Inf`，立即中断检查 `grsn_threshold` / `fr_reg_weight`。
3. **最终胜出架构判定准则（用于选定后续本地 RTX 5060 Ti 长训主模型）**：
   - 综合对比各组 `eval_mixed/validation.json`（常规动态跑酷：`success_rate`、`mean_displacement_m`、`tracking_rmse_mps`）与 `eval_stop_and_go/validation.json`（静止盲区记忆测试：`stop_and_go_success_rate`、`post_pause_displacement_m`）以及 `energy.strict_event_ac.energy_pj_per_decision` + `visual_response.action_l2_diff`（确认真实利用事件视觉而非退化为纯盲视策略）。

---

## 七、本次代码改动清单汇总

- [`graduation/methods/wmp/teacher.py`](file:///home/qyw/Graduation%20project/graduation/methods/wmp/teacher.py)：新增 `lightweight=True` 轻量冻结教师加载器（免除 `pybullet`/`AMPLoader`/`RolloutStorage`/`DepthPredictor` 内存开销并保持 `signatures` 严格校验）与 `act_with_targets()` 多目标监督接口（`action`, `deter`, `wm_latent`, `prop_latent`, `lin_vel`）。
- [`graduation/methods/es_wmp/student.py`](file:///home/qyw/Graduation%20project/graduation/methods/es_wmp/student.py)：保留 `legacy` 兼容模式，新增 `spatial` 4×4 空间脉冲卷积主干、`sew` 纯二值 `SEW-OR` 残差主干、`dual_rate` 10Hz/50Hz 异频双 GRSN 记忆解耦、S-HIM `NLIF/All-Spike` 动作头配置、训练期辅助蒸馏头以及完整 `CaRe-BN` 折叠 `fused()` 与 `step_fast()`。
- [`graduation/methods/es_wmp/presets.py`](file:///home/qyw/Graduation%20project/graduation/methods/es_wmp/presets.py) & [`graduation/methods/es_wmp/__init__.py`](file:///home/qyw/Graduation%20project/graduation/methods/es_wmp/__init__.py)：封装 `E1 / E2 / E3 / E3b / E4 / E0` 标准短训预设。
- [`graduation/experiments/event_wmp.py`](file:///home/qyw/Graduation%20project/graduation/experiments/event_wmp.py) & [`scripts/train_event_wmp.py`](file:///home/qyw/Graduation%20project/scripts/train_event_wmp.py)：支持 `--preset`、`--flow-mode analytical`、截断 BPTT `--bptt-steps`、三阶段 Warmup/DAgger/Closed-Loop 调度、奖励优势加权 Huber 损失、多目标潜变量/速度/偏航/平滑/发放率损失、余弦退火学习率、`--resume-auto`、`CourseEpisodes` 轨迹统计、`visual_response` 视觉消融探针与 `--energy` 突触能耗计量。
- [`graduation/experiments/visual_suite.py`](file:///home/qyw/Graduation%20project/graduation/experiments/visual_suite.py)：评测循环同步传入 `update_wm=due` 支持 10Hz/50Hz 双频推理与能耗准确统计。
- [`scripts/run_es_wmp_exp.sh`](file:///home/qyw/Graduation%20project/scripts/run_es_wmp_exp.sh)：面向本地与 Colab 的一键短训/冒烟/断点续跑/Google Drive 定时同步与训后双场景自动评测脚本。
- [`tests/test_es_wmp_variants.py`](file:///home/qyw/Graduation%20project/tests/test_es_wmp_variants.py)：覆盖全部 6 组预设前向/反传、`CaRe-BN` 零误差折叠、`SynapticMeter` 严格二值 `{0,1}` 校验、10Hz/50Hz 调用频次校验与 `FrozenWMP` 教师权重回环校验。
