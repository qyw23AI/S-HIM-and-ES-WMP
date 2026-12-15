# S-HIM 的脉冲策略：失败复盘与下一轮实验

**保留单阶段 S-HIM、A1 本体观测和 PPO，局部调整 Actor。** 第一项实验选每个关节的**输出群体内反馈**，因为现有 S4 能提供数学上等价的零反馈对照。第二项检验**真实五帧上的脉冲策略**，回答运动时序是否被“重复当前帧”浪费。若首要目标是尽快实现自主越障，第三项**节律步态参考加脉冲残差**有最直接的 A1 动作接口依据，但须量出步态先验自己的贡献。三案分别具有算子、接口或控制原理依据；没有一案已在本项目通过 16 cm 楼梯。

## 一、哪些失败可以相信

下面“平地通过”指 +0.6 m/s 命令下，250 个 50 Hz 控制步内净前进至少 1 m，每批 16 个起点。平地速度为全窗口、按回合取中位数的机身纵向速度。训练的指令方向速度、命令扰动的动作绝对差、首帧发放率和整批发放率分别解释。原始检查点与面板见文末逐运行表。

|试过什么，为什么选它|观察到什么|证据支持的判断|
|---|---|---|
|初始 128/64、T=4、每关节 5 个 LIF 输出单元。借鉴 PopSAN 分组读出，用静态首层节省计算|seed1 @225 楼梯 0/16，首帧输出发放率 0%。后来 E1-A @125 的训练探针末层发放率达 24.7%，平地仍为 0/16|旧权重确有状态相关的静默；一个首帧无法代表整类 Actor。恢复平均发放不保证 12 个关节有正确的相位和幅值|
|E1-B 偏置 +0.55；E1-C 加输出 CaRe-BN。使输出电流更常跨阈值|E1-A/B/C @125 均 0/16；末层发放率依次 24.7%、35.1%、28.9%。偏置组该轮 adapt 前后整策略 KL 达 1.646|发放的干预奏效，短期运动没有改善。偏置可能增加对统计切换的敏感性|
|E2-A 冻结辅助批运行统计写入、B 平衡校准抽样、C 组合并下调辅助 LR。旧探针确实发现估计器更新可改写动作|三组 @125 平地均 0/16。E1-C、E2-C 同轮末的 adapt KL 分别为 0.173、0.059，辅助更新 KL 为 0.042、0.037|漂移可被削弱，尚不足以起步。E2-C 多项同时改变，不能给每项拆分功劳|
|E3 改 PPO 步长、自适应 KL、分组裁剪、放慢 log_std。依据是可运行 HIMLoco 的优化动态|脉冲各组 @125 均 0/16。固定 0.001 组与自适应组 std 约 0.37、0.87，都没走；自适应组末轮 LR 降到 1e−5。std×0.25 配方另一次从头运行，到 200/250/300 轮仍全为 0/16，@300 为 −0.023 m/s|125 轮只说明短期无收益；300 轮、61.44M 交互持续停滞是较强负证据。继续给同配方加预算或只调探索幅度的优先级低。分组与裁剪上限同时变了，不能单独归因|
|同 GRSN 接口的连续 ELU 正对照|固定低 LR 的 ELU @125 为 0/16。自适应组合 ELU @125 也是 0/16，@200 为 14/16，@250/300 均为 16/16。@300 正/零/反命令速度 +0.589/−0.013/−0.698 m/s|这是 125 轮会错杀好模型的直接证据。当前估计器和奖励可以支持有向步行；两条 ELU 配方和脉冲配方的优化设置有差异，不能全归给激活函数。ELU @300 在 4/8/12/16 cm 均为 0/16。4 cm 首阶到达 10/16、第一段顶部 1/16；16 cm 首阶到达 0/16。成熟 HIMLoco 同场 16 cm 为 6/16|
|S1：256/128、T=8、群体 10、LayerNorm。试图提高表达分辨率、消除 Actor 的批统计依赖|@200 平地 0/16，0.0048 m/s；训练末轮三层发放率约 23/34/25%|扩宽、加微步、增群体和 LN 的组合没形成可用步态；这些变量未独立比较。估计器仍用 CaRe-BN，整策略 adapt KL 不能全部归给 Actor|
|S2：在大 Actor 上调整 SwAV 温度、归约、辅助 LR 与 KL 目标。S3 尝试更激进的固定 LR 等|S2 @150/200/225 速度 0.065/0.059/0.010 m/s，均 0/16，@150 已有正反向差异。S3 @200 为 0.008 m/s，clip fraction 0.485。S2 的 target_mode 仍为 obs|S2 有过弱有向响应，后来退化，缺乏稳定步态。S3 的高裁剪比例不支持继续单纯加 LR。这些结果还没有单独检验 HIMLoco 的特权目标切片|
|S4：高斯群体输入、电流型 LIF、群体输出，更接近 PopSAN 原始配方|日志到 @70，训练指令方向速度 0.003 m/s，三层发放率约 30/40/48%；有 @50 权重，缺同口径平地面板|属于短预算且缺回放。应先给已有权重补面板。命令、重力、关节与单位范数 latent 共用一套初始感受野范围，可能产生不同的量化精度；须测每组通道编码覆盖与输入扰动可分辨率|
|S5：去掉末层阈值，将隐藏发放率经线性层及分组读出转为动作。S6：无 Actor 归一化、矩形 surrogate、阈值 0.5，末层非发放泄漏膜电位取时间均值|S5 @200 平地 0/16，−0.015 m/s；两隐藏层发放约 23/29%，命令动作差 0.099。S6 的最新日志/面板见文末|S5 的两个末端仿射可折为一个；不同发放顺序但相同计数得到同一动作。S6 对微步顺序有不同权重，但每个控制帧仍重置，且多个因素同时改变。两者都不能作为“所有膜电位解码无效”的证据|
|教师热启动：期望先进入有用动作区域，再由 PPO 接管|热启动 @75 学生独立楼梯 0/16，最远 1.405 m，首阶 1.50 m；最终 @300 为 0/50。带教师采样时的速度混入了教师动作|模仿拟合、独立状态分布和 PPO 切换是不同条件。运行统计可引起大 KL 已有证据，但没有反事实证明它独自造成失败。此路线保留为诊断，正式单阶段从头训练|

多数分组只有一个训练种子；“0/16”限制的是该检查点在这个窗口内的能力。E0 的固定 FP32 策略通过了概率比重算与 timeout 核查。它不能替未来有相位状态的 Actor 做验收。[E0](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e0_contract.json) · [成熟 ANN 面板](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e0_ann_baseline.json) · [ELU 楼梯](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_pos_elu_adaptive/stairs_300.json) · [旧检查点审查](../S-HIM-early/S-HIM单阶段越障实验方案.md)

## 二、论文成功的条件，哪些移到了这里

- **PopSAN 确实做过 PPO。** Tang 等在 HalfCheetah、Hopper、Walker2d、Ant 对比了 PPO、TD3、DDPG、SAC；还单独考察了可学习输入群体的作用。最初选择有直接根据。S-HIM 初版借了输出群体，却用静态首层替代输入群体；S4 才更接近原型。原文指标是连续控制回报，本项目还要在移动的潜变量输入上学会双向指令、足间协调和楼梯通行。[§2、§3.1、Fig.3、Fig.5](https://proceedings.mlr.press/v155/tang21a/tang21a.pdf)
- **FullySNN 是真四足证据，但动作接口有关键差异。** 论文分别与 RMA、AMP 结合，并描述时间压缩和辅助输出。作者公开 RMA 仿真代码中，一条实际执行路径将前四维输出作为四足相位调整、余下作为关节残差，PMTG 先算出关节参考再送力矩控制；AMP 是另一条路线。当前 S-HIM 的 12 个关节偏移要从奖励自行发现起步节律，输入还包括共同训练的估计量。仅迁移 PopSAN 层无法继承该步态先验或 AMP 的运动风格信号。此实现证据只归于所查的 RMA 路径。[FullySNN §II、Figs.2–4](https://arxiv.org/abs/2310.05022) · [RMA 仿真 step](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py)
- **CaRe-BN 与 Proxy Target 解决不同的策略漂移。** 前者调运行统计，连续实验包括 DDPG/TD3；后者让可微 ANN 目标策略拟合在线 SNN，处理离策略目标网络软更新时的离散跳变。S-HIM 的 PPO 需要用采样时行为概率作分母，且没有 TD3 式 target actor。可借两文的输出跳变诊断；把 Proxy Target 接到 HIM 的 SwAV target 上会更新错对象。[CaRe-BN](https://openreview.net/forum?id=AaZVrbElhC) · [Proxy Target §4.1–4.3、Eq.8](https://arxiv.org/html/2505.24161v3)
- **“膜电位读出”包含不同机制。** Akl 等在 TD3 连续控制中取末时刻电压；ILC-SAN 用逐 tick 的二值输出群驱动解码神经元，比较 last/max/mean、泄漏与群内连接。S6 用泄漏系数 0.5 的末层电流积分、再取时间平均；它没有输出脉冲群内反馈。特别是无泄漏线性积分的末电位，对同一脉冲序列只等于加权计数，缩放后与发放率线性读出等价。仅换读出名称不会增加表达力。[Akl 等的方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC9894879/) · [ILC-SAN §III–IV](https://arxiv.org/html/2401.05444) · [作者实现](../../../third_party/upstream/spikingjelly/spikingjelly/activation_based/examples/ilc_san/ilc_san.py)
- **GRSN 的时间单位值得迁移。** TAP 用环境帧而非同一输入的重复微步推进状态，验证包括部分可观测控制与多智能体任务。ES-Parkour 还有视觉、循环融合和蒸馏动作标签。两者分别支持时序机制和教师监督的可行性，未验证本任务无教师 PPO。[GRSN Fig.2、Alg.1](https://doi.org/10.1609/aaai.v39i2.32139) · [ES-Parkour Fig.3](https://arxiv.org/abs/2503.09985)
- **CPG-RL 的 A1 证据针对动作参数化。** 原文使用学习到的振荡器调制、足端轨迹和逆运动学，控制频率、PD 增益与本机不同。另一篇 A1 不平地形预印本使用 CPG–RES 与两阶段 EP-PPO。两者都支持把节律作为可检验先验，均不能替本项目单阶段 SNN 验收。[CPG-RL §III–IV](https://arxiv.org/pdf/2211.00458) · [EP-PPO §3–5](https://arxiv.org/html/2605.09595v1)

另检索了模型式 SNN 机械臂、机械臂和 UAV 的脉冲 PPO 等。它们为跨任务可训练性提供旁证。Zotero 本地 API 当时拒绝连接，本次从本机文库数据库只读快照与已存 PDF 核对，随后用公开原文交叉检索。[HIMLoco](zotero://select/library/items/8IEMJYIL) · [PopSAN](zotero://select/library/items/X94ZEF8B) · [FullySNN](zotero://open-pdf/library/items/MX575FYP) · [CaRe-BN](zotero://open-pdf/library/items/J2PBQYNA) · [GRSN](zotero://open-pdf/library/items/LU3YFJJW) · [Proxy Target](zotero://open-pdf/library/items/QF757IAF) · [检索与阅读记录](sources.json)

## 三、三个新方案及其可行性

共同合同为 50 Hz、45 维本体观测、最近五帧、双层 GRSN 估计三维速度与 16 维 latent、特权 Critic 238 维。估计器、训练目标编码器和原型用速度回归与 SwAV 更新；Actor 通过自己的在策 PPO 更新，不回传到估计器。所有正式候选从头训练。已有 ELU 权重仅作同场比较或离线测量标签。[S-HIM 接口](../../../graduation/methods/s_him/policy.py) · [HIMLoco](https://junfenglong.com/HIMLoco/)

### A · 每个关节的输出群体内反馈

**A1，先验证等价基线。** 沿用 S4 的 64 输入、每维 10 个确定性高斯编码单元、256/128 隐藏层、12×10 输出群、T=5。在每个内部步对每关节群体脉冲做有符号加权，累加到末步后除以 T，包括对偏置的一致处理。反馈为零时必与 S4 的平均发放率读出等价。保持项目高斯动作接口，避免缩放或另加 tanh 改变初始探索。[PopSAN §2–3](https://proceedings.mlr.press/v155/tang21a/tang21a.pdf) · [ILC-SAN §III-B/C/D](https://arxiv.org/html/2401.05444)

**A2，单独打开反馈。** 关节 j 的输出群从第二个微步起在原输入电流上增加 Gⱼ·sⱼ,k−1 + bⱼ，矩阵 Gⱼ 为 10×10。12 个矩阵共 1200 个权重，另有 120 个群内偏置，均从零初始化；控制帧开始时 Actor 清状态。对照组固定 G、b 为零。原文表 V 中只加矩阵的综合指标 93.90%，无反馈为 94.95%，完整反馈才到 98.61%。因此先比完整模块与关闭模块，若有收益再拆矩阵与偏置。记录每关节不同动作码的数量、协方差有效秩、姿态或命令扰动引出的实际动作差、PPO 裁剪比例。若加反馈仅放大 KL 或提高群内同步度，平地没有可重复收益，停止此分支。原文包含 TD3 等其他成分，此处迁移的是输出群内相互作用。[ILC-SAN §III-D.5、§IV-D](https://arxiv.org/html/2401.05444)

**可行性实测。** 现有 S4 @50、64 条真实观测上的纯 PyTorch 接口检查得到 64×12 动作；零反馈时与旧动作最大差 **8.94×10⁻⁸**，随机标量探针能向反馈矩阵传回非零梯度。原作者 SpikingJelly 示例在本机 himloco 环境直接导入缺少 loguru，因此该核验使用局部算子实现。已验证前向和梯度，尚待验证步态收益。[检查脚本](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/policy-design-check/interface_check.py) · [原始结果](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/policy-design-check/result.txt)

### B · 让 Actor 按真实运动帧演化

**B1，输入与时间轴。** 按 t−4 到 t 取 5×45 已有历史。前四帧补 19 个零，最后一帧拼当前 19 维估计量，得到 5×64。一个 128 单元 GRSN 每帧更新一次，最后一帧的二值脉冲经有符号线性层生成 12 维均值。五帧的首末时间差为 80 ms；每次决策从零重放窗口，部署不需要跨回合隐藏状态。该单层初选旨在缩短代理梯度路径，是本项目工程假设。[GRSN Fig.2、Alg.1](https://doi.org/10.1609/aaai.v39i2.32139)

**B2，保留公平的记忆对照。** 同拓扑各自训练两组。一组看真实五帧，一组前四帧重复当前本体帧；两组末帧均输入由真实历史估计的 19 维特征。第三项仅用于评测，在环境内打乱前四帧顺序。PPO 缓存历史和行为策略当时用的 19 维特征，禁止用更新后估计器重造旧分母；reset 后重复首帧。比较启动时间、反向跟踪、触地前后腿间协调，以及时序置乱带来的性能损失。真实帧优势可复现，才支持 Actor 直接使用历史的新增价值。[GRSN Alg.1](https://doi.org/10.1609/aaai.v39i2.32139) · [本机 runner](../../../graduation/experiments/blind.py)

**可行性实测。** 复用项目 GRSN，在 64 条真实历史上得到有限的 64×12 输出，输入投影梯度非零。缓存重算、物理回放和时延尚待验证。真实五帧的首层输入不同，成本核算应算五次投影；不能沿用静态首层只算一次的结果。若要延长到跨窗口持久记忆，需另立序列 PPO、按环境重置和截断反传实验。[检查结果](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/policy-design-check/result.txt)

### C · 节律参考步态与脉冲残差共同控制

**C1，先量出步态先验。** 每个环境维护一个相位，四足使用固定对角相位差，按命令生成足端轨迹并经 A1 逆运动学求 q_ref。零命令平滑减小步幅与抬脚到站姿，前后、横移和偏航都需有确定映射。频率、净空与步长在 A1 可达域和开发地形上定界后锁定；不向策略提供楼梯高度真值。先记录纯发生器、零残差时的平地和各阶高度成绩。[CPG-RL §III-A、式 6–8](https://arxiv.org/pdf/2211.00458) · [已有 PMTG 与 IK](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/PMTrajectoryGenerator.py)

**C2，用同一在线 PPO 学反馈。** 64 维 S-HIM 特征拼 sinφ、cosφ；沿用 S5 类有符号读出的脉冲 Actor，产生 12 维高斯残差均值，零初始化末端使初始确定性行为等于纯发生器。执行端将高斯样本 u 有界映射为 δq，目标 q_ref+δq 转回当前 A1 动作顺序与 0.25 缩放。rollout 存 u，并用它算 PPO 概率比；历史中的上一动作与平滑/功率惩罚按真正执行的合成指令定义。相位随环境 done 清零，重算时用采样相位。测试纯发生器、发生器+ELU、发生器+SNN、同 SNN 无发生器。仅当残差对方向跟踪、恢复或阶梯通过率有独立贡献，才归功于脉冲学习。[RMA 执行接口](../../../third_party/upstream/FullySNNforLeggedRobots/RMA/quadruped-robot-master/rl-robotics/legged_gym/legged_gym/envs/base/legged_robot.py) · [CPG-RL](https://arxiv.org/pdf/2211.00458)

**可行性边界。** 本机有 A1 轨迹/逆运动学参考代码，原文有 A1 实体运动结果。拟议 C 的 Isaac Lab 动力学尚未验证；先通过左右腿符号、FK→IK 回环、站立/倒走/转弯、关节/扭矩限位及异步 reset，才启动学习。论文需标注“步态先验辅助的 S-HIM”，单列先验计算量。其优势是降低发现节律的探索难度，代价是加入结构先验、增加动作接口工作，并可能限制非周期恢复动作。

## 四、执行顺序、预算和最终验收

1. **统一对照。** 使用现有 himloco、Isaac Lab 2.3.2、Isaac Sim 5.1.0、Torch 2.7.0+cu128。首先补齐文末缺失的 S4/S6 面板。再以同一配方训练 S4 和 ELU，建立和新分支的公平对照。建议把 E3-ELU 的 PPO 初始 LR 3e−4、自适应目标 KL 0.01、联合裁剪 10、辅助 LR 3e−4 作为一组固定条件；S4 原始配方另列。默认 5 epoch×4 minibatch、PPO clip 0.2、γ=0.99、λ=0.95；沿用同一组估计器/SwAV 配置、原奖励、粗糙地形和域随机化。首轮先作同权重 FP32 概率比≈1、微批置换、reset、timeout 检查。若调度频繁触底，独立增设固定 LR 对照。
2. **选最值得问的机制。** 按环境划分开发轨迹和留出轨迹。用相同状态测不同关节动作码、动作协方差、命令正负号、相邻接触相的输出。可把已会走的 ELU 动作为离线诊断标签，对原输入、隐藏脉冲、输出群分层做线性拟合比较留出误差；诊断参数丢弃。隐藏信息可读、输出群丢失时优先 A；缺时序定位时优先 B；动作可表达而闭环始终没有交替支撑时优先 C，同时测纯发生器。三种原因可能并存。
3. **预算。** 每组从头、2048×100，25 轮一存，30 分钟查看一次。100/125 轮只查合同、数值与预警；150/200/250/300 轮用相同回放条件。200 轮为 40.96M，300 轮为 61.44M 控制步。到 300 轮，若最近三个评点仍为 0/16、速度近零且无一致上升趋势，停止给该配方加预算。若速度、净位移和接近首阶人数持续改善，再延长到 400–600。先筛种子 1，仅把胜出组及其直接父组扩到训练种子 2、3。已完成组末 20 轮实测约 5.1–6.6 秒/轮；新 A 的群体反馈和 B 的五帧投影要重新测。
4. **行为门槛。** 平地两个相邻检查点各至少 12/16 净进 1 m，中位速度 ≥0.25 m/s，且零/反向响应正确，再做 4/8/12/16 cm 双段楼梯。固定两段各五级、0.6 m/s、800 步。统计到首阶、第一段顶、第二段前与 5.13 m 终点的人数和条件通过率，失败、超时、窗口截尾均入分母。首阶前就停，应查有向推进和场景分布；到首阶但无法抬腿，再查摆动净空、滑移、俯仰和训练中的台阶暴露。若 ELU 也同样卡关，另设课程分支，避免把课程改动混入 Actor 消融。
5. **正式成果。** 16 cm 开发面板 ≥13/16 后锁定检查点。两个未调参种子各 50 回合，各 ≥40/50，给 Wilson 区间；三训练种子分别列成绩，区分单模型与可重复结果。公平能耗须包括连续首层、发放驱动 AC、高斯编码、门控、读出，以及 C 的三角函数和 IK。给同设备 batch=1 的端到端 p50/p95 延迟，与 20 ms 控制周期比较；理论 45 nm 代理不能冒充整机功耗。

从旧大纲到新大纲的主要改动为“单个 S-policy 结构 → 可归因的三种备选机制”“只看平均发放 → 看闭环动作和接触相”“直接楼梯成功率 → 平地、到首阶、分段完成、锁定终验”。保留原始轻量结构作为基线。首次筛选建议只跑 A 的两个配对组，B 和 C 的投入由上述证据触发；三者的成功不作预设。

## 五、逐运行证据快照

北京时间 2026-11-26 22:05。平地列仅列真实 JSON 结果，格式为“检查点轮次：前进 1 m 回合数/16，机身速度 m/s”；最后一列是训练日志末轮带探索的指令方向速度，不同于确定性回放。

|运行与原始文件|已记录轮次|确定性平地|训练方向速度 m/s|
|---|---:|---|---:|
|[e1_a_default](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e1_a_default)|125|100：0/16，-0.013；125：0/16，-0.016|0.0021|
|[e1_b_bias055](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e1_b_bias055)|125|100：0/16，-0.018；125：0/16，-0.026|-0.0003|
|[e1_c_out_carebn](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e1_c_out_carebn)|125|100：0/16，-0.014；125：0/16，-0.013|0.0026|
|[e2_pos_elu](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e2_pos_elu)|125|100：0/16，-0.029；125：0/16，-0.018|0.0074|
|[e2a_freeze_aux](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e2a_freeze_aux)|125|100：0/16，-0.015；125：0/16，-0.015|0.0009|
|[e2b_balanced_cal](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e2b_balanced_cal)|125|100：0/16，-0.014；125：0/16，-0.013|0.0012|
|[e2c_combined_aux3e4](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e2c_combined_aux3e4)|125|100：0/16，-0.015；125：0/16，-0.014|0.0009|
|[e3_adaptive](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_adaptive)|125|100：0/16，-0.016；125：0/16，-0.018|-0.0004|
|[e3_clip10_sep](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_clip10_sep)|125|100：0/16，-0.014；125：0/16，-0.013|0.0013|
|[e3_lr1e3](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_lr1e3)|125|100：0/16，-0.014；125：0/16，-0.014|0.0014|
|[e3_pos_elu_adaptive](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_pos_elu_adaptive)|300|100：0/16，-0.002；125：0/16，0.002；200：14/16，0.330；250：16/16，0.593；300：16/16，0.589|0.3696|
|[e3_std025](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_std025)|125|100：0/16，-0.018；125：0/16，-0.018|-0.0001|
|[e3_std025_300](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/e3_std025_300)|300|200：0/16，-0.024；250：0/16，-0.025；300：0/16，-0.023|0.0014|
|[s1_ln_pop_t8](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s1_ln_pop_t8)|200|150：0/16，-0.003；200：0/16，0.005|0.0070|
|[s2_ln_pop_e4](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s2_ln_pop_e4)|225|150：0/16，0.065；200：0/16，0.059；225：0/16，0.010|0.0218|
|[s3_ln_pop_fixed2e3](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s3_ln_pop_fixed2e3)|200|150：0/16，0.012；200：0/16，0.008|0.0283|
|[s4_popsan](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s4_popsan)|70|暂无面板|0.0030|
|[s5_linout_e4](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s5_linout_e4)|200|150：0/16，-0.017；200：0/16，-0.015|0.0063|
|[s6_nlif_rect](../../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s6_nlif_rect)|210|暂无面板|0.0039|

实施文件按方案与步骤整理于[训练计划](training-plan.csv)。论文版本及来源见[检索记录](sources.json)，可供后续修订的结构化方案见[设计交接](method-handoff.json)。
