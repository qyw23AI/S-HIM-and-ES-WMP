# S-HIM 早期历史考古档案（2026-10 ～ 2026-12-12）

> **只读历史归档**：本文从 [S-HIM 活跃推进手册](progress.md) 无损拆出，保留 2026 年 10 月至 12 月初的早期 A1（P0 / E0~E3 / s1~s10 / c1~c5 / L1~L8 / D2~D6）及 Go2 E00（B0 / R 系列 9 条线）与 12-12 复测明细，供论文背景追溯与排坑回查。  
> **返回入口**：[全局总控看板](../PROGRESS.md) · [S-HIM 活跃推进手册](progress.md) · [历史权重盘点](inventory.md)

<a id="early"></a>

## 3　早期 A1 实验如何走到现在

### 3.1　先让策略走起来

|实验|遇到的问题和处理|当时结果与保留的经验|
|---|---|---|
|P0、评测协议 v2|排查指令缩放、超时截断、复位后空回合。对重复输入只算一次投影|补齐观测缩放，物理指令 0.8 m/s 对应策略输入 1.6。早期 4 微步输入投影从 32768 降到 8192 MAC，动作差 0，梯度最大差约 5.96e-8。小批试验阈值降至 0.60 后发放率约从 3% 到 22%，只能验证信号能传递|
|最早的脉冲策略与 E0|从 128/64、4 个内部微步、每关节 5 个输出单元开始，检查策略概率比与超时处理|种子 1 @225 楼梯 0/16，首帧输出静默。E1 换偏置和输出归一化后末层已有脉冲，短期平地仍失败。后续同时测发放、动作幅度与实际位移|
|教师预热|2048 环境、300 轮，最初 75 轮引入教师|16 cm、踏深 27 cm、评测种子 31，[预热组 @300](../../runs/_archive/legacy_20261213/s-him-paper/teacher-warmstart/stairs/model-seed31.json) 为 0/50，[脉冲输出候选 @125](../../runs/_archive/legacy_20261213/s-him-paper/candidate-spike-output/stairs/model_000125-seed31-recovery.json) 为 0/16。保留负结果，主线继续单阶段学习|
|E1～E3|依次查输出偏置、归一化、辅助更新引起的动作变化、PPO 步长、裁剪和探索噪声|E1-C 到 E2-C，@125 的 adapt KL 由 0.173 降至 0.059，平地仍 0/16。E3 降低噪声更新速度的脉冲组到 @300 仍为 0/16。E3 自适应 GRSN + ELU 在 @125、200、250 分别为 0、14、16 次通过。需分别观察估计器和动作读出|
|s1～s3|增宽至 256/128，8 微步、群体 10、LayerNorm。后续同时调整交换损失、学习率和 KL|s1 @200 平地 0/16。s2 @150、200、225 前进速度 0.065、0.059、0.010 m/s，s3 @200 仅 0.008。s2 使用 obs 目标且多项同改，仍需 A6 的独立对照|
|s4、s5|PopSAN 高斯群体输入、电流型 LIF，以及隐藏发放率线性读出|[s4 @50](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s4_popsan/flat_50.json) 和 s5 @200 平地均 0/16。另有[层内反馈和时序输入接口试验](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/policy-design-check/result.txt)，只验证前向和梯度|
|s6、s7|无 AMP、沿用早期 ANN 奖励，改变 KL 设置|@250 和 @300 的平地 1 m 测试均为 0/16，速度中位数约 −0.015、0.000 m/s。检查平滑惩罚、动作幅度、探索噪声及参考步态|
|s8、s9|引入 a1_trot 与爬楼奖励，调整离散动作相关惩罚和探索方差|s8 从 @1700 续 600 轮，@2300 的 4/8/12 cm 双段窄梯完赛分别 13/9/4 次。s9 二值输出 @2700 的 4/8 cm 完赛 9/3 次。早期 ANN @4900 的 16 cm 为 6/16。参考中的速度和小跳与期望步态存在偏差，随后试对角步态，侧偏原因仍有混杂|
|s10|PopSAN 加 AMP|[@300 平地](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s10_amp_popsan/flat_300.json) 1/16，速度中位数 0.084 m/s。后来用同预算 c 系列再比较|

[评测修正](../../artifacts/evaluation-protocol-v2/README.md) · [P0 验证](../../artifacts/p0-validation/README.md) · [教师预热](../../runs/_archive/legacy_20261213/s-him-paper/teacher-warmstart/validation.json) · [E 系列](../_archive/S-policy/method-design.md) · [单阶段记录](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/)

<details>
<summary>展开 16 份 s8、s9 双段窄梯面板和各自续训来源</summary>

s8 为 AMP + NLIF，s9 为 AMP + 二值脉冲。每份平地 0.6 m/s 的 1 m 测试均为 16/16。楼梯每档 16 次，每次最多 800 步。表中缩短目录前缀，点击可查原始 JSON。父权重取同目录 validation.json 的 checkpoint 字段。s8 的两个 @2300 来自同一起点，成绩完全不同。snn_climb 分支继续练到 @2800，前三档完赛数都有回落。

|面板|父权重|4 cm|8 cm|12 cm|16 cm|
|---|---|---:|---:|---:|---:|
|[s8_e5 @700](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_e5/panel_700.json)|s8 @300|0|0|0|0|
|[s8_refine @900](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_refine/panel_900.json)|s8_e5 @700|1|0|0|0|
|[s8_climb @1200](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_climb/panel_1200.json)|s8_refine @900|1|0|0|0|
|[s8_upstairs @1300](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_upstairs/panel_1300.json)|s8_refine @900|0|0|0|0|
|[s8_stairs @1400](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_stairs/panel_1400.json)|s8_refine @900|0|0|0|0|
|[s8_refine2 @1500](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_refine2/panel_1500.json)|s8_refine @900|0|0|0|0|
|[s8_climb2 @1700](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_climb2/panel_1700.json)|s8_climb @1200|0|0|0|0|
|[s8_highstairs @2100](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_highstairs/panel_2100.json)|s8_climb2 @1700|2|0|0|0|
|[s8_snn_climb @2300](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_snn_climb/panel_2300.json)|s8_climb2 @1700|13|9|4|0|
|[s8_stairs_compact @2300](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_stairs_compact/panel_2300.json)|s8_climb2 @1700|0|0|0|0|
|[s8_snn_stair @2400](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_snn_stair/panel_2400.json)|未见同目录实参|9|6|2|0|
|[s8_snn_climb2 @2800](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s8_amp_nlif_snn_climb2/panel_2800.json)|s8_snn_climb @2300|11|6|1|0|
|[s9_climb @1000](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s9_amp_spike_climb/panel_1000.json)|s9_v2 @550|1|0|0|0|
|[s9_climb2 @1500](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s9_amp_spike_climb2/panel_1500.json)|s9_climb @1000|0|0|0|0|
|[s9_snn_climb2 @2100](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s9_amp_spike_snn_climb2/panel_2100.json)|s9_climb2 @1500|7|3|0|0|
|[s9_snn_climb3 @2700](../../runs/_archive/legacy_20261213/s-him-paper/single-stage-audit/s9_amp_spike_snn_climb3/panel_2700.json)|s9_snn_climb2 @2100|9|3|0|0|

</details>

**400 轮冷启动横筛。** 统一 2048 × 100、snn-stair、a1_trot、AMP 系数 0.5。下表为课程均级，旧报告里的“零跌倒”受终止条件影响。

|c1 PopSAN|c1b 放宽 KL|c2 NLIF|c3 全二值|c4 Actor CaReBN|c5 GRSN + ELU|
|---:|---:|---:|---:|---:|---:|
|0.374|0.666|2.405|1.459|0.388|2.815|

c2 的 4 cm 完赛 3/16，作为后续脉冲主线。c4 的 16 cm 有 9/16 到首阶。c5 课程最高，4 cm 完赛却为 0/16，且仍用 GRSN 估计器，不能当成原生 ANN。以上均按[当时面板](../_archive/S-HIM-early/S-HIM第一次大范围短训方向总结.md)解释。

### 3.2　L 系列从步态转向连续上楼

[旧运行目录](../../runs/_archive/legacy_20261213/s-him-long/)中的日志末轮、最后可用权重、预设训练上限可能不同。中断组只记实际见到的范围。

|批次|改了什么|读数、停止原因与后续处理|
|---|---|---|
|L1|对角步态，先练楼梯|日志到 3528 轮，@3500 单类楼梯均级约 6.32。与混合地形总体均值分开|
|L2、L3|混合地形、速度课程和 wmp30，对初始速度范围和晋级阈值做调整|分别见到 610、2070 轮。课程阈值与神经元发放阈值分开记录|
|L4、L4_v2|试 joint24 与奖励调整。第一轮记录到 427，v2 完成 5000|v2 总均级 5.188，上楼 3.565。旧双段窄梯 4/8/12/16 cm 完赛 16/15/9/3 次。该权重用于 12-12 的单阶诊断|
|L5 两次中断|改多速度参考，调整历史、估计目标和阈值|一次系统内存压力终止，目录标 361。另一次碰撞与 AMP 排查中止，目录标 1054、末日志约 1058。复盘要取最后完整断点|
|L6|改程序化全向参考和碰撞相关奖励|约 1945 轮停止。对角步态回来，但约 7.8 Hz 高频抖动、抬足低。随后加摆动净空和动作平顺约束|
|L7b、L8|控制高频动作、调整净空，比较 wmp30|L7b 平地主频约 3.41 Hz。@1000 上楼均级分别 1.3051、1.3116，都没过 1.60，转多方向试验|

**历史更正**　提交 `b8fb150` 标题含 0.70。逐份核对可用末次权重后，L1 至 L4_v2 实际为 **5 帧、GRSN 阈值 1.0、目标 obs**。L5 起至 L6、L7b、L8 和 D2、D3、D6 为 **6 帧、0.70、目标 himloco**。12 月双机 A1 五组是独立新训。只写“A1 第 5000 轮”会选错权重。

[L4_v2 实参](../../runs/_archive/legacy_20261213/s-him-long/L4_v2_shim_nlif_rough_joint24_4096/validation.json) · [旧面板](../../runs/_archive/legacy_20261213/s-him-long/L4_v2_shim_nlif_rough_joint24_4096/panel_5000.json) · [L 系列设计](../_archive/S-HIM-early/S-HIM单阶段越障实验方案.md)

### 3.3　D 系列与同场复核

- D2 用前视净空，D3 放松垂直运动惩罚并调滞空，@1000 上楼均级分别为 1.1400、1.2327。D6 联合改楼梯 AMP、关节跟踪误差、层内反馈、慢指令和前视净空，@1000 达 2.0325，@2000 为 2.7022，未到 3.0。D1 仅找到 19 轮记录，D4、D5 在本批归档未找到实训证据。[调度日志](../../runs/_archive/legacy_20261213/s-him-long/six-directions-local/supervisor.log)
- 11-30 后期从 `l1_lookahead` 转向 `l1_dual`，把过高净空目标改成基础值 8 cm 与前方高差加 3 cm 取较大值，封顶 20 cm。旧任务名称可能沿用，回放要查当时奖励实现和实参。
- [同场十级梯复测](../_archive/S-HIM-stairs/stairs-2000-matched.md)中，按 ANN、L4、D6 顺序，名义 @2000 的 8 cm 完赛为 **9、0、14**，12 cm 为 **0、0、3**，16 cm 都为 0，分母各 16。上游 ANN 的存档索引可能多一次更新。三组训练配方不同，无法从此表断言某种神经元更好。[144 回合原始数据](../../runs/_archive/legacy_20261213/s-him-long/stairs-2000-matched/results.json)
- [固定历史探针](../_archive/S-HIM-stairs/estimator-comparison-2000.md)中，混合轨迹上识别“前足已承重、后足待跨阶”的 AP 从当前观测 0.412，到加 ANN/L4/D6 的 z 后分别为 0.437/0.502/0.530。轨迹源为 ANN4900、L4_5000、D6_2000，按起点五折。单看 D6 轨迹结论又不同。探针衡量能否读出信息，动作方向还需闭环验证。
- [动作拟合](../_archive/S-HIM-stairs/cpu-check.md)固定 D6 估计器、采用 128/64 隐层拟合目标动作，触阶附近 ELU、NLIF、二值读出 RMSE 为 0.280、0.314、0.964。24 次首次碰阶中只有 1 次速度低于 0.15 m/s。后续分开“接触”和“受阻”，避免把正常落脚计作需要修正的碰撞。[逐足扰动检查](../_archive/S-HIM-stairs/disturbance-check.md)

<a id="b0"></a>

## 4　Go2 E00 与几何排查

### 4.1　B0 与 R 系列

共 9 条训练线、17,000 有效轮次、576 个开发回合。单训练种子，同一权重每档 16 个起点。九组平地全通过，8 cm 和 12 cm 十级直梯全部 0/16。下表选用复算后的完整上楼列。

|组别|主要改动|末轮|上楼均级|4 cm 完赛/16|
|---|---|---:|---:|---:|
|B0 ANN|Go2 HIMLoco|2000|1.9642|7|
|B0 S-HIM|历史脉冲对照|2000|1.6225|7|
|R2|历史 6 帧延至 8 帧|1000|1.3238|2|
|R4|关闭 Actor 层内反馈|2000|1.5183|13|
|R8|R4 再加 12 维关节跟踪误差|2000|1.5728|16|
|R9|R8 净空目标 8→9 cm，权重 −1→−1.5|2000|1.7128|3|
|R3 S-HIM|关闭反馈，上楼环境占 40%|2000|1.7157|5|
|R3 ANN|上楼环境占 40%|2000|2.3575|15|
|R5|关闭反馈，换 atan 替代梯度|2000|1.7453|1|

1. R2 低于同期 B0 的 1.3881，按规则早停，R6 跳过，R7 未启动。R4 拼接续训段，恢复时未保存完整随机状态。R9 首次 @1000 因监督器写事件时重复传入 `event` 报错，训练子进程被终止。取修复后从零重跑的结果。今后检查监督器写事件、跨门槛和异常退出路径。不要将中断段重复累计。
2. 原 R3 监督脚本沿用 30% 的第 6～11 列，实际需用第 6～13 列，均从 0 编号。原报 S-HIM 1.7095、ANN 2.3507。更正后差距约为 0.642 级。以后直接从环境分配取列和分母。
3. R5 的课程成绩在脉冲组最高，4 cm 却有 15 次侧出。R9 奖励扣分加重，4 cm 完赛反而由 16 降至 3。R8 在 8 cm 有 4 次四足几何越沿，仍没有完赛。净空奖励乘水平足速，卡住后惩罚可能反而减弱。检查航向、反复撞沿、实际承重和后足跟进。
4. B0 ANN 用固定学习率，S-HIM 自适应。D6 切到 B0 同时变了机体、参考动作、输入、速度课程与奖励。旧配方比较不能解释神经元的独立贡献。旧 B0 的 11 段是程序化平地动作，R3 S-HIM、R5、R9 等缺少可确认清单的分支继续标为池未知。

[首轮计划](go2/03_baselines/S-HIM-B0首轮中长训计划_2026-11-30.md) · [完整列与固定阶复算](go2/02_ann_alignment/S-HIM-Go2-ANN/method-design.md) · [E00 权重](go2/03_baselines/e00_b0.md) · [回放证据](../../artifacts/go2-ann-alignment/) · [历史池登记](../amp/history.csv)

### 4.2　12 月 12 日复测带来的三条修正

|原来的疑问|固定条件后看到的现象|今后如何测|
|---|---|---|
|能跨高阶为什么走不完|旧 A1 L4_v2 在 16 cm 单阶 16/16，十级梯 0/16。12/14/16 cm 十级梯为 16/6/0。16 cm 有 11/16 回合出现同足同阶至少 5 次撞击|分开单阶、连续换步、同足重撞、重新承重和完赛|
|训练地形有楼梯，为何固定直角梯差|训练网格间距 0.1 m，坡度阈值 0.75，约 7.5 cm 附近会改变沿口几何。8.5 cm 高度下把直沿改成水平延伸 10 cm 的斜沿，R3 ANN、R3 S-HIM、R8 由 0 次通过变为 16、12、16 次|留存实际网格和截面，直沿、斜沿配对。报告时分开几何、引擎和初始位姿|
|脉冲是否能兼顾速度和能耗|当时 A1 的 ANN/S-HIM 在 0.6 m/s 的速度 RMSE 为 0.0457/0.0488，在 1.0 m/s 为 0.0515/0.1148。前一档仿射运算能耗估算为 1113.7/234.5 nJ|约 79% 降幅限 45 nm 运算代理。再测实机延迟、功耗、单位距离和每次成功所需能量，失败也要计成本|

[阶高与几何](../../artifacts/shim-reflex-1212/scores.csv) · [分阶进度](../../artifacts/shim-reflex-1212/riser_progress.csv) · [网格](../../artifacts/shim-reflex-1212/mesh_probe.json) · [速度与能耗](../../artifacts/shim-reflex-1212/speed_energy.csv)

