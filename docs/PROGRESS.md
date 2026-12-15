# 毕业设计全局进度总控看板（Single Source of Truth）

> **最后更新**：2026-12-14（北京时间） · **核心代码基线**：总仓 `dbddcec` + 目录/管理重构中  
> **使用规则**：接手任何开发、训练、评测或整理任务前**必先读本页**；实验启动、阶段出结果、停训、定版或方案调整后，**必须同步更新本页对应行**并执行 `python3 scripts/index_runs.py` 刷新 [runs/INDEX.md](../runs/INDEX.md)。  
> **双层分工**：本页负责**全局进度、按 `01~06` 实验分类对齐、多机调度、科学假设与论文图表就绪度**；S-HIM 深度数据与历史细节见 [S-HIM 活跃推进手册](S-HIM/progress.md) 与 [早期历史档案](S-HIM/history_archive.md)，视觉线详情见 [ES-WMP 导航](ES-WMP/README.md)。

---

## 一、当前所处节点与焦点（2026-12-14）

| 维度 | 当前事实与下一步 |
|---|---|
| **刚完成** | ① Go2 SuperMimic 11 段动力学筛选 AMP 池 **`go2_supermimic_v1`** 已定版入库（含 14 cm U03 91 帧步态参考例外）；② A1 六组 5000 轮对照全部核验闭环（含 `FullySNN RMA` 原生 Isaac Lab 与 MuJoCo 差异定位）；③ `docs/`、`runs/`（19.2 GB → 3.4 GB，释放 15.71 GB）与 `AGENTS.md` 规范体系全部落地并通过三仓验收。 |
| **当前阶段** | 12 月 14 日（北京时间），用户要求暂停 Wave 1 全部训练，转入奖励复核。11:36 核验两台服务器的六组训练进程全部退出。最后停下的 R_noamp、A4_6、A9 已回传 @3750、@1750、@1750 完整断点及逐轮日志，并完成 SHA-256 校验。旧 Wave 1 巡检保持暂停。新快筛六组已稳定迭代，30 分钟巡检已启用。 |
| **Wave 1 前置验收** | 三仓测试、严格审计、双机各六条 dry-run 和四组 2 轮冒烟均通过。总仓锁定 `d25b794`，S-HIM 独立仓为 `91fdb31`。 |

---

## 二、全项目实验分类进度总表（与 `runs/` & `docs/` 1-to-1 对齐）

状态图例：`✅ 已定版` · `🔄 进行中` · `⏳ 已规划待定` · `🚫 有前置阻塞` · `⏸️ 暂挂` · `📦 历史归档`

### 路线一：`S-HIM` 盲走越障（主平台 Go2 · 历史对照 A1）

| 机型 | 实验类别 (`01~06`) | 专题 (`topic`) | 核心实验目的 | 状态 | `runs/` 实跑目录 | `docs/` 专题页 | 关键结论 / 下一步 |
|---|---|---|---|---|---|---|---|
| **Go2** | `01_amp_data` | `supermimic_v1` | 用 TrackerLab SuperMimic 动力学闭环采集并筛选 Go2 平地 6 + 上楼 3 + 下楼 2 共 11 段 `wmp30` 参考库 | ✅ 已定版 | [20261214_final_11clips](../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/) | [验收记录](S-HIM/go2/01_amp_data/sol-amp-acceptance.md) · [选段清单](S-HIM/go2/01_amp_data/go2_supermimic_v1.json) | 11 段入库 `graduation/rl/amp_motions/go2_supermimic_v1/`（70/20/10 权重）；U03 14cm 留 91 帧例外参考 |
| **Go2** | `01_amp_data` | `pool_acceptance` | 验证新旧 AMP 池加载、续训池切换告警与 `amp_manifest.json` 审计 | ✅ 已定版 | [20261213_omni15_vs_proc11](../runs/s_him/go2/01_amp_data/pool_acceptance/20261213_omni15_vs_proc11__accept/) | [AMP 总索引](../AMP_README.md) · [验收记录](amp/acceptance.md) | 20 万对预加载分布核验通过；续训变更告警生效 |
| **Go2** | `02_ann_alignment` | `aux_budget_e01` | 从 B0 `@2000` 续训 100 轮，验证解除 2% 抽样限制（Legacy / Full4 / Full20 / FivePass） | ✅ 已归档 | [20261212_pilot_2100](../runs/s_him/go2/02_ann_alignment/aux_budget_e01/20261212_pilot_2100__shim__amp-proc11/) | [E01 记录](S-HIM/go2/02_ann_alignment/e01_aux_budget.md) · [预算分析](S-HIM/go2/02_ann_alignment/Go2估计器预算对照_2026-12-12.md) | 确认全量训练（Full4/FivePass）可行；100 轮短续不足以定最终上楼排名 |
| **Go2** | `02_ann_alignment` | `loss_budget_A0_A9` | 在 Go2 5000 轮同条件下比较损失、训练遍数和估计器优化参数 | ⏸️ 四组已停 | [四组运行](../runs/s_him/go2/02_ann_alignment/loss_budget_A0_A9/) | [6 卡执行总案](S-HIM/go2/02_ann_alignment/go2_ann_alignment_master_plan.md) | 原配方数据留作奖励复核，暂挂后续训练 |
| **Go2** | `02_ann_alignment` | `reward_screen_v2` | Go2 ANN 六组 @1000 快筛，比较摆足奖励、对角脚序与盲走上楼表现 | ✅ 已验收 | [运行目录](../runs/s_him/go2/02_ann_alignment/reward_screen_v2/) | [快筛方案](S-HIM/go2/02_ann_alignment/go2_reward_screen_v2_plan.md) | 六组 @1000 已验收。R5 平地领先，六组均未通过首阶门槛。[分析与训练曲线](S-HIM/go2/02_ann_alignment/reward_screen_v2/analysis.md) |
| **Go2** | `02_ann_alignment` | `upstream_confirm_v1` | 上游奖励底盘的直角梯终审、ANN AMP/对角项拆解和 S-HIM 首测 | C1/C2 完成，C3/C4 停训 | [四组运行](../runs/s_him/go2/02_ann_alignment/upstream_confirm_v1/) | [终审方案](S-HIM/go2/02_ann_alignment/go2_upstream_stair_confirm_plan.md) | C3 用 @2000 完成归因后让出 GPU；本机 C4 为切系统停训。分别保留至 @2000 和 @1000 |
| **Go2** | `02_ann_alignment` | `upstream_stair_ablation_v1` | 对角支持、撞阶惩罚、垂向速度地形适配与 A6 估计器 | 远端 ANN 训练中，本机 S4-SHIM 已停 | [运行目录](../runs/s_him/go2/02_ann_alignment/upstream_stair_ablation_v1/) | [六组方案](S-HIM/go2/02_ann_alignment/go2_upstream_stair_ablation_v1_plan.md) | 三节点从零 5000 轮，种子 42 |
| **Go2** | `02_ann_alignment` | `shim_align_s4_v1` | 分步对齐 S4-ANN 的 PPO、A6 估计器损失与网络容量 | 🔄 三组训练中 | [训练](../runs/s_him/go2/02_ann_alignment/shim_align_s4_v1/) · [验收](../runs/s_him/go2/05_eval_diagnostics/shim_align_s4_v1/) | [递进消融方案](S-HIM/go2/02_ann_alignment/go2_shim_align_s4_plan.md) | H1/H2/H3 从零各 3000 轮，种子 42，每 500 轮保存并评测 |
| **Go2** | `03_baselines` | `b0_legacy_2k` | 早期 Go2 B0 & R 系列 9 条线（2000 轮，纯平地旧 11 段池） | 📦 已归档 | [b0_legacy_2k](../runs/s_him/go2/03_baselines/b0_legacy_2k/) | [E00 B0](S-HIM/go2/03_baselines/e00_b0.md) · [首轮结果](S-HIM/go2/03_baselines/S-HIM-B0首轮实验结果_2026-12-03.md) | 4 cm 有分化（R8 16/16），8/12 cm 全 0；暴露直沿/斜沿几何差与 2% 抽样限制 |
| **Go2** | `03_baselines` | `reflex_climb_5k` | Go2 正式 5000 轮主基线，Wave 1 先跑 ANN ± AMP | ⏸️ 两组已停 | [ANN 双组运行](../runs/s_him/go2/03_baselines/reflex_climb_5k/) | [6 卡执行总案](S-HIM/go2/02_ann_alignment/go2_ann_alignment_master_plan.md) | 两组首轮均已落盘，R_noamp 清单为空池 |
| **Go2** | `03_baselines` | `fullysnn_rma` | 在 Go2 上复现作者公开版 + 补齐论文时间缩减/辅助头完整版，并配 `--mask-lin-vel` 严格盲走开关 | ⏸️ 边界已定，排在 ANN 对齐后 | *(待启动)* | [方案与验收](S-HIM/go2/03_baselines/fullysnn-reproduction.md) · [源码核对](S-HIM/go2/03_baselines/fullysnn-source-audit.md) | 保留 PMTG/40帧/`512-256-128`/交替更新；交付 Public + Paper 双版本与 `nJ/dec` + `mW` 双口径能耗 |
| **Go2** | `04_ablations` | `history_stairs_reflex` | 结构/地形/机制消融（H8/H12、stairs40、swing09、编码器×Actor 交叉、GRSN vs LIF vs GRU、碰阶反射） | ⏳ 排在对齐后 | *(待启动)* | [Go2 消融配置](S-HIM/go2/04_ablations/ablations.md) | 待 `02_ann_alignment` 结论明确后再按决策树启动 |
| **Go2** | `05_eval_diagnostics` | `sim2sim_energy` | 固定十级直梯/斜沿配对评测、MuJoCo sim2sim、45nm 与实测时延、推扰/噪声泛化 | 🔄 持续复用 | *(随正式权重落盘)* | [统一评测协议](S-HIM/topics/protocol.md) | 评测脚本已就绪；需在 Go2 正式 5000 轮产出后跑 3 种子 + 留出集 |
| **Go2** | `05_eval_diagnostics` | `go2_native_protocol_v2` | 原生标准五档与扩展 20 档，覆盖 1.5 m/s 平地及 14 cm 直角十级梯 | ✅ S4-ANN @2000 扩展 20 档、320 回合通过产物核验 | [汇总](../runs/s_him/go2/05_eval_diagnostics/go2_native_protocol_v2/summary.md) · [结构化验收](../runs/s_him/go2/05_eval_diagnostics/go2_native_protocol_v2/gait_gate.json) | [Go2 原生评测协议](S-HIM/topics/protocol.md#go2-原生直角梯速度与高度上限) | 空闲 A40 GPU 1。平地 1.2／1.5 档实速 1.158／1.456 m/s，12 cm @1.0 m/s 完赛 2/16，14 cm 三档均 0/16 |
| **Go2** | `06_infra_smoke` | `fusion_cudagraph` | 连续轨迹缓冲、Triton 逐点融合、时间融合与 CUDA Graph 加速等价性验证 | ✅ 已定版 | [归档证据](../runs/_archive/legacy_20261213/) | [显存](S-HIM/topics/training-cost.md) · [融合](S-HIM/topics/operator-fusion.md) · [图捕获](S-HIM/topics/cuda-graphs.md) | 显存降 36.6%（6440 MiB），更新加速 ~30.7%，258 项张量零误差 |
| **A1** | `02_ann_alignment` | `probes_20261213` | 对 A1 `@5000` 做隐变量锁定、真速度替换、立面碰撞敏感性与 SwAV 梯度比例探针 | ✅ 已定版 | [probes_20261213](../runs/s_him/a1/02_ann_alignment/probes_20261213/) | [完整诊断](S-HIM/go2/02_ann_alignment/ann-alignment-review-20261213/method-design.md) | 实锤原 S-HIM 交换/速度梯度比 1.582 vs ANN 同款 0.00138；锁定 z 使 S-HIM 8.5cm 7→0 |
| **A1** | `03_baselines` | `reflex_5k_legacy` | A1 六组 5000 轮历史对照（ANN±AMP、S-HIM±AMP、PPO-MLP、FullySNN RMA）与跨引擎复核 | 📦 历史封板 | [reflex_5k_legacy](../runs/s_him/a1/03_baselines/reflex_5k_legacy/) | [A1 主页](S-HIM/a1/README.md) · [FullySNN 原生复核](S-HIM/a1/fullysnn-native-20261214.md) | 10cm ANN+AMP 15/16 vs S-HIM+AMP 0/16；FullySNN 适配版直沿 0/16；历史 `base/trunk` 缺陷已记红线 |
| **A1** | `03_baselines` | `early_milestones_legacy` | 早期里程碑代表权重归档（`L4_v2 @5000`、`D6 @2000`、`s8 @2300`、`s9 @2700`） | 📦 历史归档 | [early_milestones_legacy](../runs/s_him/a1/03_baselines/early_milestones_legacy/) | [早期历史档案](S-HIM/history_archive.md) | 留存关键对照权重，不作 Go2 主结论依据 |

### 路线二：`ES-WMP` 事件相机脉冲世界模型 & `ES-Parkour`

| 机型 | 实验类别 (`01~06`) | 专题 (`topic`) | 核心实验目的 | 状态 | `runs/` 实跑目录 | `docs/` 专题页 | 关键结论 / 下一步 |
|---|---|---|---|---|---|---|---|
| **A1** | `03_baselines` | `short_eval_E0_E4_v3` | 事件相机 4×4 空间网格 SCNN + 双速率 GRSN + 空帧零脉冲门控 + 黑障急停记忆锁定短训对比 | ✅ 短训完成 | *(历史短训留存于 `artifacts/`)* | [ES-WMP 导航](ES-WMP/README.md) · [短训总览](ES-WMP/ES-WMP与ES-Parkour短训实验总览及扩容改进交接方案.md) | 锁定 `E1v3` 为最佳起点（兼顾跑酷通过率、Stop-and-Go 记忆锁定与突触低能耗） |
| **A1** | `04_ablations` | `capacity_expansion` | 以 `E1v3` 为起点，固定 400 轮同预算做视觉宽度/记忆维度扩容与 Stop-and-Go 帕累托表 | ⏸️ 暂挂 | *(待启动)* | [扩容交接方案](ES-WMP/ES-WMP与ES-Parkour短训实验总览及扩容改进交接方案.md) | 待路线一 Go2 主基线与 ANN 对齐稳定后恢复推进 |

---

## 三、多机算力与在途任务调度板

> **同构铁律**：所有机器统一使用 `runs/<route>/<robot>/<category>/<topic>/<run_id>/` 相对路径；开跑前先在下表登记，回传本地时按相对路径原位落盘。

| 主机 | GPU 资源 | 当前状态 | 最近已核验任务 / 备注 | 标准 `runs/` 映射 |
|---|---|---|---|---|
| **本机 (Local)** | 1 × RTX 5060 Ti | Go2 S-HIM 对齐 | GPU 0 H2 与串行原生里程碑回放；旧 S4-SHIM 已停 | `runs/s_him/go2/.../shim_align_s4_v1/` |
| **`ncrc3090`** | 4 × RTX 3090 | Go2 上游消融 | GPU 0 S3，GPU 2 S4 | `~/graduation/go2-upstream-stair-ablation-v1-869eed9/runs/s_him/go2/02_ann_alignment/upstream_stair_ablation_v1/` |
| **`ncrc3090ti`** | 2 × RTX 3090 Ti | Go2 上游消融 | GPU 0 S0，GPU 1 S2 | 同上 |
| **`ncrc4090`** | 2 × RTX 4090 48 GB | Go2 S-HIM 对齐 | GPU 1 S1 已结束，H1 与 H3 错峰并跑 | `~/graduation/go2-shim-align-s4-v1-a5e780e/runs/s_him/go2/02_ann_alignment/shim_align_s4_v1/` |

---

<!-- shim_align_s4_v1_begin -->
#### Go2 S-HIM 对齐 S4-ANN · 12-15 16:48:59（北京时间）

|组别|节点|轮次 / 3000|秒/轮|地形均级|动作标准差|Clip fraction|KL|速度损失|前进指令范围|总奖励|最近断点|状态|
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
|H1|ncrc4090 GPU 1|553|29.8|2.8242|0.4600|0.4604|0.0538|0.1507|[-1.0, 1.0]|0.0147|@500|后台训练，指标有限|
|H2|本机 RTX 5060 Ti|1001|18.9|3.1689|0.4549|0.4648|0.0538|0.0962|[-1.0, 1.0]|0.0159|@1000|后台训练，指标有限|
|H3|ncrc4090 GPU 1|550|30.4|2.9109|0.4624|0.4724|0.0536|0.0578|[-1.0, 1.0]|0.0186|@500|后台训练，指标有限|

三组共同采用 1e-3 脉冲训练学习率稳定上限，保留分组梯度裁剪与 Actor 衰减 1e-4。每 500 轮回传校验断点，三档平地与两档直角梯评测使用相同 16 个起点。
已完成 2/19 组里程碑评测，含 S4-ANN @2000 参照。[评测汇总](../runs/s_him/go2/05_eval_diagnostics/shim_align_s4_v1/summary.md)
<!-- shim_align_s4_v1_end -->

<!-- upstream_stair_ablation_v1_begin -->
#### Go2 上游楼梯消融巡检 · 12-15 15:27:43（北京时间）

|组别|节点与卡位|轮次 / 5000|PID|显存 MiB|GPU 利用率|总奖励/步|任务奖励/步|AMP/秒|地形均级|实际 LR|PPO loss|状态|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|S1|ncrc4090 GPU 1|5000|392577|—|99%|0.0243|0.0165|0.3886|5.2019|0.000337|0.0177|completed|
|S4-SHIM|本机 RTX 5060 Ti GPU 0|2630|11576|—|68%|0.0253|0.0174|0.3912|3.4331|0.0008|0.0480|按用户要求停训|
|S0|ncrc3090ti GPU 0|5000|4126064|—|0%|0.0126|—|—|6.0769|0.000256|0.0141|completed|
|S2|ncrc3090ti GPU 1|5000|4125222|—|0%|0.0230|0.0154|0.3834|5.4006|0.00015|0.0241|completed|
|S3|ncrc3090 GPU 0|5000|1600735|—|0%|0.0247|0.0169|0.3888|5.5918|0.000506|0.0154|completed|
|S4|ncrc3090 GPU 2|5000|1598661|—|100%|0.0235|0.0158|0.3839|5.5923|0.000337|0.0169|completed|

已完成 5000 轮：5/6 组。本机 S4-SHIM 已按用户要求停训。
五组 ANN 继续由远端 nohup + setsid 托管。S0/S3 已从零重试，失败记录留在远端。S0 保留上游原生学习率下限 1e-5，S1–S4 显式使用 1e-4。
本机巡检每 30 分钟刷新本表。用户切回 Linux 后统一回传 @2000、@3000、@5000，再进行原生步态和楼梯验收。
<!-- upstream_stair_ablation_v1_end -->

S0–S4 的 @3000 与 @5000 断点已原位回传并通过 SHA-256 核对。双机器人 Isaac Lab 回放默认左侧 S4 @3000、右侧 S4 @5000，支持平地及 6.5、8.5、10、12、14、16、18、20 cm 十级梯。本次从 20 cm 档启动。 [回放记录](../runs/s_him/go2/05_eval_diagnostics/upstream_stair_ablation_v1/20261215_s0_to_s4_3000_vs_5000__ann__amp-mixed__s042__isaaclab__r3/README.md)

后续 Go2 扩展验收增至 29 档，新加 16、18、20 cm 十级梯与三种速度的组合。S4-ANN @2000 已在独立 A40 按 1.0 m/s 完成三档冒烟，共 48 回合。 [冒烟报告](../runs/s_him/go2/05_eval_diagnostics/go2_native_high_risers/summary.md)

**12 月 15 日 ncrc3090 降速。** S3 和 S4 原为约 8.6 秒/轮。GPU 0 和 GPU 2 分别从 09:55 与 10:00 起加入其他计算进程，随后两卡各有两个并发进程。11:51 的最近 30 轮中位数为 98.9 秒（S3）和 96.1 秒（S4）。按进程采样显示新增任务经常用掉大部分 GPU 计算时间。CPU、内存、I/O 压力均未见明显上升。两组仍在写入训练轮次。

<!-- s4_shim_handoff_begin -->
**本机 S4-SHIM 已按用户要求停训。** 最后记录第 2630 轮，保留已实际加载核验的 @2500 及更早断点。Isaac Sim 在停止服务时以 SIGABRT 退出。[本机运行清单](../runs/s_him/go2/02_ann_alignment/upstream_stair_ablation_v1/20261215_s4_shim_local__shim__amp-smv1__s042/manifest.json)
<!-- s4_shim_handoff_end -->

**Go2 S 系列双智能体回放（12-15）。** 已关闭仅含 S4 与 S4-SHIM 的窗口。新版 Isaac Lab 窗口两侧均可独立选择 S0–S4 或 S4-SHIM，统一使用 @2000。默认左 S4、右 S4-SHIM，以 0.6 m/s 在平地起步。已实测 6.5 cm 楼梯切回平地时两台机器人仍在视野内，也可选 8.5 cm 梯，前进指令支持 0–2.0 m/s，覆盖任务配置上限。回放窗口已按用户要求关闭。[回放清单](../runs/s_him/go2/05_eval_diagnostics/upstream_stair_ablation_v1/20261215_s0_to_s4_and_shim_2000__shim__amp-mixed__s042__isaaclab__r2/manifest.json)

<!-- reward_screen_v2_status_begin -->
#### Go2 奖励快筛巡检 · 12-14 15:48（北京时间）

| 槽位 | 节点和卡位 | 轮次 | 状态 | 总奖励/步 | 任务奖励/步 | AMP 奖励/秒 | 地形均级 | 占用 MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|
| R1 | ncrc4090 GPU 1 | 1000 | 已完成 | 0.0188 | 0.0188 | 0.0000 | 3.5488 | — |
| R2 | ncrc4090 GPU 1 | 1000 | 已完成 | 0.0357 | 0.0276 | 0.4049 | 4.0457 | — |
| R3 | ncrc3090ti GPU 0 | 1000 | 已完成 | 0.0342 | 0.0262 | 0.4010 | 3.9348 | — |
| R4 | ncrc3090ti GPU 1 | 1000 | 已完成 | 0.0359 | 0.0279 | 0.4025 | 4.0964 | — |
| R5 | ncrc3090 GPU 1 | 1000 | 已完成 | 0.0283 | 0.0200 | 0.4121 | 3.7729 | — |
| R6 | 本机 GPU 0 | 1000 | 已完成 | 0.0404 | 0.0267 | 0.6834 | 3.9297 | — |

优先复测组 r5_upstream_diag、r2_b0_diag。验收详见快筛目录中的 gait_gate.json 和 summary.md。
<!-- reward_screen_v2_status_end -->

Go2 快筛本机 Isaac Lab 平地并排回放已按用户要求关闭，本次回放默认比较 R5 与 R2。

<!-- upstream_confirm_v1_begin -->
#### Go2 上游奖励终审巡检 · 12-14 22:29（北京时间）

|组别|节点与卡位|轮次|状态|总奖励/步|任务奖励/步|AMP/秒|地形均级|GPU 利用率|显存 MiB|
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
|C1|ncrc4090 GPU 1|3000|已完成|0.0276|0.0196|0.4010|4.4602|0|—|
|C2|ncrc4090 GPU 1|3000|已完成|0.0177|0.0177|0.0000|4.7434|0|—|
|C3|ncrc3090ti GPU 0|2488|已停，保留 @2000|0.0265|0.0185|0.3967|4.1260|—|—|
|C4|本机 RTX 5060 Ti|1209|已停，保留 @1000|0.0213|0.0136|0.3820|3.3796|—|—|

C3 已用 @2000 完成对角项归因，停训释放 GPU 0 给 S0。本机 C4 为切系统停训，后续由远端 S4-SHIM 推进。两组均先发送正常停止信号，Isaac Sim 停止推进后强制结束残留进程。既有断点保留，SHA-256 与停止原因已写入各自清单。
<!-- upstream_confirm_v1_end -->

**Go2 C1/C2 @3000、C3 @2000 原生验收（12-14）**。C1 的 6.5 cm 直角十级梯有 2/16 完赛、4/16 达到首阶四足承重，8.5 cm 为 0/16 完赛。C2 两档均 0/16 完赛，8.5 cm 有 2/16 达到首阶四足承重。C3 @2000 两档均 0/16 完赛，0.3 m/s 平地档 16/16 越出侧边界。C1/C2 的六段录屏均已在远端生成 100 帧。[完整量化表](../runs/s_him/go2/05_eval_diagnostics/upstream_confirm_v1/summary.md)

**Go2 C4 @1000 本机步态回放**。两个并排 Isaac Lab 环境，默认平地 0.6 m/s，左侧为本机 C4 @1000，右侧为同次训练的 C4 @500。回放窗口已按用户要求关闭，C4 训练服务仍在运行。[回放说明](../runs/s_him/go2/05_eval_diagnostics/upstream_confirm_v1_viewer/20261214_c4_gait_1000_vs_500__shim__amp-smv1__s042__isaaclab/README.md)

**Go2 本机双环境并排回放（12-14）**。Isaac Lab 图形窗口默认左 C1 @3000、右 C2 @3000，以 0.6 m/s 指令观察 6.5 cm 直角梯。双侧各可切换 C1–C4，地形可切换平地、6.5 cm 与 8.5 cm。回放窗口已按用户要求关闭，本机 C4 训练继续运行。[回放说明](../runs/s_him/go2/05_eval_diagnostics/upstream_confirm_v1_viewer/20261214_c1_c2_stair_compare__ann__amp-smv1__s042__isaaclab/README.md)

**12-14 21:40 验收恢复**。C3 @2000 权重已校验并开始原生验收，上楼梯课程均级 1.29。C1/C2 @3000 的相机清理接口错误已修正，六个未落盘的录屏场景已重新排队，已完成的四个平地场景保留。

**C1/C2 @3000 训练完成（12-14）**。两份权重已原位回传并通过 SHA-256 校验，终审在 ncrc3090ti GPU 1 启动。C1/C2 上楼梯课程均级为 1.91／2.47，分别有 306／505 个环境达到第 3 级或以上（各 1229 个）。两档直角梯通过率待终审结果。

**Go2 @2000 中期原生验收（12-14）**。C1、C2 在 6.5 cm 与 8.5 cm 直角十级梯各测试 16 个配对起点，四档组合均为 0/16 完赛、0/16 达到首阶四足稳定承重，全部超时。四组继续按计划训练。[验收归档](../runs/s_him/go2/05_eval_diagnostics/upstream_confirm_v1/summary.md)

## 四、核心科学假设验证矩阵（Hypothesis Ledger）

| 编号 | 核心科学假设 | 当前状态 | 已有关键正/反证 | 决定性下一步验证 |
|---|---|---|---|---|
| **H1** | 早期 S-HIM 落后受限于“估计器每轮仅抽 2% 样本” | ✅ 已证实（非唯一原因） | 离线三批采样 2% 仅覆盖 432/3867 次疑似受阻；Full4 解除后 A1 10cm 仍 0/16 | 已完成；新默认全面启用全量样本 |
| **H2** | SwAV 交换损失尺度（`τ=0.1, sum`）压制速度估计，叠加 5 倍遍数与裁剪差异导致连续上楼落后 ANN | 🔄 待长训实证（强离线支持） | 同权重梯度探针实测梯度比从 `1.582` 降至 `0.00138`（差 1146 倍） | Go2 `R` vs `A0` vs `A6` vs `A9`（及桥接 `A4_6`）5000 轮对照 |
| **H3** | 动力学筛选后的楼梯 AMP 库（`go2_supermimic_v1`）能显著提升 Go2 直角梯连续步态与完赛率 | 🔄 待闭环实证 | 11 段已通过 MuJoCo/PhysX 物理筛选与 20 万对抽样检验（U03 14cm 留 91 帧例外） | Go2 `ANN + AMP(smv1)` vs `ANN (no AMP)` 5000 轮直梯配对 |
| **H4** | S-HIM 的 45nm 低运算能耗优势来自脉冲稀疏动力学，而非仅靠比 ANN 小 3 倍的参数量 | ⏳ 待补充基线 | A1 0.6 m/s 下 S-HIM 理论开销降 ~79%（234.5 vs 1113.7 nJ），但权重数仅 ANN 的 1/3 | 必补同规模 `Small-ANN`（~8.1 万权重）同场对比性能、45nm 与实测延迟 |
| **H5** | 对齐训练后，GRSN 脉冲门控与泄漏动力学能减少首次撞阶后的 400 ms 同足重撞并提升连续上楼 | ⏳ 待机制消融 | A1 锁定 `z` 使 S-HIM 8.5cm 从 7→0，证明估计器通路有效；但尚未对比普通 LIF / 连续 GRU | 在对齐版站稳后对比 `GRSN` vs `普通 LIF` vs `GRU`，测重撞率与承重恢复 |
| **H6** | 训练网格 7.5 cm 斜沿与评测直角沿的几何差异显著影响跨阶迁移 | ✅ 已证实 | Go2 8.5 cm 加上 10 cm 斜沿后 R3-ANN/S-HIM/R8 从 0/16 跳至 16/12/16；A1 FullySNN 5cm 直角 16→0 | 评测协议永久分离并配对报告直角沿与斜沿 |
| **H7** | ES-WMP 空帧零脉冲门控与黑障训练能消除静止致盲遗忘并实现数量级突触能耗下降 | ✅ 短训支持（待扩容长训） | `E1v3` 短训在 Stop-and-Go 急停记忆与零事件发放率上表现最优 | 视觉线复启后做同预算扩容长训与帕累托前沿封板 |

---

## 五、毕业论文核心图/表就绪度追踪（Paper Readiness）

| 论文模块 | 交付图/表 | 当前就绪度 | 仍缺的核心实验拼图 |
|---|---|---|---|
| **第四章 · S-HIM 盲走主对比** | 表 4.1：Go2 同预算基线主表（ANN / Small-ANN / S-HIM / PPO-MLP / FullySNN，±AMP） | 🔴 0%（待启动） | Go2 5000 轮完整主基线 + 最终定版 3 种子统计 |
| **第四章 · 对齐与消融** | 表 4.2：ANN 对齐归因（A0/A6/A4_6/A9）+ 编码器/Actor/门控机制消融 | 🟡 30%（设计+探针完备） | Go2 5000 轮对齐实验与分支消融 |
| **第四章 · 跨仿真与能耗** | 图 4.3：Isaac Lab + MuJoCo 十级直梯分阶进度、400ms 重撞率、45nm & 实测时延 | 🟡 40%（A1 完整、协议完备） | Go2 定版权重 + 32 留出起点 + 变踏深（28/34 cm）+ 推扰测试 |
| **第五章 · ES-WMP 视觉跑酷** | 表 5.1 & 图 5.2：视觉跑酷主表、Stop-and-Go 急停记忆曲线、能耗-性能帕累托图 | 🟡 50%（短训链路闭环） | `E1v3` 同预算视觉扩容长训与多种子评测 |
| **开源复现与双盲交付** | `repos/S-HIM` + `repos/ES-WMP` 纯英文双仓零泄露审计与匿名包 | 🟢 90%（机制成熟） | 随最终实验代码增量同步并通过 `sync_repos.py audit` |

---

## 六、关键研究决策日志（Decision Log）

- **2026-12-14**：正式定稿 [Go2 6 卡对齐执行总案](S-HIM/go2/02_ann_alignment/go2_ann_alignment_master_plan.md)：锁定 `go2_supermimic_v1` 为 Wave 1 唯一 AMP 池，锁定 6 卡组合（`ncrc3090` 跑 `R_amp/R_noamp/A0/A6`、`ncrc3090ti` 跑 `A4_6/A9`），Phase 0 `--aux-max-grad-norm` 补丁及全程训练监督统一交由 Codex 执行。
- **2026-12-14**：锁定 `FullySNN-RMA` Go2 复现边界与优先级——当前首要聚焦 Go2 `S-HIM` 对齐 `ANN` 效果；`FullySNN-RMA` 延后至主线启动后并行开发，按「Public 公开版 + Paper 重建版（补时间缩减与辅助头）+ `--mask-lin-vel` 盲走开关 + `nJ/dec` & `mW` 双口径能耗」交付（详见 [fullysnn-reproduction.md](S-HIM/go2/03_baselines/fullysnn-reproduction.md) 第 0 节）。
- **2026-12-14**：完成全局 `docs/` 与 `runs/` 五级分层重构（本地与远程服务器同构）、历史冗余权重瘦身（19.2 GB → 3.4 GB，释放 15.71 GB，留存全部 37 份核心里程碑权重、A1 FullySNN 原生复核与 SHA-256 清理台账），将全部管理铁律固化进 [AGENTS.md](../AGENTS.md) 第 6 节。
- **2026-12-14**：核验 A1 第六组 `FullySNN RMA` 完成 5000 轮并定位 Isaac Lab vs MuJoCo 起步与直沿差异（保留为「项目适配版」，不与作者原版混谈）；Go2 下一轮对齐实验排期与 6 卡具体组合暂留待定。
- **2026-12-14**：冻结 11 段 Go2 SuperMimic 动力学筛选池 `go2_supermimic_v1`（U03 14 cm 采用 91 帧稳定步态参考例外），保留旧默认 15 段池 `go2_omni_stairs_v1` 兼容。
- **2026-12-13**：定位 A1 历史 `base/trunk` 接触漏判与 SwAV 交换损失 1146 倍梯度比差异；正式将盲走主平台切至 Go2（加 `>70°×0.5s` 倾角终止），确立“先对齐估计器训练再谈结构创新”的主线。
- **2026-12-12**：定位 S-HIM 估计器 2% 抽样缺陷并改为全量更新；完成连续轨迹缓冲、Triton 融合与 CUDA Graph 零误差验证；发现 7.5 cm 网格斜沿效应。
- **2026-11-29**：锁定路线二视觉线 `E1v3` 为最佳起点，优先集中算力攻克路线一盲走越障。
