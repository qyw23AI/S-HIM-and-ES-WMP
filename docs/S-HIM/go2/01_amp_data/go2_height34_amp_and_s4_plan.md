# Go2 0.34 m 原生站高 AMP 重采与 S4 基线验证计划（`go2_supermimic_v2_h34`）

> **状态**：待 Codex 执行（Phase 1：3 张空卡并行热启重采 11 段 0.34 m AMP → 入库验收与三仓同步 → Phase 2：0.34 m S4-ANN 5000 轮与 0.30 m S4 全面对比 → Phase 3：胜出后锁定新基线并切入 0.34 m S-HIM）
> **严格历史隔离铁律**：
> - 完整保留 `0.30 m` 的 `go2_supermimic_v1`、`S0–S4 @5000` 以及当前正在运行的 `H1 / H2 / H3`（本机 `5060 Ti` + `ncrc4090:1`），**绝不覆写、绝不中断**；
> - `0.34 m` AMP 独立命名入库为 **`go2_supermimic_v2_h34`**（目录 `graduation/rl/amp_motions/go2_supermimic_v2_h34/`，简称 `amp-smv2h34`），遵守 `AMP_README.md` 原子写入与索引刷新规范。

---

## 一、可用空闲卡位（实测空闲，零干扰 H1/H2/H3）

| 节点与卡位 | 当前状态 | Phase 1 用途（11 段 0.34 m AMP 热启） | Phase 2 用途（0.34 m ANN 5000 轮） |
| :--- | :---: | :--- | :--- |
| **`ncrc3090ti` GPU 0** | 空闲 (`16 MiB / 0%`) | 采集 `F01, F02, F03, F04`（4 段） | 跑 **`H34-S4`**（0.34 m S4 + `amp-smv2h34`） |
| **`ncrc3090ti` GPU 1** | 空闲 (`51 MiB / 0%`) | 采集 `F05, F06, U01, U02`（4 段） | 跑 **`H34-S0`**（0.34 m 纯上游无 AMP 对照） |
| **`ncrc3090` GPU 0** | 空闲 (`16 MiB / 0%`) | 采集 `U03, D01, D02`（3 段） | 留空 / 供 `@2000/@3000/@5000` 评测 |

---

## 二、Phase 1：0.34 m AMP 参考动作热启重采与冻结入库

- **归档目录**：`runs/s_him/go2/01_amp_data/supermimic_v2_h34/`
- **热启父权重**：`runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/` 中对应的 11 份 `best.pt`（仅将跟踪参考目标站高由 `0.30 m` 调整为 **`0.34 m`**，其余 11 段速度、阶高与采样权重 `70% / 20% / 10%` 保持与 `v1` 一致）。
- **步骤**：
  1. 在不改动现有 `0.30 m` 默认生成器的前提下，新增可配置目标站高参数（默认 `0.30`，本轮传 `0.34`）生成 11 段 `0.34 m` 运动学参考；
  2. 在 `ncrc3090ti:0`、`ncrc3090ti:1`、`ncrc3090:0` 三卡并行热启续训 11 段 SuperMimic 跟踪策略并采集闭环物理轨迹；
  3. **质量验收标准（对齐现有 `go2_supermimic_v1` 同等水平，不额外加严）**（验收报告归档至 `runs/s_him/go2/01_amp_data/supermimic_v2_h34/`）：
     - 平地 6 段 `root_z` 均值落在 **`0.330 – 0.350 m`**（目标 `0.34 m ± 1 cm`）；
     - 11 段的零跌倒、低滑步、对角相关性与上/下楼稳定闭环水平**与已冻结的 `go2_supermimic_v1` 对应片段持平即可**（允许 `U03` 14 cm 沿用 `v1` 同口径步态参考例外，不强求所有片段硬卡 `>0.90`）。
  4. 通过验收后原子写入 `graduation/rl/amp_motions/go2_supermimic_v2_h34/`，更新 `scripts/amp_catalog.py`、`scripts/amp_tasks.py`、受管入口 `scripts/train_shim.py`（新增 `--amp-motion-set go2_supermimic_v2_h34` 与 `--base-height-target` CLI 覆盖，写入 `manifest.json` 与 `config_resolved.json`），执行三仓同步、零泄露审计与全部 pytest 验收。

---

## 三、Phase 2：0.34 m S4-ANN 与 S0-ANN 验证（全量显式参数，5000 轮）

- **落盘目录**：`runs/s_him/go2/02_ann_alignment/go2_height34_confirm_v1/<run_id>/`
- **统一契约**：`--robot go2 --category ann_alignment --topic go2_height34_confirm_v1 --method ann --stage 4 --num-envs 4096 --steps 100 --seed 42 --iterations 5000 --checkpoint-interval 500 --base-height-target 0.34 --learning-rate 1e-3 --max-lr 1e-2 --lr-schedule adaptive --desired-kl 0.01 --lr-min 1e-4 --entropy-coef 0.01 --max-grad-norm 1.0 --no-max-action-std`
- **两组显式参数**：
  1. **`H34-S4`（`ncrc3090ti` GPU 0，`--tag h34_s4_full`）**：
     - `--task-variant upstream_diag --diagonal-trot 0.2 --stumble -0.5 --terrain-adaptive-lin-vel-z --amp on --amp-motion-set go2_supermimic_v2_h34 --amp-reward-coef 0.75`
     - 启动前 `--dry-run` 核对 `config_resolved.json`：除 `base_height_target=0.34` 与 `amp_motion_set=go2_supermimic_v2_h34` 外，其余所有奖励与 PPO 参数与 `0.30 m` S4 **100% 一致**。
  2. **`H34-S0`（`ncrc3090ti` GPU 1，`--tag h34_s0_upstream`）**：
     - `--task-variant upstream --amp off`
     - 验证将目标站高改回 Go2 原生 `0.34 m` 后，纯原版 HIMLoco（无 AMP）是否仍严重髋外翻。
- **监督与验收**：
  - 每 30 分钟自动巡检（精简更新 `docs/PROGRESS.md`）；
  - 在 **`@2000`**、**`@3000`**、**`@5000`** 用升级版 `--suite extended`（平地 `0.3 / 0.6 / 0.8 / 1.2 / 1.5 m/s` + 直角梯 `6.5 / 8.5 / 10 / 12 / 14 cm` 及 `0.6 / 0.8 / 1.0 m/s`）与 `0.30 m` S4 `@5000` 做同场横向对比，重点核查 **14–16 cm 卡死是否缓解** 与 **平地步态对称性**。

---

## 四、Phase 3：切换决策门槛（拍板后再切 S-HIM）

- **晋级条件**：若 `H34-S4` 在高阶直角梯（10–14+ cm）完赛率与防卡死表现上**明确优于 `0.30 m` S4**，且平地步态保持 `0%` 腾空、对角相关 `> 0.85`：
  - 正式将 **`H34-S4 (0.34 m)`** 锁定为新的 Go2 ANN + AMP 主基线（`0.30 m` S0–S4 作为论文中“从 A1 迁移站高 `0.30 m` 改进至 Go2 原生 `0.34 m`”的递进消融章节保留）；
  - 基于当前正在跑的 `H1 / H2 / H3` 筛选出的最优 S-HIM 配方，在 `0.34 m` + `go2_supermimic_v2_h34` 上正式启动 S-HIM 5000 轮对齐训练。
- **回退条件**：若 `0.34 m` 未带来明显爬楼提升或步态变差，则保留 `0.30 m` S4 为主基线，将 `0.34 m` 归档为站高敏感性消融。
