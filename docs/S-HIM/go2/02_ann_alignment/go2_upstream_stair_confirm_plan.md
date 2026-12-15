# Go2 上游奖励底盘 3000 轮楼梯终审与 S-HIM 首测计划（`upstream_confirm_v1`）

> **状态**：待 Codex 执行（启动 C1–C4 → 每 30 分钟自动监督 → `@2000` 中期验收 → `@3000` 终审验收与录屏）
> **归属目录**：`runs/s_him/go2/02_ann_alignment/upstream_confirm_v1/<run_id>/`
> **前置结论（来自 `reward_screen_v2 @1000`）**：
> - B0 奖励底盘（R2/R3/R4/R6）全部存在四足小跳（10–23% 腾空）或低速站死（`0.000 m/s`），**正式淘汰**；
> - 上游 HIMLoco 底盘（R5 `upstream_diag` + AMP 获 **9/10**、R1 `upstream` 无 AMP 获 **7/10**）彻底根治四足小跳（`0.000%` 腾空）与低速偷懒（`0.325–0.370 m/s`）；
> - 本轮聚焦唯一待验硬指标：**2000–3000 轮能否稳定通过 6.5 cm / 8.5 cm 直角楼梯**，同时拆解 AMP 与 `diagonal_trot` 的各自贡献，并完成 S-HIM 在上游底盘下的首次 3000 轮对齐验证。

---

## 一、实验目标与边界

1. **终审锁定 Go2 标准奖励**：确认 `upstream_diag + AMP`（C1）、纯 `upstream` 无 AMP（C2）以及纯 `upstream + AMP`（C3）在 `@2000` 与 `@3000` 轮的平地步态与 6.5 / 8.5 cm 楼梯通过率。
2. **单变量拆解（C1 vs C3 vs C2）**：明确 R5 相比 R1 的挺拔站姿与高对角对称性，究竟来自 `go2_supermimic_v1` AMP、还是来自自定义 `diagonal_trot = 0.3`（若 C3 纯 `upstream + AMP` 已达标，论文奖励可进一步简化）。
3. **S-HIM 首测探路（C4）**：在保持 S-HIM 网络结构（GRSN 64×2 + CaRe-BN + LIFActor 256/128, 8 ticks, NLIF, `intra_feedback=True`）与 PPO 超参完全不变的前提下，仅带 A6 估计器修复（`--aux-epochs 5 --aux-learning-rate 5e-4 --aux-max-grad-norm 1.0`），验证 S-HIM 在上游底盘下是否同样零小跳、自然 Trot 且稳步跟进 ANN。

---

## 二、4 槽并行矩阵（基于实时空闲 GPU 分配，不碰满载的 `ncrc3090`）

- **统一契约**：`robot=go2`、`stage=4`、`num_envs=4096`、`seed=42`、`checkpoint_interval=500`。
- **AMP 池**：所有开 AMP 组显式锁定 `--amp-motion-set go2_supermimic_v1`（`amp-smv1`，`reward_coef=0.75`）。
- **本机 `5060 Ti` 保留空闲**：专门用于及时执行 `@2000` / `@3000` 原生 Isaac Lab 步态+楼梯评测与回放录屏。

| 编号 | 节点与卡位 | 方法 | 启动方式与总轮数 | 任务变体 | AMP | 额外参数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **C1** | `ncrc4090` GPU 1（槽 1） | ANN (`ann`) | 从 R5 `@1000` 权重续训 **+2000 轮**（至 `@3000`） | `upstream_diag` | `on` (`0.75`) | 无（保持默认） |
| **C2** | `ncrc4090` GPU 1（槽 2，**等 C1 稳定 30s 后启动**） | ANN (`ann`) | 从 R1 `@1000` 权重续训 **+2000 轮**（至 `@3000`） | `upstream` | `off` | 无（保持默认） |
| **C3** | `ncrc3090ti` GPU 0 | ANN (`ann`) | 从零训练 **3000 轮** | `upstream` | `on` (`0.75`) | 无（纯上游+AMP，无 `diagonal_trot`） |
| **C4** | `ncrc3090ti` GPU 1 | S-HIM (`shim`) | 从零训练 **3000 轮** | `upstream_diag` | `on` (`0.75`) | `--aux-epochs 5 --aux-learning-rate 5e-4 --aux-max-grad-norm 1.0` |

> **续训源权重确认**（启动前须核对路径与 `--dry-run`）：
> - C1 续训源：`runs/s_him/go2/02_ann_alignment/reward_screen_v2/20261214_r5_upstream_diag__ann__amp-smv1__s42/` 下的 `@1000` 权重（`model_1000.pt` 或等价最新 1000 轮权重）；
> - C2 续训源：`runs/s_him/go2/02_ann_alignment/reward_screen_v2/20261214_r1_upstream__ann__noamp__s42/` 下的 `@1000` 权重。
> - 注意：`train_shim.py` 续训时 `--iterations 2000` 为追加轮数，最终到达总计 3000 轮；若采用新建独立运行目录，务必在 `--purpose` 与 `manifest.json` 写明 `resume_from`。

---

## 三、每 30 分钟自动监督护栏

1. 全部 4 组进入稳定迭代后，每 **30 分钟**巡检一次：
   - 核对进程存活、`nvidia-smi` 显存/利用率、最新 iter、总奖励、任务净奖励、AMP 奖励、地形课程等级（`terrain_level`）、速度跟踪误差与 S-HIM 估计器 `vel_loss / swap_loss / grad_norm`；
   - 若出现 `NaN/Inf`、连续 250 轮回报雪崩或 OOM，仅停该异常组并记录日志与原因，不影响其他组；
   - 每次巡检同步刷新 `docs/PROGRESS.md`。

---

## 四、`@2000` 中期验收与 `@3000` 终审门槛

在各组到达 **`@2000`** 与 **`@3000`** 时，按原位相对路径 `rsync` 回传权重与日志，在本机原生 Isaac Lab 环境运行与 `reward_screen_v2` 完全同口径的评测（平地 `0.3 / 0.6 / 0.8 m/s` + 6.5 cm / 8.5 cm 直角十级梯），结果归档至 `runs/s_him/go2/05_eval_diagnostics/upstream_confirm_v1/`：

| 验收项 | `@2000` / `@3000` 终审门槛 |
| :--- | :---: |
| 四足同时腾空占比 `flight_frac`（0.6–0.8 m/s） | **`< 5%`** |
| 前腿同相系数 `front_leg_sync` | **`< 0.35`**（最好为负值，真反相交替） |
| 对角腿平均高度相关性 `diag_corr` | **`> 0.75`** |
| 两组对角腿相关性差值 `|corr_1 - corr_2|` | **`< 0.20`** |
| 低速防偷懒：`0.3 m/s` 实际速度 | **`> 0.24 m/s`** |
| 中速跟踪：`0.6 m/s` 实际速度 | **`0.54 – 0.66 m/s`** |
| 触地频率 / 摆动抬脚 `p95` | **`1.8 – 2.8 Hz` / `>= 6.0 cm`** |
| **6.5 cm & 8.5 cm 直角楼梯通过率** | **显著突破 0/16，稳定完赛 + 10 s 平地/爬楼回放确认** |

---

## 五、收尾交付

1. 产出 `runs/s_him/go2/05_eval_diagnostics/upstream_confirm_v1/summary.md` 与 `gait_gate.json`（含 `@2000` 与 `@3000` 纵向演进 + C1/C2/C3/C4 横向总表）；
2. 同步更新 `docs/PROGRESS.md`、`docs/S-HIM/progress.md`，运行 `python3 scripts/index_runs.py --check` 确认 0 违规；
3. 给出明确的奖励定版建议（选用 `upstream + AMP` 还是 `upstream_diag + AMP`）以及下一轮正式 5000 轮 S-HIM 对齐实验的启动建议。
