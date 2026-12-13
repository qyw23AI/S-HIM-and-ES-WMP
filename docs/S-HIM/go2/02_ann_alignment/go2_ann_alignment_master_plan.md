# Go2 正式基线建立与 S-HIM 对齐 ANN 完整实验方案（已锁定 · Codex 执行与监督总案）

> **状态**：✅ **已于 2026-12-14 拍板定稿，交由 Codex 执行 Phase 0 补丁、双机 6 卡长训与自动监督**
>
> **全局入口**：[docs/PROGRESS.md](../../../PROGRESS.md) · [S-HIM 活跃推进手册](../../progress.md) · [前期 A0~A9 细则](ann-alignment-review-20261213/A0-A9-review.md) · [AGENTS.md 第 6 节铁律](../../../../AGENTS.md)

---

## 一、已拍板锁定的 3 项核心决策

1. **Wave 1 唯一 AMP 参考池**：全部开 AMP 组统一显式锁定新采集定版的 **`go2_supermimic_v1`**（11 段动力学闭环筛选：平地 6 + 上楼 6/10/14 cm + 下楼 6/10 cm，70/20/10 权重，AMP 系数 `0.75`）。
2. **Wave 1 6 卡组合**：锁定 **`R_amp` + `R_noamp` + `A0_base` + `A6_tau3_mean` + `A4_6_fivepass` + `A9_full_align`**（4×RTX 3090 跑 `R_amp`/`R_noamp`/`A0`/`A6`，2×RTX 3090 Ti 跑 5 遍最重的 `A4_6`/`A9`）。
3. **Phase 0 代码补丁与全程监督归属**：由 **Codex 统一完成** `--aux-max-grad-norm` 补丁（含双仓同步与三仓单测验绿）、双机部署冒烟、Wave 1 6 卡并行执行、节点体检与阶段回放验收。

---

## 二、唯一锁定的共同实验契约（Freeze Before Launch）

以下条件在 Wave 1 与 Wave 2 所有 Go2 B0 实验间**严格锁死**，严禁任意一组私自变动：

| 维度 | 锁定设置 | 核验方式 |
|---|---|---|
| **机器人与物理** | Unitree Go2（`KP/KD=40/1.0`、`hip_reduction=1.0`、`action_scale=0.25`、`50 Hz`、出生高 `0.42 m`、自碰撞关） | `manifest.json` 的 `asset_sha256` 与 12 关节顺序 |
| **任务与终止** | `s_him_go2_b0_reflex_climb` / `himloco_go2_b0_reflex_climb`；`base` 接触合力 `>1 N` + 超时 + **`>70°` 倾角持续 `0.5 s`（25 步）** | `config_resolved.json` (`stage=runtime`) |
| **观测与网络边界** | 部署端严格 **45 维本体 × 6 帧**（无真线速度、无高程）；特权 Critic 保留 187 点高程；S-HIM 全部显式 **`--no-actor-intra-feedback`** | `config_resolved.json` 与导出推理测试 |
| **训练预算与优化** | 从零开始（不加载权重/教师/优化器）；`4096 envs × 100 steps × 5000 iters`（20.48 亿交互）；每 `250` 轮存档；PPO 统一 **`--lr-schedule fixed --learning-rate 8e-4`** | `validation.json` 与逐轮 `metrics.jsonl` |
| **AMP 参考池** | 开 AMP 组统一显式 `--amp on --amp-motion-set go2_supermimic_v1`（AMP 系数 `0.75`） | 五组开 AMP 实跑 `amp_manifest.json` 哈希与抽样权重完全一致 |
| **S-HIM 训练后端** | 全部 S-HIM 组统一后端开关（开启已验零误差的 `--snn-fusion both --snn-temporal --snn-cuda-graphs --snn-defer-sync`，若后续跑 `A5` 重算特征则按规则关闭图捕获） | `command.txt` 与前 5 轮数值稳定性 |
| **目录与命名** | 本机与两台服务器完全同构：`runs/s_him/go2/<category>/<topic>/<run_id>/`，强制经 [train_shim.py](../../../../scripts/train_shim.py) 启动并填写 `--purpose` | `python3 scripts/index_runs.py --check` |

---

## 三、Phase 0：Codex 开跑前必须先完成的工程前置

1. **补齐 `--aux-max-grad-norm` 与估计器梯度诊断日志（精确代码规格）**
   - **`scripts/bench_blind.py`**：新增 `--aux-max-grad-norm`（`type=float, default=None`，要求 `> 0`，绝不改动控制 PPO 的 `--max-grad-norm`）。
   - **`scripts/train_shim.py`**：将 `"aux-max-grad-norm"` 加入 `floats` 透传列表，确保受管入口透传并写入 `config_resolved.json`。
   - **`graduation/experiments/blind.py`**：
     - `resolve_shim_budget`（约 L28–L45）：解析 `args.aux_max_grad_norm = saved.get("aux_max_grad_norm", 1.0) if raw is None else raw`（历史无记录默认 `1.0`，显式传参优先生效）；
     - 断点保存（约 L494）：将 `"aux_max_grad_norm"` 写入 `state["aux_budget"]` 与 `aux_samples/aux_epochs/aux_accumulation` 一同持久化，防止续训丢失；
     - `update_shim_estimator`（约 L47–L105，调用点约 L764）：新增参数 `max_grad_norm=1.0`，将第 90 行硬编码 `1.0` 替换为 `grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True))`，并在返回 `metrics` 中新增 `aux_max_grad_norm`、`aux_grad_norm_mean`、`aux_grad_norm_max`、`aux_clip_fraction`（触发裁剪步占比）。
   - **注意事项**：
     - 保持总仓双层注释标准（英文契约 + `--- [教学导读] ---` 中文）与独立仓零泄露；
     - 仅修改 S-HIM 估计器裁剪上限与诊断，**不动** PPO 裁剪、网络结构、SwAV 公式或已有历史默认值。
   - **验收**：① 新增 CPU 单测验证 `max_grad_norm=1.0` vs `10.0` 裁剪行为、诊断字段与 PPO 裁剪解耦，以及 `train_shim.py --dry-run` 透传；② 用同一输入、目标特征与原型方向核对 `A6 (τ=3.0, mean)` 与上游 `HIMEstimator` 的速度损失、交换损失及分数梯度一致；③ 执行 `python3 scripts/sync_repos.py push all`、`python3 scripts/sync_repos.py audit` 与三仓 pytest 全绿。
2. **双机规范部署同步**
   - 将通过验收的总仓同一 commit 同步部署到 `ncrc3090` 与 `ncrc3090ti` 的规范部署目录（禁用旧 `exp-go2-d8d2b2a` 误导名），检查两机 GPU UUID、显存、磁盘剩余与 `himloco` 环境。
3. **预检与 2 轮冒烟**
   - 对下方 Wave 1 全部 6 条命令先跑 `--dry-run`；
   - 在服务器上对 `R_amp`、`A0_base`、`A6_tau3_mean`、`A9_full_align` 各跑 `64 envs × 32 steps × 2 iters` 冒烟（落入 `06_infra_smoke/wave1_preflight/`），验证 `config_resolved.json (stage=runtime)`、`amp_manifest.json`、样本访问数、`aux_grad_norm`、`prototype_entropy` 与零 NaN/Inf。

---

## 四、三波次 6 卡完整实验矩阵

### Wave 1：首波 6 卡并行（5000 轮 · Seed 1 · 已锁定）

| 机器与卡位 | 标签 (`--tag`) | 归属路径 (`runs/s_him/go2/...`) | 方法 & AMP | SwAV (`τ`, 归约) | 估计器预算 | `aux_lr` / `aux_clip` | 预计耗时 | 回答的科学问题 |
|---|---|---|---|---|---|---|---:|---|
| **`ncrc3090` GPU 0** | `R_amp` | `03_baselines/reflex_climb_5k/` | `ann`, `amp-smv1` | `3.0, mean` | `5 遍, 20 步` | `8e-4` / `10.0` | ~12 h | 有 AMP 主基线天花板 |
| **`ncrc3090` GPU 1** | `R_noamp` | `03_baselines/reflex_climb_5k/` | `ann`, `noamp` | `3.0, mean` | `5 遍, 20 步` | `8e-4` / `10.0` | ~12 h | 无 AMP 主基线（与 `R_amp` 测 `go2_supermimic_v1` 净增益） |
| **`ncrc3090` GPU 2** | `A0_base` | `02_ann_alignment/loss_budget_A0_A9/` | `shim`, `amp-smv1` | `0.1, sum` | `1 遍, 4 步` | `3e-4` / `1.0` | ~17 h | 对齐前 S-HIM 基准起点 |
| **`ncrc3090` GPU 3** | `A6_tau3_mean` | `02_ann_alignment/loss_budget_A0_A9/` | `shim`, `amp-smv1` | **`3.0, mean`** | `1 遍, 4 步` | `3e-4` / `1.0` | ~17 h | **因子 ①**：`A6 − A0` 测修正 1146× 交换损失尺度收益 |
| **`ncrc3090ti` GPU 0** | `A4_6_fivepass` | `02_ann_alignment/loss_budget_A0_A9/` | `shim`, `amp-smv1` | **`3.0, mean`** | **`5 遍, 20 步`** | `3e-4` / `1.0` | ~20 h | **因子 ②**：`A4_6 − A6` 测纯 5 遍数据收益 & 防漂移保底 |
| **`ncrc3090ti` GPU 1** | `A9_full_align` | `02_ann_alignment/loss_budget_A0_A9/` | `shim`, `amp-smv1` | **`3.0, mean`** | **`5 遍, 20 步`** | **`8e-4` / `10.0`** | ~20 h | **因子 ③**：`A9 − A4_6` 测步长+裁剪全拉平后距 `R_amp` 真差距 |

#### Wave 1 标准受管命令模板（Phase 0 补完 `--aux-max-grad-norm` 后使用，每卡单独绑定 `CUDA_VISIBLE_DEVICES` 并在进程内用 `--device cuda:0`）

```bash
# 1. ncrc3090 GPU 0: R_amp (HIMLoco ANN + go2_supermimic_v1)
python scripts/train_shim.py --robot go2 --category baselines --topic reflex_climb_5k \
  --tag R_amp --purpose "Go2 5000-iter ANN ceiling baseline with go2_supermimic_v1 AMP" \
  --method ann --amp on --amp-motion-set go2_supermimic_v1 --seed 1 --iterations 5000 \
  --checkpoint-interval 250 --lr-schedule fixed --learning-rate 8e-4 --device cuda:0

# 2. ncrc3090 GPU 1: R_noamp (HIMLoco ANN without AMP)
python scripts/train_shim.py --robot go2 --category baselines --topic reflex_climb_5k \
  --tag R_noamp --purpose "Go2 5000-iter ANN no-AMP baseline to isolate go2_supermimic_v1 gain" \
  --method ann --amp off --seed 1 --iterations 5000 \
  --checkpoint-interval 250 --lr-schedule fixed --learning-rate 8e-4 --device cuda:0

# 3. ncrc3090 GPU 2: A0_base (S-HIM pre-alignment baseline)
python scripts/train_shim.py --robot go2 --category ann_alignment --topic loss_budget_A0_A9 \
  --tag A0_base --purpose "Go2 S-HIM pre-alignment baseline (tau=0.1, sum, Full4, lr=3e-4, clip=1.0)" \
  --method shim --amp on --amp-motion-set go2_supermimic_v1 --seed 1 --iterations 5000 \
  --checkpoint-interval 250 --lr-schedule fixed --learning-rate 8e-4 --no-actor-intra-feedback \
  --swap-temperature 0.1 --swap-reduction sum --aux-samples 0 --aux-epochs 1 --aux-accumulation 50 \
  --aux-learning-rate 3e-4 --aux-max-grad-norm 1.0 \
  --snn-fusion both --snn-temporal --snn-cuda-graphs --snn-defer-sync --device cuda:0

# 4. ncrc3090 GPU 3: A6_tau3_mean (Loss-aligned S-HIM)
python scripts/train_shim.py --robot go2 --category ann_alignment --topic loss_budget_A0_A9 \
  --tag A6_tau3_mean --purpose "Isolate SwAV loss scale fix (tau=3.0, mean) at Full4 budget" \
  --change "swap_temperature: 0.1->3.0, swap_reduction: sum->mean vs A0" \
  --method shim --amp on --amp-motion-set go2_supermimic_v1 --seed 1 --iterations 5000 \
  --checkpoint-interval 250 --lr-schedule fixed --learning-rate 8e-4 --no-actor-intra-feedback \
  --swap-temperature 3.0 --swap-reduction mean --aux-samples 0 --aux-epochs 1 --aux-accumulation 50 \
  --aux-learning-rate 3e-4 --aux-max-grad-norm 1.0 \
  --snn-fusion both --snn-temporal --snn-cuda-graphs --snn-defer-sync --device cuda:0

# 5. ncrc3090ti GPU 0: A4_6_fivepass (5-pass bridge & drift guard)
python scripts/train_shim.py --robot go2 --category ann_alignment --topic loss_budget_A0_A9 \
  --tag A4_6_fivepass --purpose "Isolate 5-pass 20-step estimator budget at conservative aux_lr=3e-4 clip=1.0" \
  --change "aux_epochs: 1->5 (20 steps/iter) vs A6" \
  --method shim --amp on --amp-motion-set go2_supermimic_v1 --seed 1 --iterations 5000 \
  --checkpoint-interval 250 --lr-schedule fixed --learning-rate 8e-4 --no-actor-intra-feedback \
  --swap-temperature 3.0 --swap-reduction mean --aux-samples 0 --aux-epochs 5 --aux-accumulation 50 \
  --aux-learning-rate 3e-4 --aux-max-grad-norm 1.0 \
  --snn-fusion both --snn-temporal --snn-cuda-graphs --snn-defer-sync --device cuda:0

# 6. ncrc3090ti GPU 1: A9_full_align (Full ANN estimator alignment)
python scripts/train_shim.py --robot go2 --category ann_alignment --topic loss_budget_A0_A9 \
  --tag A9_full_align --purpose "Full ANN estimator alignment (tau=3.0, mean, 5 passes, aux_lr=8e-4, clip=10.0)" \
  --change "aux_lr: 3e-4->8e-4, aux_max_grad_norm: 1.0->10.0 vs A4_6" \
  --method shim --amp on --amp-motion-set go2_supermimic_v1 --seed 1 --iterations 5000 \
  --checkpoint-interval 250 --lr-schedule fixed --learning-rate 8e-4 --no-actor-intra-feedback \
  --swap-temperature 3.0 --swap-reduction mean --aux-samples 0 --aux-epochs 5 --aux-accumulation 50 \
  --aux-learning-rate 8e-4 --aux-max-grad-norm 10.0 \
  --snn-fusion both --snn-temporal --snn-cuda-graphs --snn-defer-sync --device cuda:0
```

### Wave 2：滚动补位 6 卡（固定主表基线 4 卡 + 经审批动态分支 2 卡）

- **固定主表补位 4 卡**（落入 `03_baselines/reflex_climb_5k/`）：
  1. `PPO-MLP (noamp)`（无历史估计下界）
  2. `Small-ANN (amp-smv1)`（~8.1 万参数同规模连续网络，剥离能耗容量争议）
  3. `S-HIM (noamp)`（采用 Wave 1 胜出最优对齐配方）
  4. `S-HIM-LIF (amp-smv1)`（`--estimator lif` + Wave 1 胜出最优对齐配方，直接验证 GRSN 门控净收益）
- **动态分支 2 卡（必须等 Wave 1 `@5000` 汇报并经用户批准后启动）**：
  - **分支 A（已逼近 `R_amp`，差距 ≤15%）**：按需补 `A7/A8` 四格或 `A5 (--no-ppo-rollout-features)`，或直接开启 **最优 S-HIM 与 `R_amp` 的 `Seed 2`**；
  - **分支 B（全对齐后仍显著落后 `R_amp`）**：2 卡跑 **2×2 交叉归因**（`MLP 估计器 + LIF/NLIF Actor` vs `GRSN 估计器 + ELU Actor`）；
  - **分支 C（连 `R_amp` 在 8.5/10 cm 直角梯都很低）**：先跑 `e05_stairs40` 与直沿/斜沿几何诊断。

### Wave 3：外部 SNN 基线、机制消融与多种子封板

- **外部 SNN 与脉冲范式基线**：按 [fullysnn-reproduction.md](../03_baselines/fullysnn-reproduction.md#L7-L16) 第 0 节补齐 **`FullySNN-RMA-Public`** 与 **`FullySNN-RMA-Paper`**（`5→4→3` 时间缩减 + 动作蒸馏式辅助头 + `--mask-lin-vel` 盲走开关 + `nJ/dec` & `mW` 双口径能耗），另补 `S-HIM-AllSpike` 与 `PPO-PopSAN`。
- **多种子封板**：最终定版 `HIMLoco ANN`、`Small-ANN`、`S-HIM` 各补齐 **Seeds `1, 2, 3`**，完成 32 留出起点 + 28/34 cm 变踏深 + Isaac Lab & MuJoCo 双引擎 + 外力推扰 + 45nm & 实测 p95 时延评测；随后切回路线二 `ES-WMP` 扩容长训。

---

## 五、Codex 自动监督与验收护栏

1. **启动后转为每 30 分钟一次巡检监督**：
   - 在全部 6 张卡完成启动并确认首轮日志正常落盘、显存稳定后，**监督节奏切换为每 30 分钟巡检一次**（不密集空轮询）；
   - 每次 30 分钟巡检核查 4 项：① 两机 6 个训练进程存活与 GPU 利用率/显存；② `metrics.jsonl` / `train.log` 轮次推进速率与无 NaN/Inf；③ 是否到达关键检查节点（`@100`、`@1000`、`@2000`、`@3000`、`@5000`）；④ 异常时立即告警并保留现场日志与末个完整断点。
2. **`@100` 强制健康体检**：核查无 NaN/Inf、`aux_sample_visits`（`409600` vs `2048000`）、`aux_optimizer_steps`（`4` vs `20`）、`aux_grad_norm` & `aux_clip_fraction`、`prototype_entropy > 3.0` 与 `amp_manifest.json` 哈希一致；若参数未生效或发散，**立即停训修因**。
3. **`@1000 / @2000 / @3000 / @5000` 同场回放**：原位回传检查点，跑 **Isaac Lab 原生固定直梯 + MuJoCo 十级直梯**（16 配对起点，0.6 m/s，踏深 31 cm，16 s；平地、6.5、8.5、10、12 cm；若全 0 保留原数并加测 4、5 cm 与斜沿）。分列第 1/5/10 级承重、完赛、超时、侧出、跌倒、400 ms 重撞率、800 ms 重承重率、平地速度 RMSE 与 45nm 能耗。
4. **严禁误杀早停**：除 NaN/崩溃/配置错误外，严禁仅凭 `@1000` 或 `@2000` 阶段落后提前终止 S-HIM 组。
5. **目录、进度与瘦身纪律（严格遵循 [AGENTS.md](../../../../AGENTS.md) 第 6 节）**：
   - 本地与远程目录完全同构，`rsync` 原位回传，严禁污染 `runs/` 根目录；
   - 每次启动、阶段出数、停训或回传后同步更新 [docs/PROGRESS.md](../../../PROGRESS.md) 与 [docs/S-HIM/progress.md](../../progress.md) 并跑通 `python3 scripts/index_runs.py --check`；
   - 定版后长期保留 `@1000/@2000/@3000/@5000`、`policy.pt` 及全部轻量日志/评测文件，清理冗余中间 `.pt` 并写入 `runs/_archive/maintenance/` 清理台账。
6. **必须请示用户的停顿红线**：① Wave 1 结束选择 Wave 2 动态分支（A/B/C）前；② 任何修改奖励、地形、终止或更换 AMP 池前；③ 连续崩溃或 OOM 需调整超参重跑前。
