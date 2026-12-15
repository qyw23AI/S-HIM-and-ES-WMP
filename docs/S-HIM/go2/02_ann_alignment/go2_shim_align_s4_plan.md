# Go2 S-HIM 对齐 S4-ANN 递进消融计划（`shim_align_s4_v1`）

> **状态**：三仓验收与三组预检已通过。H1/H3 在 `ncrc4090` GPU 1，H2 在本机 RTX 5060 Ti。每 30 分钟更新 [总控进度](../../../PROGRESS.md)，每 500 轮回传并验收。
> **归属目录**：`runs/s_him/go2/02_ann_alignment/shim_align_s4_v1/<run_id>/`
> **前置事实**：
> - `upstream_stair_ablation_v1 @2000` 已锁定 **S4-ANN** 为 Go2 终版冠军奖励（步态优雅，`0.8 m/s` 低速稳上 8.5 cm 直角梯）；
> - 昨晚 `s4_shim_local` 在 `@2593` 仍卡死第一级，根因已由 `config_resolved.json` 与 `metrics.jsonl` 实锤：
>   1. 未对齐 S4-ANN 的原版 PPO 探索/KL（沿用 `entropy=0.002`、`desired_kl=0.07`、`max_action_std=0.55`、`log_std_lr_scale=0.05`，导致 `action_std` 塌缩至 `0.267`、`clip_fraction=54.9%`）；
>   2. 漏传 A6 核心估计器参数 `--swap-temperature 3.0 --swap-reduction mean`（导致 `velocity_loss=0.1158`、`tracking_rmse=0.477 m/s`、`command_range_x` 卡死在 `[-1.0, 1.0]`）；
>   3. 待排查容量差距（S-HIM 默认 `actor_widths=[256, 128]`、`estimator_width=64` vs ANN `[512, 256, 128]`）。

---

## 一、Phase 0：最小 CLI 透传补齐与三仓验收

1. **检查并补齐 `scripts/train_shim.py`（及 `scripts/bench_blind.py` 若需透传）的 3 个受管 CLI 覆盖参数**，并完整写入 `manifest.json` 与 `config_resolved.json`：
   - `--log-std-lr-scale`（`float`，用于 H1/H2/H3 显式对齐为 `1.0`）；
   - `--actor-widths`（如 `512,256` 或多值 `int`，用于 H3 扩容至 `[512, 256]`）；
   - `--estimator-width`（`int`，用于 H3 扩容至 `128`）。
2. **三仓同步与验收（必须全绿后才可上卡）**：
   ```bash
   python3 scripts/sync_repos.py push all
   python3 scripts/sync_repos.py status
   python3 scripts/sync_repos.py audit --allow-dirty
   PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/
   (cd repos/S-HIM && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/)
   (cd repos/ES-WMP && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/wmp_lab/bin/python -m pytest -q tests/)
   ```

---

## 二、Phase 1：H1 / H2 / H3 全量显式参数矩阵（从零 3000 轮）

- **严禁触碰**：`ncrc3090ti`（S0/S2）与 `ncrc3090`（S3/S4）上仍在收尾的 ANN 训练。
- **共同锁死参数（H1 / H2 / H3 三组逐项完全一致，全部显式传入 CLI）**：
  - 基础：`--robot go2 --category ann_alignment --topic shim_align_s4_v1 --method shim --task-variant upstream_diag --stage 4 --num-envs 4096 --steps 100 --seed 42 --iterations 3000 --checkpoint-interval 500`
  - S4 冠军奖励：`--diagonal-trot 0.2 --stumble -0.5 --terrain-adaptive-lin-vel-z`
  - AMP：`--amp on --amp-motion-set go2_supermimic_v1 --amp-reward-coef 0.75`
  - 共同 PPO：`--learning-rate 1e-3 --max-lr 1e-3 --lr-schedule adaptive --desired-kl 0.01 --lr-min 1e-4 --entropy-coef 0.01 --max-grad-norm 1.0 --no-max-action-std --log-std-lr-scale 1.0`
  - 12 月 15 日核准差异：S-HIM 以 `max_lr=1e-3` 作为稳定上限，保留 `separate_grad_clip=True`、`actor_weight_decay=1e-4`。S4-ANN 的实际值分别为 `1e-2`、`False`、`0`，三项差异写入每组清单。
  - 固定脉冲机制：`--actor-intra-feedback --ppo-rollout-features`（`ticks=8, nlif, rect, grsn_threshold=0.70, care`）

| 编号 | 节点与卡位 | 唯一差异参数（相对 H1/H2） | 完整差异 CLI 标志 | 回答的核心问题 |
| :--- | :--- | :--- | :--- | :--- |
| **H1** | `ncrc4090` GPU 1（槽 1） | 仅修 PPO（估计器沿用昨晚 `tau=0.1, sum`） | `--aux-epochs 5 --aux-learning-rate 5e-4 --aux-max-grad-norm 1.0 --swap-temperature 0.1 --swap-reduction sum --actor-widths 256,128 --estimator-width 64` | 仅修复 PPO 探索塌缩与 KL 裁剪，能否打破第一级台阶？ |
| **H2** | **本机 `5060 Ti` GPU 0**（全集群最快单核） | H1 + **补齐完整 A6 估计器损失**（主候选） | `--aux-epochs 5 --aux-learning-rate 5e-4 --aux-max-grad-norm 1.0 --swap-temperature 3.0 --swap-reduction mean --actor-widths 256,128 --estimator-width 64` | PPO 与 A6 估计器双修后，轻量 S-HIM（64×2 / 256-128）能否直接对齐 S4-ANN 稳上 8.5 cm？ |
| **H3** | `ncrc4090` GPU 1（槽 2，**等 H1 稳住 30s 后起**） | H2 + **脉冲网络扩容** | `--aux-epochs 5 --aux-learning-rate 5e-4 --aux-max-grad-norm 1.0 --swap-temperature 3.0 --swap-reduction mean --actor-widths 512,256 --estimator-width 128` | 若 H2 仍略逊于 S4-ANN，扩容能否抹平剩余差距（同时产出精度—能耗 Pareto 点）？ |

> **启动前硬核对（必须执行）**：三组均先执行 `--dry-run`，逐字段核对生成的 `config_resolved.json`：
> 1. H1/H2/H3 的奖励项（`diagonal_trot=0.2`、`stumble=-0.5`、`terrain_adaptive_lin_vel_z=True`、`amp_reward_coef=0.75`）与 S4-ANN **100% 一致**；
> 2. 核对已核准的三项 PPO 差异。其余列出的 PPO 参数与 S4-ANN 一致，并逐项核对裁剪比、折扣系数、GAE、值损失及更新批次设置；
> 3. 确认 H1(`tau=0.1, sum`)、H2(`tau=3.0, mean, 256/128, 64`)、H3(`tau=3.0, mean, 512/256, 128`) 之间仅存在设计中的唯一变量差异。

---

## 三、Phase 2：每 30 分钟监督与每 500 轮原生验收

1. **30 分钟巡检**：重点盯 4 个健康指标（与昨晚失败的 `s4_shim_local` 对比）：
   - `action_std` 是否维持健康探索（不再塌缩到 `0.26`）；
   - `clip_fraction` 是否从 `55%` 明显回落、`ppo_kl_mean` 是否贴近 `0.01`；
   - `velocity_loss` 是否明显低于昨晚的 `0.116`、`command_range_x` 是否顺利解锁突破 `[-1.0, 1.0]`；
   - `terrain_level` 与 `mean_reward` 是否持续上升且无 `NaN/Inf`。
2. **里程碑原生验收**：在 **`@500 / @1000 / @1500 / @2000 / @2500 / @3000`** 原位回传并校验，执行原生 Isaac Lab 评测。三档平地为 `0.3 / 0.6 / 0.8 m/s`，沿用原生协议以 `0.6 m/s` 测两档 6.5 cm / 8.5 cm 直角十级梯，每档 16 个配对起点。加入理论突触能耗 `nJ/dec`，使用本机已有 S4-ANN @2000 作固定参照。结果归档至 `runs/s_him/go2/05_eval_diagnostics/shim_align_s4_v1/`，产出 `summary.md` 与 `gait_gate.json`。
