# Go2 上游底盘爬楼打通消融计划（`upstream_stair_ablation_v1`，全远端 6 组通宵 5000 轮）

> **执行状态**：见 [总控进度](../../../PROGRESS.md)。六组训练均使用远端后台进程，切回 Linux 后统一回传 `@2000`/`@3000`/`@5000` 并进行原生验收。
> **归属目录**：`runs/s_him/go2/02_ann_alignment/upstream_stair_ablation_v1/<run_id>/`
> **前置结论**：
> - `C1 vs C3 @2000` 已证实 `diagonal_trot` 对对角同步（`0.91–0.94` vs `0.63–0.77`）与对称性（对角差 `0.06` vs `0.33`）有决定性作用，保留该项但将权重从 `0.3` 温和降至 **`0.2`**，减少对楼梯步态探索的束缚；
> - 上游 HIMLoco 原论文（ICLR 2024 Table 5 + `go1_config.py`）PPO 超参为 `lr=1e-3`、`entropy_coef=0.01`（原 Go2 配置 `0.002` 偏低 5×）、`schedule=adaptive`、`desired_kl=0.01`；
> - 本轮通过 4 组逐层叠加消融（S1–S4），在保住平地 `0%` 腾空完美步态的前提下，定位打通 6.5 cm / 8.5 cm 直角楼梯的最小必要改动。

---

## 一、阶段 0：停掉本机 C4 与 `ncrc3090ti` C3，并完成最小代码增量

1. **停掉本机 C4 与远端 C3**：优雅停止本机 `5060 Ti` 上的 C4（S-HIM）以及 `ncrc3090ti` GPU 0 上的 C3（已在 `@2000` 完成 `diagonal_trot` 归因验证），保留两者已有断点并在各自 `manifest.json` 与 `docs/PROGRESS.md` 记录停训原因。
2. **代码改动（遵守总仓双层注释规范）**：
   - 在 `graduation/sim/blind_logic.py` 支持**地形自适应 `lin_vel_z`**（默认关闭，历史任务零影响；开启时平地保持 `lin_vel_z = -2.0` 锁死零小跳，仅在楼梯/明显起伏特权地形区域放宽至 `-0.8`，严禁改变 Actor 45×6 盲走观测）；
   - 确保 ANN（`himloco`）在 `schedule="adaptive"`、`desired_kl=0.01` 时支持 `lr_min=1e-4` 兜底（防冷启动被连续 `/1.5` 砍死到 `1e-5`）；
   - 支持 `diagonal_trot = 0.2` 与 `stumble = -0.5` 的受管配置/CLI 覆盖，并写入 `manifest.json`；
   - 执行三仓同步、零泄露审计与全部单元测试并确认全绿：
     ```bash
     python3 scripts/sync_repos.py push all
     python3 scripts/sync_repos.py status
     python3 scripts/sync_repos.py audit --allow-dirty
     PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/
     (cd repos/S-HIM && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/)
     (cd repos/ES-WMP && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/wmp_lab/bin/python -m pytest -q tests/)
     ```

---

## 二、阶段 1：全远端 6 组并行矩阵（从零 5000 轮，本机零负载可安心切系统）

- **统一契约**：`robot=go2`、`stage=4`、`num_envs=4096`、`steps=100`、`seed=42`、`iterations=5000`、`checkpoint_interval=500`；所有开 AMP 组锁定 `--amp-motion-set go2_supermimic_v1`、`--amp-reward-coef 0.75`；
- **后台脱离终端铁律**：全部远端进程必须以 `nohup` / `setsid` / `systemd --user` 后台运行，确保本机重启切系统后远端训练 100% 持续推进；
- **`ncrc4090` GPU 1 双开防峰值**：S1 → 等稳 30s → S4-SHIM，合计约 16 GB / 48 GB；其余 4 组各独享 1 张已就绪远端卡，**零新服务器环境部署耗时**。

| 编号 | 节点与卡位 | 方法 | 配方变量 | 回答的核心问题 |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | `ncrc4090` GPU 1（槽 1） | ANN | `upstream_diag=0.2` + AMP `0.75` + **原版 PPO**（`lr=1e-3, entropy=0.01, adaptive KL=0.01, lr_min=1e-4`） | 降对角到 `0.2` + 恢复原版 5× 探索熵，能否直接打通楼梯？ |
| **S4-SHIM** | `ncrc4090` GPU 1（槽 2，错峰 30s） | **S-HIM** | **S4 全叠加** + A6 估计器（`aux-epochs=5, aux-lr=5e-4, aux-clip=1.0`，其余网络与 PPO 默认） | 提前拿到 S-HIM 在最强爬楼配方上的对齐曲线 |
| **S0** | **`ncrc3090ti` GPU 0（停 C3 后独享）** | ANN | **100% 纯上游 HIMLoco 原论文**（无 `diagonal_trot`、**AMP 关**、原版 PPO） | 纯原论文在 Go2 Isaac Lab 5000 轮的真实爬楼上限与主表无 AMP 基线 |
| **S2** | `ncrc3090ti` GPU 1（独享） | ANN | **S1 + 仅加 `stumble = -0.5`** | 加上撞台阶惩罚，能否打破脚尖顶死不动？ |
| **S3** | `ncrc3090` GPU 0（独享） | ANN | **S1 + 仅加地形自适应 `lin_vel_z`**（平地 `-2.0` / 楼梯 `-0.8`） | 平地锁死防小跳、仅楼梯松绑 $v_z$ 的独立收益？ |
| **S4** | `ncrc3090` GPU 2（独享） | ANN | **S1 + `stumble = -0.5` + 地形自适应 `lin_vel_z`**（全叠加） | 全叠加是否同时拿下 0% 腾空自然步态 + 高楼梯通过率？ |

---

## 三、阶段 2：每 30 分钟监督与 `@2000` / `@3000` / `@5000` 原生验收

1. 全部 6 组跑过第 3 轮且显存、损失有限后，通知可以切系统。切换前 **每 30 分钟自动巡检**（进程存活、显存/利用率、iter、总奖励/任务奖励/AMP 奖励、地形等级、实际 `lr`、NaN 检查），每次巡检同步更新 `docs/PROGRESS.md`。
2. 切回 Linux 后，统一按原位相对路径 `rsync` 回传各组的 **`@2000`**、**`@3000`** 与 **`@5000`** 权重和日志，在本机 `5060 Ti` 原生 Isaac Lab 运行同口径步态+楼梯评测（平地 `0.3 / 0.6 / 0.8 m/s` + 6.5 cm / 8.5 cm 直角十级梯），结果归档至 `runs/s_him/go2/05_eval_diagnostics/upstream_stair_ablation_v1/`（产出 `summary.md` 与 `gait_gate.json`）。
3. 更新 `docs/PROGRESS.md`、`docs/S-HIM/progress.md`，运行 `python3 scripts/index_runs.py --check` 确认 0 违规，汇报 S1–S4 对比总表与最终奖励锁定建议。
