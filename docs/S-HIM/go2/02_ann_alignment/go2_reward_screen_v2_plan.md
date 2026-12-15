# Go2 奖励快筛实验计划（`reward_screen_v2`）与 Codex 交接规范

> **状态**：待 Codex 执行（代码实现 → 三仓验收 → 6 槽并行 1000 轮快筛 → 30 分钟监督 → `@1000` 原生步态与爬楼验收）
> **归属目录**：`runs/s_him/go2/02_ann_alignment/reward_screen_v2/<run_id>/`
> **前置证据**：
> - Isaac Lab `@3000` 原生步态诊断：`runs/s_him/go2/05_eval_diagnostics/ann_gait_at3000/`（`R_amp` 与 `R_noamp` 均出现 `24%–30%` 四足腾空、`0.89–0.95` 前腿同相小跳）
> - MuJoCo `A6 @2000` 诊断与 AMP 相位扰动测试：证明 `go2_supermimic_v1` 参考数据干净（对角相关 `0.97–0.99`），问题根因在 B0 奖励结构（跟踪占 75% 且无对角约束、`lin_vel_z=-0.5` 偏弱、`swing_clearance=-1.0` 诱发投机、`0.3 m/s` 低速存在原地偷懒漏洞）

---

## 一、本组训练目的

在继续推进 S-HIM 对齐 ANN 的长训之前，用 **2–3 小时**的 ANN-HIM 1000 轮快速并行筛选，彻底解决当前 Go2 B0 奖励下“速度跟踪很高（>98%）但步态是四足小跳/不对称弹跳、低速易原地不动”的根因问题；通过定量步态与爬楼硬门槛锁定一套**自然对角小跑（Trot）+ 爬楼稳健 + 低速不偷懒**的标准 Go2 奖励，作为后续正式 5000 轮 ANN 与 S-HIM 对齐实验的共同底座。

---

## 二、Phase 0：代码改动与三仓验收规范

### 2.1 新增地形自适应弱对角协调奖励（`blind_logic.py`）
- **位置**：`graduation/sim/blind_logic.py`（及对应默认配置 `graduation/legacy/s_him/common/base.py` 中 `rewards.scales.diagonal_trot = 0.0`，保证所有历史任务零影响）。
- **物理公式**（仅训练期使用足端接触与特权地形信息，**严禁改变 Actor 45×6 盲走观测**）：
  - 读取四足接触布尔量 `c_FL, c_FR, c_RL, c_RR ∈ {0, 1}`（按关节/足端名称绑定，禁止硬编码顺序错误）；
  - 构造归一化对角交替奖励（范围 `[0, 1]`）：
    - 对角一致项：`same_diag = 1.0 - 0.5 * (|c_FL - c_RR| + |c_FR - c_RL|)`（两组对角各自同步时为 1）；
    - 交替支撑项：`alt_pair = 0.5 * (|c_FL - c_FR| + |c_RL - c_RR|)`（左右交替、排除四足齐落或四足齐跳时为 1）；
    - 综合步态分：`trot_score = same_diag * alt_pair`（严格对角双足支撑时为 `1.0`，四足同时腾空或四足同时接地时为 `0.0`）。
  - **工况与地形自适应门控**：
    - **静止关闭**：仅当水平指令速度 `||v_cmd_xy|| > 0.15 m/s` 时生效，静止指令下为 `0`；
    - **楼梯/障碍自动降权**：利用训练期特权地形信息（如脚下/前方高程差 `max_step_h > 0.03 m` 或非平地列），将权重平滑降至平地的 `0.25×`（不锁死爬楼时的适应性步态）。
- **初始建议权重**：`diagonal_trot = 0.3`（相对每秒任务奖励约 10–15% 引导力，温和纠偏而不压倒跟踪与爬楼）。

### 2.2 新增 `reward_screen_v2` 受管配置与 CLI 参数
- **`graduation/legacy/s_him/go2/baselines.py`**（遵守双层注释规范：英文 Docstring + `--- [教学导读] ---` 中文导读）：
  1. `HIMLocoGo2UpstreamCfg` / `HIMLocoGo2UpstreamCfgPPO`（及对称的 `SHIMGo2Upstream*`）：恢复上游 HIMLoco 原版奖励尺度（`tracking_lin_vel=1.0`, `tracking_ang_vel=0.5`, `lin_vel_z=-2.0`, `base_height=-1.0`, `foot_clearance=-0.01`, `swing_clearance=0.0`, `dof_acc=-2.5e-7`, `joint_power=-2e-5`, `ang_vel_xy=-0.05`, `orientation=-0.2`, `action_rate=-0.01`, `smoothness=-0.01`, `stand_still=0.0`），保留 Go2 本体与干净地形/指令课程；
  2. `HIMLocoGo2B0DiagCfg` / `PPO`：B0 基础上仅加 `diagonal_trot = 0.3`；
  3. `HIMLocoGo2B0Linz15Cfg` / `PPO`：B0 基础上仅改 `lin_vel_z = -1.5`；
  4. `HIMLocoGo2B0ClearSoftCfg` / `PPO`：B0 基础上仅改 `swing_clearance = -0.5`, `swing_clearance_target = 0.06`；
  5. `HIMLocoGo2UpstreamDiagCfg` / `PPO`：上游原版奖励底盘 + `diagonal_trot = 0.3`。
- **`graduation/legacy/config.py`** 与独立仓边界文件 **`repos/S-HIM/s_him/legacy/config.py`**：对等注册上述任务名。
- **`scripts/bench_blind.py`** 与 **`scripts/train_shim.py`**：
  - 在 `TASK_VARIANTS` 中注册 `upstream`、`b0_diag`、`b0_linz15`、`b0_clear_soft`、`upstream_diag`；
  - 补充 `--amp-reward-coef` CLI 覆盖参数（写入 `manifest.json`），支持 R6 直接测试 `amp_coef = 1.25`。
- **三仓同步与验收（必须全绿后才可上卡）**：
  ```bash
  python3 scripts/sync_repos.py push all
  python3 scripts/sync_repos.py status
  python3 scripts/sync_repos.py audit --allow-dirty
  PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/
  (cd repos/S-HIM && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/)
  (cd repos/ES-WMP && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/wmp_lab/bin/python -m pytest -q tests/)
  ```

---

## 三、Phase 1：6 槽并行快筛矩阵（1000 轮，ANN-HIM）

- **统一契约**：`robot=go2`, `method=ann`, `stage=4`, `num_envs=4096`, `seed=42`, `iterations=1000`, `checkpoint_interval=500`。
- **AMP 池**：所有开 AMP 组显式锁定 `--amp-motion-set go2_supermimic_v1`。
- **不中断已有 Wave 1**：仅使用当前实测空闲 GPU 槽位。
- **远端同步**：先把验绿后的代码同步至 `ncrc4090`、`ncrc3090ti`、`ncrc3090` 的规范部署目录，启动前每组必须先执行 `--dry-run` 预检。

| 优先级 | 编号 | 节点与 GPU | 唯一变量 | AMP 设置 | 规范运行目录名（`runs/s_him/go2/02_ann_alignment/reward_screen_v2/` 下） |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **P1** | **R2** | `ncrc4090` GPU 1（槽 1） | B0 + 弱对角协调 (`0.3`) | `on` (`0.75`) | `20261214_r2_b0_diag__ann__amp-smv1__s42` |
| **P1** | **R1** | `ncrc4090` GPU 1（槽 2，**错峰 30s**） | 纯上游 HIMLoco 原版奖励 | `off` | `20261214_r1_upstream__ann__noamp__s42` |
| **P2** | **R3** | `ncrc3090ti` GPU 0 | B0 + `lin_vel_z=-1.5` | `on` (`0.75`) | `20261214_r3_b0_linz15__ann__amp-smv1__s42` |
| **P3** | **R4** | `ncrc3090ti` GPU 1 | B0 + `swing_clearance=-0.5, target=0.06` | `on` (`0.75`) | `20261214_r4_b0_clearsoft__ann__amp-smv1__s42` |
| **P1+2** | **R5** | `ncrc3090` GPU 1 | 上游原版奖励 + 弱对角协调 (`0.3`) | `on` (`0.75`) | `20261214_r5_upstream_diag__ann__amp-smv1__s42` |
| **P4** | **R6** | 本机 `5060 Ti` GPU 0 | B0 + `amp_coef=1.25` | `on` (`1.25`) | `20261214_r6_b0_amp125__ann__amp-smv1__s42` |

> **关键防 OOM 约束**：`ncrc4090` GPU 1 为 48 GB，启动 R2 后等待至少 **30 秒**（确认 R2 已进入训练循环且显存稳定在 ~8 GB）再启动 R1。

---

## 四、Phase 2：30 分钟自动监督与 `@1000` 硬门槛验收

### 4.1 30 分钟监督护栏
- 所有 6 槽拉起并确认稳定迭代后，转入**每 30 分钟自动巡检**：
  - 检查进程存活、`nvidia-smi` 显存/利用率、最新 iter、总奖励、任务净奖励、AMP 奖励、地形等级与 `NaN/Inf`；
  - 若单组出现 `NaN/Inf`、连续 200 轮回报崩溃或 OOM，立刻记录原因并停掉该组，不连带影响其他组；
  - 每次巡检同步刷新 [docs/PROGRESS.md](file:///home/qyw/Graduation%20project/docs/PROGRESS.md)。

### 4.2 两级定量验收门槛（`@1000` 初筛 → Top 2 续训至 `@2000` 终审）
全部 6 组到达 `@1000` 后，按原位相对路径 `rsync` 回传日志与 `@1000` 权重，在原生 Isaac Lab 环境对 6 组执行统一评测（平地 `0.3 m/s`、`0.6 m/s`、`0.8 m/s` + 6.5 cm / 8.5 cm 楼梯），汇总输出至 `runs/s_him/go2/05_eval_diagnostics/reward_screen_v2/summary.md` 与 `gait_gate.json`：

- **`@1000` 初筛原则**：不拿 2000 轮的毕业精度一票否决，重点筛掉“四足小跳”和“低速偷懒”，按综合步态+地形等级选出 **Top 2** 续训至 `@2000`；
- **`@2000` 终审原则**：对 Top 2 执行完整严格门槛与 10 秒平地+爬楼录屏复核，锁定最终 Go2 标准奖励。

| 验收项 | 旧 B0 实测（失败参照） | `@1000` 初筛门槛（选 Top 2 续训） | `@2000` 终审门槛（锁定正式奖励） |
| :--- | :---: | :---: | :---: |
| 四足同时腾空占比 `flight_frac`（0.6–0.8 m/s） | `24% – 30%` | **`< 10%`** | **`< 5%`** |
| 前腿同相系数 `front_leg_sync` | `0.89 – 0.95` | **`< 0.45`** | **`< 0.35`** |
| 对角腿平均高度相关性 `diag_corr` | `0.252`（@2000） | **`> 0.50`** | **`> 0.75`** |
| 两组对角腿相关性差值 `|corr_1 - corr_2|` | `1.22`（@2000） | **`< 0.40`** | **`< 0.20`** |
| 低速防偷懒：`0.3 m/s` 指令实际速度 | `0.013 m/s` | **`> 0.18 m/s`** | **`> 0.24 m/s`** |
| 中速跟踪：`0.6 m/s` 指令实际速度 | `0.564 m/s` | **`0.50 – 0.70 m/s`** | **`0.54 – 0.66 m/s`** |
| 触地频率 / 摆动抬脚 `p95` | `3.4–4.5 Hz / 3.7 cm` | **`1.6 – 3.0 Hz` / `>= 5.0 cm`** | **`1.8 – 2.8 Hz` / `>= 6.0 cm`** |
| 楼梯与视觉复核 | 小跳/易卡脚 | 课程等级正常爬升 + 6.5 cm 可上 | **6.5 cm & 8.5 cm 稳步通过** + 10 s 录屏确认 |

### 4.3 收尾交付
- 更新 `docs/PROGRESS.md`、`docs/S-HIM/progress.md`，运行 `python3 scripts/index_runs.py --check` 确认 0 违规；
- 给出 **R1–R6 横向对比总表**，明确推荐 1–2 个通过全部硬门槛的优胜奖励方案（以及是否需要续训至 2000 轮做最终确认），等待用户拍板后再启动正式 5000 轮 Wave 1。
