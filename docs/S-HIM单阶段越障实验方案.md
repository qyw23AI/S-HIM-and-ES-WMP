# S-HIM 单阶段盲走复杂地形长训实验方案

日期：2026-11-28 · 平台：Unitree A1 · Isaac Lab / PhysX · 单卡 RTX 5060 Ti 16GB

本方案替代原有短训诊断方案（第一阶段短训结果与问题诊断已归档至 [`S-HIM第一次大范围短训方向总结.md`](S-HIM第一次大范围短训方向总结.md)），用于指导 **单阶段 `S-HIM` 在原版全套盲走复杂地形与渐进速度课程下，一次性 `5000` 轮长训冲击全局 `terrain_level > 5.0` 且上楼梯子项真正达标**，以及同条件下 **`HIMLoco + AMP` ANN 基线**的公平对比。

> **2026-11-28 09:40 口径校准记录（`L1` 提前终止 -> 切换全复杂地形与渐进速度课程）**：
> - `L1_shim_nlif_diag_4096`（纯楼梯 `--terrain stairs`，固定 `[-1, 1]` 速度范围）跑至 `Iter 3500` 时已达 **`terrain_level = 6.3206`（峰值）**，可视化验证 `0.12 m` 双层高台阶全程零摔倒登顶、`0.16 m` 爬至顶层最后一级。
> - 按最新明确要求对齐原版盲爬任务：**地形改为原版五类复杂粗糙地形（`--terrain rough`）**，**速度指令改为渐进速度课程（`[-0.2, 0.2] -> [-2.0, 2.0]`）**。
>
> **2026-11-28 16:48 熔断与根因修正记录（`L3` 提前终止 -> 启动 `L4` / `L4_v2`）**：
> - `L3_shim_nlif_rough_wmp30_4096` 虽保持 `4096` 环境零摔倒且 `wmp30` 判别器未饱和，但在 `Iter 2067`（消耗 `41.3%` 预算）时 `command_range_x` 连续 `1,656` 轮卡死在 `[-0.6, 0.6]`（全回合 `tracking_lin_vel` 达成率仅缓升至 `77.1% < 80%`），导致 `terrain_level` 锁在 `2.95`（近 767 轮仅涨 `+0.30`）。
> - 三项根因与修正（已同步至 `s_him_a1_rough_cmdcur` / `s_him_a1_spike_rough_cmdcur` / `himloco_a1_amp_rough_cmdcur`，62 项单测全通过）：
>   1. **速度扩容阈值 `0.80 -> 0.70`**：五类粗糙地形 + `10 s` 换向下，站立静止追踪率在 `0.4/0.6` 档仅 `0.684/0.50`，`0.70` 严格高于静止且允许零摔倒策略顺利逐级解锁；
>   2. **放松抑制爬障惩罚**：`tracking_lin_vel=3.0, tracking_ang_vel=1.2, lin_vel_z=-0.5, base_height=-0.5, orientation=-0.1, ang_vel_xy=-0.03, smoothness=0.0`，`entropy_coef=0.003`；
>   3. **AMP 观测切至纯关节运动学 `joint24`（`a1_diagonal`, `coef=0.6`, `discr_lr=5e-5`, `updates=2`）**。
>
> **2026-11-29 03:07 目标升级记录（`L4_v2` 分项拆解实证 -> 新增“上楼梯子项达标 + 奖励/算法架构双线探索”目标）**：
> - 纯 CPU 解包 `L4_v2` 检查点（`model_002250.pt -> model_003500.pt`）发现关键结构性现象：在 `Iter 3500`（全局 `ALL = 4.9233`，峰值 `4.9333`）时，五类地形中已有四类远超 `5.5`（`smooth_slope = 5.81`、`rough_slope = 5.74`、`stairs_down = 5.85`、`discrete_obs = 5.71`），唯独占 30% 环境的 **`stairs_up (cols 6–11)` 为 `2.89`**（虽从 `Iter 2250` 的 `1.86` 稳步升至 `2.89`，但仍是拉低全局均值的唯一短板）。
> - 同时定位到三层机理根因：① 原版速度课程分桶 `env_id < 0.2 * N`（前 `819` 个环境）100% 落在 `cols 0–3`（斜坡），后 80% 组包含全部上下楼梯与离散障碍，成为晋级 `[-1.0, 1.0]` 的唯一卡点；② `L4_v2` 关闭了 `foot_clearance = 0.0` 并叠加纯平地 `joint24` AMP（判别器 `D ≈ ±0.98`），压制了爬高阶立面所需的 `12~16 cm` 主动摆动抬膝；③ 当前脉冲 Actor 无层内循环记忆且仅靠 6 步（`120 ms`）历史窗口，对触碰高台阶立面后的长周期“电梯反射（高抬腿跨阶）”支撑有限。
> - 因此正式将 **“上楼梯子项地形等级与 `0.12 m / 0.16 m` 实测越障达标；若未达预期则在下一轮从奖励机制与 S-HIM 脉冲/估计器架构双线针对性改进探索”** 纳入总目标（Goal）。

> **2026-11-29 11:10 `L4_v2` 5000 轮完赛复盘与 `L5` 四维协同升级启动记录**：
> - `L4_v2_shim_nlif_rough_joint24_4096` 零中断跑满 `5000` 轮（**全程 0 摔倒**），最终全局 **`terrain_level = 5.1880`（峰值 `5.2078`）**，`CaRe-BN` 折叠误差 `0.0`，45 nm 单次能耗 `216.33 nJ`（`10.82 μW`）；平地 `0.6 m/s` `16/16 (100%)`，楼梯 `0.04/0.08/0.12/0.16 m` 通关率 `100% / 93.8% / 56.3% / 18.8%`（64 次测试 0 摔倒）。
> - 但全维度解包与生物力学探针锁定三大待突破短板：① **上楼梯子项 `StairsUp (cols 6–11) = 3.565`**（其余四类地形 `5.79~6.26` 均满级），高台阶未通关全因无主动抬脚（`foot_clearance=0`）踢撞立面诱发侧向偏航脱出（`lateral_exit`）；② **前腿同相半兔跳（`corr(FL,FR) = +0.75~+0.85`）**，源于 2 片段 `a1_diagonal` 在无正则大判别器下饱和至 `D=(-0.992)` 死区（`amp_r=0.020/s`）；③ **速度课程卡在 `[-0.8, 0.8]`**（前 20% 环境全在斜坡列，后 80% 含全部上楼梯列）。
> - 正式确定 **`L5_shim_nlif_rough_multispeed_4096`** 升级配置（不引入任何原版没有的手工步态项，待指令开训）：① **公平对齐轻量架构（方案 A，零新增参数、`~226 nJ` 保住 ~5 倍节能优势）**：`history=6`（对齐原版满 `120 ms` 6 帧）、`estimator_width=64`、`grsn_threshold=0.70`、`target_mode="himloco"`（对齐原版无指令泄露对比目标）、`actor_intra_feedback=False`；② **跨 20 列模 5 分层速度课程**（`stratify=True, threshold=0.70`）；③ **9 片段全速域纯对角动捕集 `a1_diagonal_multispeed` + 防饱和正则化判别器（`[512,256], lr=3e-5, updates=2, wd=1e-4, logit_reg=0.05, target_scale=0.8, grad_pen_mix=True, obs_noise_std=0.02, mirror_symmetry=True, bidirectional=True, coef=1.0`）**；④ **奖励配比再平衡与摆动抬脚开启**：`tracking_lin_vel=2.0`、`tracking_ang_vel=1.0`（维持 `2 : 1` 速度/偏航比，压低正激励上限使 `AMP` 与姿态正则占比跃升）、`lin_vel_z=-1.5`、`orientation=-0.2`、`foot_clearance=-0.01`。

> **2026-11-29 21:55 `L6` 复盘归档与 `L7` 启动记录（高频抖动 + 支撑脚偏置根因 -> 无偏置单边抬腿 + 恢复防抖）**：
> - `L6` 在 `Iter ≈1945` 主动终止并归档为 `runs/s-him-long/L6_aborted_jitter_lowlift`。其四足相位已收敛标准对角小跑、AMP 判别器健康（`D_exp=+0.36, D_pol=-0.35`），但 MuJoCo + FFT 实测到两个明确问题：① 动作主频 **`7.80 Hz`**、**`79.4%`** 能量 ≥ 5 Hz、二阶抖动 `smoothness raw = 6.050`（理想 `2.5 Hz` 小跑仅 `0.471`，**12.8×**），根源是 `action_rate=0.0, smoothness=0.0, dof_acc=-5e-8` 过松；② 平地抬脚仅 **`2.9~4.1 cm`**，卡在 `8 cm` 立面前，而旧 `foot_clearance` 用机身系高度平方，**`88.2%`** 惩罚落在支撑脚，`0.30 m` 直立 `10 cm` 高抬腿比 `0.26 m` 蹲姿 `3 cm` 碎步多挨 **`3.2×`** 罚分，越调大越蹲。
> - `L7` 修正（详见第六节）：总仓新增 `_reward_swing_clearance`（世界系地形相对 + 单边截断 + 足速门控，`target=0.10 m`，超目标零惩罚、支撑脚零偏置），关闭旧 `foot_clearance`，恢复 `action_rate=-0.008`、`smoothness=-0.01`、`dof_acc=-1.0e-7`；任务总分 `3.0→2.2`，`stand_still=-0.35`、AMP `reward_coef=0.75` 同步缩放。三套配置（NLIF / Spike / HIMLoco-ANN）逐项 100% 对齐。

---

## 一、核心目标与严格约束

1. **单阶段全盲走定义**：从随机初始化（`iter = 0`）出发，在原版 HIMLoco 五类盲走复杂课程地形（`--terrain rough`：10% 平缓斜坡 + 20% 粗糙斜坡 + 30% 上楼梯 + 30% 下楼梯 + 10% 离散障碍物，`num_rows=10`、`num_cols=20`、`max_init_terrain_level=5`）与渐进速度课程（`lin_vel_x: [-0.2, 0.2] -> [-2.0, 2.0]`，`lin_vel_y: [-0.2, 0.2] -> [-1.0, 1.0]`）上，单阶段端到端同步训练 `GRSN` 估计器、脉冲 `Actor`、特权 `Critic` 与 `AMP` 判别器。零教师权重、零教师动作、零模仿热启动。
2. **一次性 `5000` 轮铁律**：
   - 每次正式长训预算固定为 **`4096 环境 × 100 步 × 5000 轮`**（单轮 `409,600` 步，总计 `2.048B` 控制步）。
   - **到 `5000` 轮即停止**，不做续训微调；
   - **中途一旦因崩溃或停滞被终止，分析并修复根因后必须从第 `0` 轮重新开始**，绝不从异常中途检查点续训。
3. **成功门槛（含分项上楼梯硬指标，绝不只看全局均值）**：
   - **S-HIM 达标线**：在单次 `<= 5000` 轮从零长训中：
     1. **全局与上楼梯子项双达标**：不仅全局 **`terrain_level > 5.0`**，而且必须按 `terrain_types` 拆解核验 **`StairsUp (cols 6–11，30% 上楼梯子地形)` 达到高阶水平（目标 `mean_lvl >= 4.5` 且高阶占比充足，绝不允许靠斜坡/下楼梯 `~5.8` 掩盖上楼梯短板）**；
     2. **盲视高台阶与平地步态双过关**：在 `eval_shim_panel.py` 与 `play_shim.py` 可视化中，`0.12 m / 0.16 m` 双段上楼梯具备高通过率与干净抬腿越障能力，同时纯平地满足**真实交替对角小跑**（四腿相位互相关 `corr(FL,RR), corr(FR,RL) > 0` 且 `corr(FL,FR) < 0`，无兔子跳或高频抖动），速度课程正常爬升。
   - **上楼梯未达预期时的针对性探索闭环（奖励 + 算法架构双线演进）**：
     若当前长训跑满 `5000` 轮后 `StairsUp (cols 6–11)` 等级或 `0.12 m / 0.16 m` 爬楼表现仍不够理想，**不急于进入基线对比，先针对盲视爬楼瓶颈自主开展下一轮改进长训（`L5`）**，重点探索两个层面：
     - **奖励与课程机制层**：
       ① 恢复/优化摆动腿离地高度引导（`foot_clearance` 如 `-0.01` 或摆动相接触门控/速度自适应抬脚高度），让机器人在磕碰前主动抬高摆动足跨越立面，并适度增强 `stumble` 惩罚引导避开立面死顶；
       ② 消除渐进速度课程 `env_id < 20%`（全落在 `cols 0–3` 斜坡）与 `env_id >= 20%`（含全部 `cols 6–11` 上楼梯）的列分布偏置（改为跨 20 列均匀分层抽样 `env_id % 5 == 0`）；
       ③ 解除纯平地 `joint24` AMP 判别器饱和（`D ≈ ±0.98`）对爬楼高抬膝动作的隐性压制（如切换全向不饱和 `wmp30`、地形/倾角自适应衰减 AMP 权重或增强判别器正则）。
     - **SNN / HIM 算法与网络架构层**：
       ① **本体触觉磕碰快反射通路与脉冲层内反馈**：开启 `actor_intra_feedback` 循环脉冲连接，或设计最新步本体残差/触碰冲击直连特征（proprioceptive contact-reflex skip），强化盲视脚尖触碰台阶立面后的快速高抬腿“电梯反射”；
       ② **多时间尺度脉冲状态估计器优化**：拓展 `GRSN` 历史窗（如 `history=6 -> 8~10`）或异质膜电位时间常数初始化，使首次触阶后的台阶高度隐式记忆在整个摆动相周期（`~0.3–0.6 s`）内保持有效；
       ③ **NLIF 读出膜动力学调节**：兼顾平地对角步态顺滑度与爬高阶时的瞬态爆发力矩响应。
   - **同条件基线对比**：只有在取得**全局与上楼梯子项均真正令人满意**的 S-HIM 长训模型后，才使用**完全相同的环境、渐进速度课程、奖励与 AMP 配置**训练 `HIMLoco + AMP`（ANN 基线，`5000` 轮），最后完成全维度横向对比（五类分项地形等级、速度课程、平地与四档楼梯通过率、导出融合误差 `check_and_export`、45 nm 突触能耗 `SynapticMeter`、步态相位相关性与可视化视频）。

---

## 二、统一环境、速度课程、奖励与 AMP 配置（当前 `L5` 定稿配置）

| 项目 | 当前 `L5` 配置 | 说明 |
| :--- | :--- | :--- |
| 地形课程 | `--terrain rough`（原版 `A1RoughCfg` 五类复杂障碍） | `terrain_proportions=[0.1, 0.2, 0.3, 0.3, 0.1]`（平缓斜坡/粗糙斜坡/上楼梯/下楼梯/离散障碍），`num_rows=10 (level 0..9)`，`num_cols=20`，`max_init_terrain_level=5` |
| 渐进速度课程 | `init=0.2, max_x=2.0, max_y=1.0, step=0.2, threshold=0.70, stratify=True` | 初始 `lin_vel_x/y = [-0.2, 0.2]`；模 5 跨 20 列均匀分层抽样；每满一个完整回合窗口（`1000` 步），高低速组追踪奖励均 `> 70%` 满分即对称步进 `±0.2` |
| 奖励权重 | `SHIMA1RoughCmdCurCfg` | `base_height_target=0.30, tracking_lin_vel=2.0, tracking_ang_vel=1.0, lin_vel_z=-1.5, ang_vel_xy=-0.03, orientation=-0.2, base_height=-1.0, foot_clearance=-0.05, stumble=0.0, collision=0.0, stand_still=-0.5, dof_acc=-5e-8, joint_power=-5e-6` |
| AMP 配置 | `a1_procedural_omni + joint24 + coef=1.0` | Unitree A1 解析闭式 IK 合成 11 条全向对称对角小跑（前/后/横移/转向/弧线，站高 `0.30 m`、抬脚 `9.5~11 cm`、零滑步），`discr_widths=[512, 256], discr_lr=3e-5, discr_updates=2, wd=1e-4, logit_reg=0.05, target_scale=0.8, grad_pen_mix=True, obs_noise_std=0.02` |
| 优化与校准 | `lr=8e-4, desired_kl=0.045, entropy=0.003` | `GRSN (width=64, layers=2, history=6, threshold=0.70, target_mode="himloco", CaRe-BN) + LIFActor (NLIF, actor_norm=none, Rect, threshold=0.5, ticks=8, widths=256 128, intra_feedback=False)`，每 250 轮保存检查点 |

---

## 三、长训执行序列

### 阶段 1：S-HIM 全地形+渐进速度课程主力长训（`L5`）
```bash
/home/qyw/miniconda3/envs/himloco/bin/python scripts/bench_blind.py s-him \
  --task s_him_a1_rough_cmdcur \
  --num-envs 4096 --steps 100 --seed 1 --iterations 5000 \
  --headless --out runs/s-him-long/L5_shim_nlif_rough_multispeed_4096
```

### 阶段 2：同条件 `HIMLoco + AMP`（ANN 基线，`B1_himloco_amp_rough_cmdcur_4096`）
- **在 S-HIM 同时达成全局 `terrain_level > 5.0`、上楼梯子项达标与纯正对角步态后启动**，严格采用与最终胜出 S-HIM 完全一致的任务环境、速度课程、奖励权重与 AMP 配置：
```bash
/home/qyw/miniconda3/envs/himloco/bin/python scripts/bench_blind.py himloco \
  --task himloco_a1_amp_rough_cmdcur \
  --num-envs 4096 --steps 100 --seed 1 --iterations 5000 \
  --headless --out runs/s-him-long/B1_himloco_amp_rough_cmdcur_4096
```

---

## 四、每 30 分钟监督检查与早停重来规则

1. **硬崩溃（立即终止 -> 定位根因 -> 从零重训）**：
   - 进程异常退出、CUDA OOM，或任意指标出现 `NaN / Inf`；
   - `explained_variance` 持续为负且 `mean_reward` 断崖暴跌超过 `50%` 且 `> 100` 轮无恢复；
   - 脉冲死寂：`actor_layer_silent_ratios` 任一层超过 `0.25` 或隐层发放率趋近 `0` / `1`。
2. **长期停滞（仅在 `terrain_level < 4.0` 阶段启用；一旦进入 `terrain_level >= 4.0` 即关闭平台停滞早停，确保完整跑满 `5000` 轮观察上楼梯后劲）**：
   - **冷启动失败**：到第 `500` 轮时 `terrain_level < 0.3` 且 `command_range_x` 仍停留在 `[-0.2, 0.2]` 未扩容；
   - **学习率锁死**：`terrain_level < 4.0` 时，连续 `>= 300` 轮 `learning_rate` 被锁在 `<= 2e-5` 且 `terrain_level` 停滞；
   - **前期平台停滞**：超过 `1000` 轮但 `terrain_level < 4.0` 时，连续 `>= 800` 轮毫无净增长（波动 `< 0.15`）或持续倒退 `> 0.8` 级且无恢复趋势。
3. **每 30 分钟零 GPU 干扰深度诊断项**：
   - 强制使用 `CUDA_VISIBLE_DEVICES=""` 纯 CPU 解包最新检查点与日志，固定追踪：① **五类子地形分项等级演进**（重点盯紧 `StairsUp cols 6–11`）；② **高低速双组整回合速度跟踪率**与扩容进度；③ **`reward_per_second` 逆向 SI 物理量反演**（$\text{RMS}(v_z)$、$\text{RMS}(\omega_{xy})$、倾角、高度误差、$\text{RMS}(\ddot{q})$、磕碰率与绊脚率）；④ **HIM `vel/swap` 表征损失、12 关节 `std` 分化与 AMP 判别器饱和度**。

---

## 五、最终验收与对比交付

每条跑满 `5000` 轮的主模型及 `HIMLoco + AMP` 基线完成后，统一执行：
1. **五类地形分项复盘 + 平地与四档楼梯全套评测**：拆解 `model_005000.pt` 五类地形最终等级（尤其 `StairsUp`），并运行 `scripts/eval_shim_panel.py --panel all --num-envs 16 --steps 800 --step-heights 0.04 0.08 0.12 0.16 --forward-speed 0.6 --seed 21`；
2. **部署融合一致性与 45 nm 能耗测量**：验证 `check_and_export`（`fusion_max_error <= 1e-5`），通过 `bench_blind.py --eval --energy` 统计 S-HIM 与 `HIMLoco + AMP` 的脉冲率、AC/MAC 次数与能耗比；
3. **可视化步态与相位相关性留证**：通过 GUI `scripts/play_shim.py` 录制平地、`0.12 m / 0.16 m` 高台阶与复杂粗糙地形的 MP4 与关键帧对比图，并计算纯平地四腿相位互相关确认纯正对角小跑；
4. **单元测试回归**：`/home/qyw/miniconda3/envs/himloco/bin/python -m unittest discover -s tests -v` 全部通过。

---

## 六、`L6` 频谱/公式复盘与 `L7` 定稿配置（2026-11-29）

### 6.1 `L6` 复盘：步态收敛成功，但两个问题由奖励项亲手造成

`L6_shim_nlif_rough_procedural_4096`（现归档为 `runs/s-him-long/L6_aborted_jitter_lowlift`，终止于 `Iter ≈1945`）在切换全向程序化对角小跑库 `a1_procedural_omni` 后，四足相位已收敛为标准对角小跑、AMP 判别器非常健康（`D_exp = +0.36`、`D_pol = -0.35`），说明**步态库与判别器不是瓶颈**。MuJoCo 闭环 + FFT 实测锁定两个明确问题：

1. **高频抖动（缺少防抖正则）**：`L6` 把 `action_rate = 0.0`、`smoothness = 0.0` 全部关闭，`dof_acc` 只留 `-5e-8`。
   - `L6@1750` 动作主频 **`7.80 Hz`**，且 **`79.4%`** 能量落在 ≥ 5 Hz 频段；
   - 二阶抖动 `smoothness raw = 6.050`，而理想 `2.5 Hz` 小跑仅 `0.471`，**相差 12.8×**。
   - 物理直觉：AMP 只约束“单帧姿态像小跑”，并不约束“相邻帧之间不能抖”，缺少一阶/二阶差分惩罚时策略会用高频微振去凑速度追踪与生存奖励。
2. **不敢抬腿（旧净空项有支撑脚偏置）**：平地四足抬脚仅 **`2.9~4.1 cm`**，卡在 `8 cm` 楼梯立面前。
   - 旧 `himloco_lab/logic.py` 的 `_reward_foot_clearance` 公式为
     `Σ (foot_z_body - (-0.20))² · |v_xy_body|`，用**机身系**高度乘以机身系足端速度；
   - 实测 **`88.2%`** 的惩罚落在支撑脚上；`0.30 m` 直立 + `10 cm` 高抬腿反而比 `0.26 m` 蹲姿 + `3 cm` 碎步多挨 **`3.2×`** 罚分。也就是说，**调大旧项只会把策略压得更蹲、更碎步**，不可能换来高抬腿。

### 6.2 `L7` 修正：无偏置单边抬腿项 + 恢复防抖正则

**(a) 新增总仓自有奖励 `_reward_swing_clearance`（不修改 `MyHIMLoco` 源码）**，定义在 `graduation/sim/himloco.py`：

```python
# 世界系地形相对净空（减去 A1 足端球半径 2 cm）
feet_h   = clamp(self._get_feet_heights() - 0.02, min=0.0)
target   = cfg.rewards.swing_clearance_target            # L7 = 0.10 m
shortfall= clamp(target - feet_h, min=0.0)               # 单边截断：抬够 = 0
v_xy     = clamp(|feet_vel[:, :, :2]|, max=3.0)          # 世界系水平足速
raw      = Σ_f shortfall² · v_xy                         # 恒非负，乘 -4.0 后才是惩罚
```

三条防偏置性质：① 支撑脚 `v_xy ≈ 0`，无论站多低都返回 `0`；② 抬过 `0.10 m` 后 `shortfall = 0`，抬更高零惩罚、永不刷正分；③ 世界系 + 地形相对，机身姿态/站高不再耦合进惩罚。

**挂载时序**：`HIMCore.__init__` 末尾即调用 `_prepare_reward_function()`（删除 0 权重项 → 非零权重统一 `× dt` → `getattr` 绑定 → 分配 `episode_sums`）。因此 `make_blind_env()` 在 `HIMLabEnv(cfg)` 构造**之前**调用 `install_swing_clearance_reward(HIMCore, HIMFieldCore)`，把函数挂到类上，让旧逻辑原封不动完成 `dt` 缩放契约；旧配置 `swing_clearance = 0.0` 会被自动剔除，历史实验零影响。

**(b) `L7` 三套配置（S-HIM NLIF / S-HIM Spike / HIMLoco+AMP B1）逐项 100% 对齐**：

| 项目 | `L6` | `L7` | 理由 |
| :--- | :--- | :--- | :--- |
| `tracking_lin_vel` | 2.0 | **1.5** | 任务总分 `3.0 → 2.2`，降低正激励上限 |
| `tracking_ang_vel` | 1.0 | **0.7** | 保持 `1.5 : 0.7 ≈ 2 : 1` 速度/偏航比 |
| `lin_vel_z` | -1.5 | -1.5 | 不压制上楼垂向爬升 |
| `ang_vel_xy` | -0.03 | -0.03 | — |
| `orientation` | -0.2 | -0.2 | 对齐原版 |
| `base_height` | -1.0 | -1.0 | 保持 `0.30 m` 站高 |
| `foot_clearance` | -0.05 | **0.0** | 关闭有支撑脚偏置的旧公式 |
| `swing_clearance` | — | **-4.0** | 新增世界系单边抬腿项（`target=0.10 m`） |
| `smoothness` | 0.0 | **-0.01** | 恢复原版二阶防抖，对 `7.8 Hz` 抖动 `12.8×` 压制 |
| `action_rate` | 0.0 | **-0.008** | 恢复一阶防抖 |
| `dof_acc` | -5e-8 | **-1.0e-7** | 恢复 2×（仍比原版 `-2.5e-7` 轻 2.5×） |
| `joint_power` | -5e-6 | **-1.0e-5** | 恢复 2×（仍比原版 `-2e-5` 轻 2×） |
| `stumble` / `collision` | 0.0 | 0.0 | 对齐原版 |
| `stand_still` | -0.5 | **-0.35** | 随 `2.2/3.0` 同步缩放 |
| `amp.reward_coef` | 1.0 | **0.75** | 随 `2.2/3.0` 缩放，AMP/Task ≈ 28% |

AMP 其余超参完全不变：`motion_set="a1_procedural_omni"`、`obs_mode="joint24"`、`task_lerp=0.0`、`discr_widths=[512, 256]`、`discr_lr=3e-5`、`discr_updates=2`、`discr_weight_decay=1e-4`、`logit_reg=0.05`、`target_scale=0.8`、`grad_pen_mix=True`、`obs_noise_std=0.02`、`mirror_symmetry=False`、`bidirectional=False`。

**(c) `L7` 启动命令（`systemd-run --user --scope` + `MALLOC_ARENA_MAX=2` 防 `systemd-oomd` 误杀）**：

```bash
cd "/home/qyw/Graduation project" && mkdir -p runs/s-him-long/L7_shim_nlif_rough_swing_4096 && set -o pipefail && \
systemd-run --user --scope env MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  /home/qyw/miniconda3/envs/himloco/bin/python scripts/bench_blind.py s-him \
  --task s_him_a1_rough_cmdcur --num-envs 4096 --steps 100 --seed 1 --iterations 5000 --headless \
  --out runs/s-him-long/L7_shim_nlif_rough_swing_4096 2>&1 | tee runs/s-him-long/L7_shim_nlif_rough_swing_4096/train.log
```

**(d) `L7` 早检判据（`model_000500.pt` / `model_001000.pt`，零显存 MuJoCo 实测）**：
- 动作主频由 `7.80 Hz` 降至 **`2.5~3.5 Hz`**，≥5 Hz 能量占比显著下降；
- 平地四足 `p95` 抬脚高度突破 **`7~10 cm`**；
- `8 cm / 12 cm` 楼梯攀爬与 `StairsUp (cols 6–11)` 显著超越 `L6` 同期（`L6@1000: StairsUp = 1.049`）。

**(e) `L7` 巡检与早检自动化（已挂接，均为零 GPU / 零 `PyTorch` 主体）**：

| 组件 | 路径 | 作用 |
| :--- | :--- | :--- |
| 零依赖检查器 | `runs/s-him-long/L7_shim_nlif_rough_swing_4096/inspect_l7.py` | 仅用 `/usr/bin/python3` 标准库（实测峰值 `RSS = 14.2 MB`），zip/pickle 裸解析 `model_*.pt`，输出五类子地形等级（含 `StairsUp cols 6–11`）、奖励反演、`L6` 同期对照与 `WATCHDOG` 判决 |
| 30 分钟巡检循环 | `runs/.../watch_loop.sh` | 每 `1800 s` 追加写入 `inspect.log`；停滞规则仅在 `terrain_level < 4.0` 生效，突破 `4.0` 后打印 `RELEASED` 解除早停；`plateau` 规则另加 `level < 3.5` 安全护栏；连续两次违约才 `SIGINT` |
| 检查点实测守护 | `runs/.../analysis/eval_watch.sh` → `analysis/l7_mujoco_eval.log` | 等 `model_000500.pt` / `model_001000.pt` 写稳后，用 `trackerlab_amp`（MuJoCo 3.16，`CUDA_VISIBLE_DEVICES=""`）自动跑平地频谱 + `8 cm/12 cm` 楼梯，输出 `ACTION_SPECTRUM`（主频、≥5 Hz 能量比）与四足 `p95` 抬脚高度 |
| 频谱分析器 | `runs/.../analysis/play_shim_mujoco_l7.py` | 在 `play_shim_mujoco.py` 基础上加入平地动作 FFT（50 Hz 控制率）；用 `L6@1750` 复测得到 `dominant = 7.14 Hz`、`≥5 Hz = 80.2%`、`p95` 抬脚 `1.8~4.1 cm`，与 L6 复盘结论（`7.80 Hz / 79.4% / 2.9~4.1 cm`）一致，验证分析器可信 |


### 6.3 `2026-11-30` 净空模式修正：删除“前瞻叠加”，改用 `l1_dual`

复盘发现旧 `swing_clearance_mode="l1_lookahead"` 把“参考地面”换成前方 12 cm 内最高踏面，却仍用 `target=0.115 m` 作为抬脚高度，等价于要求 `12 cm` 台阶抬 `23.5 cm`、`16 cm` 台阶抬 `29.5 cm`——这已接近 A1 关节限位下的极限折叠姿态，远离小跑流形。现删除该模式，改为双目标：

```python
# 1) 平地抬脚：相对脚下地面抬 target（0.08 m，足心约 10 cm）
# 2) 越障余量：前方 0/6/12 cm 最高踏面只再高 step_margin（0.03 m）
step_up  = clamp(surface_ahead - terrain_below, min=0)
required = clamp(max(target, step_up + step_margin), max=0.20)
shortfall = clamp(required - (foot_z - terrain_below - 0.02), min=0)
raw = sum(shortfall * clamp(|v_xy|, max=3.0))
```

对应配置项：`swing_clearance_mode="l1_dual"`、`swing_clearance_target=0.08`、`swing_clearance_step_margin=0.03`、`swing_clearance_max_height=0.20`。效果（净空，足心再加 2 cm）：平地 8 cm、8 cm 台阶 11 cm、12 cm 台阶 15 cm、16 cm 台阶 19 cm（均 ≤ 20 cm 上限），且只在接近立面时才抬高，不再要求全程 25 cm 高抬腿。

### 6.3 L7 第 1000 轮验收与 L8 机身速度观测对照（2026-11-30）

L7 第 1000 轮上楼梯子地形平均等级 **1.3051**，低于 **1.60**。训练用 SIGINT 停止，归档至 `runs/s-him-long/L7b_aborted_stairs_gate_iter1001/`。同期 MuJoCo 平地主频 **3.41 Hz**，≥5 Hz 能量 **14.1%**，两组对角足相关 **+0.962 / +0.795**。四足离地高度 p95 为 **3.58–5.88 cm**，8 cm 与 12 cm 均未登上第一级。足端完整摆动向前 **7.9–10.7 cm**，当前参考专家约 **13.5 cm**。

L8 将 NLIF、Spike、HIMLoco ANN 的 AMP 观测由 `joint24` 改为 `wmp30`，加入三维机身线速度与三维角速度，使判别器可结合关节运动和机身运动。保持专家数据、速度课程、奖励权重、网络和初始化种子一致，使用 4096 环境从零训练 1000 轮。第 500、1000 轮复查抬脚高度、前摆、频谱及 8/12 cm 楼梯，并以第 1000 轮 **StairsUp ≥1.60** 判定。L7 的低速原地状态仍有风格分数，这为改变 AMP 观测提供试验依据，当前结果无法单独归因于判别器或脉冲策略。

### 6.4 课程修正：垂直爬升计入地形晋级（`curriculum_climb_bonus`）

原版地形课程只用**水平位移**判定：`distance > terrain_length/2 = 4 m` 晋级、`distance < 0.5·||cmd||·20 s` 降级，完全不看高度。金字塔楼梯从中心 3 m 平台向外 8 级 × 0.31 m，中心到本格边界恰好 ≈ 4 m；上楼梯要爬完 8 级（约 1.1~1.8 m 高）才刚好到线，因此“爬得越好、越容易被判走得太少”，这就是 `StairsUp` 长期落后于 `StairsDown` 的结构性原因之一。

新增可选配置（默认 0 = 完全保持原版行为）：

```python
class terrain:
    curriculum_climb_bonus = 0.0   # 有效进度 = 水平位移 + bonus × max(0, Δz - 0.30)
```

- 晋级与降级都使用同一“有效进度”，爬了台阶就不会因为水平距离略短被降级；
- 平地环境 `Δz ≈ 0.30`（目标站高）被扣掉，增量≈0，不受影响；
- 命令行：`--terrain-climb-bonus 1.0`（1 m 爬升折算 1 m 水平位移）；
- S-HIM 与 HIMLoco 基线必须使用同一开关，论文中作为“课程适配”单独说明。
