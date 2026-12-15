# S-HIM 六方向并行闯关探索方案（1000 轮 → 2000 轮双门控 · 本地 RTX 5060 Ti + Colab T4 双端 Codex 监督版）

> **制定时间**：2026-11-30 01:10 CST**基准锚点**：
>
> - `L7@1000`（已归档 `L7b_aborted_stairs_gate_iter1001`）：平地步态已顺滑（主频 `3.41 Hz`，`≥5 Hz` 占 `14.1%`，对角相关 `+0.962 / +0.795`），但 **`StairsUp (cols 6–11) = 1.3051 < 1.60`**，四足 `p95` 净空仅 `3.58–5.88 cm`、前摆跨幅仅 `7.9–10.7 cm`（专家 `13.5 cm`），`8/12 cm` 台阶均停在 `1.41 m` 未登阶；且 `Iter 250` 时 `StairsUp` 曾被课程误降级至 `0.0293`。
> - `L8`（原生 `wmp30` 单变量对照，PID `3169701`）：当前正在本机 RTX 5060 Ti 运行（`00:43` 起跑，预计 `~03:15` 到达 `Iter 1000` 门控，作为 `D0` 对照锚点）。
> - **核心铁律**：**全部 6 个方向严格锁定 `tracking_lin_vel = 1.5, tracking_ang_vel = 0.7, stand_still = -0.35`（绝不靠抬高速度追踪分换取抖动低质步态）**，统一执行 **「1000 轮 `StairsUp >= 1.60` 晋级续跑 → 2000 轮 `StairsUp >= 3.00` 留存（否则立即熔断止损）」** 两级门控！

---

## 一、全代码精读锁定的六大深层瓶颈（超越单纯调权重的根因全景）

通过对 [`graduation/sim/himloco.py`](<file:///home/qyw/Graduation%20project/graduation/sim/himloco.py>)、[`graduation/rl/amp.py`](<file:///home/qyw/Graduation%20project/graduation/rl/amp.py>)、[`graduation/methods/s_him/policy.py`](<file:///home/qyw/Graduation%20project/graduation/methods/s_him/policy.py>)、[`graduation/snn/neurons.py`](<file:///home/qyw/Graduation%20project/graduation/snn/neurons.py>) 及 [`himloco_lab/logic.py`](file:///home/qyw/MyHIMLoco/isaaclab_migration/himloco_lab/logic.py) 的逐行核查，除 `joint24` 静止漏洞外，`StairsUp` 被卡死还存在 **5 个此前未单独解耦验证的硬伤**：

1. **【AMP 先验瓶颈】`wmp30` 纯平地专家的 `vz ≡ 0` 与低抬腿上限**：
   - [`synthesize_a1_procedural_omni`](<file:///home/qyw/Graduation%20project/graduation/rl/amp.py#L200-L308>) 全部 11 条片段均为平地（`z_stance = -0.28 m` 四腿齐平、`lift = 9.5~11.0 cm`、`frames[:, 33:36]` 即 `vz, wx, wy ≡ 0.0`，且缺 `< 0.55 m/s` 慢速档）。
   - 在 `wmp30` 下，`RunningMomentNormalizer` 中专家 `vz` 方差接近 `1e-6`，机器人上楼时的正向爬升速度 `vz > 0`、抬头角速度 `wy` 以及**前脚踩高阶、摆动腿高抬 `14~15 cm` 的非对称落足姿态**会被平地判别器压低风格分。
2. **【摆动奖励几何瓶颈】二次方小缺口梯度消失 + 正下方采样无立面前瞻**：
   - `L7` 的 `(0.10 - h)^2` 在 `h = 5 cm` 处多抬 `4 cm` 仅增收 `+0.008/s`，远小于多抬腿带来的防抖惩罚增量（`-0.06 ~ -0.10/s`）；
   - `_get_feet_heights()` 仅采样足端正下方 `(x, y)`，脚尖距 `12 cm` 垂直立面仅 `2 cm` 时仍读到下层台面高度 `0`，撞墙后 `stumble = 0.0` 又零惩罚。
3. **【爬楼动力学与步频瓶颈】垂向/俯仰惩罚双重夹击 + `logic.py` 中 ANYmal `0.5s` 滞空陷阱**：
   - 对比曾爬到 `StairsUp = 3.565` 的 `L4_v2`（`lin_vel_z=-0.5, base_height=-0.5, orientation=-0.1`），`L7` 在 `tracking=1.5` 下将三者收紧至 `-1.5 / -1.0 / -0.2`（等效爬升惩罚比暴涨 `6×`）：上楼若机身保平则 `v_z = v_x tan θ` 挨罚，若机身顺坡仰头 `18°` 又被 `orientation` 挨罚！
   - 同时 `L7` 步频偏快（`3.41 Hz` vs 专家 `2.2 Hz`），导致单步前摆仅 `8.7 cm`（`13.5 × 2.2 / 3.41 = 8.7 cm`，与实测 `7.9–10.7 cm` 完全吻合），一步跨不上 `28 cm` 台阶踏面。
   - **重要源码避坑**：[`himloco_lab/logic.py:623`](file:///home/qyw/MyHIMLoco/isaaclab_migration/himloco_lab/logic.py#L623) 原生 `_reward_feet_air_time` 硬编码了 ANYmal 大狗的 `(feet_air_time - 0.5)`！A1 正常小跑滞空仅 `0.20~0.24 s`，若直接开启原生 `feet_air_time`，每次落地都会扣 `-0.26` 负分（反而奖励死站不动）！必须在 `graduation/sim/himloco.py` 中重绑 **A1 专属 `air_time_target = 0.24 s`**！
4. **【课程动力学死锁 Bug】前 250 轮低速 100% 误降级清零 + 10 秒中途反号倒车抵消位移**：
   - [`logic.py:274-277`](file:///home/qyw/MyHIMLoco/isaaclab_migration/himloco_lab/logic.py#L274-L277) 规定回合末距出生点净位移 `distance > 4.0 m` 才升级；但 `curriculum_init_x = 0.2 m/s` 在 `20 s` 内理论最大直线位移仅 `4.0 m`（均值 `2.4 m`），**升级概率严格为 0** 且大量误判 `move_down`，直接导致 `L7@250` 的 `StairsUp` 从初始 `2.50` 雪崩清零至 **`0.0293`**！
   - 更致命的是 `resampling_time = 10.0 s` 在每回合第 `10 s` 重新从 `[-cur_x, +cur_x]` 和 `heading ∈ [-π, π]` 抽样：**50% 概率前 10 秒刚爬上楼梯 `2.5 m`，后 10 秒抽到负速度/反航向又听话退回原点 `(0, 0)`**，回合末净位移 `< 1 m`，**越听话执行反向指令越被判罚降级 `move_down`**！而剩余 `750` 轮总共只有 `75` 个回合，根本来不及从 `0.03` 爬回高阶！
5. **【脉冲估计器记忆瓶颈】`120 ms` 短窗口 + `64-bit` 单帧二值瓶颈 + `20 ms` 快速漏电**：
   - [`SHIM`](<file:///home/qyw/Graduation%20project/graduation/methods/s_him/policy.py#L72-L108>) 当前 `history = 6`（仅 `120 ms`）、`estimator_width = 64`、`GRSN.beta` 全零初始化（半衰期仅 `1` 步 = `20 ms`），且 `estimate` 头只读取最后一帧单步二值脉冲 `S_T ∈ {0, 1}^64`（平均仅 `~12` 个激活位编码 `3D` 速度 + `16D` 地形隐变量）。而前脚触碰台阶到后脚跨阶需要 **`240~350 ms`（`12~18` 步）**，前脚碰阶信息在后脚迈步前就已滑出窗口并漏电归零！
6. **【脉冲控制反射瓶颈】缺少微步间循环脉冲放大与关节受阻误差直连**：
   - 盲走撞上立面的一瞬间，PD 目标与真实关节角的偏差 `q_err = (q_default + 0.25 * a_{t-1}) - q_t` 会瞬间飙升（无传感器的天然接触力矩探针），但当前 `actor_intra_feedback = False` 且无显式受阻残差输入，难以在 `20~40 ms` 内触发高抬膝“电梯反射”。

---

## 二、六大并行改进方向设计（`D1` – `D6`，全程锁死 `tracking = 1.5 / 0.7`）

> **实现工程规范（防双端/多实验互相污染）**：所有新增机制统一在 `graduation/` 中以**向后兼容的可选配置字段 / CLI 参数**实现（默认值 100% 保持 `L8` 行为不变），严禁在 `L8` 运行完 `Iter 1000` 前改动其正在读取的默认行为；新增代码同步执行 `python3 scripts/sync_repos.py push all` 并通过单测与零泄露审计。

| 方向代号                                 | 分配算力端                             | 探索维度                                  | 相对 `L8`（`wmp30` 基线，`tracking=1.5/0.7, stand_still=-0.35` 锁定）的精确改动                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 核心验证假设                                                                                                                     |
| ---------------------------------------- | -------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| **`D1_amp_stair30`**             | **Colab T4** (`2048` envs)     | **AMP 30 维爬楼先验**               | 扩展 [`synthesize_a1_procedural_omni`](<file:///home/qyw/Graduation%20project/graduation/rl/amp.py#L216-L308>)（通过新增 `--amp-motion-set a1_procedural_stair_omni`）：① 补入 `±0.30 m/s` 慢速高抬腿（`lift=0.12 m`）；② 用闭式 IK 合成 `stair_up_slow / stair_up_med / stair_down_med`（前后足支撑高度差 `Δz = ±0.08~0.11 m`、摆动净空 **`lift = 0.145 m`**、真实非零 `vz = ±0.16 m/s` 与 `wx/wy` 起伏包络）；设 `amp_obs_noise_std = 0.03`                                                               | 纯靠含上下台阶高抬腿与真实 `vz` 分布的 30 维专家库，即可解除平地判别器对爬楼的压制并把摆幅拉回 `13+ cm`                      |
| **`D2_lookahead_l1_swing`**      | **本地 5060 Ti** (`4096` envs) | **前瞻线性抬腿 + 防踢立面**         | 新增 `swing_clearance_mode = "l1_lookahead"`：沿水平足速单位方向（低速时退化为机身朝向）采样脚下、`+0.06 m`、`+0.12 m` 三点地形高度最大值 `z_ref`，计算单边 L1 缺口 `Σ max(0.115 - (z_foot - z_ref - 0.02), 0) * v_xy`，设 `swing_clearance = -1.5`，并开启软化绊脚惩罚 `stumble = -0.10`                                                                                                                                                                                                                                   | 消除平方项小缺口梯度消失与垂直采样盲区，逼迫摆动足在距台阶立面 `6~12 cm` 处提前抬高至 `11.5 cm` 以上                         |
| **`D3_climb_unshackle_airtime`** | **本地 5060 Ti** (`4096` envs) | **爬楼惩罚松绑 + A1 滞空跨幅**      | **零涨追踪分（仍锁定 `1.5/0.7`）**！① 从惩罚端释放爬升与顺坡抬头自由度：`lin_vel_z: -1.5 → -0.4`、`base_height: -1.0 → -0.4`、`orientation: -0.2 → -0.08`；② 在 `himloco.py` 挂载修复了 ANYmal `0.5s` Bug 的 **A1 专属滞空奖励 `_reward_feet_air_time`（`air_time_target = 0.24 s, scale = +0.25`）** + 基础 L1 `swing_clearance = -1.2 (target=0.11)`                                                                                                                                                  | 解除 `6×` 过严垂向/俯仰夹击，同时把 `3.41 Hz` 短碎步拉回 `2.1~2.3 Hz` 长跨步（`13~15 cm`），一步跨上台阶踏面            |
| **`D4_curriculum_outbound`**     | **Colab T4** (`2048` envs)     | **课程防雪崩清零 + 整回合单向推进** | 搭载基础 L1 `swing_clearance = -1.2 (target=0.11)` + `lin_vel_z = -0.5`（锁定 `tracking=1.5/0.7`）：① `curriculum_init_x: 0.2 → 0.4`；② 粗糙地形训练 `resampling_time: 10.0 → 20.0 s`（消除第 10 秒中途随机反号折返回原点的误降级！跨环境仍 100% 覆盖前/后/侧/转向）；③ `_update_terrain_curriculum` 增加保护：当回合理论指令位移 `< 4.2 m` 时禁止触发 `move_down`                                                                                                                                                    | 彻底消灭前 250 轮 `StairsUp` 跌至 `0.029` 的雪崩误降级与听话倒车降级死锁，释放真实楼梯晋级速度                               |
| **`D5_long_multiscale_shim`**    | **Colab T4** (`2048` envs)     | **S-HIM 长时程多尺度脉冲估计器**    | 搭载轻度解锁底盘（`wmp30` + L1 `swing_clearance=-1.2` + `lin_vel_z=-0.5`，锁定 `tracking=1.5/0.7`），升级 [`SHIM`](<file:///home/qyw/Graduation%20project/graduation/methods/s_him/policy.py#L45-L114>) 估计器：① `history: 6 → 12`（`240 ms` 覆盖前后腿跨阶全周期，放宽 CLI `history` 上限至 `16`）；② `estimator_width: 64 → 128`；③ `GRSN.beta` 异质初始化 `linspace(-0.5, 2.2, width)`（快慢双尺度半衰期 `15~130 ms`）；④ `estimate` 头拼接 `[S_T, mean(S_{1:T})]`（纯二值脉冲累加 AC，零新增 MAC） | 解决 `120 ms / 64-bit` 瞬时遗忘瓶颈，让前脚碰阶后的台阶高度隐状态稳定保持到后脚提膝登阶                                        |
| **`D6_reflex_synergy_allstar`**  | **本地 5060 Ti** (`4096` envs) | **脉冲快反射通路 + 多维协同种子**   | 融合最互补机制（`a1_procedural_stair_omni` `wmp30` + 前瞻 L1 `swing_clearance=-1.5` + `lin_vel_z=-0.5, base_height=-0.5, stumble=-0.10` + `init_x=0.4, resampling=20s`，**依然严格锁定 `tracking=1.5/0.7`**），并开启 **`--actor-intra-feedback` + 12 维一步关节受阻残差直连** `q_err = (q_default + 0.25 * a_{t-1}) - q_t`（纯由 45D 盲观测内部计算，零特权信息）                                                                                                                                             | 兼顾顺滑步态、台阶前瞻抬腿、无死锁课程与毫秒级触阶提膝反射，直接作为冲击 `StairsUp@2000 >= 3.5` 乃至 `5000` 轮终局的头号种子 |

---

## 三、双端并行排程、可比性与两级硬门控协议（1000 轮 / 2000 轮）

### 3.1 为什么 Colab T4（`2048 envs`）与本地 5060 Ti（`4096 envs`）门控完全同标可比？

- 在 Isaac Lab 中，无论 `num_envs = 2048` 还是 `4096`，每轮（`steps = 100 = 2.0 s`）**每个独立环境经历的物理步数与 `20 s` 回合晋级机会数 100% 严格相等**（`1000` 轮 = 每环境恰好 `100` 个回合；`2000` 轮 = 每环境恰好 `200` 个回合），且 `stratify=True`（`% 5 == 0`）保证 20 列地形高速样本占比完全一致。
- 单轮耗时与总预算：
  - **Colab Tesla T4（15 GB VRAM / 12.7 GB RAM，`--num-envs 2048 --steps 100`）**：单轮 `~6.0 s`，`1000` 轮约 **`1.65 小时`**；3 个方向初筛共约 **`5.0 小时`**（晋级方向续跑至 `2000` 轮每个 `+1.65 小时`）。
  - **本地 RTX 5060 Ti（16 GB VRAM，`--num-envs 4096 --steps 100`）**：单轮 `~9.3 s`，`1000` 轮约 **`2.55 小时`**；待当前 `L8` 在 `~03:15` 完成 `Iter 1000` 验收后，依次自动接力 `D2 → D3 → D6`（晋级者本身就是 `4096 envs` 正式规格，通过 `2000` 轮门控后可直接无缝冲刺 `5000` 轮终局！）。

### 3.2 两级自动门控规则（零重启开销：统一启动 `--iterations 2000` 配合看门狗实时拦截）

为避免 `1000` 轮停机重启丢失 `AmpReplayBuffer` 和动态 `command_ranges`，所有探索实验启动时设 `--iterations 2000`（本地头号种子 `D6` 可设 `--iterations 5000`），`--checkpoint-interval 250 --diagnostics-interval 10`，由纯 CPU 看门狗在检查点落盘瞬间精确执法：

1. **早夭熔断（`Iter 500`）**：
   - 出现 `NaN/Inf`、`actor_layer_silent_ratios > 0.25`，或 `Iter 500` 时 `StairsUp < 0.60` 且 `command_range_x` 卡在初始档未动 → 立即 `SIGINT` 终止，切入队列下一方向。
2. **第一道大考门控（`Iter 1000`，对应 `model_001000.pt`）**：
   - 纯 CPU（`CUDA_VISIBLE_DEVICES=""`）解包 `model_001000.pt` 计算五类子地形均值，并在本机（或拉取检查点回本机 CPU MuJoCo）测平地频谱、`p95` 抬脚高度与 `8/12 cm` 楼梯：
   - **未达标（`StairsUp (cols 6–11) < 1.60` 或平地动作高频崩坏 `dominant_freq > 5.0 Hz`）** → **立即发送 `SIGINT` 停止训练**，归档结果，自动启动下一方向！
   - **达标晋级（`StairsUp (cols 6–11) >= 1.60` 且对角步态健康）** → **进程不中断，无缝继续从 `1000` 轮训至 `2000` 轮！**
3. **第二道大考门控（`Iter 2000`，对应 `model_002000.pt`）**：
   - 纯 CPU 解包 `model_002000.pt` 核验 `StairsUp (cols 6–11)`：
   - **未突破 3 级（`StairsUp < 3.00`）** → **立即发送 `SIGINT` 停止训练**，归档 `1000/2000` 检查点与分析报告，切入下一方向！
   - **成功突破 3 级（`StairsUp >= 3.00`）** → **锁定为优胜主力方向！**
     - 若在**本地 `4096 envs`** 上跑出：若启动参数为 `5000` 轮则直接放行冲刺 `5000` 轮终局；
     - 若在**Colab T4 `2048 envs`** 上跑出：立即执行全套面板评测并完整同步至 Google Drive，随后将该配置提升至本地 `4096 envs` 进行 `5000` 轮正式终局训练及同条件 `B1 (HIMLoco + AMP)` 对比。

---

## 四、直接发给 Codex 的双端（本地 + Colab T4）并行研发与监督提示词

```markdown
请在 `/home/qyw/Graduation project` 工作区严格遵守 `AGENTS.md` 三仓同步与防泄露规范，自主完成 **S-HIM 六方向（`D1`–`D6`）本地 RTX 5060 Ti + Google Colab T4 双端并行探索与 1000/2000 轮双门控自动监督任务**。完整技术细节见 `docs/S-HIM六方向并行闯关实验方案_本地与Colab双端Codex版.md`。

### 一、最高红线约束（严禁违反）
1. **严禁抬高速度追踪奖励！** 所有 6 个方向必须严格锁定 `tracking_lin_vel = 1.5`、`tracking_ang_vel = 0.7`、`stand_still = -0.35`。
2. **保护当前正在本机运行的 `L8`！**
   - 先检查 `ps aux | grep bench_blind`：当前本机正在运行 `L8_shim_nlif_rough_wmp30_4096`（到 `Iter 1000` 按 `StairsUp >= 1.60` 门控判定）。
   - 在 `L8` 跑完 `Iter 1000`（或通过门控跑完 `Iter 2000`）自然结束前，**严禁占抢本机 GPU，严禁改动 `L8` 默认配置值，所有本机单测、检查点解包与 MuJoCo 评测必须加 `CUDA_VISIBLE_DEVICES=""`**。
3. **向后兼容的模块化实现 + 三仓同步闭环**：
   - 将 `D1`–`D6` 所需的全部改进（`a1_procedural_stair_omni`、`swing_clearance_mode="l1_lookahead"`、修复了 ANYmal `0.5s` 陷阱的 A1 `air_time_target=0.24`、课程低速防误降级与 `resampling_time=20.0`、估计器 `history=12 / width=128 / multiscale_beta / dual_spike_trace_readout`、Actor `proprio_error` 受阻残差直连）全部以**默认关闭/保持 `L8` 原样行为的可选参数或独立 task 配置**实现在总仓 `graduation/` 与 `scripts/bench_blind.py` 中，严禁修改 `third_party/` 或 `MyHIMLoco`；
   - 写完代码并补齐 CPU 单测后，必须执行 `python3 scripts/sync_repos.py push all`、`python3 scripts/sync_repos.py status`、`python3 scripts/sync_repos.py audit --allow-dirty` 及 `CUDA_VISIBLE_DEVICES="" PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/`（含 `repos/S-HIM` 单测）确保 100% 通过。

### 二、六方向双端并行分配（3 本地 `4096 envs` + 3 Colab T4 `2048 envs`）
- **Colab Tesla T4 端（立即启动，`--num-envs 2048 --steps 100 --seed 1 --iterations 2000 --checkpoint-interval 250 --diagnostics-interval 10`，带 `--kit_args=--/rtx/verifyDriverVersion/enabled=false` 与 `MALLOC_ARENA_MAX=2`）**：
  1. **`D1_amp_stair30`**：`wmp30` + `a1_procedural_stair_omni`（含 `±0.30 m/s` 慢速高抬腿与 IK 上下台阶 `lift=0.145 m, Δz=±0.08~0.11 m, vz/wx/wy` 真实爬升包络）+ `amp_obs_noise_std=0.03`；
  2. **`D4_curriculum_outbound`**：`wmp30` + 基础 L1 `swing_clearance=-1.2 (target=0.11)` + `lin_vel_z=-0.5` + `curriculum_init_x=0.4` + `resampling_time=20.0s` + 低速理论位移 `<4.2 m` 免 `move_down` 保护；
  3. **`D5_long_multiscale_shim`**：在轻度解锁底盘（`wmp30` + L1 `swing_clearance=-1.2` + `lin_vel_z=-0.5`）上，将脉冲估计器升级为 `history=12 (240ms), estimator_width=128`，异质 `GRSN.beta = linspace(-0.5, 2.2)`，以及 `[S_T, mean(S)]` 纯 AC 双读出。
- **本地 RTX 5060 Ti 端（先继续监督 `L8` 执行 1000/2000 门控，随后按队列无空窗接力，`--num-envs 4096 --steps 100 --seed 1 --iterations 2000 --checkpoint-interval 250 --diagnostics-interval 10`，用 `systemd-run --user --scope env MALLOC_ARENA_MAX=2` 启动）**：
  1. **`D2_lookahead_l1_swing`**：`wmp30` + 足速方向 `+0.06/+0.12 m` 三点地形最高点前瞻 L1 `swing_clearance = -1.5 (target=0.115 m)` + 软化 `stumble = -0.10`；
  2. **`D3_climb_unshackle_airtime`**：`wmp30` + 惩罚端松绑（`lin_vel_z=-0.4, base_height=-0.4, orientation=-0.08`，`tracking=1.5/0.7` 锁死不动！）+ A1 专属 `feet_air_time = +0.25 (air_time_target=0.24 s)` + 基础 L1 `swing_clearance=-1.2`；
  3. **`D6_reflex_synergy_allstar`**（可设 `--iterations 5000`）：融合 `a1_procedural_stair_omni (wmp30)` + 前瞻 L1 `swing_clearance=-1.5` + `lin_vel_z=-0.5, base_height=-0.5, stumble=-0.10` + `init_x=0.4, resampling=20s` + `--actor-intra-feedback` + 12 维一步关节受阻残差直连 `q_err = (q_default + 0.25*a_{t-1}) - q_t`。

### 三、严格两级门控与每 20~30 分钟双端自动巡检协议
1. **巡检频率与保活**：每 20~25 分钟巡检一次 Colab T4（防 90 分钟断连并增量 `rsync` 检查点至 `/content/drive/MyDrive/shim_runs/s_him_6way/`）与本地进程（零显存纯 CPU 解析 `model_*.pt`），更新双端实验进度总表到 `docs/`。
2. **两级生死线（看 `StairsUp (cols 6–11)` 子地形平均等级，绝不看全局均值）**：
   - **`Iter 500` 早停线**：若 `NaN/Inf`、死神经元 `> 0.25`，或 `StairsUp < 0.60` 且速度课程卡死初始档 -> 立即 `SIGINT` 终止，启动该端下一方向；
   - **`Iter 1000` 晋级门控（核心门槛：`StairsUp >= 1.60`）**：
     - `model_001000.pt` 写出后立即纯 CPU 计算 `StairsUp` 并跑 MuJoCo 平地 FFT + `p95` 净空 + `8/12 cm` 楼梯；
     - 若 **`StairsUp < 1.60`**（或动作主频 `> 5.0 Hz` 严重高频抖动）：**立即 `SIGINT` 停止该实验**，保存复盘数据，自动拉起队列下一个方向；
     - 若 **`StairsUp >= 1.60`**：**判定为优质方向，不中断进程继续训向 `2000` 轮！**
   - **`Iter 2000` 突破门控（核心门槛：`StairsUp >= 3.00`）**：
     - `model_002000.pt` 写出后立即核验 `StairsUp`：
     - 若 **`StairsUp < 3.00`**：**立即 `SIGINT` 停止训练**，归档结果并切入下一方向；
     - 若 **`StairsUp >= 3.00`**：标记为突破成功！在 Colab T4 上跑完 `eval_shim_panel.py`（`flat` + `stairs 0.08/0.12/0.16` + `energy`）同步回本地与 Drive 后切下一方向；在本地 `4096 envs` 上若为 `D6` 或最优配置，可继续冲刺至 `5000` 轮终局！

请现在先只读检查本机 `L8` 运行状态与 Colab 连接情况，完成 `D1`–`D6` 的向后兼容代码扩展、三仓同步与 CPU 单测，先将最新纯净 `s_him` 代码同步至 Colab 启动 `D1_amp_stair30`，同时无缝接管本机 `L8 -> D2 -> D3 -> D6` 与 Colab `D1 -> D4 -> D5` 的双端并行闯关监督闭环！
```

## 五、执行更新（2026-11-30 · 六方向全部本地）

六个方向统一在本地 RTX 5060 Ti 串行运行，每个方向 4096 环境、100 步、种子 1、上限 2000 轮。队列顺序为 **L8 → D2 → D3 → D6 → D1 → D4 → D5**。常规巡检每 **30 分钟**，硬错误与检查点门控即时处理。L8 现有进程启动时已设上限 1000，正常退出前只读监督。若原检查点通过 1000 轮门控，使用该检查点从 1000 续到 2000；这是恢复续跑，AMP 回放缓冲和动态指令范围重新构建。六个新方向从零启动，符合门控的方向从第 1000 轮在同一进程续跑。

| 实验 | 注册任务                                | 初始状态               |
| ---- | --------------------------------------- | ---------------------- |
| L8   | `s_him_a1_rough_cmdcur`               | 训练中，等待第 1000 轮 |
| D2   | `s_him_a1_d2_lookahead_l1_swing`      | 排队                   |
| D3   | `s_him_a1_d3_climb_unshackle_airtime` | 排队                   |
| D6   | `s_him_a1_d6_reflex_synergy_allstar`  | 排队                   |
| D1   | `s_him_a1_d1_amp_stair30`             | 排队                   |
| D4   | `s_him_a1_d4_curriculum_outbound`     | 排队                   |
| D5   | `s_him_a1_d5_long_multiscale_shim`    | 排队                   |

本地调度入口 `scripts/supervise_shim_directions.py`。每个实验在自身目录保存 `train.log`、`gate_events.jsonl` 和第 1000 轮 MuJoCo 实测日志。D5 的平均脉冲读出按等价的逐帧二值突触累加后取均值实现，保持可由严格二值能耗计量器计数。

**01:44 本地监督已挂接。** L8 到第 387 轮，全局等级 2.4612。第 250 轮的 StairsUp 为 0.0561；下一次常规巡检约 02:14。监督进程 PID 3197035，日志在 `runs/s-him-long/six-directions-local/supervisor.log`。S-HIM 提交 `33fd6d7`。CPU 验收为 S-HIM 55 通过、ES-WMP 29 通过 1 跳过、总仓 91 通过。总仓唯一失败是严格审计子项要求已有并行修改的 ES-WMP 工作树干净；双仓允许脏工作树的零泄露审计及 S-HIM 严格审计均通过。

**03:20 门控更新。** L8 第 1000 轮 StairsUp **1.3116**，低于 1.60，比 L7 同期约高 0.0065。平地主频 3.78 Hz，高频能量占 10.9%，四足 p95 2.35–7.00 cm，8/12 cm 均未登阶。L8 自然结束，原检查点与复测均已保留。监督进程已按队列启动 D2，继续检查第 500/1000/2000 轮。

**05:56 门控更新。** D2 第 500、750、1000 轮 StairsUp 分别为 0.1603、0.9886、**1.1400**，未达到 1.60。尽管训练子地形均值落后 L8，固定指令的 MuJoCo 实测明显改善：平地主频 2.56 Hz，四足净空 p95 为 6.89–11.92 cm，8 cm 楼梯越过两个完整踏步深度并继续推进，12 cm 仅进入第一级水平区间，均未跌倒。保留 D2 检查点用于后续复核。队列已自动接力 D3，确认跑到第 4 轮。

**08:29 门控更新。** D3 第 500、750、1000 轮 StairsUp 为 0.1334、0.9569、**1.2327**，未达到 1.60。千轮 MuJoCo 平地主频 2.56 Hz，8 cm 楼梯越过三个完整踏步深度，12 cm 未登阶，均未跌倒。队列已自动接力 D6，确认运行到第 6 轮。

**11:28 门控更新。** D6 第 500、750、1000 轮 StairsUp 分别为 1.1497、1.8088、**2.0325**，通过 1.60 门槛。千轮平地主频 2.44 Hz，高频能量占 5.9%。MuJoCo 8 cm 楼梯最大推进 7.6 个踏步深度，12 cm 约 1.0 个踏步深度，两次均未跌倒。原进程继续训练至第 2000 轮，门槛为 3.00。

**14:24 门控更新。** D6 第 2000 轮 StairsUp **2.7022**，较第 1750 轮提高 0.1131，低于 3.00，按规则结束。CPU MuJoCo 500 步回放中，8 cm 楼梯已走过台阶组并进入顶部平台，12 cm 最大推进约 0.7 个踏步深度；两次未跌倒。队列自动启动 D1。

**2026-11-30 21:00 净空模式修正。** `swing_clearance_mode="l1_lookahead"` 已从代码中删除：它把前方最高踏面当作参考地面却仍叠加 11.5 cm 抬脚目标，导致 12/16 cm 台阶要求 23.5/29.5 cm 抬脚，超出正常摆动流形。D2/D3/D6 现统一改为 `l1_dual`：平地抬 0.08 m，前方台阶只需 3 cm 余量，总需求上限 0.20 m；D2/D6 的净空权重改为 -1.0、`stumble=-0.5`。
