# ES-WMP 与 ES-Parkour 短训实验总览及下一阶段扩容改进交接方案

> **文档定位**：汇总截至 `2026-11-29 14:30` 在 Google Colab Tesla T4（15.0 GB VRAM / 12.7 GB RAM）上完成的全部 **`ES-WMP`（9 组受控短训与二阶段中长训）** 与 **`ES-Parkour`（严格论文复现 `P1` 完结、`P2` 推进至 `Iter 308/400` 及后续原生两阶段排程）** 实验记录、三方架构参数拆解，以及面向后续 **Codex 自主开发与扩容长训探索** 的完整可执行交接蓝图。
>
> **严苛安全与工程红线（Codex 接手必读）**：
> 1. **本机物理 GPU 保护**：本机 RTX 5060 Ti 上当前正在运行盲走长训 `L5_shim_nlif_rough_multispeed_4096`（`runs/s-him-long/L5_shim_nlif_rough_multispeed_4096`），**严禁终止本机训练进程或抢占本机 GPU**；所有本地单元测试与脚本校验必须前缀 `CUDA_VISIBLE_DEVICES=""`。
> 2. **只读保护文件**：严禁修改 `third_party/` 与 `graduation/legacy/s_him/s_him_rough_cmdcur_config.py`。
> 3. **三仓主从同步规范（见 `/home/qyw/Graduation project/AGENTS.md`）**：所有代码修改先在总仓 `/home/qyw/Graduation project` 完成（保持「学术英文 + `--- [教学导读] ---` 中文」双层注释），新增文件同步登记至 `scripts/sync_repos.py` 的 `ES_WMP_MAPS`，改动完成后必须执行 `python3 scripts/sync_repos.py push all && python3 scripts/sync_repos.py status && python3 scripts/sync_repos.py audit --allow-dirty` 及三仓 CPU 单元测试。

---

## 一、云端与本地实验资产坐标索引

| 资产类别 | 位置 / Google Drive Folder ID | 当前状态 |
|---|---|---|
| **总控仓代码** | `/home/qyw/Graduation project` | 已同步至 `repos/S-HIM` 与 `repos/ES-WMP`，`[AUDIT PASSED]` |
| **ES-WMP 短训全量归档** | Drive: `/content/drive/MyDrive/shim_runs/es_wmp_short`<br>Folder ID: `1HMUhNwaH8LhL4GJnCdGt2B4LpbMJ5n-p` | **100% 完结**：含 `WMP_teacher`, `E1`, `E1v2`, `E2v2`, `E1v3`, `E3v3`, `E3bv3`, `E0v2`, `E1v3_parkour_ft`（含 250 步与 500 步 `eval_mixed` / `eval_stop_and_go`） |
| **ES-Parkour 复现归档** | Drive: `/content/drive/MyDrive/shim_runs/es_parkour_short`<br>Folder ID: `1Qm1ApSRw0PfDWUEWG180-sZZoeJxa1pk` | **100% 完结**：`smoke_P1`、`P1`、`P2`、`T_soft`、`T_strict`、`P3_native`、`P0` 全数训练及 250/500 步 4 组评测归档 |
| **Colab 补丁与教师缓存** | Drive: `/content/drive/MyDrive/shim_cache`<br>Folder ID: `1hGRGzamcl-FFuefwd5tNwIXwiuL2t7Le` | 含 `wmp-a1-15000.pt`、`es_parkour_repro_patch.tar.gz`（ID: `1R-Da4IgGIxGC9PDf3XNyHBAo96b7RCiI`）、`run_es_parkour_campaign.sh` |
| **核心源代码入口** | `graduation/methods/es_wmp/{student.py,presets.py}`<br>`graduation/experiments/event_wmp.py`, `scripts/{train_event_wmp.py,run_es_wmp_exp.sh}`<br>`graduation/methods/es_parkour/{student.py,teacher.py,presets.py,task.py}`<br>`graduation/experiments/{parkour.py,visual_suite.py}`, `scripts/{bench_parkour.py,run_es_parkour_exp.sh,eval_visual.py}` | `eval_visual.py` 同时支持 `wmp`、`event-spiking-wmp`、`es-parkour`、`s-him` 四方同协议（`protocol_version=2`）评测 |

---

## 二、同协议 500 步（10 秒无截断）跨方法核心成绩总表

> 统一评测协议：`eval_visual.py <method> --headless --purpose formal --num-envs 32 --steps 500 --flow-mode analytical --energy --seed 1`；Stop-and-Go 追加 `--terrain parkour --pause-at 15 --pause-trigger-distance 1.6 --pause-steps 25 --stop-speed 0.15`。

### 2.1 `eval_mixed_500`（混合多地形：斜坡、上下楼梯、沟壑、深坑、侧倾、三维低矮钻杆 `crawl`）

| 方法 / 实验组 | 部署参数量 | 训程与教师 | 平均前进 (m) | 速度 RMSE (m/s) | **通关率 (`成功/完结`)** | 摔倒数 | 逐地形通关明细 | 45nm 实测能耗（严格 AC / 保守 MAC） | 较 WMP 教师节能 |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| **`WMP Teacher`**（Oracle 上界） | `11.45M` (ANN) | 15,000 轮 DreamerV3 + AMP | **`1.920`** | **`0.0691`** | **`100.0%`** (`18/18`) | **`0`** | `crawl 1/1, gap 3/3, pit 7/7, slope 2/2, stairdown 3/3, stairup 2/2` | `34.22 µJ/dec` | `1.0×` |
| **`ES-Parkour P1`**（`SEW-ADD + tdBN`） | `11.69M` (SNN+GRU) | 400 轮（同 WMP 教师，纯 Eq.8+9） | `1.780` (`92.7%`) | **`0.0949`** | **`94.4%`** (`17/18`) | **`1`** (`crawl`) | `gap 3/3, pit 7/7, roughflat 1/1, slope 2/2, stairdown 3/3, stairup 1/1, crawl 0/1` | `213.15 / 219.01 µJ/dec` *(SEW-ADD 含 `{0,1,2}`)* | `0.16×` *(更耗电 `6.4×`)* |
| **`ES-WMP E1v3`**（短训主力冠军） | **`0.64M`**（小 `18.2×`） | 400 轮（`mixed`，零帧静默 + 15% 盲区） | `1.789` (`93.2%`) | `0.0954` | `85.0%` (`17/20`) | `3` | `pit 7/7, slope 2/2, stairdown 3/3, stairup 2/2, gap 3/4, crawl 0/2` | **`0.431 / 0.700 µJ/dec`** | **`79.3×`** *(省 `98.7%`)* |
| **`ES-WMP E1v3_parkour_ft`**（二阶段） | **`0.64M`** | 800 轮（400 `mixed` + 400 `parkour`） | **`1.869`** (`97.3%`) | `0.1385` | `75.0%` (`18/24`) | `6` *(全在 `crawl`)* | 非 `crawl` **18/18 = 100%**（`gap 3/3, pit 7/7, slope 2/2, stairdown 3/3, stairup 3/3`）；`crawl 0/6` | **`0.445 / 0.713 µJ/dec`** | **`76.9×`** |
| **`ES-Parkour P2`**（`SEW-OR + tdBN`，纯二值 Eq. 10） | `11.69M` (SNN+GRU) | 400 轮（同 WMP 教师，纯二值 AC + 偏航对齐） | `1.754` (`91.4%`) | **`0.0941`** | **`85.7%`** (`18/21`) | `3` | `pit 7/7, roughflat 1/1, slope 2/2, stairdown 3/3, stairup 2/2, gap 3/4, crawl 0/2` | **`33.44 / 39.29 µJ/dec`** *(纯二值 AC 下界，比 P1 省 `5.6×`)* | **`1.02×`** *(仍比 `E1v3` 耗电 **`77.6×`**!)* |
| **`ES-Parkour P0`**（`Vanilla BN + post-IF, V_th=1.0`） | `11.69M` (SNN+GRU) | 200 轮（同 WMP 教师，朴素 BN 消融对照） | `1.944` | `0.1446` | `80.0%` (`20/25`) | `5` | `pit 7/7, roughflat 1/1, slope 2/2, stairup 3/3, gap 4/5, stairdown 3/4, crawl 0/3` | `16.89 / 22.73 µJ/dec` *(深层发放率压低至 `13%~28%`)* | `2.03×` *(仍比 `E1v3` 耗电 **`39.2×`**)* |
| **`ES-Parkour P3_native`**（原生两阶段 `Scandots → SEW-OR`） | `11.69M` (SNN+GRU) | 800 轮短训 Scandots 教师 → 400 轮学生 | `0.224` | `0.6135` | `0.0%` (`0/493`) | `493` | 短训 800 轮第一阶段 Scandots 教师自身尚未收敛（`lvl=0.30`），印证同教师 `P1/P2` 对比必要性 | `31.84 / 37.65 µJ/dec` *(独立印证 `SEW-OR` 能耗下界)* | `1.07×` |
| **`ES-Parkour P0`**（`Vanilla BN + post-IF, V_th=1.0`） | `11.69M` (SNN+GRU) | 200 轮（同 WMP 教师 + 偏航对齐） | `1.944` | `0.1446` | **`80.0%`** (`20/25`) | `5` | `pit 7/7, stairup 3/3, slope 2/2, roughflat 1/1, gap 4/5, stairdown 3/4, crawl 0/3` | **`16.89 / 22.73 µJ/dec`** *(最低发放率稀疏下界)* | **`2.03×`** *(仍比 `E1v3` 耗电 **`39.2×`**!)* |
| **`ES-Parkour P3_native`**（原生两阶段 `Scandots→SNN`） | `11.69M` (SNN+GRU) | 800 轮高程图教师 + 400 轮 `SEW-OR` 蒸馏 | `0.224` | `0.6135` | `0.0%` (`0/493`) | `493` | 800 轮短训 `Scandots` 教师仅达 `lvl=0.27` 远未收敛，印证同教师对比 (`P1/P2`) 的方法学必要性 | `31.84 / 37.65 µJ/dec` | `1.07×` |

### 2.2 `eval_stop_and_go_500`（高难跑酷 + 障碍前 `1.6 m` 急停 `25` 步盲区记忆锁存）

| 方法 / 实验组 | 平均前进 (m) | 速度 RMSE (m/s) | **通关率 (`成功/完结`)** | **摔倒数** | 全零空帧假脉冲率 `zero_frame_fr` | 45nm 实测能耗（严格 AC / 保守 MAC） |
|---|---:|---:|---:|---:|---:|---:|
| **`WMP Teacher`**（Oracle） | **`1.747`** | **`0.2214`** | `29.0%` (`18/62`) | `44` | — | `34.46 µJ/dec` |
| **`ES-Parkour P1`**（400 轮，`SEW-ADD`） | `1.546` | `0.2663` | `26.7%` (`16/60`) | `44` (`gap 0/24, parkour 0/20`) | **`40.2% ~ 65.2%`** *(静止持续空转)* | `213.18 / 219.03 µJ/dec` |
| **`ES-Parkour P2`**（400 轮，`SEW-OR` 纯二值） | `1.557` | `0.2299` | **`24.6%`** (`16/65`) | **`49`** (`gap 0/25, parkour 0/24`) | **`39.5% ~ 53.2%`** *(静止持续空转)* | **`33.54 / 39.38 µJ/dec`** |
| **`ES-Parkour P0`**（200 轮，`BatchNorm + post-IF`） | `1.522` | `0.2689` | **`20.0%`** (`12/60`) | **`48`** (`hurdle 5/7, stairup 7/9, gap 0/23, parkour 0/21`) | 稀疏但无门控 | **`17.00 / 22.84 µJ/dec`** |
| **`ES-Parkour P3_native`**（原生两阶段 `Scandots→SNN`） | `0.296` | `0.4660` | `0.0%` (`0/263`) | `263` | 800 轮高程图教师未收敛 | `32.15 / 37.95 µJ/dec` |
| **`ES-Parkour P0`**（200 轮，朴素 `BN + post-IF`） | `1.522` | `0.2689` | **`20.0%`** (`12/60`) | **`48`** (`hurdle 5/7, stairup 7/9, gap 0/23, parkour 0/21`) | 深层稀疏（`13%~28%`） | `17.00 / 22.84 µJ/dec` |
| **`ES-Parkour P3_native`**（800 轮 Scandots 教师） | `0.296` | `0.4660` | `0.0%` (`0/263`) | `263` | — | `32.15 / 37.95 µJ/dec` |
| **`ES-WMP E1v3`**（400 轮） | `1.605` | `0.2241` | `25.8%` (`16/62`) | `46` | **`0.00%`** *(真事件静默)* | `0.457 / 0.724 µJ/dec` |
| **`ES-WMP E1v3_parkour_ft`**（800 轮） | **`1.668`** | `0.2771` | **`30.8%` (`16/52`) ★ 超越教师与 P1** | **`36` ★ 少摔 8 次** | **`0.00%`** *(真事件静默)* | **`0.451 / 0.719 µJ/dec`** |

### 2.3 `ES-WMP` 内部 8 组短训消融关键结论速览（`250` 步同合约，详见 `docs/ES-WMP第一次短训实验总结与长训方向确定.md`）
1. **训练引擎代差（`E1 → E1v2`）**：轨迹级 DAgger（`--dagger-mode env`）+ 分块 BPTT 优化器步进（`--step-per-chunk`，`rollout_steps=60, bptt_steps=20`）+ `prop_memory_width: 64→192` + `num_envs=256`，直接将混合通关率从 `4.7%` 拉升至 **`85.7%`（18.4× 跃升）**。
2. **三向世界记忆单变量消融（`E1v3 GRSN` vs `E3bv3 GRU` vs `E3v3 无门控 LIF`）**：
   - `E1v3 (GRSN)`：`eval_mixed = 83.3%`、`eval_stop_and_go = 21.7%`、`0.436 µJ/dec`；
   - `E3bv3 (浮点 GRU)`：`eval_mixed = 77.8%`、`eval_stop_and_go = 17.4%`、`0.810 µJ/dec`（耗电 `1.86×` 且精度更低）；
   - `E3v3 (无门控 LIF)`：`eval_mixed = 57.1%`（暴跌 `-26.2%`），证实遗忘门对长时障碍记忆的决定性作用。
3. **视觉与读出消融（`E1v3 Spatial(T=2)+NLIF` vs `E2v2 SEW-OR(T=4)+All-Spike` vs `E0v2 Legacy AvgPool`）**：
   - `E2v2` 混合通关率 `75.0%`、能耗 `1.781 µJ/dec`（比 `E1v3` 高 `4.08×`）；
   - `E0v2`（全局平均池化 + 单频 50Hz）在 `Stop-and-Go` 直接崩溃至 `5.0%`（`E1v3` 为 `21.7%`）。
4. **`v3` 零事件门控 + 多帧黑障增强（`E1v2 → E1v3`）**：将零事件帧假脉冲从 `22.46%` 彻底归零至 **`0.00%`**，动作误差降至 `0.0475`，能耗再降 `21%`。

---

## 三、`ES-Parkour` 严格论文复现工程改造记录与关键发现

### 3.1 代码严格对齐原论文（ICME 2025, `arXiv:2503.09985v2`）
- **学生模型**（`graduation/methods/es_parkour/student.py`）：
  - 完整复现 Table III 参数量：**`11.17M` Spiking ResNet-18**（`base=64`, `T=4` 硬重置 IF）+ **`0.26M` `GRUCell(556→128) + direction`** + **`0.26M` 3 层脉冲 IF-MLP `[512, 256, 128]→12`（`T=4`）**，总计 `11,693,581` 参数；
  - 新增 `static_stem=True` 与 `static_actor_first=True`：单帧事件与状态仅执行 1 次首层卷积/线性映射后广播至 `T=4`，数学输出与梯度 100% 等价（由 `tests/test_es_parkour_repro.py` 验证），训练提速近 `4×` 并严格对齐原论文 Eq. (10) 首层 $\text{FLOP}_1^{\text{SNNConv}}$；
  - 新增 `residual="sew-or"`（严格二值逻辑或门 $A + B - AB \in \{0, 1\}$），使 `es_spike_inputs()` 将全部 `blocks.0..7` 卷积层 100% 计入 `0.9 pJ` 纯加法 AC。
- **教师与蒸馏流程**（`teacher.py`, `parkour.py`, `presets.py`, `bench_parkour.py`, `run_es_parkour_exp.sh`, `sim/wmp.py`）：
  - 支持 **同教师对比**（`P1`/`P2`/`P0` 对接 `FrozenWMP`）与 **原生两阶段全自包含**（`T_soft → T_strict` 高程图 PPO 教师 + `minimal_camera=True` 提速 $\to$ `P3_native` 蒸馏）；
  - **重要在线诊断修复（`P1 → P2` 热更新验证）**：`P1` 在 `Iter 150→165` 纯自驾切换瞬间暴露出 `es_wmp_a1_mixed` 上 `heading_error`（$[-\pi, +\pi]$ 全局偏角）与 `WMP` 教师实际消费的第 9 维偏航通道 `local[:, 8:9]`（$[-0.25, +0.25]$）不对齐导致的 `yaw_mse=3.35` / `grad_norm=29` 冲击。对照上游源码 `extreme-parkour/on_policy_runner.py:262` 修复为 `use_stripped_yaw=(wmp_teacher is not None and waypoints is None)` 后，`P2` 在 `Iter 160` 切换瞬间 `yaw_mse` 保持 `0.0027`（下降 `1,000×`）、`grad_norm = 0.38`（平滑 `60×`），`Iter 303` 地形课程难度即达 **`1.445`**（已超 `P1` 400 轮终点 `1.305`）！

---

## 四、核心瓶颈诊断：三方参数量拆解与 `ES-WMP` 为何必须扩容

直接对比 **`WMP` 原版权重（`wmp-a1-15000.pt`）**、**`ES-Parkour`（`P1/P2`）** 与 **短训 `ES-WMP (E1v3)`** 的逐模块真实参数：

| 模块 | 原版 `WMP`（部署 `11.45M`） | `ES-Parkour`（部署 `11.69M`） | 短训 `ES-WMP E1v3`（部署 `0.64M`） | 瓶颈定位 |
|---|---|---|---|---|
| **视觉卷积骨干** | 4 层 `4×4` 步长 2 CNN<br>`32→64→128→256`（`4×4` 网格）<br>**`689.6K`** | 18 层 Spiking ResNet-18<br>`64→128→256→512`（全局池化）<br>**`11.17M`** | 4 层 `3×3` 步长 2 LIF-CNN<br>`16→32→64→64`（`4×4` 网格）<br>**`60.4K`** | **瓶颈 ①**：拓扑对齐 `WMP`，但通道比 `WMP` 窄了 **`11.4×`**，10 地形细粒度几何表达力偏紧 |
| **视觉-记忆映射** | 直接接入 `RSSM`（4096 维） | 全局池化 `512` 维直入 `GRU` | `vis_proj(1024→256)` **`262.1K`** | 若直接拓宽到 `256` 通道且保留 `4×4×256=4096`，`vis_proj(4096→512)` 将占 `2.10M`（需用 `1×1` 脉冲降维或空间池化优化） |
| **世界模型记忆** | `encoder._mlp` (`4.24M`) + `RSSM(deter=512, stoch=32×32)` (`6.33M`) | 浮点 `GRUCell(556→128)` (`263.6K`) | 10 Hz `GRSN(256)` + `wm_head(32)`<br>**`152.4K`** | **瓶颈 ②**：`GRSN=256` 仅原版 `WMP dyn_deter=512` 的一半 |
| **本体历史分支** | `history_encoder [256,128]→35` (`91.4K`) | 无 | 50 Hz `GRSN(192)` + `prop_head(35)` (`89.7K`) | **容量充足**（与 `WMP` 1:1 匹配） |
| **动作控制头** | ELU MLP `[256,128,64]→12` (`60.1K`) | 3 层 IF-MLP `[512,256,128]→12` (`256.7K`) | `LIFActor [256,128]` + `P=10` NLIF (`78.2K`) | **容量充足**（略大于 `WMP` Actor） |

**核心洞察**：
- `E1v3` 的本体分支 (`89.7K`) 与脉冲控制头 (`78.2K`) 已完全对齐原版 `WMP`（`91.4K + 60.1K`），**不需要盲目膨胀**；
- `E1v3` 在 `eval_mixed_500` 上比 `ES-Parkour P1` 低 `9.4%`（`85.0%` vs `94.4%`）且 `crawl` 表现为 `0/2`，根本原因是 **视觉卷积宽度仅 `60.4K`（为原版 `WMP` 的 `1/11.4`）+ 世界记忆 `GRSN=256`（为 `WMP dyn_deter` 的 `1/2`）**；
- 得益于 **10 Hz/50 Hz 异步双速率分摊（视觉与世界模型每 5 步仅运行 1 次）+ 二值脉冲 `0.9 pJ` AC + 真事件空帧静默**，即使将视觉与 `GRSN` 扩容至原版 `WMP` 级别，45nm 能耗仍仅有约 **`0.7 ~ 1.4 µJ/dec`**（依然比 `WMP` 省 **`25~50×`**，比 `ES-Parkour` 低一个数量级以上）！

---

## 五、面向下一阶段（Codex 接手）的 `ES-WMP` 扩容与算法改进方案（`E1v4` 系列）

### 5.1 架构扩容梯度（CPU `SynapticMeter` 实测参数与初始能耗估算）

| 建议预设名 | 视觉通道 `channels` | 世界记忆 `GRSN` | 本体 `GRSN` | 部署参数量 | 实测 `SynapticMeter` 能耗预估（严格 AC / 保守 MAC） | 定位与目标 |
|---|---|---:|---:|---:|---|---|
| `E1v3`（当前短训基线） | `[16, 32, 64, 64]` (`60K`) | `256` | `192` | `0.64M` | 实测 `0.431 / 0.700 µJ/dec` | 极致轻量化参考点 |
| **`E1v4_M`**（首选均衡扩容） | **`[32, 64, 128, 128]`** (`241K`, `4×` 视觉) | **`384`** | `192` | **`1.52M`**（仍比 `WMP`/`P1` 小 `7.5×`） | 预估训后 **`~0.65 / 1.15 µJ/dec`**（比 `WMP` 省 **`30~50×`**） | 显存与吞吐极佳，Colab T4 (`num_envs=256`) 与本机 5060 Ti (`num_envs=512`) 均可高速跑 |
| **`E1v4_L`**（满血对标 `WMP` 容量） | **`[32, 64, 128, 256]`** (`388K` 3×3 / `690K` 4×4) | **`512`**（对齐 `dyn_deter`） | `256` | **`3.28M`**（若加 `1×1` 脉冲降维则 **`~1.8M`**） | 预估训后 **`~0.90 / 1.45 µJ/dec`**（比 `WMP` 省 **`24~38×`**） | 冲击 **`eval_mixed_500 ≥ 95%`（含 `crawl 100%`）** 与 `Stop-and-Go` 全场第一 |

### 5.2 值得 Codex 优先实现的 4 项定向结构/训练改进
1. **视觉瓶颈压缩（`vis_bottleneck` / `1×1` 脉冲卷积降维）**：
   - 在 `EventSpikingWMP`（`graduation/methods/es_wmp/student.py`）中，当 `channels[-1] = 256` 且 `spatial_grid = 4` 时，`4×4×256 = 4096` 直接接 `Linear(4096, 512)` 会产生 `2.10M` 稠密权重；
   - 改进方案：在 `spatial` 末层后增加一层 `1×1` 二值脉冲卷积（`256 → 64`，`LIF` 激活，仅 `16K` 参数）再展平为 `4×4×64 = 1024` 接 `vis_proj(1024 → 512)`（`524K` 参数），既完整保留前 4 层 `32→64→128→256` 的强视觉特征抽取能力，又省掉 `1.56M` 冗余全连接参数且全程保持纯 `{0, 1}` AC！
2. **双尺度空间池化（专攻 `crawl` 头顶横梁 + `gap` 脚前边缘）**：
   - 当前 `spatial_grid = 4` 把 `64×64` 均匀分成 4×4 格子；可以尝试 `spatial_grid=4` 之外保留 **垂直 4 行精细特征或 `4×4` + `2×2` 金字塔脉冲拼接**（或直接测试 `channels=[32,64,128,256]` 在 `4×4` 下是否已足够识别 `crawl` 横梁，先做最小变量实验再加复杂度！）。
3. **残差脉冲主干轻量升级（可选对照 `E1v4_res`）**：
   - `E2v2` 之所以耗电 `4×`，是因为同时开了 `SEW-OR` + `T_vis=4` + `All-Spike Actor`；如果保留 `E1v3` 的 `T_vis=2` + `NLIF Actor` + `event_gated_vision=True`，仅在深层后两阶段（`64→128→256`）引入 2 个轻量 `SEWOrBlock`（严格 `{0, 1}` 纯二值残差），可作为 `E1v4_M/L` 的强力架构对照。
4. **防遗忘全地形课程与难样本加权蒸馏（解决 `crawl` 与 `gap` 短板）**：
   - **严禁再用纯 `parkour` 单赛道精调覆盖全地形模型**（已证实会导致 `crawl 0/6` 遗忘）；
   - 统一在 `es_wmp_a1_mixed` 上单阶段长训（`800 → 1500` 轮），将盲区增强调至 `event_dropout_prob=0.18~0.20, event_dropout_ticks=4`（覆盖 `0.4s` 静止黑障），并可探索在 `event_wmp.py` 中对 `crawl` / `gap` / 高摔倒风险状态施加轻量蒸馏损失加权（如 `1.5×`~`2.0×`），在 400 轮短训即验证能否让 `crawl` 从 `0/2` 提升至 `100%`。

---

## 六、Codex 接手后的第一步操作清单（Step-by-Step）

### Step 1：先汇总 Colab 后台正在跑完的 `ES-Parkour` 剩余结果（`P2` / `P3_native` / `P0`）
当前 Colab 后台任务正在自动跑 `P2 (Iter 308/400 → 400 + 评测) → T_soft → T_strict → P3_native → P0`，产物实时同步至 Drive `1Qm1ApSRw0PfDWUEWG180-sZZoeJxa1pk`：
```bash
# 查看 Drive 中 ES-Parkour 全部结果与状态
gdrive readonly ls 1Qm1ApSRw0PfDWUEWG180-sZZoeJxa1pk --max 50
# 下载最新 campaign_status.json 与各组 eval_*_500.json 补全本文第二章表格
```
> **关键核验指标**：
> - `P2`（`SEW-OR + tdBN`）的 `eval_mixed_500`、`eval_stop_and_go_500` 与 **Eq. 10 纯二值 AC 能耗下界**；
> - `P3_native`（原生两阶段 `Scandots ANN Teacher → ESStudent`）在 `parkour` 上的通关率，以及在 `eval_mixed_500` 上 `crawl` 地形的表现（验证 2.5D 高程图教师的三维悬空盲区）；
> - `P0`（朴素 `BatchNorm + post-IF, V_th=1.0`）的深层发放率与 `visual_response` 消融证据。

### Step 2：在总仓实现 `E1v4_M` / `E1v4_L` 扩容预设与 `1×1` 脉冲降维（先做 400 轮受控短训对比）
1. 在 `graduation/methods/es_wmp/presets.py` 中新增 `E1v4_M`（`channels=[32,64,128,128], memory_width=384, prop_memory_width=192`）与 `E1v4_L`（`channels=[32,64,128,256], memory_width=512, prop_memory_width=256`，可配合可选 `vis_bottleneck_channels=64` 选项）；
2. 同步更新 `scripts/run_es_wmp_exp.sh` 预设白名单与单元测试 `tests/test_es_wmp_variants.py`（验证 `fused()` 折叠零误差与 `SynapticMeter` 全层二值 AC 校验）；
3. 执行三仓强制闭环：
   ```bash
   cd "/home/qyw/Graduation project"
   python3 scripts/sync_repos.py push all
   python3 scripts/sync_repos.py status
   python3 scripts/sync_repos.py audit --allow-dirty
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/
   (cd repos/S-HIM && CUDA_VISIBLE_DEVICES="" PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/)
   (cd repos/ES-WMP && CUDA_VISIBLE_DEVICES="" PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/wmp_lab/bin/python -m pytest -q tests/)
   ```
4. 先在 Colab T4（或待本机 `L5` 结束后的 RTX 5060 Ti）上用 **完全相同的 400 轮预算** 跑 `E1v4_M` 与 `E1v4_L` + `500` 步双评测，与 `E1v3`（`85.0%` / `0.431 µJ`）及 `ES-Parkour P1/P2`（`94.4%`）画出完整 **精度-能耗-参数量 Pareto 前沿**。

### Step 3：锁定终极胜出架构，在本机 RTX 5060 Ti 启动 `1,500` 轮正式长训与论文级多维度评测
待本机 `L5` 盲走实验结束后，对 `E1v4_M` / `E1v4_L` 中胜出者执行单阶段全地形 `1,500` 轮长训（`num_envs=512, rollout_steps=60, bptt_steps=20, warmup=60, dagger=240, event_dropout_prob=0.20, event_dropout_ticks=4`），并在 `seed ∈ {1, 2, 3}` 下完成 `eval_mixed_500`、`eval_stop_and_go_500`、`--mask-events-on-pause`、`--memory-control zero-state`、`--delay-frames {1,2}`、`--blur {3,5}` 全套论文评测表。
