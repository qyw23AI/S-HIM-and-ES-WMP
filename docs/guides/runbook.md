# 本地训练、消融实验与同场评测操作手册（Runbook）

> 本手册覆盖在总控仓（`/home/qyw/Graduation project`）本地 GPU（如 RTX 5060 Ti 16GB）上执行 **环境自检、冒烟测试、正式训练、楼梯/跑酷专项评测、抗干扰消融与帕累托汇总** 的全套标准命令。

---

## 一、环境自检与纯 CPU 单元测试

项目复用本机已配好的两个 Conda 环境（共享 Isaac Lab 2.3.2 / Isaac Sim 5.1.0 / PyTorch 2.7.0+cu128）：
- **`himloco`**：负责纯本体盲走路线（`S-HIM`、`HIMLoco ANN`、`FullySNN RMA`、`PPO-MLP`）及全仓单元测试；
- **`wmp_lab`**：负责外感知视觉跑酷路线（`ES-WMP`、冻结 `WMP` 教师、`ES-Parkour`、同场视觉评测）。

```bash
cd "/home/qyw/Graduation project"
HIM_PY="$HOME/miniconda3/envs/himloco/bin/python"
WMP_PY="$HOME/miniconda3/envs/wmp_lab/bin/python"

# 1. 检查物理机 GPU 与 Isaac Sim 可用性
nvidia-smi
"$HIM_PY" -c 'import torch, isaacsim; print("CUDA:", torch.cuda.is_available(), isaacsim.__file__)'

# 2. 运行全仓纯 CPU 单元测试（禁用外部 ROS pytest 插件防冲突，约 18 秒跑完 69+ 测试）
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$HIM_PY" -m pytest -q tests/
```

---

## 二、路线一：纯本体盲走越障（`S-HIM` 及三大盲走基线）

### 2.1 命名预设启动器（推荐主力方式）
`scripts/run_shim_exp.sh` 封装了三大标准对照配置（均基于五类粗糙地形 + `[-0.2, 0.2] -> [-2.0, 2.0]` 渐进速度课程 + `joint24` 对角小跑 AMP，默认规模 `4096 环境 × 100 步 × 5000 轮`）：

| 预设名 | 方法与读出架构 | 对应配置类 (`graduation/legacy/s_him/`) | 科学对照意义 |
|---|---|---|---|
| **`L1`** | **`S-HIM`（GRSN + NLIF 膜电位读出）** | `SHIMA1RoughCmdCurCfg` | 主力高性能脉冲方案（隐藏层全二值脉冲，末层连续膜电位解码） |
| **`L2`** | **`S-HIM`（GRSN + Spike 全二值群体读出）** | `SHIMA1SpikeRoughCmdCurCfg` | 极限神经形态纯脉冲输出对照（验证全二值输出性能保持率） |
| **`B1`** | **`HIMLoco`（原生连续 ELU ANN + AMP）** | `HIMLocoA1AmpRoughCmdCurCfg` | 同预算、同奖励、同 AMP 的连续神经网络上界基线 |

```bash
# 先跑 5 轮冒烟测速（自动追加 --checkpoint-interval 0 --diagnostics-interval 1）
bash scripts/run_shim_exp.sh smoke-L1

# 正式启动 5000 轮长训（支持 --resume-auto 断点续训）
bash scripts/run_shim_exp.sh L1 --seed 1 --resume-auto

# 实时汇总查看训练日志进展
"$HIM_PY" scripts/summarize_shim_run.py runs/s-him-long/L1_shim_nlif_rough_cmdcur_4096
```

### 2.2 四方法短轮次同地形横向冒烟 & 单因素消融示例
```bash
# 依次冒烟验证 ppo-mlp / fully-snn (RMA) / himloco / s-him 四种盲走方法
for method in ppo-mlp fully-snn himloco s-him; do
  "$HIM_PY" scripts/bench_blind.py "$method" --headless --num-envs 8 \
    --steps 12 --iterations 2 --out "runs/smoke_blind/$method"
done

# 关键单因素消融示例（在 L1 任务基底上通过 CLI 覆盖单个开关）：
# (a) 归一化消融：care vs tdbn vs none
"$HIM_PY" scripts/bench_blind.py s-him --task s_him_a1_rough_cmdcur --normalization tdbn \
  --num-envs 2048 --iterations 400 --headless --out runs/ablation_shim_tdbn
# (b) 去掉 SwAV 原型互换损失（仅保留速度回归）
"$HIM_PY" scripts/bench_blind.py s-him --task s_him_a1_rough_cmdcur --swap-weight 0 \
  --num-envs 2048 --iterations 400 --headless --out runs/ablation_shim_noswap
# (c) 去掉 GRSN 门控循环（退化为无门控前馈 LIF 估计器）
"$HIM_PY" scripts/bench_blind.py s-him --task s_him_a1_rough_cmdcur --estimator lif \
  --num-envs 2048 --iterations 400 --headless --out runs/ablation_shim_lif_est
```

### 2.3 盲走全面板评测、双段楼梯能耗统计、抗冲量/噪声鲁棒性与可视化回放
```bash
CKPT=runs/s-him-long/L1_shim_nlif_rough_cmdcur_4096/model_005000.pt

# 1. 全面板评测（平地前后左右转向门控 + 0.04/0.08/0.12/0.16m 四档双段五级楼梯完赛率）
"$HIM_PY" scripts/eval_shim_panel.py --method s-him --checkpoint "$CKPT" \
  --panel all --num-envs 16 --steps 800 --step-heights 0.04 0.08 0.12 0.16 \
  --forward-speed 0.6 --seed 21 --out runs/eval_L1_panel.json

# 2. 单档楼梯越障 + 45nm CMOS 理论突触能耗（MAC/AC）统计
"$HIM_PY" scripts/eval_shim_stairs.py --checkpoint "$CKPT" \
  --step-height 0.12 --num-envs 16 --steps 800 --energy --headless --out runs/eval_L1_stair12

# 3. 外部横向冲量推搡（--impulse）与陀螺仪噪声（--imu-noise）抗干扰测试
"$HIM_PY" scripts/bench_blind.py s-him --eval --energy --checkpoint "$CKPT" \
  --num-envs 32 --steps 200 --impulse 1.0 --impulse-step 50 --headless --out runs/eval_L1_impulse
"$HIM_PY" scripts/bench_blind.py s-him --eval --energy --checkpoint "$CKPT" \
  --num-envs 32 --steps 200 --imu-noise 0.15 --headless --out runs/eval_L1_imu_noise

# 4. 桌面 GUI 交互预览或录制 MP4 视频（宿主机带显示器/GPU 环境执行）
"$HIM_PY" scripts/play_shim.py --method s-him --checkpoint "$CKPT" --terrain stairs --step-height 0.12
```

---

## 三、路线二：事件相机脉冲世界模型（`ES-WMP`、`WMP` 教师与 `ES-Parkour`）

### 3.1 `ES-WMP` 命名预设矩阵（单卡 <15 GB 显存友好）
冻结 WMP 教师权重默认位于 `artifacts/teachers/wmp-a1-15000.pt`（也可通过 `scripts/freeze_wmp.py` 从原始 WMP 训练存档重新导出）。`scripts/run_es_wmp_exp.sh` 提供三代实验预设：
- **基础筛查组（400 轮）**：`E1`（空间网格 + 双速率 GRSN + NLIF）、`E2`（二值 SEW-OR + 全二值 Spike）、`E3`（无门控 LIF 记忆消融）、`E3b`（连续 GRU 记忆上界）、`E4`（紧凑 `wmp70`）、`E0`（旧全局平均池化基线）；
- **长程收敛组（`*v2`）**：`E1v2`、`E2v2`、`E3v2`、`E3bv2`、`E4v2`、`E0v2`；
- **Stop-and-Go 静止黑障记忆锁定组（`*v3`，最新推荐）**：`E1v3`（`GRSN` + 空帧零脉冲门控 + 15% 多帧黑障增强）与对照 `E3v3`（无门控 `LIF` + 相同黑障增强）。

```bash
# 1. 5 轮快速冒烟测试
bash scripts/run_es_wmp_exp.sh smoke-E1v3

# 2. 正式启动 E1v3 在线闭环蒸馏，并在训练结束后自动运行 mixed 与 stop-and-go 两项正式评测！
bash scripts/run_es_wmp_exp.sh E1v3 --seed 1 --eval-after
```

### 3.2 `ES-Parkour` 视觉脉冲基线训练与蒸馏
```bash
# 第一步：训练特权扫描点 + 航向点教师
"$WMP_PY" scripts/bench_parkour.py teacher --task es_wmp_a1_parkour \
  --headless --num-envs 64 --iterations 500 --out runs/es_parkour_teacher

# 第二步：蒸馏事件驱动 IF ResNet-18 脉冲学生
"$WMP_PY" scripts/bench_parkour.py distill --task es_wmp_a1_parkour \
  --teacher runs/es_parkour_teacher/teacher.pt \
  --headless --num-envs 64 --iterations 300 --out runs/es_parkour_student
```

---

## 四、四方法视觉赛道同场评测、故障注入与帕累托前沿出图

使用 `scripts/eval_visual.py` 在完全相同的种子、赛道、相机频率与右删失准则（`protocol_version=2`, `--purpose formal`）下横评 `wmp`、`event-spiking-wmp`、`es-parkour` 与 `s-him`：

```bash
TEACHER=artifacts/teachers/wmp-a1-15000.pt
STUDENT=runs/es-wmp-short/E1v3_es_wmp_spatial_blackout_nlif/student.pt

# 1. 标准混合地形（解析光流 + 突触能耗统计）
"$WMP_PY" scripts/eval_visual.py wmp --headless --purpose formal --terrain mixed \
  --num-envs 32 --steps 250 --flow-mode analytical --energy \
  --checkpoint "$TEACHER" --out runs/formal_eval/wmp_mixed_s1

"$WMP_PY" scripts/eval_visual.py event-spiking-wmp --headless --purpose formal --terrain mixed \
  --num-envs 32 --steps 250 --flow-mode analytical --energy \
  --checkpoint "$STUDENT" --out runs/formal_eval/eswmp_mixed_s1

# 2. Stop-and-Go 障碍前 1.6m 急停保持 25 步记忆测试（检验静止零事件下的世界模型锁存能力）
"$WMP_PY" scripts/eval_visual.py event-spiking-wmp --headless --purpose formal --terrain parkour \
  --num-envs 32 --steps 250 --flow-mode analytical --energy \
  --pause-at 15 --pause-trigger-distance 1.6 --pause-steps 25 --stop-speed 0.15 \
  --checkpoint "$STUDENT" --out runs/formal_eval/eswmp_stopgo_s1

# 3. 零状态记忆剥夺消融（--memory-control zero-state，直接量化循环记忆对越障成功率的贡献）
"$WMP_PY" scripts/eval_visual.py event-spiking-wmp --headless --purpose formal --terrain parkour \
  --num-envs 32 --steps 250 --flow-mode analytical --memory-control zero-state --energy \
  --checkpoint "$STUDENT" --out runs/formal_eval/eswmp_zerostate_s1

# 4. 传感器延迟（--delay-frames）、降帧（--frame-stride）与运动模糊（--blur）鲁棒性测试
"$WMP_PY" scripts/eval_visual.py event-spiking-wmp --headless --purpose formal --terrain mixed \
  --num-envs 32 --steps 250 --flow-mode analytical --delay-frames 1 --frame-stride 2 --blur 3 --energy \
  --checkpoint "$STUDENT" --out runs/formal_eval/eswmp_degraded_s1

# 5. 一键汇总所有正式报告，输出 runs.csv、pareto.json 及双模式帕累托前沿对比图 pareto-*.png
"$WMP_PY" scripts/summarize_experiments.py runs/formal_eval --out runs/formal_eval/summary
```
