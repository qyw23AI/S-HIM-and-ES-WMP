# 面向复杂障碍环境的脉冲强化学习四足机器人运动控制（毕设总控仓）

本仓库（`Graduation project`，Python 包名 `graduation`）是毕业设计 **唯一日常开发、实验探索、训练评测运行与论文撰写总控台**。项目以 **Unitree A1** 四足机器人为载体、**NVIDIA Isaac Lab 2.3.2（Isaac Sim 5.1 / PhysX）** 为 GPU 高并发物理仿真底座，系统研究并实现两条互补的神经形态脉冲运动控制路线：

1. **路线一：`S-HIM`（Single-Stage Spiking Hybrid Internal Model，纯本体盲走越障 + 对抗运动先验 AMP）**
   - 无需任何外部相机或两阶段特权教师蒸馏，仅凭 **45 维本体感觉历史序列**，通过门控循环脉冲神经元（`GRSN`）+ Sinkhorn 原型对比互换（SwAV）单阶段自监督估计机身线速度与隐式地形响应，配合 `LIFActor`（`NLIF` 膜电位读出 / `Spike` 群体二值读出）与 `joint24` 纯关节运动学 AMP，在五类复杂盲走地形与多级双段楼梯上实现零跌倒攀爬。
2. **路线二：`ES-WMP`（Event-Spiking World Model Perception，事件相机脉冲世界模型跑酷与急停记忆锁定）**
   - 针对传统事件相机“机器人静止即无事件（致盲遗忘）”的核心瓶颈，将稠密深度世界模型（DreamerV3 RSSM + `ActorCriticWMP`）在线闭环蒸馏至 **4×4 空间网格 / 二值 SEW-OR 脉冲卷积 + 10Hz/50Hz 异步双速率 `GRSN` 脉冲世界模型**，引入空帧零脉冲门控（`event_gated_vision`）与多帧黑障训练（`E1v3`/`E3v3`），在保持跑酷跨沟/上台能力的同时实现数量级突触能耗下降（45nm CMOS 口径：MAC `4.6 pJ` vs AC `0.9 pJ`）。

> **主从三仓工作流说明**：所有日常改代码、跑实验（`runs/`）和中文笔记（`docs/`）均在本总仓完成；`repos/S-HIM` 与 `repos/ES-WMP` 仅用于通过 `python3 scripts/sync_repos.py push all` 自动剥离中文教学注释、同步保存严格符合国际会议开源标准的纯英文源码与独立 Git 历史。详见 [AGENTS.md](AGENTS.md) 与 [双开源仓库管理与同步指南](docs/双开源仓库管理与同步指南.md)。

---

## 📚 核心学习与实验文档导航（建议按序阅读）

| 阅读阶段 | 文档链接 | 核心内容与用途 |
|---|---|---|
| **① 新手入门与代码精读** | **[代码逐模块精读与实验调参教学手册](docs/代码逐模块精读与实验调参教学手册.md)** | **【必读】** 推荐阅读顺序、全张量维度速查字典、核心公式与源码逐行对照、训练日志指标诊断表、消融实验改代码实战教程 |
| **② 领域理论与文献底座** | [毕设完整知识体系、基线复现与实验设置全指南](docs/毕设完整知识体系、基线复现与实验设置全指南.md) | 66 篇文献脉络、RL/SNN/事件相机/世界模型数学基础、各基线“论文 vs 源码”深度审计 |
| **③ 本地训练与同场评测** | [本地复现、训练与同场评测实验手册 (`runbook.md`)](docs/runbook.md) | 本机 Conda 双环境（`himloco` / `wmp_lab`）冒烟、正式训练、楼梯面板评测、Stop-and-Go 记忆评测与帕累托汇总完整命令 |
| **④ 云端 / 服务器长训** | [Colab L4 / 远程服务器 / Docker 长训指南 (`remote_runbook.md`)](docs/remote_runbook.md) | 免 root Micromamba 环境一键搭建、断点续训、Google Drive 自动同步、Slurm / Docker 脚本 |
| **⑤ 路线一专项方案与实证** | [S-HIM 单阶段越障实验方案](docs/S-HIM单阶段越障实验方案.md) · [第一次大范围短训方向总结](docs/S-HIM第一次大范围短训方向总结.md) | 为什么去掉 `action_rate` 惩罚、为什么速度课程阈值设 `0.70`、为什么从 `wmp30` 切到 `joint24` AMP 的完整实证链条 |
| **⑥ 路线二专项方案与实证** | [ES-WMP 短训架构探索与奖励蒸馏方案](docs/ES-WMP短训架构探索与奖励蒸馏方案.md) | 空间网格 SCNN、二值 SEW-OR、异步双速率 GRSN、优势加权蒸馏及 v3 黑障记忆锁定的完整设计 |
| **⑦ 开源仓同步与双盲投稿** | [双开源论文仓库（S-HIM & ES-WMP）管理与同步指南](docs/双开源仓库管理与同步指南.md) | `sync_repos.py` 同步、全历史防泄密 `audit` 以及双盲会议匿名补充材料一键打包（`export-anonymous`） |
| **⑧ 文献与上游源码索引** | [Zotero 文献清单](docs/papers.md) · [版本 SHA 清单](docs/sources.json) · [执行计划](docs/plan.md) | 文献溯源与 `third_party/upstream` 18 个参考开源仓提交记录 |

---

## 🗂️ 代码目录全景图

```text
Graduation project/
├── graduation/                  # 总控仓核心 Python 包（含中英双层教学精注）
│   ├── snn/                     # 【共享脉冲底座】spike 替代梯度、GRSN 门控脉冲单元、CaReBN 归一化折叠、LIFActor / PopSANActor
│   ├── rl/                      # 【强化学习核心】微批次自适应 KL PPO (ppo.py)、Unitree A1 对抗运动先验与正运动学 (amp.py)
│   ├── sensors/                 # 【神经形态传感】深度伪亮度差分事件帧合成与解析刚体自我运动光流 (events.py)
│   ├── evaluation/              # 【统一评测标尺】45nm 突触 MAC/AC 能耗计 (energy.py)、右删失回合统计、Stop-and-Go 急停协议、帕累托前沿
│   ├── methods/                 # 【各方法模型定义】
│   │   ├── s_him/               #   ├─ S-HIM 单阶段脉冲估计器 + SwAV 原型损失 + TorchScript 融合导出
│   │   ├── es_wmp/              #   ├─ ES-WMP 多架构脉冲世界模型学生 + E0~E4/v2/v3 实验预设库 (presets.py)
│   │   ├── wmp/                 #   ├─ 冻结 DreamerV3 RSSM + ActorCriticWMP 教师与 10Hz/50Hz 分摊能耗剖析
│   │   ├── es_parkour/          #   ├─ ES-Parkour 事件脉冲跑酷基线（特权教师 + IF ResNet 学生）
│   │   ├── fully_snn/           #   └─ FullySNN 两阶段 RMA 脉冲基线与 30ms AMP 迁移对照
│   │   └── ppo_mlp/             #   └─ 纯前馈连续 ELU MLP 基线
│   ├── sim/                     # 【Isaac Lab 仿真适配】盲走粗糙地形/渐进速度课程、标准双段楼梯、WMP 视觉跑酷赛道、延迟/模糊事件相机
│   ├── experiments/             # 【训练与评测主循环】blind.py (盲走训练/评测)、event_wmp.py (在线闭环蒸馏)、parkour.py、visual_suite.py
│   └── legacy/                  # 【零仿真依赖配置注册表】8 个标准任务的地形、奖励与超参数快照及 CLI 覆盖解析器
├── scripts/                     # 命令行入口（训练、楼梯/视觉面板评测、监控、帕累托出图、主从仓同步 sync_repos.py）
├── tests/                       # 纯 CPU 快速单元测试套件（69+ 用例，覆盖算子等价性、BN 折叠、运动学与主从仓隔离审计）
├── artifacts/                   # 冻结 WMP 教师权重 (teachers/wmp-a1-15000.pt) 与历史协议验证存档
├── third_party/                 # MyHIMLoco (A1 盲走迁移)、WMP (A1 视觉迁移)、A1 动捕片段及 18 个参考上游库
└── repos/                       # 【Git 忽略的独立开源归档仓】S-HIM (包名 s_him) 与 ES-WMP (包名 es_wmp)
```

---

## ⚡ 三分钟快速上手命令

### 1. 运行纯 CPU 单元测试（无需启动 Isaac Sim，验证代码与数学契约）
```bash
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/
```

### 2. 启动 `S-HIM` 单阶段盲走越障训练与双段楼梯全向面板评测（`himloco` 环境）
```bash
# 5 轮快速冒烟测试（验证 GPU、Isaac Lab 与 AMP 数据链）
bash scripts/run_shim_exp.sh smoke-L1

# 启动 4096 环境 × 5000 轮正式训练（L1: NLIF 读出；L2: 全二值脉冲读出；B1: HIMLoco ANN 基线）
bash scripts/run_shim_exp.sh L1 --seed 1

# 对训练好的检查点执行平地四向门控 + 4cm/8cm/12cm/16cm 四档双段楼梯全面板评测
/home/qyw/miniconda3/envs/himloco/bin/python scripts/eval_shim_panel.py \
  --method s-him --checkpoint runs/s-him-long/L1_shim_nlif_rough_cmdcur_4096/model_005000.pt \
  --panel all --num-envs 16 --steps 800 --step-heights 0.04 0.08 0.12 0.16 --forward-speed 0.6 --seed 21 \
  --out runs/s-him-long/L1_shim_nlif_rough_cmdcur_4096/panel_5000.json
```

### 3. 启动 `ES-WMP` 事件世界模型在线蒸馏与 Stop-and-Go 记忆评测（`wmp_lab` 环境）
```bash
# 5 轮快速冒烟测试（验证冻结 WMP 教师加载、事件相机合成与脉冲学生反向传播）
bash scripts/run_es_wmp_exp.sh smoke-E1v3

# 启动 E1v3（空间网格 + 双速率 GRSN + 空帧零脉冲门控 + 黑障记忆锁定）训练并在结束后自动跑混合地形与急停评测
bash scripts/run_es_wmp_exp.sh E1v3 --seed 1 --eval-after
```

### 4. 将总仓代码改进一键同步至两个纯净英文开源仓
```bash
python3 scripts/sync_repos.py push all
python3 scripts/sync_repos.py audit --allow-dirty
```
