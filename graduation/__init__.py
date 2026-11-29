"""Unitree A1 spiking reinforcement learning and world-model distillation research suite.

--- [教学导读与代码阅读地图] ---
欢迎阅读本毕业设计（面向复杂障碍环境的脉冲强化学习四足机器人运动控制）总控代码库 `graduation`！

【建议的新手精读顺序（由浅入深）】
1. 脉冲基础层（`graduation/snn/`）：
   - `neurons.py`：脉冲发放函数 `spike()`（前向阶跃 + 反正切替代梯度）与门控循环脉冲神经元 `GRSN`。
   - `normalization.py`：专为非平稳强化学习/在线蒸馏设计的 `CaReBN` 置信度加权归一化与无损推理折叠 `fuse()`。
   - `population_actor.py`：把离散脉冲转化为高精度连续关节力矩/位置目标的 `LIFActor`（含 `spike` / `nlif` / `linear` 三种读出模式）与 `PopSANActor`。
2. 强化学习与能耗评测底座（`graduation/rl/` & `graduation/evaluation/`）：
   - `rl/ppo.py`：支持自适应 KL 学习率调节与显存微批次累加（Microbatching）的 PPO 核心。
   - `rl/amp.py`：对抗运动先验（AMP）数据集、正运动学足端解算与判别器梯度惩罚（WGAN-GP / LSGAN）。
   - `evaluation/energy.py`：神经形态突触能耗统计器 `SynapticMeter`（区分稠密乘法累加 MAC 4.6 pJ 与稀疏脉冲累加 AC 0.9 pJ）。
3. 两大核心创新方法（`graduation/methods/` & `graduation/experiments/`）：
   - 路线一（纯本体盲走越障）：`methods/s_him/policy.py` + `experiments/blind.py`（单阶段 S-HIM）。
   - 路线二（事件相机世界模型跑酷）：`methods/es_wmp/student.py` + `methods/es_wmp/presets.py` + `experiments/event_wmp.py`（ES-WMP）。
"""
