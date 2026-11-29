"""Spiking neuron primitives, normalization layers, and population-coded continuous control actors.

--- [教学导读] ---
本子包是 `S-HIM` 与 `ES-WMP` 共用的神经形态计算核心层（共约 350 行核心实现），包含：
- `neurons.py`：二值脉冲阶跃函数、反正切替代梯度（Surrogate Gradient）、门控循环脉冲单元 `GRSN` 及无泄漏积分发放 `if_sequence`；
- `normalization.py`：解决 RL 训练分布漂移与推理零乘法折叠的 `CaReBN` / `tdBN`；
- `population_actor.py`：支持群体编码（Population Coding）与非脉冲膜电位读出（NLIF）的连续动作策略头。
"""
