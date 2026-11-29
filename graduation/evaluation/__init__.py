"""Theoretical neuromorphic energy accounting, episode outcome tracking, and Pareto frontier analysis.

--- [教学导读] ---
本子包负责把“越障成功率”与“神经形态推理能耗（pJ/步、mW）”放在完全公平的学术标尺下统一度量：
- `energy.py`：45nm CMOS 标准突触能耗模型（Horowitz 2014：32-bit FP MAC = `4.6 pJ`，AC = `0.9 pJ`）；
- `episodes.py`：多并行环境跑酷首结果锁定与右删失（Right-censoring）统计；
- `stop_and_go.py`：检验事件相机在“静止零事件”黑障下世界模型记忆保持能力的四阶段测试协议；
- `pareto.py`：跨随机种子配对的成功率-能耗帕累托前沿（Pareto Front）计算与出图。
"""
