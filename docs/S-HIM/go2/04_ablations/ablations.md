# Go2 · 消融配置

[返回 Go2](../README.md) · [主基线](../03_baselines/e02_main_baselines.md) · [消融源码](../../../../graduation/legacy/s_him/go2/ablations.py) · [全部运行](../../../../runs/s_him/go2/README.md)

|实验参数|主要改动|任务后缀|
|---|---|---|
|e03_history_h8|历史窗口 8 帧|b0_h8|
|e04_history_h12|历史窗口 12 帧|b0_h12|
|e05_stairs40|上楼梯列从 30% 提到 40%|b0_stairs40|
|e06_swing09|摆动足净空目标改为 9 cm，仅限 shim|b0_swing09|

选择其他实验时须另起运行。历史变体按原目录在全部运行中索引，配置相似不代表训练起点一致。
