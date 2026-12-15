# A1 · 跨机型与历史对照

[推进总记录与五组复核](../progress.md#a1) · [早期 L4、D6 与五组长训的区别](../progress.md#early)

[E02 五组历史对照](e02_main_baselines.md) · [早期粗糙地形](../../../graduation/legacy/s_him/a1/rough.py) · [早期 ANN](../../../graduation/legacy/s_him/a1/ann.py) · [二值读出](../../../graduation/legacy/s_him/a1/spike.py) · [全部运行](../../../runs/s_him/a1/README.md)

[实验中心](../README.md) · [任务注册](../../../graduation/legacy/config.py) · [本体](../../../graduation/legacy/s_him/a1/robot.py) · [基线](../../../graduation/legacy/s_him/a1/baselines.py) · [变体](../../../graduation/legacy/s_him/a1/historical.py) · [共享地形与终止](../../../graduation/legacy/s_him/common/base.py) · [奖励与 PPO](../../../graduation/legacy/s_him/common/rough.py) · [AMP 生成](../../../graduation/rl/amp_motions/a1.py) · [训练流程](../../../graduation/experiments/blind.py)

该批从头训练。两组 AMP 启用 a1_procedural_stair_omni（16 段）。[动作回放](../../../runs/_archive/legacy_20261213/a1-local-20261213-1431/amp16/A1-AMP-16.mp4)

**已知风险**　这批 A1 使用 base 判定触地，机身碰撞盒位于 trunk。[本机记录](../../../runs/_archive/legacy_20261213/a1-local-20261213-1431/pose_summary.csv)。勿从复位次数推断摔倒率。

|实验|种子 1 最终权重|
|---|---|
|ann-off|[5000](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/weights/ann-off-model_005000.pt)|
|ann-amp|[5000](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/weights/ann-amp-model_005000.pt)|
|shim-off|[5000](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/weights/shim-off-model_005000.pt)|
|shim-amp|[5000](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/weights/shim-amp-model_005000.pt)|
|ppo-mlp|[5000](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/weights/ppo-mlp-model_005000.pt)|
|FullySNN-RMA 项目适配版|[5000，适应完成](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/fully-adapt/model_005000.pt) · [两阶段验收](../progress.md#fully) · [原生复测与直角台阶诊断](fullysnn-native-20261214.md)|

[汇总](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/report/01_训练汇总.csv) · [评测](../../../runs/_archive/legacy_20261213/a1-progress-20261213-1415/replay/summary.csv) · [回放](../../../runs/_archive/legacy_20261213/a1-local-20261213-1431/A1-comparison.mp4)
