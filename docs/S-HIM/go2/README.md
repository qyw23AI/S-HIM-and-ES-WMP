# Go2 · 盲走主平台

[推进总记录](../progress.md) · [下一轮对齐实验](../progress.md#next) · [开跑前检查](../progress.md#gates) · [新旧参考池](../progress.md#amp)

[E02 主基线](03_baselines/e02_main_baselines.md) · [E00 历史 B0](03_baselines/e00_b0.md) · [E01 估计器预算](02_ann_alignment/e01_aux_budget.md) · [消融](04_ablations/ablations.md) · [全部运行](../../../runs/s_him/go2/README.md)

[实验中心](../README.md) · [任务注册](../../../graduation/legacy/config.py) · [本体](../../../graduation/legacy/s_him/go2/robot.py) · [基线](../../../graduation/legacy/s_him/go2/baselines.py) · [变体](../../../graduation/legacy/s_him/go2/ablations.py) · [共享地形与终止](../../../graduation/legacy/s_him/common/base.py) · [奖励与 PPO](../../../graduation/legacy/s_him/common/rough.py) · [AMP 生成](../../../graduation/rl/amp_motions/go2.py) · [训练流程](../../../graduation/experiments/blind.py)

历史 B0 使用 `s_him_go2_b0_reflex_climb` 和 `himloco_go2_b0_reflex_climb`。当时启用 AMP 时使用 go2_procedural_omni（旧 11 段）。[动作回放](../../../runs/_archive/legacy_20261213/a1-local-20261213-1431/go2/amp11/Go2-AMP-11.mp4)

## 原始 B0 与续训

每条续训都由同一个 S-HIM 第 2000 轮起点独立追加 100 轮，不能把两次续训算作从头训练两次。下表的 validation.json 含实际启动参数。

|方法|种子|参数|终态权重（`@2050` 中间点已按瘦身台账清理）|
|---|---|---|---|
|SHIM B0|1|[快照](../../../runs/_archive/legacy_20261213/s-him-long/b0_round/SHIM_B0_go2/config_snapshot.json)|[2000](../../../runs/_archive/legacy_20261213/s-him-long/b0_round/SHIM_B0_go2/model_002000.pt)|
|ANN B0|1|[快照](../../../runs/_archive/legacy_20261213/s-him-long/b0_round/ANN_B0_go2/config_snapshot.json)|[2000](../../../runs/_archive/legacy_20261213/s-him-long/b0_round/ANN_B0_go2/model_002000.pt)|
|legacy|1|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/legacy/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/legacy/model_002100.pt)|
|full4|1|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/full4/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/full4/model_002100.pt)|
|full20|1|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/full20/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/full20/model_002100.pt)|
|legacy|2|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/legacy/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/legacy/model_002100.pt)|
|full4|2|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/full4/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/full4/model_002100.pt)|
|full20|2|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/full20/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/full20/model_002100.pt)|
|fivepass|2|[参数](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/fivepass/validation.json)|[2100](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/fivepass/model_002100.pt)|

[种子 1 评测](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/summary.csv) · [种子 2 评测](../../../runs/_archive/legacy_20261213/aux-pilot-d8d2b2a/seed2/evaluation/summary.csv) · [对照视频](../../../runs/_archive/legacy_20261213/a1-local-20261213-1431/go2/Go2-comparison.mp4)
