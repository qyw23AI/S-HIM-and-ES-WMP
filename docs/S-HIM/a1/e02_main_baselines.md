# A1 · E02 历史对照

[返回机型页](README.md) · [当前配置](../../../graduation/legacy/s_him/a1/baselines.py) · [AMP 生成](../../../graduation/rl/amp_motions/a1.py)

这五组来自 A1。[FullySNN 两阶段](../progress.md#fully)于 12 月 14 日完成，单列为第六项。[最终适应权重](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/fully-adapt/model_005000.pt) · [同场回放结果](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261214_fullysnn_rma__fully_snn__noamp__s001/replay/summary.csv)。旧 base 触地判定与 trunk 碰撞体不匹配，复位次数不能代表摔倒率。

**12 月 14 日复测**　[原生环境与跨仿真对照](fullysnn-native-20261214.md)显示，FullySNN 在 Isaac Lab 平面能通过 14/16。原生 5 cm 低阶改为直角后，部署和教师都从 16/16 降为 0/16。当前权重只代表 RMA 项目适配版，保留旧协议结果。

|方法|种子|实际配置|权重|训练记录|
|---|---|---|---|---|
|ann|1|[快照或实参](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|[5000](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001/checkpoints/ann-off-model_005000.pt)|[报告](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001) · [曲线](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|
|ann_amp|1|[快照或实参](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|[5000](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001/checkpoints/ann-amp-model_005000.pt)|[报告](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001) · [曲线](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|
|ppo_mlp|1|[快照或实参](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|[5000](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001/checkpoints/ppo-mlp-model_005000.pt)|[报告](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001) · [曲线](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|
|shim|1|[快照或实参](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|[5000](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001/checkpoints/shim-off-model_005000.pt)|[报告](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001) · [曲线](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|
|shim_amp|1|[快照或实参](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|[5000](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001/checkpoints/shim-amp-model_005000.pt)|[报告](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001) · [曲线](../../../runs/s_him/a1/03_baselines/reflex_5k_legacy/20261213_5groups__all__s001)|
