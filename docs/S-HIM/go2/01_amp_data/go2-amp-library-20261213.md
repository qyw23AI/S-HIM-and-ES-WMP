# Go2 AMP 参考动作目录

2026 年 12 月 13 日 · 17 段 · 2105 帧 · 50 Hz · 仅用于 Go2

[半速合辑](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/Go2-17.mp4) · [索引与哈希](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/index.csv) · [其他来源清单](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/other-sources.csv)

## 选择动作库

- [平地 11 段](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/flat.txt)对应原训练预设 `go2_procedural_omni`。导出的 WMP30 数据和归一化权重已与原生成器逐项核对，一致。历史验收见[平地记录](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/checks/flat.json)。
- [楼梯 6 段](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/stairs.txt)由 TrackerLab SuperMimic Go2 足端轨迹与受限逆运动学生成。步深 30 cm，周期 0.6 秒，支撑占比 60%，抬脚参数 12 cm。已做几何检查和 200 Hz 插值复核，尚未通过动力学跟踪验收。见[楼梯记录](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/checks/stairs.json)。trackerlab 目录为同六段的 19 列原始格式。
- [合并 17 段](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/all.txt)仅为候选列表。原始权重合计 16，平地 10、楼梯 6。直接一起加载时，楼梯的理论抽样概率为 37.5%。没有修改训练默认值。
- 三种列表都已实测加载 200000 对 WMP30 状态转移，原始文件每帧 49 列，四元数 XYZW，腿序 FL、FR、RL、RR。传给 `--amp-motions` 的应是各段动作文件路径，清单本身不能作为动作文件。
- 视频为运动学回放，楼梯从合辑第 40.76 秒开始。视频叠字沿用各子库独立编号。原目录未移动。

|编号|动作|帧数|权重|文件|
|---|---|---:|---:|---|
|1|慢速前进|101|1.2|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/01-forward_slow.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/01-forward_slow.mp4)|
|2|中速前进|85|1.2|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/02-forward_med.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/02-forward_med.mp4)|
|3|快速前进|73|0.8|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/03-forward_fast.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/03-forward_fast.mp4)|
|4|慢速后退|101|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/04-backward_slow.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/04-backward_slow.mp4)|
|5|中速后退|85|0.8|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/05-backward_med.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/05-backward_med.mp4)|
|6|向左横移|97|0.9|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/06-strafe_left.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/06-strafe_left.mp4)|
|7|向右横移|97|0.9|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/07-strafe_right.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/07-strafe_right.mp4)|
|8|原地左转|97|0.9|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/08-turn_left.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/08-turn_left.mp4)|
|9|原地右转|97|0.9|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/09-turn_right.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/09-turn_right.mp4)|
|10|左弧线前进|93|0.7|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/10-arc_left.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/10-arc_left.mp4)|
|11|右弧线前进|93|0.7|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/flat/11-arc_right.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/11-arc_right.mp4)|
|12|上楼6cm|181|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/stairs/12-go2_up_06cm.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/12-go2_up_06cm.mp4)|
|13|上楼8cm|181|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/stairs/13-go2_up_08cm.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/13-go2_up_08cm.mp4)|
|14|上楼10cm|181|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/stairs/14-go2_up_10cm.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/14-go2_up_10cm.mp4)|
|15|下楼6cm|181|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/stairs/15-go2_down_06cm.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/15-go2_down_06cm.mp4)|
|16|下楼8cm|181|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/stairs/16-go2_down_08cm.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/16-go2_down_08cm.mp4)|
|17|下楼10cm|181|1.0|[AMP](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/amp/stairs/17-go2_down_10cm.txt) · [预览](../../../../runs/_archive/legacy_20261213/go2-amp-library-20261213/preview/17-go2_down_10cm.mp4)|

## 其他本机素材

另索引 SuperMimic 的 amp_supermimic/data/go2 和 third_party/go2_flip_TO/datasets/go2/mocap_motions_go2 下 96 个候选文件，按 SHA-256 去重后有 59 份不同文件。含 Kine2Go、转向、跳跃、翻转、LVR 等。文件数量不代表独立动作数量。未统一验证其关节顺序、帧格式和授权条件，压缩包只含这些素材的本机路径与摘要。
