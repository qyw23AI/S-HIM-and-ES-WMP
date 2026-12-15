# AMP 数据与训练任务总索引

**先查[任务默认值](docs/amp/tasks.csv)，再查[池内动作及权重](docs/amp/pools.csv)。** 要回答“这次究竟使用了什么”，打开实验目录里的 `amp_manifest.json`。旧实验查[历史证据](docs/amp/history.csv)。所有仓库的原始文件、SHA256、重复关系与来源见[全局文件索引](docs/amp/all.csv)。

[本次验收与版本差异](docs/amp/acceptance.md) · [新池实际加载清单](runs/s_him/go2/01_amp_data/pool_acceptance/20261213_omni15_vs_proc11__accept/new/amp_manifest.json)

**表格以当时本机工作区为准。** 干净检出时 WMP 的 GoGo 池为 4 段，TrackerLab 单边桥为专用 3 段。本机相应为 6 段和 5 段。仿真控制另有一个未入库的 20000 轮回放包。这些差异来自原有本地变更，换机时先看实验清单和配置。

## Go2 SuperMimic 11 段定版池

新实验显式传入 `--amp on --amp-motion-set go2_supermimic_v1`。保留历史默认值，续训先核对旧清单。使用 [11 段数据](graduation/rl/amp_motions/go2_supermimic_v1) 和 [选段记录](docs/S-HIM/go2/01_amp_data/go2_supermimic_v1.json)，记录中路径相对交付包内同名目录。50 Hz，FL、FR、RL、RR，加载为 wmp30。平地慢中快三档前进、后退、左右横移共 70%，上楼 6、10、14 cm 共 20%，下楼 6、10 cm 共 10%，组内等分。

U03 保留候选第 0–90 帧，首尾相隔 1.80 秒，按稳定片段例外入选。右前脚立面接触最长 20 毫秒，无连续撞阶。四足连续支撑覆盖两级，低于原三级要求，原整程也未达到终点。该段仅用于步态参考。

## 按仓库查

路径均相对各自仓库。总仓表中的 S-HIM 与 ES-WMP 同时覆盖总仓对应的方法。相同内容跨仓保留，部署不依赖另一个工作树。

| 仓库与入口 | 默认参考动作 | 需要注意 |
|---|---|---|
| [毕设总仓](docs/amp/tasks.csv) / [S-HIM](repos/S-HIM/AMP_README.md) 的 Go2 盲走 | 启用 AMP 时默认 `go2_omni_stairs_v1` | 同时适用于 ANN、S-HIM、PPO-MLP、FullySNN 的 Go2 对照。显式关闭 AMP 仍然生效 |
| 同上，A1 | B0 使用 `a1_procedural_stair_omni` 16 段，历史变体按任务查 | 专用 `bench_fully_snn_amp.py` 用作者 A1 文件池，与 Go2 分开 |
| [ES-WMP](repos/ES-WMP/AMP_README.md) | 视觉学生与地形教师训练不使用 AMP 奖励 | 冻结 WMP 教师初始化可读取 A1 文件 |
| [MyHIMLoco](../MyHIMLoco/AMP_README.md) | 本地 Isaac Lab 注册任务均未启用 AMP | 自带人形示例数据不属于这些任务 |
| [WMP](../WMP/AMP_README.md) | A1、WBL 各 4 段，GoGo 默认 6 段，走转子集 4 段 | 续训会读取检查点里的 runner 配置 |
| [SuperMimic](../supermimic/AMP_README.md) | TrackerLab 分任务加载 train.json 或显式训练子集 | 单边桥默认沿用梅花桩顺拐与对角跑 5 段。专用桥面 3 段仍为候选 |
| [仿真控制](../robocon2027_sim_control/AMP_README.md) | 部署配方附带的回放片段、独立采集的策略轨迹 | 归档片段不能证明训练抽样权重 |

## Go2 毕设实验

| 动作 | 数量 | 理论概率 | 固定种子 1 预加载 200,000 对经验 |
|---|---:|---:|---:|
| 前进 3、后退 2、横移 2、原地左右转 2 | 9 | 50% | 100,140 |
| 上 6、8、10 cm 台阶 | 3 | 35% | 69,898 |
| 下 6、8、10 cm 台阶 | 3 | 15% | 29,962 |

平地各片段的原权重除以 8.6 后乘以 0.5。上、下楼分别按三个高度等分。左右弧线前进仅从新参考池移除，速度指令和地形比例不变。历史 11 段可用 `--amp-motion-set go2_procedural_omni` 复现。仅当 AMP 开启时加载动作。普通入口的 `--amp-motions` 显式文件列表优先，受管入口只接受已核验的同机型预设。

楼梯片段来自 TrackerLab SuperMimic 运动学逆解，50 Hz、步深 30 cm、速度 0.5 m/s。检查过几何和插值，尚无动力学跟踪成功率。6 段文件随代码发布，运行无需依赖 runs 目录。[来源及几何记录](runs/_archive/legacy_20261213/go2-trackerlab-stairs-1213/manifest.json)和[旧 17 段候选合集](runs/_archive/legacy_20261213/go2-amp-library-20261213/README.md)仅在本机归档。MuJoCo 的 `--amp-live` 默认播放新版，`--amp-legacy` 选择历史版；平地吊架动力学检查排除楼梯。

## 核对一次训练

1. 核对实验机型、任务名、AMP 开关、命令行覆盖与检查点。预设表示默认值。只读预检示例见下。
2. 启动后查 `[AMP]` 和同目录 `amp_manifest.json`。其中 clips 逐项保留重复引用、哈希、帧数、概率。S-HIM 哈希对应规范化后的帧，文件另记 file_sha256。TrackerLab 在筛掉无效时间窗后按剩余窗口数计权。预加载次数表示抽出的状态对数，不代表策略实际通过楼梯的比例。
3. 续训时池改变或原池未知会告警并记录。目录旁证无法单独证明某个旧检查点的来源。旧记录保存在 amp_history，机型不兼容、文件缺失或训练器原有的结构检查失败仍会停止。
4. 对照实验固定相同机型、池版本、AMP 参数与采样策略。更换数据池后保留更换轮次，不直接拼接为同一配置的学习曲线。

```bash
python scripts/train_shim.py --robot go2 --experiment e02_main_baselines --method shim --amp on --seed 1 --iterations 100 --dry-run --repeat
```

## 历史证据如何读

| evidence | 含义 |
|---|---|
| receipt | 新版加载清单，含动作哈希。核查实验是否真的开跑还要看迭代日志 |
| runtime_config / run_args | 运行配置、验证报告所载参数，可证明当时选择，无法还原未保存的文件字节 |
| launch / snapshot | 启动命令或静态快照，不能单独证明加载成功 |
| bundled_replay | 部署包附带的数据 |
| checkpoint | 旧权重可证明有 AMP 判别器。enabled_pool_unknown 表示无法确认动作池 |
| unknown | 证据不足，不按今天的默认值回填 |

同一实验可能有多条证据。Go2 B0 历史快照指向 11 段。两台服务器本地留存的 A1 启动记录中，ann-amp、shim-amp 指向 A1 16 段，ann-off、shim-off、ppo-mlp 和 fully-policy 关闭 AMP。历史路径即使已失效也保留原值。

## 更新与回退

在含全部工作树的本机总仓根目录执行。用 himloco 环境。命令会刷新索引，不启动训练。

```bash
python scripts/amp_catalog.py          # 重建文件索引
python scripts/amp_tasks.py            # 重建注册任务、池与历史证据
python scripts/amp_catalog.py --merge  # 显式合并同仓同用途、字节完全相同的静态文件
python scripts/amp_catalog.py --split  # 批量编辑前拆开共享文件
```

**硬链接共享内容。** 更新单个动作必须先写临时文件再原子替换，禁止原地覆盖；批量重新生成前先拆分。Git 克隆或普通复制不会保留硬链接，可重跑合并。上游子仓、训练归档、原始数据和活动资产分区处理，避免将历史输入与可改写的资产连在一起。独立仓只存自身索引。

文件表的 `primary` 是同一分区的代表路径。`linked` 表示本机已共享存储。按规范化名字标记 `related_by_name` 仅提示人工复核，未据此合并。来源字段来自原始清单，缺失表示未记录。不同格式、重采样和重定向各自保留。索引覆盖已知动作目录，不解包压缩包，不计视频、支撑标签、淘汰目录和训练日志。文件数与独立动作数不同。
