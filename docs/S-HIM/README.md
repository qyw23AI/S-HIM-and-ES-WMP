# S-HIM 实验中心

**接手实验先读 [S-HIM 推进总记录](progress.md)。** 开始前核对[待办与历史问题](progress.md#gates)，每次启动、停训、恢复、评测或改方案后按[模板](progress.md#log)追加结果与证据，并更新页首进度。

**先选机型，再选实验。** 新一轮盲走研究使用 Go2，A1 保留独立对照。运行时必须核对资产、任务、AMP 和输出路径。旧排期不决定新任务的机型。

|入口|定位|历史批次|
|---|---|---|
|[Go2](go2/README.md)|主实验|B0 第 2000 轮，估计器预算对照第 2100 轮|
|[A1](a1/README.md)|历史与跨机型验证|五组第 5000 轮，另有[两阶段 FullySNN 已完成](progress.md#fully)|
|[历史盘点](inventory.md)|校验与迁移|含无法确认机型的权重|

配置源码随 Git 更新。复现实验优先读取运行时快照、启动参数与代码版本。结果链接指向本机忽略的 runs 文件，纯源码克隆不含权重。不同机器人、不同终止条件、不同起点的实验分别统计。

## 新实验先看这里

[Go2 主基线](go2/03_baselines/e02_main_baselines.md) · [Go2 消融](go2/04_ablations/ablations.md) · [Go2 全部运行](../../runs/s_him/go2/README.md) · [A1 历史批次](a1/e02_main_baselines.md) · [验收清单](acceptance.md)

在总仓根目录和 himloco 环境运行 [训练入口](../../scripts/train_shim.py)。以下命令只检查任务默认配置，不启动仿真，不新建结果目录。它默认选用 15 段池，不能直接作为[下一轮对齐实验](progress.md#next)的启动命令。

```bash
python scripts/train_shim.py --robot go2 --experiment e02_main_baselines \
  --method shim --amp on --seed 1 --iterations 5000 --dry-run
```

- 确认输出中为 Go2、指定任务、正确的 AMP 库、关节顺序、模式和结果路径。正式启动前还需核对该变体的生效参数。
- `--robot` 必填。主方法选 `shim`，对照组选 `ann`、`ppo-mlp` 或 `fully-snn`。显式给出 `--amp on` 或 `--amp off`。FullySNN 可指定 `--rma-phase policy` 或 `adaptation`，后者必须给出匹配的前序权重，默认是 joint。
- 从头训练不传权重。续训使用 `--checkpoint 文件路径`，`--iterations` 表示追加轮数。评测加 `--eval --amp off`，从另一个运行目录读取权重。原权重不会被覆盖。
- 同一输出根目录、实验、方法与种子下存在进行中的运行时拒绝再启动。已完成同模式、同起点的重复实验需显式加 `--repeat`。不同服务器的本地磁盘没有共享锁。主机异常断电后请先查进程，不能凭 running 字样判断训练仍在运行。
- 低层 [bench_blind](../../scripts/bench_blind.py) 供旧评测和调试。旧 B1、L1、L2 指向 A1，旧 A1 的 base 碰撞检查不通过，禁止直接开始新训练。当前总仓代码未部署到旧服务器训练目录。

## 如何看结果

配置存在 [源码](../../graduation/legacy/s_him/)，结果存在 `runs/s_him/<机器人>/<实验>/<方法及AMP>/<种子>/<运行ID>/`。新运行的 ID 使用 UTC 时间和随机后缀。历史归档沿用 archive 标记。

|想确认的内容|打开的文件|
|---|---|
|机器人、机体资产、关节顺序、起点权重摘要、主机和状态|manifest.json|
|实际启动参数、环境、代码版本|command.txt、environment.txt、git_commit.txt|
|任务默认值和生效参数|config_resolved.json，先看 stage。runtime 表示已完成仿真初始化，arguments 含命令行与续训覆盖值|
|逐轮数值、训练曲线和末轮摘要|logs/metrics.jsonl、plots/training.svg、validation.json|
|可加载策略、导出模型、评测文件|checkpoints/、exports/、evaluation/。新评测本身也是独立运行，报告在该次运行根目录|

运行开始和结束时自动刷新对应机型的索引和报告。查看中途曲线或恢复本机索引可运行 `python scripts/report_shim.py --robot go2`。历史数据不完整时只展示存在的原始记录，不用当前源码补造快照。
