# 迁移基准 · 2026-12-13

[原路径、机型与 SHA-256](weights.csv) 覆盖盘点时总仓 runs 下的 675 份权重文件，含副本与导出，不能把文件数当成独立实验数。Go2 162 份，A1 511 份，2 份待确认。

- metadata 表示直接读取权重内的 robot。其余证据来自同级任务参数、资产加载日志或同目录已确认权重（sibling）。间接归类仅供检索，不能替代续训时的元数据检查。
- unknown 保留原路径，禁止自动作为任一机型的起点。缺失的历史参数不拿今天的默认配置补齐。
- [配置与动作指纹](reference.json) 在总仓 7c26ee1 记录。对 22 个盲走任务的环境和训练配置按键排序序列化，仓库根路径统一为 $ROOT。三套程序化参考库逐段校验名称、时间步、采样权重和帧字节。
- 远端 exp-go2-d8d2b2a 含两种机型。go2-training 为估计器续训，a1-training 为独立长训。首台机器的 fully-policy 和后续 fully-adapt 保留旧路径。采集快照不代表实时状态。

## 归档验收

2026-12-13 在新目录 [Go2](../../runs/s_him/go2/) 和 [A1](../../runs/s_him/a1/) 建立了 126 组索引，共 673 份权重与导出的相对软链接。源文件是唯一副本，清理旧目录会使链接失效。文件名为 seed_unknown 的目录没有可靠种子信息。两份待核对权重为 single-stage-audit 下的 e0_contract.pt 和 rough.pt。

|位置|Go2 预算对照|A1 第 5000 轮|不纳入|
|---|---|---|---|
|第一台 ncrc3090ti|种子 1，legacy、full4、full20|PPO-MLP|在训 FullySNN 及后续适应阶段|
|第二台 ncrc3090|种子 2，legacy、full4、full20、fivepass|ANN、S-HIM 各含 AMP 开关|未验收的临时批次|

两台部署根目录均为 `~/graduation/exp-go2-d8d2b2a`。目录名沿用旧部署名，**不能用它判断机型**。新建的 `runs/s_him/` 仅链接已完成的验证报告与权重。以报告内 task、seed、method、amp、末轮及 SHA-256 匹配为准，12 组均通过。没有改动服务器源码、旧输出或训练会话。

[服务器实参和校验摘要](../../runs/_archive/maintenance/archive_reports.json) 保存在本机。可在总仓执行以下幂等校验及链接补建命令。

```bash
python3 scripts/index_shim_history.py --reports runs/s_him/archive_reports.json
```

[归档工具](../../scripts/index_shim_history.py) 仅供总仓管理私有历史，和运行产物一样不进入独立源码仓。相同目标指向不同源时会报错。

## 2026-12-14 目录重构与权重瘦身说明

`weights.csv` 保留 2026-12-13 瘦身前的 675 份原始全量盘点快照。2026-12-14 执行空间瘦身后，历史原目录整体迁入 `runs/_archive/legacy_20261213/`，永久保留全部 37 份核心里程碑权重（含 Go2 SuperMimic 11 份 `best.pt`、A1 六组 `@5000`、Go2 E01 `@2100`、Go2 B0/R `@2000` 及 A1 `L4_v2`/`D6`/`s8`/`s9`）与全部日志/指标/AMP 硬链接原件；被清理的 2476 个冗余/中间文件（15.71 GB）的路径、字节数与 SHA-256 完整登记在 [pruned_20261214.json](../../runs/_archive/maintenance/pruned_20261214.json)。
