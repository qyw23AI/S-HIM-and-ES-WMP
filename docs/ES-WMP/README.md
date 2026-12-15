# ES-WMP 视觉脉冲世界模型实验中心（路线二）

> **全局进度入口**：[docs/PROGRESS.md](../PROGRESS.md) · **运行目录规范**：`runs/es_wmp/{a1,go2}/<01~06_category>/<topic>/<run_id>/`

---

## 一、当前状态（2026-12-14）

- **当前阶段**：⏸️ **短训探索完成、长训扩容暂挂**（当前主力 GPU 优先攻克路线一 `S-HIM` Go2 基线与 ANN 对齐；盲走主线稳定后立即恢复）。
- **已验证最佳起点**：`E1v3`（4×4 空间网格 SCNN + 10Hz/50Hz 双速率 GRSN + 空帧零脉冲门控 `event_gated_vision` + 多帧黑障记忆锁定，基于冻结 WMP 教师 `artifacts/teachers/wmp-a1-15000.pt`）。
- **核心研究假设（对应 [H7](../PROGRESS.md#四核心科学假设验证矩阵hypothesis-ledger)）**：在机器人静止/黑障无事件输入时，通过空帧零脉冲门控锁定世界模型隐状态，避免传统事件相机的“静止致盲遗忘”，同时保持 45nm 突触计算能耗数量级下降。

## 二、专题文档导航

| 文档 | 核心内容 |
|---|---|
| [ES-WMP短训架构探索与奖励蒸馏方案.md](ES-WMP短训架构探索与奖励蒸馏方案.md) | 空间网格 SCNN、二值 SEW-OR、异步双速率 GRSN、优势加权蒸馏与 v3 黑障记忆锁定架构设计 |
| [ES-WMP第一次短训实验总结与长训方向确定.md](ES-WMP第一次短训实验总结与长训方向确定.md) | E0~E4 / v2 / v3 首轮短训横评、Stop-and-Go 记忆评测与主线收敛结论 |
| [ES-WMP与ES-Parkour短训实验总览及扩容改进交接方案.md](ES-WMP与ES-Parkour短训实验总览及扩容改进交接方案.md) | 与 ES-Parkour 同场对比及下一阶段扩容长训的交接清单 |

## 三、复启前检查与启动规范

复启视觉线扩容时，统一使用 `wmp_lab` 环境，并将结果写入规范分层目录（不再写入旧 `runs/es-wmp-short/`）：

```bash
# 冒烟检查（自动写入 runs/es_wmp/a1/06_infra_smoke/presets/...）
bash scripts/run_es_wmp_exp.sh smoke-E1v3 --dry-run

# 正式基线或扩容消融（显式指定 --category 与 --topic）
bash scripts/run_es_wmp_exp.sh E1v3 --category 03_baselines --topic main_400iter --seed 1 --eval-after
```

复启前必核对：
1. 冻结教师权重 `artifacts/teachers/wmp-a1-15000.pt` 哈希与 500 步评测协议；
2. 固定 400 轮同预算，单变量调整视觉宽度与记忆维度（历史 800 轮微调结果单列，不混入等预算主表）；
3. 分列 `mixed`、`stop-and-go`、`crawl` 有效样本数、失败类型、零事件误发放率与 45nm 突触开销。
