# Graduation Project & Dual Open-Source Repositories Rules

本工作区（`/home/qyw/Graduation project`）采用 **「互不干扰 + 脚本一键双向同步」** 的三仓架构。所有在此工作区工作的 AI Agent（Antigravity、Codex、Claude Code 等）在修改任何代码、配置、脚本或测试时，**必须自动遵守并执行以下规则**，无需用户每次重复提醒。

---

## 1. 三仓主从职责定位（核心原则）

- **主战场 = 毕设总控仓（`/home/qyw/Graduation project`，Python 包名 `graduation`）**
  - **所有日常代码开发、训练与评测运行（`runs/`）、后续实验探索改进、跨方法对比，以及毕业论文相关的所有工作，一律在总仓中进行**。
  - **所有中文内容（实验记录、方案探索、结果总结、毕业论文相关文档）一律集中放在总仓（如 `docs/`）中**。
  - `.gitignore` 已忽略 `/repos/`，总仓与独立仓的 Git 工作树互不干扰。
- **纯净源码归档仓 = `repos/S-HIM`（包名 `s_him`）与 `repos/ES-WMP`（包名 `es_wmp`）**
  - **仅用于同步保存各自纯净的英文源码与独立的学术 Git 演进记录**（方便未来投稿双盲会议或直接转 Public 开源），平时**不在 `repos/` 内直接跑实验或放任何实验产物/中文笔记**。
  - 默认开发流向固定为：**在总仓修改与实验验证 → 由 Agent 自动通过 `scripts/sync_repos.py push` 同步至 `repos/` 并维护纯净英文记录**。

---

## 2. 修改代码时的强制同步闭环（Agent 必须自行执行）

### 0) 动手前先检查总仓后台运行中的训练/评测任务
- 修改或移动总仓文件前，先检查 `ps aux | grep -E "bench_blind|train_event_wmp|eval_shim|eval_visual"`。若有长训进程正在总仓运行，严禁删除其运行收尾需动态加载的模块/脚本，也严禁清理正在使用的 `.cache/`。

### 1) 默认主流程：在总仓（`graduation/`、`scripts/`、`tests/`）开发改进 → 同步至 `repos/`
1. **一律先改总仓，并坚持「双层教学注释」标准**：
   - Agent 所有算法改进、实验脚本与测试调整均在总仓内完成；中文分析与毕设记录写入总仓 `docs/`。
   - **总仓代码注释规范（双层注释机制）**：总仓 `graduation/` 与 `scripts/` 的代码需兼顾国际论文严谨性与毕设教学指导性——模块/类/关键函数的 Docstring **上半部分写规范学术英文契约**，空行后用 `--- [教学导读] ---` 分隔线编写**详尽的中文物理直觉、公式推导与调参说明**；行内教学注释以 `# [教学] ...`（或含中文的 `#` 注释）编写。
   - `scripts/sync_repos.py push` 内置了基于 Python `ast` + `tokenize` 的 **双层注释投影与 AST 语法树等价校验器**：推送到 `repos/` 时会自动无痕剥离所有 `--- [教学...] ---` 段落与中文 `#` 注释，仅将纯净学术英文注释写入独立开源仓，并强制校验可执行 AST 100% 零差异！
2. **新增/删除/重命名源码文件时**：若涉及 `S-HIM`、`ES-WMP` 或三端共享核心层（`snn/`、`evaluation/energy.py`、`rl/ppo.py`、`sim/launch.py`、`legacy/base/base_config.py`），**必须同步更新 `scripts/sync_repos.py` 中的 `SHARED_CORE_SUBPATHS`、`S_HIM_MAPS` 或 `ES_WMP_MAPS`**。
3. **自动同步源码到 `repos/`**：每次在总仓完成代码修改后，**必须自动运行**：
   ```bash
   python3 scripts/sync_repos.py push all
   ```
   该命令会自动将总仓代码无损转换为 `s_him` / `es_wmp` 包名、剥离中文教学层并写入对应独立仓。

### 2) 仅在特殊外部合入时：从 `repos/` 反向拉回总仓
- 平时不要直接去改 `repos/` 下的代码；仅当用户明确从远端 `git pull` 更新了 `repos/S-HIM` 或 `repos/ES-WMP` 时，才运行 `python3 scripts/sync_repos.py pull <s-him|es-wmp>` 拉回总仓。

### 3) 仓库专属边界适配文件的对等维护
以下少数解耦边界文件在独立仓中不包含跨方法代码，不在自动覆盖映射表中：
- `S-HIM`: `s_him/paths.py`, `s_him/legacy/config.py`, `s_him/legacy/cli.py`, `scripts/setup_shim_env.sh`, `tests/test_s_him_configs.py`
- `ES-WMP`: `es_wmp/paths.py`, `es_wmp/legacy/config.py`, `es_wmp/legacy/cli.py`, `es_wmp/sim/a1_observations.py`, `es_wmp/experiments/visual_suite.py`, `scripts/eval_visual.py`, `scripts/setup_es_wmp_env.sh`, `tests/test_evaluation_protocol.py`, `tests/test_es_wmp_configs.py`

若修改了总仓对应边界文件的 CLI 参数、函数签名或核心流程，Agent **必须手动对等更新对应独立仓中的边界文件**。

---

## 3. 独立开源仓「防针对 / 防双盲泄密」铁律

任何进入 `repos/S-HIM` 或 `repos/ES-WMP` 的代码、注释、配置、README 及 Git Commit **严禁触碰以下红线**：

1. **全英文铁律**：`repos/S-HIM` 与 `repos/ES-WMP` 内的一切文本文件和 Git Commit Message **严禁出现任何中文/CJK 字符**。所有中文实验记录、方案总结一律只写进总仓 `docs/`。
2. **零跨方法泄露**：
   - `repos/S-HIM` 严禁出现 `es_wmp`、`es_parkour`、`wmp_lab`、`EventSpikingWMP`、`FrozenWMP`、`WMPDeploymentMeter`；
   - `repos/ES-WMP` 严禁出现 `s_him`、`himloco`、`himloco_lab`、`SHIM`、`shim_stairs`、`SHIM_PYTHON`、`shim-mamba`、`shim_cache`（视觉评测中的盲走对比一律走通用 TorchScript `blind-jit` 接口）。
3. **零身份与私有资产泄露**：
   - 严禁出现 `graduation` 包名；
   - 严禁硬编码 `/home/qyw`（shell 脚本统一用 `$HOME`，Python 统一用 `paths.py` 的相对 `ROOT`）；
   - 严禁引入实验室非公开/比赛机器人与标识（`mybot*`、`wblwbl*`、`robocon*`）；
   - 严禁在 `repos/S-HIM` 或 `repos/ES-WMP` 目录内新增包含中文或总仓信息的 `AGENTS.md` / `CLAUDE.md`（派发子 Agent 或 Codex 任务时统一以 `/home/qyw/Graduation project` 作为 `cwd`，或显式传入上述英文与隔离约束）。
4. **零大文件与权重入库**：严禁在独立仓 `git add` 任何 `*.pt`、`*.pth`、`*.onnx`、`*.ckpt`、`*.npz`、`runs/` 或 >10 MB 的文件。

---

## 4. 任务结束前必跑验收命令

每次涉及代码改动后，Agent 在向用户汇报完成前**必须亲自执行并通过以下验证**：

```bash
# 1. 双向同步状态与全历史/工作区零泄露审计（未提交 git commit 前使用 --allow-dirty；提交后去掉 --allow-dirty 必须全绿）
python3 scripts/sync_repos.py status
python3 scripts/sync_repos.py audit --allow-dirty

# 2. 运行总仓与两个独立仓的单元测试（禁用外部 ROS pytest 插件自动加载）
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/
(cd repos/S-HIM && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/himloco/bin/pytest -q tests/)
(cd repos/ES-WMP && PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qyw/miniconda3/envs/wmp_lab/bin/python -m pytest -q tests/)
```

若用户要求在 `repos/S-HIM` 或 `repos/ES-WMP` 中提交 Commit，必须使用规范英文 Commit Message（如 `feat(es_wmp): ...` / `fix(s_him): ...`），并在提交后运行不带参数的 `python3 scripts/sync_repos.py audit` 确认输出 `[AUDIT PASSED]`。

---

## 5. 物理机 GPU 与沙盒环境说明

- 用户物理机配有 NVIDIA GPU；受限沙盒（如 Codex 沙盒）可能未挂载宿主机 GPU 或 NVIDIA 驱动。
- 不要根据沙盒内的 `"No CUDA GPUs are available"` 或 NVML 报错推断本机无 GPU；对于需要 GPU 的 Isaac Sim / Isaac Lab 训练或渲染验证，需区分沙盒内 CPU 校验与宿主机 GPU 执行。

## AMP data maintenance

Read [AMP_README.md](AMP_README.md) before selecting references or changing a task. Confirm the robot asset, joint order, task, final motion selection, sampling weights and resume source. Keep original and held-out motions separate. Record overrides and preserve prior receipts. Warn on changes to a valid pool during resume. Never infer an unknown historical pool from today's defaults.

Only byte-identical files may share storage within a repository. Write through a temporary file and atomically replace a single path. Never truncate a linked motion in place. Preserve independent deployment, review similar clips manually and refresh the task and asset tables after changes. Check the loader, probabilities and manifest before launching a long run.

总仓统一管理入口见 [AMP_README.md](AMP_README.md)。运行 scripts/amp_catalog.py 与 scripts/amp_tasks.py 更新索引。独立仓只保留本方法的英文索引，禁止复制全局表。

---

## 6. 实验输出目录分层、文档归位、权重瘦身与进度同步铁律

本节适用于总仓（`/home/qyw/Graduation project`）及所有远程训练服务器（`ncrc3090`、`ncrc3090ti` 等）。所有 AI Agent（Antigravity、Codex、Claude Code）在启动训练、AMP 采集、独立评测、诊断或整理结果时**必须自动遵守**：

### 1) 本地与远程完全同构的 `runs/` 五级分层
- **`runs/` 根目录严格封口**：只允许存在 `s_him/`、`es_wmp/`、`es_parkour/`、`_archive/`、`INDEX.md` 与隐藏目录 `.cache/`。**严禁在 `runs/` 根目录直接新建任何实验目录、诊断目录、压缩包或维护 JSON**。
- 所有新运行与远程回传产物一律落入标准五级路径：
  ```text
  runs/<route>/<robot>/<category>/<topic>/<run_id>/
  ```
  - `<route>`：`s_him` | `es_wmp` | `es_parkour`
  - `<robot>`：`go2` | `a1`
  - `<category>`（固定 6 类，CLI 短名自动映射，严禁自造分类）：
    - `01_amp_data`（`amp_data`）：AMP 参考动作采集、筛选验收与池加载检查
    - `02_ann_alignment`（`ann_alignment`）：对齐 ANN 效果专题（估计器预算、A0~A9 损失/学习率/裁剪、小 ANN 规模对齐、梯度/表征探针）
    - `03_baselines`（`baselines`）：正式同预算跨方法主基线（ANN、S-HIM、PPO-MLP、FullySNN，±AMP）
    - `04_ablations`（`ablations`）：单变量消融与新机制探索（历史帧、楼梯占比、净空、门控/反射分支等）
    - `05_eval_diagnostics`（`eval_diagnostics`）：无训练的跨仿真评测、MuJoCo 回放、扰动与能耗统计
    - `06_infra_smoke`（`infra_smoke`）：冒烟验证、算子融合、CUDA Graphs、显存与吞吐基准（严禁混入论文主表）
  - `<topic>`：简明英文专题名（代表回答同一具体问题的实验组，如 `supermimic_v1`、`loss_budget_A0_A9`、`reflex_climb_5k`）。
- **远程服务器同构与原位回传**：`ncrc3090` 与 `ncrc3090ti` 统一在规范部署根目录下输出相同的 `runs/<route>/<robot>/<category>/<topic>/<run_id>/` 相对路径，禁用误导性旧部署名（如在 `exp-go2-*` 下跑 A1）；`rsync` 回传本地时按相对路径原位落盘，严禁整包拖入 `runs/` 根目录。

### 2) 人类可读命名与实验目的前置（No Purpose, No Run）
- **严禁无意义或纯随机哈希命名**（如 `test1`、`old2`、`20261214T004800Z_a1b2c3d4`）。单次运行目录名统一采用结构化可读格式：
  ```text
  <YYYYMMDD>_<exp_tag>__<method>__<amp_tag>__s<seed>[__<mode>][__r<repeat>]
  ```
  - AMP 池简称：`noamp` | `amp-smv1`（`go2_supermimic_v1`）| `amp-omni15`（`go2_omni_stairs_v1`）| `amp-proc11`（`go2_procedural_omni`）| `amp-a1s16`（`a1_procedural_stair_omni`）。
- **目的前置强约束**：启动任何训练、采集、评测或诊断前，必须在 `manifest.json`（及单次运行 `README.md`）中显式写明 `purpose`（本轮要回答的核心问题）、`change_vs_baseline`（相对基线的改变量）、`robot`、`category`、`topic`、`amp_motion_set`、`hostname`、`git_commit` 与 `resume_from`（若续训）。
- S-HIM 新实验优先使用 `scripts/train_shim.py`（必传 `--purpose` 并先执行 `--dry-run` 预检），禁止绕过受管入口随手指定 `runs/<任意名>`。
- **实验计划与执行提示词参数全量显式化铁律（严禁含糊表述）**：
  - 凡编写实验计划文档或给 Codex/其他执行 Agent 的提示词时，**严禁**使用“保持默认”、“同 A6”、“沿用 S4 配方”等含糊简写；
  - 必须逐组显式写出**所有生效关键参数与精确 CLI 标志**（包括但不限于：`--task-variant`、`--learning-rate`、`--lr-schedule`、`--desired-kl`、`--lr-min`、`--entropy-coef`、`--max-grad-norm`、`--max-action-std`、`--log-std-lr-scale`、`--aux-epochs`、`--aux-learning-rate`、`--aux-max-grad-norm`、`--swap-temperature`、`--swap-reduction`、`--amp-motion-set`、`--amp-reward-coef`、奖励覆盖项及网络宽度/ticks）；
  - 启动前必须在 `--dry-run` / `config_resolved.json` 中逐项核对 **S-HIM 与对照 ANN 之间除待消融变量外其余生效参数 100% 对齐**，确认无隐性默认差异后才允许上卡。

### 3) 进度总表与 `docs/` 目录镜像同步
- **`docs/PROGRESS.md` 为全项目唯一总控进度看板**（与 `01~06` 实验分类 1-to-1 对齐，涵盖路线一 `S-HIM`、路线二 `ES-WMP`、多机调度板、科学假设矩阵与论文图表就绪度）；`docs/S-HIM/progress.md` 为 S-HIM 活跃推进与深度证据详表；`docs/S-HIM/history_archive.md` 为早期历史只读档案。
- 凡启动实验、停训、出阶段/终态结果、定版或调整方案，Agent **必须同步更新 `docs/PROGRESS.md`**（及对应路线详表）并运行：
  ```bash
  python3 scripts/index_runs.py --check
  ```
  以刷新 `runs/INDEX.md` 及各机型 `README.md` 并核验零违规。
- **`docs/` 根目录严格保持 6 项**：`PROGRESS.md`、`guides/`、`amp/`、`S-HIM/`、`ES-WMP/`、`_archive/`。新增专题文档按 `docs/<路线>/<机型>/<类别>/` 归位，**禁止再往 `docs/` 根目录堆放零散日期文档或另立第二份“总排期”**。

### 4) 权重留存与空间瘦身规范
- 训练期可按间隔保存中间断点（如每 250 轮）供断点恢复与趋势检查；**验收定版后只长期保留关键里程碑权重**（如 `best.pt`、`@2000`/`@5000`、`policy.pt`）以及 100% 轻量文本/日志/JSON/CSV/精选回放视频。
- 清理冗余中间 `.pt` 或重复 `.zip` 前，先将被删文件路径、字节数与 SHA-256 记入 `runs/_archive/maintenance/` 清理台账，且绝不删除仍在被引用的 AMP 硬链接文本原件。

### 5) 严格遵守三仓隔离
- `docs/`、`runs/` 与 `scripts/index_runs.py` 仅保留在总仓，严禁进入 `repos/S-HIM` 或 `repos/ES-WMP`；若修改受管训练脚本（`train_shim.py`、`shim_runs.py`、`shim_reports.py`、`run_es_wmp_exp.sh` 等），必须执行第 2 节与第 4 节的同步、审计与三仓单测闭环。
