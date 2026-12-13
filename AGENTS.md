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
