# 云端 Colab L4 / 远程 Linux 服务器 / Docker 无头长训手册

> 本手册说明如何在没有图形界面的远程算力节点（Google Colab L4、实验室共享服务器、Slurm 集群或 Docker/Apptainer 容器）上一键部署环境并稳定运行 `S-HIM` 与 `ES-WMP` 长周期实验。

---

## 一、算力选型注意事项（重要避坑！）

1. **必须具备 RT Core 与 Vulkan 驱动**：Isaac Sim 5.1 / Isaac Lab 2.3.2 依赖硬件光线追踪管线与 Vulkan ICD：
   - **强烈推荐 GPU**：NVIDIA **L4（24 GB）**、RTX 3090 / 4090 / 5060 Ti（16 GB+）、RTX A5000 / A6000 / L40S；
   - **避坑提醒**：数据中心版 **A100 / H100 无 RT Core**，运行 Isaac Sim 5.1 相机或渲染子系统会报错或退化；Colab **T4（15 GB）** 可跑 `ES-WMP`（128 环境）或 2048 环境的 `S-HIM`，但跑 4096 环境建议切到 **L4**。
2. **断线防丢机制**：[`scripts/run_shim_exp.sh`](../../scripts/run_shim_exp.sh) 与 [`scripts/run_es_wmp_exp.sh`](../../scripts/run_es_wmp_exp.sh) 均内置了：
   - `--sync-dir <持久化目录>` + `--sync-interval 180`：后台守护协程定时将本地高速盘（`/content` 或 `/tmp`）的检查点增量同步到网盘/持久化盘；
   - `--resume-auto`：实例被抢占重启后，用完全相同的命令重跑即可自动从最新检查点无缝续训；
   - **Isaac Sim 退出码 139 防护**：部分无头驱动在训练全部完成关闭 Omniverse 时会触发底层 C++ 析构段错误，启动器会自动核验 `validation.json` 中 `status == "passed"` 并安全放行后续自动评测。

---

## 二、方案 A：VS Code 连接 Google Colab L4

1. 在本地 VS Code 安装官方 `Google.colab` 扩展，打开根目录下的 [`colab_shim.ipynb`](../../colab_shim.ipynb)；
2. 右上角 **Select Kernel → Colab → L4**，登录 Google 账号；
3. 按需修改第 1 单元格中的 `EXP_PRESET`（`B1` / `L1` / `L2`）、`SEED` 与 `USE_ENV_CACHE=True`（首次运行自动打包环境归档至 Google Drive，后续重连仅需约 1~2 分钟解压恢复环境）；
4. 点击 **Run All** 并授权挂载 Google Drive。

---

## 三、方案 B：远程 Linux 服务器（免 root / 免 sudo 一键安装）

只要远程节点装有 NVIDIA 驱动且 `glibc >= 2.35`（Ubuntu 22.04 / 24.04），无需管理员权限即可通过 `scripts/setup_shim_env.sh` 自动下载独立 `micromamba`、安装 `PyTorch 2.7.0` + `isaacsim==5.1.0` + `IsaacLab v2.3.2`：

```bash
# 1. 开启 tmux 防止 SSH 断线中断训练
tmux new -s grad_exp

# 2. 一键创建独立环境（默认装在 ~/.local/share/shim-mamba，同时装齐 S-HIM 与 ES-WMP 所需的 ruamel.yaml 等全部依赖）
bash scripts/setup_shim_env.sh --skip-smoke --save-cache

# 3a. 运行 S-HIM 5000 轮盲走训练（本地 NVMe 高速写盘 + 定时落盘备份）
bash scripts/run_shim_exp.sh smoke-L1
bash scripts/run_shim_exp.sh L1 --seed 1 --resume-auto \
  --out "${TMPDIR:-/tmp}/$USER/shim/L1_seed1" \
  --sync-dir "$HOME/exp_backups/L1_seed1"

# 3b. 运行 ES-WMP 视觉世界模型蒸馏（使用同一个 shim 环境解释器即可！）
SHIM_ENV_NAME=shim bash scripts/run_es_wmp_exp.sh E1v3 --seed 1 --resume-auto --eval-after \
  --teacher artifacts/teachers/wmp-a1-15000.pt \
  --out "${TMPDIR:-/tmp}/$USER/es_wmp/E1v3_seed1" \
  --sync-dir "$HOME/exp_backups/E1v3_seed1"
```

### Slurm 集群作业脚本模板（`submit_job.sbatch`）
```bash
#!/usr/bin/env bash
#SBATCH --job-name=shim-l1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec bash scripts/run_shim_exp.sh L1 --seed 1 --resume-auto \
  --out "${SLURM_TMPDIR:-/tmp}/$USER/shim/$SLURM_JOB_ID/L1_seed1" \
  --sync-dir "$HOME/exp_backups/L1_seed1" --sync-interval 300
```

---

## 四、方案 C：Docker / Apptainer（Singularity）容器运行

```bash
# 1. 基于官方 nvcr.io/nvidia/isaac-lab:2.3.2 构建镜像
docker build -f docker/Dockerfile.shim -t a1-snn-rl:2.3.2 .

# 2. Docker 直接启动
docker run --rm --gpus all --entrypoint /bin/bash \
  -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD:/workspace/shim" \
  a1-snn-rl:2.3.2 scripts/run_shim_exp.sh smoke-L1

# 3. 导出为超算集群免 root 的 Apptainer (.sif) 镜像
docker save -o a1-snn-rl.tar a1-snn-rl:2.3.2
apptainer build a1-snn-rl.sif docker-archive://"$PWD/a1-snn-rl.tar"
apptainer exec --nv --bind "$PWD:/workspace/shim" --pwd /workspace/shim \
  a1-snn-rl.sif bash scripts/run_shim_exp.sh L1 --seed 1 --resume-auto
```
