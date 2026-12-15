# 蒲公英接入后如何跑 Go2 的 S-HIM

[Go2 专用训练包](../../../artifacts/shim-reflex-1212/go2-training.tar.gz) · [算子融合验收](operator-fusion.md)

已在本机新目录解压，使用现有 himloco 环境验证，15 项测试通过，含时间融合和 CUDA Graph 跨微批梯度测试。64 环境、32 步、两轮 Isaac Lab 训练和导出通过。服务器的环境安装与连接仍需实际验证。压缩包 SHA256 为 `bf3fee7561d303e9d46e0da85b466abd01cf9e60f028b630d66e5c89c7d369f8`。

## 先拿到一台能用的机器

蒲公英解决网络连通问题。组里还要提供服务器的登录方式、计算资源使用权限和保存位置。先发这一句给管理服务器的同学。

> 我已经连上组里的蒲公英了，想跑 Isaac Lab 的 Go2 单卡训练。请问我可以使用哪台机器？请给我登录地址、SSH 端口、服务器用户名、认证方式和可写的数据目录。GPU 是分配固定卡、用 Slurm 排队，还是从网页平台申请？有没有已经装好 Isaac Sim 5.1 和 Isaac Lab 的环境？

本机用 `pgyvisitor status` 确认“组网已开启”。标注“本机”的 IP 指向自己的电脑。若管理员给的是实验室局域网地址，已授权的旁路可把流量转到目标网段，登录时直接填服务器地址。[贝锐的旁路说明](https://service.oray.com/question/36368.html) 解释了生效成员和目标网段。若组里提供的是网页平台，直接用指定入口申请一张卡、创建终端并上传下面的压缩包。

## 本机终端里登录

下面三行会提示输入管理员提供的信息。不要把密码或私钥放入脚本或聊天记录。

```bash
read -rp '服务器 IP 或域名 ' HOST
read -rp '服务器用户名 ' LOGIN
read -rp 'SSH 端口 ' PORT
ssh -p "$PORT" "$LOGIN@$HOST"
```

首次连接时先向管理员核对主机指纹。密码输入时终端通常不会显示字符。登录后运行以下命令确认主机、可写空间和调度环境。

```bash
hostname
whoami
df -h "$HOME"
command -v sbatch
nvidia-smi
```

- 直连计算机时，按组里分配使用 GPU。看到空闲卡仍然需要确认使用权限。
- 集群登录节点可能看不到 GPU。按组里提供的分区、账户、时限申请计算节点，在分配到的终端里运行训练。保留调度器设置的 `CUDA_VISIBLE_DEVICES`。长任务用组里的批处理模板，把训练命令放进模板，用 `sbatch` 提交。
- 登录超时先核对目标 IP、端口、蒲公英状态与访问权限。出现 `Permission denied` 时向管理员核对服务器账号和密钥。两类问题分开排查。

## 把项目传过去

先确认课题组允许上传这份项目代码。保留远端会话，在本机另一个终端设置同样的 HOST、LOGIN 和 PORT，或退出 SSH 回到刚才的本机终端。示例默认主目录有空间，若组内指定了数据盘，改用给定目录。

```bash
cd "$HOME/Graduation project/artifacts/shim-reflex-1212"
sha256sum go2-training.tar.gz
scp -P "$PORT" go2-training.tar.gz "$LOGIN@$HOST:~/"
```

服务器终端执行以下命令。核对两边的 SHA256 相同，选择一个新的实验目录。

```bash
cd "$HOME"
sha256sum go2-training.tar.gz
mkdir -p "$HOME/experiments"
cd "$HOME/experiments"
mkdir shim-b0 && cd shim-b0 && tar -xzf "$HOME/go2-training.tar.gz" && cd go2-training
```

这是总仓的 Go2 B0 专用快照，含当前融合源码、CUDA 验收测试、公开 Go2 资产和许可证。Go2 全向 AMP 参考由程序生成。没带权重、缓存、训练记录、其他机型的模型资产或完整 Python 环境。原适配器仍有其他机型注册名称。压缩包只用于获准的组内实验。若要从第 2000 轮继续，另行获准传输对应权重并在命令中指定 `--checkpoint`。下文默认从头训练。

## 分到 GPU 后先验收

直连机器上建议先运行 `tmux new -s shim`，在新终端里重新进入刚才的项目目录。若管理员明确分配物理卡 2 且没有其他 GPU 屏蔽设置，可执行 `export CUDA_VISIBLE_DEVICES=2`，此时程序里该卡是 `cuda:0`。Slurm 或网页平台已经隔离设备时，保留原环境。

优先用组里提供的 Isaac Lab 环境，激活后执行 `PY=$(command -v python)`。如要自己安装，只在允许安装、磁盘空间充足且接受 NVIDIA 许可的 Linux x86_64 主机上执行下面两行。安装脚本会联网下载依赖并自动设置许可接受变量。跳过脚本默认的 A1 测试，改用 Go2 验收。

```bash
bash scripts/setup_shim_env.sh --skip-smoke
PY="$HOME/.local/share/shim-mamba/envs/shim/bin/python"
```

在项目根目录验证 CUDA 和梯度。重点看名称含 fusion 和 graph 的 CUDA 测试实际运行通过。跳过表示尚未验证。

```bash
"$PY" -c 'import torch,triton; print(torch.__version__,triton.__version__,torch.cuda.get_device_name(0))'
PYTHONPATH=. OMP_NUM_THREADS=1 "$PY" -m unittest discover -s tests -p 'test_shim_variants.py' -v
"$PY" scripts/bench_blind.py s-him --task s_him_go2_b0_reflex_climb --headless --amp \
  --num-envs 64 --steps 32 --iterations 2 --seed 1 --aux-samples 0 --aux-epochs 1 \
  --snn-fusion both --snn-defer-sync --snn-cuda-graphs --snn-temporal --out runs/go2-smoke
```

先确认 `runs/go2-smoke/validation.json` 的 status 为 passed、每轮覆盖率 100%，并生成 model.pt 和 policy.pt。若遇到错误，先移除三个新开关，保留 `--snn-fusion both`。如仍失败，再用 `--snn-fusion off` 复查原版。详见[第二轮加速验收](cuda-graphs.md)。

## 正式训练

下面是全量单遍的 Go2 B0 训练示例。每轮估计器遍历 409600 条转移，分 4 组更新，PPO 仍为 5 遍、20 次更新。若做 ANN 同遍数实验，两组统一改为 `--aux-epochs 5`，估计器会更新 20 次。不要把不同预算的计时合在一起。

```bash
mkdir -p runs
set -o pipefail
"$PY" -u scripts/bench_blind.py s-him --task s_him_go2_b0_reflex_climb --headless --amp \
  --num-envs 4096 --steps 100 --iterations 5000 --seed 1 --aux-samples 0 --aux-epochs 1 \
  --checkpoint-interval 100 --snn-fusion both --snn-defer-sync --snn-cuda-graphs --snn-temporal --out runs/go2-b0-seed1 \
  2>&1 | tee runs/go2-b0-seed1.log
```

在 tmux 中按 Ctrl+B，松开后按 D，训练继续留在服务器上。重新登录同一台机器后用 `tmux attach -t shim` 回到会话。服务器重启或调度器到时会终止任务，恢复训练请指定最新完整的 `model_*.pt`，把 `--iterations` 改成还要追加的轮数，另选输出目录。做正式计时先在独占卡上从同一断点交替跑逐点融合基线与三项合开的组合，分开输出，预热后比较至少 20 轮。
