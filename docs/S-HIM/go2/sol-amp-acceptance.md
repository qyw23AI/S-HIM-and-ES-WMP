# Go2 AMP 采集验收

本实验用 TrackerLab SuperMimic 逐动作训练和采集。仿真以 `himloco_go2_b0_reflex_climb` 的标称 Go2 为基准。此次不启动 HIMLoco 或 S-HIM 策略训练。原始参考、历史实验和现有 AMP 预设各自保留。计划与动作编号见[采集计划](sol-amp-plan.md)。

## 运行入口和证据

本次服务器为 `ncrc3090`，实验根目录为 `/data/qyw/graduation/sol-go2-amp-20261213`。首发使用 GPU 0、1。按追加指令，将 GPU 2、3 纳入同一队列。每卡各自绑定一个 UUID，训练进程内设备均为 `cuda:0`。

| 检查 | 验收方法 | 记录 |
|---|---|---|
| 11 份单动作参考 | 检查速度、正反向、横移方向、台阶高度、50 Hz 与各文件 SHA-256 | `raw/references.json`。U03 根据 6 cm 与 10 cm 的世界系落脚点重建，机身降低 2.5 cm 供后腿伸展。摆动脚按立面净空修正后，200 Hz MuJoCo 复核的最大足球穿入由 16.0 mm 降至 1.83 mm，见 `raw/stair-mujoco-geometry.json` |
| 实际动态参数 | 按关节和刚体名称核对质量、惯量、质心、碰撞体、限位、力矩、控制周期和材料。PhysX 惯量读回允许浮点舍入 | `parity/him.json`、`parity/tracker.json`、`parity/comparison.json` |
| 同动作短序列 | 比较 160 个物理步。实测目标角差 0，关节角最大差 4.71 × 10⁻⁶ rad，力矩最大差 0.00258 N·m，足触地标志无差异 | `parity/comparison.json` |
| 隔离与复现 | 检查两个进程的 GPU UUID、训练场景各 4096 环境、代码和运行环境版本 | `capability.json`、`project-revision.txt`、`project-sources.sha256`、`trackerlab-sources.sha256`、`pilot-*` |
| 断点恢复 | 比较恢复前后的迭代和优化器状态。SuperMimic 恢复权重与优化器，重新填充回放缓冲区 | `pilot-*/*/training/run_summary.json` 和正式任务各段 `training/args.json` |
| 仿真扰动 | 固定控制频率、增益、执行器与限位。训练仅设置机器人形状摩擦 0.90–1.10，地面系数为 1，由 average 合成到约 0.95–1.05。标称评测摩擦为 1，关闭随机化、扰动和辅助力 | `thresholds.json`、`simulator_contract.json` 和评测记录 |
| 双路顺序 | 每路仅领取一个动作。六项平地均自动通过或达到重试上限后，先探测 U01、D01、U03，再解锁楼梯五项 | `queue.json` 中的动作状态、尝试记录和 `stair_pilot` |
| 扩到四路 | 两张新增卡各做 4096 环境试跑并记录与原两路的重叠 GPU 负载。旧调度器停止发新任务，正在跑的两路继续到原定断点。两张新卡并行领取平地动作，随后四路共用阶段门控与动作租约 | `capacity-expansion.json`、`expansion-handoff.json`、`expansion-claims.json`、`queue.json` 的 `previous_releases` |
| 自动收敛 | 平地从 1000 轮、楼梯从 2000 轮开始，每 250 轮按独立起点评测。至少 75% 回合通过各项物理门槛并连续通过 3 次才转采集 | `actions/<动作>/evaluate-*/evaluation.json` |
| 补采和补训 | 初始预算平地 5000 轮、楼梯 10000 轮。每动作最多 3 次补采和 2 次补训。到上限后保留最优断点和已有合格候选，标记跳过并继续排队。公共动力学或 GPU 资源异常暂停队列 | `queue.json` 的 `history`、`reason` 和 `paused` |
| 候选物理筛选 | 检查跨重置、摔倒、辅助力、碰撞、关节硬限位及持续饱和。核对方向、速度和连续跨阶。以滑移、冲击、异常摆动、关节平顺性、参考误差和单位距离能耗排名，按完整步态周期去重 | 50 Hz 姿态与 200 Hz 物理证据、`collect-*/evaluation.json` 和 `filtered/index.json` |
| 人工 MuJoCo 验收 | 每项最多保留 3 个合格候选。看片后以动作编号及候选哈希确认 1 项。验收时复核候选与独立评测最优 `best.pt` 的来源。两者的权重哈希可能不同 | `preview/`、`selected/<组>/<动作>.json` |
| 数据与模型发布 | 逐段通过有限值、50 Hz 与 wmp30 回读检查，逐模型完成严格加载和一次有限值推理。清单分别引用 6、5、11 段，混合库平地、上楼、下楼权重质量为 0.7、0.2、0.1 | `selected/`、`actions/<动作>/best.pt`、`presets/{flat,stairs,mixed}.json` |

`wmp30` 使用 FL、FR、RL、RR 足序，每足依次为髋、大腿、小腿。30 个通道依次为 12 个关节角、3 个机身坐标系质心线速度、3 个机身坐标系角速度、12 个关节速度。为 MuJoCo 回放另存根位置、根四元数和足端位置，AMP loader 从同一份文件读取上述 30 个通道。

## 梯前平台与起点课程

本机 TrackerLab 的楼梯实现保留一段平地入口和末端平台。训练从低等级开始，到达目标后晋级，摔倒降级，超时保持原等级。它通过 187 点地形采样做指令行走，使用的地形高度与 Go2 的任务系列不同。本实验沿用参考条件式 SuperMimic 和已经对齐的 HIMLoco PhysX，本轮复用的是平地入口和成功驱动的晋降逻辑。 [既有地形任务](/home/qyw/supermimic/third_party/trackerlab_supermimic/docs/supermimic_terrain.md) · [当前任务架构](/home/qyw/supermimic/third_party/trackerlab_supermimic/docs/supermimic_command_style.md) · [晋降逻辑](/home/qyw/supermimic/third_party/trackerlab_supermimic/source/trackerLab/trackerLab/tracker_env/mdp/supermimic_terrain.py)

五种动作均在 `x = −1.20 m` 的平地平台上以接近静止的参考状态开始。首级立面位于 `x = 0.225 m`，起点至首级相距 **1.425 m**。前 0.4 s 平滑加速，参考速度逐步过渡到 0.50 m/s。梯道含六级等高台阶和末端平台，踏深 30 cm、宽 2 m，沿 `+X` 运行。五种指定升降高度保持各自独立。

同一动作的标称台阶高度固定，课程按起点与终点距离分成六档。初始从靠后的短段学跨阶，完成目标则把下次起点往入口移一档，摔倒则退一档，超时保持等级。训练始终保留 10% 的平地入口试走。每个环境的档位随 SuperMimic 优化器断点保存。标称验收全部从梯前平台起步，包含首帧近静止起点，并独立核对目标高度、到达位置、连续支撑和安全门槛。梯前平地仅用于评测和起步，最终楼梯 AMP 候选保留阶上的完整步态周期。

本地 `go2_amp_review.py <实验目录> course` 查看五条实际几何，并排时只做横向平移。五条新参考分别做了 1241 个 200 Hz MuJoCo 几何采样，最大足球穿入 1.64 mm，未出现其他刚体穿入。五段视频是参考姿态回放，闭环效果等候真实策略训练和独立评测。原平地队列按原配置继续。修订场景先做无策略训练的 PhysX 布局检查，正式开跑楼梯阶段须等平地阶段结束和本次场景审查。 [几何审计](../../../runs/sol-go2-amp-20261213/approach-raw/stair-mujoco-geometry.json)

17:34，服务器 PhysX 实测 U03 与 D02 的梯前平台 X 范围均为 −1.875 至 0.225 m。机器人重置后机身位置为 `(-1.20, 0, 0.30)` m，初始速度约 0.0125 m/s。U03 踏面从 0 上升至 0.84 m，D02 从 0 下降至 −0.60 m。17:35 用户通过新版场景与课程审查，队列以参考清单哈希匹配审查记录。 [U03 实测](../../../runs/sol-go2-amp-20261213/course-layout-v6/U03/layout.json) · [D02 实测](../../../runs/sol-go2-amp-20261213/course-layout-v6/D02/layout.json) · [批准记录](../../../runs/sol-go2-amp-20261213/stair-review.json)

短训试跑验证测量链路、失败理由和 GPU 容量。筛选阈值使用计划的初始工程值并写入冻结记录，学习到的步态质量仍需收敛评测和人工确认。正式混合库须等 11 项均获人工确认，之后再刷新 AMP 索引。

## 已核验的运行里程碑

- 12 月 13 日 16:51（北京时间），双路容量试跑完成。两张卡分别跑满 4096 环境 × 30 轮，按秒观测到 11 个双卡同时活跃的采样点。[双卡容量记录](../../../runs/sol-go2-amp-20261213/capability.json)
- 17:00，追加的两张卡通过相同规模的试跑。四卡同时活跃采样点为 7 个。四卡各自的显存使用峰值依次为 15,474、15,514、15,431、15,384 MiB。[四卡容量记录](../../../runs/sol-go2-amp-20261213/capacity-expansion.json) · [逐秒负载](../../../runs/sol-go2-amp-20261213/pilot-04/hardware.json)
- 17:04，四路队列接管。GPU 2、3 分别领取 F03、F04，原 F01、F02 子进程自然跑到第 1000 轮，接管后完成首次独立标称评测。两项首测各 0/12 通过，继续进入后续训练。 [交接凭证](../../../runs/sol-go2-amp-20261213/expansion-handoff.json) · [F01 首测](../../../runs/sol-go2-amp-20261213/actions/F01/evaluate-0000-9b102a28/evaluation.json) · [F02 首测](../../../runs/sol-go2-amp-20261213/actions/F02/evaluate-0000-d69a82ce/evaluation.json)
- 最新楼梯版本总仓 124 项测试通过、4 项跳过。S-HIM 76 项通过、5 项跳过，ES-WMP 31 项通过、1 项跳过。两个独立仓同步均为 100%，跨方法和隐私审计通过。

## 平地训练失稳诊断

F01 和 F02 到第 2500 轮、F03 和 F04 到第 2250 轮的标称评测均为 0/12。复核六份平地参考的关节角和速度，关节目标在 URDF 限位内，参考关节速度峰值为限值的 37–69%，参考角度折算动作约使用策略幅值上限的 74–79%。 [参考输入检查](../../../runs/sol-go2-amp-20261213/flat-reference-diagnostic.json)

另在本机使用同口径 PhysX 做直接参考关节控制诊断。使用现有 40/1.0 PD 和原力矩限值，关节位置与速度项只用于构造诊断控制目标。四项各 12/12 回合走完整段，推进仍需训练。此批诊断仅用来区分参考关节目标可执行性与已训练策略失稳，物理筛选与已保存的参考版本继续沿用。

| 动作 | 目标沿轴速度（m/s） | 直接控制实测中位速度（m/s） | 最大倾角中位数（度） |
|---|---:|---:|---:|
| F01 | 0.55 | −0.009 | 16.1 |
| F02 | 1.05 | 0.283 | 12.2 |
| F03 | 1.55 | 0.701 | 12.1 |
| F04 | −0.55 | −0.390 | 21.4 |

逐起点数据见 [F01](../../../runs/sol-go2-amp-20261213/diagnostics/reference-control/F01.json)、[F02](../../../runs/sol-go2-amp-20261213/diagnostics/reference-control/F02.json)、[F03](../../../runs/sol-go2-amp-20261213/diagnostics/reference-control/F03.json)、[F04](../../../runs/sol-go2-amp-20261213/diagnostics/reference-control/F04.json)。

17:47 用户批准平地补训增加参考目标预热。某个平地动作跑完原冷启动预算仍未收敛时，保留全部原断点及评测，并单独创建一次补训。用冻结的同动作参考关节角和速度拟合标准 SuperMimic actor 的初始权重，先检查留出相位的归一化动作误差。之后由 SuperMimic 重新拟合世界模型、更新策略并使用同一组标称阈值和候选筛选规则。预热控制公式、仿真动力学、观测维度和模型导入接口均沿用原定义。 [补训批准](../../../runs/sol-go2-amp-20261213/flat-bootstrap-review.json)

本机 16 环境 F01 预热短测的留出相位归一化动作平均绝对误差为 0.035。恢复时核对相同初始化凭证，从第 2 轮继续到第 3 轮。服务器 4 路均接续原冷启动训练；只有达到原预算仍未收敛的平地动作才触发预热补训。 [预热凭证](../../../runs/sol-go2-amp-20261213/diagnostics/bootstrap-entry-verified/fresh/bootstrap.json) · [恢复凭证](../../../runs/sol-go2-amp-20261213/diagnostics/bootstrap-entry-verified/resume/run_summary.json)
