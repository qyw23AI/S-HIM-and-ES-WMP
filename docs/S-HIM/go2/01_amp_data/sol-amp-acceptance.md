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

本地 `go2_amp_review.py <实验目录> course` 查看五条实际几何，并排时只做横向平移。五条新参考分别做了 1241 个 200 Hz MuJoCo 几何采样，最大足球穿入 1.64 mm，未出现其他刚体穿入。五段视频是参考姿态回放，闭环效果等候真实策略训练和独立评测。原平地队列按原配置继续。修订场景先做无策略训练的 PhysX 布局检查，正式开跑楼梯阶段须等平地阶段结束和本次场景审查。 [几何审计](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/approach-raw/stair-mujoco-geometry.json)

17:34，服务器 PhysX 实测 U03 与 D02 的梯前平台 X 范围均为 −1.875 至 0.225 m。机器人重置后机身位置为 `(-1.20, 0, 0.30)` m，初始速度约 0.0125 m/s。U03 踏面从 0 上升至 0.84 m，D02 从 0 下降至 −0.60 m。17:35 用户通过新版场景与课程审查，队列以参考清单哈希匹配审查记录。 [U03 实测](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/course-layout-v6/U03/layout.json) · [D02 实测](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/course-layout-v6/D02/layout.json) · [批准记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/stair-review.json)

短训试跑验证测量链路、失败理由和 GPU 容量。筛选阈值使用计划的初始工程值并写入冻结记录，学习到的步态质量仍需收敛评测和人工确认。正式混合库须等 11 项均获人工确认，之后再刷新 AMP 索引。

## 已核验的运行里程碑

- 12 月 13 日 16:51（北京时间），双路容量试跑完成。两张卡分别跑满 4096 环境 × 30 轮，按秒观测到 11 个双卡同时活跃的采样点。[双卡容量记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/capability.json)
- 17:00，追加的两张卡通过相同规模的试跑。四卡同时活跃采样点为 7 个。四卡各自的显存使用峰值依次为 15,474、15,514、15,431、15,384 MiB。[四卡容量记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/capacity-expansion.json) · [逐秒负载](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/pilot-04/hardware.json)
- 17:04，四路队列接管。GPU 2、3 分别领取 F03、F04，原 F01、F02 子进程自然跑到第 1000 轮，接管后完成首次独立标称评测。两项首测各 0/12 通过，继续进入后续训练。 [交接凭证](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/expansion-handoff.json) · [F01 首测](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/actions/F01/evaluate-0000-9b102a28/evaluation.json) · [F02 首测](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/actions/F02/evaluate-0000-d69a82ce/evaluation.json)
- 最新楼梯版本总仓 124 项测试通过、4 项跳过。S-HIM 76 项通过、5 项跳过，ES-WMP 31 项通过、1 项跳过。两个独立仓同步均为 100%，跨方法和隐私审计通过。

## 平地训练失稳诊断

F01 和 F02 到第 2500 轮、F03 和 F04 到第 2250 轮的标称评测均为 0/12。复核六份平地参考的关节角和速度，关节目标在 URDF 限位内，参考关节速度峰值为限值的 37–69%，参考角度折算动作约使用策略幅值上限的 74–79%。 [参考输入检查](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/flat-reference-diagnostic.json)

另在本机使用同口径 PhysX 做直接参考关节控制诊断。使用现有 40/1.0 PD 和原力矩限值，关节位置与速度项只用于构造诊断控制目标。四项各 12/12 回合走完整段，推进仍需训练。此批诊断仅用来区分参考关节目标可执行性与已训练策略失稳，物理筛选与已保存的参考版本继续沿用。

| 动作 | 目标沿轴速度（m/s） | 直接控制实测中位速度（m/s） | 最大倾角中位数（度） |
|---|---:|---:|---:|
| F01 | 0.55 | −0.009 | 16.1 |
| F02 | 1.05 | 0.283 | 12.2 |
| F03 | 1.55 | 0.701 | 12.1 |
| F04 | −0.55 | −0.390 | 21.4 |

逐起点数据见 [F01](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/diagnostics/reference-control/F01.json)、[F02](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/diagnostics/reference-control/F02.json)、[F03](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/diagnostics/reference-control/F03.json)、[F04](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/diagnostics/reference-control/F04.json)。

17:47 用户批准平地补训增加参考目标预热。某个平地动作跑完原冷启动预算仍未收敛时，保留全部原断点及评测，并单独创建一次补训。用冻结的同动作参考关节角和速度拟合标准 SuperMimic actor 的初始权重，先检查留出相位的归一化动作误差。之后由 SuperMimic 重新拟合世界模型、更新策略并使用同一组标称阈值和候选筛选规则。预热控制公式、仿真动力学、观测维度和模型导入接口均沿用原定义。 [补训批准](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/flat-bootstrap-review.json)

本机 16 环境 F01 预热短测的留出相位归一化动作平均绝对误差为 0.035。恢复时核对相同初始化凭证，从第 2 轮继续到第 3 轮。服务器 4 路均接续原冷启动训练；只有达到原预算仍未收敛的平地动作才触发预热补训。 [预热凭证](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/diagnostics/bootstrap-entry-verified/fresh/bootstrap.json) · [恢复凭证](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/diagnostics/bootstrap-entry-verified/resume/run_summary.json)

## 12 月 13 日旧版收尾与连续参考实验

旧版控制器停止领取新任务，四个已运行的训练分段自然完成。原队列状态保存在服务器原实验目录的 `retire-v7/queue.json`，其中的在途标记表示停领时的状态。最终快照和哈希见[收尾记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/retired-v7-final/manifest.json)。保留原有 F01、F02、F04 候选，不替换任何正式 AMP 池。

|动作|旧版末轮|满 20 秒回合|判断|
|---|---:|---:|---|
|F01|3500|29/29|全程横漂中位数 0.846 m。去重后新增一段 4 秒、8 周期的备选|
|F02|3500|0/29|16–36 帧结束，保留第 2250 轮已有候选|
|F05|3750|29/29|支撑脚滑移统计中位数 1.258 m/s，横漂超限|
|F06|3500|29/29|支撑脚滑移统计中位数 1.078 m/s|

[新 F01 MuJoCo 回放](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r1_cold_4gpu__collect/retired-v7-final/preview/F01-1.mp4)为第 5.96 至 9.96 秒，50 Hz 共 201 帧，逐帧 wmp30 回读通过。平均横滚 +1.89°，平均俯仰 +1.34°，左侧承重 43.4%，短段横漂 0.178 m。人工验收时应重点对比旧 F01 的左右负载与方向偏移。最长连续回合和裁切后的短段分别计分。

### 连续参考实验验收项

- 总仓 `958c7e4`，服务器 `/data/qyw/graduation/sol-go2-amp-20261213-continuous`。新建队列，首训不加载旧权重。恢复时校验参考、动力学、初始化、训练配方和折扣系数。每次保存的优化器断点不含回放缓冲，恢复后重新预热缓冲。
- 平地训练参考 1001 帧，50 Hz。目标窗口取内部同相位，位置连续累加，保留原随机起点和摔倒终止条件。20 秒为参考长度上限。标称收敛评测沿用原短时长并延续未来目标。通过后采集 20 秒并筛选 8 个完整步态周期。楼梯仍按已审核的平地起步段和六档起点课程执行。
- 仅对自举值施加对称工程限幅。平地时间截断延续相位，楼梯到达有限参考终点时置零。连续三次日志窗口价值损失超过 1000 警告，六次或非有限损失触发提前停止并保留证据，重新领取时从干净模型开始，沿用最多两次重试。
- F02 同种子 52002、32 环境、γ=0.99 和 0.97 各试跑 4 轮，基线从第 4 轮恢复至第 6 轮。只验证实现，正式队列维持 γ=0.99。不能据此认定任一折扣更优。
- 回归验证通过。总仓 132 项、S-HIM 76 项、ES-WMP 31 项通过，各跳过 4、5、1 项。两个独立仓同步及审计通过。
- F05 4096 环境编译短测完成 4 轮，策略更新跳过 0 次，[短测凭证](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r2_continuous_1001f__collect/pilot8/compiled/training/run_summary.json)。19:42:51（北京时间）[独立四卡队列](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261213_r2_continuous_1001f__collect/queue.json)领取 F01、F02、F03、F04。四卡均已核实单卡 4096 个环境、1001 帧、无恢复源，进入首段 1–1000 轮。前 500 轮仅拟合世界模型。收敛、最终轨迹和楼梯结果仍待后续评测。

## 12 月 13 日双机接力与单段验收

用户批准在首段合格后换动作。队列版本 `0a2007d`，主机实验目录 `/data/qyw/graduation/sol-go2-amp-20261213-warm`。每次平地评测直接做 29 个 20 秒闭环回合并筛选 8 个连续完整周期。首段通过即保留模型和片段并释放训练卡。最终入库仍需人工查看。F01、F02、F04 加载旧版第 4250、2250、4000 轮策略，保留修复版世界模型，重新初始化 Critic 线性层并清空策略和价值优化器动量。F03 直接复用修复版断点。副机 1 号卡独立跑 F06。每卡 4096 环境，本机只做采集和评测。

[五项验收记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/verified-5.json)包含模型、轨迹和视频哈希。五项均已核验模型与候选匹配，wmp30 逐帧回读一致，视频为原速 50 Hz。F01 对应的完整回合通过全程门槛，其他四项完整回合的横漂和位置误差超限，仅保留通过门槛的稳定短段。各独立预览文件权重为 1，尚未形成混合训练池。

|动作|采集轮次|时长（秒）|最大倾角（度）|支撑脚滑移（m/s）|
|---|---:|---:|---:|---:|
|[F01](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/F01.mp4)|1250|4.00|1.58|0.085|
|[F02](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/F02.mp4)|1250|3.36|1.84|0.117|
|[F03](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/F03.mp4)|1000|2.88|2.49|0.168|
|[F04](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/F04.mp4)|1250|4.00|2.83|0.063|
|[F06](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/F06.mp4)|800|3.84|5.28|0.075|

### 第六项平地候选

F05 第 650 轮的 29 个回合均因沿轴速度不足被淘汰。第 800 轮左移截取 193 帧、3.84 秒，速度 0.468 m/s，最大倾角 2.31°，支撑脚滑移 0.058 m/s。完整回合有横漂，截取的八个周期通过物理门槛。[F05 视频](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/F05.mp4) · [六项验收记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/verified-6.json)

六项共 1102 帧，按各片段首尾时间差累计 21.92 秒。均在本机完成模型哈希、逐帧 wmp30 读回、视频帧数和 50 Hz 校验。所选轮次是合格候选对应的模型，最后一个训练分段可继续自然保存至更高轮次。六项均待人工验收。

### 楼梯首批候选

三项均从平地启动进行 16 回合标称闭环测试，每项的 16 回合均通过全程检查。只保留裁切后再次满足连续三级支撑、滑移、碰撞和关节约束的候选。以下速度与倾角只描述裁切后的台阶段，时长按首尾时间差计算。[九项验收凭证](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/verified-9.json)

|动作|轮次|帧数|时长（秒）|最大倾角（度）|支撑脚滑移（m/s）|
|---|---:|---:|---:|---:|---:|
|[U01](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/U01.mp4)|1150|122|2.42|13.68|0.079|
|[U02](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/U02.mp4)|1650|120|2.38|22.14|0.335|
|[D01](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review/D01.mp4)|1100|148|2.94|12.81|0.068|

U02 的滑移距 0.34 m/s 阈值仅约 0.005 m/s，人工回放需要特别留意支撑期。三份模型已逐项校验 SHA256，候选通过 30 维逐帧回读和原速视频帧数校验。尚未人工批准或写入训练混合池。

### 2026-12-13 23:10 上楼候选更新与合并验收

[十项核验记录](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/combined-verified-10.json) 按动作给出视频、模型和数据相对路径及哈希。六项平地和两项下楼沿用 review 目录。U01、U02 采用 review-clearance 目录，旧版仅供追溯。十段均经原始 49 列轨迹、模型哈希、50 Hz 视频帧数和 wmp30 逐帧回读复核。F02 至 F06 的长回合有横向偏移，部分还存在根位置跟踪误差，保留的是独立通过检查的稳定短片段。全部待人工验收，不改训练池。

|动作|模型轮次|帧数|首级之后的立面接触|回放|
|---|---:|---:|---|---|
|U01 上 6 cm|1500|121|四足均为零|[原速](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review-clearance/U01.mp4)|
|U02 上 10 cm|2800|124|左后足累计 15 ms，其余为零|[原速](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review-clearance/U02.mp4)|

U02 第 2800 轮原始策略对应 review-clearance/actions/U02/best.pt，日志位于同级 training 目录。右前脚过棱后首个 5 ms 采样净空约 35～50 mm，膝关节屈曲峰值约 128～129°。原 1650 轮右前脚四级均顶住立面，退出推荐。按用户允许偶发轻碰的要求，筛选以同足连续两级触壁或单级累计至少 100 ms 作为撞阶拒绝条件，首级豁免始终按场景坐标计算。允许一次低净空或一次收腿不足，所有原始物理限制继续生效。

U03 仍未完成。第 8450 轮标称复测中，从参考第 0 帧开始的样本在第一级产生约 0.20 m 的前进滞后，末帧机身 x 为 1.592 m，未达到 1.62 m。保留这一失败记录，尚未选定模型。

### 2026-12-14 00:10 停训与历史步态筛选

用户下达 7500 轮封顶时，已超过上限的分支停止，保留既有断点。主机组合分支和副机落点分支均在 7500 轮停止。两台服务器的本项目训练与评测进程均已退出。仅复测历史权重，未启动 HIMLoco 或 S-HIM。

[总核验入口](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/review-index.json)保留十项自动筛选候选，另列一项人工查看的短片段。[批量报告](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/screen14/summary.json)覆盖主机 345 和副机 55 个断点。每个断点从 0 至 24 帧分别启动，核对了全部权重来源、哈希绑定和起步帧覆盖。10000 次试跑中 184 次到达终点，全程合格数为零。两次仅因终点未达而未过全程检查，对应历史第 7600、7750 轮。复采受 PhysX 并行数值差异影响，逐条记录实际起始帧。

第 7750 轮为此前已存在的权重。本地第 8 起始帧回合终点为 1.509 m，低于 1.620 m。按右后足落地截取 119 帧，片段内四足连续支撑三级，上升 0.556 m，滑移 0.294 m/s，最大倾斜 33.25°，侧向漂移 0.132 m，无连续撞阶、非足部碰撞或关节越限。仅片段通过，未入池。[原速视频](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/screen14/7750/U03-side.mp4) · [片段证据](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/screen14/7750/receipt.json) · [回读过的 wmp30 数据](../../../../runs/s_him/go2/01_amp_data/supermimic_v1/20261214_final_11clips__release/screen14/7750/U03-review.txt)。之前展示的 7500 轮全程视频保留为诊断对照，有连续撞阶、非足接触和关节越限。
