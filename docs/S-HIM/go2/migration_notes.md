# Go2 迁移状态与部署契约

最后更新：2026-11-30。Go2 训练任务已接入并完成 A1 主线对齐；本文区分**已完成项**、
**仍需实测的项**与**部署契约**，并保留宇树官方数值作为来源对照。

宇树官方来源 <https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/go2/go2_config.py>，
已拉取为子模块，固定提交 `276801e46c5d433564f24658bac64f254b7d2d4b`。

## 一、已完成项（代码位置）

| 项目 | 状态与实现 |
| :--- | :--- |
| 机器人资产与任务注册 | `s_him_go2_rough` / `himloco_go2_amp_rough` 已注册；URDF 来自 `third_party/upstream/unitree_rl_gym/resources/robots/go2/urdf/go2.urdf` |
| 资产清理 | `graduation/sim/himloco.py::prepare_blind_asset` 自底向上移除 `imu`、`radar` 与 8 个 `*_calflower*` 共 **10 个零质量叶链接**（它们没有可用惯量却带碰撞体），并校验剩余链接质量全为正；固定关节去除 `axis`；mesh 改绝对路径；缓存按内容原子更新 |
| 默认关节姿态 | 与官方一致：髋左 +0.1 / 右 −0.1 rad，前腿大腿 0.8、后腿 1.0、小腿 −1.5 rad；与 A1 主线完全相同，无需重映射 |
| 执行器 | **按 A1 主线对齐**：KP=40、KD=1.0、`action_scale=0.25`、`decimation=4`、`hip_reduction=1.0`；力矩/速度限幅取自 URDF（hip/thigh 23.7 Nm、calf 35.55 Nm；30.1 / 20.07 rad/s）。官方 20/0.5 作为来源记录保留 |
| 出生高度与高度目标 | 出生 0.42 m（与 A1 一致），机身目标 0.30 m；官方 0.42 m 出生、0.25 m 高度奖励目标已记录 |
| 自碰撞 | `self_collisions = 1`（关闭），与 A1 主线及官方语义一致 |
| 奖励基准 | 与 A1 主线逐项一致：`base_height_target=0.30`、`swing_clearance_target=0.10`、`swing_clearance=0.0`、其余 14 项权重相同，保证 ANN/SNN 与其他本体的公平对照 |
| 观测与关节顺序 | URDF 深度优先顺序 `FL/FR/RL/RR`，每腿 hip/thigh/calf；AMP 通过关节名重排到 canonical；checkpoint 保存 `robot` 与 `joint_names`，加载时校验 |
| 仿真控制周期 | 物理步长 0.005 s × `decimation=4` = 50 Hz 策略；与 A1 相同 |
| AMP 参考 | `go2_procedural_omni` 按 Go2 URDF 的髋偏置 0.1934/0.0465 m、髋连杆 0.0955 m、大小腿 0.213 m 重算 IK；11 条 clip 的 IK↔FK 往返误差 3e-8~6e-8，关节全部位于 URDF 限位内，抬脚 10.7 cm、站高 0.30 m；`wmp30` 30 维切片与在线观测顺序一致 |
| 零 GPU sim2sim | `scripts/eval_shim_mujoco.py --robot go2`：同一套预处理 URDF 构建 MuJoCo 场景，关节顺序、PD、`hip_reduction`、逐关节力矩裁剪与训练完全一致；支持平地与固定台阶，输出频谱、抬脚与楼梯攀爬 |
| 回放入口一致性 | `scripts/play_shim.py` 会校验 `--robot` 与 `--task` 是否属于同一本体，避免用 A1 场景回放 Go2 权重 |

## 二、仍需实测/确认的项

| 项目 | 说明 |
| :--- | :--- |
| AMP 动力学回放 | 已完成（见 2.1）：11/11 clip 通过力矩不饱和与承重检查；开环 PD 存在 3.4~6.2 cm 静态下沉，需策略前馈补偿 |
| 域随机化 | 目前与 A1 共用同一套负载/惯量/摩擦/推力/噪声范围，尚未按 Go2 实际硬件重标 |
| 台阶尺寸归一化 | 评测暂沿用 A1 的 `0.04/0.08/0.12/0.16 m`；Go2 腿长 0.426 m，建议后续按腿长比例给出 Go2 专用档位 |
| 真机部署 | 见第三节契约；TorchScript 导出、历史缓冲、观测归一化、动作裁剪、站立切换与急停均未在真机链路上验证 |
| 独立归档仓 | `repos/S-HIM` 不携带 `third_party/upstream/unitree_rl_gym`，Go2 配置只能 `load_config`；`prepare_blind_asset` 会给出明确的 `FileNotFoundError` 提示 |

### 2.1 AMP 动力学回放结果（2026-11-30）

命令：`python scripts/eval_shim_mujoco.py --robot go2 --validate-amp --amp-json-out runs/s-him-long/amp_replay/go2.json`
（零 GPU，MuJoCo 3.16；A1 对照用 `--robot a1`，结果在 `amp_replay/a1.json`）

回放方式：50 Hz（4×5 ms 子步）、与训练完全相同的 PD（40/1.0）、逐关节力矩限幅与关节顺序；
水平方向用弹簧-阻尼虚拟龙门架跟踪参考机身轨迹，横滚/俯仰/偏航跟随参考姿态，**竖直方向自由**，
使四条腿真正承重、接触力与摩擦为物理量。

| 指标 | Go2（11 条 clip） | A1 对照 |
| :--- | :--- | :--- |
| 参考片段支撑相世界系滑移 | `0.000 mm`（弧线 `1.07 mm`） | 同 |
| 开环关节跟踪 `p95` | `13.7~19.8°`（RMSE `6.2~9.1°`） | `10.6~15.0°` |
| 峰值力矩 / 限幅 | `0.40~0.53`（余量约 2×） | `0.26~0.45` |
| 稳态机身高度 | `0.238~0.266 m`（目标 0.30，下沉 3.4~6.2 cm） | `0.273~0.285 m` |
| 抬脚净空 `p95` | `28~60 mm` | `48~72 mm` |
| 支撑期净漂移 | `19~41 mm` | `10~49 mm` |

结论：
1. **运动学与力矩层面可执行**：参考片段自身零滑步、关节全在限位内，回放中力矩峰值不超过限幅的 53%，11/11 通过；
2. **开环 PD 不足以精确复现**：合成片段只给运动学目标，不含重力前馈，机身随自重下沉 3.4~6.2 cm
   （Go2 比 A1 重、腿更长，同 `Kp=40` 下沉更多），抬脚净空随之下降；策略在训练中会用动作偏置补回
   （实测站立静态偏置约 `5.9~8.6°`，远小于 `action_scale=0.25 rad`）；
3. 因此 AMP 项应视为**风格先验**而非轨迹跟踪目标：判别器只约束状态分布，不要求足端逐帧复现；
4. 若要进一步减小开环下沉，可优先提高站立目标的 PD 前馈（部署侧）或在奖励中保留 `base_height`，
   而不是继续加大 AMP 权重。

## 三、Go2 部署契约（与训练端逐项对应）

- **控制频率**：50 Hz（`dt = 0.02 s`），物理 200 Hz，`decimation = 4`。
- **关节顺序**：`FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf, RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf`（URDF 深度优先）。导出端必须按此顺序收发，不得使用 A1 的 `FR/FL/RR/RL`。
- **默认姿态**：`[+0.1, 0.8, −1.5, −0.1, 0.8, −1.5, +0.1, 1.0, −1.5, −0.1, 1.0, −1.5]` rad。
- **动作映射**：`q_target = q_default + 0.25 · a`，髋关节再乘 `hip_reduction = 1.0`；动作按策略输出裁剪到 `±100`。
- **力矩**：`tau = clip(Kp · (q_target − q) − Kd · q̇, ±τ_max)`，`Kp=40`、`Kd=1.0`，`τ_max` 逐关节取 `[23.7, 23.7, 35.55]` 循环。
- **单帧观测 45 维**：`cmd(3)×[2, 2, 0.25]` → `ω_body(3)×0.25` → `projected_gravity(3)` → `(q − q_default)(12)` → `q̇(12)×0.05` → `last_action(12)`；整体裁剪到 `±100`。
- **历史**：6 帧 × 45 维 = 270 维输入，**最新帧在前**（与 `scripts/eval_shim_mujoco.py` / 训练 adapter 一致）。
- **机身高度目标**：0.30 m；出生 0.42 m。
- **导出**：`graduation/methods/s_him/export.py::check_and_export` 的 TorchScript 前向即上述 270 维 → 12 维动作；导出时须同时保存 `robot="go2"` 与 `joint_names` 以阻止跨本体误用。

## 四、宇树官方数值对照（来源记录）

官方 Go2：目标高度 0.25 m，出生高度 0.42 m，KP=20、KD=0.5、`action_scale=0.25`、`decimation=4`，
`self_collisions=1`（关闭），默认关节角与本项目一致。
本项目**按 A1 主线对齐**后采用 KP/KD=40/1.0、高度目标 0.30 m、出生 0.42 m，
差异仅用于本体间公平对照；真机部署时仍需按官方 20/0.5 重新标定并核对部署程序与实际关节顺序。

## 五、其他本体盲走项目的高度核查

2026-11-30 核查实际训练入口与奖励实现。

| 项目 | 实际高度设置 | 生效方式 |
| :--- | :--- | :--- |
| Unitree unitree_rl_gym | `base_height_target=0.25 m` | 继承 `base_height` 权重为 0，默认不通过此项约束高度 |
| Genesis 官方 Go2 locomotion | 0.30 m | 训练入口 `base_height` 权重 −50，平地绝对机身 z 误差 |
| Teddy-Liao walk-these-ways-go2 | 机器人配置 0.34 m，训练脚本覆盖为 0.30 m | `base_height` 权重置 0，通过 jump 项跟踪 0.30 m + 高度指令 |

来源
- <https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot_config.py>
- <https://github.com/Genesis-Embodied-AI/Genesis/blob/main/examples/locomotion/go2_train.py>
- <https://github.com/Teddy-Liao/walk-these-ways-go2/blob/main/scripts/train.py>
- <https://github.com/Teddy-Liao/walk-these-ways-go2/blob/main/go2_gym/envs/rewards/corl_rewards.py>

用户已确认 Go2 的奖励目标高度与 AMP 参考站高均采用 0.30 m；上表 0.25 m 与 0.34 m 仅作来源对照。
