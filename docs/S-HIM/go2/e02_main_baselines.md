# Go2 · E02 主基线

[返回 Go2](README.md) · [启动入口](../README.md) · [全部运行](../../../runs/s_him/go2/README.md)

这是新实验组。历史 Go2 B0 与短续训分别列在 [E00](e00_b0.md) 和 [E01](e01_aux_budget.md)。[A1 第 5000 轮](../a1/e02_main_baselines.md) 不作为 Go2 结果。

|方法参数|环境任务|网络实现|
|---|---|---|
|shim|s_him_go2_b0_reflex_climb|[S-HIM](../../../graduation/methods/s_him/policy.py)|
|ann|himloco_go2_b0_reflex_climb|[HIMLoco](../../../graduation/sim/himloco.py)|
|ppo-mlp|himloco_go2_b0_reflex_climb|[PPO-MLP](../../../graduation/methods/ppo_mlp/policy.py)|
|fully-snn|himloco_go2_b0_reflex_climb|[FullySNN RMA](../../../graduation/methods/fully_snn/rma.py)|

后两种方法复用 ANN 的任务环境，策略由 method 单独选择。[任务分派](../../../scripts/train_shim.py) · [训练实现](../../../graduation/experiments/blind.py)

|设置|实现位置|
|---|---|
|Go2 资产、关节控制、初始姿态|[本体](../../../graduation/legacy/s_him/go2/robot.py)|
|地形、观察量和奖励基础值|[通用基础](../../../graduation/legacy/s_him/common/base.py) · [粗糙地形](../../../graduation/legacy/s_him/common/rough.py)|
|B0 的奖励、指令课程和网络参数覆盖|[基线](../../../graduation/legacy/s_him/go2/baselines.py)|
|接触终止与连续倾斜复位|[资产配置](../../../graduation/legacy/s_him/go2/robot.py) · [仿真逻辑](../../../graduation/sim/himloco.py)|
|可选 AMP 的 11 段动作|[Go2 生成入口](../../../graduation/rl/amp_motions/go2.py) · [速度与采样权重](../../../graduation/rl/amp_motions/common.py) · [判别器](../../../graduation/rl/amp.py)|

新实验使用当前代码的持续倾斜复位。历史数据需要核对当时版本，不能把新终止条件追记到旧结果。
