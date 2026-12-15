"""Isaac Lab Unitree A1 blind rough-terrain environment factory and progressive velocity curriculum.

--- [教学导读] ---
【为什么 S-HIM 在粗糙地形上必须配合 `configure_progressive_command_curriculum`（渐进速度课程）？】
如果在训练第 0 轮就直接给刚随机初始化的脉冲网络下发 `±2.0 m/s` 高速指令：
1. 机器人在楼梯/崎岖坡上一迈大步就摔倒重置，根本攒不够存活步数学习状态估计器；
2. 线速度追踪奖励高斯核 $\\exp(-\\|v_{\\text{cmd}} - v\\|^2 / \\sigma)$ 在大误差下梯度几乎为 0！
因此我们从温和的 `[-0.2, 0.2] m/s` 起步，每当高低速两组环境的平均单步速度追踪得分双双跨过上限的 `threshold=0.70`（L4 配置经验值：静止不动最高只能拿到 `0.684`，`0.70` 既能严格过滤偷懒罚站策略，又不会像 `0.80` 那样在复杂楼梯换向时卡死课程），自动将速度上限拓宽 `+0.2 m/s`，直至解锁全向高速 `[-2.0, 2.0] m/s`！
"""

from copy import deepcopy
from types import MethodType


def configure_progressive_command_curriculum(
    core, *, init_x, init_y=None, max_x=None, step=0.2, threshold=0.8, stratify=False,
):
    """Install a progressive velocity command curriculum on one HIMLoco core.

    Linear velocity ranges are symmetric in m/s. The initial lateral half-range
    defaults to ``min(init_x, 1.0)`` and an explicit zero disables lateral commands.
    The forward ceiling defaults to the core's configured command curriculum
    limit, and the lateral ceiling is the smaller of that limit and 1.0 m/s.

    After at least one episode length, a reset evaluates the tracking rewards
    accumulated from resets in the window. Each non-empty velocity group must
    exceed ``threshold`` of the maximum per-step linear tracking reward. A promotion
    adds ``step`` to the active half-ranges up to their ceilings. The first 20%
    of environment IDs can sample forward speeds beyond 1.0 m/s by default.
    Stratification assigns every fifth ID to that group in batches of at least five.

    --- [教学导读] ---
    地形列按环境编号分段。每五个环境分配一个高速样本，使各地形列都有近似相同的高速比例。
    """
    import torch

    target_max_x = core.cfg.commands.max_curriculum if max_x is None else max_x
    max_y = min(1.0, target_max_x)
    init_y = min(init_x, 1.0) if init_y is None else init_y
    core.cfg.commands.curriculum = True
    core.cfg.commands.max_curriculum = target_max_x
    core.command_ranges["lin_vel_x"] = [-init_x, init_x]
    core.command_ranges["lin_vel_y"] = [-init_y, init_y] if init_y else [0.0, 0.0]
    hold_episode_commands = getattr(core.cfg.commands, "hold_episode_commands", False)

    def _high_vel_mask(self, env_ids):
        if stratify and self.num_envs >= 5:
            return env_ids % 5 == 0
        return env_ids < int(self.num_envs * 0.2)

    def _resample_commands(self, env_ids):
        # [教学] 上游先在第 20 秒调用回调，再做回合重置。只在重置时重抽，
        # 否则课程会用新指令评判旧回合的位移。
        if hold_episode_commands and not inside_original_reset:
            env_ids = env_ids[self.episode_length_buf[env_ids] == 0]
        if len(env_ids) == 0:
            return

        cur_x_lo, cur_x_hi = self.command_ranges["lin_vel_x"]
        cur_y_lo, cur_y_hi = self.command_ranges["lin_vel_y"]
        low_x_lo, low_x_hi = max(cur_x_lo, -1.0), min(cur_x_hi, 1.0)
        samples = self.commands.new_empty(len(env_ids))
        self.commands[env_ids, 0] = samples.uniform_(low_x_lo, low_x_hi)
        self.commands[env_ids, 1] = samples.uniform_(cur_y_lo, cur_y_hi)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = samples.uniform_(*self.command_ranges["heading"])
        else:
            self.commands[env_ids, 2] = samples.uniform_(*self.command_ranges["ang_vel_yaw"])

        high_vel_env_ids = env_ids[_high_vel_mask(self, env_ids)]
        high_x = self.commands.new_empty(len(high_vel_env_ids)).uniform_(cur_x_lo, cur_x_hi)
        self.commands[high_vel_env_ids, 0] = high_x
        self.commands[high_vel_env_ids, 1] *= high_x.abs() < 1.0

        cutoff = min(0.2, 0.5 * max(abs(cur_x_lo), abs(cur_x_hi)))
        self.commands[env_ids, :2] *= (self.commands[env_ids, :2].norm(dim=1) > cutoff).unsqueeze(1)

    def _split_velocity_groups(self, env_ids):
        high_vel = _high_vel_mask(self, env_ids)
        return env_ids[high_vel], env_ids[~high_vel]

    def _expand_command_ranges(self):
        ceilings = (("lin_vel_x", target_max_x), ("lin_vel_y", max_y if init_y > 0 else 0.0))
        for axis, ceiling in ceilings:
            if ceiling > 0.0:
                expanded = self.command_ranges[axis][1] + step
                half_range = ceiling if expanded >= ceiling else min(round(expanded, 6), ceiling)
                self.command_ranges[axis] = [-half_range, half_range]

    inside_original_reset = False

    def update_command_curriculum(self, env_ids):
        if inside_original_reset or len(env_ids) == 0:
            return

        tracking = self.episode_sums["tracking_lin_vel"]
        reward_threshold = threshold * self.reward_scales["tracking_lin_vel"]
        for group in _split_velocity_groups(self, env_ids):
            if len(group) and not (tracking[group].mean() / self.max_episode_length > reward_threshold):
                return
        _expand_command_ranges(self)

    core._resample_commands = MethodType(_resample_commands, core)
    core.update_command_curriculum = MethodType(update_command_curriculum, core)
    if hasattr(core, "reset_idx"):
        orig_reset_idx = core.reset_idx
        group_sums = [0.0, 0.0]
        group_counts = [0, 0]
        last_eval_step = int(getattr(core, "common_step_counter", 0))

        def reset_idx(self, env_ids):
            nonlocal inside_original_reset, last_eval_step

            if len(env_ids) and getattr(self, "init_done", True):
                tracking = self.episode_sums["tracking_lin_vel"]
                for index, group in enumerate(_split_velocity_groups(self, env_ids)):
                    if len(group):
                        group_sums[index] += tracking[group].sum().item()
                        group_counts[index] += len(group)

            # The legacy reset zeroes these rewards and may invoke its modulo-based update.
            was_inside_original_reset = inside_original_reset
            inside_original_reset = True
            try:
                orig_reset_idx(env_ids)
            finally:
                inside_original_reset = was_inside_original_reset

            current_step = int(getattr(self, "common_step_counter", 0))
            if current_step - last_eval_step < self.max_episode_length or not any(group_counts):
                return

            reward_threshold = threshold * self.reward_scales["tracking_lin_vel"]
            if all(
                (total / count) / self.max_episode_length > reward_threshold
                for total, count in zip(group_sums, group_counts)
                if count
            ):
                _expand_command_ranges(self)
            group_sums[:] = [0.0, 0.0]
            group_counts[:] = [0, 0]
            last_eval_step = current_step

        core.reset_idx = MethodType(reset_idx, core)

    if getattr(core, "commands", None) is not None:
        core._resample_commands(torch.arange(core.num_envs, device=core.device))


def himloco_policy_kwargs(train):
    """Select the native ANN constructor options from the shared policy section."""
    fields = ("init_noise_std", "actor_hidden_dims", "critic_hidden_dims", "activation")
    return {name: train["policy"][name] for name in fields}


def himloco_algorithm_kwargs(train):
    """Select the native HIMPPO options from the shared algorithm section."""
    fields = (
        "value_loss_coef", "use_clipped_value_loss", "clip_param", "entropy_coef", "num_learning_epochs",
        "num_mini_batches", "learning_rate", "schedule", "desired_kl", "gamma", "lam", "max_grad_norm",
    )
    return {name: train["algorithm"][name] for name in fields}


def himloco_ppo_with_lr_floor(base, lr_min):
    """Apply the requested LR floor at each native adaptive PPO assignment.

    --- [教学导读] ---
    上游实现逐小批量更新学习率，然后同步给 PPO 优化器和估计器。
    在赋值时限幅能让同一轮的每个小批量都守住下限，并保留原版 KL 规则。
    """
    class PPOWithLRFloor(base):
        @property
        def learning_rate(self):
            return self._learning_rate

        @learning_rate.setter
        def learning_rate(self, value):
            self._learning_rate = max(lr_min, value)

    return PPOWithLRFloor


def _reward_swing_clearance(self):
    """Single-sided, world-frame swing-foot clearance penalty (zero baseline bias).

    For every foot the terrain-relative clearance ``h`` is the world-frame foot
    height minus the terrain height sampled below it, with the 2 cm A1 foot-sphere
    radius removed. The per-foot requirement is ``target`` on flat ground. The
    ``l1_dual`` mode additionally looks at the terrain up to 12 cm ahead along the
    foot's horizontal travel: if a step of height ``dz`` is approaching, the foot
    must clear it by ``step_margin`` instead. The requirement is

        required = clamp(max(target, dz + step_margin), max=max_height)

    so the encouraged lift is ``target`` on flat ground, ``step + margin`` when a
    riser is ahead, and never more than ``max_height`` (default 20 cm, inside the
    A1 leg workspace). The raw reward is ``sum(h_shortfall * v_xy)`` with ``v_xy``
    clipped to 3 m/s; it is non-negative and only becomes a penalty through the
    negative scale. A planted foot has ``v_xy = 0`` and contributes nothing at any
    height; a foot above the requirement contributes nothing.

    --- [教学导读] ---
    【为什么要“双目标”，而不是把抬脚目标直接套在前方台阶上？】
    旧前瞻把“参考地面”换成前方 12 cm 内的最高踏面，但 target 仍是 11.5 cm，
    于是 12 cm 台阶要求脚抬到 `12 + 11.5 = 23.5 cm`、16 cm 台阶要求 `29.5 cm`——
    这已经接近 A1 关节限位下的极限折叠姿态（膝盖几乎收进腹部），远离小跑流形，
    力矩与能耗都不可接受。正确做法是把两件事分开：
      ① 平地抬脚：相对**脚下**地面抬 `target`（0.10 m，正常摆动）；
      ② 越障余量：相对**前方最高踏面**只需再高 `step_margin`（0.03 m）。
    再把总需求用 `max_height = 0.20 m` 截断，保证 16 cm 台阶也能用 20 cm 抬脚跨过，
    而不会把策略逼成“每步收腿跳”。
    """
    import torch

    target = float(getattr(self.cfg.rewards, "swing_clearance_target", 0.10))
    mode = getattr(self.cfg.rewards, "swing_clearance_mode", "squared")
    velocity = self.feet_vel[:, :, :2]
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    clearance = self._get_feet_heights() - 0.02

    if mode == "l1_dual":
        step_margin = float(getattr(self.cfg.rewards, "swing_clearance_step_margin", 0.03))
        max_height = float(getattr(self.cfg.rewards, "swing_clearance_max_height", 0.20))
        required = torch.full_like(clearance, target)
        if self.cfg.terrain.mesh_type != "plane":
            x, y, z, w = self.base_quat.unbind(-1)
            heading = torch.stack((1 - 2 * (y.square() + z.square()), 2 * (x * y + w * z)), dim=-1)
            heading = torch.nn.functional.normalize(heading, dim=-1)
            direction = torch.where(speed > 0.05, velocity / speed.clamp_min(0.05), heading[:, None])
            positions = self.feet_pos.unsqueeze(2).expand(-1, -1, 3, -1).clone()
            offsets = velocity.new_tensor((0.0, 0.06, 0.12))
            positions[..., :2] += direction.unsqueeze(2) * offsets[None, None, :, None]
            surface = self.terrain.get_terrain_heights(positions.flatten(1, 2)).reshape_as(positions[..., 0])
            terrain_below = self.feet_pos[..., 2] - 0.02 - clearance
            step_up = (surface.amax(dim=-1) - terrain_below).clamp_min(0.0)
            required = (step_up + step_margin).clamp_min(target).clamp_max(max_height)
        shortfall = (required - clearance).clamp_min(0.0)
    else:
        if mode == "squared":
            clearance = clearance.clamp_min(0.0)
        shortfall = (target - clearance).clamp_min(0.0)
        if mode == "squared":
            shortfall = shortfall.square()
    return (shortfall * speed.squeeze(-1).clamp_max(3.0)).sum(dim=1)


def _reward_a1_air_time(self):
    """Reward a completed swing relative to the configured A1 duration.

    --- [教学导读] ---
    落地时只结算一次滞空时间，保留一帧接触滤波。A1 目标用 0.24 秒，
    避免直接沿用大型四足 0.5 秒阈值而把正常小跑一直算成负分。
    """
    import torch

    contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
    filtered = contact | self.last_contacts
    self.last_contacts = contact
    touchdown = (self.feet_air_time > 0.0) & filtered
    self.feet_air_time += self.dt
    reward = ((self.feet_air_time - self.cfg.rewards.air_time_target) * touchdown).sum(dim=1)
    self.feet_air_time *= ~filtered
    return reward * (torch.linalg.vector_norm(self.commands[:, :2], dim=1) > 0.1)


def install_climb_aware_terrain_curriculum(core, bonus, height_reference):
    """Promote terrain progress using horizontal distance plus a vertical-climb bonus.

    The stock legged-gym curriculum compares only the horizontal displacement from
    the spawn origin against ``terrain_length / 2``. Pyramid stairs put the robot on
    a 3 m platform in the cell centre and span ~8 x 0.31 m of steps, so the cell edge
    sits at almost exactly that threshold: climbing all the way up still measures
    ~3.9 m and an up-stairs environment is demoted for "walking too little".
    This wrapper adds ``bonus * max(0, z - z_origin - height_reference)`` to the
    displacement before both the promotion and the demotion decision. ``bonus = 0``
    reproduces the upstream behaviour exactly.

    --- [教学导读] ---
    【为什么用“高度增量”补位移】
    上楼梯时真正做功的是垂直爬升，但原版只看水平距离：爬完 8 级（约 1.1~1.8 m 高）
    水平才走 3.9 m，恰好卡在 4 m 晋级线下，于是“爬得越好、越容易被判走得太少”。
    把高度增量按系数 `bonus` 加到位移上，等于承认“爬 1 m 约等于多走 bonus 米”；
    `height_reference` 用目标站高 0.30 m 扣掉出生时的基线，平地增量约为 0，
    所以不会给平地环境额外奖励。降级判据也使用同一“有效进度”，避免爬了台阶仍被降级。
    """
    import torch

    update = core._update_terrain_curriculum

    def climb_aware(env_ids):
        if not core.init_done or len(env_ids) == 0:
            return update(env_ids)
        horizontal = torch.linalg.vector_norm(
            core.root_states[env_ids, :2] - core.env_origins[env_ids, :2], dim=1)
        climb = (core.root_states[env_ids, 2] - core.env_origins[env_ids, 2]
                 - float(height_reference)).clamp_min(0.0)
        progress = horizontal + float(bonus) * climb
        move_up = progress > core.terrain.env_length / 2
        move_down = (progress < torch.linalg.vector_norm(core.commands[env_ids, :2], dim=1)
                     * core.max_episode_length_s * 0.5) * ~move_up
        core.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        core.terrain_levels[env_ids] = torch.where(
            core.terrain_levels[env_ids] >= core.max_terrain_level,
            torch.randint_like(core.terrain_levels[env_ids], core.max_terrain_level),
            torch.clip(core.terrain_levels[env_ids], 0))
        core.env_origins[env_ids] = core.terrain_origins[
            core.terrain_levels[env_ids], core.terrain_types[env_ids]]

    core._update_terrain_curriculum = climb_aware


def protect_low_speed_terrain_curriculum(core, minimum_distance):
    """Skip terrain demotion for short command horizons while retaining promotion.

    --- [教学导读] ---
    理论指令位移不足时，回合末走不到晋级线是课程本身的限制。
    仅跳过这一组的潜在降级，已走过半块地形的环境仍走原本晋级路径。
    """
    import torch

    update = core._update_terrain_curriculum

    def guarded(env_ids):
        if not core.init_done:
            return update(env_ids)
        requested = torch.linalg.vector_norm(core.commands[env_ids, :2], dim=1) * core.max_episode_length_s
        travelled = torch.linalg.vector_norm(core.root_states[env_ids, :2] - core.env_origins[env_ids, :2], dim=1)
        eligible = (requested >= minimum_distance) | (travelled > core.terrain.env_length / 2)
        return update(env_ids[eligible])

    core._update_terrain_curriculum = guarded


def install_swing_clearance_reward(*core_classes):
    """Attach ``_reward_swing_clearance`` to legacy core classes before reward registration.

    The method must exist on the class (not the instance) because
    ``_prepare_reward_function`` resolves ``getattr(self, "_reward_<name>")``
    during ``HIMCore.__init__`` while it builds ``reward_functions`` and applies
    the ``dt`` scaling contract. Installing it afterwards would require manually
    re-registering the name, scale, bound function and episode-sum buffer.

    --- [教学导读] ---
    `HIMCore.__init__` 在构造末尾就调用 `_prepare_reward_function()`：它先删掉权重为 0 的项、
    把非零权重统一乘以 `dt`，再 `getattr(self, "_reward_<name>")` 绑定函数并分配
    `episode_sums`。如果等 core 构造完再挂函数，就必须手动补齐这四个结构，容易漏缩放。
    因此这里在 `HIMLabEnv(cfg)` 构造**之前**把函数挂到类上，让旧逻辑原封不动地完成注册。
    权重为 `0.0` 的旧配置会被自动剔除，旧实验零影响。
    """
    for core_cls in core_classes:
        core_cls._reward_swing_clearance = _reward_swing_clearance


def prepare_blind_asset(legacy):
    """Prepare a Go2 simulation asset without zero-mass auxiliary leaf bodies.

    The upstream SolidWorks URDF contains fixed leaf links that carry no usable
    inertia: ``imu``/``radar`` declare ``mass = 0`` and ``*_calflower`` /
    ``*_calflower1`` omit ``<inertial>`` entirely while still owning collision
    primitives. PhysX and MuJoCo both require every collision-bearing rigid body
    to have positive mass, so those leaves are removed from a cached copy. The
    parent bodies already provide the load-bearing collision geometry (``calf``
    has its own cylinder), so stair/terrain contact is preserved. Remaining links
    must all have positive mass; any non-fixed or non-leaf massless body raises.
    Mesh references are rewritten to absolute paths and the cache is updated
    atomically only when its content changes.

    --- [教学导读] ---
    【为什么这 10 个链接必须删掉？】
    1. `imu` / `radar`：显式写 `mass = 0`，且没有碰撞体，属于纯挂点。
    2. 每条腿的 `*_calflower` / `*_calflower1`（共 8 个）：**完全没有 `<inertial>` 段**，
       但 SolidWorks 导出时给它们保留了 `<collision>`（小腿外壳装饰壳体）。
       PhysX 的 URDF importer 只会打印 `No mass specified for link ...` 警告，然后按
       “零质量刚体”处理；MuJoCo 更严格，直接报 mass must be positive。
       零质量碰撞体会让接触求解器得到无穷大加速度，表现为小腿抖动、穿透或接触力尖峰。
    3. 这些壳体不承担任何结构作用：`FL_calf` 本身已有半径 0.046 m、长度 0.213 m 的圆柱碰撞体，
       足端另有半径 0.022 m 的球；删掉装饰壳后台阶/地面接触完全保留。
    删除后强制校验：剩余每个链接都必须有正质量，否则立刻报错，避免把新版本 URDF 的
    未预期结构悄悄带进仿真。
    """
    if legacy.asset.name != "go2":
        return
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from tempfile import NamedTemporaryFile
    from graduation.paths import ROOT

    source = Path(legacy.asset.file)
    if not source.is_file():
        raise FileNotFoundError(
            f"Go2 URDF not found: {source}. The standalone archive repository does not vendor "
            "third_party/upstream/unitree_rl_gym; run inside the umbrella project or add the submodule."
        )
    tree = ET.parse(source)
    root = tree.getroot()

    def link_mass(link):
        mass = link.find("inertial/mass")
        return None if mass is None else float(mass.get("value"))

    removed = []
    # [教学] 必须自底向上剥离：calflower 是零质量链，calflower1 是它的子节点，
    # 只按名字删会先撞上“仍有子节点”的合法结构，因此每轮只删“无子节点”的零质量叶子。
    while True:
        joints = root.findall("joint")
        parents = {joint.find("parent").get("link") for joint in joints}
        massless = [link for link in root.findall("link")
                    if link_mass(link) is None or link_mass(link) <= 0.0]
        leaves = [link for link in massless if link.get("name") not in parents]
        if not leaves:
            break
        for link in leaves:
            name = link.get("name")
            joint = next((j for j in joints if j.find("child").get("link") == name), None)
            if joint is None:
                raise ValueError(f"Massless Go2 root or orphan link cannot be removed: {name}")
            if joint.get("type") != "fixed":
                raise ValueError(f"Cannot remove actuated massless body: {name}")
            root.remove(joint)
            root.remove(link)
            removed.append(name)

    # [教学] 固定关节不应带旋转轴，MuJoCo 的 URDF 解析器会拒绝这种写法。
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            axis = joint.find("axis")
            if axis is not None:
                joint.remove(axis)

    remaining = {link.get("name"): link_mass(link) for link in root.findall("link")}
    bad = {name: mass for name, mass in remaining.items() if mass is None or mass <= 0.0}
    if bad:
        raise ValueError(f"Go2 asset still contains non-positive-mass links: {bad}")

    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        path = source.parent.parent / filename.split("/", 3)[-1] if filename.startswith("package://") else source.parent / filename
        mesh.set("filename", str(path.resolve(strict=True)))
    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    output = ROOT / "runs/.cache/go2/go2_blind.urdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or output.read_bytes() != content:
        with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            temporary.write(content)
        Path(temporary.name).replace(output)
    legacy.asset.file = str(output)


def install_tilt_termination(core, step_dt):
    """Terminate after 0.5 s of continuous body tilt strictly above 70 degrees.

    --- [教学导读] ---
    机身系单位重力的 z 分量为 -cos(倾角)，直立时为 -1，侧躺时接近 0。
    每个环境独立按控制周期计数，20 ms 对应连续 25 步。回正或复位即清零，
    避免把不同回合或多次短暂碰撞的倾斜时间累加。接触和超时仍由原逻辑判断。
    """
    import math
    import torch

    threshold = -math.cos(math.radians(70.0))
    steps = math.ceil(0.5 / step_dt)
    count = torch.zeros(core.num_envs, device=core.device, dtype=torch.int32)
    original_check = core.check_termination
    original_reset = core.reset_idx

    def check_termination():
        original_check()
        tilted = core.projected_gravity[:, 2] > threshold
        count.add_(1).masked_fill_(~tilted, 0)
        core.reset_buf.logical_or_(count >= steps)

    def reset_idx(env_ids):
        count[env_ids] = 0
        return original_reset(env_ids)

    core.check_termination = check_termination
    core.reset_idx = reset_idx


def make_blind_env(args):
    """Build the A1 scene with the requested terrain, rewards, and command curriculum."""
    from himloco_lab.adapter import LegacyRunnerAdapter
    from himloco_lab.core import HIMCore, HIMFieldCore
    from himloco_lab.env import HIMLabEnv
    from himloco_lab.env_cfg import make_env_cfg

    from graduation.legacy import class_to_dict, load_config
    from graduation.legacy.base.s_him_base_config import SHIMBaseCfg, SHIMBaseCfgPPO
    from graduation.sim.blind_logic import configure_blind_rewards, diagonal_trot, terrain_adaptive_lin_vel_z

    num_envs = getattr(args, "num_envs", None)
    task = getattr(args, "task", None)
    if task is None:
        legacy = deepcopy(SHIMBaseCfg())
        defaults = class_to_dict(SHIMBaseCfgPPO())
        if num_envs is not None:
            legacy.env.num_envs = num_envs
    else:
        legacy, defaults = load_config(task, num_envs)
    if getattr(args, "terrain", None) == "flat":
        legacy.terrain.mesh_type = "plane"
        legacy.terrain.curriculum = False
    climb_override = getattr(args, "terrain_climb_bonus", None)
    if climb_override is not None:
        legacy.terrain.curriculum_climb_bonus = float(climb_override)

    configure_blind_rewards(legacy, args)
    prepare_blind_asset(legacy)
    cfg = make_env_cfg(legacy, 4, args.device)
    cfg.seed = getattr(args, "seed", defaults["seed"])
    # [教学] 必须在 HIMLabEnv 构造前挂载：HIMCore.__init__ 内部会立即执行
    # `_prepare_reward_function()`，届时才按 `dt` 契约注册新奖励项。
    install_swing_clearance_reward(HIMCore, HIMFieldCore)
    if getattr(legacy.rewards.scales, "diagonal_trot", 0.0):
        HIMCore._reward_diagonal_trot = diagonal_trot
        HIMFieldCore._reward_diagonal_trot = diagonal_trot
    env = HIMLabEnv(cfg)
    if getattr(legacy.rewards, "terrain_adaptive_lin_vel_z", False):
        index = env.core.reward_names.index("lin_vel_z")
        env.core.reward_functions[index] = MethodType(terrain_adaptive_lin_vel_z, env.core)
    if hasattr(legacy.rewards, "air_time_target"):
        index = env.core.reward_names.index("feet_air_time")
        env.core.reward_functions[index] = MethodType(_reward_a1_air_time, env.core)
    climb_bonus = float(getattr(legacy.terrain, "curriculum_climb_bonus", 0.0))
    if climb_bonus:
        install_climb_aware_terrain_curriculum(
            env.core, climb_bonus, getattr(legacy.rewards, "base_height_target", 0.30))
    minimum_distance = getattr(legacy.terrain, "curriculum_min_downgrade_distance", None)
    if minimum_distance is not None and legacy.terrain.curriculum:
        protect_low_speed_terrain_curriculum(env.core, minimum_distance)
    commands = legacy.commands
    init_x = getattr(args, "cmd_curriculum_init_x", None)
    if init_x is not None or getattr(commands, "progressive_curriculum", False):
        if init_x is None:
            init_x = commands.curriculum_init_x
        if init_x is None:
            init_x = max(map(abs, commands.ranges.lin_vel_x))
        init_y = getattr(args, "cmd_curriculum_init_y", None)
        configure_progressive_command_curriculum(
            env.core,
            init_x=init_x,
            init_y=init_y if init_y is not None else commands.curriculum_init_y,
            max_x=getattr(args, "cmd_curriculum_max_x", None),
            step=getattr(args, "cmd_curriculum_step", commands.curriculum_step),
            threshold=getattr(args, "cmd_curriculum_threshold", commands.curriculum_threshold),
            stratify=getattr(args, "cmd_curriculum_stratify", commands.curriculum_stratify),
        )
    install_tilt_termination(env.core, env.step_dt)
    return env, LegacyRunnerAdapter(env), defaults
