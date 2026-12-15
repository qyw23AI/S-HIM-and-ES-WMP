"""Run paired Go2 policy trials in the native Isaac Lab simulator.

--- [教学导读] ---
环境只负责执行单个场景。实验套件、跨场景聚合和文件回执由上层处理。
"""

import math

START, TREAD, GOAL = 1.50, 0.31, 5.13


def evaluate(args, height):
    """Replay one exact straight stair height at sixteen paired starts.

    --- [教学导读] ---
    每级踏面深 31 cm，共十个直角踢面。逐 PhysX 子步记录脚端支持与撞阶，
    判据沿用原生平地和 6.5／8.5 cm 协议。只计策略推理中的理论突触运算。
    """

    import numpy as np
    import torch
    import trimesh
    import omni.physics.tensors as physics
    from graduation.legacy import load_config
    from graduation.sim.himloco import prepare_blind_asset, install_swing_clearance_reward
    from himloco_lab.core import HIMCore, HIMFieldCore
    from himloco_lab.env import HIMLabEnv
    from himloco_lab.env_cfg import make_env_cfg
    from graduation.evaluation.energy import SynapticMeter
    from graduation.methods.s_him.policy import shim_spike_inputs
    from scripts.eval_shim_panel import load_policy

    starts = 16
    task = "himloco_go2_b0_reflex_climb"
    cfg, _ = load_config(task, starts)
    c = cfg.terrain
    c.mesh_type, c.selected, c.curriculum = "trimesh", None, False
    c.num_rows, c.num_cols, c.max_init_terrain_level = 1, starts, 0
    c.horizontal_scale, c.vertical_scale, c.border_size = 0.05, 0.005, 0.0
    c.terrain_length, c.terrain_width, c.reset_xy_jitter = 8.0, 6.0, 0.0
    c.static_friction = c.dynamic_friction = 1.0
    c.restitution = 0.0
    cfg.commands.curriculum = cfg.commands.heading_command = cfg.commands.progressive_curriculum = False
    cfg.commands.resampling_time = 60.0
    cfg.init_state.reset_at_nominal_pose = True
    for field in dir(cfg.domain_rand):
        if field.startswith("randomize_") or field in {"delay", "disturbance", "push_robots"}:
            setattr(cfg.domain_rand, field, False)
    cfg.noise.add_noise = False

    class Terrain:
        def __init__(self, cfg, number):
            self.cfg = cfg
            self.env_length, self.env_width = cfg.terrain_length, cfg.terrain_width
            self.env_origins = np.zeros((1, number, 3), np.float32)
            self.env_origins[0, :, 1] = cfg.terrain_width * np.arange(number) + cfg.terrain_width / 2
            self.tot_rows = round(cfg.terrain_length / cfg.horizontal_scale)
            self.tot_cols = round(cfg.terrain_width * number / cfg.horizontal_scale)
            self.heightsamples = np.zeros((self.tot_rows, self.tot_cols), np.int16)
            pieces = []
            floor_center = self.env_origins[0, :, 1].mean()
            floor = trimesh.creation.box(extents=(10, cfg.terrain_width * number + 2, 0.10))
            floor.apply_translation((3.0, floor_center, -0.05))
            pieces.append(floor)
            if height:
                for level in range(1, 11):
                    x = START + (level - 1) * TREAD
                    depth = TREAD if level < 10 else 3.0
                    for y in self.env_origins[0, :, 1]:
                        slab = trimesh.creation.box(extents=(depth, 4.0, level * height))
                        slab.apply_translation((x + depth / 2, float(y), level * height / 2))
                        assert np.allclose(slab.bounds[:, 0], [x, x + depth])
                        assert np.isclose(slab.bounds[1, 2], level * height)
                        pieces.append(slab)
                    begin = round(x / cfg.horizontal_scale)
                    self.heightsamples[begin:, :] = round(level * height / cfg.vertical_scale)
            mesh = trimesh.util.concatenate(pieces)
            self.vertices, self.triangles = mesh.vertices, mesh.faces

        def get_terrain_heights(self, points):
            x, y = points[..., 0], points[..., 1]
            level = ((x - START) / TREAD + 1 + 1e-6).floor().clamp(0, 10)
            within = ((y % self.env_width - self.env_width / 2).abs() <= 2) & (x < START + 9 * TREAD + 3)
            return level * height * within

    cfg.terrain.terrain_factory = Terrain
    prepare_blind_asset(cfg)
    install_swing_clearance_reward(HIMCore, HIMFieldCore)
    lab_cfg = make_env_cfg(cfg, 4, args.device)
    lab_cfg.seed = 42
    torch.manual_seed(42)
    np.random.seed(42)

    class ReplayEnv(HIMLabEnv):
        record = False

        def _get_dones(self):
            result = super()._get_dones()
            if self.record:
                self.sample_contacts()
            return torch.zeros_like(result[0]), torch.zeros_like(result[1])

        def _apply_action(self):
            if self.record and self.substep:
                self.sample_contacts()
            super()._apply_action()

        def sample_contacts(self):
            self.tick += 1
            if not height:
                return
            hit = np.zeros((starts, 4, 11), bool)
            hold = hit.copy()
            for leg, view in enumerate(self.contact_views):
                forces, points, normals, _, counts, offsets = view.get_contact_data(0.005)
                count = counts.flatten().cpu().numpy()
                offset = offsets.flatten().cpu().numpy()
                indices = (
                    np.concatenate([np.arange(a, a + b) for a, b in zip(offset, count)])
                    if count.any()
                    else []
                )
                if len(indices) == 0:
                    continue
                sensor = np.repeat(self.view_order[leg], count)
                idx = torch.as_tensor(indices, device=forces.device)
                f = forces[idx, 0].cpu().numpy()
                p = points[idx].cpu().numpy()
                n = normals[idx].cpu().numpy()
                risers = np.rint((p[:, 0] - START) / TREAD).astype(int) + 1
                valid = (risers >= 1) & (risers <= 10) & (np.abs(n[:, 0]) > 0.8) & (f >= 5)
                valid &= np.abs(p[:, 0] - (START + (risers - 1) * TREAD)) < 0.025
                hit[sensor[valid], leg, risers[valid]] = True
                treads = np.rint(p[:, 2] / height).astype(int)
                valid = (treads >= 1) & (treads <= 10) & (np.abs(n[:, 2]) > 0.9) & (f >= 10)
                valid &= np.abs(p[:, 2] - treads * height) < 0.02
                hold[sensor[valid], leg, treads[valid]] = True
            hit &= self.active[:, None, None]
            hold &= self.active[:, None, None]
            for i, leg, level in zip(*np.where(hit)):
                if self.tick - self.last_hit[i, leg, level] > 10:
                    self.events[i].append((self.tick, int(leg), int(level)))
                self.last_hit[i, leg, level] = self.tick
            self.support_count = (self.support_count + 1) * hold
            for i, leg, level in zip(*np.where(self.support_count == 4)):
                self.supports[i].append((self.tick, int(leg), int(level)))

    env = ReplayEnv(lab_cfg)
    env.record = False
    try:
        core = env.core
        ids = torch.arange(starts, device=env.device)
        env._reset_idx(ids)
        pose = core.base_init_state.repeat(starts, 1)
        pose[:, :3] += core.env_origins
        pose[:, 0] += (ids // 2) * 0.035
        pose[:, 5] = torch.sin((ids % 2) * 0.0175)
        pose[:, 6] = torch.cos((ids % 2) * 0.0175)
        pose[:, 7:] = 0.0
        env.write_root(pose, ids)
        env.sync_state(core)
        core.commands.zero_()
        core.commands[:, 0] = args.speed
        core.actions.zero_()
        core.last_actions.zero_()
        core.measured_heights = core._get_heights()
        core.compute_observations()
        assert torch.allclose(core.root_states, pose, atol=1e-5)
        obs = core.obs_buf[:, :45].repeat(1, 6)
        core.obs_buf.copy_(obs)
        net, it = load_policy(args, obs, core.privileged_obs_buf, 45, 12, env.device, core.dof_names)
        if it != args.iteration or list(core.dof_names) != args.joint_names:
            raise ValueError("Replay policy iteration or joint order differs from the checkpoint")
        model = net if args.method == "s-him" else net.__self__
        meter = SynapticMeter(model, shim_spike_inputs(model) if args.method == "s-him" else ())
        if height:
            view = physics.create_simulation_view("torch")
            view.set_subspace_roots("/")
            env.contact_views = [
                view.create_rigid_contact_view(
                    f"/World/envs/env_*/Robot/{foot}_foot",
                    ["/World/ground/mesh"],
                    max_contact_data_count=starts * 64,
                )
                for foot in ("FL", "FR", "RL", "RR")
            ]
            env.view_order = []
            for sensor in env.contact_views:
                order = [int(path.split("/env_")[1].split("/")[0]) for path in sensor.sensor_paths]
                assert sorted(order) == list(range(starts)) and sensor.filter_count == 1
                env.view_order.append(order)
        env.tick = -1
        env.active = np.ones(starts, bool)
        env.support_count = np.zeros((starts, 4, 11), int)
        env.last_hit = np.full((starts, 4, 11), -100, int)
        env.events = [[] for _ in range(starts)]
        env.supports = [[] for _ in range(starts)]
        env.record = True
        trace = []
        outcomes = np.full(starts, "timeout", dtype=object)
        length = np.full(starts, 800, int)
        error = [[] for _ in range(starts)]
        furthest = np.zeros(starts)
        origins = core.env_origins.detach().cpu().numpy()
        decisions = 0
        with torch.inference_mode(), meter:
            for step in range(800):
                decisions += obs.shape[0]
                actions = net(obs)
                obs = env.step(actions)[0]["policy"]
                xyz = core.root_states[:, :3].cpu().numpy() - origins
                feet = core.feet_pos.cpu().numpy() - origins[:, None, :]
                up = -core.projected_gravity[:, 2].cpu().numpy()
                vx = core.base_lin_vel[:, 0].cpu().numpy()
                force = core.contact_forces[:, core.feet_indices, :].cpu().numpy()
                trace.append(
                    np.concatenate(
                        (xyz, vx[:, None], feet.reshape(starts, 12), force.reshape(starts, 12), up[:, None]),
                        axis=1,
                    )
                )
                for i in np.flatnonzero(env.active):
                    x, y, z = xyz[i]
                    furthest[i] = max(furthest[i], float(x))
                    if step >= 100:
                        error[i].append(float((vx[i] - args.speed) ** 2))
                    foot_levels = np.clip(np.floor((feet[i, :, 0] - START) / TREAD) + 1, 0, 10)
                    condition = None
                    if z - foot_levels.min() * height < 0.14 or up[i] < 0.3:
                        condition = "fall"
                    elif abs(y) > 1.5:
                        condition = "side"
                    elif (
                        x >= GOAL
                        and (feet[i, :, 0] > 4.29).all()
                        and (feet[i, :, 2] > 10 * height - 0.035).all()
                    ):
                        condition = "pass"
                    if condition:
                        outcomes[i] = condition
                        length[i] = step + 1
                        env.active[i] = False
                if not env.active.any():
                    break
        np.savez_compressed(
            args.output_dir / "gait_trace.npz",
            trace=np.stack(trace),
            foot_names=np.array([core.body_names[int(i)] for i in core.feet_indices]),
            dt_s=0.02,
            origin=origins,
            schema="xyz vx foot_xyz[4,3] foot_force_xyz[4,3] up",
        )
        rows = []
        for i in range(starts):
            hits, supports = env.events[i], env.supports[i]
            first = next((item for item in hits if item[2] >= 2), None)
            stable = {(l, k) for _, l, k in supports}
            repeat = recovery = None
            if first:
                t, l, k = first
                repeat = any(0 < t2 - t <= 80 and l2 == l and k2 == k for t2, l2, k2 in hits)
                recovery = any(0 < t2 - t <= 160 and l2 != l and k2 >= k + 1 for t2, l2, k2 in supports)
            rows.append(
                dict(
                    height_m=height,
                    start=i,
                    outcome=outcomes[i],
                    steps=int(length[i]),
                    max_x=float(furthest[i]),
                    max_forward_displacement_m=max(0.0, float(furthest[i]) - (i // 2) * 0.035),
                    all_feet_supported={str(k): all((l, k) in stable for l in range(4)) for k in (1, 5, 10)}
                    if height
                    else {},
                    speed_rmse_mps=math.sqrt(sum(error[i]) / len(error[i])) if error[i] else None,
                    first_eligible_riser_hit=first,
                    repeat_hit_within_400ms=repeat,
                    another_foot_supported_next_tread_within_800ms=recovery,
                    riser_hits=hits,
                    stable_supports=supports,
                )
            )
        energy = meter.report(decisions, policy_hz=1 / env.step_dt)
        energy["energy_nj_per_decision"] = energy["energy_pj_per_decision"] / 1000
        return rows, energy
    finally:
        env.close()
