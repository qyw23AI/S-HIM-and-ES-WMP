"""Bind TrackerLab's Go2 collection to the nominal HIMLoco PhysX plant.

--- [教学导读] ---
学习器仍使用 SuperMimic。仅借用 HIMLoco 的本体导入、控制参数和接触设置，另建独立场景。
"""

from dataclasses import replace
import os
from pathlib import Path
import re
import sys

from graduation.paths import HIM
from graduation.sim.himloco import prepare_blind_asset
from graduation.experiments.go2_amp_references import EDGE, JOINTS, TREAD, digest


TASK = "himloco_go2_b0_reflex_climb"
FLIGHT_WIDTH = 2.0
FIRST_TREAD = -3
LAST_TREAD = 9
LINK_TOLERANCES = {"mass": 1e-6, "inertia": 1e-7, "com_position": 1e-7, "com_orientation": 5e-6}


def stair_treads(riser):
    """Describe the exact tread boxes shared by the PhysX and MuJoCo scenes."""
    bottom = min(riser * FIRST_TREAD, riser * LAST_TREAD) - .25
    for index in range(FIRST_TREAD, LAST_TREAD + 1):
        top = riser * index
        yield (index, (EDGE + (index + .5) * TREAD, 0., (top + bottom) / 2),
               (TREAD, FLIGHT_WIDTH, top - bottom))


def compare_contracts(actual, expected):
    """Use exact schema/geometry equality and tolerances for PhysX principal-axis rounding."""
    import numpy as np

    differences = [key for key in (actual.keys() | expected.keys()) - {"links"}
                   if actual.get(key) != expected.get(key)]
    errors = {key: 0. for key in LINK_TOLERANCES}
    if actual["links"].keys() != expected["links"].keys():
        return sorted([*differences, "links.names"]), errors
    for name, link in actual["links"].items():
        baseline = expected["links"][name]
        for key in LINK_TOLERANCES:
            if key.startswith("com_"):
                index = slice(0, 3) if key == "com_position" else slice(3, 7)
                measured, nominal = (np.asarray(item["com"][index]) for item in (link, baseline))
                if key == "com_orientation" and measured @ nominal < 0:
                    measured = -measured
            else:
                measured, nominal = (np.asarray(item[key]) for item in (link, baseline))
            delta = float(np.abs(measured - nominal).max())
            errors[key] = max(errors[key], delta)
            if delta > LINK_TOLERANCES[key]:
                differences.append(f"links.{name}.{key}")
    return sorted(differences), errors


def configure_imports(trackerlab):
    """Select the frozen TrackerLab and production HIMLoco source snapshots."""
    trackerlab = Path(trackerlab).resolve()
    for root in (trackerlab / "source/trackerLab", trackerlab / "source/trackerTask",
                 HIM / "isaaclab_migration"):
        if not root.is_dir():
            raise FileNotFoundError(root)
        sys.path.insert(0, str(root))
    os.environ["SUPERMIMIC_REPO_ROOT"] = str(trackerlab)


def him_config(num_envs, device, cache):
    """Resolve the configured plant with domain randomization and pushes disabled.

    --- [教学导读] ---
    走相同的 URDF 预处理与 PhysX 导入路径。仅改变生成文件的存放目录与用于对照的平地。
    """
    from graduation.legacy import load_config
    from himloco_lab.env_cfg import make_env_cfg

    legacy, _ = load_config(TASK, num_envs=num_envs, stage=1)
    legacy.terrain.selected = None
    legacy.terrain.mesh_type = "plane"
    legacy.terrain.curriculum = False
    legacy.env.env_spacing = 7.0
    source = Path(legacy.asset.file)
    prepare_blind_asset(legacy)
    cfg = make_env_cfg(legacy, stage=4, device=device)
    cfg.robot.spawn.usd_dir = str(cache / "urdf_usd")
    return legacy, cfg, digest(source)


def exact_kinematics(urdf, output):
    """Compile geometry from the same prepared URDF for SuperMimic's FK reward.

    --- [教学导读] ---
    加入浮动根节点后保存关节坐标树。物理仿真仍然直接导入 URDF，MuJoCo 文件只提供运动学。
    """
    import mujoco

    xml = Path(urdf).read_text()
    xml = re.sub(r"<visual>.*?</visual>", "", xml, flags=re.DOTALL)
    xml = xml.replace("</robot>", '<mujoco><compiler discardvisual="true" fusestatic="false"/></mujoco></robot>')
    spec = mujoco.MjSpec.from_string(xml)
    next(body for body in spec.bodies if body.name == "base").add_freejoint(name="root")
    output.write_text(spec.to_xml())
    return spec.compile()


def collision_properties(physx):
    """Apply the production contact and rest offsets before simulation starts."""
    import isaaclab.sim as sim_utils
    from pxr import Usd
    from isaaclab.sim import get_current_stage

    root = "/World/envs/env_0/Robot"
    prim = get_current_stage().GetPrimAtPath(root)
    for child in list(Usd.PrimRange(prim)):
        if child.IsInstance():
            child.SetInstanceable(False)
    sim_utils.modify_collision_properties(root, sim_utils.CollisionPropertiesCfg(
        contact_offset=physx.contact_offset, rest_offset=physx.rest_offset))


def snapshot(robot, sensor, cfg, legacy, source_hash, joint_ids):
    """Read resolved masses, inertias, limits, contact geometry and material from PhysX and USD.

    --- [教学导读] ---
    关节和刚体按名称落盘，两份记录可逐项比较，无须依赖 USD 的内部排列。
    """
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    from isaaclab.sim import get_current_stage

    stage = get_current_stage()
    root = "/World/envs/env_0/Robot"
    colliders = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        relative = str(prim.GetPath()).removeprefix(root)
        transform = UsdGeom.Xformable(prim).GetLocalTransformation()
        fields = ("radius", "height", "axis", "size", "extent", "points", "faceVertexCounts", "faceVertexIndices")
        physx = PhysxSchema.PhysxCollisionAPI(prim)
        colliders[relative] = {"type": prim.GetTypeName(), "transform": [list(row) for row in transform],
            "geometry": {key: str(prim.GetAttribute(key).Get()) for key in fields if prim.HasAttribute(key)},
            "offsets": [physx.GetContactOffsetAttr().Get(), physx.GetRestOffsetAttr().Get()]}
    if not colliders or set(sensor.body_names) != set(robot.body_names):
        raise RuntimeError("PhysX produced an incomplete collision or contact-sensor binding")
    view, data = robot.root_physx_view, robot.data
    masses, inertias, coms = (value[0].cpu().tolist() for value in
                             (view.get_masses(), view.get_inertias(), view.get_coms()))
    joint_fields = {"limits": data.joint_pos_limits, "velocity": data.joint_vel_limits,
                    "effort": data.joint_effort_limits, "zero": data.default_joint_pos,
                    "armature": data.joint_armature}
    fields = {name: values[0, joint_ids].cpu().tolist() for name, values in joint_fields.items()}
    shape_material = view.get_material_properties()[0].cpu().tolist()
    material = cfg.sim.physics_material
    return {"source_urdf_sha256": source_hash, "physics_dt": cfg.sim.dt, "gravity": list(cfg.sim.gravity),
            "control_decimation": cfg.decimation, "solver_type": cfg.sim.physx.solver_type,
            "solver_iterations": [legacy.sim.physx.num_position_iterations, legacy.sim.physx.num_velocity_iterations],
            "bounce_threshold_velocity": cfg.sim.physx.bounce_threshold_velocity,
            "max_depenetration_velocity": legacy.sim.physx.max_depenetration_velocity,
            "self_collision": cfg.robot.spawn.articulation_props.enabled_self_collisions,
            "init_position": list(cfg.robot.init_state.pos), "init_quaternion_wxyz": list(cfg.robot.init_state.rot),
            "controller": {"kp": legacy.control.stiffness["joint"], "kd": legacy.control.damping["joint"],
                           "action_scale": legacy.control.action_scale, "hip_scale": legacy.control.hip_reduction},
            "ground_material": [material.static_friction, material.dynamic_friction, material.restitution,
                                material.friction_combine_mode, material.restitution_combine_mode],
            "joint_values": {joint: {key: values[i] for key, values in fields.items()}
                             for i, joint in enumerate(JOINTS)},
            "links": {name: {"mass": masses[i], "inertia": inertias[i], "com": coms[i]}
                      for i, name in enumerate(robot.body_names)}, "colliders": colliders,
            "shape_material_values": sorted({tuple(row) for row in shape_material})}


def measure_stairs(riser, origin):
    """Verify fixed colliders and tread elevations from the loaded USD stage."""
    import numpy as np
    from isaaclab.sim import get_current_stage
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = get_current_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    measurements = []
    for index in range(FIRST_TREAD, LAST_TREAD + 1):
        path = f"/World/envs/env_0/Tread_{index - FIRST_TREAD}"
        prim = stage.GetPrimAtPath(path)
        mesh = stage.GetPrimAtPath(f"{path}/geometry/mesh")
        if not prim or not mesh or not mesh.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Common dynamics mismatch: missing fixed stair collider {path}")
        box = cache.ComputeWorldBound(mesh).ComputeAlignedRange()
        low, high = (np.asarray(value) - origin for value in (box.GetMin(), box.GetMax()))
        actual = [float(low[0]), float(high[0]), float(low[1]), float(high[1]), float(high[2])]
        expected = [EDGE + index * TREAD, EDGE + (index + 1) * TREAD,
                    -FLIGHT_WIDTH / 2., FLIGHT_WIDTH / 2., riser * index]
        if not np.allclose(actual, expected, atol=2e-5, rtol=0):
            raise RuntimeError(f"Common dynamics mismatch: stair {actual} != {expected}")
        measurements.append({"tread": index, "bounds_xxyyz": actual})
    return measurements


def make_runtime(motion, legacy, cfg, source_hash, mjcf, expected):
    """Construct an isolated SuperMimic simulator with the resolved nominal plant.

    --- [教学导读] ---
    IdealPD 在每个物理步按同一个位置误差公式重算力矩，并用 URDF 上限裁剪。策略的动作范围
    仍由 SuperMimic 学习器设定，执行器不引入随转速变化的饱和曲线。
    """
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import ContactSensorCfg
    from trackerTask.supermimic import robots
    from trackerLab.tracker_env.supermimic import env as module

    native_robot = robots.get_robot
    native_spec = native_robot("go2")
    control = legacy.control
    actuator = cfg.robot.actuators["effort"]
    compliant_robot = cfg.robot.replace(actuators={"effort": actuator.replace(
        stiffness=control.stiffness["joint"], damping=control.damping["joint"])})
    scales = tuple(control.action_scale * (control.hip_reduction if "_hip_" in n else 1) for n in JOINTS)

    class AlignedGo2(type(native_spec)):
        def make_articulation(self):
            robot = compliant_robot.copy()
            spawn = robot.spawn.func

            def spawn_with_offsets(*args, **kwargs):
                prim = spawn(*args, **kwargs)
                collision_properties(legacy.sim.physx)
                return prim

            robot.spawn.func = spawn_with_offsets
            return robot

    spec = AlignedGo2(**vars(replace(native_spec, mjcf_path=str(mjcf), action_scale=scales,
                                   default_q=tuple(legacy.init_state.default_joint_angles[n] for n in JOINTS))))
    if spec.joint_names != JOINTS:
        raise RuntimeError("TrackerLab Go2 joint order differs from the AMP contract")

    def get_robot(name="g1"):
        return spec if name == "go2" else native_robot(name)

    robots.get_robot = module.get_robot = get_robot

    def make_sim(device, args=None, task_cfg=None):
        return cfg.sim.replace(device=device, log_dir=getattr(args, "log_dir", None))

    class TrackingSim(module.TrackingSim):
        def __init__(self, sim_cfg, num_envs, library, mdp, **kwargs):
            material = sim_cfg.physics_material
            scene = module.SuperMimicSceneCfg(num_envs=num_envs, env_spacing=7.0)
            scene.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(
                physics_material=material)) if not motion.riser else None
            if motion.riser:
                for index, position, size in stair_treads(motion.riser):
                    tread = sim_utils.CuboidCfg(size=size,
                        collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=material)
                    setattr(scene, f"tread_{index + abs(FIRST_TREAD)}", AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Tread_{index + abs(FIRST_TREAD)}", spawn=tread,
                        init_state=AssetBaseCfg.InitialStateCfg(pos=position)))
            scene.contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0., history_length=1)
            mdp.obs_noise.zero_()
            super().__init__(sim_cfg, num_envs, library, mdp, scene_cfg=scene, **kwargs)
            self.contacts = self.scene["contacts"]
            self.contract = snapshot(self.robot, self.contacts, cfg, legacy, source_hash, self.joint_ids)
            measured_material = self.contract.pop("shape_material_values")
            if expected:
                differences, _ = compare_contracts(self.contract, expected)
                if differences:
                    raise RuntimeError(f"Common dynamics mismatch: {differences}")
            view = self.robot.root_physx_view
            materials = view.get_material_properties()
            wanted = self.xi[:, :1].to(materials.device)
            mask = materials[..., :2].abs().sum(-1) > 0
            if not torch.allclose(materials[..., 0][mask], wanted.expand_as(mask)[mask]) or not torch.allclose(
                    materials[..., 1][mask], wanted.expand_as(mask)[mask]) or not torch.all(materials[..., 2] == 0):
                raise RuntimeError("Common dynamics mismatch: applied PhysX friction or restitution")
            self.contract["shape_material_values"] = measured_material
            self.contract["friction_interval"] = [float(wanted.min()), float(wanted.max())]
            if motion.riser:
                self.contract["stair_geometry"] = measure_stairs(motion.riser, self.env_origins[0].cpu().numpy())

    return spec, TrackingSim, module.launch_simulation, make_sim
