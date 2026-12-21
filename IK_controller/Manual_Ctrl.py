from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math
import shutil
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = ROOT / "Gripper_models" / "vla_gripper_arm.urdf"
USD_CACHE = ROOT / ".manual_ctrl_usd"
EXPECTED_JOINTS = [
    "lift_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "gripper_joint",
    "finger_left_joint",
    "finger_right_joint",
]
ARM_JOINTS = EXPECTED_JOINTS[:7]
ARM_LINK_DENSITY_KG_M3 = 1200.0
BASE_YAW_LIMIT_RAD = 2.0 * math.pi


class CartesianKinematics:
    def __init__(self, orientation_weight=4.0):
        self.orientation_weight = float(orientation_weight)
        from IK_controller.Workspace_Scan import forward_kinematics, grasp_offset, load_joint_chain

        self.forward_kinematics = forward_kinematics
        self.joints, self.ordered = load_joint_chain()
        self.indices = [index for index, joint in enumerate(self.ordered) if joint["name"] in ARM_JOINTS]
        self.arm_specs = [self.ordered[index] for index in self.indices]
        self.lower = np.array([joint["lower"] for joint in self.arm_specs])
        self.upper = np.array([joint["upper"] for joint in self.arm_specs])
        yaw_index = next(index for index, joint in enumerate(self.arm_specs) if joint["name"] == "joint1")
        self.lower[yaw_index] = max(self.lower[yaw_index], -BASE_YAW_LIMIT_RAD)
        self.upper[yaw_index] = min(self.upper[yaw_index], BASE_YAW_LIMIT_RAD)
        self.tcp_offset = np.eye(4)
        self.tcp_offset[:3, 3] = grasp_offset(self.joints)

    def pose(self, q):
        values = np.asarray(q, dtype=float)
        full = np.zeros((1, len(self.ordered)))
        for arm_index, model_index in enumerate(self.indices):
            full[0, model_index] = values[arm_index]
        transforms = self.forward_kinematics(full, self.ordered)
        return transforms["gripper"][0] @ self.tcp_offset

    def poses(self, q):
        """Evaluate the same arm FK for every row of a planned trajectory."""
        values = np.asarray(q, dtype=float).reshape(-1, len(self.indices))
        full = np.zeros((len(values), len(self.ordered)))
        full[:, self.indices] = values
        return self.forward_kinematics(full, self.ordered)["gripper"] @ self.tcp_offset

    @staticmethod
    def rotation_log(rotation):
        cosine = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
        angle = math.acos(cosine)
        vector = np.array([
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ])
        if angle < 1e-6:
            return 0.5 * vector
        if abs(math.pi - angle) < 1e-5:
            diagonal = np.maximum(np.diag(rotation), 0.0)
            axis = np.sqrt(np.maximum((diagonal + 1.0) * 0.5, 1e-12))
            axis *= np.sign(vector + 1e-12)
            axis /= np.linalg.norm(axis)
            return angle * axis
        return angle * vector / (2.0 * math.sin(angle))

    def residual(self, q, target_position, target_rotation):
        pose = self.pose(q)
        position_error = pose[:3, 3] - target_position
        rotation_error = self.rotation_log(pose[:3, :3] @ target_rotation.T)
        return np.concatenate((position_error, self.orientation_weight * rotation_error))

    def jacobian(self, q, target_rotation):
        values = np.asarray(q, dtype=float)
        full = np.zeros((1, len(self.ordered)))
        for arm_index, model_index in enumerate(self.indices):
            full[0, model_index] = values[arm_index]
        transforms = self.forward_kinematics(full, self.ordered)
        pose = transforms["gripper"][0] @ self.tcp_offset
        jacobian = np.zeros((6, len(values)))
        for arm_index, model_index in enumerate(self.indices):
            joint = self.ordered[model_index]
            origin = transforms[joint["parent"]][0] @ joint["origin"]
            axis = origin[:3, :3] @ joint["axis"]
            if joint["kind"] in ("revolute", "continuous"):
                axis = axis / np.linalg.norm(axis)
                jacobian[:3, arm_index] = np.cross(axis, pose[:3, 3] - origin[:3, 3])
                jacobian[3:, arm_index] = axis
            elif joint["kind"] == "prismatic":
                jacobian[:3, arm_index] = axis
        rotation_error = self.rotation_log(pose[:3, :3] @ target_rotation.T)
        angle = np.linalg.norm(rotation_error)
        x, y, z = rotation_error
        cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        if angle < 1e-6:
            coefficient = 1.0 / 12.0 + angle * angle / 720.0
        elif abs(math.pi - angle) < 1e-5:
            coefficient = 1.0 / (angle * angle)
        else:
            coefficient = (1.0 - 0.5 * angle * math.sin(angle) / (1.0 - math.cos(angle))) / (angle * angle)
        inverse_right_jacobian = np.eye(3) - 0.5 * cross + coefficient * (cross @ cross)
        jacobian[3:] = self.orientation_weight * (inverse_right_jacobian @ jacobian[3:])
        return jacobian

    def solve(self, initial, target_position, target_rotation=None, max_iterations=250, restarts=3, random_scale=0.15, seed=42, position_tolerance=5e-4, orientation_tolerance=math.radians(0.5), joint_bounds=None, deadline=None):
        lower, upper = (self.lower, self.upper) if joint_bounds is None else joint_bounds
        initial = np.clip(np.asarray(initial, dtype=float), lower, upper)
        target_position = np.asarray(target_position, dtype=float)
        if target_position.shape != (3,) or not np.isfinite(target_position).all():
            raise ValueError("目标坐标必须是有限的 XYZ 三元组，单位为米")
        if target_rotation is None:
            target_rotation = self.pose(initial)[:3, :3]
        target_rotation = np.asarray(target_rotation, dtype=float)
        rng = np.random.default_rng(seed)
        best = initial.copy()
        best_error = np.linalg.norm(self.residual(best, target_position, target_rotation))
        for restart in range(restarts):
            q = initial.copy()
            if restart:
                q += rng.normal(0.0, random_scale, len(q))
                q[0] = initial[0] + rng.normal(0.0, 0.02)
                q = np.clip(q, lower, upper)
            damping = 1e-4
            for _ in range(max_iterations):
                if deadline is not None and time.monotonic() >= deadline:
                    raise ValueError("IK 求解超过时间上限；机械臂保持原位")
                pose = self.pose(q)
                position_error = np.linalg.norm(pose[:3, 3] - target_position)
                orientation_error = np.linalg.norm(self.rotation_log(pose[:3, :3] @ target_rotation.T))
                if position_error <= position_tolerance and orientation_error <= orientation_tolerance:
                    return q
                residual = self.residual(q, target_position, target_rotation)
                error = np.linalg.norm(residual)
                if error < best_error:
                    best = q.copy()
                    best_error = error
                jacobian = self.jacobian(q, target_rotation)
                try:
                    delta = -jacobian.T @ np.linalg.solve(
                        jacobian @ jacobian.T + damping * np.eye(6),
                        residual,
                    )
                except np.linalg.LinAlgError:
                    damping *= 10.0
                    continue
                step_scale = max(1.0, abs(delta[0]) / 0.03, np.max(np.abs(delta[1:])) / 0.25)
                delta /= step_scale
                accepted = False
                for scale in (1.0, 0.5, 0.25, 0.1, 0.05):
                    candidate = np.clip(q + scale * delta, lower, upper)
                    candidate_error = np.linalg.norm(self.residual(candidate, target_position, target_rotation))
                    if candidate_error < error:
                        q = candidate
                        damping = max(1e-6, damping * 0.5)
                        accepted = True
                        break
                if not accepted:
                    damping = min(1.0, damping * 5.0)
        final_pose = self.pose(best)
        position_error = np.linalg.norm(final_pose[:3, 3] - target_position)
        orientation_error = np.linalg.norm(self.rotation_log(final_pose[:3, :3] @ target_rotation.T))
        raise ValueError(
            f"IK 未收敛：位置误差 {position_error * 1000:.2f} mm，"
            f"姿态误差 {math.degrees(orientation_error):.2f}°；机械臂保持原位"
        )


def read_joint_specs():
    root = ET.parse(URDF_PATH).getroot()
    specs = []
    for name in EXPECTED_JOINTS:
        joint = root.find(f"./joint[@name='{name}']")
        if joint is None:
            raise RuntimeError(f"URDF 缺少关节: {name}")
        kind = joint.get("type")
        limit = joint.find("limit")
        if kind == "continuous":
            lower, upper = -2.0 * math.pi, 2.0 * math.pi
        elif limit is not None:
            lower, upper = float(limit.get("lower")), float(limit.get("upper"))
        else:
            raise RuntimeError(f"关节 {name} 缺少限位")
        specs.append({"name": name, "kind": kind, "lower": lower, "upper": upper})
    return specs


def main():
    parser = argparse.ArgumentParser(description="Isaac Sim 夹持中心 XYZ 控制与人工示范")
    parser.add_argument("--x", type=float, help="夹持中心在 base 坐标系下的 X，单位米")
    parser.add_argument("--y", type=float, help="夹持中心在 base 坐标系下的 Y，单位米")
    parser.add_argument("--z", type=float, help="夹持中心在 base 坐标系下的 Z，单位米")
    parser.add_argument("--duration", type=float, default=2.0, help="关节插值时长，单位秒")
    parser.add_argument("--headless", action="store_true", help="无窗口执行 --x/--y/--z 坐标运动")
    parser.add_argument("--ik-self-test", action="store_true", help="不启动 Isaac Sim，验证 FK/IK 数值闭环")
    parser.add_argument("--self-test", action="store_true", help="无碰撞、无窗口运行逐关节读写测试")
    parser.add_argument("--collision-test", action="store_true", help="无窗口验证环境碰撞会锁定机械臂")
    parser.add_argument("--frames", type=int, default=0, help="运行指定帧数后退出；0 表示持续运行")
    parser.add_argument("--demo", action="store_true", help="人工拖动夹爪、捏合书本并记录示范")
    parser.add_argument("--target", default="object_014", help="人工示范目标 object_id")
    parser.add_argument("--output", type=Path, default=ROOT / "IK_controller" / "data" / "manual_demos")
    parser.add_argument("--record-every", type=int, default=6)
    parser.add_argument("--drag-scale", type=float, default=0.0005, help="鼠标每像素对应的 TCP 位移，米")
    parser.add_argument("--grip-force-min", type=float, default=5.0)
    parser.add_argument("--grip-force-max", type=float, default=60.0)
    parser.add_argument("--no-images", action="store_true", help="人工模式只记录状态，不保存相机图像")
    parser.add_argument("--auto-record", action="store_true", help="人工界面测试：启动即记录，退出时仍不自动接受")
    args = parser.parse_args(sys.argv[1:])
    coordinates = (args.x, args.y, args.z)
    if any(value is not None for value in coordinates) and not all(value is not None for value in coordinates):
        parser.error("--x、--y、--z 必须同时提供")
    if args.duration <= 0.0:
        parser.error("--duration 必须大于零")
    if args.ik_self_test:
        model = CartesianKinematics()
        reference = np.clip(
            np.array([0.12, 0.15, 0.35, -0.45, 0.25, -0.15, 0.2]),
            model.lower,
            model.upper,
        )
        expected = model.pose(reference)
        solution = model.solve(np.zeros(7), expected[:3, 3], expected[:3, :3])
        actual = model.pose(solution)
        error = np.linalg.norm(actual[:3, 3] - expected[:3, 3])
        if error > 5e-4:
            raise AssertionError(f"IK 自检位置误差过大: {error}")
        print(f"IK_SELF_TEST_PASS position_error_mm={error * 1000:.6f}", flush=True)
        return
    if args.demo:
        if args.headless or args.self_test or args.collision_test:
            parser.error("--demo 需要窗口，且不能与 self-test/collision-test 组合")
        if not 0.0 < args.grip_force_min < args.grip_force_max:
            parser.error("夹爪接触力阈值必须满足 0 < min < max")
        from IK_controller.manual_demo import run_manual_demo
        run_manual_demo(args)
        return
    test_without_collision = args.self_test
    headless = args.self_test or args.collision_test or args.headless

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": headless})
    try:
        import omni.kit.app
        import omni.usd
        import omni.ui as ui
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema, Sdf, UsdPhysics

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

        if USD_CACHE.exists():
            shutil.rmtree(USD_CACHE)
        USD_CACHE.mkdir(parents=True)
        manual_urdf = USD_CACHE / "manual_ctrl.urdf"
        manual_tree = ET.parse(URDF_PATH)
        manual_root = manual_tree.getroot()
        if test_without_collision:
            for link in manual_root.findall("link"):
                for collision in list(link.findall("collision")):
                    link.remove(collision)
        for mesh in manual_root.findall(".//mesh"):
            mesh_name = mesh.get("filename")
            if mesh_name and not Path(mesh_name).is_absolute():
                mesh.set("filename", str((URDF_PATH.parent / mesh_name).resolve()))
        manual_tree.write(manual_urdf, encoding="utf-8", xml_declaration=True)

        config = URDFImporterConfig(
            urdf_path=str(manual_urdf),
            usd_path=str(USD_CACHE),
            merge_fixed_joints=False,
            merge_mesh=False,
            collision_from_visuals=False,
            collision_type="Convex Decomposition",
            allow_self_collision=True,
            fix_base=None,
            link_density=ARM_LINK_DENSITY_KG_M3,
        )
        output_path = URDFImporter(config).import_urdf()
        omni.usd.get_context().open_stage(output_path)
        for _ in range(5):
            app.update()
        stage = omni.usd.get_context().get_stage()
        root_prim = stage.GetDefaultPrim()
        root_prim.GetVariantSet("Physics").SetVariantSelection("physx")

        right_joint = stage.GetPrimAtPath(f"{root_prim.GetPath()}/Physics/finger_right_joint")
        if not right_joint:
            raise RuntimeError("导入后的 USD 中找不到 finger_right_joint")
        right_joint.CreateAttribute("newton:mimicEnabled", Sdf.ValueTypeNames.Bool).Set(True)

        articulation_roots = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(articulation_roots) != 1:
            raise RuntimeError(f"预期 1 个 articulation root，实际为 {len(articulation_roots)}")
        articulation_path = str(articulation_roots[0].GetPath())

        body_by_path = {}
        root_path = str(root_prim.GetPath())
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()).startswith(root_path + "/"):
                body_by_path[str(prim.GetPath())] = prim.GetName()
                if not test_without_collision:
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)

        if not test_without_collision:
            path_by_name = {name: path for path, name in body_by_path.items()}
            filtered = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path_by_name["gripper"]))
            relation = filtered.CreateFilteredPairsRel()
            relation.AddTarget(Sdf.Path(path_by_name["finger_left"]))
            relation.AddTarget(Sdf.Path(path_by_name["finger_right"]))

        parent_pairs = set()
        for joint in ET.parse(URDF_PATH).getroot().findall("joint"):
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            parent_pairs.add(frozenset((parent, child)))

        state = {
            "blocked": False,
            "reason": "",
            "name": "",
            "index": None,
            "indices": [],
            "direction": 0,
            "stop": None,
            "pair": None,
            "contacts": {},
            "cartesian": False,
            "trajectory": [],
            "completed_error": None,
            "cartesian_stopped": False,
        }
        motion = {"index": None, "indices": [], "direction": 0, "name": ""}

        def clear_block():
            state["blocked"] = False
            state["reason"] = ""
            state["name"] = ""
            state["index"] = None
            state["indices"] = []
            state["direction"] = 0
            state["stop"] = None
            state["pair"] = None

        def on_contacts(headers, contact_data):
            if test_without_collision:
                return
            for header in headers:
                actor0 = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
                actor1 = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
                pair = tuple(sorted((actor0, actor1)))
                if "CONTACT_LOST" in str(header.type):
                    state["contacts"].pop(pair, None)
                    if state["blocked"] and state["pair"] == pair:
                        clear_block()
                    continue
                start = header.contact_data_offset
                end = start + header.num_contact_data
                if start == end:
                    continue
                separation = min(float(contact_data[index].separation) for index in range(start, end))
                if separation >= -1e-4:
                    continue
                previous = state["contacts"].get(pair)
                state["contacts"][pair] = separation
                deepening = previous is None or separation < previous - 1e-5
                if not deepening or (motion["index"] is None and not state["cartesian"]):
                    continue
                arm0 = actor0 in body_by_path
                arm1 = actor1 in body_by_path
                if not arm0 and not arm1:
                    continue
                name0 = body_by_path.get(actor0, Path(actor0).name)
                name1 = body_by_path.get(actor1, Path(actor1).name)
                if arm0 and arm1 and frozenset((name0, name1)) in parent_pairs:
                    continue
                state["blocked"] = True
                state["reason"] = f"{name0} <-> {name1}"
                state["name"] = "Cartesian TCP" if state["cartesian"] else motion["name"]
                state["index"] = motion["index"]
                state["indices"] = motion["indices"]
                state["direction"] = motion["direction"]
                state["stop"] = None
                state["pair"] = pair
                if state["cartesian"]:
                    state["cartesian"] = False
                    state["cartesian_stopped"] = True
                    state["trajectory"] = []
                    targets[:] = robot.get_joint_positions()
                    state["index"] = None
                    state["indices"] = []
                    motion["index"] = None
                print(f"BLOCKED {state['name']} direction={state['direction']} {state['reason']}", flush=True)

        subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)

        if args.collision_test:
            from omni.physx.scripts.physicsUtils import add_rigid_box
            from pxr import Gf

            diagnostic = add_rigid_box(
                stage,
                "/Diagnostics/overlapping_object",
                size=1.0,
                position=Gf.Vec3f(0.0, 0.0, 0.5),
            )
            PhysxSchema.PhysxContactReportAPI.Apply(diagnostic).CreateThresholdAttr().Set(0.0)

        world = World(stage_units_in_meters=1.0)
        robot = SingleArticulation(prim_path=articulation_path, name="manual_ctrl_robot")
        world.scene.add(robot)
        world.reset()
        robot.disable_gravity()

        specs = read_joint_specs()
        if robot.num_dof != len(specs):
            raise RuntimeError(f"预期 {len(specs)} 个 DOF，实际为 {robot.num_dof}: {robot.dof_names}")
        for spec in specs:
            spec["index"] = robot.get_dof_index(spec["name"])
        spec_by_name = {spec["name"]: spec for spec in specs}
        control_specs = []
        for original in specs:
            if original["name"] == "finger_right_joint":
                continue
            spec = dict(original)
            if original["name"] == "finger_left_joint":
                spec["name"] = "finger_left_joint + finger_right_joint"
                spec["indices"] = [original["index"], spec_by_name["finger_right_joint"]["index"]]
            else:
                spec["indices"] = [original["index"]]
            control_specs.append(spec)
        targets = np.zeros(robot.num_dof, dtype=np.float64)
        zero_velocity = np.zeros(robot.num_dof, dtype=np.float64)
        robot.set_joint_positions(targets)
        robot.set_joint_velocities(zero_velocity)
        robot.disable_gravity()
        print(f"ARTICULATION_PATH={articulation_path}", flush=True)
        print(f"CONTROLLED_JOINTS={robot.dof_names}", flush=True)

        def apply_positions():
            if not robot.handles_initialized:
                return
            if state["blocked"] and state["index"] is not None:
                index = state["index"]
                if state["stop"] is None:
                    state["stop"] = float(robot.get_joint_positions()[index])
                for blocked_index in state["indices"]:
                    targets[blocked_index] = state["stop"]
            robot.set_joint_positions(targets)
            robot.set_joint_velocities(zero_velocity)

        def request_joint_value(spec, value):
            value = min(max(value, spec["lower"]), spec["upper"])
            index = spec["index"]
            if state["blocked"] and index == state["index"]:
                if state["stop"] is None and robot.handles_initialized:
                    state["stop"] = float(robot.get_joint_positions()[index])
                direction = state["direction"]
                if (value - state["stop"]) * direction > 1e-9:
                    return False
                clear_block()
            change = value - targets[index]
            motion["index"] = index if abs(change) > 1e-9 else None
            motion["indices"] = spec["indices"]
            motion["name"] = spec["name"]
            motion["direction"] = 1 if change > 0 else -1
            for target_index in spec["indices"]:
                targets[target_index] = value
            apply_positions()
            return True

        if args.self_test:
            for spec in control_specs:
                targets.fill(0.0)
                if spec["kind"] == "prismatic":
                    value = 0.5 * (spec["lower"] + spec["upper"])
                elif spec["kind"] == "continuous":
                    value = math.pi / 2.0
                else:
                    value = 0.5 * spec["upper"]
                for index in spec["indices"]:
                    targets[index] = value
                apply_positions()
                world.step(render=False)
                actual = robot.get_joint_positions()
                if not np.allclose(actual, targets, atol=5e-4, rtol=0.0):
                    raise AssertionError(f"{spec['name']} 读写失败: target={targets}, actual={actual}")
                print(
                    f"SELF_TEST joint={spec['name']} target={value:.9g} actual={actual[spec['index']]:.9g}",
                    flush=True,
                )
            print("SELF_TEST_PASS: 8 组指令均可设置，左右 finger 接受同一指令", flush=True)
            subscription = None
            world.stop()
            return

        if args.collision_test:
            spec_by_name = {spec["name"]: spec for spec in control_specs}
            lift = spec_by_name["lift_joint"]
            joint1 = spec_by_name["joint1"]
            world.step(render=False)
            state["contacts"].clear()
            request_joint_value(lift, 0.01)
            world.step(render=False)
            if not state["blocked"] or state["index"] != lift["index"]:
                raise AssertionError("诊断物体接触未阻挡 lift 的当前运动方向")
            apply_positions()
            stop = state["stop"]
            if request_joint_value(lift, stop + 0.01):
                raise AssertionError("lift 向阻挡方向继续运动，未被拒绝")
            if not request_joint_value(joint1, 0.1):
                raise AssertionError("其他 joint 被错误锁定")
            world.step(render=False)
            actual_joint1 = robot.get_joint_positions()[joint1["index"]]
            if not math.isclose(actual_joint1, 0.1, abs_tol=5e-4):
                raise AssertionError(f"其他 joint 无法运动: {actual_joint1}")
            if not request_joint_value(lift, stop - 0.005):
                raise AssertionError("lift 反向脱离被拒绝")
            if state["blocked"]:
                raise AssertionError("反向后阻挡状态未解除")
            world.step(render=False)
            print(
                "COLLISION_TEST_PASS: 当前方向被阻挡，其他 joint 可操作，同 joint 反向可脱离",
                flush=True,
            )
            subscription = None
            world.stop()
            return

        kinematics = CartesianKinematics()
        arm_dof_indices = [spec_by_name[name]["index"] for name in ARM_JOINTS]

        def request_coordinate(position):
            clear_block()
            motion["index"] = None
            motion["indices"] = []
            motion["name"] = "Cartesian TCP"
            state["trajectory"] = []
            state["cartesian"] = False
            state["cartesian_stopped"] = False
            state["completed_error"] = None
            initial = np.array([robot.get_joint_positions()[index] for index in arm_dof_indices])
            initial_rotation = kinematics.pose(initial)[:3, :3]
            solution = kinematics.solve(initial, np.asarray(position, dtype=float), initial_rotation)
            start = targets.copy()
            goal = targets.copy()
            for index, value in zip(arm_dof_indices, solution):
                goal[index] = value
            steps = max(2, int(args.duration * 60.0))
            state["trajectory"] = []
            for step in range(1, steps + 1):
                progress = step / steps
                smooth = progress * progress * (3.0 - 2.0 * progress)
                state["trajectory"].append(start + smooth * (goal - start))
            state["cartesian"] = True
            print(f"CARTESIAN_IK_SOLUTION={solution.tolist()}", flush=True)

        if not headless:
            from isaacsim.core.utils.viewports import set_camera_view

            set_camera_view(eye=[3.0, -3.0, 2.4], target=[0.0, 0.0, 1.0])

        status_label = None
        coordinate_models = []
        if not headless:
            window = ui.Window("Cartesian Finger Control", width=520, height=360)
            with window.frame:
                with ui.VStack(spacing=8, height=0):
                    ui.Label("Target: midpoint between the two fingers (TCP)")
                    ui.Label("Frame: base; unit: meter; orientation: keep current")
                    ui.Label("IK failure does not move the arm")
                    ui.Label("Penetration freezes the active Cartesian trajectory")
                    status_label = ui.Label("Status: READY")
                    for axis in ("X", "Y", "Z"):
                        model = ui.SimpleFloatModel(0.0)
                        coordinate_models.append(model)
                        with ui.HStack(height=30):
                            ui.Label(f"{axis} [m]", width=60)
                            ui.FloatField(model=model, width=ui.Fraction(1), precision=5)

                    def move_clicked():
                        try:
                            request_coordinate([model.as_float for model in coordinate_models])
                            status_label.text = "Status: MOVING"
                        except ValueError as error:
                            status_label.text = f"Status: IK FAILED - {error}"

                    def zero_all():
                        clear_block()
                        motion["index"] = None
                        state["cartesian"] = False
                        state["cartesian_stopped"] = False
                        state["trajectory"] = []
                        targets.fill(0.0)
                        apply_positions()
                        status_label.text = "Status: ZERO"

                    ui.Button("Move finger TCP to XYZ", clicked_fn=move_clicked, height=38)
                    ui.Button("Zero all joints", clicked_fn=zero_all, height=34)

        if all(value is not None for value in coordinates):
            request_coordinate(coordinates)
        elif headless:
            raise RuntimeError("无窗口坐标模式必须同时提供 --x、--y、--z")

        print("MANUAL_CTRL_READY: input XYZ in base frame, unit=m", flush=True)
        frame = 0
        while app.is_running():
            if state["cartesian"] and state["trajectory"]:
                targets[:] = state["trajectory"].pop(0)
            elif state["cartesian"]:
                state["cartesian"] = False
                current = np.array([robot.get_joint_positions()[index] for index in arm_dof_indices])
                actual = kinematics.pose(current)[:3, 3]
                error = float(np.linalg.norm(actual - np.asarray(coordinates if all(value is not None for value in coordinates) else [model.as_float for model in coordinate_models])))
                state["completed_error"] = error
                print(f"CARTESIAN_TARGET_REACHED position_error_mm={error * 1000:.6f} tcp={actual.tolist()}", flush=True)
            apply_positions()
            world.step(render=not headless)
            if status_label is not None:
                if state["blocked"]:
                    status_label.text = f"Status: BLOCKED {state['name']} - {state['reason']}"
                elif state["cartesian"]:
                    status_label.text = "Status: MOVING"
                elif state["completed_error"] is not None:
                    status_label.text = f"Status: REACHED error={state['completed_error'] * 1000:.3f} mm"
                else:
                    status_label.text = "Status: READY"
            frame += 1
            if headless and all(value is not None for value in coordinates) and not state["cartesian"]:
                if state["cartesian_stopped"]:
                    raise RuntimeError(f"坐标运动因碰撞停止: {state['reason']}")
                break
            if args.frames > 0 and frame >= args.frames:
                break
        subscription = None
        world.stop()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
