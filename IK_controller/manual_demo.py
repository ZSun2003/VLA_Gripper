from pathlib import Path
import json
import math
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from IK_controller.episode_geometry import (
    FINGER_CONTACT_OFFSET_M,
    GRIP_PRELOAD_PER_SIDE_M,
    PARALLELISM_WEIGHT,
    book_episode_target,
    gripper_opening,
    parallelism_error,
    target_instruction,
)
from IK_controller.Manual_Ctrl import ARM_JOINTS, EXPECTED_JOINTS, ARM_LINK_DENSITY_KG_M3, CartesianKinematics
from Gripper_models.Run_HPC_Sensors import look_at_usd, usd_world
from IK_controller.lidar_measure import configure_book_spine_materials, create_lidars, lidar_visualization, read_lidar, sync_lidar_poses
from IK_controller.rgbd_measure import create_down_rgbd, sync_down_rgbd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENE_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "vla_gripper_bookshelf_scene.urdf"
MANIFEST_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json"
SENSOR_CONFIG_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "sensor_config.json"
ACTION_JOINTS = ARM_JOINTS + ["finger_left_joint"]


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def write_json(path, value):
    path.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2), encoding="utf-8")


def unique_named_prim(stage, name, required_api=None):
    matches = [
        prim for prim in stage.Traverse()
        if prim.GetName() == name and (required_api is None or prim.HasAPI(required_api))
    ]
    if len(matches) != 1:
        raise RuntimeError(f"{name}: 预期一个 prim，实际 {len(matches)}")
    return matches[0]


def run_manual_demo(args):
    if args.headless:
        raise ValueError("人工拖动模式需要 Isaac Sim 窗口，不能使用 --headless")
    if args.record_every <= 0 or args.drag_scale <= 0.0:
        raise ValueError("record-every 和 drag-scale 必须为正数")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    item = next(value for value in manifest["objects"] if value["name"] == args.target)
    target = book_episode_target(item)
    close_finger = item["width"] / 2.0 - FINGER_CONTACT_OFFSET_M - GRIP_PRELOAD_PER_SIDE_M

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False, "enable_crashreporter": False})
    try:
        import carb.input
        import carb.windowing
        import omni.appwindow
        import omni.kit.app
        import omni.timeline
        import omni.ui as ui
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.core.utils.viewports import set_camera_view
        from isaacsim.sensors.experimental.physics import Contact, ContactSensor
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera, parse_generic_model_output_data
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        with tempfile.TemporaryDirectory(prefix=".manual_demo_", dir=PROJECT_ROOT) as cache_dir:
            cache = Path(cache_dir)
            tree = ET.parse(SCENE_PATH)
            for mesh in tree.getroot().findall(".//mesh"):
                filename = mesh.get("filename")
                if filename and not Path(filename).is_absolute():
                    mesh.set("filename", str((SCENE_PATH.parent / filename).resolve()))
            runtime_urdf = cache / "scene.urdf"
            tree.write(runtime_urdf, encoding="utf-8", xml_declaration=True)
            config = URDFImporterConfig(
                urdf_path=str(runtime_urdf), usd_path=str(cache),
                merge_fixed_joints=False, merge_mesh=False,
                collision_from_visuals=False, collision_type="Convex Decomposition",
                allow_self_collision=True, fix_base=None,
                link_density=ARM_LINK_DENSITY_KG_M3,
            )
            output_path = URDFImporter(config).import_urdf()
            omni.usd.get_context().open_stage(output_path)
            for _ in range(10):
                app.update()
            stage = omni.usd.get_context().get_stage()
            stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
            root_prim = stage.GetDefaultPrim()
            right_joint = stage.GetPrimAtPath(f"{root_prim.GetPath()}/Physics/finger_right_joint")
            right_joint.CreateAttribute("newton:mimicEnabled", Sdf.ValueTypeNames.Bool).Set(True)
            left_finger = unique_named_prim(stage, "finger_left", UsdPhysics.RigidBodyAPI)
            right_finger = unique_named_prim(stage, "finger_right", UsdPhysics.RigidBodyAPI)
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.Scene):
                    scene = UsdPhysics.Scene(prim)
                    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
                    scene.CreateGravityMagnitudeAttr().Set(9.81)
            UsdLux.DomeLight.Define(stage, "/World/ambient_light").CreateIntensityAttr().Set(1000.0)
            articulation = [
                prim for prim in stage.Traverse()
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.GetName() == "base"
            ]
            if len(articulation) != 1:
                raise RuntimeError(f"机械臂 articulation 数量={len(articulation)}")
            base_prim = unique_named_prim(stage, "base")
            book_prim = unique_named_prim(stage, item["name"], UsdPhysics.RigidBodyAPI)
            world = World(stage_units_in_meters=1.0)
            robot = SingleArticulation(prim_path=str(articulation[0].GetPath()), name="manual_demo_robot")
            world.scene.add(robot)
            book_state = SingleRigidPrim(prim_path=str(book_prim.GetPath()), name="manual_demo_book")
            world.scene.add(book_state)
            book_contact_sensor = ContactSensor(Contact.create(
                str(book_prim.GetPath()) + "/ContactSensor",
                min_threshold=0.0, max_threshold=1000.0, radius=-1.0,
            ))
            book_contact_sensor.add_raw_contact_data_to_frame()
            world.reset()
            robot.disable_gravity()
            if robot.num_dof != len(EXPECTED_JOINTS):
                raise RuntimeError(f"机械臂 DOF={robot.num_dof}")
            dof_indices = {name: robot.get_dof_index(name) for name in EXPECTED_JOINTS}
            arm_indices = [dof_indices[name] for name in ARM_JOINTS]
            action_indices = [dof_indices[name] for name in ACTION_JOINTS]
            targets = np.zeros(robot.num_dof)
            zero_velocity = np.zeros(robot.num_dof)
            robot.set_joint_positions(targets)
            robot.set_joint_velocities(zero_velocity)
            stiffness = {
                "lift_joint": 100000.0,
                "joint1": 2000.0, "joint2": 2000.0, "joint3": 2000.0,
                "joint4": 2000.0, "joint5": 2000.0, "gripper_joint": 2000.0,
                "finger_left_joint": 50000.0, "finger_right_joint": 50000.0,
            }
            damping = {
                "lift_joint": 5000.0,
                "joint1": 100.0, "joint2": 100.0, "joint3": 100.0,
                "joint4": 100.0, "joint5": 100.0, "gripper_joint": 100.0,
                "finger_left_joint": 1000.0, "finger_right_joint": 1000.0,
            }
            kps = np.array([stiffness[name] for name in robot.dof_names])
            kds = np.array([damping[name] for name in robot.dof_names])
            contact_sensors = {}
            for name, body in (("left", left_finger), ("right", right_finger)):
                authoring = Contact.create(
                    str(body.GetPath()) + "/ContactSensor",
                    min_threshold=0.0, max_threshold=1000.0, radius=-1.0,
                )
                sensor = ContactSensor(authoring)
                sensor.add_raw_contact_data_to_frame()
                contact_sensors[name] = sensor
            kinematics = CartesianKinematics(orientation_weight=PARALLELISM_WEIGHT)

            sensor_config = json.loads(SENSOR_CONFIG_PATH.read_text(encoding="utf-8"))
            configure_book_spine_materials(stage, [item], unique_named_prim)
            usd_modules = {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom}
            lidars = create_lidars(stage, sensor_config, usd_modules)
            down_camera = create_down_rgbd(stage, sensor_config, usd_modules)
            cameras = []
            if not args.no_images:
                eye = np.array([3.2, 0.0, 2.4])
                look_target = np.array([0.0, 0.0, 1.25])
                primary_rtx = RtxCamera(
                    "/World/manual_primary_camera", tick_rate=sensor_config["frame_rate_hz"],
                    positions=eye, orientations=look_at_usd(eye, look_target),
                )
                primary = UsdGeom.Camera(primary_rtx.prims[0])
                primary.GetFocalLengthAttr().Set(18.0)
                primary.GetHorizontalApertureAttr().Set(sensor_config["horizontal_aperture_mm"])
                primary.GetVerticalApertureAttr().Set(sensor_config["vertical_aperture_mm"])
                primary.GetClippingRangeAttr().Set(Gf.Vec2f(*sensor_config["clipping_range_m"]))
                cameras = [
                    ("primary", CameraSensor(primary_rtx, resolution=(360, 640), annotators=["rgb"])),
                ]
            omni.timeline.get_timeline_interface().play()
            for _ in range(30):
                app.update()
            robot._articulation_view.set_gains(kps=kps, kds=kds)
            set_camera_view(eye=[3.0, 0.0, 1.7], target=[0.0, 0.0, 1.5])

            app_window = omni.appwindow.get_default_app_window()
            input_interface = carb.input.acquire_input_interface()
            keyboard = app_window.get_keyboard()
            mouse = app_window.get_mouse()
            windowing = carb.windowing.acquire_windowing_interface()
            os_window = app_window.get_window()
            control = {
                "running": True, "drag_enabled": False, "dragging": False,
                "last_cursor": None, "drag_target": None, "pinching": False,
                "force_adjustment": 0.0, "recording": False, "episode_dir": None,
                "steps_file": None, "summary": None, "record_index": 0,
                "status": "G+left drag; A/D depth; Space pinch; R record; Y/N review",
                "ik_error": None,
            }
            previous_command = targets.copy()
            previous_positions = None
            previous_velocities = None
            previous_timestamp = None

            def contact_data():
                frames = {name: sensor.get_data() for name, sensor in contact_sensors.items()}
                forces = np.array([float(frames[name].get("force", 0.0)) for name in ("left", "right")])
                vectors, normal_forces = [], []
                for name in ("left", "right"):
                    contacts = [c for c in frames[name].get("contacts", []) if item["name"] in (c["body0"], c["body1"])]
                    force = sum((np.asarray(c["impulse"], dtype=float) * 60.0 for c in contacts), start=np.zeros(3))
                    normal = sum(
                        float(np.asarray(c["impulse"], dtype=float) @ (np.asarray(c["normal"], dtype=float) / np.linalg.norm(c["normal"]))) * 60.0
                        for c in contacts
                    )
                    vectors.append(force)
                    normal_forces.append(normal)
                return frames, forces, np.asarray(vectors), np.asarray(normal_forces)

            def update_drag_target():
                if control["drag_target"] is None:
                    control["drag_target"] = kinematics.pose(robot.get_joint_positions()[arm_indices])[:3, 3].copy()
                cursor = windowing.get_cursor_position(os_window)
                if control["dragging"] and control["last_cursor"] is not None:
                    dx = float(cursor[0] - control["last_cursor"][0])
                    dy = float(cursor[1] - control["last_cursor"][1])
                    control["drag_target"][1] += dx * args.drag_scale
                    control["drag_target"][2] -= dy * args.drag_scale
                control["last_cursor"] = cursor
                if control["drag_enabled"]:
                    if control.get("forward"):
                        control["drag_target"][0] -= args.drag_scale
                    if control.get("backward"):
                        control["drag_target"][0] += args.drag_scale

            def pause_episode():
                if control["summary"] is None:
                    return
                control["recording"] = False
                if control["steps_file"] is not None:
                    control["steps_file"].close()
                    control["steps_file"] = None
                control["status"] = "REVIEW: Y=accept / N=reject"

            def finish_episode(accepted):
                if control["summary"] is None:
                    return
                control["recording"] = False
                if control["steps_file"] is not None:
                    control["steps_file"].close()
                    control["steps_file"] = None
                _, forces, _, _ = contact_data()
                control["summary"].update({
                    "success": bool(accepted),
                    "human_accepted": bool(accepted),
                    "final_contact_forces_n": forces,
                    "recorded_steps": control["record_index"],
                    "contains_attachment_or_book_pose_override": False,
                })
                write_json(control["episode_dir"] / "episode.json", control["summary"])
                print(f"MANUAL_EPISODE_SAVED={control['episode_dir']} accepted={accepted}", flush=True)
                control["status"] = "ACCEPTED" if accepted else "REJECTED / NOT ACCEPTED"
                control["summary"] = None
                control["episode_dir"] = None

            def start_episode():
                if control["summary"] is not None:
                    finish_episode(False)
                index = 0
                existing = sorted(args.output.glob("episode_*"))
                if existing:
                    index = max(int(path.name.split("_")[-1]) for path in existing) + 1
                episode_dir = args.output / f"episode_{index:06d}"
                episode_dir.mkdir(parents=True, exist_ok=False)
                if not args.no_images:
                    (episode_dir / "images").mkdir()
                control["episode_dir"] = episode_dir
                control["steps_file"] = (episode_dir / "steps.jsonl").open("w", encoding="utf-8")
                control["summary"] = {
                    "episode_index": index,
                    "scene_id": "manual_scene_42",
                    "target_id": item["name"],
                    "task_description": target_instruction(item),
                    "target": target,
                    "action_joints": ACTION_JOINTS,
                    "all_joint_names": EXPECTED_JOINTS,
                    "collection_mode": "manual",
                    "human_accepted": False,
                    "success": False,
                    "record_every": args.record_every,
                    "grip_force_band_n": [args.grip_force_min, args.grip_force_max],
                    "controls": "G+left drag=Y/Z; A/D=X; Space=pinch; R=record; Y=accept; N=reject; Esc=exit",
                }
                control["record_index"] = 0
                control["recording"] = True
                control["status"] = f"RECORDING episode_{index:06d}"
                print(f"MANUAL_RECORDING_STARTED={episode_dir}", flush=True)

            def record(frame):
                nonlocal previous_positions, previous_velocities, previous_timestamp
                if not control["recording"] or frame % args.record_every != 0:
                    return
                positions = robot.get_joint_positions().astype(float)
                velocities = robot.get_joint_velocities().astype(float)
                timestamp = frame / 60.0
                tcp_base = kinematics.pose(positions[arm_indices])
                tcp_world = usd_world(base_prim, UsdGeom, Usd) @ tcp_base
                frames, forces, force_vectors, normal_forces = contact_data()
                book_contacts = book_contact_sensor.get_data().get("contacts", [])
                book_net_force = sum(
                    (np.asarray(contact["impulse"], dtype=float) * 60.0 for contact in book_contacts), start=np.zeros(3),
                )
                if previous_positions is None or previous_velocities is None or previous_timestamp is None:
                    accelerations = np.zeros_like(positions)
                else:
                    dt = timestamp - previous_timestamp
                    accelerations = (velocities - previous_velocities) / dt if dt > 0 else np.zeros_like(positions)
                step = {
                    "index": control["record_index"],
                    "stage": "manual",
                    "target_id": item["name"],
                    "timestamp": timestamp,
                    "action": targets[action_indices].copy(),
                    "physical_state": {
                        "joint_names": EXPECTED_JOINTS,
                        "positions": positions,
                        "velocities": velocities,
                        "accelerations": accelerations,
                        "efforts": robot.get_measured_joint_efforts(),
                        "finger_contact_forces_n": forces,
                        "finger_contact_force_vectors_world_n": force_vectors,
                        "finger_contact_normal_forces_n": normal_forces,
                        "finger_contact_force_source": "physx_contact_impulse_all_components",
                        "target_book_linear_velocity_world": book_state.get_linear_velocity(),
                        "target_book_angular_velocity_world": book_state.get_angular_velocity(),
                        "target_book_net_contact_force_world_n": book_net_force,
                        "target_book_contacts": book_contacts,
                        "gripper_opening_m": gripper_opening(0.5 * (
                            positions[dof_indices["finger_left_joint"]] + positions[dof_indices["finger_right_joint"]]
                        )),
                        "target_book_width_m": item["width"],
                        "grasp_plane_parallelism_error_rad": parallelism_error(tcp_base[:3, :3], target["contact_rotation"]),
                        "book_pose_world": usd_world(book_prim, UsdGeom, Usd),
                        "tcp_base": tcp_base,
                        "tcp_world": tcp_world,
                        "contacts": frames,
                    },
                }
                if not args.no_images:
                    for name, camera in cameras:
                        data, _ = camera.get_data("rgb")
                        if data is None:
                            raise RuntimeError(f"相机尚未就绪: {name}")
                        rgb = np.asarray(data.numpy() if hasattr(data, "numpy") else data)[:, :, :3].astype(np.uint8)
                        relative = Path("images") / f"{control['record_index']:06d}_{name}.jpg"
                        Image.fromarray(rgb).save(control["episode_dir"] / relative, quality=90)
                        step[f"image_{name}"] = str(relative)
                    scans = {
                        name: read_lidar(lidar, parse_generic_model_output_data, usd_world, UsdGeom, Usd)
                        for name, lidar in lidars.items()
                    }
                    relative = Path("images") / f"{control['record_index']:06d}_lidar.jpg"
                    Image.fromarray(lidar_visualization(scans, target, item)).save(control["episode_dir"] / relative)
                    step["image_lidar"] = str(relative)
                control["steps_file"].write(json.dumps(json_value(step), ensure_ascii=False) + "\n")
                control["steps_file"].flush()
                previous_positions = positions
                previous_velocities = velocities
                previous_timestamp = timestamp
                control["record_index"] += 1

            def on_keyboard(event):
                pressed = event.type == carb.input.KeyboardEventType.KEY_PRESS
                released = event.type == carb.input.KeyboardEventType.KEY_RELEASE
                key = event.input
                if not pressed and not released:
                    return True
                if key == carb.input.KeyboardInput.G:
                    control["drag_enabled"] = pressed
                    if pressed:
                        control["drag_target"] = None
                        control["last_cursor"] = None
                    else:
                        control["dragging"] = False
                elif key == carb.input.KeyboardInput.A:
                    control["forward"] = pressed
                elif key == carb.input.KeyboardInput.D:
                    control["backward"] = pressed
                elif pressed and key == carb.input.KeyboardInput.SPACE:
                    control["pinching"] = not control["pinching"]
                    control["force_adjustment"] = 0.0
                elif pressed and key == carb.input.KeyboardInput.R:
                    if control["recording"]:
                        pause_episode()
                    else:
                        start_episode()
                elif pressed and key == carb.input.KeyboardInput.Y:
                    finish_episode(True)
                elif pressed and key == carb.input.KeyboardInput.N:
                    finish_episode(False)
                elif pressed and key == carb.input.KeyboardInput.ESCAPE:
                    control["running"] = False
                return True

            def on_mouse(event):
                if event.type == carb.input.MouseEventType.LEFT_BUTTON_DOWN and control["drag_enabled"]:
                    control["dragging"] = True
                    control["last_cursor"] = None
                elif event.type == carb.input.MouseEventType.LEFT_BUTTON_UP:
                    control["dragging"] = False
                return True

            keyboard_subscription = input_interface.subscribe_to_keyboard_events(keyboard, on_keyboard)
            mouse_subscription = input_interface.subscribe_to_mouse_events(mouse, on_mouse)
            status_label = None
            if True:
                window = ui.Window("Manual Book Demonstration", width=560, height=230)
                with window.frame:
                    with ui.VStack(spacing=6, height=0):
                        ui.Label("G + left drag: move gripper in screen plane; A/D: depth")
                        ui.Label("Space: pinch/release with force feedback; R: record")
                        ui.Label("Y: accept; N: reject; Esc: save and exit")
                        ui.Label(f"Target: {item['name']} | force band {args.grip_force_min:.1f}-{args.grip_force_max:.1f} N")
                        status_label = ui.Label(control["status"])
                        ui.Button("Pinch / release (Space)", clicked_fn=lambda: control.update(pinching=not control["pinching"]))
                        ui.Button("Start / stop recording (R)", clicked_fn=lambda: pause_episode() if control["recording"] else start_episode())
                        ui.Button("Accept demonstration (Y)", clicked_fn=lambda: finish_episode(True))
                        ui.Button("Reject demonstration (N)", clicked_fn=lambda: finish_episode(False))

            print("MANUAL_DEMO_READY: G+drag, A/D, Space, R, Y/N, Esc", flush=True)
            if args.auto_record:
                start_episode()
            frame = 0
            while app.is_running() and control["running"]:
                update_drag_target()
                if control["drag_target"] is not None and control["drag_enabled"]:
                    current = robot.get_joint_positions()[arm_indices]
                    current_rotation = kinematics.pose(current)[:3, :3]
                    try:
                        solution = kinematics.solve(
                            current, control["drag_target"], current_rotation,
                            restarts=1, random_scale=0.1, max_iterations=80,
                            position_tolerance=0.0005,
                        )
                        targets[arm_indices] = solution
                        control["ik_error"] = None
                    except ValueError as error:
                        control["ik_error"] = str(error)
                if control["pinching"]:
                    _, forces, _, _ = contact_data()
                    if forces.max() > args.grip_force_max:
                        control["force_adjustment"] += min(0.00020, 0.00002 * (forces.max() - args.grip_force_max))
                    elif forces.min() < args.grip_force_min:
                        control["force_adjustment"] -= min(0.00010, 0.00002 * (args.grip_force_min - forces.min()))
                    else:
                        control["force_adjustment"] *= 0.98
                    finger = float(np.clip(close_finger + control["force_adjustment"], -0.05, 0.0))
                    targets[dof_indices["finger_left_joint"]] = finger
                    targets[dof_indices["finger_right_joint"]] = finger
                else:
                    targets[dof_indices["finger_left_joint"]] = 0.0
                    targets[dof_indices["finger_right_joint"]] = 0.0
                command_velocities = (targets - previous_command) * 60.0
                robot.apply_action(ArticulationAction(
                    joint_positions=targets.copy(), joint_velocities=command_velocities
                ))
                previous_command = targets.copy()
                world.step(render=True)
                sync_lidar_poses(lidars, usd_world, usd_modules)
                sync_down_rgbd(down_camera, usd_world, usd_modules)
                record(frame)
                _, forces, _, _ = contact_data()
                if status_label is not None:
                    ik = " IK_FAILED" if control["ik_error"] else ""
                    status_label.text = f"{control['status']} | force L/R={forces[0]:.2f}/{forces[1]:.2f} N | pinch={control['pinching']}{ik}"
                frame += 1
                if args.frames > 0 and frame >= args.frames:
                    break
            if control["summary"] is not None:
                finish_episode(False)
            input_interface.unsubscribe_to_keyboard_events(keyboard, keyboard_subscription)
            input_interface.unsubscribe_to_mouse_events(mouse, mouse_subscription)
            world.stop()
    finally:
        app.close()
