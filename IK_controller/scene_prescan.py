from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Gripper_models.Generate_Bookshelf_Scene import TITLE_CAMERA_BY_BOOKSHELF
from IK_controller.episode_geometry import book_episode_target
from IK_controller.rgbd_measure import depth_points, measure_book_alignment
from IK_controller.sensor_spatial import external_frame_report
from Gripper_models.Run_HPC_Sensors import usd_world

SENSOR_CONFIG_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "sensor_config.json"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_, np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def public_measurement(measurement):
    return {key: json_value(value) for key, value in measurement.items() if key != "mask"}


def main():
    parser = argparse.ArgumentParser(description="不加载机械臂，使用全部书架 RGB-D 相机建立场景共享空间地图")
    parser.add_argument("--scene-urdf", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, default=0.003)
    parser.add_argument("--probe-episode", type=Path, help="仅诊断：复用 episode 的雷达位姿，在无机械臂场景采集真实点云")
    parser.add_argument("--probe-min-reflectance", type=float, help="仅诊断：覆盖雷达最小反射率，不改变正常采集配置")
    parser.add_argument("--probe-min-reflection-range", type=float, help="仅诊断：覆盖 minReflectionRangeM，不改变正常采集配置")
    parser.add_argument("--probe-diagnostic-cube", action="store_true", help="仅在探针场景加入已知位置立方体；禁止用于厚度测量或训练")
    parser.add_argument("--probe-forward-axis", choices=("x", "z", "negx", "negz"), default="x", help="仅诊断：比较射线坐标轴约定；非 x 模式强制使用诊断立方体")
    parser.add_argument("--probe-identity-pose", action="store_true", help="仅诊断：在空旷位置使用单位姿态雷达和正前方立方体")
    parser.add_argument("--probe-backend", choices=("rtx", "physx_raycast"), help="仅诊断：选择 RTX 或真实碰撞射线后端；默认沿用场景配置")
    args = parser.parse_args()
    args.probe_diagnostic_cube = args.probe_diagnostic_cube or args.probe_forward_axis != "x" or args.probe_identity_pose
    scene_path = args.scene_urdf.resolve()
    manifest_path = args.scene_manifest.resolve()
    output = args.output.resolve()
    if args.voxel_size <= 0.0:
        parser.error("点云体素尺寸必须为正数")
    config = json.loads(SENSOR_CONFIG_PATH.read_text(encoding="utf-8"))
    if args.probe_backend is not None:
        config["lidar"]["backend"] = args.probe_backend
    if args.probe_min_reflectance is not None:
        if not 0.0 <= args.probe_min_reflectance <= 1.0:
            parser.error("探针最小反射率必须位于 [0,1]")
        config["lidar"]["min_reflectance"] = args.probe_min_reflectance
    if args.probe_min_reflection_range is not None:
        if args.probe_min_reflection_range < 0.0:
            parser.error("探针 minReflectionRangeM 不能为负数")
        config["lidar"]["min_reflection_range_m"] = args.probe_min_reflection_range
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = ET.parse(scene_path).getroot()
    if root.find("./link[@name='world']") is None:
        parser.error("预扫场景必须保留 world 根链接")
    arm_names = {"gripper", "finger_left", "finger_right", "lift", "link1", "link2", "link3", "link4", "link5"}
    if any(link.get("name") in arm_names for link in root.findall("link")):
        parser.error("静态预扫场景不得包含机械臂")
    output.mkdir(parents=True, exist_ok=True)
    (output / "rigs").mkdir(exist_ok=True)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "enable_crashreporter": False})
    sys.excepthook = sys.__excepthook__
    try:
        print("PRESCAN_IMPORT_BEGIN", flush=True)
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        with tempfile.TemporaryDirectory(prefix=".scene_prescan_", dir=PROJECT_ROOT) as cache_dir:
            cache = Path(cache_dir)
            tree = ET.parse(scene_path)
            for mesh in tree.getroot().findall(".//mesh"):
                filename = mesh.get("filename")
                if filename and not Path(filename).is_absolute():
                    mesh.set("filename", str((scene_path.parent / filename).resolve()))
            runtime_urdf = cache / "sensor_scene.urdf"
            tree.write(runtime_urdf, encoding="utf-8", xml_declaration=True)
            importer = URDFImporter(URDFImporterConfig(
                urdf_path=str(runtime_urdf), usd_path=str(cache),
                merge_fixed_joints=False, merge_mesh=False,
                collision_from_visuals=False, collision_type="Convex Decomposition",
                allow_self_collision=True, fix_base=None,
            ))
            omni.usd.get_context().open_stage(importer.import_urdf())
            print("PRESCAN_URDF_IMPORTED", flush=True)
            for _ in range(10):
                app.update()
            stage = omni.usd.get_context().get_stage()
            print("PRESCAN_STAGE_READY", flush=True)
            stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
            for prim in stage.Traverse():
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr().Set(True)
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.Scene):
                    scene = UsdPhysics.Scene(prim)
                    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
                    scene.CreateGravityMagnitudeAttr().Set(0.0)
            UsdLux.DomeLight.Define(stage, "/World/ambient_light").CreateIntensityAttr().Set(1000.0)

            def unique_prim(name):
                matches = [prim for prim in stage.Traverse() if prim.GetName() == name]
                if len(matches) != 1:
                    raise RuntimeError(f"预扫场景外参不唯一: {name}: {len(matches)}")
                return matches[0]

            sensors = {}
            calibration = []
            resolution = (config["resolution_height"], config["resolution_width"])
            for rig in config["rigs"]:
                sensors[rig] = {}
                for kind in ("rgb", "depth_left", "depth_right"):
                    frame = unique_prim(f"rgbd_{rig}_{kind}_optical_frame")
                    rtx = RtxCamera(
                        str(frame.GetPath().AppendChild("environment_prescan_camera")),
                        tick_rate=config["frame_rate_hz"],
                    )
                    UsdGeom.Xformable(rtx.prims[0]).AddRotateXOp().Set(180.0)
                    camera = UsdGeom.Camera(rtx.prims[0])
                    camera.GetFocalLengthAttr().Set(config["external_focal_length_mm"])
                    camera.GetHorizontalApertureAttr().Set(config["horizontal_aperture_mm"])
                    camera.GetVerticalApertureAttr().Set(config["vertical_aperture_mm"])
                    camera.GetClippingRangeAttr().Set(Gf.Vec2f(*config["clipping_range_m"]))
                    annotators = ["rgb", "distance_to_image_plane"] if kind == "rgb" else ["distance_to_image_plane"]
                    sensors[rig][kind] = {
                        "frame": frame,
                        "sensor": CameraSensor(rtx, resolution=resolution, annotators=annotators),
                    }
                    actual = usd_world(frame, UsdGeom, Usd)
                    report = external_frame_report(scene_path, rig, actual, kind)
                    if report["position_error_m"] > 0.001 or report["rotation_error_deg"] > 0.5:
                        raise RuntimeError(f"预扫相机外参错误: {report}")
                    calibration.append(report)

            def capture(sensor, annotator):
                for _ in range(30):
                    data, _ = sensor.get_data(annotator)
                    if data is not None:
                        return np.asarray(data.numpy() if hasattr(data, "numpy") else data)
                    app.update()
                raise RuntimeError(f"预扫相机没有返回 {annotator}")

            omni.timeline.get_timeline_interface().play()
            for _ in range(30):
                app.update()
            if args.probe_episode is not None:
                from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data
                from IK_controller.ideal_arm import set_ideal_world_pose
                from IK_controller.lidar_measure import configure_book_spine_materials, create_lidars, measure_spatial_book, read_lidar, sync_lidar_poses

                episode_path = args.probe_episode.resolve()
                episode = json.loads(episode_path.read_text(encoding="utf-8"))
                raw_path = episode_path.parent / "lidar_raw_up_attempt_00.npz"
                if raw_path.is_file():
                    sensor_world = np.load(raw_path)["sensor_world"]
                else:
                    sensor_world = np.asarray(episode["lidar_measurement_capture"]["sensor_frames_world"]["up"], dtype=float)
                item = next(book for book in manifest["objects"] if book["name"] == episode["target_id"])
                target = episode["target"]
                material = configure_book_spine_materials(
                    stage, manifest["objects"],
                    lambda _stage, name, required_api=None: unique_prim(name),
                    scene_path.parent / "book_spines",
                )
                expected_spine = np.asarray(target["center_world"]) + np.asarray(target["opening_normal"]) * (item["depth"] / 2.0)
                if args.probe_identity_pose:
                    sensor_world = np.eye(4)
                    sensor_world[:3, 3] = [0.0, 0.0, 3.0]
                    expected_spine = np.array([0.4, 0.0, 3.0])
                    args.probe_forward_axis = "x"
                if args.probe_forward_axis != "x":
                    forward = expected_spine - sensor_world[:3, 3]
                    forward /= np.linalg.norm(forward)
                    side = np.cross(np.array([0.0, 0.0, 1.0]), forward)
                    side /= np.linalg.norm(side)
                    up = np.cross(forward, side)
                    up /= np.linalg.norm(up)
                    if args.probe_forward_axis == "z":
                        basis = np.column_stack((side, up, forward))
                    elif args.probe_forward_axis == "negx":
                        basis = np.column_stack((-forward, side, -up))
                    else:
                        basis = np.column_stack((side, -up, -forward))
                    sensor_world = sensor_world.copy()
                    sensor_world[:3, :3] = basis
                mount = UsdGeom.Xform.Define(stage, "/World/lidar_up_link")
                usd_modules = {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom}
                set_ideal_world_pose(mount.GetPrim(), sensor_world, usd_modules)
                lidars = create_lidars(stage, config, usd_modules)
                expected_spine = np.asarray(target["center_world"]) + np.asarray(target["opening_normal"]) * (item["depth"] / 2.0)
                if args.probe_diagnostic_cube:
                    cube = UsdGeom.Cube.Define(stage, "/World/lidar_probe_diagnostic_cube")
                    cube.GetSizeAttr().Set(0.08)
                    cube_pose = np.eye(4)
                    cube_pose[:3, 3] = expected_spine
                    set_ideal_world_pose(cube.GetPrim(), cube_pose, usd_modules)
                    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()).CreateKinematicEnabledAttr().Set(True)
                for lidar in lidars.values():
                    lidar["aim_pose"] = sensor_world.copy()
                    lidar["aim_target_world"] = expected_spine.copy()
                    lidar["active_optical_aim"] = True
                points = None
                for _ in range(20):
                    sync_lidar_poses(lidars, usd_world, usd_modules)
                    try:
                        points = read_lidar(lidars["up"], parse_generic_model_output_data, usd_world, UsdGeom, Usd)
                        break
                    except RuntimeError:
                        app.update()
                if points is None:
                    raise RuntimeError("无机械臂雷达探针未返回有效点云")
                raw = lidars["up"]["last_scan_raw"]
                np.savez_compressed(
                    output / "lidar_probe_raw.npz", **raw,
                    points_world=points, sensor_world=sensor_world,
                )
                azimuth = np.asarray(raw["azimuth_input"], dtype=float)
                elevation = np.asarray(raw["elevation_input"], dtype=float)
                valid = np.asarray(raw["valid_mask"], dtype=bool)
                central = (np.abs(azimuth) <= 2.0) & (np.abs(elevation) <= 2.0)
                expected_spine = np.asarray(target["center_world"]) + np.asarray(target["opening_normal"]) * (item["depth"] / 2.0)
                try:
                    from omni.physx import get_physx_scene_query_interface

                    direction = expected_spine - sensor_world[:3, 3]
                    direction /= np.linalg.norm(direction)
                    hit = get_physx_scene_query_interface().raycast_closest(
                        sensor_world[:3, 3].tolist(), direction.tolist(), 0.8,
                    )
                    direct_raycast = repr(hit)
                except Exception as error:
                    direct_raycast = f"{type(error).__name__}: {error}"
                report = {
                    "target_id": item["name"], "arm_loaded": False,
                    "backend": config["lidar"]["backend"],
                    "probe_forward_axis": args.probe_forward_axis,
                    "probe_identity_pose": args.probe_identity_pose,
                    "sensor_world": sensor_world,
                    "target_in_sensor": (expected_spine - sensor_world[:3, 3]) @ sensor_world[:3, :3],
                    "direct_raycast": direct_raycast,
                    "point_count": len(points), "central_rays": int(central.sum()),
                    "central_valid": int((central & valid).sum()),
                    "min_reflectance": config["lidar"].get("min_reflectance", 0.01),
                    "min_reflection_range_m": config["lidar"].get("min_reflection_range_m", 0.8),
                    "object_id_shape": list(raw.get("object_id", raw.get("object_path")).shape),
                    "radar_material": material,
                    "diagnostic_cube_center": expected_spine if args.probe_diagnostic_cube else None,
                    "thickness_measurement_skipped": bool(args.probe_diagnostic_cube),
                    "raw_file": str(output / "lidar_probe_raw.npz"),
                }
                if args.probe_diagnostic_cube:
                    report.update({
                        "passed": bool(report["central_valid"] > 0),
                        "diagnostic_cube_detection_only": True,
                    })
                else:
                    try:
                        measurement = measure_spatial_book({"up": points}, target, item, config)
                        report.update({"passed": True, "measurement": measurement})
                    except (ValueError, RuntimeError) as error:
                        report.update({"passed": False, "error": str(error)})
                (output / "probe.json").write_text(json.dumps(json_value(report), ensure_ascii=False, indent=2), encoding="utf-8")
                print(
                    f"LIDAR_PROBE_COMPLETE={output / 'probe.json'} points={len(points)} "
                    f"central={report['central_valid']} passed={report['passed']}", flush=True,
                )
                return
            rig_data = {}
            fused_points = []
            fused_sources = []
            for rig_index, rig in enumerate(config["rigs"]):
                for _ in range(4):
                    app.update()
                rgb = capture(sensors[rig]["rgb"]["sensor"], "rgb")[:, :, :3].astype(np.uint8)
                depth = np.asarray(capture(sensors[rig]["rgb"]["sensor"], "distance_to_image_plane")).squeeze()
                camera_world = usd_world(sensors[rig]["rgb"]["frame"], UsdGeom, Usd)
                rig_data[rig] = {"rgb": rgb, "depth": depth, "camera_world": camera_world}
                Image.fromarray(rgb).save(output / "rigs" / f"{rig}_rgb.png")
                np.savez_compressed(output / "rigs" / f"{rig}_depth.npz", depth=depth, camera_world=camera_world)
                height, width = depth.shape
                fx = width * config["external_focal_length_mm"] / config["horizontal_aperture_mm"]
                fy = height * config["external_focal_length_mm"] / config["vertical_aperture_mm"]
                points = depth_points(depth, np.ones_like(depth, dtype=bool), fx, fy, width / 2.0, height / 2.0)
                points = points @ camera_world[:3, :3].T + camera_world[:3, 3]
                fused_points.append(points)
                fused_sources.append(np.full(len(points), rig_index, dtype=np.uint8))
                for kind in ("depth_left", "depth_right"):
                    stereo_depth = np.asarray(capture(sensors[rig][kind]["sensor"], "distance_to_image_plane")).squeeze()
                    np.savez_compressed(
                        output / "rigs" / f"{rig}_{kind}.npz", depth=stereo_depth,
                        camera_world=usd_world(sensors[rig][kind]["frame"], UsdGeom, Usd),
                    )
                print(f"PRESCAN_RGBD_COMPLETE={rig} resolution={width}x{height}", flush=True)

            points = np.concatenate(fused_points)
            sources = np.concatenate(fused_sources)
            voxels = np.floor(points / args.voxel_size).astype(np.int64)
            _, indices = np.unique(voxels, axis=0, return_index=True)
            np.savez_compressed(
                output / "pointcloud.npz", points_world=points[indices].astype(np.float32),
                source_rig=sources[indices], voxel_size_m=args.voxel_size,
                rig_names=np.asarray(config["rigs"]),
            )

            books = {}
            for item in manifest["objects"]:
                if item["kind"] != "book":
                    continue
                target = book_episode_target(dict(item, graspable=True))
                rig_order = list(dict.fromkeys([TITLE_CAMERA_BY_BOOKSHELF[item["bookshelf"]], *config["rigs"]]))
                candidates = []
                visibility = []
                for rig in rig_order:
                    data = rig_data[rig]
                    try:
                        measurement = measure_book_alignment(
                            data["rgb"], data["depth"], data["camera_world"],
                            target, config, item, config["external_focal_length_mm"],
                        )
                    except ValueError as error:
                        visibility.append({"rig": rig, "observed": False, "error": str(error)})
                        continue
                    score = abs(measurement["row_offset_m"]) + abs(measurement["normal_offset_m"])
                    score += 0.02 * math.radians(measurement["plane_normal_difference_deg"])
                    candidates.append((score, rig, measurement))
                    visibility.append({"rig": rig, "observed": True, "score": score})
                report = {"target_id": item["name"], "visibility": visibility}
                if candidates:
                    score, rig, measurement = min(candidates, key=lambda value: value[0])
                    report.update({
                        "status": "observed", "best_rig": rig, "score": score,
                        "measurement": public_measurement(measurement),
                    })
                else:
                    report["status"] = "unresolved"
                books[item["name"]] = report
                print(f"PRESCAN_BOOK={item['name']} status={report['status']} best_rig={report.get('best_rig')}", flush=True)

            report = {
                "version": 1,
                "scene_urdf": str(scene_path),
                "scene_manifest": str(manifest_path),
                "scene_sha256": file_hash(scene_path),
                "manifest_sha256": file_hash(manifest_path),
                "sensor_config_sha256": file_hash(SENSOR_CONFIG_PATH),
                "scanner_sha256": file_hash(__file__),
                "arm_loaded": False,
                "resolution": [config["resolution_width"], config["resolution_height"]],
                "camera_count": len(config["rigs"]) * 3,
                "camera_calibration": calibration,
                "map": {
                    "file": "pointcloud.npz", "frame": "world",
                    "voxel_size_m": args.voxel_size, "point_count": len(indices),
                    "source": "all_four_rgbd_rigs",
                },
                "books": books,
                "observed_book_count": sum(book["status"] == "observed" for book in books.values()),
                "book_count": len(books),
                "complete": all(book["status"] == "observed" for book in books.values()),
                "reachability_inferred_from_scan": False,
                "permitted_use": "static_target_prior_camera_selection_and_spatial_mapping",
                "thickness_and_grasp_depth_require_live_lidar": True,
            }
            (output / "scan.json").write_text(json.dumps(json_value(report), ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"PRESCAN_COMPLETE={output / 'scan.json'} books={report['observed_book_count']}/{len(books)}", flush=True)
    except BaseException as error:
        import traceback
        print(f"PRESCAN_ABORT={type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
