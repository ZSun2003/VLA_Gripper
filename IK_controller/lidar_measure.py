from pathlib import Path
import math

import cv2
import numpy as np


LIDAR_NAMES = ("up",)


def lidar_attributes(config):
    columns = int(config["azimuth_columns"])
    rows = int(config["elevation_rows"])
    azimuth = np.linspace(-config["azimuth_fov_deg"] / 2.0, config["azimuth_fov_deg"] / 2.0, columns)
    elevation = np.linspace(-config["elevation_fov_deg"] / 2.0, config["elevation_fov_deg"] / 2.0, rows)
    azimuth_grid, elevation_grid = np.meshgrid(azimuth, elevation)
    count = rows * columns
    fire_time = np.rint(np.arange(count) * (1.0e9 / config["frame_rate_hz"] - 1.0) / (count - 1)).astype(np.int64)
    attributes = {
        "scanType": "SOLID_STATE",
        "rayType": "IDEALIZED",
        "intensityProcessing": "NORMALIZATION",
        "nearRangeM": float(config["near_range_m"]),
        "farRangeM": float(config["far_range_m"]),
        "rangeResolutionM": float(config["range_resolution_m"]),
        "rangeAccuracyM": float(config["range_accuracy_m"]),
        "azimuthErrorMean": 0.0,
        "azimuthErrorStd": float(config["angular_error_std_deg"]),
        "elevationErrorMean": 0.0,
        "elevationErrorStd": float(config["angular_error_std_deg"]),
        "minReflectance": float(config.get("min_reflectance", 0.01)),
        "minReflectionRangeM": float(config.get("min_reflection_range_m", 0.8)),
        "maxReturns": 1,
        "scanRateBaseHz": int(config["frame_rate_hz"]),
        "patternFiringRateHz": float(config["frame_rate_hz"]),
        "numberOfEmitters": count,
        "numberOfChannels": count,
        "rangeCount": 1,
        "numLines": 1,
        "numRaysPerLine": [count],
        "stateResolutionStep": 1,
        "rangesMinM": [float(config["near_range_m"])],
        "rangesMaxM": [float(config["far_range_m"])],
        "emitterStates": [{
            "azimuthDeg": azimuth_grid.ravel().tolist(),
            "elevationDeg": elevation_grid.ravel().tolist(),
            "fireTimeNs": fire_time.tolist(),
            "channelId": list(range(1, count + 1)),
            "rangeId": [0] * count,
        }],
        "intensityMappingType": "LINEAR",
    }
    emitter = attributes.pop("emitterStates")[0]
    result = {"omni:sensor:Core:" + key: value for key, value in attributes.items()}
    result.update({"omni:sensor:Core:emitterState:s001:" + key: value for key, value in emitter.items()})
    return result


def configure_book_spine_materials(stage, books, unique_named_prim, asset_dir=None):
    from isaacsim.core.experimental.materials import NonVisualMaterial
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    material = NonVisualMaterial(
        "/World/PhysicsMaterials/book_spine_radar",
        bases="paper",
        attributes=["retroreflective"],
    )
    shader = UsdShade.Shader.Define(stage, "/World/PhysicsMaterials/book_spine_radar/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.8, 0.8))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    material.materials[0].CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for item in books:
        if item["kind"] != "book":
            continue
        spine = unique_named_prim(stage, f"{item['name']}_spine_radar")
        if spine.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(spine).CreateDoubleSidedAttr().Set(True)
        UsdShade.MaterialBindingAPI.Apply(spine).Bind(material.materials[0])
        if item.get("title"):
            title_matches = [
                prim for prim in stage.Traverse()
                if prim.GetName() == "spine_title" and f"/{item['name']}/" in str(prim.GetPath())
            ]
            if len(title_matches) != 1:
                raise RuntimeError(f"{item['name']} 的书脊视觉面数量={len(title_matches)}")
            if asset_dir is None:
                texture_path = (Path(__file__).resolve().parent.parent / "Gripper_models/Environment_models" / item["spine_texture"]).resolve()
            else:
                texture_path = (Path(asset_dir) / Path(item["spine_texture"]).name).resolve()
            if not texture_path.is_file():
                raise FileNotFoundError(f"{item['name']} 的书脊贴图不存在: {texture_path}")
            title_material = NonVisualMaterial(
                f"/World/PhysicsMaterials/{item['name']}_spine_visual",
                bases="paper", attributes=["retroreflective"],
            )
            title_shader = UsdShade.Shader.Define(
                stage, f"/World/PhysicsMaterials/{item['name']}_spine_visual/PreviewSurface",
            )
            title_shader.CreateIdAttr("UsdPreviewSurface")
            title_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
            texture_shader = UsdShade.Shader.Define(
                stage, f"/World/PhysicsMaterials/{item['name']}_spine_visual/Texture",
            )
            texture_shader.CreateIdAttr("UsdUVTexture")
            texture_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_path)))
            texture_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            texture_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Color3f)
            title_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                texture_shader.ConnectableAPI(), "rgb",
            )
            title_material.materials[0].CreateSurfaceOutput().ConnectToSource(title_shader.ConnectableAPI(), "surface")
            if title_matches[0].IsA(UsdGeom.Mesh):
                UsdGeom.Mesh(title_matches[0]).CreateDoubleSidedAttr().Set(True)
            UsdShade.MaterialBindingAPI.Apply(title_matches[0]).Bind(title_material.materials[0])
    return {
        "base": "paper",
        "attributes": ["retroreflective"],
        "scope": "book_spine_only",
        "cover_material_changed": False,
        "spine_collision_geometry_changed": False,
    }


def read_raycast_lidar(lidar, world):
    from omni.physx import get_physx_scene_query_interface

    config = lidar["config"]
    columns = int(config.get("raycast_azimuth_columns", 256))
    rows = int(config.get("raycast_elevation_rows", 64))
    azimuth = np.radians(np.linspace(-config["azimuth_fov_deg"] / 2.0, config["azimuth_fov_deg"] / 2.0, columns))
    elevation = np.radians(np.linspace(-config["elevation_fov_deg"] / 2.0, config["elevation_fov_deg"] / 2.0, rows))
    azimuth_grid, elevation_grid = np.meshgrid(azimuth, elevation)
    azimuth_grid = azimuth_grid.ravel()
    elevation_grid = elevation_grid.ravel()
    directions = np.column_stack((
        np.cos(azimuth_grid) * np.cos(elevation_grid),
        np.sin(azimuth_grid) * np.cos(elevation_grid),
        np.sin(elevation_grid),
    ))
    directions = directions @ world[:3, :3].T
    origin = world[:3, 3]
    query = get_physx_scene_query_interface()
    near = float(config["near_range_m"])
    far = float(config["far_range_m"])
    distances = np.full(len(directions), np.inf)
    object_paths = np.full(len(directions), "", dtype=object)
    for index, direction in enumerate(directions):
        hit = query.raycast_closest(origin.tolist(), direction.tolist(), far)
        if not isinstance(hit, dict) or "hit" not in hit:
            raise RuntimeError(f"PhysX 射线返回格式错误: {hit}")
        if hit["hit"] and near <= float(hit["distance"]) <= far:
            distances[index] = float(hit["distance"])
            object_paths[index] = str(hit.get("rigidBody", ""))
    valid = np.isfinite(distances)
    lidar["last_scan_raw"] = {
        "azimuth_input": np.degrees(azimuth_grid),
        "elevation_input": np.degrees(elevation_grid),
        "distance_m": distances,
        "valid_mask": valid,
        "object_path": object_paths,
    }
    lidar["gmo_metadata"] = {
        "backend": "physx_raycast",
        "frame_of_reference": "SENSOR",
        "elements_coords_type": "SPHERICAL",
        "model_to_app_transform": np.eye(4).tolist(),
        "object_id_count": int(valid.sum()),
        "object_id_type": "rigid_body_path",
        "raycast_count": len(directions),
        "accumulate_outputs": False,
    }
    points = origin + directions[valid] * distances[valid, None]
    if not len(points):
        raise RuntimeError(f"PhysX 雷达没有有效回波: origin={origin.tolist()}")
    return points


def create_lidars(stage, sensor_config, usd_modules=None):
    from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor
    from IK_controller.ideal_arm import set_ideal_world_pose

    result = {}
    backend = sensor_config["lidar"].get("backend", "rtx")
    if backend not in ("rtx", "physx_raycast"):
        raise ValueError(f"未知雷达后端: {backend}")
    attributes = lidar_attributes(sensor_config["lidar"])
    for name in LIDAR_NAMES:
        mount = next(prim for prim in stage.Traverse() if prim.GetName() == f"lidar_{name}_link")
        path = (
            f"/World/hand_lidars/{name}" if usd_modules is not None
            else str(mount.GetPath().AppendChild(f"high_precision_{name}_lidar"))
        )
        authoring = Lidar(
            path,
            aux_output_level="FULL",
            tick_rate=sensor_config["lidar"]["frame_rate_hz"],
            accumulate_outputs=False,
        )
        prim = authoring.prims[0]
        missing = [key for key in attributes if not prim.HasAttribute(key)]
        if missing:
            raise RuntimeError(f"雷达 schema 缺少必要属性: {missing}")
        for key, value in attributes.items():
            attribute = prim.GetAttribute(key)
            value_type = attribute.GetTypeName()
            if value_type.isArray:
                attribute.Set(value_type.type.pythonClass(value))
            else:
                attribute.Set(value)
        for suffix, expected in (
            ("numberOfEmitters", attributes["omni:sensor:Core:numberOfEmitters"]),
            ("numberOfChannels", attributes["omni:sensor:Core:numberOfChannels"]),
            ("emitterState:s001:azimuthDeg", attributes["omni:sensor:Core:emitterState:s001:azimuthDeg"]),
            ("emitterState:s001:elevationDeg", attributes["omni:sensor:Core:emitterState:s001:elevationDeg"]),
        ):
            actual = prim.GetAttribute("omni:sensor:Core:" + suffix).Get()
            if isinstance(expected, list):
                if actual is None or len(actual) != len(expected):
                    raise RuntimeError(f"雷达 {name} 的射线参数未写入: {suffix}")
            elif actual != expected:
                raise RuntimeError(f"雷达 {name} 的参数不一致: {suffix}={actual}, expected={expected}")
        if usd_modules is not None:
            from Gripper_models.Run_HPC_Sensors import usd_world
            set_ideal_world_pose(prim, usd_world(mount, usd_modules["UsdGeom"], usd_modules["Usd"]), usd_modules)
        result[name] = {
            "authoring": authoring,
            "sensor": LidarSensor(authoring, annotators=["generic-model-output"]) if backend == "rtx" else None,
            "mount": mount,
            "root_pose": usd_modules is not None,
            "backend": backend,
            "config": sensor_config["lidar"],
        }
    return result


def aim_lidars(lidars, target, item, usd_world, usd_modules):
    from IK_controller.ideal_arm import set_ideal_world_pose

    spine = np.asarray(target["center_world"], dtype=float) + np.asarray(target["opening_normal"], dtype=float) * (item["depth"] / 2.0)
    for lidar in lidars.values():
        origin = usd_world(lidar["mount"], usd_modules["UsdGeom"], usd_modules["Usd"])[:3, 3]
        forward = spine - origin
        if np.linalg.norm(forward) < 1e-9:
            raise ValueError("雷达原点与书脊目标重合，无法主动瞄准")
        forward /= np.linalg.norm(forward)
        side = np.cross(np.array([0.0, 0.0, 1.0]), forward)
        if np.linalg.norm(side) < 1e-9:
            side = np.cross(np.array([0.0, 1.0, 0.0]), forward)
        side /= np.linalg.norm(side)
        up = np.cross(forward, side)
        up /= np.linalg.norm(up)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((forward, side, up))
        pose[:3, 3] = origin
        lidar["aim_pose"] = pose
        lidar["aim_target_world"] = spine.copy()
        lidar["active_optical_aim"] = True
        set_ideal_world_pose(lidar["authoring"].prims[0], pose, usd_modules)


def active_lidar_calibration(lidar, usd_world, usd_modules):
    from IK_controller.sensor_spatial import pose_error

    expected = np.asarray(lidar["aim_pose"], dtype=float)
    actual = usd_world(lidar["authoring"].prims[0], usd_modules["UsdGeom"], usd_modules["Usd"])
    mount = usd_world(lidar["mount"], usd_modules["UsdGeom"], usd_modules["Usd"])
    return {
        **pose_error(actual, expected),
        "expected_world": expected,
        "actual_world": actual,
        "fixed_mount_world": mount,
        "aim_target_world": lidar["aim_target_world"],
        "active_optical_aim": True,
        "mechanical_gimbal_simulated": False,
    }


def sync_lidar_poses(lidars, usd_world, usd_modules):
    from IK_controller.ideal_arm import set_ideal_world_pose

    for lidar in lidars.values():
        if lidar["root_pose"]:
            pose = usd_world(lidar["mount"], usd_modules["UsdGeom"], usd_modules["Usd"])
            if lidar.get("active_optical_aim"):
                pose = lidar["aim_pose"].copy()
                pose[:3, 3] = usd_world(lidar["mount"], usd_modules["UsdGeom"], usd_modules["Usd"])[:3, 3]
            set_ideal_world_pose(lidar["authoring"].prims[0], pose, usd_modules)


def read_lidar(lidar, parser, usd_world, UsdGeom, Usd):
    world = usd_world(lidar["authoring"].prims[0], UsdGeom, Usd)
    if lidar.get("backend") == "physx_raycast":
        return read_raycast_lidar(lidar, world)
    raw, _ = lidar["sensor"].get_data("generic-model-output")
    if raw is None or raw.size == 0:
        raise RuntimeError(
            f"高精度激光雷达尚未返回点云: origin={world[:3, 3].tolist()}, forward_x={world[:3, 0].tolist()}"
        )
    scan = parser(raw)
    lidar["last_scan_raw"] = {
        "azimuth_input": np.asarray(scan.x).copy(),
        "elevation_input": np.asarray(scan.y).copy(),
        "distance_m": np.asarray(scan.z).copy(),
        "object_id": np.asarray(scan.objId).copy(),
    }
    metadata = {
        "frame_of_reference": str(scan.frameOfReference),
        "elements_coords_type": str(scan.elementsCoordsType),
        "model_to_app_transform": np.asarray(scan.modelToAppTransform).tolist(),
        "object_id_count": int(scan.objId.size),
        "accumulate_outputs": False,
    }
    lidar["gmo_metadata"] = metadata
    azimuth = np.radians(np.asarray(scan.x, dtype=float))
    elevation = np.radians(np.asarray(scan.y, dtype=float))
    distance = np.asarray(scan.z, dtype=float)
    directions = np.column_stack((
        np.cos(azimuth) * np.cos(elevation),
        np.sin(azimuth) * np.cos(elevation),
        np.sin(elevation),
    ))
    local = directions * distance[:, None]
    valid = np.isfinite(local).all(axis=1) & (distance > 0.0)
    lidar["last_scan_raw"]["valid_mask"] = valid.copy()
    points = local[valid] @ world[:3, :3].T + world[:3, 3]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise RuntimeError(
            f"高精度激光雷达没有有效回波: origin={world[:3, 3].tolist()}, forward_x={world[:3, 0].tolist()}"
        )
    return points


def tangent_support(values, minimum_points=40):
    values = np.sort(np.asarray(values, dtype=float))
    groups = np.split(values, np.where(np.diff(values) > 0.006)[0] + 1)
    groups = [group for group in groups if len(group) >= minimum_points]
    if not groups:
        raise ValueError("雷达书脊横向点云不连续或有效点不足")
    group = min(groups, key=lambda points: min(abs(float(points[0])), abs(float(points[-1]))))
    return float(np.median(group[:3])), float(np.median(group[-3:]))


def target_scan_subset(scans, lidars, target_id):
    selected_scans = {}
    report = {
        "target_id": target_id,
        "identity_source": "physx_raycast_rigid_body_path",
        "color_used": False,
        "truth_dimensions_used": False,
        "sensors": {},
    }
    for name, points in scans.items():
        lidar = lidars[name]
        if lidar.get("backend") != "physx_raycast":
            selected_scans[name] = points
            report["sensors"][name] = {"filtered": False, "point_count": len(points)}
            continue
        raw = lidar.get("last_scan_raw") or {}
        if "object_path" not in raw:
            raise RuntimeError(f"{name} PhysX 雷达缺少命中刚体路径，无法关联 {target_id}")
        paths = np.asarray(raw["object_path"], dtype=str)
        if "valid_mask" in raw:
            paths = paths[np.asarray(raw["valid_mask"], dtype=bool)]
        if len(paths) != len(points):
            raise RuntimeError(f"{name} 雷达点云与命中路径数量不一致: {len(points)} vs {len(paths)}")
        selected = np.asarray([path.rsplit("/", 1)[-1] == target_id for path in paths])
        if selected.sum() < 100:
            raise RuntimeError(f"{name} 雷达命中目标 {target_id} 的有效点不足: {selected.sum()}")
        selected_scans[name] = points[selected]
        report["sensors"][name] = {
            "filtered": True,
            "raw_point_count": len(points),
            "target_point_count": int(selected.sum()),
        }
    return selected_scans, report


def measure_spatial_book(scans, target, item, sensor_config, enforce_thickness=True):
    normal = np.asarray(target["opening_normal"], dtype=float)
    row = np.asarray(target["row_direction"], dtype=float)
    center = np.asarray(target["center_world"], dtype=float)
    near, far = sensor_config["lidar"]["near_range_m"], sensor_config["lidar"]["far_range_m"]
    expected_spine = center + normal * (item["depth"] / 2.0)
    all_points = []
    sensor_metrics = {}
    for name, points in scans.items():
        if len(points) < 200:
            raise ValueError(f"{name} 雷达有效点不足: {len(points)}")
        depth = (points - center) @ normal
        tangent = (points - center) @ row
        vertical = points[:, 2] - center[2]
        selected = (
            (np.abs(tangent) <= 0.065)
            & (np.abs(vertical) <= min(0.12, item["height"] * 0.42))
            & (np.abs(depth - item["depth"] / 2.0) <= 0.045)
        )
        points = points[selected]
        if len(points) < 100:
            raise ValueError(f"{name} 雷达书脊 ROI 点不足: {len(points)}")
        depths = (points - center) @ normal
        plane_depth = float(np.median(depths))
        inliers = points[np.abs(depths - plane_depth) <= 0.003]
        if len(inliers) < 80:
            raise ValueError(f"{name} 雷达无法拟合稳定书脊平面: {len(inliers)}")
        tangent_values = (inliers - center) @ row
        lower_edge, upper_edge = tangent_support(tangent_values)
        width = upper_edge - lower_edge
        low, high = sensor_config["lidar"]["book_thickness_range_m"]
        if enforce_thickness and not low <= width <= high:
            raise ValueError(f"{name} 雷达测厚超出 20-70 mm: {width * 1000:.3f} mm")
        all_points.append(inliers)
        sensor_metrics[name] = {
            "width_m": width,
            "points": len(inliers),
            "spine_normal_from_book_center_m": plane_depth,
        }
    points = np.concatenate(all_points)
    tangents = (points - center) @ row
    low_edge, high_edge = tangent_support(tangents)
    width = high_edge - low_edge
    low, high = sensor_config["lidar"]["book_thickness_range_m"]
    if enforce_thickness and not low <= width <= high:
        raise ValueError(f"up 雷达测厚超出 20-70 mm: {width * 1000:.3f} mm")
    depths = (points - center) @ normal
    spine_depth = float(np.median(depths))
    spine_world = center + normal * spine_depth
    contact_world = target["contact_base"] + np.array([0.0, 0.0, 1.03])
    grasp_depth = float((contact_world - spine_world) @ (-normal))
    expected_depth = float(target["insertion_depth"])
    if abs(grasp_depth - expected_depth) > 0.005:
        raise ValueError(f"雷达抓取深度与规划不一致: {grasp_depth:.6f} vs {expected_depth:.6f} m")
    return {
        "width_m": width,
        "method": f"up_{sensor_config['lidar'].get('backend', 'rtx')}_range_only_plane_and_connected_tangent_support",
        "backend": sensor_config["lidar"].get("backend", "rtx"),
        "color_used": False,
        "sensor_measurements": sensor_metrics,
        "point_count": len(points),
        "spine_plane_world": spine_world.tolist(),
        "grasp_depth_m": grasp_depth,
        "requested_grasp_depth_m": expected_depth,
        "nominal_spine_depth_m": float((expected_spine - center) @ normal),
        "range_resolution_m": sensor_config["lidar"]["range_resolution_m"],
        "synthetic_precision_not_hardware_accuracy": True,
    }


def lidar_visualization(scans, target, item, size=(360, 640)):
    canvas = np.zeros((*size, 3), dtype=np.uint8)
    normal = np.asarray(target["opening_normal"], dtype=float)
    row = np.asarray(target["row_direction"], dtype=float)
    center = np.asarray(target["center_world"], dtype=float)
    colors = {"up": (255, 160, 50), "down": (80, 220, 120)}
    for name, points in scans.items():
        if len(points) == 0:
            continue
        local = points - center
        tangent = local @ row
        depth = local @ normal
        selected = (np.abs(tangent) < 0.18) & (np.abs(depth) < 0.22) & (np.abs(local[:, 2]) < 0.16)
        tangent, depth, vertical = tangent[selected], depth[selected], local[selected, 2]
        u = np.rint((tangent + 0.18) / 0.36 * (size[1] - 1)).astype(int)
        v = np.rint((0.16 - vertical) / 0.32 * (size[0] - 1)).astype(int)
        normalized = np.clip((depth + 0.16) / 0.32, 0.0, 1.0)
        for x, y, value in zip(u, v, normalized):
            color = np.asarray(colors[name]) * (0.35 + 0.65 * value)
            cv2.circle(canvas, (int(x), int(y)), 0, tuple(int(c) for c in color), -1)
    cv2.putText(canvas, "UP lidar | range geometry, no RGB", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"spine z={target['finger_entry_z_m'] * 1000:.0f} mm | book={item['name']}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    if not any(len(points) for points in scans.values()):
        cv2.putText(canvas, "NO VALID RETURNS - measurement invalid", (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 240), 1, cv2.LINE_AA)
    return canvas


def verify_sensor_geometry(sensor_config, urdf_path):
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf_path).getroot()
    for name in LIDAR_NAMES:
        expected = sensor_config["lidar"]["mounts_m"][name]
        joint = root.find(f"./joint[@name='lidar_{name}_mount_joint']")
        actual = np.fromstring(joint.find("origin").get("xyz"), sep=" ")
        if not np.allclose(actual, expected, atol=1e-12, rtol=0.0):
            raise ValueError(f"{name} 雷达安装坐标错误: {actual}")
        if not np.allclose(np.fromstring(joint.find("origin").get("rpy"), sep=" "), [0.0, -math.pi / 2.0, 0.0], atol=1e-9, rtol=0.0):
            raise ValueError(f"{name} 雷达射线 +X 未指向 gripper 局部 +Z")
    down = root.find("./joint[@name='rgbd_down_mount_joint']/origin")
    if down is None or not np.allclose(np.fromstring(down.get("xyz"), sep=" "), sensor_config["down_rgbd"]["mount_m"]):
        raise ValueError("down RGB-D 安装坐标错误")
    if not np.allclose(np.fromstring(down.get("rpy"), sep=" "), [0.0, 0.0, 0.0]):
        raise ValueError("down RGB-D 光学 +Z 必须指向 gripper 局部 +Z")
    if any(link.get("name") == "lidar_down_link" for link in root.findall("link")):
        raise ValueError("down 仍为激光雷达，未替换为 RGB-D")
    for name in ("finger_left", "finger_right"):
        pad = root.find(f"./link[@name='{name}']/collision[@name='finger_tip_collision']")
        origin = np.fromstring(pad.find("origin").get("xyz"), sep=" ")
        size = np.fromstring(pad.find("geometry/box").get("size"), sep=" ")
        if not np.allclose(origin, [0.0, 0.0085, 0.0]) or not np.allclose(size, [0.07844, 0.017, 0.11]):
            raise ValueError(f"{name} 接触盒不是 17 mm 厚: origin={origin}, size={size}")
    if any(link.get("name", "").startswith("rgbd_upper") for link in root.findall("link")):
        raise ValueError("旧版 rgbd_upper 坐标系仍然存在；当前应为 up 激光雷达与 down RGB-D")
    return {
        "up_lidar_forward": "gripper +Z via mount local +X",
        "down_rgbd_forward": "gripper +Z via optical local +Z",
        "finger_pad_plane": "XZ",
        "finger_pad_x_range_m": [-0.03922, 0.03922],
        "finger_pad_z_range_m": [-0.055, 0.055],
        "finger_pad_y_range_m": [0.0, 0.017],
        "finger_pad_thickness_axis": "Y",
    }
