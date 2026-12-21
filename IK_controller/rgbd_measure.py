import math

import cv2
import numpy as np


BOOK_ROW_ASSOCIATION_TOLERANCE_M = 0.020


COLOR_RGB = {
    "red": (1.0, 0.0, 0.0),
    "orange": (1.0, 0.5, 0.0),
    "yellow": (1.0, 1.0, 0.0),
    "green": (0.0, 0.65, 0.0),
    "cyan": (0.0, 1.0, 1.0),
    "blue": (0.0, 0.0, 1.0),
    "purple": (0.5, 0.0, 0.5),
    "white": (1.0, 1.0, 1.0),
}


def intrinsics_from_config(config, width, height, focal_length_mm=None):
    focal_length_mm = config["focal_length_mm"] if focal_length_mm is None else focal_length_mm
    fx = width * focal_length_mm / config["horizontal_aperture_mm"]
    fy = height * focal_length_mm / config["vertical_aperture_mm"]
    return fx, fy, width / 2.0, height / 2.0


def project_point(point, fx, fy, cx, cy):
    if point[2] <= 0.0:
        raise ValueError("目标位于 RGBD 相机后方")
    return np.array([fx * point[0] / point[2] + cx, fy * point[1] / point[2] + cy])


def depth_points(depth, mask, fx, fy, cx, cy):
    rows, columns = np.nonzero(mask)
    values = depth[rows, columns].astype(float)
    valid = np.isfinite(values) & (values > 0.02) & (values < 5.0)
    rows, columns, values = rows[valid], columns[valid], values[valid]
    return np.column_stack(((columns - cx) * values / fx, (rows - cy) * values / fy, values))


def select_spine_row_component(world_points, row_direction, center, thickness_hint):
    world_points = np.asarray(world_points, dtype=float)
    row_direction = np.asarray(row_direction, dtype=float)
    center = np.asarray(center, dtype=float)
    tangents = (world_points - center) @ row_direction
    order = np.argsort(tangents)
    groups = np.split(order, np.where(np.diff(tangents[order]) > 0.006)[0] + 1)
    candidates = []
    for group in groups:
        if len(group) < 30:
            continue
        lower = float(tangents[group[0]])
        upper = float(tangents[group[-1]])
        if 0.008 <= upper - lower <= 0.090:
            candidates.append((min(abs(lower), abs(upper)), group, lower, upper))
    if candidates:
        _, selected, lower, upper = min(candidates, key=lambda value: value[0])
        method = "depth_row_gap_component"
    else:
        window = max(0.015, 0.60 * float(thickness_hint))
        selected = np.flatnonzero(np.abs(tangents) <= window)
        if len(selected) < 30:
            raise ValueError("RGBD 书脊横向分组无法隔离目标书")
        lower = float(tangents[selected].min())
        upper = float(tangents[selected].max())
        method = "nominal_width_bounded_row_roi_not_thickness_measurement"
    return selected, {
        "method": method,
        "row_bounds_relative_to_prior_m": [lower, upper],
        "input_point_count": len(world_points),
        "selected_point_count": len(selected),
        "thickness_estimated_from_rgbd": False,
    }


def plane_inliers(points, threshold=0.003, iterations=120, seed=42, preferred_normal=None, minimum_alignment=0.0):
    if len(points) < 30:
        raise ValueError(f"RGBD 平面点云不足: {len(points)}")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm
        if preferred_normal is not None and abs(float(normal @ preferred_normal)) < minimum_alignment:
            continue
        offset = -float(normal @ sample[0])
        selected = np.abs(points @ normal + offset) < threshold
        count = int(selected.sum())
        if best is None or count > best[0]:
            best = (count, selected)
    if (best is None or best[0] < 30) and preferred_normal is not None:
        normal = np.asarray(preferred_normal, dtype=float)
        normal /= max(np.linalg.norm(normal), 1e-12)
        selected = np.abs((points - np.median(points, axis=0)) @ normal) < threshold
        if int(selected.sum()) >= 30:
            best = (int(selected.sum()), selected)
    if best is None or best[0] < 30:
        raise ValueError("RGBD 无法拟合稳定书脊平面")
    return best[1]


def measure_book_thickness(rgb, depth, camera_world, target, sensor_config, item):
    depth = np.asarray(depth, dtype=float).squeeze()
    rgb = np.asarray(rgb)[:, :, :3].astype(np.uint8)
    if depth.shape != rgb.shape[:2]:
        raise ValueError(f"RGBD 尺寸不一致: rgb={rgb.shape}, depth={depth.shape}")
    height, width = depth.shape
    fx, fy, cx, cy = intrinsics_from_config(sensor_config, width, height)
    inverse = np.linalg.inv(camera_world)
    center_world = np.asarray(target["center_world"], dtype=float)
    center_camera = (inverse @ np.append(center_world, 1.0))[:3]
    uv = project_point(center_camera, fx, fy, cx, cy)
    z = float(center_camera[2])
    half_u = max(12, int(math.ceil(fx * 0.075 / z)))
    half_v = max(12, int(math.ceil(fy * item["height"] * 0.65 / z)))
    x0 = max(0, int(math.floor(uv[0] - half_u)))
    x1 = min(width, int(math.ceil(uv[0] + half_u)))
    y0 = max(0, int(math.floor(uv[1] - half_v)))
    y1 = min(height, int(math.ceil(uv[1] + half_v)))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("RGBD 目标 ROI 在图像之外")
    roi = np.zeros_like(depth, dtype=bool)
    roi[y0:y1, x0:x1] = True
    near = np.isfinite(depth) & (depth > 0.02) & (np.abs(depth - z) <= 0.12)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    reference = np.uint8([[[channel * 255.0 for channel in COLOR_RGB[item["color"]]]]])
    target_hsv = cv2.cvtColor(reference, cv2.COLOR_RGB2HSV)[0, 0]
    if item["color"] == "white":
        color_mask = (hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 80)
    else:
        distance = np.abs(hsv[:, :, 0].astype(float) - float(target_hsv[0]))
        distance = np.minimum(distance, 180.0 - distance)
        color_mask = (distance <= 18) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 40)
    mask = roi & near & color_mask
    if np.count_nonzero(mask) < 30:
        mask = roi & near
    points = depth_points(depth, mask, fx, fy, cx, cy)
    selected = plane_inliers(points)
    inliers = points[selected]
    tangent_camera = camera_world[:3, :3].T @ np.asarray(target["row_direction"], dtype=float)
    tangent_camera /= np.linalg.norm(tangent_camera)
    coordinates = inliers @ tangent_camera
    low, high = np.percentile(coordinates, [2.0, 98.0])
    thickness = float(high - low)
    if not 0.020 <= thickness <= 0.070:
        raise ValueError(f"RGBD 书厚测量异常: {thickness:.4f} m")
    return {
        "width_m": thickness,
        "method": "rgbd_color_depth_roi_plane_tangent_p2_p98",
        "points": len(inliers),
        "roi": [x0, y0, x1, y1],
        "nominal_depth_m": z,
    }


def create_down_rgbd(stage, sensor_config, usd_modules):
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from IK_controller.ideal_arm import set_ideal_world_pose
    from Gripper_models.Run_HPC_Sensors import usd_world

    matches = [prim for prim in stage.Traverse() if prim.GetName() == "rgbd_down_link"]
    if len(matches) != 1:
        raise RuntimeError(f"down RGBD 安装坐标系数量={len(matches)}")
    mount = matches[0]
    config = sensor_config["down_rgbd"]
    rtx = RtxCamera(
        "/World/down_rgbd_camera",
        tick_rate=sensor_config["frame_rate_hz"],
        positions=np.zeros(3),
        orientations=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    prim = rtx.prims[0]
    camera = usd_modules["UsdGeom"].Camera(prim)
    camera.GetFocalLengthAttr().Set(float(config["focal_length_mm"]))
    camera.GetHorizontalApertureAttr().Set(sensor_config["horizontal_aperture_mm"])
    camera.GetVerticalApertureAttr().Set(sensor_config["vertical_aperture_mm"])
    camera.GetClippingRangeAttr().Set(usd_modules["Gf"].Vec2f(*sensor_config["clipping_range_m"]))
    set_ideal_world_pose(prim, usd_world(mount, usd_modules["UsdGeom"], usd_modules["Usd"]) @ np.diag([1.0, -1.0, -1.0, 1.0]), usd_modules)
    return {
        "rtx": rtx,
        "sensor": CameraSensor(
            rtx,
            resolution=tuple(config["resolution"]),
            annotators=["rgb", "distance_to_image_plane"],
        ),
        "mount": mount,
        "aim_enabled": bool(config.get("active_optical_aim", False)),
        "active_optical_aim": False,
    }


def aim_down_rgbd(camera, target, mount_world):
    optical_world = np.asarray(mount_world, dtype=float).copy()
    aim_target = np.asarray(target["center_world"], dtype=float)
    forward = aim_target - optical_world[:3, 3]
    if np.linalg.norm(forward) < 1e-9:
        raise ValueError("down RGB-D 原点与目标重合，无法主动瞄准")
    forward /= np.linalg.norm(forward)
    right = np.cross(np.array([0.0, 0.0, 1.0]), forward)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    optical_world[:3, :3] = np.column_stack((right, down, forward))
    camera["aim_pose"] = optical_world.copy()
    camera["aim_target_world"] = aim_target.copy()
    camera["fixed_mount_world"] = np.asarray(mount_world, dtype=float).copy()
    camera["active_optical_aim"] = True
    camera["mechanical_gimbal_simulated"] = False
    return optical_world


def sync_down_rgbd(camera, usd_world, usd_modules, target=None):
    from IK_controller.ideal_arm import set_ideal_world_pose

    mount_world = usd_world(camera["mount"], usd_modules["UsdGeom"], usd_modules["Usd"])
    if target is not None and camera.get("aim_enabled", False):
        optical_world = aim_down_rgbd(camera, target, mount_world)
    else:
        optical_world = mount_world
        camera["active_optical_aim"] = False
    set_ideal_world_pose(camera["rtx"].prims[0], optical_world @ np.diag([1.0, -1.0, -1.0, 1.0]), usd_modules)
    return optical_world


def measure_book_alignment(rgb, depth, camera_world, target, sensor_config, item, focal_length_mm):
    depth = np.asarray(depth, dtype=float).squeeze()
    rgb = np.asarray(rgb)[:, :, :3].astype(np.uint8)
    if depth.shape != rgb.shape[:2]:
        raise ValueError(f"RGBD 尺寸不一致: rgb={rgb.shape}, depth={depth.shape}")
    height, width = depth.shape
    fx, fy, cx, cy = intrinsics_from_config(sensor_config, width, height, focal_length_mm)
    inverse = np.linalg.inv(camera_world)
    nominal_center = np.asarray(target["center_world"], dtype=float)
    center_camera = (inverse @ np.append(nominal_center, 1.0))[:3]
    uv = project_point(center_camera, fx, fy, cx, cy)
    z = float(center_camera[2])
    half_u = max(12, int(math.ceil(fx * 0.085 / z)))
    half_v = max(12, int(math.ceil(fy * item["height"] * 0.65 / z)))
    x0, x1 = max(0, int(uv[0] - half_u)), min(width, int(math.ceil(uv[0] + half_u)))
    y0, y1 = max(0, int(uv[1] - half_v)), min(height, int(math.ceil(uv[1] + half_v)))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("RGBD 对齐 ROI 在图像之外")
    roi = np.zeros_like(depth, dtype=bool)
    roi[y0:y1, x0:x1] = True
    near = np.isfinite(depth) & (depth > 0.02) & (np.abs(depth - z) <= 0.18)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    reference = np.uint8([[[channel * 255.0 for channel in COLOR_RGB[item["color"]]]]])
    target_hsv = cv2.cvtColor(reference, cv2.COLOR_RGB2HSV)[0, 0]
    if item["color"] == "white":
        color_mask = (hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 80)
    else:
        distance = np.abs(hsv[:, :, 0].astype(float) - float(target_hsv[0]))
        distance = np.minimum(distance, 180.0 - distance)
        color_mask = (distance <= 18) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 40)
    preferred = camera_world[:3, :3].T @ np.asarray(target["opening_normal"], dtype=float)
    expected = np.asarray(target["opening_normal"], dtype=float)
    row = np.asarray(target["row_direction"], dtype=float)
    nominal_center = np.asarray(target["center_world"], dtype=float)
    nominal_bottom = float(item["position"][2])

    def fit_candidates(region_mask, color_used):
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(region_mask.astype(np.uint8), connectivity=8)
        candidates = [label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= 30]
        candidates.sort(key=lambda value: float(np.linalg.norm(centroids[value] - uv)))
        results = []
        rejections = []
        if not candidates:
            rejections.append({"color_used": color_used, "reason": f"RGBD 候选区域不足: {int(region_mask.sum())} pixels"})
        for label in candidates:
            mask = labels == label
            points = depth_points(depth, mask, fx, fy, cx, cy)
            try:
                selected = plane_inliers(
                    points,
                    preferred_normal=preferred,
                    minimum_alignment=math.cos(math.radians(35.0)),
                )
            except ValueError as error:
                rejections.append({"label": int(label), "color_used": color_used, "reason": str(error)})
                continue
            inliers = points[selected]
            centered = inliers - inliers.mean(axis=0)
            _, _, vectors = np.linalg.svd(centered, full_matrices=False)
            normal_camera = vectors[-1]
            normal_world = camera_world[:3, :3] @ normal_camera
            normal_world[2] = 0.0
            normal_world /= max(np.linalg.norm(normal_world), 1e-12)
            if normal_world @ expected < 0.0:
                normal_world = -normal_world
            alignment = float(normal_world @ expected)
            if alignment < math.cos(math.radians(25.0)):
                rejections.append({"label": int(label), "normal_error_deg": math.degrees(math.acos(np.clip(alignment, -1.0, 1.0)))})
                continue
            world_points = inliers @ camera_world[:3, :3].T + camera_world[:3, 3]
            try:
                component, row_component = select_spine_row_component(
                    world_points, row, nominal_center, item["width"],
                )
            except ValueError as error:
                rejections.append({"label": int(label), "color_used": color_used, "reason": str(error)})
                continue
            selected_camera_points = points[selected][component]
            world_points = world_points[component]
            spine_center = world_points.mean(axis=0)
            component_mask = np.zeros_like(mask)
            pixel_x = np.rint(selected_camera_points[:, 0] / selected_camera_points[:, 2] * fx + cx).astype(int)
            pixel_y = np.rint(selected_camera_points[:, 1] / selected_camera_points[:, 2] * fy + cy).astype(int)
            valid_pixels = (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
            component_mask[pixel_y[valid_pixels], pixel_x[valid_pixels]] = True
            component_pixels = np.nonzero(component_mask)
            pixel_center = [
                float(component_pixels[1].mean()), float(component_pixels[0].mean()),
            ]
            if not nominal_bottom - 0.035 <= spine_center[2] <= nominal_bottom + item["height"] + 0.035:
                rejections.append({"label": int(label), "spine_z": float(spine_center[2]), "shelf_bottom": nominal_bottom})
                continue
            position = spine_center - normal_world * (item["depth"] / 2.0) - np.array([0.0, 0.0, item["height"] / 2.0])
            position[2] = nominal_bottom
            row_offset = float((position - nominal_center) @ row)
            expected_spine = nominal_center + expected * (item["depth"] / 2.0)
            normal_offset = float((spine_center - expected_spine) @ expected)
            if abs(row_offset) > BOOK_ROW_ASSOCIATION_TOLERANCE_M or abs(normal_offset) > 0.080:
                rejections.append({"label": int(label), "row_offset_m": row_offset, "normal_offset_m": normal_offset})
                continue
            plane_rms = float(np.sqrt(np.mean((centered @ normal_camera) ** 2)))
            results.append((abs(row_offset) + abs(normal_offset) + 0.1 * plane_rms, {
                "method": "rgbd_spatially_validated_color_plane" if color_used else "rgbd_spatially_validated_depth_plane",
                "position": position,
                "vertical_reference": "known_shelf_bottom_not_visible_point_centroid",
                "visible_spine_centroid_world": spine_center,
                "visible_spine_z_range_m": [float(world_points[:, 2].min()), float(world_points[:, 2].max())],
                "height_measurement_claimed": False,
                "yaw": math.atan2(normal_world[0], -normal_world[1]),
                "normal_world": normal_world,
                "spine_center_world": spine_center,
                "plane_normal_difference_deg": math.degrees(math.acos(np.clip(alignment, -1.0, 1.0))),
                "plane_rms_m": plane_rms,
                "row_offset_m": row_offset,
                "normal_offset_m": normal_offset,
                "point_count": len(world_points),
                "pixel_count": int(component_mask.sum()),
                "pixel_center": pixel_center,
                "row_component": row_component,
                "roi": [x0, y0, x1, y1],
                "camera_world": camera_world,
                "focal_length_mm": focal_length_mm,
                "nominal_center_used_for_roi_only": True,
                "color_used": color_used,
                "depth_fallback_used": not color_used,
                "spatial_prior_bounds_m": {"row": BOOK_ROW_ASSOCIATION_TOLERANCE_M, "normal": 0.080},
                "mask": component_mask,
            }))
        return results, rejections

    results, rejections = fit_candidates(roi & near & color_mask, True)
    if not results:
        depth_results, depth_rejections = fit_candidates(roi & near, False)
        results.extend(depth_results)
        rejections.extend(depth_rejections)
    if not results:
        raise ValueError(f"RGBD 未找到同时满足平面、层板和目标空间先验的书脊区域: {rejections}")
    return min(results, key=lambda result: result[0])[1]


def rgbd_alignment_visualization(rgb, depth, measurement, source_label):
    canvas = np.asarray(rgb)[:, :, :3].astype(np.uint8).copy()
    if measurement is not None:
        mask = measurement["mask"]
        overlay = canvas.copy()
        overlay[mask] = (40, 220, 80)
        canvas = cv2.addWeighted(canvas, 0.65, overlay, 0.35, 0.0)
        x0, y0, x1, y1 = measurement["roi"]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 150, 30), 1)
        u, v = np.rint(measurement["pixel_center"]).astype(int)
        cv2.drawMarker(canvas, (u, v), (255, 40, 40), cv2.MARKER_CROSS, 14, 1)
    depth = np.asarray(depth, dtype=float).squeeze()
    valid = np.isfinite(depth) & (depth > 0.02)
    depth_panel = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if np.any(valid):
        low, high = np.percentile(depth[valid], [2.0, 98.0])
        normalized = np.clip((depth - low) / max(high - low, 1e-6), 0.0, 1.0)
        normalized[~valid] = 0.0
        depth_panel = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_TURBO)
        depth_panel = cv2.cvtColor(depth_panel, cv2.COLOR_BGR2RGB)
    depth_panel = cv2.resize(depth_panel, (192, 108), interpolation=cv2.INTER_AREA)
    canvas[-116:-8, -200:-8] = depth_panel
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(canvas, source_label + " | UP LIDAR STANDBY", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if measurement is not None:
        cv2.putText(canvas, f"RGB-D points={measurement['point_count']}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def fuse_alignment_measurements(shelf, down):
    first = np.asarray(shelf["normal_world"], dtype=float)
    second = np.asarray(down["normal_world"], dtype=float)
    agreement = float(first @ second)
    if agreement < math.cos(math.radians(15.0)):
        raise ValueError(f"书架与 down RGB-D 书脊法向不一致: {math.degrees(math.acos(np.clip(agreement, -1.0, 1.0))):.3f} deg")
    normal = first + second
    normal[2] = 0.0
    normal /= max(np.linalg.norm(normal), 1e-12)
    position = 0.5 * (np.asarray(shelf["position"], dtype=float) + np.asarray(down["position"], dtype=float))
    return {
        "position": position,
        "yaw": math.atan2(normal[0], -normal[1]),
        "normal_world": normal,
        "position_difference_m": float(np.linalg.norm(np.asarray(shelf["position"]) - np.asarray(down["position"]))),
        "normal_difference_deg": math.degrees(math.acos(np.clip(agreement, -1.0, 1.0))),
    }
