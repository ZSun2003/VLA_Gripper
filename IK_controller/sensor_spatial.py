import math
import xml.etree.ElementTree as ET

import numpy as np

from IK_controller.Workspace_Scan import parse_origin
from IK_controller.lidar_measure import tangent_support
from IK_controller.rgbd_measure import BOOK_ROW_ASSOCIATION_TOLERANCE_M


def pose_error(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    rotation = np.asarray(expected[:3, :3]).T @ np.asarray(actual[:3, :3])
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    return {
        "position_error_m": float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])),
        "rotation_error_deg": math.degrees(math.acos(cosine)),
    }


def external_optical_pose(scene_urdf, rig, kind="rgb"):
    root = ET.parse(scene_urdf).getroot()
    mount = root.find(f"./joint[@name='rgbd_{rig}_mount_joint']/origin")
    optical = root.find(f"./joint[@name='rgbd_{rig}_{kind}_optical_joint']/origin")
    if mount is None or optical is None:
        raise ValueError(f"缺少 RGB-D 外参关节: {rig}")
    return parse_origin(mount) @ parse_origin(optical)


def external_frame_report(scene_urdf, rig, actual, kind="rgb"):
    expected = external_optical_pose(scene_urdf, rig, kind)
    return {
        "rig": rig,
        "kind": kind,
        "expected_world": expected,
        "actual_world": np.asarray(actual, dtype=float),
        **pose_error(actual, expected),
    }


def hand_frame_report(arm_urdf, gripper_world, down_optical, down_camera, up_world=None, down_optical_expected=None, active_optical_aim=False, up_optical_expected=None, up_active_aim=False):
    root = ET.parse(arm_urdf).getroot()
    gripper_world = np.asarray(gripper_world, dtype=float)
    fixed_down_expected = gripper_world @ parse_origin(root.find("./joint[@name='rgbd_down_mount_joint']/origin"))
    down_expected = fixed_down_expected if down_optical_expected is None else np.asarray(down_optical_expected, dtype=float)
    camera_expected = down_expected @ np.diag([1.0, -1.0, -1.0, 1.0])
    result = {
        "down_optical": {
            "expected_world": down_expected,
            "actual_world": np.asarray(down_optical, dtype=float),
            "forward_z": np.asarray(down_optical)[:3, 2],
            "fixed_mount_world": fixed_down_expected,
            "active_optical_aim": bool(active_optical_aim),
            "mechanical_gimbal_simulated": False,
            **pose_error(down_optical, down_expected),
        },
        "down_camera": {
            "expected_world": camera_expected,
            "actual_world": np.asarray(down_camera, dtype=float),
            **pose_error(down_camera, camera_expected),
        },
    }
    if up_world is not None:
        fixed_up_expected = gripper_world @ parse_origin(root.find("./joint[@name='lidar_up_mount_joint']/origin"))
        expected = fixed_up_expected if up_optical_expected is None else np.asarray(up_optical_expected, dtype=float)
        result["up"] = {
            "expected_world": expected,
            "actual_world": np.asarray(up_world, dtype=float),
            "forward_x": np.asarray(up_world)[:3, 0],
            "fixed_mount_world": fixed_up_expected,
            "active_optical_aim": bool(up_active_aim),
            "mechanical_gimbal_simulated": False,
            **pose_error(up_world, expected),
        }
    return result


def lidar_spine_plane(scans, target, item):
    normal = np.asarray(target["opening_normal"], dtype=float)
    row = np.asarray(target["row_direction"], dtype=float)
    center = np.asarray(target["center_world"], dtype=float)
    selected = []
    for points in scans.values():
        relative = points - center
        depth = relative @ normal
        tangent = relative @ row
        vertical = relative[:, 2]
        mask = (
            (np.abs(tangent) <= 0.065)
            & (np.abs(vertical) <= min(0.12, item["height"] * 0.42))
            & (np.abs(depth - item["depth"] / 2.0) <= 0.045)
        )
        points = points[mask]
        if len(points) < 80:
            raise ValueError(f"空间重建的书脊点不足: {len(points)}")
        depths = (points - center) @ normal
        plane_depth = float(np.median(depths))
        points = points[np.abs(depths - plane_depth) <= 0.003]
        selected.append(points)
    points = np.concatenate(selected)
    if len(points) < 80:
        raise ValueError(f"空间重建的书脊平面点不足: {len(points)}")
    roi_point_count = len(points)
    center_prior = np.asarray(target["center_world"], dtype=float)
    tangents = (points - center) @ row
    lower_edge, upper_edge = tangent_support(tangents)
    selected_book = (tangents >= lower_edge - 0.003) & (tangents <= upper_edge + 0.003)
    points = points[selected_book]
    depths = (points - center) @ normal
    plane_depth = float(np.median(depths))
    points = points[np.abs(depths - plane_depth) <= 0.003]
    if len(points) < 80:
        raise ValueError("空间重建的目标书脊连通平面点不足")
    center = center + normal * plane_depth + row * (0.5 * (lower_edge + upper_edge))
    center[2] = float(points[:, 2].mean())
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    normal = vectors[-1]
    normal[2] = 0.0
    normal /= max(np.linalg.norm(normal), 1e-12)
    if normal @ target["opening_normal"] < 0.0:
        normal = -normal
    return {
        "center_world": center,
        "normal_world": normal,
        "point_count": len(points),
        "roi_point_count_before_component_selection": roi_point_count,
        "tangent_support_m": [lower_edge, upper_edge],
        "row_center_source": "connected_tangent_support_midpoint_not_raw_centroid",
        "rms_m": float(np.sqrt(np.mean(((points - center) @ normal) ** 2))),
    }


def spatial_reconstruction_report(scans, target, item, lidar_measurement, privileged_geometry=False):
    lidar = lidar_spine_plane(scans, target, item)
    normal = np.asarray(target["opening_normal"], dtype=float)
    rgbd_spine = np.asarray(target["center_world"], dtype=float) + normal * (item["depth"] / 2.0)
    alignment = float(np.clip(lidar["normal_world"] @ normal, -1.0, 1.0))
    difference = lidar["center_world"] - rgbd_spine
    plane_offset = float(difference @ lidar["normal_world"])
    row_offset = float(difference @ np.asarray(target["row_direction"], dtype=float))
    vertical_sampling_offset = float(difference[2])
    position_error = math.hypot(plane_offset, row_offset)
    normal_error = math.degrees(math.acos(alignment))
    thickness_error = float(lidar_measurement["width_m"] - item["width"])
    prior_center = np.asarray(item["position"], dtype=float) + np.array([0.0, 0.0, item["height"] / 2.0])
    prior_row_error = float((np.asarray(target["center_world"], dtype=float) - prior_center) @ np.asarray(target["row_direction"], dtype=float))
    association_passed = abs(prior_row_error) <= BOOK_ROW_ASSOCIATION_TOLERANCE_M
    return {
        "rgbd_spine_world": rgbd_spine,
        "lidar_spine": lidar,
        "position_error_m": position_error,
        "position_error_definition": "absolute_plane_normal_offset_and_row_tangent_offset",
        "plane_normal_offset_m": plane_offset,
        "row_tangent_offset_m": row_offset,
        "vertical_sampling_offset_m_diagnostic_only": vertical_sampling_offset,
        "raw_centroid_distance_m_diagnostic_only": float(np.linalg.norm(difference)),
        "normal_error_deg": normal_error,
        "thickness_error_for_diagnostics_only_m": thickness_error,
        "position_tolerance_m": 0.020,
        "normal_tolerance_deg": 10.0,
        "thickness_tolerance_for_diagnostics_m": 0.005,
        "thickness_consistency_diagnostic_passed": abs(thickness_error) <= 0.005,
        "target_prior_row_error_m": prior_row_error,
        "target_prior_row_tolerance_m": BOOK_ROW_ASSOCIATION_TOLERANCE_M,
        "target_association_passed": association_passed,
        "prior_usage": "target_identity_validation_only_not_dynamic_pose_or_thickness_fallback",
        "passed": position_error <= 0.020 and normal_error <= 10.0 and association_passed,
        "truth_used_for_control": bool(privileged_geometry),
    }
