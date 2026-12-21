import math

import numpy as np

from IK_controller.Workspace_Scan import FINGER_CONTACT_Z_M
from IK_controller.book_instructions import target_instruction


BASE_HEIGHT_M = 1.03
SHELF_FRONT_OFFSET_M = 0.115
WORKSPACE_RADIUS_M = 0.375
WORKSPACE_NUMERICAL_TOLERANCE_M = 0.00001
PREGRASP_RADIUS_M = 0.350
PRESENT_HEIGHT_WORLD_M = 1.500
PRESENT_HEIGHT_TOLERANCE_M = 0.050
FINGER_SURFACE_GAP_M = 0.001
GRIP_PRELOAD_PER_SIDE_M = 0.0005
FINGER_CONTACT_OFFSET_M = 0.0552
FINGER_TIP_LEAD_M = 0.036 - FINGER_CONTACT_Z_M
FINGER_ENTRY_Z_M = -0.036
PARALLELISM_WEIGHT = 10.0
CENTER_POSITION_WEIGHT = 1.0
PARALLELISM_TOLERANCE_RAD = math.radians(0.5)
FINE_PARALLEL_SOLVE_RAD = math.radians(0.1)
TOLERANCE_PROFILES = {
    "bootstrap": {
        "post_grasp_rotation_deg": 30.0,
        "cartesian_position_m": 0.030,
        "cartesian_rotation_deg": 10.0,
        "joint_error_rad": 0.075,
        "relative_drift_m": 0.100,
        "present_height_m": 0.100,
    },
    "strict": {
        "post_grasp_rotation_deg": 0.5,
        "cartesian_position_m": 0.012,
        "cartesian_rotation_deg": 3.0,
        "joint_error_rad": 0.030,
        "relative_drift_m": 0.080,
        "present_height_m": 0.050,
    },
    "visual": {
        "post_grasp_rotation_deg": 15.0,
        "pregrasp_position_m": 0.015,
        "pregrasp_parallelism_deg": 1.5,
        "cartesian_position_m": 0.040,
        "cartesian_rotation_deg": 12.0,
        "joint_error_rad": 0.080,
        "relative_drift_m": 0.120,
        "present_height_m": 0.150,
        "present_center_m": 0.150,
        "final_book_tcp_m": 0.250,
        "final_gripper_alignment_deg": 15.0,
        "physical_lock_position_m": 0.050,
        "physical_lock_rotation_deg": 15.0,
        "nonparent_penetration_m": 0.005,
        "finger_position_m": 0.003,
        "actual_grasp_depth_m": 0.020,
        "contact_force_min_n": 0.050,
        "contact_force_max_n": 120.0,
        "external_penetration_m": 0.040,
        "environment_clearance_m": -0.040,
    },
}
USER_DIRECTION = np.array([1.0, 0.0, 0.0])
PRESENTATION_BOOK_CENTER_WORLD = np.array([0.600, 0.0, PRESENT_HEIGHT_WORLD_M])
PRESENT_BOOK_CENTER_TOLERANCE_M = 0.015


def presentation_tcp_base(tcp_to_book_origin, presentation_rotation, book_height_m):
    relative = np.asarray(tcp_to_book_origin, dtype=float)
    rotation = np.asarray(presentation_rotation, dtype=float)
    book_rotation = rotation @ relative[:3, :3]
    book_origin_world = PRESENTATION_BOOK_CENTER_WORLD - book_rotation @ np.array([
        0.0, 0.0, book_height_m / 2.0,
    ])
    tcp_world = book_origin_world - rotation @ relative[:3, 3]
    return tcp_world - np.array([0.0, 0.0, BASE_HEIGHT_M])


def axis_unit(vector):
    vector = np.asarray(vector, dtype=float)
    index = int(np.argmax(np.abs(vector)))
    result = np.zeros(3)
    result[index] = 1.0 if vector[index] >= 0.0 else -1.0
    return result


def axis_name(vector):
    index = int(np.argmax(np.abs(vector)))
    return f"{'+' if vector[index] >= 0.0 else '-'}{'XYZ'[index]}"


def rotation_for_approach(approach, tangent_hint=None):
    approach = axis_unit(approach)
    tangent = np.array([-approach[1], approach[0], 0.0])
    if np.linalg.norm(tangent) < 1e-9:
        tangent = np.asarray(tangent_hint, dtype=float)
    tangent /= np.linalg.norm(tangent)
    up = np.cross(approach, tangent)
    up /= np.linalg.norm(up)
    return np.column_stack((-up, tangent, approach))


def parallelism_error(rotation, target_rotation):
    normal = np.asarray(rotation)[:3, 1]
    target_normal = np.asarray(target_rotation)[:3, 1]
    cosine = abs(float(np.dot(normal, target_normal)))
    return math.acos(float(np.clip(cosine, 0.0, 1.0)))


def book_corners(pose, item):
    half = np.array([item["width"], item["depth"], item["height"]]) / 2.0
    center = np.array([0.0, 0.0, item["height"] / 2.0])
    corners = np.array([
        center + np.array([x * half[0], y * half[1], z * half[2]])
        for x in (-1.0, 1.0)
        for y in (-1.0, 1.0)
        for z in (-1.0, 1.0)
    ])
    return corners @ np.asarray(pose)[:3, :3].T + np.asarray(pose)[:3, 3]


def radial_bounds(points):
    radii = np.linalg.norm(np.asarray(points)[:, :2], axis=1)
    return float(radii.min()), float(radii.max())


def grasp_contact_phase(normal_forces, minimum_force, contact_observed):
    forces = np.asarray(normal_forces, dtype=float).reshape(2)
    if not np.isfinite(forces).all() or minimum_force <= 0.0:
        raise ValueError("接触力必须为有限值，最小有效接触力必须为正数")
    if forces.min() >= minimum_force:
        return "bilateral_contact"
    if forces.max() >= minimum_force:
        return "force_centering"
    if contact_observed:
        return "contact_lost"
    return "initial_closure"


def extract_extension_delta(position_error, position_tolerance, near_goal_frames, current_extension, maximum_extension=0.030):
    if not np.isfinite(position_error) or position_tolerance <= 0.0:
        raise ValueError("抽出误差和位置容差必须为有限值")
    if near_goal_frames < 0 or current_extension < 0.0 or maximum_extension <= 0.0:
        raise ValueError("离架等待帧数和抽出增量不能为负数")
    if position_error > position_tolerance or near_goal_frames < 20:
        return 0.0
    remaining = max(0.0, maximum_extension - current_extension)
    return min(0.005, remaining)


def force_action_priority(normal_forces, minimum_force, maximum_force, last_relief=None, last_centering=None):
    forces = np.asarray(normal_forces, dtype=float).reshape(2)
    if not np.isfinite(forces).all() or minimum_force <= 0.0 or maximum_force < minimum_force:
        raise ValueError("接触力和力阈值必须为有限值")
    if forces.min() >= minimum_force and forces.max() <= maximum_force:
        return "maintain"
    if forces.min() < minimum_force <= forces.max():
        if forces.max() > maximum_force:
            centering_is_latest = (
                last_centering and last_centering.get("execution_status") == "executed"
                and (
                    not last_relief
                    or last_centering.get("cycle", -1) > last_relief.get("cycle", -1)
                )
            )
            if centering_is_latest and max(last_centering["forces_after_n"]) >= max(last_centering["forces_n"]) - 1e-9:
                return "relief"
            relief_is_latest = (
                last_relief and last_relief.get("execution_status") == "executed"
                and (
                    not last_centering
                    or last_relief.get("cycle", -1) > last_centering.get("cycle", -1)
                )
            )
            if relief_is_latest and max(last_relief["forces_after_n"]) < max(last_relief["forces_n"]) - 1e-9:
                return "relief"
        return "center"
    if forces.max() > maximum_force:
        if np.ptp(forces) <= 1e-9:
            return "relief"
        if last_relief and last_relief.get("execution_status") == "executed":
            before = float(np.max(last_relief["forces_n"]))
            after = float(np.max(last_relief["forces_after_n"]))
            relief_is_latest = (
                not last_centering
                or last_relief.get("cycle", -1) > last_centering.get("cycle", -1)
            )
            if relief_is_latest and after >= before - 1e-9:
                return "center"
        return "relief"
    return "maintain"


def contact_centering_delta(row_direction, normal_forces, minimum_force, imbalance_tolerance_n=None):
    forces = np.asarray(normal_forces, dtype=float).reshape(2)
    if not np.isfinite(forces).all():
        raise ValueError("接触力必须为有限值")
    if forces.min() >= minimum_force and (
        imbalance_tolerance_n is None or np.ptp(forces) <= imbalance_tolerance_n
    ):
        return np.zeros(3)
    if forces.max() < minimum_force:
        raise ValueError("没有有效接触，不能从接触力确定横向补偿方向")
    direction = np.asarray(row_direction, dtype=float)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    sign = -1.0 if forces[0] > forces[1] else 1.0
    return sign * 0.0005 * direction


def book_episode_target(item, pregrasp_distance=0.40, insertion_depth=None, approach_tilt=0.0, finger_entry_z=FINGER_ENTRY_Z_M):
    if item["kind"] != "book" or not item.get("graspable", True):
        raise ValueError("专家抓取目标必须是可控范围内的书")
    if insertion_depth is None:
        insertion_depth = FINGER_CONTACT_Z_M - finger_entry_z
    actual_finger_entry_z = FINGER_CONTACT_Z_M - insertion_depth
    if not 0.0 < insertion_depth < item["depth"] / 2.0:
        raise ValueError("insertion_depth 必须位于书脊与深度中点之间")
    if not -0.036 <= actual_finger_entry_z <= FINGER_CONTACT_Z_M:
        raise ValueError("书脊必须到达 finger 局部 z=-0.036 m，厚底端不得进入书缝")
    if abs(approach_tilt) > 1e-12:
        raise ValueError("轴对齐抓取不允许 approach_tilt")
    yaw = float(item["yaw"])
    opening_normal = axis_unit(np.array([math.sin(yaw), -math.cos(yaw), 0.0]))
    row_direction = axis_unit(np.array([math.cos(yaw), math.sin(yaw), 0.0]))
    approach = -opening_normal
    contact_approach = approach.copy()
    center_world = np.asarray(item["position"], dtype=float) + np.array([0.0, 0.0, item["height"] / 2.0])
    center = center_world - np.array([0.0, 0.0, BASE_HEIGHT_M])
    contact = center + opening_normal * (item["depth"] / 2.0 - insertion_depth)
    rotation = rotation_for_approach(approach, row_direction)
    contact_rotation = rotation_for_approach(contact_approach, row_direction)
    presentation_rotation = rotation_for_approach(USER_DIRECTION, np.array([0.0, 1.0, 0.0]))
    contact_finger = item["width"] / 2.0 - FINGER_CONTACT_OFFSET_M
    close_finger = contact_finger - GRIP_PRELOAD_PER_SIDE_M
    preclose_finger = min(0.0, contact_finger + FINGER_SURFACE_GAP_M)
    pregrasp = contact - approach * pregrasp_distance
    lidar_spine_standoff = pregrasp_distance - insertion_depth + 0.1539 - 0.0806
    if lidar_spine_standoff < 0.42:
        raise ValueError(f"雷达测厚距离不足 0.42 m: {lidar_spine_standoff:.4f} m")
    pregrasp_workspace_repair_required = np.linalg.norm(pregrasp[:2]) > PREGRASP_RADIUS_M
    aim = contact - approach * (insertion_depth + FINGER_TIP_LEAD_M + 0.005)

    extraction_distance = item["depth"] / 2.0 + SHELF_FRONT_OFFSET_M + 0.030
    extract = contact + opening_normal * extraction_distance
    extracted_center = center_world + opening_normal * extraction_distance
    lower = extract.copy()
    lower[2] = PRESENT_HEIGHT_WORLD_M - BASE_HEIGHT_M
    contact_pose = np.eye(4)
    contact_pose[:3, :3] = contact_rotation
    contact_pose[:3, 3] = contact + np.array([0.0, 0.0, BASE_HEIGHT_M])
    book_pose = np.eye(4)
    book_pose[:3, :3] = np.array([
        [math.cos(yaw), -math.sin(yaw), 0.0],
        [math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    book_pose[:3, 3] = item["position"]
    nominal_grasp = np.linalg.inv(contact_pose) @ book_pose
    extend = presentation_tcp_base(nominal_grasp, presentation_rotation, item["height"])
    return {
        "target_id": item["name"],
        "title": item["title"],
        "book_id": item["book_id"],
        "instruction": target_instruction(item),
        "center_world": center_world,
        "center_base": center,
        "contact_base": contact,
        "raise_base": pregrasp,
        "pregrasp_base": pregrasp,
        "pregrasp_distance_m": pregrasp_distance,
        "pregrasp_workspace_repair_required": bool(pregrasp_workspace_repair_required),
        "pregrasp_lateral_offset_m": 0.0,
        "lidar_spine_standoff_m": lidar_spine_standoff,
        "aim_base": aim,
        "extract_base": extract,
        "retreat_base": extract,
        "lower_base": lower,
        "present_base": extract.copy(),
        "extend_base": extend,
        "presentation_book_center_world": PRESENTATION_BOOK_CENTER_WORLD.copy(),
        "presentation_workspace_release_stage": "extend_to_user",
        "rotation": rotation,
        "contact_rotation": contact_rotation,
        "presentation_rotation": presentation_rotation,
        "opening_normal": opening_normal,
        "opening_axis": axis_name(opening_normal),
        "row_direction": row_direction,
        "approach": approach,
        "approach_axis": axis_name(approach),
        "insertion_depth": insertion_depth,
        "finger_entry_z_m": actual_finger_entry_z,
        "finger_contact_z_m": FINGER_CONTACT_Z_M,
        "finger_root_insertion": insertion_depth - FINGER_TIP_LEAD_M,
        "extraction_distance": extraction_distance,
        "extracted_book_center_world": extracted_center,
        "close_finger_position": close_finger,
        "preclose_finger_position": preclose_finger,
        "finger_surface_gap_m": FINGER_SURFACE_GAP_M,
        "grip_preload_per_side_m": GRIP_PRELOAD_PER_SIDE_M,
        "workspace_diameter_m": 2.0 * WORKSPACE_RADIUS_M,
        "pregrasp_diameter_m": 2.0 * PREGRASP_RADIUS_M,
        "present_height_world_m": PRESENT_HEIGHT_WORLD_M,
        "present_height_tolerance_m": PRESENT_HEIGHT_TOLERANCE_M,
        "grasp_objective": {
            "parallelism_weight": PARALLELISM_WEIGHT,
            "center_position_weight": CENTER_POSITION_WEIGHT,
            "parallelism_tolerance_rad": PARALLELISM_TOLERANCE_RAD,
            "criterion": "minimize gripper-z/book-face normal angle before TCP center position error",
        },
        "book_physics": {
            "width_m": item["width"],
            "depth_m": item["depth"],
            "height_m": item["height"],
            "mass_kg": item["mass"],
        },
    }


def kinematic_grasp_ready(opening, thickness, tolerance):
    values = np.asarray([opening, thickness, tolerance], dtype=float)
    if not np.isfinite(values).all() or thickness <= 0.0 or tolerance <= 0.0 or opening < 0.0:
        raise ValueError("运动学夹持间距、书厚和间距容差必须为有限非负值")
    return abs(float(opening - thickness)) <= tolerance + 1e-12


def gripper_opening(finger_position):
    return 2.0 * (FINGER_CONTACT_OFFSET_M + float(finger_position))


def privileged_thickness(item):
    width = float(item["width"])
    return {
        "selected_width_m": width,
        "selected_source": "scene_manifest_omniscient",
        "manifest_width_m_for_post_test_error_only": width,
        "measurement_error_m_for_diagnostics_only": None,
        "truth_fallback_used": False,
        "privileged_scene_geometry_used": True,
        "validated": True,
        "lidar": None,
        "preclose_gap_per_side_m": FINGER_SURFACE_GAP_M,
        "target_opening_m": width + 2.0 * FINGER_SURFACE_GAP_M,
    }


def scene_physical_quantities(manifest):
    result = {}
    objects = manifest["objects"]
    for item in objects:
        x = item["dimensions"]["thickness"]
        y = item["dimensions"]["length"]
        z = item["height"]
        mass = item["mass"]
        row = sorted(
            [other for other in objects if other["bookshelf"] == item["bookshelf"] and other["shelf"] == item["shelf"]],
            key=lambda other: other["row_index"],
        )
        index = row.index(item)
        neighbors = []
        for neighbor_index in (index - 1, index + 1):
            if 0 <= neighbor_index < len(row):
                other = row[neighbor_index]
                center_delta = np.asarray(other["local_position"]) - np.asarray(item["local_position"])
                gap = abs(center_delta[0]) - (item["width"] + other["width"]) / 2.0
                neighbors.append({"id": other["name"], "gap_m": gap})
        result[item["name"]] = {
            "kind": item["kind"],
            "pose_world": {"position": item["position"], "yaw": item["yaw"]},
            "pose_local": item["local_position"],
            "dimensions_m": {"width": x, "depth": y, "height": z},
            "mass_kg": mass,
            "inertia_kg_m2": {
                "ixx": mass * (y * y + z * z) / 12.0,
                "iyy": mass * (x * x + z * z) / 12.0,
                "izz": mass * (x * x + y * y) / 12.0,
            },
            "bookshelf": item["bookshelf"],
            "shelf": item["shelf"],
            "row_index": item["row_index"],
            "row_count": item["row_count"],
            "neighbors": neighbors,
            "graspable": item["graspable"],
        }
    return result
