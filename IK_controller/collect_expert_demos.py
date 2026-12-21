from pathlib import Path
import argparse
import copy
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "IK_controller"))
sys.path.insert(0, str(PROJECT_ROOT))
from IK_controller.episode_geometry import (
    BASE_HEIGHT_M,
    CENTER_POSITION_WEIGHT,
    FINGER_CONTACT_OFFSET_M,
    FINE_PARALLEL_SOLVE_RAD,
    GRIP_PRELOAD_PER_SIDE_M,
    PARALLELISM_TOLERANCE_RAD,
    PARALLELISM_WEIGHT,
    PREGRASP_RADIUS_M,
    PRESENTATION_BOOK_CENTER_WORLD,
    PRESENT_BOOK_CENTER_TOLERANCE_M,
    PRESENT_HEIGHT_WORLD_M,
    SHELF_FRONT_OFFSET_M,
    TOLERANCE_PROFILES,
    USER_DIRECTION,
    WORKSPACE_RADIUS_M,
    WORKSPACE_NUMERICAL_TOLERANCE_M,
    book_corners,
    contact_centering_delta,
    book_episode_target,
    privileged_thickness,
    scene_physical_quantities,
    extract_extension_delta,
    force_action_priority,
    grasp_contact_phase,
    gripper_opening,
    kinematic_grasp_ready,
    parallelism_error,
    presentation_tcp_base,
    radial_bounds,
    rotation_for_approach,
    target_instruction,
)
from IK_controller.collision_model import CollisionModel, FINGER_PAD_THICKNESS_M, yaw_transform
from IK_controller.local_physical_arm import LocalPhysicalArm
from IK_controller.lidar_measure import active_lidar_calibration, aim_lidars, configure_book_spine_materials, create_lidars, lidar_visualization, measure_spatial_book, read_lidar, sync_lidar_poses, target_scan_subset
from IK_controller.Manual_Ctrl import ARM_JOINTS, EXPECTED_JOINTS, ARM_LINK_DENSITY_KG_M3, BASE_YAW_LIMIT_RAD, CartesianKinematics
from Gripper_models.Generate_Bookshelf_Scene import TITLE_CAMERA_BY_BOOKSHELF
from IK_controller.rgbd_measure import create_down_rgbd, fuse_alignment_measurements, intrinsics_from_config, measure_book_alignment, project_point, rgbd_alignment_visualization, sync_down_rgbd
from IK_controller.book_instructions import resolve_instruction_target
from IK_controller.reader_gate import Channel, Stopped, adjacent, shift_path
from IK_controller.extraction_planning import EXIT_MARGIN_M, ExtractionPlanner, rear_distances
from IK_controller.ik_recovery import (center_turn, curved_approach, edge_grasp, low_shelf_observation,
                            middle_shelf_observation, pending_approach, turn_waypoints)
from IK_controller.book_sampling import BookSampling
from IK_controller.sensor_spatial import external_frame_report, hand_frame_report, spatial_reconstruction_report
from IK_controller.motion_planning import base_yaw_path_metrics, continuous_ik, high_observation_grasp_seed, interpolate_joint_path, nearest_arm_branch as nearest_path_branch, plan_cartesian_path, plan_joint_rrt_path, plan_joint_space_recovery, rank_paths, solve_ik_with_global_fallback
from IK_controller.policy.contract import observation as policy_observation
from Gripper_models.Run_HPC_Sensors import look_at_usd, quaternion_from_rotation, usd_world
from IK_controller.ideal_arm import set_ideal_world_pose


PHYSICS_DT = 1.0 / 60.0
JOINT_SETTLE_MAX_FRAMES = 300
JOINT_ROTATION_STEP_RAD = math.radians(0.25)
LIFT_TRANSLATION_STEP_M = 0.001
CARTESIAN_ROTATION_STEP_RAD = math.radians(0.25)
EXTRACT_LIFT_M = 0.005
MIN_RAISE_BASE_Z_M = 0.55
PRIMARY_PAD_ANGLES = (0.0, -math.pi / 4.0, math.pi / 4.0, -math.radians(75.0), math.radians(75.0))
EXTENDED_PAD_ANGLES = (-math.pi / 6.0, math.pi / 6.0, -math.pi / 3.0, math.pi / 3.0)
MAX_STAGE_YAW_TRAVEL_RAD = math.radians(175.0)
SCAN_YAW_OFFSET_RAD = math.radians(45.0)
ARM_SCAN_PROFILE = "shared_two_view_scene_centered_v3"
LIDAR_OBSERVATION_LATERAL_OFFSETS_M = (0.04, 0.08)
LIDAR_OBSERVATION_LIFT_OFFSETS_M = (0.05, 0.10, 0.16, 0.22)
LOW_SHELF_AIM_Z_MAX_M = 0.35
HIGH_CLEARANCE_WAYPOINT_LIFTS_M = (0.12, 0.16)


def lidar_observation_offsets(lateral_sign):
    lateral_sign = float(lateral_sign)
    return [(0.0, 0.0, 0.0)] + [
        (0.0, 0.0, lift) for lift in LIDAR_OBSERVATION_LIFT_OFFSETS_M
    ] + [
        (0.0, side * lateral_sign * lateral, lift)
        for lift in LIDAR_OBSERVATION_LIFT_OFFSETS_M[1:]
        for side in (1.0, -1.0)
        for lateral in LIDAR_OBSERVATION_LATERAL_OFFSETS_M
    ]


SCENE_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "vla_gripper_bookshelf_scene.urdf"
MANIFEST_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json"
SENSOR_CONFIG_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "sensor_config.json"
ACTION_JOINTS = ARM_JOINTS + ["finger_left_joint"]
STAGES = [
    "raise",
    "align",
    "preclose",
    "move_to_aim",
    "confirm_hold",
    "insert",
    "close",
    "lock_relative_pose",
    "extract",
    "prepare_presentation",
    "rotate_to_user",
    "lower_to_1500",
    "extend_to_user",
]
SELF_COLLISION_TOLERANCE_M = -0.030
NONPARENT_PENETRATION_TOLERANCE_M = 0.001
EXTERNAL_PENETRATION_TOLERANCE_M = 0.001
FINGER_CLOSE_POSITION_TOLERANCE_M = 0.001
INSERTION_DEPTH_TOLERANCE_M = 0.001
ENVIRONMENT_COLLISION_TOLERANCE_M = -0.003
POST_EXTRACT_SHELF_CLEARANCE_MIN_M = 0.0
POST_EXTRACT_PENETRATION_TOLERANCE_M = 0.001
PHYSICAL_LOCK_POSITION_TOLERANCE_M = 0.015
PHYSICAL_LOCK_ROTATION_TOLERANCE_RAD = math.radians(5.0)
FORCE_SOURCE = "physx_contact_impulse_all_components"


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


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def threshold_report(args, tolerances, target):
    return {
        "profile": {
            "selected": args.tolerance_profile,
            "values": tolerances,
            "strict_reference": TOLERANCE_PROFILES["strict"],
        },
        "acceptance": {
            "pregrasp_parallelism_deg": tolerances.get("pregrasp_parallelism_deg", math.degrees(PARALLELISM_TOLERANCE_RAD)),
            "pregrasp_position_m": tolerances.get("pregrasp_position_m", 0.003),
            "contact_phase_parallelism_deg": tolerances["post_grasp_rotation_deg"] if args.tolerance_profile == "visual" else math.degrees(PARALLELISM_TOLERANCE_RAD),
            "post_grasp_rotation_deg": tolerances["post_grasp_rotation_deg"],
            "post_grasp_immediate_abort_deg": max(2.0, 2.0 * tolerances["post_grasp_rotation_deg"]),
            "post_grasp_violation_streak_checks": 6,
            "post_grasp_check_interval_physics_frames": 5,
            "cartesian_position_m": tolerances["cartesian_position_m"],
            "cartesian_rotation_deg": tolerances["cartesian_rotation_deg"],
            "joint_error_rad": tolerances["joint_error_rad"],
            "joint_settle_error_rad": 0.010,
            "joint_settle_max_frames": JOINT_SETTLE_MAX_FRAMES,
            "relative_drift_m": tolerances["relative_drift_m"],
            "present_height_world_m": PRESENT_HEIGHT_WORLD_M,
            "present_height_tolerance_m": tolerances["present_height_m"],
            "preclose_opening_error_m": max(0.002, 2.0 * tolerances.get("finger_position_m", FINGER_CLOSE_POSITION_TOLERANCE_M)),
            "finger_position_tolerance_m": tolerances.get("finger_position_m", FINGER_CLOSE_POSITION_TOLERANCE_M),
            "final_book_tcp_distance_max_m": tolerances.get("final_book_tcp_m", 0.20),
            "final_gripper_alignment_error_max_deg": tolerances.get("final_gripper_alignment_deg", 5.0),
            "physical_lock_position_max_m": tolerances.get("physical_lock_position_m", PHYSICAL_LOCK_POSITION_TOLERANCE_M),
            "physical_lock_rotation_max_deg": tolerances.get("physical_lock_rotation_deg", math.degrees(PHYSICAL_LOCK_ROTATION_TOLERANCE_RAD)),
            "post_extract_book_shelf_clearance_min_m": POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
            "post_extract_arm_shelf_clearance_min_m": POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
            "post_extract_geometry_penetration_tolerance_m": POST_EXTRACT_PENETRATION_TOLERANCE_M,
        },
        "workspace_and_collision": {
            "pregrasp_radius_m": PREGRASP_RADIUS_M,
            "workspace_radius_m": WORKSPACE_RADIUS_M,
            "arm_radius_margin_m": 0.002,
            "book_radius_margin_m": 0.005,
            "workspace_numerical_tolerance_m": WORKSPACE_NUMERICAL_TOLERANCE_M,
            "extract_completion_radius_m": "arm_only",
            "book_workspace_radius_enforced": False,
            "final_max_radius_margin_m": 0.005,
            "extract_planning_extra_margin_m": 0.030,
            "extraction_mode": args.extraction_mode,
            "extract_lift_m": EXTRACT_LIFT_M if args.extraction_mode == "legacy" else None,
            "required_exit_margin_m": EXIT_MARGIN_M if args.extraction_mode == "free" else 0.0,
            "extract_stops_on_rearmost_corner_clearance": False,
            "extract_completion_requires_shelf_exit_and_arm_cylinder": True,
            "workspace_entry_stage": "extract completes after shelf exit and arm-cylinder entry; only arm radius is constrained",
            "intermediate_raise_min_base_z_m": MIN_RAISE_BASE_Z_M,
            "workspace_diameter_m": 2.0 * WORKSPACE_RADIUS_M,
            "post_extract_workspace_enforced_until": "lower_to_1500; arm only",
            "extend_to_user_workspace_enforced": False,
            "presentation_book_center_world_m": PRESENTATION_BOOK_CENTER_WORLD,
            "presentation_book_center_tolerance_m": tolerances.get("present_center_m", PRESENT_BOOK_CENTER_TOLERANCE_M),
            "rear_beyond_shelf_front_min_m": 0.0,
            "post_exit_hold_frames": 2,
            "self_collision_clearance_min_m": SELF_COLLISION_TOLERANCE_M,
            "environment_collision_clearance_min_m": tolerances.get("environment_clearance_m", ENVIRONMENT_COLLISION_TOLERANCE_M),
            "arm_and_neighbor_collisions": "unchanged",
            "shelf_exit_detection": "rearmost book corner clears shelf front and no PhysX shelf contact",
            "runtime_collision_filtering": False,
        },
        "grasp_geometry": {
            "finger_entry_z_m": target["finger_entry_z_m"],
            "tcp_insertion_depth_m": target["insertion_depth"],
            "preclose_gap_per_side_m": target["finger_surface_gap_m"],
            "preload_per_side_m": target["grip_preload_per_side_m"],
            "finger_pad_collision_thickness_m": FINGER_PAD_THICKNESS_M,
            "finger_joint_lower_limit_m": -0.050,
            "finger_contact_plane_y_m": 0.0,
            "finger_joint_origin_lateral_offset_m": FINGER_CONTACT_OFFSET_M,
            "grasp_spine_z_m": -0.036,
            "actual_grasp_depth_tolerance_m": tolerances.get("actual_grasp_depth_m", INSERTION_DEPTH_TOLERANCE_M),
            "finger_pad_plane": "XZ",
            "finger_pad_x_range_m": [-0.03922, 0.03922],
            "finger_pad_z_range_m": [-0.055, 0.055],
            "finger_pad_y_range_m": [0.0, FINGER_PAD_THICKNESS_M],
            "pad_plane_parallel_to_book_face": True,
            "pad_rotation": "free_about_contact_normal_y_in_plane",
            "nonparent_penetration_tolerance_m": tolerances.get("nonparent_penetration_m", NONPARENT_PENETRATION_TOLERANCE_M),
            "self_collision_filter_scope": "parent_child_only",
        },
        "physical_model": {
            "arm_links_kinematic": True,
            "book_links_kinematic": bool(args.kinematic),
            "arm_dynamics_simulated": False,
            "arm_gravity_compensated": False,
            "finger_links_kinematic": bool(args.kinematic),
            "finger_dynamics_simulated": not args.kinematic,
            "arm_link_density_kg_m3": ARM_LINK_DENSITY_KG_M3,
            "arm_mass_inertia_source": "dynamic_fingers_only_collision_geometry_density_estimate",
            "arm_mass_inertia_calibrated": False,
            "arm_inertial_parameters_from_cad": False,
            "book_dynamics_simulated": not args.kinematic,
            "gravity_m_s2": 9.81,
            "collision_import_type": "Convex Decomposition",
            "book_lock": "kinematic_transform_lock" if args.kinematic else "physx_fixed_joint",
            "book_pose_override": bool(args.kinematic),
            "lock_position_tolerance_m": tolerances.get("physical_lock_position_m", PHYSICAL_LOCK_POSITION_TOLERANCE_M),
            "lock_rotation_tolerance_deg": tolerances.get("physical_lock_rotation_deg", math.degrees(PHYSICAL_LOCK_ROTATION_TOLERANCE_RAD)),
            "force_simulated": not args.kinematic,
            "force_source_policy": "disabled_kinematic" if args.kinematic else FORCE_SOURCE,
            "kinematic_thickness_tolerance_m": args.kinematic_thickness_tolerance if args.kinematic else None,
        },
        "solver_and_measurement": {
            "ik_position_move_insert_m": 0.003,
            "ik_position_close_and_raise_m": 0.005,
            "ik_post_grasp_position_m": tolerances["cartesian_position_m"],
            "ik_orientation_fine_deg": math.degrees(FINE_PARALLEL_SOLVE_RAD),
            "ik_orientation_coarse_deg": 2.0,
            "ik_post_grasp_orientation_deg": min(5.0, tolerances["cartesian_rotation_deg"]),
            "cartesian_rotation_step_max_deg": math.degrees(CARTESIAN_ROTATION_STEP_RAD),
            "joint_rotation_step_max_deg": math.degrees(JOINT_ROTATION_STEP_RAD),
            "lift_translation_step_max_m": LIFT_TRANSLATION_STEP_M,
            "cartesian_step_m_per_frame": args.cartesian_step,
            "extract_step_m_per_frame": args.cartesian_step,
            "lidar_measurement_grasp_depth_tolerance_m": 0.005,
            "pregrasp_distance_m": target["pregrasp_distance_m"],
            "measurement_spine_standoff_m": target["lidar_spine_standoff_m"],
            "observed_effective_near_range_m": 0.4,
            "up_lidar_active_optical_aim": True,
            "up_lidar_mechanical_gimbal_simulated": False,
            "grasp_contact_force_range_n": None if args.kinematic else [tolerances.get("contact_force_min_n", 5.0), tolerances.get("contact_force_max_n", 60.0)],
            "close_force_relief_per_side_m": 0.0005 if args.tolerance_profile == "visual" else 0.0,
            "close_force_relief_limit": "preclose_finger_position; single_side_extra_opening_up_to_0.005m_then_reclose",
            "contact_centering_per_step_m": 0.0005 if args.tolerance_profile == "visual" else 0.0,
            "contact_centering_max_offset_m": 0.005 if args.tolerance_profile == "visual" else 0.0,
            "omniscient_mode": bool(args.omniscient),
            "confirm_hold_seconds": args.confirm_hold_seconds,
        },
    }


def task_success_checks(state, tolerances):
    return {
        "control_completed_without_error": state["control_error"] is None,
        "final_state_is_measured": state["final_state_error"] is None,
        "feasibility_enforced": not state["execute_infeasible"],
        "all_stages_completed": state["completed_stages"] == STAGES,
        "post_extract_checkpoint_exists": state["extracted_checkpoint"] is not None,
        "final_center_within_visual_tolerance": state["final_center_error_m"] <= tolerances.get(
            "present_center_m", PRESENT_BOOK_CENTER_TOLERANCE_M,
        ),
        "final_height_within_visual_tolerance": abs(state["final_center_height_m"] - PRESENT_HEIGHT_WORLD_M) <= tolerances["present_height_m"],
        "book_remains_held": state["book_tcp_distance_m"] <= tolerances.get("final_book_tcp_m", 0.20),
        "gripper_orientation_visually_valid": state["gripper_alignment_error_deg"] <= tolerances.get("final_gripper_alignment_deg", 5.0),
        "self_collision_within_profile": state["actual_self_clearance_m"] >= SELF_COLLISION_TOLERANCE_M,
        "environment_collision_within_profile": state["actual_environment_clearance_m"] >= tolerances.get(
            "environment_clearance_m", ENVIRONMENT_COLLISION_TOLERANCE_M,
        ),
        "nonparent_penetration_within_profile": state["nonparent_penetration_m"] >= -tolerances.get(
            "nonparent_penetration_m", NONPARENT_PENETRATION_TOLERANCE_M,
        ),
        "external_penetration_within_profile": state["external_penetration_m"] >= -tolerances.get(
            "external_penetration_m", EXTERNAL_PENETRATION_TOLERANCE_M,
        ),
        "book_and_arm_clear_after_shelf_exit": state["post_extract_clearance_passed"],
        "physical_lock_within_profile": state["physical_lock_passed"],
        "grasp_geometry_valid": state.get("grasp_geometry_valid", True),
        "thickness_measurement_valid": state["thickness_validated"] is True,
    }


def unique_named_prim(stage, name, required_api=None):
    matches = [
        prim
        for prim in stage.Traverse()
        if prim.GetName() == name and (required_api is None or prim.HasAPI(required_api))
    ]
    if len(matches) != 1:
        raise RuntimeError(f"{name}: 预期一个 prim，实际 {len(matches)}")
    return matches[0]


def rotation_exp(rotation_vector):
    rotation_vector = np.asarray(rotation_vector, dtype=float)
    angle = np.linalg.norm(rotation_vector)
    if angle < 1e-10:
        return np.eye(3)
    axis = rotation_vector / angle
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def nearest_arm_branch(kinematics, start, goal):
    return nearest_path_branch(kinematics, start, goal)


def refine_collision_free_pose(kinematics, collision, initial, position, rotation, clearance_margin=0.0, environment_clearance_margin=None, position_tolerance=0.003, parallelism_tolerance=PARALLELISM_TOLERANCE_RAD, joint_bounds=None, deadline=None, target_id=None, finger_position=0.0):
    from scipy.optimize import minimize

    if environment_clearance_margin is None:
        environment_clearance_margin = clearance_margin
    initial = np.asarray(initial, dtype=float)
    position = np.asarray(position, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    lower, upper = (kinematics.lower, kinematics.upper) if joint_bounds is None else joint_bounds
    cache = {}

    def safe_constraint_values(values):
        return np.where(np.isneginf(values), -1.0, np.where(np.isfinite(values), values, 0.0))

    def clearances(q):
        key = np.asarray(q, dtype=float).tobytes()
        if key not in cache:
            measured = collision.clearance_components(np.append(q, finger_position), target_id)
            cache[key] = {
                "measured": measured,
                "constraints": safe_constraint_values(measured),
            }
        return cache[key]["constraints"]

    def residual(q):
        pose = kinematics.pose(q)
        return np.concatenate((
            10.0 * (pose[:3, 3] - position),
            kinematics.orientation_weight * kinematics.rotation_log(pose[:3, :3] @ rotation.T),
        ))

    def objective(q):
        error = residual(q)
        return float(error @ error + 0.0001 * np.sum((q - initial) ** 2))

    def objective_jacobian(q):
        error = residual(q)
        raw = kinematics.jacobian(q, rotation)
        raw[:3] *= 10.0
        return 2.0 * (raw.T @ error) + 0.0002 * (q - initial)

    def constraint_jacobian(q, index):
        perturbations = np.concatenate((np.eye(len(q)), -np.eye(len(q))), axis=0) * 1e-5
        actions = np.zeros((2 * len(q), len(q) + 1))
        actions[:, :len(q)] = np.clip(q[None, :] + perturbations, lower, upper)
        actions[:, -1] = finger_position
        measured = collision.clearance_components(actions, target_id)[index]
        values = safe_constraint_values(measured)
        plus = actions[:len(q), :len(q)]
        minus = actions[len(q):, :len(q)]
        delta = plus - minus
        derivative = np.diag(np.divide(
            values[:len(q)] - values[len(q):], delta,
            out=np.zeros_like(delta), where=np.abs(delta) > 1e-12,
        ))
        return derivative[None, :]

    def accept_at_waypoint(q):
        if deadline is not None and time.monotonic() >= deadline:
            raise StopIteration
        pose = kinematics.pose(q)
        position_error = np.linalg.norm(pose[:3, 3] - position)
        plane_error = parallelism_error(pose[:3, :3], rotation)
        measured = clearances(q)
        if (
            position_error <= position_tolerance
            and plane_error <= parallelism_tolerance
            and measured[0] >= clearance_margin
            and measured[1] >= environment_clearance_margin
        ):
            raise StopIteration

    result = minimize(
        objective,
        initial,
        jac=objective_jacobian,
        method="SLSQP",
        bounds=list(zip(lower, upper)),
        constraints=[
            {
                "type": "ineq", "fun": lambda q: clearances(q)[0] - clearance_margin,
                "jac": lambda q: constraint_jacobian(q, 0),
            },
            {
                "type": "ineq", "fun": lambda q: clearances(q)[1] - environment_clearance_margin,
                "jac": lambda q: constraint_jacobian(q, 1),
            },
        ],
        callback=accept_at_waypoint,
        options={"maxiter": 40, "ftol": 1e-12, "disp": False},
    )
    candidate = nearest_arm_branch(kinematics, initial, result.x)
    pose = kinematics.pose(candidate)
    position_error = float(np.linalg.norm(pose[:3, 3] - position))
    orientation_error = float(np.linalg.norm(kinematics.rotation_log(pose[:3, :3] @ rotation.T)))
    plane_error = parallelism_error(pose[:3, :3], rotation)
    measured_self, measured_environment = collision.clearance_components(np.append(candidate, finger_position), target_id)
    self_clearance, environment_clearance = clearances(candidate)
    metrics = {
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "iterations": int(result.nit),
        "optimizer_timed_out": bool(deadline is not None and time.monotonic() >= deadline),
        "position_error_m": position_error,
        "orientation_error_deg": math.degrees(orientation_error),
        "parallelism_error_deg": math.degrees(plane_error),
        "position_tolerance_m": position_tolerance,
        "parallelism_tolerance_deg": math.degrees(parallelism_tolerance),
        "self_clearance_m": float(measured_self),
        "environment_clearance_m": float(measured_environment),
        "clearance_margin_m": clearance_margin,
        "environment_clearance_margin_m": environment_clearance_margin,
        "optimizer_noncollision_safe_value_m": 0.0,
        "optimizer_safe_value_is_not_a_distance": True,
        "acceptance_orientation": "finger_contact_plane_normal; in_plane_rotation_allowed",
    }
    if (
        not np.isfinite(candidate).all()
        or position_error > position_tolerance
        or plane_error > parallelism_tolerance
        or self_clearance < clearance_margin
        or environment_clearance < environment_clearance_margin
    ):
        raise ValueError(f"碰撞约束 IK 未收敛: {metrics}")
    return candidate, metrics


def next_episode_index(output):
    indices = [
        int(path.name.split("_")[-1])
        for path in output.glob("episode_*")
        if path.is_dir() and path.name.split("_")[-1].isdigit()
    ]
    return max(indices, default=-1) + 1


def main():
    parser = argparse.ArgumentParser(description="Isaac Sim 上游 FK 动画、finger/书本局部动力学、RGB-D 对齐、up 高精度激光雷达与完整力向量采集")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--target", help="指定 object_id；省略则随机抽取")
    parser.add_argument("--targets", nargs="*", help="按顺序循环执行多个 object_id")
    parser.add_argument("--probe-decorations", action="store_true", help="明确指定临时装饰书复测，成功后恢复采样")
    parser.add_argument("--batch-managed-sampling", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--randomize-scene", action="store_true", help="先按 --seed 重新生成书本尺寸、颜色和排布")
    parser.add_argument("--scene-urdf", type=Path, help="独立场景 URDF；默认使用 Gripper_models/Environment_models 中的验证场景")
    parser.add_argument("--scene-manifest", type=Path, help="独立场景 JSON 清单；默认使用 Gripper_models/Environment_models 中的验证清单")
    parser.add_argument("--instruction", help="书名、书目编号、目标 ID 或完整书名指令；与 --target/--targets 互斥")
    parser.add_argument("--omniscient", action=argparse.BooleanOptionalAction, default=True, help="默认使用场景清单中的全部初始书本几何；相机仅确认书名目标，雷达辅助对齐；--no-omniscient 可关闭")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "expert_demos")
    parser.add_argument("--status-file", type=Path, help="可选：向 ROS2 任务桥写入逐阶段状态")
    parser.add_argument("--diffusion-checkpoint", type=Path)
    parser.add_argument("--residual-checkpoint", type=Path)
    parser.add_argument("--residual-normalization", type=Path)
    parser.add_argument("--policy-python", type=Path, default=Path(__file__).resolve().parent / ".venv-policy" / "bin" / "python")
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument("--policy-stage", choices=STAGES, help="回退仅用于纯 IK 失败的阶段，其他阶段仍使用 IK")
    parser.add_argument("--policy-inference-steps", type=int, default=8)
    parser.add_argument("--policy-replan-frames", type=int, default=4, help="Diffusion 每隔多少个物理帧重新推理；完整路径仍按 --replan-execute 滚动执行")
    parser.add_argument("--steps-per-stage", type=int, default=45)
    parser.add_argument("--controller", choices=("cartesian",), default="cartesian")
    parser.add_argument("--tolerance-profile", choices=tuple(TOLERANCE_PROFILES), default="strict")
    parser.add_argument("--kinematic", action="store_true", help="禁用刚体动力学，使用夹持间距验收和运动学锁定")
    parser.add_argument("--extraction-mode", choices=("free", "legacy"), default="free",
                        help="free 搜索三维离架路径，legacy 保留原有抽出方式")
    parser.add_argument("--prefer-direct-extension", action="store_true",
                        help="递书先验证完整的居中与前伸 IK 直连路径，无解时再搜索绕行")
    parser.add_argument("--ik-recovery", action="store_true", help="启用边缘书姿态搜索和同步收拢转向 IK")
    parser.add_argument("--separate-turn", action="store_true", help="保留插入预检，改用独立的收拢与转向路径")
    parser.add_argument("--kinematic-thickness-tolerance", type=float, default=0.003, help="运动学抓取间距与雷达测厚的最大绝对误差，米")
    parser.add_argument("--environment-map", type=Path, help="场景共享的静态预扫 scan.json，仅用于先验与相机选择")
    parser.add_argument("--arm-environment-scan", action="store_true", help="对准前用有限偏航视角补充扫描，支持场景共享缓存")
    parser.add_argument("--arm-scan-report", type=Path, help="跨书本共享的机械臂补扫报告；并发进程使用文件锁")
    parser.add_argument("--cartesian-step", type=float, default=0.001, help="笛卡尔位置步长，米/仿真帧")
    parser.add_argument("--record-every", type=int, default=7)
    parser.add_argument("--replan-horizon", type=int, default=0, help="已弃用；必须为 0，每次规划完整剩余路径")
    parser.add_argument("--replan-execute", type=int, default=10, help="每次重规划前执行的物理帧数")
    parser.add_argument("--replan-max-cycles", type=int, default=120, help="单个笛卡尔阶段的最大滚动规划周期数")
    parser.add_argument("--align-planning-timeout", type=float, default=120.0, help="单次对齐候选搜索的墙钟时间上限，秒")
    parser.add_argument("--finger-entry-z", type=float, default=-0.036, help="书脊前缘相对 finger 原点的局部 z 坐标，米")
    parser.add_argument("--insertion-depth", type=float, help="兼容旧命令：直接覆盖 TCP 插入深度，米")
    parser.add_argument("--confirm-hold-seconds", type=float, default=1.0)
    parser.add_argument("--dialogue-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--no-images", action="store_true", help="不保存图像和点云文件；仍记录雷达有效状态、点数和测量值")
    parser.add_argument("--debug-views", action="store_true", help="额外保存正面、侧面和斜向近景；仅供诊断，不参与控制")
    parser.add_argument("--execute-infeasible", action="store_true", help="记录碰撞失败过程，不用于训练")
    parser.add_argument("--frames", type=int, default=0, help="保留兼容；不使用")
    args = parser.parse_args()
    dialogue = None
    if args.dialogue_fd is not None:
        if (not args.kinematic or not args.omniscient or args.episodes != 1 or not args.target
                or args.targets or args.execute_infeasible or args.probe_decorations or args.batch_managed_sampling
                or args.randomize_scene or (args.diffusion_checkpoint and not args.policy_stage)):
            parser.error("交互取书仅支持已知场景的单次运动学任务和分阶段回退")
        dialogue = Channel.inherited(args.dialogue_fd)
    if args.kinematic_thickness_tolerance <= 0.0:
        parser.error("运动学抓取间距容差必须为正数")
    if args.episodes <= 0 or args.steps_per_stage <= 1 or args.record_every <= 0 or args.cartesian_step <= 0.0:
        parser.error("episodes、steps-per-stage、record-every、cartesian-step 必须为正数")
    if args.confirm_hold_seconds < 0.0 or args.align_planning_timeout <= 0.0:
        parser.error("confirm-hold-seconds 不能为负数，align-planning-timeout 必须为正数")
    if args.debug_views and args.no_images:
        parser.error("--debug-views 不能与 --no-images 同时使用")
    if args.arm_environment_scan and args.no_images:
        parser.error("--arm-environment-scan 需要保存 RGB-D 和雷达点云，不能与 --no-images 同时使用")
    if args.arm_scan_report and not args.arm_environment_scan:
        parser.error("--arm-scan-report 需要同时启用 --arm-environment-scan")
    policy_paths = (args.diffusion_checkpoint, args.residual_checkpoint, args.residual_normalization)
    if any(path is not None for path in policy_paths) and not all(path is not None for path in policy_paths):
        parser.error("Diffusion、TQC 残差和归一化检查点必须同时提供")
    if args.policy_inference_steps <= 0 or args.policy_replan_frames <= 0:
        parser.error("policy-inference-steps 和 policy-replan-frames 必须为正数")
    if args.replan_horizon != 0 or args.replan_execute != 10 or args.replan_max_cycles <= 0:
        parser.error("每次必须规划完整剩余路径，并固定每 10 个物理帧重新规划；replan-max-cycles 必须为正整数")
    if args.execute_infeasible and (args.episodes != 1 or not args.target):
        parser.error("--execute-infeasible 仅允许单个 --target 的仿真失败演示")
    if args.randomize_scene and (args.scene_urdf or args.scene_manifest):
        parser.error("--randomize-scene 不能覆盖显式指定的独立场景")
    scene_path = (args.scene_urdf or SCENE_PATH).resolve()
    manifest_path = (args.scene_manifest or MANIFEST_PATH).resolve()
    for path in (scene_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"场景文件不存在: {path}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.arm_scan_report:
        args.arm_scan_report = args.arm_scan_report.resolve()
    if args.randomize_scene:
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "Gripper_models/Generate_Bookshelf_Scene.py"), "--seed", str(args.seed)],
            cwd=PROJECT_ROOT,
            check=True,
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scene_map = None
    if args.environment_map is not None:
        args.environment_map = args.environment_map.resolve()
        scene_map = json.loads(args.environment_map.read_text(encoding="utf-8"))
        if scene_map.get("arm_loaded") is not False:
            raise ValueError("静态预扫报告没有证明扫描时未加载机械臂")
        if scene_map.get("manifest_sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
            raise ValueError("预扫地图与当前场景清单不匹配")
    objects = manifest["objects"]
    books = [item for item in objects if item["kind"] == "book" and item.get("graspable", True)]
    object_by_name = {item["name"]: item for item in objects}
    if args.instruction and (args.target or args.targets):
        parser.error("--instruction 不能与 --target/--targets 同时使用")
    requested_targets = set(args.targets or [])
    if args.instruction:
        try:
            requested_targets.add(resolve_instruction_target(args.instruction, objects))
        except ValueError as error:
            parser.error(str(error))
    if args.target:
        requested_targets.add(args.target)
    unknown_targets = requested_targets - set(object_by_name)
    if unknown_targets:
        parser.error(f"未知目标: {sorted(unknown_targets)}")
    unreachable_targets = {name for name in requested_targets if not object_by_name[name].get("graspable", True)}
    if unreachable_targets:
        parser.error(f"目标不在可控抓取范围内: {sorted(unreachable_targets)}")
    if (args.probe_decorations or args.batch_managed_sampling) and not requested_targets:
        parser.error("复测临时装饰书时需要指定目标")
    sampling_pool = BookSampling(manifest)
    if not (args.probe_decorations or args.batch_managed_sampling):
        paused = set(sampling_pool.snapshot()["temporary_decorations"])
        if requested_targets & paused:
            parser.error(f"目标已临时移出采样池，可用 --probe-decorations 复测 {sorted(requested_targets & paused)}")
        books = [book for book in books if book["name"] not in paused]
    valid_books = []
    geometry_errors = {}
    for book in books:
        try:
            book_episode_target(book, insertion_depth=args.insertion_depth, finger_entry_z=args.finger_entry_z)
            valid_books.append(book)
        except ValueError as error:
            geometry_errors[book["name"]] = str(error)
    invalid_requested = requested_targets & set(geometry_errors)
    if invalid_requested:
        parser.error(f"目标不满足抓取几何约束: {invalid_requested}: {geometry_errors}")
    if not valid_books:
        parser.error("没有满足圆柱约束的书本目标")
    rng = np.random.default_rng(args.seed)
    sensor_config = json.loads(SENSOR_CONFIG_PATH.read_text(encoding="utf-8"))
    kinematics = CartesianKinematics()
    tolerances = TOLERANCE_PROFILES[args.tolerance_profile]
    environment_collision_tolerance = tolerances.get("environment_clearance_m", ENVIRONMENT_COLLISION_TOLERANCE_M)
    nonparent_penetration_tolerance = tolerances.get("nonparent_penetration_m", NONPARENT_PENETRATION_TOLERANCE_M)
    external_penetration_tolerance = tolerances.get("external_penetration_m", EXTERNAL_PENETRATION_TOLERANCE_M)
    finger_position_tolerance = tolerances.get("finger_position_m", FINGER_CLOSE_POSITION_TOLERANCE_M)
    contact_force_min = tolerances.get("contact_force_min_n", 5.0)
    contact_force_max = tolerances.get("contact_force_max_n", 60.0)
    physical_lock_position_tolerance = tolerances.get("physical_lock_position_m", PHYSICAL_LOCK_POSITION_TOLERANCE_M)
    physical_lock_rotation_tolerance = math.radians(tolerances.get(
        "physical_lock_rotation_deg", math.degrees(PHYSICAL_LOCK_ROTATION_TOLERANCE_RAD),
    ))
    presentation_center_tolerance = tolerances.get("present_center_m", PRESENT_BOOK_CENTER_TOLERANCE_M)
    post_grasp_tolerance_rad = math.radians(tolerances["post_grasp_rotation_deg"])
    pregrasp_position_tolerance = tolerances.get("pregrasp_position_m", 0.003)
    pregrasp_parallelism_tolerance = math.radians(tolerances.get(
        "pregrasp_parallelism_deg", math.degrees(PARALLELISM_TOLERANCE_RAD),
    ))

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "enable_crashreporter": False})
    active_policy = None
    episode_index = next_episode_index(args.output)
    try:
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from omni.physx import get_physx_simulation_interface
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleRigidPrim
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.sensors.experimental.physics import Contact, ContactSensor
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera, parse_generic_model_output_data
        from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        with tempfile.TemporaryDirectory(prefix=".expert_demos_", dir=PROJECT_ROOT) as cache_dir:
            cache = Path(cache_dir)
            tree = ET.parse(scene_path)
            for mesh in tree.getroot().findall(".//mesh"):
                filename = mesh.get("filename")
                if filename and not Path(filename).is_absolute():
                    asset = (scene_path.parent / filename).resolve()
                    if not asset.is_file():
                        raise FileNotFoundError(f"场景网格资源不存在: {asset}，来源 {scene_path}")
                    mesh.set("filename", str(asset))
            for joint in tree.getroot().findall(".//joint"):
                for mimic in joint.findall("mimic"):
                    joint.remove(mimic)
            runtime_urdf = cache / "scene.urdf"
            tree.write(runtime_urdf, encoding="utf-8", xml_declaration=True)
            config = URDFImporterConfig(
                urdf_path=str(runtime_urdf),
                usd_path=str(cache),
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
            for _ in range(10):
                app.update()
            stage = omni.usd.get_context().get_stage()
            stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
            root_prim = stage.GetDefaultPrim()
            right_joint = stage.GetPrimAtPath(f"{root_prim.GetPath()}/Physics/finger_right_joint")
            right_joint.CreateAttribute("newton:mimicEnabled", Sdf.ValueTypeNames.Bool).Set(False)
            gripper_body = unique_named_prim(stage, "gripper", UsdPhysics.RigidBodyAPI)
            left_finger_body = unique_named_prim(stage, "finger_left", UsdPhysics.RigidBodyAPI)
            right_finger_body = unique_named_prim(stage, "finger_right", UsdPhysics.RigidBodyAPI)
            friction_material = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/rubber_book")
            material_api = UsdPhysics.MaterialAPI.Apply(friction_material.GetPrim())
            material_api.CreateStaticFrictionAttr().Set(1.4)
            material_api.CreateDynamicFrictionAttr().Set(1.4)
            material_api.CreateRestitutionAttr().Set(0.0)
            for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and any(
                    name in str(prim.GetPath()) for name in ("finger_left", "finger_right")
                ):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction_material)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
            arm_model = ET.parse(PROJECT_ROOT / "Gripper_models" / "vla_gripper_arm.urdf").getroot()
            arm_bodies = {
                link.get("name"): unique_named_prim(stage, link.get("name"), UsdPhysics.RigidBodyAPI)
                for link in arm_model.findall("link")
                if link.find("collision") is not None
            }
            parent_collision_filters = []
            for joint in arm_model.findall("joint"):
                parent = joint.find("parent").get("link")
                child = joint.find("child").get("link")
                if parent not in arm_bodies or child not in arm_bodies:
                    continue
                filtered = UsdPhysics.FilteredPairsAPI.Apply(arm_bodies[parent])
                filtered.CreateFilteredPairsRel().AddTarget(arm_bodies[child].GetPath())
                parent_collision_filters.append([parent, child])
            physics_scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
            if not physics_scenes:
                physics_scenes = [UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").GetPrim()]
            for prim in physics_scenes:
                scene = UsdPhysics.Scene(prim)
                scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
                scene.CreateGravityMagnitudeAttr().Set(9.81)
            UsdLux.DomeLight.Define(stage, "/World/ambient_light").CreateIntensityAttr().Set(1000.0)
            base_prim = unique_named_prim(stage, "base")
            collision_models = {}
            expected_collisions = len(tree.getroot().findall(".//collision"))
            imported_collisions = [
                prim
                for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
            if len(imported_collisions) != expected_collisions:
                raise RuntimeError(f"碰撞体数量不符: USD={len(imported_collisions)}, URDF={expected_collisions}")
            book_prims = {}
            for item in books:
                prim = unique_named_prim(stage, item["name"], UsdPhysics.RigidBodyAPI)
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr().Set(False)
                book_prims[item["name"]] = prim
            book_prim = None
            ideal_prims = {"base": base_prim}
            for specification in kinematics.ordered:
                ideal_prims[specification["child"]] = unique_named_prim(stage, specification["child"])
            arm_joint_prims = []
            for specification in kinematics.ordered:
                joint_prim = stage.GetPrimAtPath(f"{root_prim.GetPath()}/Physics/{specification['name']}")
                if joint_prim.IsValid() and joint_prim.GetTypeName().endswith("Joint"):
                    arm_joint_prims.append(joint_prim)
            world = World(physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT, stage_units_in_meters=1.0)
            robot = LocalPhysicalArm(
                kinematics=kinematics,
                prims=ideal_prims,
                joint_prims=arm_joint_prims,
                base_world=usd_world(base_prim, UsdGeom, Usd),
                usd_modules={"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom, "UsdPhysics": UsdPhysics},
                kinematic_only=args.kinematic,
            )
            robot.add_to_scene(world.scene)
            left_finger_body = robot.finger_prim("finger_left")
            right_finger_body = robot.finger_prim("finger_right")
            book_states = {}
            for name, prim in book_prims.items():
                book_states[name] = SingleRigidPrim(prim_path=str(prim.GetPath()), name=name)
                world.scene.add(book_states[name])
            contact_sensors = {}
            for name, body in () if args.kinematic else (("left", left_finger_body), ("right", right_finger_body)):
                authoring = Contact.create(
                    str(body.GetPath()) + "/ContactSensor",
                    min_threshold=0.0, max_threshold=1000.0, radius=-1.0,
                )
                sensor = ContactSensor(authoring)
                sensor.add_raw_contact_data_to_frame()
                contact_sensors[name] = sensor
            book_contact_sensors = {}
            for name, prim in () if args.kinematic else book_prims.items():
                authoring = Contact.create(
                    str(prim.GetPath()) + "/ContactSensor",
                    min_threshold=0.0, max_threshold=1000.0, radius=-1.0,
                )
                sensor = ContactSensor(authoring)
                sensor.add_raw_contact_data_to_frame()
                book_contact_sensors[name] = sensor
            world.reset()
            robot.set_kinematic_only(args.kinematic)
            if args.kinematic:
                for prim in book_prims.values():
                    UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr().Set(True)
            robot.disable_gravity()
            arm_body_masses_kg = np.zeros(2) if args.kinematic else np.asarray(robot._articulation_view.get_body_masses(), dtype=float)
            if not args.kinematic and (
                arm_body_masses_kg.size == 0
                or not np.isfinite(arm_body_masses_kg).all()
                or np.any(arm_body_masses_kg <= 0.0)
            ):
                raise RuntimeError(f"机械臂质量估计无效: {arm_body_masses_kg}")
            print(f"DYNAMIC_FINGER_MASS_ESTIMATES_KG={arm_body_masses_kg.tolist()}", flush=True)
            initial_book_poses = {
                name: yaw_transform(object_by_name[name]["yaw"], object_by_name[name]["position"])
                for name in book_prims
            }
            for name, pose in initial_book_poses.items():
                if args.kinematic:
                    set_ideal_world_pose(book_prims[name], pose, {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom})
                else:
                    book_states[name].set_world_pose(
                        position=pose[:3, 3], orientation=quaternion_from_rotation(pose[:3, :3]),
                    )
                pose_error = float(np.linalg.norm(usd_world(book_prims[name], UsdGeom, Usd) - pose))
                if pose_error > 1e-6:
                    raise RuntimeError(f"书本初始位姿与场景清单不一致: {name}, error={pose_error}")
            if robot.num_dof != len(EXPECTED_JOINTS):
                raise RuntimeError(f"机械臂 DOF={robot.num_dof}，预期 {len(EXPECTED_JOINTS)}")
            dof_indices = {name: robot.get_dof_index(name) for name in EXPECTED_JOINTS}
            action_indices = [dof_indices[name] for name in ACTION_JOINTS]
            arm_indices = [dof_indices[name] for name in ARM_JOINTS]
            targets = np.zeros(robot.num_dof)
            zero_velocity = np.zeros(robot.num_dof)
            stiffness_by_name = {
                "lift_joint": 100000.0,
                "joint1": 2000.0, "joint2": 2000.0, "joint3": 2000.0,
                "joint4": 2000.0, "joint5": 2000.0, "gripper_joint": 2000.0,
                "finger_left_joint": 50000.0, "finger_right_joint": 50000.0,
            }
            damping_by_name = {
                "lift_joint": 5000.0,
                "joint1": 100.0, "joint2": 100.0, "joint3": 100.0,
                "joint4": 100.0, "joint5": 100.0, "gripper_joint": 100.0,
                "finger_left_joint": 1000.0, "finger_right_joint": 1000.0,
            }
            kps = np.array([stiffness_by_name[name] for name in robot.dof_names])
            kds = np.array([damping_by_name[name] for name in robot.dof_names])
            usd_modules = {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom}
            radar_material = configure_book_spine_materials(stage, books, unique_named_prim, scene_path.parent / "book_spines")
            lidars = {}
            latest_scans = {}
            down_camera = create_down_rgbd(stage, sensor_config, usd_modules)
            latest_down_rgbd = None
            shelf_cameras = {}
            sensors = []
            if not args.no_images:
                eye = np.array([3.2, 0.0, 2.4])
                look_target = np.array([0.0, 0.0, 1.45])
                primary_rtx = RtxCamera(
                    "/World/expert_primary_camera",
                    tick_rate=sensor_config["frame_rate_hz"],
                    positions=eye,
                    orientations=look_at_usd(eye, look_target),
                )
                primary_camera = UsdGeom.Camera(primary_rtx.prims[0])
                primary_camera.GetFocalLengthAttr().Set(24.0)
                primary_camera.GetHorizontalApertureAttr().Set(sensor_config["horizontal_aperture_mm"])
                primary_camera.GetVerticalApertureAttr().Set(sensor_config["vertical_aperture_mm"])
                primary_camera.GetClippingRangeAttr().Set(Gf.Vec2f(*sensor_config["clipping_range_m"]))
                sensors = [
                    ("primary", CameraSensor(primary_rtx, resolution=(360, 640), annotators=["rgb"])),
                ]
            omni.timeline.get_timeline_interface().play()
            for _ in range(30):
                app.update()
            robot._articulation_view.set_gains(kps=kps, kds=kds)

            def capture(sensor, annotator):
                for _ in range(30):
                    data, _ = sensor.get_data(annotator)
                    if data is not None:
                        return np.asarray(data.numpy() if hasattr(data, "numpy") else data)
                    app.update()
                raise RuntimeError(f"相机数据尚未就绪: {annotator}")

            def get_shelf_camera(rig):
                if rig not in shelf_cameras:
                    frame = unique_named_prim(stage, f"rgbd_{rig}_rgb_optical_frame")
                    rtx = RtxCamera(
                        str(frame.GetPath().AppendChild("expert_align_rgbd_camera")),
                        tick_rate=sensor_config["frame_rate_hz"],
                    )
                    UsdGeom.Xformable(rtx.prims[0]).AddRotateXOp().Set(180.0)
                    camera = UsdGeom.Camera(rtx.prims[0])
                    camera.GetFocalLengthAttr().Set(sensor_config["external_focal_length_mm"])
                    camera.GetHorizontalApertureAttr().Set(sensor_config["horizontal_aperture_mm"])
                    camera.GetVerticalApertureAttr().Set(sensor_config["vertical_aperture_mm"])
                    camera.GetClippingRangeAttr().Set(Gf.Vec2f(*sensor_config["clipping_range_m"]))
                    shelf_cameras[rig] = {
                        "frame": frame,
                        "sensor": CameraSensor(
                            rtx,
                            resolution=(360, 640),
                            annotators=["rgb", "distance_to_image_plane"],
                        ),
                    }
                return shelf_cameras[rig]

            global_frame = 0
            current_contact_frame = 0
            current_contact_stage = "reset"
            arm_body_paths = set()
            contact_watch_paths = set()
            contact_steps_file = None
            latest_arm_contacts = []
            latest_arm_contact_events = []

            def physical_vector(value):
                array = np.asarray(value, dtype=float)
                if array.shape == (3,):
                    return array
                return np.array([value.x, value.y, value.z], dtype=float)

            def on_arm_contacts(headers, contact_data):
                nonlocal latest_arm_contacts, latest_arm_contact_events
                events = []
                for header in headers:
                    body0 = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
                    body1 = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
                    if body0 not in contact_watch_paths and body1 not in contact_watch_paths:
                        continue
                    event_type = str(header.type)
                    event = {
                        "stage": current_contact_stage,
                        "frame": global_frame,
                        "event": event_type,
                        "body0": body0,
                        "body1": body1,
                        "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                        "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                    }
                    start = int(header.contact_data_offset)
                    end = start + int(header.num_contact_data)
                    for index in range(start, end):
                        data = contact_data[index]
                        normal = physical_vector(data.normal)
                        unit = normal / max(float(np.linalg.norm(normal)), 1e-12)
                        impulse_value = data.impulse
                        impulse_is_scalar = np.asarray(impulse_value).ndim == 0
                        impulse = normal * float(impulse_value) if impulse_is_scalar else physical_vector(impulse_value)
                        force = impulse / PHYSICS_DT
                        events.append(event | {
                            "position_world_m": physical_vector(data.position),
                            "normal_world": normal,
                            "separation_m": float(data.separation),
                            "impulse_world_ns": impulse,
                            "force_vector_world_n": force,
                            "normal_force_n": float(force @ unit),
                            "tangential_force_magnitude_n": float(np.linalg.norm(force - (force @ unit) * unit)),
                            "impulse_representation": "scalar_times_contact_normal" if impulse_is_scalar else "physx_world_vector",
                        })
                latest_arm_contact_events = events
                latest_arm_contacts = [event for event in events if "CONTACT_LOST" not in event["event"]]
                if global_frame % 60 == 0 and current_contact_stage in ("align", "insert", "extract") and latest_arm_contacts:
                    pairs = {}
                    for contact in latest_arm_contacts:
                        key = f"{contact['body0']} <-> {contact['body1']}"
                        pairs[key] = min(pairs.get(key, 0.0), contact["separation_m"])
                    print(
                        f"PHYSX_ARM_CONTACTS stage={current_contact_stage} frame={global_frame} "
                        f"min_separations={json.dumps(json_value(pairs), ensure_ascii=False)}",
                        flush=True,
                    )

            contact_report_subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_arm_contacts)

            def step_world(force_render=False):
                nonlocal latest_contact_frames, latest_book_frame, latest_arm_contacts, latest_arm_contact_events
                nonlocal global_frame, current_contact_stage
                latest_arm_contacts = []
                latest_arm_contact_events = []
                render = force_render or global_frame % args.record_every == 0
                world.step(render=False)
                collision.dynamic_pose_cache = None
                robot.sync_finger_visuals()
                if args.kinematic and summary.get("constraint_assist"):
                    book_world = usd_world(gripper_body, UsdGeom, Usd) @ np.asarray(
                        summary["constraint_assist"]["gripper_to_book"], dtype=float,
                    )
                    set_ideal_world_pose(book_prim, book_world, usd_modules)
                    collision.dynamic_pose_cache = None
                if contact_steps_file is not None and not contact_steps_file.closed:
                    contact_steps_file.write(json.dumps(json_value({
                        "stage": current_contact_stage,
                        "frame": global_frame,
                        "contacts": latest_arm_contact_events,
                    }), ensure_ascii=False) + "\n")
                    contact_steps_file.flush()
                sync_lidar_poses(lidars, usd_world, usd_modules)
                sync_down_rgbd(
                    down_camera, usd_world, usd_modules,
                    target=target if current_contact_stage == "align" else None,
                )
                if render:
                    world.render()
                latest_contact_frames = {} if args.kinematic else {name: sensor.get_data() for name, sensor in contact_sensors.items()}
                if book_prim is not None and not args.kinematic:
                    latest_book_frame = book_contact_sensors[item["name"]].get_data()
                if contact_steps_file is not None and not contact_steps_file.closed and not args.kinematic:
                    require_actual_contact_clearance()

            def refresh_lidar_scans():
                if not lidars:
                    raise RuntimeError("up 雷达尚未通过书面平行检查，禁止启用")
                mapping = current_contact_stage.startswith("environment_scan")
                active_aim = mapping or bool(lidars["up"].get("active_optical_aim", False))
                if mapping:
                    aim_lidars(
                        lidars,
                        {"center_world": np.array([0.0, 0.0, 1.55]), "opening_normal": np.array([1.0, 0.0, 0.0])},
                        {"depth": 0.0}, usd_world, usd_modules,
                    )
                    summary["sensor_pipeline"]["up_lidar_mapping_target"] = "scene_center_not_target_book"
                elif active_aim:
                    aim_lidars(lidars, target, item, usd_world, usd_modules)
                sync_lidar_poses(lidars, usd_world, usd_modules)
                world.render()
                app.update()
                for _ in range(4):
                    world.render()
                    app.update()
                if active_aim:
                    active_calibration = {
                        name: active_lidar_calibration(lidar, usd_world, usd_modules)
                        for name, lidar in lidars.items()
                    }
                    summary["sensor_calibration"]["up_active_aim"] = active_calibration
                    for report in active_calibration.values():
                        if report["position_error_m"] > 0.001 or report["rotation_error_deg"] > 0.1:
                            raise RuntimeError(f"雷达主动瞄准外参校验失败: {report}")
                summary["sensor_pipeline"]["up_lidar_active_optical_aim"] = active_aim
                for name, lidar in lidars.items():
                    latest_scans[name] = read_lidar(
                        lidar, parse_generic_model_output_data, usd_world, UsdGeom, Usd,
                    )
                return latest_scans

            def refresh_down_rgbd(active_aim=True):
                nonlocal latest_down_rgbd
                optical_world = sync_down_rgbd(down_camera, usd_world, usd_modules, target=target if active_aim else None)
                world.render()
                app.update()
                latest_down_rgbd = {
                    "rgb": capture(down_camera["sensor"], "rgb")[:, :, :3].astype(np.uint8),
                    "depth": np.asarray(capture(down_camera["sensor"], "distance_to_image_plane")).squeeze(),
                    "camera_world": optical_world,
                }
                return latest_down_rgbd

            def refresh_shelf_rgbd(rig):
                camera = get_shelf_camera(rig)
                world.render()
                app.update()
                return {
                    "rgb": capture(camera["sensor"], "rgb")[:, :, :3].astype(np.uint8),
                    "depth": np.asarray(capture(camera["sensor"], "distance_to_image_plane")).squeeze(),
                    "camera_world": usd_world(camera["frame"], UsdGeom, Usd),
                }

            last_command = np.zeros(robot.num_dof)
            last_command_action = np.zeros(len(ACTION_JOINTS))
            active_policy = None
            latest_contact_frames = {}
            latest_book_frame = {}
            stage_yaw_anchors = {}

            def current_policy_observation(stage_override=None, goal=None):
                actual = robot.get_joint_positions().astype(float)
                contacts = finger_book_contacts()
                vectors = np.array([
                    sum((contact["force_vector_world_n"] for contact in contacts[name]), start=np.zeros(3))
                    for name in ("left", "right")
                ])
                normals = np.abs([
                    sum((contact["normal_force_n"] for contact in contacts[name]), start=0.0)
                    for name in ("left", "right")
                ])
                if force_zero_frame == global_frame:
                    vectors[:] = 0.0
                    normals[:] = 0.0
                tcp = kinematics.pose(actual[arm_indices])
                desired = np.eye(4)
                desired[:3, :3] = target.get("active_rotation", target["contact_rotation"])
                desired[:3, 3] = target.get("active_tcp_base", target["contact_base"])
                policy_stage = "raise" if current_contact_stage.startswith("environment_scan") else current_contact_stage
                if stage_override is not None:
                    policy_stage = stage_override
                if goal is not None:
                    desired[:3, 3], desired[:3, :3] = goal
                return policy_observation(
                    actual,
                    robot.get_joint_velocities().astype(float),
                    tcp,
                    desired,
                    vectors,
                    normals,
                    target.get("thickness_measurement", {}).get("selected_width_m", 0.0),
                    policy_stage,
                    current_grasp_parallelism(actual[action_indices], desired[:3, :3]),
                    bool(lidars) and not current_contact_stage.startswith("environment_scan"),
                    0 if current_contact_stage.startswith("environment_scan") else len(latest_scans.get("up", [])),
                    target["center_world"],
                    bool(summary.get("constraint_assist")),
                    force_epoch,
                )

            def diffusion_seed(phase, position, rotation):
                if active_policy is None or args.policy_stage != phase:
                    return None
                obs = current_policy_observation(phase, (position, rotation))
                horizon = active_policy.plan(obs, phase, global_frame)
                actual = robot.get_joint_positions()[arm_indices]
                seed = nearest_arm_branch(kinematics, actual, horizon[-1, :7])
                print(f"DIFFUSION_HORIZON={item['name']}/{phase} frame={global_frame} n={len(horizon)}", flush=True)
                return np.clip(seed, kinematics.lower, kinematics.upper)

            def command_robot(positions, *, extract_following=None):
                nonlocal last_command, last_command_action
                positions = np.asarray(positions, dtype=float).copy()
                last_command_action = positions[action_indices].copy()
                if (active_policy is not None and not current_contact_stage.startswith("environment_scan")
                        and args.policy_stage in (None, current_contact_stage)):
                    tcp_to_book = None
                    if summary.get("constraint_assist"):
                        metrics = grasp_relative_pose_metrics()
                        tcp_world = usd_world(base_prim, UsdGeom, Usd) @ kinematics.pose(
                            robot.get_joint_positions()[arm_indices]
                        )
                        tcp_to_book = np.linalg.inv(tcp_world) @ metrics["book_world"]
                    candidate, policy_metrics = active_policy.act(
                        current_policy_observation(), positions[action_indices], current_contact_stage,
                        global_frame, tcp_to_book,
                        scene_transforms=(
                            collision.pose_provider()
                            if global_frame % active_policy.sample_frames == 0 and collision.pose_provider is not None
                            else collision.scene_transforms
                        ),
                        shelf_exit=bool((summary.get("constraint_assist") or {}).get("shelf_exit")),
                    )
                    anchor = stage_yaw_anchors.get(current_contact_stage)
                    if anchor is not None:
                        lower = max(kinematics.lower[1], anchor - MAX_STAGE_YAW_TRAVEL_RAD)
                        upper = min(kinematics.upper[1], anchor + MAX_STAGE_YAW_TRAVEL_RAD)
                        if not lower <= candidate[1] <= upper:
                            policy_metrics.update({
                                "fallback": True,
                                "fraction": 0.0,
                                "reason": "base_yaw_stage_limit",
                                "base_yaw_anchor_rad": anchor,
                                "base_yaw_candidate_rad": float(candidate[1]),
                                "base_yaw_limit_rad": MAX_STAGE_YAW_TRAVEL_RAD,
                            })
                            candidate = positions[action_indices].copy()
                            summary["policy"]["execution_guard_fallbacks"] = summary["policy"].get("execution_guard_fallbacks", 0) + 1
                    if (current_contact_stage == "extract" and extraction_planner is not None
                            and policy_metrics.get("policy_applied") and not policy_metrics.get("fallback")):
                        actual = robot.get_joint_positions()[action_indices]
                        safe = extraction_planner.correction_safe(
                            actual, candidate, positions[action_indices], extract_following,
                            already_out=shelf_exit_detected,
                        )
                        if not safe:
                            candidate = positions[action_indices].copy()
                            policy_metrics.update(fallback=True, fraction=0., reason="attached_book_clearance")
                            summary["policy"]["execution_guard_fallbacks"] = summary["policy"].get("execution_guard_fallbacks", 0) + 1
                    positions[action_indices] = candidate
                    positions[dof_indices["finger_right_joint"]] = candidate[-1]
                    last_command_action = candidate.copy()
                    summary["policy"]["last_command"] = policy_metrics
                collision.require_book_clearance(positions[action_indices])
                velocities = (positions - last_command) / PHYSICS_DT
                robot.apply_action(ArticulationAction(joint_positions=positions, joint_velocities=velocities))
                last_command = positions.copy()

            summaries = []
            for episode_offset in range(args.episodes):
                extraction_planner = None
                if args.targets:
                    item = object_by_name[args.targets[episode_offset % len(args.targets)]]
                elif args.target or args.instruction:
                    item = object_by_name[next(iter(requested_targets))]
                else:
                    item = valid_books[int(rng.integers(len(valid_books)))]
                target = book_episode_target(item, insertion_depth=args.insertion_depth, finger_entry_z=args.finger_entry_z)
                if args.omniscient:
                    target["thickness_measurement"] = privileged_thickness(item)
                    print(f"OMNISCIENT_TARGET={item['name']} title={item['title']} width={item['width']:.6f}", flush=True)
                print(
                    f"CONTROL_CONTRACT preclose_gap={target['finger_surface_gap_m']:.3f} "
                    f"arm_workspace_radius={WORKSPACE_RADIUS_M:.3f} "
                    f"book_workspace_radius=unconstrained "
                    f"workspace_epsilon={WORKSPACE_NUMERICAL_TOLERANCE_M:.5f}",
                    flush=True,
                )
                target["present_height_tolerance_m"] = tolerances["present_height_m"]
                placement = next(value for value in manifest["bookshelf_placements"] if value["name"] == item["bookshelf"])
                shelf_front = np.asarray(placement["position"], dtype=float) + target["opening_normal"] * SHELF_FRONT_OFFSET_M
                front_coordinate = float(np.dot(shelf_front, target["opening_normal"]))
                if "all_bookshelves" not in collision_models:
                    collision_models["all_bookshelves"] = CollisionModel(manifest_path)
                collision = collision_models["all_bookshelves"]
                collision.detach_book()
                arm_body_paths.update(
                    str(
                        robot.finger_prim(name).GetPath()
                        if name in ("finger_left", "finger_right")
                        else unique_named_prim(stage, name, UsdPhysics.RigidBodyAPI).GetPath()
                    )
                    for name in collision.arm_names
                )
                if not getattr(collision, "dynamic_prims_attached", False):
                    collision.scene_prims = {
                        name: unique_named_prim(stage, name, UsdPhysics.RigidBodyAPI)
                        for name in collision.scene_boxes if "structure" not in name
                    }
                    collision.dynamic_pose_cache = None
                    collision.dynamic_pose_cache_hits = 0
                    collision.dynamic_pose_cache_misses = 0
                    def dynamic_pose_provider(model=collision):
                        cached = model.dynamic_pose_cache
                        if cached is not None and cached["frame"] == global_frame:
                            model.dynamic_pose_cache_hits += 1
                            return cached["poses"]
                        poses = {}
                        for name, prim in model.scene_prims.items():
                            pose = usd_world(prim, UsdGeom, Usd)
                            pose[2, 3] -= BASE_HEIGHT_M
                            poses[name] = pose
                        model.dynamic_pose_cache = {"frame": global_frame, "poses": poses}
                        model.dynamic_pose_cache_misses += 1
                        return poses
                    collision.pose_provider = dynamic_pose_provider
                    collision.dynamic_prims_attached = True
                zero_tcp = kinematics.pose(np.zeros(len(ARM_JOINTS)))
                target["raise_base"] = np.array([
                    zero_tcp[0, 3],
                    zero_tcp[1, 3],
                    max(target["contact_base"][2], MIN_RAISE_BASE_Z_M),
                ])
                target["home_rotation"] = zero_tcp[:3, :3]
                raise_delta = kinematics.rotation_log(target["home_rotation"].T @ target["rotation"])
                target["raise_rotation"] = target["home_rotation"] @ rotation_exp(0.5 * raise_delta)
                debug_camera_reports = []
                if args.debug_views:
                    sensors = sensors[:1]
                    focus = target["center_world"] + target["opening_normal"] * (item["depth"] / 2.0)
                    row = target["row_direction"]
                    outward = target["opening_normal"]
                    specifications = (
                        ("front", focus + 0.70 * outward - 0.20 * row + np.array([0.0, 0.0, 0.10]), focus, 26.0),
                        ("side", focus + 0.32 * row + 0.60 * outward + np.array([0.0, 0.0, 0.08]), focus, 26.0),
                        ("oblique", focus - 0.18 * row + 0.62 * outward + np.array([0.0, 0.0, 0.35]), focus, 24.0),
                    )
                    for name, eye, look_target, focal_length in specifications:
                        rtx = RtxCamera(
                            f"/World/expert_debug_{episode_offset}_{name}",
                            tick_rate=sensor_config["frame_rate_hz"],
                            positions=eye,
                            orientations=look_at_usd(eye, look_target),
                        )
                        camera = UsdGeom.Camera(rtx.prims[0])
                        camera.GetFocalLengthAttr().Set(focal_length)
                        camera.GetHorizontalApertureAttr().Set(sensor_config["horizontal_aperture_mm"])
                        camera.GetVerticalApertureAttr().Set(sensor_config["horizontal_aperture_mm"] * 360.0 / 640.0)
                        camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, sensor_config["clipping_range_m"][1]))
                        sensors.append((f"debug_{name}", CameraSensor(rtx, resolution=(360, 640), annotators=["rgb"])))
                        debug_camera_reports.append({
                            "name": name, "eye_world_m": eye, "look_target_world_m": look_target,
                            "focal_length_mm": focal_length, "resolution": [640, 360],
                            "used_for_control": False, "pose_source": "fixed_world_camera",
                        })
                current_dir = args.output / f"episode_{episode_index + episode_offset:06d}"
                current_dir.mkdir()
                if not args.no_images:
                    (current_dir / "images").mkdir()
                for book in books:
                    pose = initial_book_poses[book["name"]]
                    if args.kinematic:
                        set_ideal_world_pose(book_prims[book["name"]], pose, usd_modules)
                    else:
                        book_states[book["name"]].set_world_pose(
                            position=pose[:3, 3], orientation=quaternion_from_rotation(pose[:3, :3]),
                        )
                    if not args.kinematic:
                        book_states[book["name"]].set_linear_velocity(np.zeros(3))
                        book_states[book["name"]].set_angular_velocity(np.zeros(3))
                if stage.GetPrimAtPath("/World/grasp_fixed_joint").IsValid():
                    stage.RemovePrim("/World/grasp_fixed_joint")
                robot.disable_gravity()
                robot._articulation_view.set_gains(kps=kps, kds=kds)
                targets.fill(0.0)
                last_command = targets.copy()
                robot.set_joint_velocities(zero_velocity)
                collision.dynamic_pose_cache = None
                for _ in range(10):
                    command_robot(targets)
                    world.step(render=not args.no_images)
                expected_transforms = collision.transforms(robot.get_joint_positions()[action_indices])
                initial_fk_usd_consistency = {}
                for name in sorted(collision.arm_names):
                    prim = (
                        robot.finger_prim(name)
                        if name in ("finger_left", "finger_right")
                        else unique_named_prim(stage, name, UsdPhysics.RigidBodyAPI)
                    )
                    actual_pose = usd_world(prim, UsdGeom, Usd)
                    expected_pose = expected_transforms[name][0].copy()
                    expected_pose[2, 3] += BASE_HEIGHT_M
                    position_error = float(np.linalg.norm(actual_pose[:3, 3] - expected_pose[:3, 3]))
                    rotation_error = math.degrees(float(np.linalg.norm(kinematics.rotation_log(
                        actual_pose[:3, :3].T @ expected_pose[:3, :3]
                    ))))
                    initial_fk_usd_consistency[name] = {
                        "position_error_m": position_error,
                        "rotation_error_deg": rotation_error,
                        "actual_world": actual_pose,
                        "expected_world": expected_pose,
                    }
                worst_fk_error = max(
                    value["position_error_m"] for value in initial_fk_usd_consistency.values()
                )
                if worst_fk_error > 0.001:
                    raise RuntimeError(f"初始 FK/USD 位姿不一致: {initial_fk_usd_consistency}")
                book_prim = book_prims[item["name"]]
                contact_watch_paths = arm_body_paths | {str(book_prim.GetPath())}
                initial_book_pose = initial_book_poses[item["name"]].copy()
                summary = {
                    "episode_index": episode_index + episode_offset,
                    "physics_mode": "kinematic" if args.kinematic else "local",
                    "extraction_mode": args.extraction_mode,
                    "scene_id": str(manifest.get("seed", args.seed)),
                    "scene_urdf": str(scene_path),
                    "scene_manifest": str(manifest_path),
                    "planner_seed": args.seed,
                    "target_id": item["name"],
                    "sensor_calibration": {},
                    "motion_constraints": {
                        "base_yaw_absolute_limit_rad": BASE_YAW_LIMIT_RAD,
                        "stage_yaw_travel_limit_rad": MAX_STAGE_YAW_TRAVEL_RAD,
                        "limited_stages": ["raise", "align", "environment_scan", "environment_scan_return"],
                        "lift_joint_type": "prismatic_not_rotation",
                        "full_collision_checked_teacher_fallback": True,
                    },
                    "environment_map": {
                        "path": str(args.environment_map) if args.environment_map else None,
                        "arm_loaded_during_static_scan": False if scene_map else None,
                        "target_measurement_applied": False,
                        "arm_scan_enabled": bool(args.arm_environment_scan),
                        "live_lidar_required_for_thickness": not args.omniscient,
                        "privileged_scene_applied": bool(args.omniscient),
                    },
                    "task_description": target_instruction(item),
                    "target": target,
                    "action_joints": ACTION_JOINTS,
                    "all_joint_names": EXPECTED_JOINTS,
                    "base_height_m": BASE_HEIGHT_M,
                    "initial_fk_usd_consistency": initial_fk_usd_consistency,
                    "initial_book_pose_source": "scene_manifest_explicit_after_world_reset",
                    "scene_gravity_m_s2": 9.81,
                    "arm_gravity_simulated": False,
                    "finger_gravity_disabled": bool(args.kinematic),
                    "book_dynamics_simulated": not args.kinematic,
                    "collision_import_type": "Convex Decomposition",
                    "steps_per_stage": args.steps_per_stage,
                    "controller": args.controller,
                    "parallelism_tolerance_deg": math.degrees(pregrasp_parallelism_tolerance),
                    "tolerance_profile": args.tolerance_profile,
                    "post_grasp_rotation_tolerance_deg": tolerances["post_grasp_rotation_deg"],
                    "thresholds": threshold_report(args, tolerances, target),
                    "control_mode": "kinematic_animation" if args.kinematic else "ideal_fk_animation_plus_dynamic_finger_position_velocity_drive",
                    "command_velocity_mode": "joint_target_finite_difference",
                    "arm_links_kinematic": True,
                    "arm_load_model": "kinematic_fk_animation" if args.kinematic else "ideal_fk_animation_with_dynamic_fingers",
            "arm_link_density_kg_m3": ARM_LINK_DENSITY_KG_M3,
            "dynamic_finger_masses_kg": arm_body_masses_kg,
            "arm_body_masses_scope": "disabled_kinematic" if args.kinematic else "dynamic_fingers_only",
            "arm_mass_inertia_source": "dynamic_fingers_only_URDFImporter_density_and_collision_geometry",
            "arm_mass_inertia_calibrated": False,
                    "drive_gains_active": not args.kinematic,
                    "drive_gains_scope": "disabled_kinematic" if args.kinematic else "finger_prismatic_drives_only",
                    "drive_stiffness_by_joint": stiffness_by_name,
                    "drive_damping_by_joint": damping_by_name,
                    "cartesian_step_m": args.cartesian_step,
                    "record_every": args.record_every,
                    "debug_view_cameras": debug_camera_reports,
                    "confirmation": {"mode": "automatic_hold", "seconds": args.confirm_hold_seconds},
                    "omniscient_mode": bool(args.omniscient),
                    "physical_quantity_source": "scene_manifest_with_lidar_alignment_assist" if args.omniscient else "up_lidar_after_shelf_and_down_rgbd_alignment_no_truth_fallback",
                    "omniscient_scene": {
                        "source": "scene_manifest",
                        "bookshelf_placements": manifest["bookshelf_placements"],
                        "books": scene_physical_quantities(manifest),
                        "target": {"name": item["name"], "title": item["title"], "book_id": item["book_id"], "instruction": target_instruction(item)},
                        "scope": "all_initial_book_geometry_and_shelf_relative_poses; dynamic_book_states_read_from_usd",
                    } if args.omniscient else None,
                    "sensor_pipeline": {
                        "up_lidar_backend": sensor_config["lidar"].get("backend", "rtx"),
                        "alignment": "instruction_title_confirmation_then_lidar_assist" if args.omniscient else "prescan_and_live_shelf_rgbd_then_down_rgbd_fusion_when_visible",
                        "up_lidar_activation": "auxiliary_alignment_after_parallel" if args.omniscient else "optional_mapping_before_align; precision_thickness_only_after_measured_book_plane_parallel",
                        "up_lidar_created": False,
                        "down_sensor": "rgbd",
                        "down_optical_active_aim": bool(sensor_config["down_rgbd"].get("active_optical_aim", False)),
                        "down_optical_aim_scope": "align_only_fixed_mount_position",
                        "down_mechanical_gimbal_simulated": False,
                        "up_sensor": f"high_precision_{sensor_config['lidar'].get('backend', 'rtx')}_lidar",
                        "truth_thickness_fallback": False,
                        "privileged_manifest_thickness": bool(args.omniscient),
                    },
                    "force_feedback": "disabled_kinematic" if args.kinematic else FORCE_SOURCE,
                    "contact_feedback_policy": {
                        "enabled": not args.kinematic,
                        "profile": args.tolerance_profile,
                        "initial_closure": "execute_close_path_before_lateral_centering",
                        "force_centering_requires_actual_contact": True,
                        "zero_effective_force": "no_lateral_direction; hold_and_remeasure",
                        "contact_observation_latched_during_close": True,
                        "no_contact_at_goal_settle_frames": 30,
                        "contact_loss_settle_frames": 30,
                        "lateral_execution": "invalidate_path_suffix; plan_complete_path; execute_and_remeasure",
                        "overforce_relief_execution": "one_command_per_complete_path; invalidate_path_suffix; execute_and_remeasure",
                        "lateral_commanded_offset_limit_m": 0.005,
                        "lateral_solver_position_tolerance_m": 0.0002 if args.tolerance_profile == "visual" else None,
                        "acceptance_force_range_n": [contact_force_min, contact_force_max],
                        "overforce_action_priority": "single_side_center_first; bilateral_relief_then_center_if_relief_worsens; single_side_overforce_relief_and_reclose",
                        "single_side_relief_extra_opening_m": 0.005,
                        "reclosure_limit": 2,
                        "acceptance_finger_position_tolerance_m": finger_position_tolerance,
                    },
                    "force_simulated": not args.kinematic,
                    "radar_spine_material": radar_material,
                    "finger_material": {
                        "static_friction": 1.4,
                        "dynamic_friction": 1.4,
                        "restitution": 0.0,
                        "reference": "RL16-API/translation/Share.xml Hard_tip tangential friction 1.4 and margin 0.0005 m",
                        "torsional_and_rolling_friction_mapped": False,
                        "mujoco_solref_solimp_directly_mapped": False,
                    },
                    "force_simulation_scope": "disabled_kinematic" if args.kinematic else "dynamic_fingers_and_books",
                    "collision_policy": {
                        "environment_scope": "all_bookshelves_all_books",
                        "base_mode": "kinematic_fixed_with_world_to_base_joint_disabled",
                        "allow_self_collision": True,
                        "merge_fixed_joints": False,
                        "arm_links_with_environment_colliders": sorted(collision.arm_names),
                        "target_excluded_from_arm_environment_proxy_during_grasp": True,
                        "target_book_physx_collision_enabled": True,
                        "target_book_shelf_checks_after_extract": "actual_book_geometry_every_physics_frame",
                        "arm_shelf_checks_after_extract": "actual_arm_geometry_every_physics_frame",
                        "shelf_exit_detection": "rearmost_corner_and_geometry_clearance" if args.kinematic else "rearmost_corner_clearance_and_no_physx_shelf_contact",
                        "runtime_collision_filtering": False,
                        "filtered_self_pairs": parent_collision_filters,
                        "filter_scope": "parent_child_only",
                        "non_parent_self_collision_enabled": True,
                        "dynamic_finger_collision_source": "identical_urdf_boxes_and_materials_in_detached_physx_bodies",
                        "original_finger_visual_sync": "actual_detached_body_pose; source_colliders_disabled_only_after_replacement",
                        "nonparent_penetration_tolerance_m": tolerances.get("nonparent_penetration_m", NONPARENT_PENETRATION_TOLERANCE_M),
                        "arm_external_penetration_tolerance_m": external_penetration_tolerance,
                        "post_extract_shelf_contact_tolerance": "significant_contacts_rejected; geometry_penetration_tolerance_m=0.001",
                        "post_extract_neighbor_contact_tolerance": "significant_contacts_rejected; geometry_penetration_tolerance_m=0.001",
                        "move_to_aim_target_excluded_from_planning_geometry": True,
                        "move_to_aim_physical_contacts_recorded": not args.kinematic,
                        "finger_pad_thickness_m": FINGER_PAD_THICKNESS_M,
                        "finger_pad_y_range_m": [0.0, FINGER_PAD_THICKNESS_M],
                        "dynamic_object_poses": "updated from current USD at each collision check",
                        "workspace_radius_applies_to": "all moving arm links and gripper; fixed base excluded because its STL bounding radius is 0.495 m",
                        "workspace_completion_rule": "extract_continues_until_book_enters_cylinder; enforced through lower_to_1500 and centering; released only for forward presentation",
                    },
                    "success": False,
                    "constraint_assist": None,
                    "stages": STAGES,
                    "completed_stages": [],
                    "tracking_metrics": [],
                    "receding_horizon": {
                        "scope": "all_cartesian_and_joint_stages",
                        "horizon_frames": None,
                        "full_path_to_stage_goal": True,
                        "execute_frames_per_cycle": args.replan_execute,
                        "max_cycles_per_stage": args.replan_max_cycles,
                        "selection_objective": "normalized_joint_travel + weighted_tcp_path_length_ratio; then minimize maximum control step",
                        "cycles": [],
                        "planned_paths": [],
                    },
                }
                steps_file = (current_dir / "steps.jsonl").open("w", encoding="utf-8")
                contact_steps_file = (current_dir / "physx_contacts.jsonl").open("w", encoding="utf-8")
                previous_positions = None
                previous_velocities = None
                previous_timestamp = None
                record_index = 0
                recorded_actions = []
                observed_self_clearance = float("inf")
                observed_environment_clearance = float("inf")
                observed_book_shelf_clearance = float("inf")
                observed_book_neighbor_clearance = float("inf")
                observed_arm_shelf_clearance = float("inf")
                observed_nonparent_penetration = float("inf")
                observed_arm_external_penetration = float("inf")

                def contact_vectors(frame):
                    result = []
                    for contact in frame.get("contacts", []):
                        impulse = np.asarray(contact["impulse"], dtype=float)
                        normal = np.asarray(contact["normal"], dtype=float)
                        force = impulse / PHYSICS_DT
                        unit = normal / max(np.linalg.norm(normal), 1e-12)
                        result.append({
                            "body0": contact["body0"],
                            "body1": contact["body1"],
                            "position_world_m": np.asarray(contact["position"], dtype=float),
                            "normal_world": normal,
                            "separation_m": float(contact.get("separation", float("nan"))),
                            "separation_source": "unavailable_from_contact_sensor" if "separation" not in contact else "contact_sensor",
                            "impulse_world_ns": impulse,
                            "force_vector_world_n": force,
                            "normal_force_n": float(force @ unit),
                            "tangential_force_magnitude_n": float(np.linalg.norm(force - (force @ unit) * unit)),
                            "force_magnitude_n": float(np.linalg.norm(force)),
                        })
                    return result

                def finger_book_contacts():
                    result = {"left": [], "right": []}
                    for contact in contact_vectors(latest_book_frame):
                        for side in ("left", "right"):
                            finger_path = str(robot.finger_prim(f"finger_{side}").GetPath())
                            if finger_path in (contact["body0"], contact["body1"]):
                                result[side].append(contact)
                    return result

                def target_finger_normal_forces():
                    return [
                        sum(abs(contact["normal_force_n"]) for contact in contacts)
                        for contacts in finger_book_contacts().values()
                    ]

                force_reference_mode = "disabled_kinematic" if args.kinematic else "all_physx_contacts"
                force_epoch = 0
                force_zero_frame = None
                active_policy = None
                summary["policy"] = {
                    "enabled": args.diffusion_checkpoint is not None,
                    "restricted_to_stage": args.policy_stage,
                    "mode": "diffusion_tqc_bounded_residual" if args.diffusion_checkpoint else "model_expert_only",
                    "calls": 0,
                    "replan_frames": args.policy_replan_frames,
                    "mapping_policy_bypassed": True,
                    "observation_provenance": {
                        "thickness": "scene_manifest" if args.omniscient else "up_lidar",
                        "target_center": "scene_manifest" if args.omniscient else "rgbd_fusion",
                        "all_book_geometry": "expert_collision_planner_and_residual_projector; diffusion_observation_schema_unchanged",
                    },
                }
                if args.diffusion_checkpoint is not None:
                    from IK_controller.policy.worker_client import PolicyWorkerClient

                    active_policy = PolicyWorkerClient(
                        args.policy_python,
                        args.diffusion_checkpoint,
                        args.residual_checkpoint,
                        args.residual_normalization,
                        item["name"],
                        scene_manifest=manifest_path,
                        device=args.policy_device,
                        inference_steps=args.policy_inference_steps,
                        replan_frames=args.policy_replan_frames,
                        seed=args.seed,
                        log_path=current_dir / "policy_worker.log",
                    )
                    summary["policy"].update({
                        "diffusion_checkpoint": str(args.diffusion_checkpoint),
                        "residual_checkpoint": str(args.residual_checkpoint),
                        "normalization": str(args.residual_normalization),
                        "python_executable": str(args.policy_python),
                        "inference_steps": args.policy_inference_steps,
                        "contract": active_policy.contract,
                    })

                def reset_force_baseline(rear_clearance):
                    nonlocal force_reference_mode, force_epoch, force_zero_frame
                    if args.kinematic:
                        summary.setdefault("force_resets", []).append({
                            "mode": "disabled_kinematic",
                            "frame": current_contact_frame,
                            "rear_beyond_shelf_front_m": rear_clearance,
                            "raw_physx_impulses_retained": False,
                        })
                        record(current_contact_stage, current_contact_frame)
                        return
                    force_epoch += 1
                    force_reference_mode = "finger_book_normal"
                    force_zero_frame = current_contact_frame
                    summary.setdefault("force_resets", []).append({
                        "epoch": force_epoch,
                        "frame": current_contact_frame,
                        "rear_beyond_shelf_front_m": rear_clearance,
                        "book_shelf_contact_count": 0,
                        "reference": "finger_book_normal",
                        "zero_derived_force_samples_for_one_frame": True,
                        "raw_physx_impulses_retained": True,
                    })
                    print(f"FORCE_BASELINE_RESET frame={current_contact_frame} epoch={force_epoch}", flush=True)
                    record(current_contact_stage, current_contact_frame)

                def record(stage_name, frame_index):
                    nonlocal previous_positions, previous_velocities, previous_timestamp, record_index, latest_scans
                    timestamp = frame_index / 60.0
                    positions = robot.get_joint_positions().astype(float)
                    velocities = robot.get_joint_velocities().astype(float)
                    api_velocities = velocities.copy()
                    delta_time = None if previous_timestamp is None else timestamp - previous_timestamp
                    if previous_velocities is None or not delta_time or delta_time <= 0.0:
                        accelerations = np.zeros_like(positions)
                    else:
                        accelerations = (velocities - previous_velocities) / delta_time
                    efforts = robot.get_measured_joint_efforts().astype(float)
                    tcp_base = kinematics.pose(positions[arm_indices])
                    tcp_world = usd_world(base_prim, UsdGeom, Usd) @ tcp_base
                    desired_rotation = target["presentation_rotation"] if stage_name in ("rotate_to_user", "lower_to_1500", "extend_to_user") else target["contact_rotation"]
                    plane_error = current_grasp_parallelism(positions[action_indices], desired_rotation)
                    neighbor_poses = {}
                    for other in objects:
                        if other["bookshelf"] == item["bookshelf"] and other["shelf"] == item["shelf"] and abs(other["row_index"] - item["row_index"]) == 1:
                            neighbor_poses[other["name"]] = usd_world(collision.scene_prims[other["name"]], UsdGeom, Usd)
                    book_world = usd_world(book_prim, UsdGeom, Usd)
                    book_contacts = contact_vectors(latest_book_frame)
                    finger_contacts = finger_book_contacts()
                    raw_finger_vectors = np.array([
                        sum((contact["force_vector_world_n"] for contact in finger_contacts[name]), start=np.zeros(3))
                        for name in ("left", "right")
                    ])
                    raw_finger_normals = np.array([
                        sum((contact["normal_force_n"] for contact in finger_contacts[name]), start=0.0)
                        for name in ("left", "right")
                    ])
                    force_reset_zeroed = force_zero_frame is not None and frame_index == force_zero_frame
                    finger_vectors = np.zeros_like(raw_finger_vectors) if force_reset_zeroed else raw_finger_vectors
                    finger_normals = np.zeros_like(raw_finger_normals) if force_reset_zeroed else raw_finger_normals
                    normal_net = np.zeros(3) if force_reset_zeroed else sum(
                        (
                            contact["normal_world"] / max(np.linalg.norm(contact["normal_world"]), 1e-12)
                            * contact["normal_force_n"]
                            for name in ("left", "right")
                            for contact in finger_contacts[name]
                        ),
                        start=np.zeros(3),
                    )
                    raw_book_net = sum(
                        (contact["force_vector_world_n"] for contact in book_contacts), start=np.zeros(3),
                    )
                    book_net = normal_net if force_reference_mode == "finger_book_normal" else raw_book_net
                    scalar_finger_forces = (
                        np.abs(finger_normals)
                        if force_reference_mode == "finger_book_normal"
                        else np.array([
                            float(latest_contact_frames.get(name, {}).get("force", 0.0))
                            for name in ("left", "right")
                        ])
                    )
                    book_velocity = np.zeros(3) if args.kinematic else book_states[item["name"]].get_linear_velocity()
                    book_angular_velocity = np.zeros(3) if args.kinematic else book_states[item["name"]].get_angular_velocity()
                    policy_target = np.eye(4)
                    policy_target[:3, :3] = target.get("active_rotation", target["contact_rotation"])
                    policy_target[:3, 3] = target.get("active_tcp_base", target["contact_base"])
                    step = {
                        "index": record_index,
                        "stage": stage_name,
                        "terminal_failure": summary.get("failure_reason"),
                        "target_id": item["name"],
                        "timestamp": timestamp,
                        "action": last_command_action.copy(),
                        "physical_state": {
                            "joint_names": EXPECTED_JOINTS,
                            "positions": positions,
                            "velocities": velocities,
                            "api_velocities": api_velocities,
                            "accelerations": accelerations,
                            "efforts": efforts,
                            "finger_contact_forces_n": scalar_finger_forces,
                            "finger_contact_force_vectors_world_n": finger_vectors,
                            "finger_contact_normal_forces_n": finger_normals,
                            "finger_target_book_contacts": finger_contacts,
                            "finger_contact_force_source": FORCE_SOURCE,
                            "finger_contact_vector_source": "target_book_contact_sensor_partitioned_by_dynamic_finger_path",
                            "raw_finger_contact_force_vectors_world_n": raw_finger_vectors,
                            "force_reference_mode": force_reference_mode,
                            "force_epoch": force_epoch,
                            "force_reset_zeroed": force_reset_zeroed,
                            "gripper_opening_m": gripper_opening(0.5 * (
                                positions[dof_indices["finger_left_joint"]] + positions[dof_indices["finger_right_joint"]]
                            )),
                            "target_book_width_m": target.get("thickness_measurement", {}).get("selected_width_m", 0.0),
                            "velocity_source": "kinematic_joint_command_readback" if args.kinematic else "fk_joint_command_and_dynamic_finger_physx_readback",
                            "acceleration_source": "velocity_finite_difference" if delta_time and delta_time > 0.0 else "zero_for_initial_or_repeated_timestamp",
                            "acceleration_dt_s": delta_time,
                            "effort_source": "ideal_animation_zero_effort_and_prismatic_drive_force_model",
                            "grasp_plane_parallelism_error_rad": plane_error,
                            "book_pose_world": book_world,
                            "target_book_linear_velocity_world": book_velocity,
                            "target_book_angular_velocity_world": book_angular_velocity,
                            "target_book_velocity_source": "kinematic_pose_driven_zero_velocity" if args.kinematic else "physx_single_rigid_body_readback",
                            "target_book_contacts": book_contacts,
                            "target_book_net_contact_force_world_n": book_net,
                            "target_book_all_contact_force_world_n_raw": raw_book_net,
                            "finger_book_normal_net_force_world_n": normal_net,
                            "target_book_contact_source": force_reference_mode,
                            "arm_contacts": latest_arm_contacts.copy(),
                            "arm_contact_source": "physx_contact_report_per_physics_frame",
                            "contact_force_vector_convention": "PhysX world impulse vector / physics_dt; raw normal retained separately",
                            "gripper_body_pose_world": usd_world(gripper_body, UsdGeom, Usd),
                            "neighbor_book_poses_world": neighbor_poses,
                            "tcp_base": tcp_base,
                            "tcp_world": tcp_world,
                            "policy_target_tcp_base": policy_target,
                            "target_book_center_prior_world": target["center_world"],
                            "policy_observation_contract": "omniscient_scene_target_and_thickness; camera_title_confirmation; lidar_alignment_assist" if args.omniscient else "proprioception_force_lidar_and_static_scene_target_prior; no_dynamic_book_pose_truth",
                        },
                    }
                    lock_metrics = grasp_relative_pose_metrics()
                    if lock_metrics is not None:
                        step["physical_state"].update({
                            "grasp_plane_parallelism_error_rad": lock_metrics["plane_error_rad"],
                            "gripper_book_relative_pose": lock_metrics["gripper_to_book"],
                            "gripper_book_position_error_m": lock_metrics["position_error_m"],
                            "gripper_book_rotation_error_rad": lock_metrics["rotation_error_rad"],
                        })
                    step["lidar_active"] = bool(lidars)
                    step["alignment_phase"] = alignment_phase
                    step["lidar_data_error"] = None
                    if lidars:
                        try:
                            refresh_lidar_scans()
                        except RuntimeError as error:
                            latest_scans = {name: np.empty((0, 3)) for name in lidars}
                            step["lidar_data_error"] = str(error)
                            summary.setdefault("sensor_data_errors", []).append({
                                "stage": stage_name, "frame": frame_index, "error": str(error),
                            })
                    step["lidar_frames_world"] = {
                        name: usd_world(lidar["authoring"].prims[0], UsdGeom, Usd)
                        for name, lidar in lidars.items()
                    }
                    step["lidar_point_counts"] = {name: len(points) for name, points in latest_scans.items()}
                    if not args.no_images:
                        for name, sensor in sensors:
                            rgb = capture(sensor, "rgb")[:, :, :3].astype(np.uint8)
                            relative = Path("images") / f"{record_index:06d}_{name}.jpg"
                            Image.fromarray(rgb).save(current_dir / relative, quality=90)
                            step[f"image_{name}"] = str(relative)
                        if lidars:
                            sensor_image = lidar_visualization(latest_scans, target, item)
                        elif alignment_phase == "shelf_rgbd" and shelf_rgbd_state is not None:
                            sensor_image = rgbd_alignment_visualization(
                                shelf_rgbd_state["rgb"], shelf_rgbd_state["depth"],
                                shelf_alignment_measurement, "SHELF RGB-D ALIGN",
                            )
                        elif latest_down_rgbd is not None:
                            sensor_image = rgbd_alignment_visualization(
                                latest_down_rgbd["rgb"], latest_down_rgbd["depth"],
                                down_rgbd_measurement, "DOWN RGB-D ALIGN",
                            )
                        else:
                            sensor_image = rgbd_alignment_visualization(
                                np.zeros((360, 640, 3), dtype=np.uint8),
                                np.zeros((360, 640), dtype=float), None, "RGB-D ALIGN",
                            )
                        relative = Path("images") / f"{record_index:06d}_lidar.jpg"
                        Image.fromarray(sensor_image).save(current_dir / relative, quality=95)
                        step["image_lidar"] = str(relative)
                        step["lidar_point_cloud"] = None
                        if lidars:
                            cloud_dir = current_dir / "lidar"
                            cloud_dir.mkdir(exist_ok=True)
                            cloud_path = cloud_dir / f"{record_index:06d}.npz"
                            np.savez_compressed(cloud_path, **latest_scans)
                            step["lidar_point_cloud"] = str(cloud_path.relative_to(current_dir))
                        if latest_down_rgbd is not None and alignment_phase != "shelf_rgbd":
                            refresh_down_rgbd()
                            rgb_dir = current_dir / "down_rgbd"
                            rgb_dir.mkdir(exist_ok=True)
                            relative = Path("down_rgbd") / f"{record_index:06d}.jpg"
                            Image.fromarray(latest_down_rgbd["rgb"]).save(current_dir / relative, quality=90)
                            step["image_down_rgbd"] = str(relative)
                            depth_path = rgb_dir / f"{record_index:06d}.npz"
                            np.savez_compressed(
                                depth_path, depth=latest_down_rgbd["depth"],
                                camera_world=latest_down_rgbd["camera_world"],
                            )
                            step["down_rgbd_depth"] = str(depth_path.relative_to(current_dir))
                            step["down_rgbd_camera_world"] = latest_down_rgbd["camera_world"]
                    steps_file.write(json.dumps(json_value(step), ensure_ascii=False) + "\n")
                    steps_file.flush()
                    recorded_actions.append(last_command_action.copy())
                    previous_positions = positions
                    previous_velocities = velocities
                    previous_timestamp = timestamp
                    record_index += 1
                    if args.status_file is not None:
                        write_json(args.status_file, {
                            "target_id": item["name"],
                            "episode_index": episode_index + episode_offset,
                            "stage": stage_name,
                            "physics_frame": frame_index,
                            "recorded_step": record_index,
                            "completed_stages": summary["completed_stages"],
                            "status": "running",
                        })

                global_frame = 0
                current_contact_frame = 0
                current_contact_stage = "reset"
                shelf_rgbd_state = None
                shelf_alignment_measurement = None
                down_rgbd_measurement = None
                alignment_phase = "shelf_rgbd"
                extracted_checkpoint = None
                shelf_exit_detected = False
                extraction_workspace_reached = False
                def nominal_finger_command(stage_name, nominal_finger):
                    return nominal_finger

                def apply_alignment_target(shelf_measurement, down_measurement=None):
                    nonlocal front_coordinate
                    fused = shelf_measurement if down_measurement is None else fuse_alignment_measurements(
                        shelf_measurement, down_measurement,
                    )
                    measured_item = dict(item)
                    measured_item["position"] = np.asarray(fused["position"], dtype=float).tolist()
                    measured_item["yaw"] = float(fused["yaw"])
                    updated = book_episode_target(
                        measured_item,
                        insertion_depth=args.insertion_depth,
                        finger_entry_z=args.finger_entry_z,
                    )
                    preserved = [
                        "present_height_tolerance_m", "pregrasp_extension_m", "approach_seed",
                        "align_goal_arm", "align_goal_position", "align_goal_rotation",
                        "planned_aim_path", "planned_insert_path", "approach_waypoint_base",
                    ]
                    if args.omniscient:
                        preserved.extend((
                            "thickness_measurement", "pregrasp_base", "pregrasp_distance_m",
                            "lidar_spine_standoff_m", "aim_base", "contact_base", "extract_base",
                            "retreat_base", "extracted_book_center_world", "pregrasp_lift_offset_m",
                            "pregrasp_lateral_offset_m", "high_observation_grasp_seed",
                            "edge_grasp",
                        ))
                    if down_measurement is not None:
                        preserved.extend(("home_rotation", "raise_base", "raise_rotation"))
                    for key in preserved:
                        if key in target:
                            updated[key] = target[key]
                    if down_measurement is None:
                        zero_tcp = kinematics.pose(np.zeros(len(ARM_JOINTS)))
                        updated["raise_base"] = np.array([
                            zero_tcp[0, 3], zero_tcp[1, 3], max(updated["contact_base"][2], MIN_RAISE_BASE_Z_M),
                        ])
                        updated["home_rotation"] = zero_tcp[:3, :3]
                        delta = kinematics.rotation_log(updated["home_rotation"].T @ updated["rotation"])
                        updated["raise_rotation"] = updated["home_rotation"] @ rotation_exp(0.5 * delta)
                    target.clear()
                    target.update(updated)
                    shelf_front = np.asarray(placement["position"], dtype=float) + target["opening_normal"] * SHELF_FRONT_OFFSET_M
                    front_coordinate = float(np.dot(shelf_front, target["opening_normal"]))
                    summary["target"] = target
                    return fused

                def public_rgbd_measurement(measurement):
                    return {key: value for key, value in measurement.items() if key != "mask"}

                def validated_prescan_measurement():
                    measurement = (scene_map or {}).get("books", {}).get(item["name"], {}).get("measurement")
                    if (
                        summary["environment_map"].get("target_measurement_applied")
                        and measurement is not None
                        and abs(float(measurement.get("plane_normal_difference_deg", 180.0))) <= 5.0
                    ):
                        return measurement
                    return None

                def title_camera_measurement(data, source):
                    height, width = data["rgb"].shape[:2]
                    focal_length = sensor_config["external_focal_length_mm"] if source == "shelf" else sensor_config["down_rgbd"]["focal_length_mm"]
                    fx, fy, cx, cy = intrinsics_from_config(sensor_config, width, height, focal_length)
                    mask = np.zeros((height, width), dtype=bool)
                    roi = [0, 0, 0, 0]
                    pixel_center = np.array([-1.0, -1.0])
                    spine = target["center_world"] + target["opening_normal"] * (item["depth"] / 2.0)
                    camera_point = (np.linalg.inv(data["camera_world"]) @ np.append(spine, 1.0))[:3]
                    visible = False
                    point_count = 0
                    if camera_point[2] > 0.02:
                        pixel_center = project_point(camera_point, fx, fy, cx, cy)
                        half_u = max(4, int(fx * max(item["width"] / 2.0, 0.015) / camera_point[2]))
                        half_v = max(8, int(fy * item["height"] * 0.55 / camera_point[2]))
                        u, v = np.rint(pixel_center).astype(int)
                        x0, x1 = max(0, u - half_u), min(width, u + half_u + 1)
                        y0, y1 = max(0, v - half_v), min(height, v + half_v + 1)
                        roi = [x0, y0, x1, y1]
                        if 0 <= u < width and 0 <= v < height and x0 < x1 and y0 < y1:
                            mask[y0:y1, x0:x1] = True
                            depth = np.asarray(data["depth"]).squeeze()
                            point_count = int(np.count_nonzero(mask & np.isfinite(depth) & (depth > 0.02)))
                            visible = point_count > 0
                    return {
                        "position": np.asarray(item["position"], dtype=float).copy(),
                        "yaw": float(item["yaw"]),
                        "normal_world": target["opening_normal"].copy(),
                        "mask": mask,
                        "roi": roi,
                        "pixel_center": pixel_center,
                        "point_count": point_count,
                        "camera_visible": visible,
                        "title": item["title"],
                        "book_id": item["book_id"],
                        "target_id": item["name"],
                        "instruction": target_instruction(item),
                        "identification_method": "instruction_title_to_target_id",
                        "ocr_used": False,
                        "camera_used_for_geometry": False,
                        "geometry_source": "scene_manifest_omniscient",
                    }

                def capture_alignment_measurement(source):
                    nonlocal shelf_rgbd_state, shelf_alignment_measurement, down_rgbd_measurement
                    nonlocal latest_down_rgbd, alignment_phase
                    measurement = None
                    if source == "shelf":
                        scan_book = (scene_map or {}).get("books", {}).get(item["name"], {})
                        preferred_rig = scan_book.get("best_rig") or TITLE_CAMERA_BY_BOOKSHELF[item["bookshelf"]]
                        attempts = []
                        deferred_measurement = None
                        for rig in dict.fromkeys([preferred_rig, *sensor_config["rigs"]]):
                            shelf_rgbd_state = refresh_shelf_rgbd(rig)
                            data = shelf_rgbd_state
                            focal_length = sensor_config["external_focal_length_mm"]
                            try:
                                if args.omniscient:
                                    candidate = title_camera_measurement(data, source)
                                    if not candidate["camera_visible"]:
                                        deferred_measurement = (rig, candidate, data)
                                        attempts.append({"rig": rig, "error": "书名目标不在有效相机视野内"})
                                        continue
                                    measurement = candidate
                                else:
                                    measurement = measure_book_alignment(
                                        data["rgb"], data["depth"], data["camera_world"],
                                        target, sensor_config, item, focal_length,
                                    )
                            except ValueError as error:
                                attempts.append({"rig": rig, "error": str(error)})
                                continue
                            break
                        if measurement is None and deferred_measurement is not None:
                            rig, measurement, data = deferred_measurement
                            shelf_rgbd_state = data
                        previous_recovery = summary.get("shelf_alignment_recovery", {})
                        summary["shelf_alignment_recovery"] = {
                            "preferred_rig": preferred_rig,
                            "selected_rig": rig if measurement is not None else None,
                            "deferred": measurement is None,
                            "retry_of_deferred": bool(previous_recovery.get("deferred", False)),
                            "attempts": attempts,
                        }
                        summary.setdefault("shelf_alignment_recovery_history", []).append(
                            summary["shelf_alignment_recovery"]
                        )
                        if measurement is None:
                            if validated_prescan_measurement() is not None:
                                alignment_phase = "prescan_rgbd"
                                summary["alignment_phase"] = alignment_phase
                            print(f"SHELF_RGBD_DEFERRED={item['name']} preserve_target_prior", flush=True)
                            return None
                    elif source == "down":
                        alignment_phase = "down_rgbd"
                        latest_down_rgbd = refresh_down_rgbd()
                        data = latest_down_rgbd
                        focal_length = sensor_config["down_rgbd"]["focal_length_mm"]
                    else:
                        raise ValueError(f"未知 RGB-D 来源: {source}")
                    try:
                        if measurement is None:
                            measurement = (
                                title_camera_measurement(data, source)
                                if args.omniscient else measure_book_alignment(
                                    data["rgb"], data["depth"], data["camera_world"],
                                    target, sensor_config, item, focal_length,
                                )
                            )
                    except ValueError as error:
                        if not args.no_images:
                            np.savez_compressed(
                                current_dir / f"{source}_rgbd_alignment_failed.npz",
                                rgb=data["rgb"], depth=data["depth"], camera_world=data["camera_world"],
                            )
                        if source == "down" and validated_prescan_measurement() is not None:
                            alignment_phase = "prescan_rgbd"
                            summary["alignment_phase"] = alignment_phase
                            summary.setdefault("rgbd_alignment", {})["down_deferred"] = {
                                "reason": str(error),
                                "coarse_alignment_source": "validated_static_scene_map",
                                "live_lidar_still_required": True,
                            }
                            summary.setdefault("sensor_data_errors", []).append({
                                "stage": "align", "frame": global_frame,
                                "error": f"down RGB-D deferred: {error}",
                            })
                            print(f"DOWN_RGBD_DEFERRED={item['name']} use_validated_prescan", flush=True)
                            return None
                        raise
                    measurement["source"] = source
                    if not args.no_images:
                        np.savez_compressed(
                            current_dir / f"{source}_rgbd_alignment.npz",
                            rgb=data["rgb"], depth=data["depth"], mask=measurement["mask"],
                            camera_world=data["camera_world"], position=measurement["position"],
                            normal_world=measurement["normal_world"],
                        )
                    if source == "shelf":
                        measurement["rig"] = rig
                        shelf_alignment_measurement = measurement
                        apply_alignment_target(measurement)
                        summary["rgbd_alignment"] = {"shelf": public_rgbd_measurement(measurement)}
                        summary["sensor_calibration"]["shelf"] = external_frame_report(scene_path, rig, data["camera_world"])
                        if (
                            summary["sensor_calibration"]["shelf"]["position_error_m"] > 0.001
                            or summary["sensor_calibration"]["shelf"]["rotation_error_deg"] > 0.5
                        ):
                            raise RuntimeError("书架 RGB-D 外参校验失败")
                        alignment_phase = "shelf_rgbd"
                    else:
                        down_rgbd_measurement = measurement
                        prescan_fused = False
                        if shelf_alignment_measurement is None:
                            summary.setdefault("rgbd_alignment", {})["down_unfused"] = public_rgbd_measurement(measurement)
                            apply_alignment_target(measurement)
                            shelf_alignment_measurement = capture_alignment_measurement("shelf")
                            if shelf_alignment_measurement is None:
                                shelf_alignment_measurement = validated_prescan_measurement()
                                if shelf_alignment_measurement is None:
                                    raise RuntimeError(
                                        "down RGB-D 已确认目标，但书架 RGB-D 重试仍无法完成联合对齐: "
                                        + json.dumps(json_value(summary["shelf_alignment_recovery"]), ensure_ascii=False)
                                    )
                                prescan_fused = True
                                summary["rgbd_alignment"]["shelf"] = public_rgbd_measurement(shelf_alignment_measurement)
                                summary["rgbd_alignment"]["shelf_source"] = "validated_static_scene_map"
                        fused = apply_alignment_target(shelf_alignment_measurement, measurement)
                        summary["rgbd_alignment"]["down"] = public_rgbd_measurement(measurement)
                        summary["rgbd_alignment"]["fused"] = fused
                        summary["sensor_calibration"]["hand"] = hand_frame_report(
                            scene_path,
                            usd_world(gripper_body, UsdGeom, Usd),
                            usd_world(down_camera["rtx"].prims[0], UsdGeom, Usd) @ np.diag([1.0, -1.0, -1.0, 1.0]),
                            usd_world(down_camera["rtx"].prims[0], UsdGeom, Usd),
                            down_optical_expected=data["camera_world"],
                            active_optical_aim=down_camera.get("active_optical_aim", False),
                        )
                        alignment_phase = "prescan_down_rgbd" if prescan_fused else "fused_rgbd"
                    summary["alignment_phase"] = "omniscient_title" if args.omniscient else alignment_phase
                    if args.omniscient:
                        summary["title_target_confirmation"] = {
                            key: measurement[key] for key in (
                                "title", "book_id", "target_id", "instruction", "identification_method",
                                "ocr_used", "camera_used_for_geometry", "camera_visible", "source",
                            )
                        }
                        summary["title_target_confirmation"]["geometry_source"] = "scene_manifest_omniscient"
                        print(
                            f"TITLE_TARGET={item['name']} title={item['title']} source={source} "
                            f"visible={measurement['camera_visible']} geometry=scene_manifest",
                            flush=True,
                        )
                    else:
                        print(
                            f"RGBD_ALIGN_SOURCE={source} points={measurement['point_count']} "
                            f"position={np.asarray(measurement['position']).tolist()} yaw={measurement['yaw']:.6f}",
                            flush=True,
                        )
                    return measurement

                def update_thickness_from_lidar():
                    nonlocal global_frame, current_contact_frame, latest_scans
                    for _ in range(8):
                        command_robot(targets.copy())
                        global_frame += 1
                        current_contact_frame = global_frame
                        step_world(force_render=True)
                    scans = refresh_lidar_scans()
                    attempt_index = len(summary.get("lidar_measurement_attempts", []))
                    attempt_filename = f"lidar_measurement_attempt_{attempt_index:02d}.npz"
                    np.savez_compressed(current_dir / "lidar_measurement.npz", **scans)
                    np.savez_compressed(current_dir / attempt_filename, **scans)
                    raw_scan_files = {}
                    for name, lidar in lidars.items():
                        raw = lidar.get("last_scan_raw")
                        if raw:
                            raw_scan_files[name] = f"lidar_raw_{name}_attempt_{attempt_index:02d}.npz"
                            np.savez_compressed(
                                current_dir / raw_scan_files[name], **raw,
                                sensor_world=usd_world(lidar["authoring"].prims[0], UsdGeom, Usd),
                            )
                    attempt_report = {
                        "attempt": attempt_index,
                        "scan_file": attempt_filename,
                        "raw_scan_files": raw_scan_files,
                        "target_center_world": target["center_world"].copy(),
                        "pregrasp_base": target["pregrasp_base"].copy(),
                        "target_rotation": target["rotation"].copy(),
                    }
                    summary.setdefault("lidar_measurement_attempts", []).append(attempt_report)
                    summary["lidar_measurement_capture"] = {
                        "attempt": attempt_index,
                        "point_counts": {name: len(points) for name, points in scans.items()},
                        "configured_standoff_m": target["lidar_spine_standoff_m"],
                        "gmo_metadata": {name: lidar.get("gmo_metadata", {}) for name, lidar in lidars.items()},
                        "sensor_frames_world": {
                            name: usd_world(lidar["authoring"].prims[0], UsdGeom, Usd)
                            for name, lidar in lidars.items()
                        },
                    }
                    try:
                        target_scans, target_association = target_scan_subset(scans, lidars, item["name"])
                        summary["lidar_measurement_capture"]["target_association"] = target_association
                        measurement = measure_spatial_book(
                            target_scans, target, item, sensor_config,
                            enforce_thickness=not args.omniscient,
                        )
                        if args.omniscient:
                            measurement["control_role"] = "alignment_assist_only_not_thickness_source"
                        summary["lidar_thickness_candidate"] = measurement
                        reconstruction = spatial_reconstruction_report(
                            target_scans, target, item, measurement,
                            privileged_geometry=args.omniscient,
                        )
                        summary["spatial_reconstruction"] = reconstruction
                        attempt_report["measurement"] = measurement
                    except (ValueError, RuntimeError) as error:
                        attempt_report["error"] = str(error)
                        raise
                    if not reconstruction["passed"] and not args.execute_infeasible:
                        raise RuntimeError(f"RGB-D 与 up 雷达空间重建不一致: {reconstruction}")
                    exact_width = float(item["width"])
                    selected_width = exact_width if args.omniscient else measurement["width_m"]
                    target["close_finger_position"] = selected_width / 2.0 - FINGER_CONTACT_OFFSET_M - GRIP_PRELOAD_PER_SIDE_M
                    target["preclose_finger_position"] = min(
                        0.0,
                        selected_width / 2.0 - FINGER_CONTACT_OFFSET_M + target["finger_surface_gap_m"],
                    )
                    target["thickness_measurement"] = privileged_thickness(item) if args.omniscient else {
                        "selected_width_m": selected_width,
                        "selected_source": f"up_high_precision_{sensor_config['lidar'].get('backend', 'rtx')}_lidar",
                        "manifest_width_m_for_post_test_error_only": exact_width,
                        "measurement_error_m_for_diagnostics_only": selected_width - exact_width,
                        "truth_fallback_used": False,
                        "validated": True,
                        "lidar": measurement,
                        "preclose_gap_per_side_m": target["finger_surface_gap_m"],
                        "target_opening_m": selected_width + 2.0 * target["finger_surface_gap_m"],
                    }
                    target["thickness_measurement"]["lidar"] = measurement
                    summary["thickness_measurement"] = target["thickness_measurement"]
                    print(
                        f"THICKNESS_SELECTED={selected_width:.6f} "
                        f"source={'scene_manifest' if args.omniscient else 'up_lidar'} "
                        f"grasp_depth={measurement['grasp_depth_m']:.6f}",
                        flush=True,
                    )
                    return target["thickness_measurement"]

                def update_thickness_with_recovery():
                    if args.execute_infeasible:
                        return update_thickness_from_lidar()
                    try:
                        return update_thickness_from_lidar()
                    except (ValueError, RuntimeError) as error:
                        initial_error = error
                    reports = [{
                        "success": False,
                        "pregrasp_base": target["pregrasp_base"].copy(),
                        "pregrasp_lift_offset_m": target.get("pregrasp_lift_offset_m", 0.0),
                        "error": str(initial_error),
                    }]
                    summary["lidar_pose_recoveries"] = reports
                    baseline = copy.deepcopy(target)
                    lateral_sign = -float(np.sign(target["pregrasp_base"] @ target["row_direction"])) or 1.0
                    offsets = lidar_observation_offsets(lateral_sign)
                    deadline = time.monotonic() + 4.0 * args.align_planning_timeout
                    verified = []
                    evaluated = 0
                    for offset_index, offset in enumerate(offsets):
                        if time.monotonic() >= deadline or len(verified) >= 2:
                            break
                        evaluated += 1
                        for pad_angles in (PRIMARY_PAD_ANGLES, EXTENDED_PAD_ANGLES):
                            if time.monotonic() >= deadline:
                                break
                            target.clear()
                            target.update(copy.deepcopy(baseline))
                            report = {
                                "success": False,
                                "offset_index": offset_index,
                                "extension_m": offset[0],
                                "lateral_offset_m": offset[1],
                                "lift_offset_m": offset[2],
                                "pad_rotation_options_deg": [math.degrees(angle) for angle in pad_angles],
                            }
                            reports.append(report)
                            try:
                                plan_align(
                                    targets[arm_indices].copy(), pad_angles=pad_angles,
                                    deadline=min(deadline, time.monotonic() + args.align_planning_timeout),
                                    observation_recovery=True, observation_offsets=(offset,),
                                )
                                cartesian_stage(
                                    "align", target["pregrasp_base"], target["rotation"], 0.0,
                                    record_completion=False,
                                )
                                require_axis_alignment("align")
                                measurement = update_thickness_from_lidar()
                            except (ValueError, RuntimeError) as error:
                                report.update({
                                    "pregrasp_base": target["pregrasp_base"].copy(),
                                    "pregrasp_lift_offset_m": target.get("pregrasp_lift_offset_m", 0.0),
                                    "error": str(error),
                                })
                                continue
                            report.update({
                                "success": True,
                                "pregrasp_base": target["pregrasp_base"].copy(),
                                "pregrasp_distance_m": target["pregrasp_distance_m"],
                                "pregrasp_lateral_offset_m": target.get("pregrasp_lateral_offset_m", 0.0),
                                "pregrasp_lift_offset_m": target.get("pregrasp_lift_offset_m", 0.0),
                                "path_selection": copy.deepcopy(summary["alignment_planning"]["path_selection"]),
                                "spatial_reconstruction_passed": summary["spatial_reconstruction"]["passed"],
                                "measured_width_m": measurement["selected_width_m"],
                            })
                            verified.append({
                                "target": copy.deepcopy(target),
                                "alignment_planning": copy.deepcopy(summary["alignment_planning"]),
                                "measurement": copy.deepcopy(measurement),
                                "report": report,
                            })
                            break
                    verified.sort(key=lambda candidate: (
                        candidate["alignment_planning"]["path_selection"]["path_score"],
                        candidate["alignment_planning"]["path_selection"]["tcp_path_length_m"],
                        candidate["alignment_planning"]["path_selection"]["max_joint_step_rad"],
                    ))
                    selection_errors = []
                    for candidate in verified:
                        target.clear()
                        target.update(copy.deepcopy(candidate["target"]))
                        summary["alignment_planning"] = copy.deepcopy(candidate["alignment_planning"])
                        candidate["report"]["selected"] = False
                        try:
                            cartesian_stage(
                                "align", target["pregrasp_base"], target["rotation"], 0.0,
                                record_completion=False,
                            )
                            require_axis_alignment("align")
                            measurement = update_thickness_from_lidar()
                        except (ValueError, RuntimeError) as error:
                            candidate["report"]["reacquisition_error"] = str(error)
                            selection_errors.append(str(error))
                            continue
                        candidate["report"]["selected"] = True
                        summary["lidar_observation_selection"] = {
                            "candidate_count": len(offsets),
                            "evaluated_candidate_count": evaluated,
                            "verified_candidate_count": len(verified),
                            "planning_time_budget_s": 4.0 * args.align_planning_timeout,
                            "selection_scope": "up_to_two_verified_observation_poses",
                            "ranking": [
                                {
                                    "offset_index": item["report"]["offset_index"],
                                    "lift_offset_m": item["report"]["pregrasp_lift_offset_m"],
                                    "path_score": item["alignment_planning"]["path_selection"]["path_score"],
                                    "tcp_path_length_m": item["alignment_planning"]["path_selection"]["tcp_path_length_m"],
                                    "max_joint_step_rad": item["alignment_planning"]["path_selection"]["max_joint_step_rad"],
                                }
                                for item in verified
                            ],
                            "selected_offset_index": candidate["report"]["offset_index"],
                            "selected_pregrasp_base": target["pregrasp_base"].copy(),
                            "selected_pregrasp_lift_offset_m": target.get("pregrasp_lift_offset_m", 0.0),
                            "selected_path_score": candidate["alignment_planning"]["path_selection"]["path_score"],
                            "reacquired_at_actual_sensor_pose": True,
                            "spatial_reconstruction_passed": summary["spatial_reconstruction"]["passed"],
                            "selection_errors": selection_errors,
                        }
                        summary["lidar_pose_recoveries"] = json_value(reports)
                        print(
                            f"LIDAR_POSE_RECOVERY_PASS={item['name']} "
                            f"offset_index={candidate['report']['offset_index']} "
                            f"score={candidate['alignment_planning']['path_selection']['path_score']:.6f}",
                            flush=True,
                        )
                        return measurement
                    target.clear()
                    target.update(baseline)
                    summary["lidar_observation_selection"] = {
                        "candidate_count": len(offsets),
                        "evaluated_candidate_count": evaluated,
                        "verified_candidate_count": len(verified),
                        "selection_errors": selection_errors,
                    }
                    raise RuntimeError(
                        "up 雷达多次预抓取位置观测均未通过: "
                        + json.dumps(json_value(reports), ensure_ascii=False)
                    ) from initial_error

                def is_shelf_body(path):
                    return Path(path).name.startswith("bookshelf") or item["bookshelf"] in path

                def is_other_book_body(path):
                    return any(part in collision.book_names and part != item["name"] for part in Path(path).parts)

                def significant_contact(contact):
                    separation = contact["separation_m"]
                    return (
                        np.isfinite(separation) and separation < -external_penetration_tolerance
                    ) or abs(contact["normal_force_n"]) > 1e-9

                def post_extract_clearance_valid():
                    return bool(
                        shelf_exit_detected
                        and observed_book_shelf_clearance >= -POST_EXTRACT_PENETRATION_TOLERANCE_M
                        and observed_book_neighbor_clearance >= -POST_EXTRACT_PENETRATION_TOLERANCE_M
                        and observed_arm_shelf_clearance >= -POST_EXTRACT_PENETRATION_TOLERANCE_M
                        and not summary.get("post_extract_physx_shelf_contacts")
                        and not summary.get("post_extract_physx_neighbor_contacts")
                        and not summary.get("post_extract_physx_arm_shelf_contacts")
                    )

                def require_post_extract_clearance(stage_name, enforce_workspace=True, workspace_radius_limit=None):
                    nonlocal observed_book_shelf_clearance, observed_book_neighbor_clearance, observed_arm_shelf_clearance
                    action = robot.get_joint_positions()[action_indices]
                    collision.require_book_clearance(action, measured=True)
                    if not shelf_exit_detected:
                        return
                    record_book_workspace(stage_name)
                    arm_radius = collision.arm_radial_max(action)
                    previous_radius = summary.setdefault("arm_workspace_max_radius_m", {}).get(stage_name, 0.0)
                    summary["arm_workspace_max_radius_m"][stage_name] = max(previous_radius, arm_radius)
                    radius_limit = WORKSPACE_RADIUS_M + 0.002 if workspace_radius_limit is None else workspace_radius_limit
                    if enforce_workspace and not (args.kinematic and stage_name == "extract") and arm_radius > radius_limit and not args.execute_infeasible:
                        raise RuntimeError(f"{stage_name} 抽出后机械臂超出允许的工作空间边界: radius={arm_radius:.6f}, limit={radius_limit:.6f}")
                    book_shelf_clearance = collision.book_shelf_clearance(action, item["name"])
                    book_neighbor_clearance = collision.book_neighbor_clearance(action, item["name"])
                    book_clearance = min(book_shelf_clearance, book_neighbor_clearance)
                    arm_clearance = collision.arm_shelf_clearance(action)
                    observed_book_shelf_clearance = min(observed_book_shelf_clearance, book_shelf_clearance)
                    observed_book_neighbor_clearance = min(observed_book_neighbor_clearance, book_neighbor_clearance)
                    observed_arm_shelf_clearance = min(observed_arm_shelf_clearance, arm_clearance)
                    all_shelf_contacts = [
                        contact for contact in contact_vectors(latest_book_frame)
                        if any(is_shelf_body(contact[body]) for body in ("body0", "body1"))
                    ]
                    all_neighbor_contacts = [
                        contact for contact in contact_vectors(latest_book_frame)
                        if any(is_other_book_body(contact[body]) for body in ("body0", "body1"))
                    ]
                    all_arm_shelf_contacts = [
                        contact for contact in latest_arm_contacts
                        if any(is_shelf_body(contact[body]) for body in ("body0", "body1"))
                    ]
                    if all_shelf_contacts or all_neighbor_contacts or all_arm_shelf_contacts:
                        summary.setdefault("post_extract_shelf_contact_events", []).extend(all_shelf_contacts)
                        summary.setdefault("post_extract_neighbor_contact_events", []).extend(all_neighbor_contacts)
                        summary.setdefault("post_extract_arm_shelf_contact_events", []).extend(all_arm_shelf_contacts)
                        summary.setdefault("post_extract_first_contact_diagnostics", {
                            "stage": stage_name,
                            "frame": global_frame,
                            "book_contacts": all_shelf_contacts,
                            "neighbor_contacts": all_neighbor_contacts,
                            "arm_contacts": all_arm_shelf_contacts,
                        })
                    shelf_contacts = [contact for contact in all_shelf_contacts if significant_contact(contact)]
                    neighbor_contacts = [contact for contact in all_neighbor_contacts if significant_contact(contact)]
                    arm_shelf_contacts = [contact for contact in all_arm_shelf_contacts if significant_contact(contact)]
                    if shelf_contacts:
                        summary.setdefault("post_extract_physx_shelf_contacts", []).extend(shelf_contacts)
                    if neighbor_contacts:
                        summary.setdefault("post_extract_physx_neighbor_contacts", []).extend(neighbor_contacts)
                    if arm_shelf_contacts:
                        summary.setdefault("post_extract_physx_arm_shelf_contacts", []).extend(arm_shelf_contacts)
                    summary["post_extract_contact_filter"] = {
                        "max_penetration_m": external_penetration_tolerance,
                        "geometry_penetration_tolerance_m": POST_EXTRACT_PENETRATION_TOLERANCE_M,
                        "planning_clearance_min_m": POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
                        "separation_source": "global_physx_contact_events",
                        "sensor_separation_unavailable_not_assumed_zero": True,
                        "zero_force_broad_phase_events_retained": True,
                        "all_contact_events_retained": True,
                        "neighbor_books_included": True,
                    }
                    if not post_extract_clearance_valid() and not args.execute_infeasible:
                        summary["post_extract_collision"] = {
                            "stage": stage_name,
                            "frame": global_frame,
                            "book_shelf_clearance_m": book_shelf_clearance,
                            "book_neighbor_clearance_m": book_neighbor_clearance,
                            "arm_shelf_clearance_m": arm_clearance,
                            "physx_contacts": shelf_contacts,
                            "physx_neighbor_contacts": neighbor_contacts,
                            "physx_arm_contacts": arm_shelf_contacts,
                        }
                        raise RuntimeError(
                            f"{stage_name} 离架后禁碰失败: book_shelf={book_shelf_clearance:.6f}, "
                            f"book_neighbor={book_neighbor_clearance:.6f}, arm_shelf={arm_clearance:.6f}, "
                            f"book_contacts={len(shelf_contacts)}, neighbor_contacts={len(neighbor_contacts)}, "
                            f"arm_contacts={len(arm_shelf_contacts)}"
                        )

                def book_workspace_radius():
                    corners = book_corners(usd_world(book_prim, UsdGeom, Usd), item)
                    return radial_bounds(corners)[1]

                def record_book_workspace(stage_name):
                    maximum = book_workspace_radius()
                    previous = summary.setdefault("book_workspace_max_radius_m", {}).get(stage_name, 0.0)
                    summary["book_workspace_max_radius_m"][stage_name] = max(previous, maximum)

                def locked_book_poses(actions):
                    constraint = summary["constraint_assist"]
                    tcp_to_book = np.linalg.inv(np.asarray(constraint["tcp_world_at_lock"], dtype=float)) @ np.asarray(
                        constraint["book_world_at_lock"], dtype=float,
                    )
                    return kinematics.poses(np.atleast_2d(actions)[:, :7]) @ tcp_to_book

                def plan_free_exit(start, finger, previous, executed, deadline):
                    plan = extraction_planner.plan(
                        start, finger, previous=previous, executed=executed,
                        already_out=shelf_exit_detected, deadline=deadline,
                        recovery_seed=(diffusion_seed("extract", target["extract_base"], target["contact_rotation"])
                                       if previous is None else None),
                    )
                    end = kinematics.pose(plan["actions"][-1, :7])
                    target["extract_base"] = end[:3, 3].copy()
                    target["retreat_base"] = end[:3, 3].copy()
                    target["extract_rotation"] = end[:3, :3].copy()
                    target["active_tcp_base"] = end[:3, 3].copy()
                    target["active_rotation"] = end[:3, :3].copy()
                    if plan["selection"]["planner"] != "verified_suffix":
                        summary["free_extraction"]["plans"].append(plan["selection"])
                        print(f"FREE_EXIT_PLAN={item['name']} {plan['selection']}", flush=True)
                    return plan

                def check_free_exit_frame(action):
                    pose = usd_world(book_prim, UsdGeom, Usd)
                    rear = float(rear_distances(pose, item, target["opening_normal"], front_coordinate)[0])
                    shelf = collision.book_shelf_clearance(action, item["name"])
                    neighbor = collision.book_neighbor_clearance(action, item["name"])
                    report = summary["free_extraction"]
                    for key, value in (("shelf_min_m", shelf), ("neighbor_min_m", neighbor)):
                        if np.isfinite(value):
                            report[key] = min(report.get(key, value), value)
                    if (min(shelf, neighbor) < -POST_EXTRACT_PENETRATION_TOLERANCE_M
                            or (shelf_exit_detected and rear < -1e-6)):
                        raise RuntimeError(f"抽书实测碰撞或重新入架: shelf={shelf}, neighbor={neighbor}, rear={rear}")
                    return rear

                def extraction_path_metrics(actions, allow_workspace_entry=False):
                    if not args.kinematic or not summary.get("constraint_assist"):
                        return True, {}
                    book_poses = locked_book_poses(actions)
                    rear_clearance = np.asarray([
                        float((book_corners(pose, item) @ target["opening_normal"]).min()) - front_coordinate
                        for pose in book_poses
                    ])
                    exit_indices = np.flatnonzero(rear_clearance >= 0.0)
                    arm_radii = collision.arm_radial_max(actions)
                    metrics = {
                        "endpoint_arm_max_radius_m": float(arm_radii[-1]),
                        "post_exit_arm_max_radius_m": None,
                        "book_rear_beyond_shelf_front_m": float(rear_clearance[-1]),
                        "book_exit_achieved": bool(len(exit_indices)),
                        "book_obstacle_clearance_min_m": None,
                        "workspace_entry_recovery": bool(allow_workspace_entry),
                    }
                    if not len(exit_indices):
                        return False, metrics
                    first_exit = int(exit_indices[0])
                    after_exit = actions[first_exit:]
                    after_exit_book_poses = book_poses[first_exit:]
                    shelf_clearance = collision.book_shelf_clearance(after_exit, item["name"], after_exit_book_poses)
                    neighbor_clearance = collision.book_neighbor_clearance(after_exit, item["name"], after_exit_book_poses)
                    book_clearance = float(np.minimum(shelf_clearance, neighbor_clearance).min())
                    post_exit_radius = float(arm_radii[first_exit:].max())
                    metrics.update({
                        "post_exit_arm_max_radius_m": post_exit_radius,
                        "book_obstacle_clearance_min_m": book_clearance,
                        "book_shelf_clearance_min_m": float(shelf_clearance.min()),
                        "book_neighbor_clearance_min_m": float(neighbor_clearance.min()),
                    })
                    valid = (
                        rear_clearance[-1] >= 0.0
                        and book_clearance >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                        and arm_radii[-1] <= WORKSPACE_RADIUS_M + 1e-9
                        and (allow_workspace_entry or post_exit_radius <= WORKSPACE_RADIUS_M + 1e-9)
                    )
                    return bool(valid), metrics

                def plan_extract_workspace_recovery(start_action, desired_position, desired_rotation, finger, deadline):
                    central_sign = -float(np.sign(np.dot(desired_position, target["row_direction"]))) or 1.0
                    offsets = [
                        central_sign * sign * distance
                        for distance in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)
                        for sign in (1.0, -1.0)
                    ]
                    report = {
                        "initial_goal_base": np.asarray(desired_position).copy(),
                        "initial_arm_max_radius_m": collision.arm_radial_max(start_action),
                        "shelf_exit_detected": shelf_exit_detected,
                        "attempts": [],
                    }
                    allow_workspace_entry = report["initial_arm_max_radius_m"] > WORKSPACE_RADIUS_M
                    position_tolerance, orientation_tolerance = solver_tolerances("extract")
                    attempts = [(offset, 0.0) for offset in offsets]
                    attempts.extend(
                        (offset, pad_angle)
                        for pad_angle in (
                            math.pi / 4.0, -math.pi / 4.0,
                            math.pi / 6.0, -math.pi / 6.0,
                            math.pi / 3.0, -math.pi / 3.0,
                            math.pi / 2.0, -math.pi / 2.0,
                        )
                        for offset in offsets
                    )
                    for index, (offset, pad_angle) in enumerate(attempts):
                        if time.monotonic() >= deadline:
                            report["deadline_reached"] = True
                            break
                        delta = target["row_direction"] * offset
                        candidate_goal = np.asarray(desired_position, dtype=float) + delta
                        candidate_rotation = desired_rotation @ rotation_exp(np.array([0.0, pad_angle, 0.0]))
                        try:
                            plan = plan_joint_space_recovery(
                                kinematics, collision, start_action, candidate_goal, candidate_rotation, finger,
                                target_id=item["name"],
                                self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                environment_clearance_min=environment_collision_tolerance,
                                angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
                                path_validator=lambda path: extraction_path_metrics(path, allow_workspace_entry),
                                seed=args.seed + index, deadline=deadline,
                            )
                        except ValueError as error:
                            joint_error = str(error)
                            plan = None
                        if plan is None:
                            try:
                                plan = plan_cartesian_path(
                                    kinematics, collision, start_action,
                                    candidate_goal, candidate_rotation, finger,
                                    minimum_steps=1,
                                    cartesian_step=args.cartesian_step,
                                    rotation_step=CARTESIAN_ROTATION_STEP_RAD,
                                    angular_step=JOINT_ROTATION_STEP_RAD,
                                    lift_step=LIFT_TRANSLATION_STEP_M,
                                    position_tolerance=position_tolerance,
                                    orientation_tolerance=orientation_tolerance,
                                    target_id=item["name"],
                                    self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                    environment_clearance_min=environment_collision_tolerance,
                                    seed=args.seed + global_frame + 1000 * (index + 1),
                                    variants=8,
                                    joint_space_first=True,
                                    arm_radius_max=WORKSPACE_RADIUS_M,
                                    path_validator=lambda path: extraction_path_metrics(path, allow_workspace_entry),
                                    deadline=min(deadline, time.monotonic() + 15.0),
                                )
                            except ValueError as error:
                                report["attempts"].append({
                                    "offset_m": offset, "pad_angle_rad": pad_angle,
                                    "joint_space_error": str(joint_error), "cartesian_error": str(error),
                                })
                                continue
                        target["extract_base"] = candidate_goal.copy()
                        target["retreat_base"] = candidate_goal.copy()
                        target["active_tcp_base"] = candidate_goal.copy()
                        target["active_rotation"] = candidate_rotation.copy()
                        target["extract_rotation"] = candidate_rotation.copy()
                        target["extracted_book_center_world"] = np.asarray(
                            target["extracted_book_center_world"], dtype=float,
                        ) + delta
                        report.update({
                            "success": True, "offset_m": offset, "pad_angle_rad": pad_angle,
                            "goal_base": candidate_goal.copy(), "goal_rotation": candidate_rotation.copy(),
                            "selection": plan["selection"], "contact_base_unchanged": True,
                        })
                        plan["goal_position"] = candidate_goal.copy()
                        plan["goal_rotation"] = candidate_rotation.copy()
                        summary.setdefault("extract_workspace_recoveries", []).append(report)
                        print(
                            f"EXTRACT_WORKSPACE_RECOVERY_PASS={item['name']} offset={offset:.4f} "
                            f"pad_angle={math.degrees(pad_angle):.2f}deg", flush=True,
                        )
                        return plan
                    report["success"] = False
                    summary.setdefault("extract_workspace_recoveries", []).append(report)
                    raise ValueError("extract 的侧向圆柱恢复均未找到完整可行路径")

                def mark_shelf_exit_if_released():
                    nonlocal current_contact_frame, shelf_exit_detected
                    if shelf_exit_detected or not summary.get("constraint_assist"):
                        return
                    book_pose = usd_world(book_prim, UsdGeom, Usd)
                    corners = book_corners(book_pose, item)
                    clearance = float((corners @ target["opening_normal"]).min()) - front_coordinate
                    if clearance < 0.0:
                        return
                    remaining_contacts = [] if args.kinematic else [
                        contact for contact in contact_vectors(latest_book_frame)
                        if any(is_shelf_body(contact[body]) for body in ("body0", "body1"))
                    ]
                    if remaining_contacts:
                        return
                    if args.kinematic:
                        book_shelf_clearance = collision.book_shelf_clearance(
                            robot.get_joint_positions()[action_indices], item["name"],
                        )
                        if book_shelf_clearance < POST_EXTRACT_SHELF_CLEARANCE_MIN_M:
                            return
                    shelf_exit_detected = True
                    reset_force_baseline(clearance)
                    summary["constraint_assist"]["shelf_exit"] = {
                        "frame": current_contact_frame,
                        "rear_beyond_shelf_front_m": clearance,
                        "book_pose": book_pose,
                        "detection_mode": "rearmost_corner_and_geometry_clearance" if args.kinematic else "rearmost_corner_clearance_and_no_physx_shelf_contact",
                        "collision_geometry_preserved": True,
                        "arm_and_neighbor_collisions_preserved": True,
                    }
                    print(
                        f"SHELF_EXIT_DETECTED frame={current_contact_frame} rear_clearance={clearance:.6f}",
                        flush=True,
                    )

                def hold_after_shelf_exit():
                    nonlocal global_frame, current_contact_frame
                    if not shelf_exit_detected:
                        return
                    targets[:] = robot.get_joint_positions()
                    for _ in range(2):
                        command_robot(targets.copy())
                        global_frame += 1
                        current_contact_frame = global_frame
                        step_world(force_render=True)
                        require_post_extract_clearance("extract")
                        record("extract", global_frame)

                def solver_tolerances(stage_name):
                    if stage_name == "align":
                        return pregrasp_position_tolerance, pregrasp_parallelism_tolerance
                    if stage_name == "move_to_aim":
                        return 0.003, FINE_PARALLEL_SOLVE_RAD
                    if stage_name == "insert":
                        return 0.5 * INSERTION_DEPTH_TOLERANCE_M, FINE_PARALLEL_SOLVE_RAD
                    if stage_name == "close":
                        return (0.0002 if args.tolerance_profile == "visual" else 0.005), FINE_PARALLEL_SOLVE_RAD
                    if stage_name == "extract":
                        return 0.008, math.radians(1.0)
                    if stage_name in ("prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"):
                        return (
                            tolerances["cartesian_position_m"],
                            math.radians(min(5.0, tolerances["cartesian_rotation_deg"])),
                        )
                    return 0.005, math.radians(2.0)

                def cartesian_segment(stage_name, desired_position, desired_rotation, finger, exclude_target=False, enforce_arm_cylinder=False, record_completion=True, require_endpoint=True, receding=True, previous_path=None, previous_executed=0):
                    nonlocal global_frame, current_contact_frame, current_contact_stage, observed_self_clearance, observed_environment_clearance
                    nonlocal extraction_workspace_reached
                    current_contact_stage = stage_name
                    if stage_name == "align":
                        stage_yaw_anchors.setdefault(stage_name, float(robot.get_joint_positions()[arm_indices][1]))
                    print(f"STAGE_START={item['name']}/{stage_name}", flush=True)
                    if args.status_file is not None:
                        write_json(args.status_file, {
                            "target_id": item["name"], "episode_index": episode_index + episode_offset,
                            "stage": stage_name, "physics_frame": global_frame,
                            "recorded_step": record_index, "completed_stages": summary["completed_stages"], "status": "running",
                        })
                    start_action = robot.get_joint_positions()[action_indices].copy()
                    position_tolerance, orientation_tolerance = solver_tolerances(stage_name)
                    segment_deadline = time.monotonic() + min(
                        args.align_planning_timeout, 90.0 if stage_name == "extract" else args.align_planning_timeout,
                    )
                    try:
                        if stage_name == "extract" and extraction_planner is not None:
                            plan = plan_free_exit(start_action, finger, previous_path, previous_executed, segment_deadline)
                            desired_position = target["extract_base"]
                            desired_rotation = target["extract_rotation"]
                        else:
                            recovery_goal = None
                            if stage_name in ("move_to_aim", "insert") and previous_executed == 0:
                                guess = diffusion_seed(stage_name, desired_position, desired_rotation)
                                if guess is not None:
                                    try:
                                        recovery_goal = continuous_ik(
                                            kinematics, guess, desired_position, desired_rotation,
                                            position_tolerance, orientation_tolerance, deadline=segment_deadline)
                                    except ValueError:
                                        pass
                            plan = plan_cartesian_path(
                                kinematics, collision, start_action,
                                desired_position, desired_rotation, finger,
                                minimum_steps=1,
                                cartesian_step=args.cartesian_step,
                                rotation_step=CARTESIAN_ROTATION_STEP_RAD,
                                angular_step=JOINT_ROTATION_STEP_RAD,
                                lift_step=LIFT_TRANSLATION_STEP_M,
                                position_tolerance=position_tolerance,
                                orientation_tolerance=orientation_tolerance,
                                target_id=item["name"] if exclude_target else None,
                                self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                environment_clearance_min=environment_collision_tolerance,
                                seed=target.get("approach_seed", args.seed + global_frame) if stage_name in ("move_to_aim", "insert") else args.seed + global_frame,
                                variants=8 if stage_name == "extract" else 3,
                                joint_space_first=recovery_goal is not None or (stage_name == "extract" and previous_path is None),
                                preferred_endpoint=recovery_goal,
                                previous_path=previous_path,
                                previous_executed=previous_executed,
                                approach_recovery_axis=(
                                    target["approach"]
                                    if stage_name == "move_to_aim" and args.kinematic and args.ik_recovery else None
                                ),
                                parallelism_max_rad=(
                                    current_grasp_tolerance()
                                    if stage_name in ("move_to_aim", "confirm_hold", "insert", "close")
                                    else None
                                ),
                                arm_radius_max=WORKSPACE_RADIUS_M if stage_name == "extract" else None,
                                path_validator=(
                                    lambda path: extraction_path_metrics(
                                        path, collision.arm_radial_max(start_action) > WORKSPACE_RADIUS_M,
                                    )
                                ) if stage_name == "extract" else None,
                                deadline=segment_deadline,
                                base_yaw_reference=stage_yaw_anchors.get(stage_name) if stage_name == "align" else None,
                                max_base_yaw_delta=MAX_STAGE_YAW_TRAVEL_RAD if stage_name == "align" else None,
                            )
                    except ValueError as error:
                        if stage_name == "align" and target.get("align_goal_arm") is not None and not args.execute_infeasible:
                            summary.setdefault("alignment_rrt_initial_errors", []).append(str(error))
                            goal_action = np.append(
                                nearest_arm_branch(kinematics, start_action[:7], target["align_goal_arm"]), finger,
                            )
                            plan = plan_joint_rrt_path(
                                kinematics, collision, start_action, goal_action,
                                target_id=item["name"] if exclude_target else None,
                                self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                environment_clearance_min=environment_collision_tolerance,
                                angular_step=JOINT_ROTATION_STEP_RAD,
                                lift_step=LIFT_TRANSLATION_STEP_M,
                                seed=args.seed + global_frame,
                                path_validator=(
                                    lambda path: base_yaw_path_metrics(
                                        path, stage_yaw_anchors[stage_name], MAX_STAGE_YAW_TRAVEL_RAD,
                                    )["base_yaw_path_valid"]
                                ) if stage_name == "align" else None,
                                deadline=segment_deadline,
                            )
                            summary.setdefault("alignment_rrt_paths", []).append({
                                "stage": stage_name, "frame": global_frame, **plan["selection"],
                            })
                        elif stage_name == "extract" and extraction_planner is None and not args.execute_infeasible:
                            summary.setdefault("extract_workspace_recovery_initial_errors", []).append(str(error))
                            plan = plan_extract_workspace_recovery(
                                start_action, desired_position, desired_rotation, finger,
                                deadline=time.monotonic() + min(args.align_planning_timeout, 240.0),
                            )
                            desired_position = plan["goal_position"]
                            desired_rotation = plan["goal_rotation"]
                        else:
                            raise
                    full_path = plan["actions"]
                    planned_steps = len(full_path) - 1
                    steps = min(planned_steps, args.replan_execute)
                    summary["receding_horizon"]["planned_paths"].append({
                        "stage": stage_name, "frame": global_frame,
                        "execution_frames": steps,
                        **plan["selection"],
                        "candidate_count": len(plan.get("candidates", [plan["selection"]])),
                        "full_path_to_goal": plan["full_path_to_goal"],
                    })
                    print(
                        f"FULL_PATH_PLAN stage={stage_name} frames={planned_steps} execute={steps} "
                        f"score={plan['selection']['path_score']:.6f} "
                        f"tcp_length={plan['selection']['tcp_path_length_m']:.6f} "
                        f"max_joint_step={plan['selection']['max_joint_step_rad']:.6f}", flush=True,
                    )
                    stage_parallelism_max = 0.0
                    parallelism_violation_streak = 0
                    max_parallelism_violation_streak = 0
                    for local_frame in range(1, steps + 1):
                        progress = local_frame / planned_steps
                        q = full_path[local_frame, :7].copy()
                        controlled_finger = nominal_finger_command(stage_name, full_path[local_frame, -1])
                        targets[arm_indices] = q
                        targets[dof_indices["finger_left_joint"]] = controlled_finger
                        targets[dof_indices["finger_right_joint"]] = controlled_finger
                        following = (full_path[local_frame + 1]
                                     if stage_name == "extract" and local_frame < planned_steps else None)
                        command_robot(targets.copy(), extract_following=following)
                        global_frame += 1
                        current_contact_frame = global_frame
                        step_world(force_render=local_frame == steps)
                        require_post_extract_clearance(stage_name, enforce_arm_cylinder)
                        if global_frame == 1:
                            print(f"DRIVE_FIRST_COMMAND={{'joint_positions': {targets.tolist()}, 'velocity_mode': 'finite_difference'}}", flush=True)
                            print(f"DRIVE_FIRST_POSITIONS={robot.get_joint_positions().tolist()}", flush=True)
                            print(f"DRIVE_FIRST_EFFORTS={robot.get_measured_joint_efforts().tolist()}", flush=True)
                        if stage_name == "extract" and extraction_planner is not None:
                            rear = check_free_exit_frame(robot.get_joint_positions()[action_indices])
                        if stage_name == "extract":
                            mark_shelf_exit_if_released()
                        extract_finished = False
                        if stage_name == "extract" and shelf_exit_detected:
                            actual_action = robot.get_joint_positions()[action_indices]
                            extract_arm_radius = collision.arm_radial_max(actual_action)
                            extract_finished = extract_arm_radius <= WORKSPACE_RADIUS_M + 0.002
                            if extraction_planner is not None:
                                extract_finished = extract_finished and rear >= EXIT_MARGIN_M and local_frame == planned_steps
                            if extract_finished:
                                extraction_workspace_reached = True
                                summary["extraction_workspace_reached"] = True
                                summary["extraction_workspace_check"] = {
                                    "frame": global_frame,
                                    "arm_max_radius_m": extract_arm_radius,
                                    "radius_limit_m": WORKSPACE_RADIUS_M + 0.002,
                                    "shelf_exit_detected": True,
                                }
                        if global_frame % 5 == 0 or local_frame == steps or extract_finished:
                            actual_action = robot.get_joint_positions()[action_indices]
                            actual_rotation = kinematics.pose(actual_action[:7])[:3, :3]
                            current_parallelism = current_grasp_parallelism(actual_action, desired_rotation)
                            stage_parallelism_max = max(stage_parallelism_max, current_parallelism)
                            tolerance = current_grasp_tolerance()
                            if current_parallelism > tolerance and stage_name != "align":
                                if summary.get("constraint_assist") and "first_violation_contacts" not in summary["constraint_assist"]:
                                    contacts = []
                                    summary["constraint_assist"]["first_violation_contacts"] = contacts
                                    print(f"CONSTRAINT_CONTACTS={json.dumps(json_value(contacts), ensure_ascii=False)}", flush=True)
                                parallelism_violation_streak += 1
                                max_parallelism_violation_streak = max(max_parallelism_violation_streak, parallelism_violation_streak)
                                if not args.execute_infeasible and (
                                    current_parallelism > max(math.radians(2.0), 2.0 * tolerance) or parallelism_violation_streak >= 6
                                ):
                                    raise RuntimeError(
                                        f"{stage_name} 接触中夹爪姿态持续偏转: {math.degrees(current_parallelism):.4f} deg"
                                    )
                            else:
                                parallelism_violation_streak = 0
                            self_clearance, environment_clearance = collision.clearance_components(
                                actual_action, item["name"] if exclude_target else None,
                            )
                            observed_self_clearance = min(observed_self_clearance, self_clearance)
                            observed_environment_clearance = min(observed_environment_clearance, environment_clearance)
                            if not args.execute_infeasible and (
                                self_clearance < SELF_COLLISION_TOLERANCE_M
                                or environment_clearance < environment_collision_tolerance
                            ):
                                summary["planning_worst_pairs"] = collision.worst_pairs(
                                    actual_action, item["name"] if exclude_target else None
                                )
                                summary["planning_worst_action"] = actual_action
                                raise RuntimeError(
                                    f"{stage_name} 碰撞: self={self_clearance:.6f}, "
                                    f"environment={environment_clearance:.6f}"
                                )
                            if enforce_arm_cylinder:
                                radius = collision.arm_radial_max(actual_action)
                                if radius > WORKSPACE_RADIUS_M + 0.002 and not (args.kinematic and stage_name == "extract") and not args.execute_infeasible:
                                    raise RuntimeError(f"{stage_name} 机械臂超出 750 mm 直径圆柱: radius={radius:.6f}")
                                if summary.get("constraint_assist"):
                                    record_book_workspace(stage_name)
                        if extract_finished and not args.no_images:
                            world.render()
                        if global_frame % args.record_every == 0 or local_frame == steps or extract_finished:
                            record(stage_name, global_frame)
                        if extract_finished:
                            break
                    actual_pose = kinematics.pose(robot.get_joint_positions()[arm_indices])
                    position_error = float(np.linalg.norm(actual_pose[:3, 3] - desired_position))
                    orientation_error = math.degrees(float(np.linalg.norm(kinematics.rotation_log(
                        actual_pose[:3, :3] @ desired_rotation.T
                    ))))
                    end_parallelism = current_grasp_parallelism(robot.get_joint_positions()[action_indices], desired_rotation)
                    if require_endpoint and end_parallelism > current_grasp_tolerance() and not args.execute_infeasible:
                        raise RuntimeError(
                            f"{stage_name} 结束时夹爪未恢复平行: {math.degrees(end_parallelism):.4f} deg"
                        )
                    summary["tracking_metrics"].append({
                        "stage": stage_name, "position_error_m": position_error,
                        "orientation_error_deg": orientation_error,
                        "max_parallelism_error_deg": math.degrees(stage_parallelism_max),
                        "max_parallelism_violation_streak": max_parallelism_violation_streak,
                        "stopped_at_extraction_complete": stage_name == "extract" and extraction_workspace_reached,
                        "receding": receding,
                        "require_endpoint": require_endpoint,
                    })
                    if require_endpoint and (
                        position_error > tolerances["cartesian_position_m"]
                        or orientation_error > tolerances["cartesian_rotation_deg"]
                    ) and not args.execute_infeasible and not (stage_name == "extract" and shelf_exit_detected):
                        raise RuntimeError(
                            f"{stage_name} 实际到位失败: position={position_error:.6f}, orientation={orientation_error:.4f} deg"
                        )
                    if record_completion:
                        summary["completed_stages"].append(stage_name)
                    print(f"STAGE_COMPLETE={item['name']}/{stage_name} frames={local_frame} record_completion={record_completion}", flush=True)
                    return full_path, steps

                def cartesian_stage(stage_name, desired_position, desired_rotation, finger, exclude_target=False, enforce_arm_cylinder=False, record_completion=True, planned_path=None):
                    if stage_name == "align":
                        stage_yaw_anchors[stage_name] = float(robot.get_joint_positions()[arm_indices][1])
                    target["active_tcp_base"] = np.asarray(desired_position, dtype=float).copy()
                    target["active_rotation"] = np.asarray(desired_rotation, dtype=float).copy()
                    previous_path = None if planned_path is None else np.asarray(planned_path, dtype=float).copy()
                    previous_executed = 0
                    # The next part of a curved approach starts at a specific
                    # joint configuration, not just a parallel gripper plane.
                    follow_approach = (args.kinematic and planned_path is not None
                                       and stage_name in ("align", "move_to_aim", "insert")
                                       and target.get("planned_align_path") is not None)
                    centering_offset = 0.0
                    close_commanded = False
                    contact_observed = False
                    contact_lost_since = None
                    no_contact_at_goal_since = None
                    extract_near_goal_since = None
                    extract_extra = 0.0
                    reclosure_count = 0

                    def reclose_after_relief():
                        nonlocal finger, close_commanded, contact_observed, contact_lost_since
                        nonlocal no_contact_at_goal_since, previous_path, previous_executed, reclosure_count
                        if reclosure_count >= 2:
                            return False
                        reclosure_count += 1
                        finger = target["preclose_finger_position"] - GRIP_PRELOAD_PER_SIDE_M
                        target["close_finger_position"] = finger
                        close_commanded = False
                        contact_observed = False
                        contact_lost_since = None
                        no_contact_at_goal_since = None
                        previous_path = None
                        previous_executed = 0
                        summary.setdefault("grasp_reclosures", []).append({
                            "attempt": reclosure_count,
                            "frame": global_frame,
                            "finger_position_m": finger,
                            "target_opening_m": gripper_opening(finger),
                            "reason": "single_side_overforce_relief_reclosed",
                        })
                        print(f"GRASP_RECLOSURE={item['name']} attempt={reclosure_count}", flush=True)
                        return True

                    cycle = 0
                    cycle_limit = args.replan_max_cycles
                    while cycle < cycle_limit:
                        actual_pose = kinematics.pose(robot.get_joint_positions()[arm_indices])
                        position_error = float(np.linalg.norm(actual_pose[:3, 3] - desired_position))
                        orientation_error = math.degrees(float(np.linalg.norm(kinematics.rotation_log(
                            actual_pose[:3, :3] @ desired_rotation.T
                        ))))
                        actual_positions = robot.get_joint_positions()
                        actual_action = actual_positions[action_indices]
                        plane_error = current_grasp_parallelism(actual_action, desired_rotation)
                        finger_error = max(
                            abs(actual_positions[dof_indices["finger_left_joint"]] - finger),
                            abs(actual_positions[dof_indices["finger_right_joint"]] - finger),
                        )
                        insertion_error = float(
                            (actual_pose[:3, 3] - desired_position) @ target["approach"]
                        )
                        close_normal_forces = target_finger_normal_forces() if stage_name == "close" else [0.0, 0.0]
                        centering_action = None
                        centering_tcp_before = None
                        relief_action = None
                        if stage_name == "close" and max(
                            abs(targets[dof_indices["finger_left_joint"]] - finger),
                            abs(targets[dof_indices["finger_right_joint"]] - finger),
                        ) <= 1e-9:
                            close_commanded = True
                        contact_phase = "kinematic_closing" if args.kinematic else grasp_contact_phase(close_normal_forces, contact_force_min, contact_observed) if stage_name == "close" else None
                        force_priority = "maintain" if args.kinematic else None
                        if stage_name == "close" and not args.kinematic:
                            force_priority = force_action_priority(
                                close_normal_forces, contact_force_min, contact_force_max,
                                last_relief=(summary.get("force_relief_actions") or [None])[-1],
                                last_centering=(summary.get("contact_centering_actions") or [None])[-1],
                            )
                        if stage_name == "close" and force_priority == "relief" and max(close_normal_forces) > contact_force_max and not args.execute_infeasible:
                            if args.tolerance_profile != "visual":
                                raise RuntimeError(f"闭合夹持力超过 60 N 安全上限: {close_normal_forces}")
                            previous_finger = finger
                            relief_limit = target["preclose_finger_position"]
                            if contact_phase == "force_centering":
                                relief_limit = min(0.0, relief_limit + 0.005)
                            finger = min(relief_limit, finger + 0.0005)
                            relief_action = {
                                "cycle": cycle,
                                "frame": global_frame,
                                "from_finger_position_m": previous_finger,
                                "to_finger_position_m": finger,
                                "relief_limit_m": relief_limit,
                                "forces_n": close_normal_forces,
                                "per_side_relief_m": 0.0005,
                                "actual_finger_positions_before_m": actual_positions[[
                                    dof_indices["finger_left_joint"], dof_indices["finger_right_joint"],
                                ]].copy(),
                                "execution_status": "planned",
                            }
                            summary.setdefault("force_relief_actions", []).append(relief_action)
                            target["close_finger_position"] = finger
                            if finger == previous_finger:
                                if contact_phase == "force_centering" and reclose_after_relief():
                                    relief_action["execution_status"] = "reclosed_without_motion"
                                    relief_action = None
                                    force_priority = "maintain"
                                    contact_phase = "initial_closure"
                                else:
                                    raise RuntimeError(f"预闭合位置仍无法将夹持力降至 {contact_force_max} N 以下: {close_normal_forces}")
                            previous_path = None
                            previous_executed = 0
                        if stage_name == "close" and args.kinematic:
                            actual_opening = gripper_opening(0.5 * (
                                actual_positions[dof_indices["finger_left_joint"]]
                                + actual_positions[dof_indices["finger_right_joint"]]
                            ))
                            close_force_ready = kinematic_grasp_ready(
                                actual_opening,
                                target["thickness_measurement"]["selected_width_m"],
                                args.kinematic_thickness_tolerance,
                            )
                            contact_phase = "kinematic_gap_match" if close_force_ready else "kinematic_closing"
                        else:
                            close_force_ready = min(close_normal_forces) >= contact_force_min and max(close_normal_forces) <= contact_force_max
                            contact_phase = grasp_contact_phase(close_normal_forces, contact_force_min, contact_observed) if stage_name == "close" else None
                        if stage_name == "close" and not args.kinematic and contact_phase in ("bilateral_contact", "force_centering"):
                            contact_observed = True
                            contact_lost_since = None
                            no_contact_at_goal_since = None
                        if stage_name == "close" and not args.kinematic and relief_action is None and (force_priority == "center" or contact_phase != "bilateral_contact") and args.tolerance_profile == "visual" and not args.execute_infeasible:
                            if contact_phase == "initial_closure":
                                contact_lost_since = None
                                close_at_goal = (
                                    close_commanded
                                    and finger_error <= finger_position_tolerance
                                    and position_error <= tolerances["cartesian_position_m"]
                                    and orientation_error <= tolerances["cartesian_rotation_deg"]
                                )
                                if close_at_goal:
                                    if no_contact_at_goal_since is None:
                                        no_contact_at_goal_since = global_frame
                                    if global_frame - no_contact_at_goal_since >= 30:
                                        raise RuntimeError(
                                            f"实际闭合至目标并保持 30 物理帧后仍无有效接触: {close_normal_forces}; "
                                            f"finger_error={finger_error:.6f} m"
                                        )
                                else:
                                    no_contact_at_goal_since = None
                            elif contact_phase == "contact_lost":
                                no_contact_at_goal_since = None
                                if contact_lost_since is None:
                                    contact_lost_since = global_frame
                                if global_frame - contact_lost_since >= 30:
                                    last_relief = (summary.get("force_relief_actions") or [None])[-1]
                                    if (
                                        last_relief and last_relief.get("execution_status") == "executed"
                                        and last_relief.get("relief_limit_m", target["preclose_finger_position"]) > target["preclose_finger_position"]
                                        and reclose_after_relief()
                                    ):
                                        force_priority = "maintain"
                                        contact_phase = "initial_closure"
                                    else:
                                        raise RuntimeError(
                                            f"已建立的接触连续 30 物理帧丢失，停止以保持当前位姿并重测: {close_normal_forces}"
                                        )
                            elif force_priority == "center" or contact_phase == "force_centering":
                                no_contact_at_goal_since = None
                                delta = contact_centering_delta(
                                    target["row_direction"], close_normal_forces, contact_force_min,
                                    imbalance_tolerance_n=0.0,
                                )
                                row_axis = int(np.argmax(np.abs(target["row_direction"])))
                                updated_offset = float(np.clip(centering_offset + delta[row_axis], -0.005, 0.005))
                                delta *= abs(updated_offset - centering_offset) / 0.0005
                                if np.linalg.norm(delta) < 1e-12:
                                    raise RuntimeError(
                                        f"横向补偿指令累计 5 mm 后仍无法形成双侧接触: {close_normal_forces}; "
                                        "请检查已执行位移与补偿后力反馈"
                                    )
                                centering_offset = updated_offset
                                centering_tcp_before = actual_pose[:3, 3].copy()
                                desired_position = np.asarray(desired_position, dtype=float) + delta
                                target["contact_base"] = np.asarray(target["contact_base"], dtype=float) + delta
                                target["active_tcp_base"] = desired_position.copy()
                                centering_action = {
                                    "cycle": cycle,
                                    "frame": global_frame,
                                    "offset_m": centering_offset,
                                    "delta_world_m": delta,
                                    "delta_semantics": "commanded_displacement_before_execution",
                                    "forces_n": close_normal_forces,
                                    "source": "bilateral_contact_force_centering_after_actual_contact",
                                    "execution_status": "planned",
                                }
                                summary.setdefault("contact_centering_actions", []).append(centering_action)
                                previous_path = None
                                previous_executed = 0
                                print(
                                    f"CONTACT_CENTERING_COMMAND frame={global_frame} "
                                    f"delta={delta.tolist()} forces={close_normal_forces}", flush=True,
                                )
                        if stage_name == "extract" and extraction_planner is None and not extraction_workspace_reached:
                            if position_error <= tolerances["cartesian_position_m"]:
                                if extract_near_goal_since is None:
                                    extract_near_goal_since = global_frame
                            else:
                                extract_near_goal_since = None
                            near_goal_frames = 0 if extract_near_goal_since is None else global_frame - extract_near_goal_since
                            extension = extract_extension_delta(
                                position_error, tolerances["cartesian_position_m"],
                                near_goal_frames, extract_extra,
                            )
                            if extension > 0.0:
                                previous_goal = np.asarray(desired_position, dtype=float).copy()
                                desired_position = previous_goal + target["opening_normal"] * extension
                                extract_extra += extension
                                target["extract_base"] = np.asarray(desired_position, dtype=float).copy()
                                target["retreat_base"] = target["extract_base"].copy()
                                target["active_tcp_base"] = target["extract_base"].copy()
                                previous_path = None
                                previous_executed = 0
                                extract_near_goal_since = global_frame
                                position_error = float(np.linalg.norm(actual_pose[:3, 3] - desired_position))
                                insertion_error = float(
                                    (actual_pose[:3, 3] - desired_position) @ target["approach"]
                                )
                                summary.setdefault("extract_extension_actions", []).append({
                                    "frame": global_frame,
                                    "from_goal_base": previous_goal,
                                    "to_goal_base": target["extract_base"].copy(),
                                    "increment_m": extension,
                                    "cumulative_extension_m": extract_extra,
                                    "previous_path_invalidated": True,
                                    "reason": "book_or_shelf_contact_has_not_released",
                                })
                                print(
                                    f"EXTRACT_EXTENSION frame={global_frame} "
                                    f"increment={extension:.4f} total={extract_extra:.4f}",
                                    flush=True,
                                )
                            elif (
                                extract_extra >= 0.030 and extract_near_goal_since is not None
                                and global_frame - extract_near_goal_since >= 20
                            ):
                                raise RuntimeError(
                                    "extract 额外抽出 30 mm 后仍未稳定完成离架与收拢: "
                                    f"arm_radius={collision.arm_radial_max(actual_action):.6f}, "
                                    f"shelf_exit_detected={shelf_exit_detected}, "
                                    f"position_error={position_error:.6f}, orientation_error={orientation_error:.4f} deg"
                                )

                        orientation_completed = (
                            plane_error <= current_grasp_tolerance()
                            if stage_name in ("align", "move_to_aim", "insert")
                            else orientation_error <= tolerances["cartesian_rotation_deg"]
                        )
                        completed = (
                            position_error <= tolerances["cartesian_position_m"]
                            and orientation_completed
                            and (
                                stage_name != "close"
                                or (finger_error <= finger_position_tolerance and close_force_ready)
                            )
                            and (stage_name != "insert" or abs(insertion_error) <= INSERTION_DEPTH_TOLERANCE_M)
                        )
                        if stage_name == "extract" and not extraction_workspace_reached:
                            completed = False
                        if completed and follow_approach and pending_approach(
                            previous_path, previous_executed, actual_action, JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M
                        ):
                            completed = False
                        if completed or (stage_name == "extract" and extraction_workspace_reached):
                            if record_completion:
                                summary["completed_stages"].append(stage_name)
                            summary["receding_horizon"]["cycles"].append({
                                "stage": stage_name,
                                "cycle": cycle,
                                "frame": global_frame,
                                "position_error_m": position_error,
                                "orientation_error_deg": orientation_error,
                                "parallelism_error_deg": math.degrees(plane_error),
                                "finger_position_error_m": finger_error,
                                "insertion_error_along_approach_m": insertion_error,
                                "close_normal_forces_n": close_normal_forces,
                                "close_force_ready": close_force_ready,
                                "contact_phase": contact_phase,
                                "close_commanded": close_commanded,
                                "contact_observed": contact_observed,
                                "completed": True,
                            })
                            return
                        summary["receding_horizon"]["cycles"].append({
                            "stage": stage_name,
                            "cycle": cycle,
                            "frame_start": global_frame,
                            "position_error_m": position_error,
                            "orientation_error_deg": orientation_error,
                            "parallelism_error_deg": math.degrees(plane_error),
                            "finger_position_error_m": finger_error,
                            "insertion_error_along_approach_m": insertion_error,
                            "close_normal_forces_n": close_normal_forces,
                            "close_force_ready": close_force_ready,
                            "contact_phase": contact_phase,
                            "close_commanded": close_commanded,
                            "contact_observed": contact_observed,
                            "completed": False,
                        })
                        previous_path, previous_executed = cartesian_segment(
                            stage_name, desired_position, desired_rotation, finger,
                            exclude_target=exclude_target,
                            enforce_arm_cylinder=enforce_arm_cylinder,
                            record_completion=False,
                            require_endpoint=False,
                            receding=True,
                            previous_path=previous_path,
                            previous_executed=previous_executed,
                        )
                        if cycle == 0:
                            # A renewed suffix repeats its measured start once.
                            progress = args.replan_execute - 1 if follow_approach else args.replan_execute
                            cycle_limit = max(
                                cycle_limit,
                                math.ceil((len(previous_path) - 1) / progress) + 20,
                            )
                        cycle += 1
                        if stage_name == "extract":
                            desired_position = target["extract_base"].copy()
                            desired_rotation = target.get("extract_rotation", desired_rotation)
                        if stage_name == "close" and max(
                            abs(targets[dof_indices["finger_left_joint"]] - finger),
                            abs(targets[dof_indices["finger_right_joint"]] - finger),
                        ) <= 1e-9:
                            close_commanded = True
                        if relief_action is not None:
                            if previous_executed <= 0 or global_frame <= relief_action["frame"]:
                                raise RuntimeError("减压没有实际驱动物理帧，禁止重复使用旧接触力")
                            finger_after = robot.get_joint_positions()[[
                                dof_indices["finger_left_joint"], dof_indices["finger_right_joint"],
                            ]]
                            relief_action.update({
                                "execution_status": "executed",
                                "execution_end_frame": global_frame,
                                "executed_frames": previous_executed,
                                "actual_finger_positions_after_m": finger_after,
                                "actual_finger_delta_m": finger_after - relief_action["actual_finger_positions_before_m"],
                                "forces_after_n": target_finger_normal_forces(),
                            })
                            print(
                                f"FORCE_RELIEF_EXECUTED start={relief_action['frame']} end={global_frame} "
                                f"finger_delta={relief_action['actual_finger_delta_m'].tolist()} "
                                f"forces_after={relief_action['forces_after_n']}", flush=True,
                            )
                        if centering_action is not None:
                            if previous_executed <= 0 or global_frame <= centering_action["frame"]:
                                raise RuntimeError("横向补偿没有实际驱动物理帧，禁止重复使用旧接触力")
                            actual_tcp = kinematics.pose(robot.get_joint_positions()[arm_indices])
                            actual_delta = actual_tcp[:3, 3] - centering_tcp_before
                            centering_action.update({
                                "execution_status": "executed",
                                "execution_end_frame": global_frame,
                                "executed_frames": previous_executed,
                                "actual_delta_world_m": actual_delta,
                                "forces_after_n": target_finger_normal_forces(),
                            })
                            print(
                                f"CONTACT_CENTERING_EXECUTED start={centering_action['frame']} end={global_frame} "
                                f"actual_delta={actual_delta.tolist()} forces_after={centering_action['forces_after_n']}",
                                flush=True,
                            )
                    raise RuntimeError(f"{stage_name} 滚动规划在 {cycle_limit} 个周期内未收敛")

                def move_to_aim_with_recovery():
                    if target.get("approach_waypoint_base") is not None:
                        waypoint = target["approach_waypoint_base"].copy()
                        cartesian_stage(
                            "move_to_aim", waypoint, target["contact_rotation"],
                            target["preclose_finger_position"], exclude_target=True,
                            record_completion=False,
                        )
                        require_axis_alignment("move_to_aim")
                        summary["high_clearance_execution"] = {
                            "planner": "high_clearance_two_segment",
                            "waypoint_base": waypoint,
                            "final_aim_base": target["aim_base"].copy(),
                            "waypoint_reached": True,
                            "final_aim_unchanged": True,
                        }
                        target.pop("approach_waypoint_base")
                        print(f"HIGH_CLEARANCE_WAYPOINT_REACHED={item['name']} waypoint={waypoint.tolist()}", flush=True)
                    arguments = (
                        "move_to_aim", target["aim_base"], target.get("aim_rotation", target["contact_rotation"]),
                        target["preclose_finger_position"],
                    )
                    if args.tolerance_profile != "visual" or args.execute_infeasible:
                        return cartesian_stage(*arguments, exclude_target=True, planned_path=target.get("planned_aim_path"))
                    try:
                        return cartesian_stage(*arguments, exclude_target=True, planned_path=target.get("planned_aim_path"))
                    except ValueError as error:
                        if "完整无碰撞路径" not in str(error):
                            raise
                        initial_error = error
                    report = {
                        "success": False,
                        "initial_error": str(initial_error),
                        "attempts": [],
                        "max_lateral_offset_m": 0.005,
                        "parallelism_and_insertion_depth_preserved": True,
                    }
                    summary.setdefault("approach_lateral_recoveries", []).append(report)
                    for offset in (0.0025, -0.0025, 0.005, -0.005):
                        delta = target["row_direction"] * offset
                        try:
                            cartesian_stage(
                                "move_to_aim", target["aim_base"] + delta,
                                target["contact_rotation"], target["preclose_finger_position"],
                                exclude_target=True,
                            )
                        except ValueError as error:
                            report["attempts"].append({"offset_m": offset, "error": str(error)})
                            continue
                        target["aim_base"] = target["aim_base"] + delta
                        target["contact_base"] = target["contact_base"] + delta
                        target["extract_base"] = target["extract_base"] + delta
                        target["retreat_base"] = target["extract_base"].copy()
                        report.update({
                            "success": True, "offset_m": offset,
                            "aim_base": target["aim_base"].copy(),
                            "contact_base": target["contact_base"].copy(),
                        })
                        print(f"APPROACH_LATERAL_RECOVERY_PASS={item['name']} offset={offset:.4f}", flush=True)
                        return
                    raise ValueError("move_to_aim 的有限横向接近恢复均未找到完整无碰撞路径") from initial_error

                def plan_raise(use_low_hint=True):
                    errors = []
                    choices = []
                    start = np.zeros(len(ACTION_JOINTS))
                    low = low_shelf_observation(target) if args.ik_recovery and use_low_hint else None
                    original_rotation = target["raise_rotation"]
                    if low and low["raise_fraction"] != .5:
                        home = target["home_rotation"]
                        delta = kinematics.rotation_log(home.T @ target["rotation"])
                        target["raise_rotation"] = home @ rotation_exp(low["raise_fraction"] * delta)
                    diffusion_initial = diffusion_seed("raise", target["raise_base"], target["raise_rotation"])
                    joint_bounds = (kinematics.lower.copy(), kinematics.upper.copy())
                    for attempt in range(12):
                        try:
                            candidate = solve_ik_with_global_fallback(
                                kinematics, diffusion_initial if attempt == 0 and diffusion_initial is not None else np.zeros(len(ARM_JOINTS)),
                                target["raise_base"], target["raise_rotation"],
                                seed=100 + attempt, restarts=8, random_scale=1.5,
                                max_iterations=250, position_tolerance=0.005,
                                orientation_tolerance=math.radians(2.0), fallback_seed=attempt,
                                joint_bounds=joint_bounds,
                            )
                        except ValueError as error:
                            errors.append(str(error))
                            continue
                        goal = np.append(nearest_arm_branch(kinematics, start[:7], candidate), 0.0)
                        actions = interpolate_joint_path(
                            kinematics, start, goal, 149, JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                        )
                        self_clearance, environment_clearance = collision.clearance_components(actions)
                        radius = float(collision.arm_radial_max(actions).max())
                        if (
                            self_clearance.min() >= SELF_COLLISION_TOLERANCE_M
                            and environment_clearance.min() >= environment_collision_tolerance
                            and radius <= WORKSPACE_RADIUS_M
                            and base_yaw_path_metrics(actions, 0.0, MAX_STAGE_YAW_TRAVEL_RAD)["base_yaw_path_valid"]
                        ):
                            choices.append({"attempt": attempt, "goal": goal, "path": actions, "arm_max_radius_m": radius})
                    if not choices:
                        if low and low["raise_fraction"] != .5:
                            target["raise_rotation"] = original_rotation
                            return plan_raise(use_low_hint=False)
                        summary["raise_planning"] = {"errors": errors, "base_yaw_limit_rad": MAX_STAGE_YAW_TRAVEL_RAD}
                        raise ValueError(f"raise 没有满足碰撞、圆柱和 {math.degrees(MAX_STAGE_YAW_TRAVEL_RAD):.0f} 度偏航约束的 IK 路径")
                    ranked = rank_paths(kinematics, [choice["path"] for choice in choices], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)
                    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
                    if not valid:
                        raise ValueError("raise 没有满足单步关节跳变限制的完整路径")
                    for path_item in valid:
                        path_item.update(base_yaw_path_metrics(choices[path_item["index"]]["path"], 0.0, MAX_STAGE_YAW_TRAVEL_RAD))
                    valid.sort(key=lambda item: (item["base_yaw_range_rad"], item["path_score"], item["index"]))
                    if low and low["raise_fraction"] != .5:
                        # Keep the positive-yaw branch needed to reach behind the
                        # column without exceeding the subsequent yaw budget.
                        valid.sort(key=lambda entry: choices[entry["index"]]["goal"][1] < 0)
                    selected = valid[0]
                    choice = choices[selected["index"]]
                    summary["raise_planning"] = {
                        "attempt": choice["attempt"], "arm_max_radius_m": choice["arm_max_radius_m"],
                        "path_selection": selected, "candidate_count": len(choices),
                        "base_yaw_limit_rad": MAX_STAGE_YAW_TRAVEL_RAD,
                    }
                    print(f"RAISE_PLAN_PASS={item['name']} attempt={choice['attempt']} score={selected['path_score']:.6f} yaw={math.degrees(selected['base_yaw_range_rad']):.3f}deg", flush=True)
                    return choice["goal"][:7]

                def plan_align_once(start_arm, pad_angles=None, deadline=None, low_hint=None):
                    start = np.append(start_arm, 0.0)
                    if deadline is None:
                        deadline = time.monotonic() + args.align_planning_timeout
                    pad_angles = tuple(PRIMARY_PAD_ANGLES if pad_angles is None else pad_angles)
                    active_deadline = deadline
                    candidate_metrics = []
                    choices = []
                    base_rotation = rotation_for_approach(target["approach"], target["row_direction"])
                    diffusion_initial = diffusion_seed("align", target["pregrasp_base"], base_rotation)
                    joint_bounds = (kinematics.lower.copy(), kinematics.upper.copy())
                    seeded_grasp = None
                    high_observation = (
                        target["aim_base"][2] < LOW_SHELF_AIM_Z_MAX_M
                        and target["pregrasp_base"][2] - target["aim_base"][2] >= 0.15
                    )
                    if high_observation and low_hint is None:
                        cached = target.get("high_observation_grasp_seed")
                        if cached is not None and all(
                            np.linalg.norm(np.asarray(cached[key]) - target[position_key]) < 1e-9
                            for key, position_key in (("aim_position", "aim_base"), ("pregrasp_position", "pregrasp_base"))
                        ):
                            seeded_grasp = cached
                        else:
                            try:
                                seeded_grasp = high_observation_grasp_seed(
                                    kinematics, start_arm, target["aim_base"], target["pregrasp_base"], base_rotation,
                                    seed=args.seed, aim_position_tolerance=0.5 * INSERTION_DEPTH_TOLERANCE_M,
                                    aim_orientation_tolerance=FINE_PARALLEL_SOLVE_RAD,
                                    pregrasp_position_tolerance=pregrasp_position_tolerance,
                                    pregrasp_orientation_tolerance=pregrasp_parallelism_tolerance,
                                    deadline=min(deadline, time.monotonic() + 30.0),
                                )
                                seeded_grasp["aim_position"] = target["aim_base"].copy()
                                seeded_grasp["pregrasp_position"] = target["pregrasp_base"].copy()
                                target["high_observation_grasp_seed"] = seeded_grasp
                            except ValueError as error:
                                summary["high_observation_seed_error"] = str(error)
                        if seeded_grasp is not None:
                            pad_angles = (0.0,)

                    def cached_pregrasp_candidate(candidate_rotation):
                        arm = target.get("align_goal_arm")
                        position = target.get("align_goal_position")
                        rotation = target.get("align_goal_rotation")
                        if arm is None or position is None or rotation is None:
                            return None
                        if (
                            np.linalg.norm(np.asarray(position) - target["pregrasp_base"]) > pregrasp_position_tolerance
                            or np.linalg.norm(kinematics.rotation_log(np.asarray(rotation) @ candidate_rotation.T)) > pregrasp_parallelism_tolerance
                        ):
                            return None
                        candidate = np.asarray(arm, dtype=float).reshape(7).copy()
                        pose = kinematics.pose(candidate)
                        if (
                            np.linalg.norm(pose[:3, 3] - target["pregrasp_base"]) > pregrasp_position_tolerance
                            or parallelism_error(pose[:3, :3], candidate_rotation) > pregrasp_parallelism_tolerance
                            or float(pose[:3, 2] @ target["approach"]) <= 0.0
                        ):
                            return None
                        self_clearance, environment_clearance = collision.clearance_components(np.append(candidate, 0.0))
                        if self_clearance < SELF_COLLISION_TOLERANCE_M or environment_clearance < environment_collision_tolerance:
                            return None
                        return candidate

                    for pad_index, pad_angle in enumerate(pad_angles):
                        remaining = max(0.0, deadline - time.monotonic())
                        active_deadline = min(
                            deadline, time.monotonic() + remaining / (len(pad_angles) - pad_index),
                        )
                        candidate_rotation = base_rotation @ rotation_exp(np.array([0.0, pad_angle, 0.0]))
                        approach_dot = float(candidate_rotation[:3, 2] @ target["approach"])
                        if approach_dot <= 0.0:
                            candidate_metrics.append({
                                "pad_rotation_deg": math.degrees(pad_angle),
                                "rejected": "approach_axis_points_away_from_book",
                                "approach_axis_dot": approach_dot,
                            })
                            continue
                        for attempt in range(1 if low_hint is not None else 3):
                            if time.monotonic() >= active_deadline:
                                candidate_metrics.append({
                                    "pad_rotation_deg": math.degrees(pad_angle),
                                    "attempt": attempt,
                                    "error": "当前姿态候选搜索超过分配时限",
                                })
                                break
                            if attempt == 0 and diffusion_initial is not None:
                                initial_guess = diffusion_initial
                            elif attempt == 0 and pad_angle == 0.0 and seeded_grasp is not None:
                                initial_guess = seeded_grasp["pregrasp_arm"]
                            elif attempt == 0:
                                initial_guess = np.array([
                                    kinematics.upper[0],
                                    math.atan2(target["approach"][1], target["approach"][0]),
                                    -1.3, 1.5, 1.4, 0.0, pad_angle,
                                ])
                            elif attempt == 1:
                                initial_guess = np.zeros(len(ARM_JOINTS))
                            else:
                                initial_guess = start_arm
                            print(f"ALIGN_IK_CANDIDATE={item['name']} pad_deg={math.degrees(pad_angle):.3f} attempt={attempt}", flush=True)
                            reused_pregrasp = cached_pregrasp_candidate(candidate_rotation) if attempt == 0 else None
                            initial = reused_pregrasp
                            initial_error = None
                            try:
                                if initial is None and low_hint is not None and "seed" not in low_hint:
                                    initial = kinematics.solve(
                                        start_arm, target["pregrasp_base"], candidate_rotation,
                                        seed=202, restarts=3, random_scale=2.5, max_iterations=150,
                                        position_tolerance=pregrasp_position_tolerance,
                                        orientation_tolerance=pregrasp_parallelism_tolerance, deadline=active_deadline)
                                    initial = nearest_arm_branch(kinematics, start_arm, initial)
                                elif initial is None and low_hint is not None:
                                    initial = continuous_ik(
                                        kinematics, low_hint["seed"], target["pregrasp_base"], candidate_rotation,
                                        min(.013, pregrasp_position_tolerance), min(math.radians(1.4), pregrasp_parallelism_tolerance),
                                        deadline=active_deadline)
                                    initial = nearest_arm_branch(kinematics, start_arm, initial)
                                elif initial is None:
                                    initial = solve_ik_with_global_fallback(
                                        kinematics, initial_guess,
                                        target["pregrasp_base"], candidate_rotation,
                                        seed=200 + attempt, restarts=12, random_scale=2.5,
                                        max_iterations=300, position_tolerance=pregrasp_position_tolerance,
                                        orientation_tolerance=pregrasp_parallelism_tolerance,
                                        fallback_seed=20000 + attempt,
                                        fast_fallback=True, joint_bounds=joint_bounds,
                                        deadline=min(active_deadline, time.monotonic() + 12.0),
                                    )
                                else:
                                    print(f"ALIGN_ENDPOINT_REUSE={item['name']} pad_deg={math.degrees(pad_angle):.3f}", flush=True)
                                initial_self, initial_environment = collision.clearance_components(np.append(initial, 0.0))
                            except ValueError as error:
                                initial_error = str(error)
                                initial_self = initial_environment = None
                            if initial is not None and (
                                initial_self < SELF_COLLISION_TOLERANCE_M
                                or initial_environment < environment_collision_tolerance
                            ):
                                try:
                                    initial, _ = refine_collision_free_pose(
                                        kinematics, collision, initial,
                                        target["pregrasp_base"], candidate_rotation,
                                        clearance_margin=SELF_COLLISION_TOLERANCE_M,
                                        environment_clearance_margin=environment_collision_tolerance,
                                        position_tolerance=pregrasp_position_tolerance,
                                        parallelism_tolerance=pregrasp_parallelism_tolerance,
                                        joint_bounds=joint_bounds,
                                        deadline=min(active_deadline, time.monotonic() + 3.0),
                                    )
                                    initial_self, initial_environment = collision.clearance_components(np.append(initial, 0.0))
                                except (ValueError, StopIteration) as error:
                                    candidate_metrics.append({
                                        "pad_rotation_deg": math.degrees(pad_angle),
                                        "attempt": attempt,
                                        "initial_error": initial_error,
                                        "endpoint_repair_error": str(error),
                                    })
                                    continue
                            candidate_deadline = min(active_deadline, time.monotonic() + 6.0)
                            try:
                                transition = plan_cartesian_path(
                                    kinematics, collision, start,
                                    target["pregrasp_base"], candidate_rotation, 0.0,
                                    minimum_steps=1, cartesian_step=args.cartesian_step,
                                    rotation_step=CARTESIAN_ROTATION_STEP_RAD,
                                    angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                    position_tolerance=pregrasp_position_tolerance,
                                    orientation_tolerance=pregrasp_parallelism_tolerance,
                                    self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                    environment_clearance_min=environment_collision_tolerance,
                                    seed=args.seed + attempt + int(round(pad_angle * 1000)),
                                    base_yaw_reference=start_arm[1],
                                    max_base_yaw_delta=MAX_STAGE_YAW_TRAVEL_RAD,
                                    deadline=candidate_deadline,
                                    joint_space_first=True,
                                    preferred_endpoint=initial,
                                )
                                path = transition["actions"]
                                candidate = path[-1, :7].copy()
                                optimization = {
                                    "transition_selection": transition["selection"],
                                    "initial_guess_error": initial_error,
                                }
                            except ValueError as transition_error:
                                try:
                                    if initial is None:
                                        raise ValueError(initial_error)
                                    if initial_self < SELF_COLLISION_TOLERANCE_M or initial_environment < environment_collision_tolerance:
                                        candidate, optimization = refine_collision_free_pose(
                                            kinematics, collision, initial,
                                            target["pregrasp_base"], candidate_rotation,
                                            clearance_margin=SELF_COLLISION_TOLERANCE_M,
                                            environment_clearance_margin=environment_collision_tolerance,
                                            position_tolerance=pregrasp_position_tolerance,
                                            parallelism_tolerance=pregrasp_parallelism_tolerance,
                                            joint_bounds=joint_bounds,
                                            deadline=min(candidate_deadline, time.monotonic() + 8.0),
                                        )
                                    else:
                                        candidate = initial
                                        optimization = {"initial_ik_collision_valid": True}
                                    goal = np.append(nearest_arm_branch(kinematics, start_arm, candidate), 0.0)
                                    transition = plan_joint_rrt_path(
                                        kinematics, collision, start, goal,
                                        self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                        environment_clearance_min=environment_collision_tolerance,
                                        angular_step=JOINT_ROTATION_STEP_RAD,
                                        lift_step=LIFT_TRANSLATION_STEP_M,
                                        seed=args.seed + attempt + int(round(pad_angle * 1000)),
                                        path_validator=lambda path: base_yaw_path_metrics(
                                            path, start_arm[1], MAX_STAGE_YAW_TRAVEL_RAD,
                                        )["base_yaw_path_valid"],
                                        deadline=candidate_deadline,
                                    )
                                    path = transition["actions"]
                                    candidate = path[-1, :7].copy()
                                    optimization = {
                                        "transition_selection": transition["selection"],
                                        "initial_guess_error": initial_error,
                                    }
                                except ValueError as fallback_error:
                                    candidate_metrics.append({
                                        "pad_rotation_deg": math.degrees(pad_angle),
                                        "attempt": attempt,
                                        "initial_error": initial_error,
                                        "transition_error": str(transition_error),
                                        "fallback_error": str(fallback_error),
                                    })
                                    continue
                            self_path, environment_path = collision.clearance_components(path)
                            path_self, path_environment = float(self_path.min()), float(environment_path.min())
                            if (
                                path_self < SELF_COLLISION_TOLERANCE_M
                                or path_environment < environment_collision_tolerance
                                or not base_yaw_path_metrics(path, start_arm[1], MAX_STAGE_YAW_TRAVEL_RAD)["base_yaw_path_valid"]
                            ):
                                candidate_metrics.append({
                                    "pad_rotation_deg": math.degrees(pad_angle),
                                    "attempt": attempt,
                                    "path_self_clearance_m": path_self,
                                    "path_environment_clearance_m": path_environment,
                                })
                                continue
                            pose = kinematics.pose(candidate)
                            angle = parallelism_error(pose[:3, :3], candidate_rotation)
                            center_error = float(np.linalg.norm(pose[:3, 3] - target["pregrasp_base"]))
                            actual_approach_dot = float(pose[:3, 2] @ target["approach"])
                            if actual_approach_dot <= 0.0:
                                candidate_metrics.append({
                                    "pad_rotation_deg": math.degrees(pad_angle),
                                    "attempt": attempt,
                                    "rejected": "refined_fk_approach_axis_points_away_from_book",
                                    "actual_approach_axis_dot": actual_approach_dot,
                                })
                                continue
                            preclose_self, preclose_environment = collision.clearance_components(
                                np.append(candidate, target["preclose_finger_position"]), item["name"],
                            )
                            preclose_transition = interpolate_joint_path(
                                kinematics, path[-1],
                                np.append(candidate, target["preclose_finger_position"]), 1,
                                JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                            )
                            transition_self, transition_environment = collision.clearance_components(
                                preclose_transition, item["name"],
                            )
                            if (
                                preclose_self < SELF_COLLISION_TOLERANCE_M
                                or preclose_environment < environment_collision_tolerance
                                or transition_self.min() < SELF_COLLISION_TOLERANCE_M
                                or transition_environment.min() < environment_collision_tolerance
                            ):
                                candidate_metrics.append({
                                    "pad_rotation_deg": math.degrees(pad_angle),
                                    "attempt": attempt,
                                    "rejected": "preclose_configuration_or_transition_collides",
                                    "preclose_self_clearance_m": preclose_self,
                                    "preclose_environment_clearance_m": preclose_environment,
                                    "preclose_transition_self_clearance_min_m": float(transition_self.min()),
                                    "preclose_transition_environment_clearance_min_m": float(transition_environment.min()),
                                    "preclose_worst_pairs": collision.worst_pairs(
                                        np.append(candidate, target["preclose_finger_position"]), item["name"], limit=4,
                                    ),
                                })
                                continue
                            score = PARALLELISM_WEIGHT * angle + CENTER_POSITION_WEIGHT * center_error
                            metric = {
                                "pad_rotation_deg": math.degrees(pad_angle),
                                "attempt": attempt,
                                "parallelism_error_deg": math.degrees(angle),
                                "center_error_m": center_error,
                                "actual_approach_axis_dot": actual_approach_dot,
                                "score": score,
                                "path_self_clearance_m": path_self,
                                "path_environment_clearance_m": path_environment,
                                "reused_verified_pregrasp": reused_pregrasp is not None,
                                "optimization": optimization,
                            }
                            candidate_metrics.append(metric)
                            choices.append({
                                "candidate": candidate, "rotation": candidate_rotation.copy(),
                                "grasp_rotation": (target.get("edge_grasp") or {}).get("rotation", base_rotation).copy(),
                                "path": path, "metric": metric,
                            })
                            break
                    if not choices:
                        summary["alignment_planning"] = {"candidates": candidate_metrics}
                        raise ValueError("align 没有满足碰撞、平行度和面内旋转约束的 IK 路径")
                    ranked = rank_paths(kinematics, [choice["path"] for choice in choices], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)
                    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
                    if not valid:
                        raise ValueError("align 没有满足关节跳变与限位约束的完整路径")
                    for path_item in valid:
                        path_item.update(base_yaw_path_metrics(choices[path_item["index"]]["path"], start_arm[1], MAX_STAGE_YAW_TRAVEL_RAD))
                    valid.sort(key=lambda item: (item["base_yaw_range_rad"], item["path_score"], item["index"]))

                    def plan_insertion_rrt(choice, start_action, segment_deadline, segment_seed):
                        contact_goal = choice.get("contact_goal_arm")
                        if contact_goal is None:
                            contact_goal = solve_ik_with_global_fallback(
                                kinematics, start_action[:7], target["contact_base"], choice["grasp_rotation"],
                                seed=segment_seed, restarts=12, random_scale=2.0, max_iterations=250,
                                position_tolerance=0.5 * INSERTION_DEPTH_TOLERANCE_M,
                                orientation_tolerance=FINE_PARALLEL_SOLVE_RAD,
                                fallback_seed=segment_seed + 9000, fast_fallback=True,
                                joint_bounds=joint_bounds,
                                deadline=min(segment_deadline, time.monotonic() + 10.0),
                            )
                        goal = np.append(
                            nearest_arm_branch(kinematics, start_action[:7], contact_goal),
                            target["preclose_finger_position"],
                        )

                        def insertion_path_valid(path):
                            return bool(
                                max(
                                    parallelism_error(kinematics.pose(action[:7])[:3, :3], choice["grasp_rotation"])
                                    for action in path
                                ) <= current_grasp_tolerance()
                                and min(
                                    float(kinematics.pose(action[:7])[:3, 2] @ target["approach"])
                                    for action in path
                                ) > 0.0
                                and base_yaw_path_metrics(
                                    path, start_arm[1], MAX_STAGE_YAW_TRAVEL_RAD,
                                )["base_yaw_path_valid"]
                            )

                        plan = plan_joint_rrt_path(
                            kinematics, collision, start_action, goal,
                            target_id=item["name"],
                            self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                            environment_clearance_min=environment_collision_tolerance,
                            angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                            seed=segment_seed, max_nodes=600, path_validator=insertion_path_valid,
                            deadline=segment_deadline,
                        )
                        endpoint = kinematics.pose(plan["actions"][-1, :7])
                        depth_error = abs(float((endpoint[:3, 3] - target["contact_base"]) @ target["approach"]))
                        position_error = float(np.linalg.norm(endpoint[:3, 3] - target["contact_base"]))
                        plane_error = parallelism_error(endpoint[:3, :3], choice["grasp_rotation"])
                        if (
                            depth_error > INSERTION_DEPTH_TOLERANCE_M
                            or position_error > INSERTION_DEPTH_TOLERANCE_M
                            or plane_error > PARALLELISM_TOLERANCE_RAD
                        ):
                            raise ValueError(
                                f"插入恢复终点不符合要求: depth={depth_error:.6f}, "
                                f"position={position_error:.6f}, parallelism={math.degrees(plane_error):.6f} deg"
                            )
                        plan["selection"]["insertion_joint_rrt_fallback"] = True
                        return plan

                    def prefilter_grasp_branch(choice):
                        segment_seed = 1000 + args.seed + int(round(choice["metric"]["pad_rotation_deg"])) + 303
                        use_seeded_aim = choice["metric"]["pad_rotation_deg"] == 0.0 and seeded_grasp is not None
                        edge = target.get("edge_grasp")
                        if edge is not None:
                            aim_goal = edge["aim_arm"].copy()
                            use_seeded_aim = False
                        elif use_seeded_aim:
                            aim_goal = seeded_grasp["aim_arm"].copy()
                            segment_seed = args.seed
                        else:
                            aim_goal = solve_ik_with_global_fallback(
                                kinematics, choice["candidate"], target["aim_base"], choice["grasp_rotation"],
                                seed=segment_seed, restarts=6, random_scale=1.5, max_iterations=180,
                                position_tolerance=pregrasp_position_tolerance,
                                orientation_tolerance=pregrasp_parallelism_tolerance,
                                fallback_seed=segment_seed + 9000, fast_fallback=True,
                                joint_bounds=joint_bounds,
                                deadline=min(active_deadline, time.monotonic() + 6.0),
                            )
                        choice["metric"]["high_observation_seed_reused"] = use_seeded_aim
                        try:
                            insertion = plan_cartesian_path(
                                kinematics, collision,
                                np.append(aim_goal, target["preclose_finger_position"]),
                                target["contact_base"], choice["grasp_rotation"], target["preclose_finger_position"],
                                minimum_steps=1, cartesian_step=args.cartesian_step,
                                rotation_step=CARTESIAN_ROTATION_STEP_RAD,
                                angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                position_tolerance=0.5 * INSERTION_DEPTH_TOLERANCE_M,
                                orientation_tolerance=FINE_PARALLEL_SOLVE_RAD,
                                target_id=item["name"],
                                self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                environment_clearance_min=environment_collision_tolerance,
                                seed=segment_seed + 101, variants=3,
                                previous_path=edge["path"] if edge is not None else None, previous_executed=0,
                                parallelism_max_rad=current_grasp_tolerance(),
                                base_yaw_reference=start_arm[1], max_base_yaw_delta=MAX_STAGE_YAW_TRAVEL_RAD,
                                deadline=min(active_deadline, time.monotonic() + 24.0),
                                joint_space_first=True,
                            )
                        except ValueError as direct_error:
                            insertion = plan_insertion_rrt(
                                choice, np.append(aim_goal, target["preclose_finger_position"]),
                                min(active_deadline, time.monotonic() + 24.0), segment_seed + 101,
                            )
                            insertion["selection"]["direct_path_error"] = str(direct_error)
                        choice["aim_goal_arm"] = aim_goal
                        choice["insert_path"] = insertion["actions"]
                        choice["contact_goal_arm"] = insertion["actions"][-1, :7].copy()
                        choice["metric"]["insert_preflight_passed"] = True
                        choice["metric"]["insert_preflight_selection"] = insertion["selection"]
                        print(
                            f"GRASP_PREFLIGHT_PASS={item['name']} "
                            f"pad_deg={choice['metric']['pad_rotation_deg']:.3f}",
                            flush=True,
                        )

                    def plan_approach_segment(choice, segment_start, goal_position, segment_deadline, segment_seed, rrt_max_nodes=400, preferred_goal=None):
                        if time.monotonic() >= segment_deadline:
                            raise ValueError("接近段规划超过共享时间上限")
                        if preferred_goal is None:
                            segment_goal = solve_ik_with_global_fallback(
                                kinematics, segment_start,
                                goal_position, choice["grasp_rotation"],
                                seed=segment_seed,
                                restarts=8, random_scale=1.5, max_iterations=200,
                                position_tolerance=pregrasp_position_tolerance,
                                orientation_tolerance=pregrasp_parallelism_tolerance,
                                fallback_seed=9000 + segment_seed,
                                fast_fallback=True, joint_bounds=joint_bounds,
                                deadline=min(segment_deadline, time.monotonic() + 8.0),
                            )
                        else:
                            segment_goal = nearest_arm_branch(
                                kinematics, segment_start, np.asarray(preferred_goal, dtype=float).reshape(7),
                            )
                            goal_pose = kinematics.pose(segment_goal)
                            if (
                                np.linalg.norm(goal_pose[:3, 3] - goal_position) > pregrasp_position_tolerance
                                or parallelism_error(goal_pose[:3, :3], choice["grasp_rotation"]) > pregrasp_parallelism_tolerance
                            ):
                                raise ValueError("复用的接近端点与当前目标不一致")
                        goal_self, goal_environment = collision.clearance_components(
                            np.append(segment_goal, target["preclose_finger_position"]), item["name"],
                        )
                        if goal_self < SELF_COLLISION_TOLERANCE_M or goal_environment < environment_collision_tolerance:
                            segment_goal, _ = refine_collision_free_pose(
                                kinematics, collision, segment_goal,
                                goal_position, choice["grasp_rotation"],
                                clearance_margin=SELF_COLLISION_TOLERANCE_M,
                                environment_clearance_margin=environment_collision_tolerance,
                                position_tolerance=pregrasp_position_tolerance,
                                parallelism_tolerance=pregrasp_parallelism_tolerance,
                                joint_bounds=joint_bounds,
                                deadline=min(segment_deadline, time.monotonic() + 10.0),
                                target_id=item["name"], finger_position=target["preclose_finger_position"],
                            )
                        goal_self, goal_environment = collision.clearance_components(
                            np.append(segment_goal, target["preclose_finger_position"]), item["name"],
                        )
                        if goal_self < SELF_COLLISION_TOLERANCE_M or goal_environment < environment_collision_tolerance:
                            raise ValueError(
                                f"接近段端点碰撞修复未通过: self={goal_self:.6f}, environment={goal_environment:.6f}"
                            )
                        if float(kinematics.pose(segment_goal)[:3, 2] @ target["approach"]) <= 0.0:
                            raise ValueError("修复后的接近目标背向书本")
                        segment = plan_joint_rrt_path(
                            kinematics, collision,
                            np.append(segment_start, target["preclose_finger_position"]),
                            np.append(segment_goal, target["preclose_finger_position"]),
                            target_id=item["name"],
                            self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                            environment_clearance_min=environment_collision_tolerance,
                            angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                            seed=segment_seed, max_nodes=rrt_max_nodes,
                            path_validator=lambda path: base_yaw_path_metrics(
                                path, start_arm[1], MAX_STAGE_YAW_TRAVEL_RAD,
                            )["base_yaw_path_valid"],
                            deadline=segment_deadline,
                        )
                        approach_direction = min(
                            float(kinematics.pose(action[:7])[:3, 2] @ target["approach"])
                            for action in segment["actions"]
                        )
                        if approach_direction <= 0.0:
                            raise ValueError(f"接近路径包含背向书本的构型: dot={approach_direction:.6f}")
                        segment_self, segment_environment = collision.clearance_components(
                            segment["actions"], item["name"],
                        )
                        if (
                            segment_self.min() < SELF_COLLISION_TOLERANCE_M
                            or segment_environment.min() < environment_collision_tolerance
                        ):
                            raise ValueError("接近段完整路径碰撞复核未通过")
                        segment["selection"].update({
                            "approach_axis_min_dot": approach_direction,
                            "endpoint_self_clearance_m": goal_self,
                            "endpoint_environment_clearance_m": goal_environment,
                        })
                        return segment["actions"][-1, :7].copy(), segment

                    def plan_complete_approach(choice):
                        segment_seed = 1000 + args.seed + int(round(choice["metric"]["pad_rotation_deg"]))
                        try:
                            _, direct = plan_approach_segment(
                                choice, choice["candidate"], target["aim_base"],
                                min(active_deadline, time.monotonic() + 30.0), segment_seed,
                                preferred_goal=choice.get("aim_goal_arm"),
                            )
                            direct["selection"]["planner"] = "direct"
                            return direct
                        except (ValueError, StopIteration) as direct_error:
                            direct_failure = direct_error
                            direct_error_message = str(direct_error)
                            if target["aim_base"][2] >= LOW_SHELF_AIM_Z_MAX_M:
                                raise
                        high_clearance_errors = []
                        for waypoint_lift in HIGH_CLEARANCE_WAYPOINT_LIFTS_M:
                            segment_deadline = min(active_deadline, time.monotonic() + 45.0)
                            high_aim = target["aim_base"] + np.array([0.0, 0.0, waypoint_lift])
                            try:
                                waypoint, first = plan_approach_segment(
                                    choice, choice["candidate"], high_aim, segment_deadline, segment_seed + 101,
                                    rrt_max_nodes=800,
                                )
                                _, second = plan_approach_segment(
                                    choice, waypoint, target["aim_base"], segment_deadline, segment_seed + 202,
                                    rrt_max_nodes=800, preferred_goal=choice.get("aim_goal_arm"),
                                )
                                actions = np.concatenate((first["actions"], second["actions"][1:]), axis=0)
                                self_path, environment_path = collision.clearance_components(actions, item["name"])
                                approach_direction = min(
                                    float(kinematics.pose(action[:7])[:3, 2] @ target["approach"])
                                    for action in actions
                                )
                                arm_max_radius = float(collision.arm_radial_max(actions).max())
                                final_aim_error = float(np.linalg.norm(
                                    kinematics.pose(actions[-1, :7])[:3, 3] - target["aim_base"]
                                ))
                                if self_path.min() < SELF_COLLISION_TOLERANCE_M or environment_path.min() < environment_collision_tolerance:
                                    raise ValueError("高位拼接路径碰撞复核未通过")
                                if approach_direction <= 0.0:
                                    raise ValueError("高位拼接路径包含背向书本的构型")
                                if final_aim_error > pregrasp_position_tolerance:
                                    raise ValueError(f"高位拼接路径未返回原抓取点: error={final_aim_error:.6f}")
                                if not base_yaw_path_metrics(actions, start_arm[1], MAX_STAGE_YAW_TRAVEL_RAD)["base_yaw_path_valid"]:
                                    raise ValueError("高位拼接路径超过基座偏航行程限制")
                                selection = rank_paths(
                                    kinematics, [actions], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                                )[0]
                                if not selection["control_step_valid"] or not selection["joint_limits_valid"]:
                                    raise ValueError("高位拼接路径不满足关节跳变或限位约束")
                                selection.update({
                                    "planner": "high_clearance_two_segment",
                                    "waypoint_lift_m": waypoint_lift,
                                    "waypoint_joint_continuity_max_error_rad": float(np.max(np.abs(
                                        first["actions"][-1, :7] - second["actions"][0, :7]
                                    ))),
                                    "high_clearance_rrt_max_nodes": 800,
                                    "high_aim_base": high_aim.tolist(),
                                    "final_aim_base": target["aim_base"].copy(),
                                    "final_aim_position_error_m": final_aim_error,
                                    "approach_axis_min_dot": approach_direction,
                                    "path_self_clearance_min_m": float(self_path.min()),
                                    "path_environment_clearance_min_m": float(environment_path.min()),
                                    "arm_max_radius_m": arm_max_radius,
                                    "workspace_constraint_deferred_to_extract": True,
                                    "direct_approach_error": direct_error_message,
                                    "segment_selections": [first["selection"], second["selection"]],
                                })
                                return {"actions": actions, "selection": selection}
                            except (ValueError, StopIteration) as error:
                                high_clearance_errors.append({
                                    "waypoint_lift_m": waypoint_lift,
                                    "high_aim_base": high_aim.tolist(),
                                    "error": str(error),
                                })
                        raise ValueError(json.dumps(json_value({
                            "direct_approach_error": direct_error_message,
                            "high_clearance_attempts": high_clearance_errors,
                        }), ensure_ascii=False)) from direct_failure

                    def plan_grasp_insertion(choice):
                        segment_seed = 1000 + args.seed + int(round(choice["metric"]["pad_rotation_deg"])) + 404
                        segment_deadline = min(active_deadline, time.monotonic() + 24.0)
                        try:
                            insertion = plan_cartesian_path(
                                kinematics, collision, choice["approach_path"][-1],
                                choice.get("contact_base", target["contact_base"]), choice["grasp_rotation"], target["preclose_finger_position"],
                                minimum_steps=1, cartesian_step=args.cartesian_step,
                                rotation_step=CARTESIAN_ROTATION_STEP_RAD,
                                angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                position_tolerance=0.5 * INSERTION_DEPTH_TOLERANCE_M, orientation_tolerance=FINE_PARALLEL_SOLVE_RAD,
                                target_id=item["name"],
                                self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                environment_clearance_min=environment_collision_tolerance,
                                seed=segment_seed, variants=3, parallelism_max_rad=current_grasp_tolerance(),
                                base_yaw_reference=start_arm[1], max_base_yaw_delta=MAX_STAGE_YAW_TRAVEL_RAD,
                                previous_path=choice.get("insert_path"), previous_executed=0,
                                joint_space_first=choice.get("contact_goal_arm") is not None and "aim_rotation" not in choice,
                                preferred_endpoint=choice.get("contact_goal_arm"),
                                deadline=segment_deadline,
                            )
                        except ValueError as direct_error:
                            if "aim_rotation" in choice:
                                raise
                            insertion = plan_insertion_rrt(
                                choice, choice["approach_path"][-1],
                                min(active_deadline, time.monotonic() + 24.0), segment_seed,
                            )
                            insertion["selection"]["direct_path_error"] = str(direct_error)
                        insertion["selection"]["insert_path_validated_before_grasp"] = True
                        return insertion

                    approach_errors = []
                    for entry in valid:
                        choice = choices[entry["index"]]
                        approach = None
                        if args.ik_recovery and (low_hint is not None
                                                 or abs(target["aim_base"] @ target["row_direction"]) > WORKSPACE_RADIUS_M / 2):
                            approach = curved_approach(
                                kinematics, collision, target, choice["candidate"], choice["grasp_rotation"],
                                angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                self_min=SELF_COLLISION_TOLERANCE_M, environment_min=environment_collision_tolerance,
                                yaw_reference=start_arm[1], max_yaw=MAX_STAGE_YAW_TRAVEL_RAD,
                                plane_tolerance=post_grasp_tolerance_rad if args.tolerance_profile == "visual" else PARALLELISM_TOLERANCE_RAD,
                                deadline=min(active_deadline, time.monotonic()+16.),
                            )
                        if approach is not None:
                            choice["aim_rotation"] = approach["aim_rotation"]
                            choice["grasp_rotation"] = approach["contact_rotation"]
                            choice["contact_base"] = approach["contact_base"]
                            choice["insert_path"] = approach["insertion"]
                            choice["contact_goal_arm"] = approach["insertion"][-1, :7].copy()
                            choice["metric"]["insert_preflight_passed"] = True
                            print(f"CURVED_APPROACH_IK={item['name']} pad_deg={choice['metric']['pad_rotation_deg']:.3f}", flush=True)
                        elif low_hint is not None:
                            continue
                        else:
                            try:
                                prefilter_grasp_branch(choice)
                                approach = plan_complete_approach(choice)
                            except (ValueError, StopIteration) as error:
                                approach_errors.append({
                                    "pad_rotation_deg": choice["metric"]["pad_rotation_deg"],
                                    "error": str(error),
                                })
                                continue
                        choice["approach_path"] = approach["actions"]
                        choice["approach_selection"] = approach["selection"]
                        preclose_start = choice["path"][-1].copy()
                        preclose_goal = approach["actions"][0].copy()
                        choice["preclose_path"] = interpolate_joint_path(
                            kinematics, preclose_start, preclose_goal, 1,
                            JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                        )
                        choice["approach_selection"].update({
                            "preclose_finger_start_m": float(preclose_start[-1]),
                            "preclose_finger_goal_m": float(preclose_goal[-1]),
                            "preclose_max_finger_step_m": float(np.abs(np.diff(
                                choice["preclose_path"][:, -1]
                            )).max()),
                        })
                        transition_self, transition_environment = collision.clearance_components(
                            choice["preclose_path"], item["name"],
                        )
                        if (
                            transition_self.min() < SELF_COLLISION_TOLERANCE_M
                            or transition_environment.min() < environment_collision_tolerance
                        ):
                            approach_errors.append({
                                "pad_rotation_deg": choice["metric"]["pad_rotation_deg"],
                                "error": "preclose 过渡路径不满足碰撞约束",
                            })
                            choice.pop("approach_path")
                            continue
                        try:
                            insertion = plan_grasp_insertion(choice)
                        except (ValueError, StopIteration) as error:
                            approach_errors.append({
                                "pad_rotation_deg": choice["metric"]["pad_rotation_deg"],
                                "error": f"insert: {error}",
                            })
                            choice.pop("approach_path")
                            continue
                        choice["insert_path"] = insertion["actions"]
                        choice["contact_goal_arm"] = insertion["actions"][-1, :7].copy()
                        choice["approach_selection"]["insert_path_selection"] = insertion["selection"]
                        if choice["approach_selection"].get("planner") == "curved_approach_ik":
                            break
                    eligible = [choice for choice in choices if "approach_path" in choice]
                    # Curved approaches have already passed the full move_to_aim
                    # parallelism check, which endpoint-only candidates can fail.
                    curved = [choice for choice in eligible
                              if choice["approach_selection"].get("planner") == "curved_approach_ik"]
                    if curved:
                        eligible = curved
                    if not eligible:
                        summary["alignment_planning"] = {
                            "candidates": candidate_metrics,
                            "approach_errors": approach_errors,
                        }
                        raise ValueError("align 没有同时满足对齐和后续接近阶段的路径")
                    combined_paths = [
                        np.concatenate((
                            choice["path"], choice["preclose_path"][1:], choice["approach_path"][1:],
                            choice["insert_path"][1:],
                        ), axis=0)
                        for choice in eligible
                    ]
                    ranked = rank_paths(kinematics, combined_paths, JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)
                    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
                    if not valid:
                        combined_path_errors = []
                        for path_item in ranked:
                            choice = eligible[path_item["index"]]
                            combined = combined_paths[path_item["index"]]
                            normalized_steps = np.linalg.norm(
                                np.diff(combined[:, :7], axis=0)
                                / np.maximum(kinematics.upper - kinematics.lower, 1e-9),
                                axis=1,
                            )
                            jump_index = int(np.argmax(normalized_steps))
                            combined_path_errors.append({
                                "pad_rotation_deg": choice["metric"]["pad_rotation_deg"],
                                "planner": choice["approach_selection"].get("planner"),
                                "max_joint_step_rad": path_item["max_joint_step_rad"],
                                "max_lift_step_m": path_item["max_lift_step_m"],
                                "max_finger_step_m": path_item["max_finger_step_m"],
                                "largest_finger_step_boundary_index": int(np.argmax(np.abs(np.diff(combined[:, -1])))),
                                "largest_finger_step_from_m": float(combined[int(np.argmax(np.abs(np.diff(combined[:, -1])))), -1]),
                                "largest_finger_step_to_m": float(combined[int(np.argmax(np.abs(np.diff(combined[:, -1])))) + 1, -1]),
                                "joint_limit_max_violation": path_item["joint_limit_max_violation"],
                                "largest_step_boundary_index": jump_index,
                                "largest_step_from_arm": combined[jump_index, :7].tolist(),
                                "largest_step_to_arm": combined[jump_index + 1, :7].tolist(),
                                "align_and_preclose_boundary_indices": [
                                    len(choice["path"]) - 1,
                                    len(choice["path"]) + len(choice["preclose_path"]) - 2,
                                ],
                            })
                        summary["alignment_planning"] = {
                            "candidates": candidate_metrics,
                            "approach_errors": approach_errors,
                            "combined_path_errors": combined_path_errors,
                        }
                        raise ValueError("align 与接近阶段的组合路径不满足单步跳变限制")
                    valid.sort(key=lambda item: (
                        item["path_score"], item["max_normalized_control_step"], item["index"],
                    ))
                    selected = valid[0]
                    choice = eligible[selected["index"]]
                    target["approach_seed"] = 1000 + args.seed + int(round(choice["metric"]["pad_rotation_deg"]))
                    target["rotation"] = choice["rotation"].copy()
                    target["contact_rotation"] = choice["grasp_rotation"].copy()
                    target["aim_rotation"] = choice.get("aim_rotation", choice["grasp_rotation"]).copy()
                    if "contact_base" in choice:
                        target["contact_base"] = choice["contact_base"].copy()
                    if choice["approach_selection"].get("planner") == "high_clearance_two_segment":
                        target["approach_waypoint_base"] = np.asarray(
                            choice["approach_selection"]["high_aim_base"], dtype=float,
                        ).copy()
                        target["planned_aim_path"] = None
                    else:
                        target.pop("approach_waypoint_base", None)
                        target["planned_aim_path"] = choice["approach_path"].copy()
                    target["planned_insert_path"] = choice["insert_path"].copy()
                    target["align_goal_arm"] = choice["candidate"].copy()
                    target["align_goal_position"] = target["pregrasp_base"].copy()
                    target["align_goal_rotation"] = choice["rotation"].copy()
                    target["planned_align_path"] = (
                        choice["path"].copy() if choice["approach_selection"].get("planner") == "curved_approach_ik"
                        else None
                    )
                    summary["alignment_planning"] = {
                        "selected_score": selected["path_score"],
                        "path_selection": selected,
                        "approach_path_selection": choice["approach_selection"],
                        "approach_seed": target["approach_seed"],
                        "complete_align_and_approach_checked": True,
                        "grasp_insertion_path_checked_before_execution": True,
                        "insert_preflight_before_approach_search": True,
                        "verified_pregrasp_endpoint_reused": choice["metric"].get("reused_verified_pregrasp", False),
                        "prevalidated_paths_supplied_to_execution": True,
                        "preclose_transition_included": True,
                        "approach_position_tolerance_m": pregrasp_position_tolerance,
                        "approach_parallelism_tolerance_rad": pregrasp_parallelism_tolerance,
                        "approach_collision_repair_before_full_path": True,
                        "pad_plane_normal_remains_parallel": True,
                        "approach_axis_faces_book": True,
                        "pad_rotation_allowed_in_contact_plane": True,
                        "contact_pad_rotation_deg": choice["approach_selection"].get(
                            "contact_pitch_deg", (target.get("edge_grasp") or {}).get("angle_deg", 0.)),
                        "contact_orientation_matches_finger_z_entry": True,
                        "non_parent_collisions_preserved": True,
                        "planning_time_budget_s": args.align_planning_timeout,
                        "base_yaw_limit_rad": MAX_STAGE_YAW_TRAVEL_RAD,
                        "candidate": choice["candidate"],
                        "candidates": candidate_metrics,
                        "approach_errors": approach_errors,
                    }
                    print(
                        f"ALIGN_PLAN_PASS={item['name']} pad_angle={choice['metric']['pad_rotation_deg']:.3f} "
                        f"path_score={selected['path_score']:.6f} tcp_length={selected['tcp_path_length_m']:.6f}",
                        flush=True,
                    )
                    return choice["candidate"]

                def plan_align(start_arm, pad_angles=None, avoid_current=False, deadline=None, observation_recovery=False, observation_offsets=None, low_hint=None):
                    nonlocal current_contact_stage
                    if deadline is None:
                        deadline = time.monotonic() + args.align_planning_timeout
                    if observation_offsets is not None and not observation_recovery:
                        raise ValueError("显式观测位偏移只能用于雷达观测恢复")
                    if pad_angles is None:
                        if args.ik_recovery and not observation_recovery and "edge_grasp" not in target:
                            edge = edge_grasp(
                                kinematics, collision, item, target, start_arm,
                                angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                self_min=SELF_COLLISION_TOLERANCE_M, environment_min=environment_collision_tolerance,
                                max_yaw=MAX_STAGE_YAW_TRAVEL_RAD, deadline=min(deadline, time.monotonic()+40.),
                            )
                            target["edge_grasp"] = edge
                            if edge is not None:
                                for key in ("aim_base", "contact_base", "extract_base", "retreat_base"):
                                    target[key] = target[key] + np.array([0., 0., edge["dz_m"]])
                                summary["edge_grasp"] = {k:v for k,v in edge.items() if k != "path"}
                                print(f"EDGE_IK={item['name']} angle={edge['angle_deg']} dz={edge['dz_m']}", flush=True)
                        middle = (middle_shelf_observation(target)
                                  if args.kinematic and args.ik_recovery and not observation_recovery else None)
                        reuse_middle = middle is not None and summary.get("middle_observation_used")
                        if args.ik_recovery and not observation_recovery:
                            low = low_shelf_observation(target)
                            hint = middle if reuse_middle else low
                            if hint is not None:
                                try:
                                    return plan_align(
                                        start_arm, pad_angles=(math.radians(hint["pad_deg"]),), low_hint=hint,
                                        deadline=min(deadline, time.monotonic()+min(45., args.align_planning_timeout/3)),
                                    )
                                except ValueError as exc:
                                    key = "middle_observation_errors" if reuse_middle else "low_observation_errors"
                                    summary.setdefault(key, []).append(str(exc)[:512])
                        primary_deadline = min(
                            deadline, time.monotonic() + max(1.0, 0.65 * (deadline - time.monotonic())),
                        )
                        primary_angles = PRIMARY_PAD_ANGLES
                        edge = target.get("edge_grasp")
                        if edge and abs(edge["angle_deg"]) > 45.:
                            primary_angles = sorted(
                                primary_angles, key=lambda angle: abs(angle - math.radians(edge["angle_deg"])))
                        try:
                            return plan_align(
                                start_arm, pad_angles=primary_angles, avoid_current=avoid_current,
                                deadline=primary_deadline, observation_recovery=observation_recovery,
                                observation_offsets=observation_offsets,
                            )
                        except ValueError:
                            primary_errors = summary.get("pregrasp_candidate_errors", [])
                        if middle is not None and not reuse_middle:
                            try:
                                result = plan_align(
                                    start_arm, pad_angles=(math.radians(middle["pad_deg"]),), low_hint=middle,
                                    deadline=min(deadline, time.monotonic()+45.),
                                )
                                summary["middle_observation_used"] = True
                                return result
                            except ValueError as exc:
                                summary.setdefault("middle_observation_errors", []).append(str(exc)[:512])
                        try:
                            return plan_align(
                                start_arm, pad_angles=EXTENDED_PAD_ANGLES, avoid_current=avoid_current,
                                deadline=deadline, observation_recovery=observation_recovery,
                                observation_offsets=observation_offsets,
                            )
                        except ValueError:
                            summary["pregrasp_candidate_errors"] = primary_errors + summary.get("pregrasp_candidate_errors", [])
                            raise
                    current_contact_stage = "align"
                    print(f"ALIGN_PLANNING_START={item['name']} yaw_limit_deg={math.degrees(MAX_STAGE_YAW_TRAVEL_RAD):.1f} timeout_s={args.align_planning_timeout:.1f}", flush=True)
                    if args.status_file is not None:
                        write_json(args.status_file, {
                            "target_id": item["name"], "episode_index": episode_index + episode_offset,
                            "stage": "align", "physics_frame": global_frame,
                            "recorded_step": record_index, "completed_stages": summary["completed_stages"], "status": "planning",
                        })
                    accepted_pregrasp = target["pregrasp_base"].copy()
                    accepted_distance = float(target["pregrasp_distance_m"])
                    accepted_standoff = float(target["lidar_spine_standoff_m"])
                    accepted_lift = float(target.get("pregrasp_lift_offset_m", 0.0))
                    accepted_grasp_targets = {
                        key: np.asarray(target[key], dtype=float).copy()
                        for key in ("aim_base", "contact_base", "extract_base", "retreat_base", "extracted_book_center_world")
                    }
                    lateral_sign = -float(np.sign(accepted_pregrasp @ target["row_direction"])) or 1.0
                    if low_hint is not None:
                        offsets = [low_hint["offset"]]
                    elif observation_recovery:
                        offsets = lidar_observation_offsets(lateral_sign) if observation_offsets is None else observation_offsets
                    else:
                        offsets = [(0.0, 0.0, 0.0)]
                        if target["aim_base"][2] < LOW_SHELF_AIM_Z_MAX_M:
                            offsets = [
                                (0.0, 0.0, lift - accepted_lift)
                                for lift in (*reversed(LIDAR_OBSERVATION_LIFT_OFFSETS_M), 0.0)
                            ]
                        offsets.extend([
                            (extension, lateral_sign * lateral, 0.0)
                            for lateral in (0.08, 0.04, 0.12, 0.16)
                            for extension in (-0.01, 0.0, 0.05, 0.08, 0.02)
                        ])
                    last_error = None
                    candidate_errors = []
                    for extension, lateral, lift in dict.fromkeys(offsets):
                        if time.monotonic() >= deadline:
                            last_error = ValueError("align 候选搜索超过时间上限")
                            break
                        if avoid_current and extension == 0.0 and lateral == 0.0 and lift == 0.0:
                            continue
                        candidate = (
                            accepted_pregrasp + target["approach"] * extension
                            + target["row_direction"] * lateral + np.array([0.0, 0.0, lift])
                        )
                        radius = float(np.linalg.norm(candidate[:2]))
                        standoff = accepted_standoff + extension
                        if radius > PREGRASP_RADIUS_M or not 0.42 <= standoff < 0.8:
                            continue
                        target["pregrasp_base"] = candidate
                        target["pregrasp_distance_m"] = accepted_distance + extension
                        target["lidar_spine_standoff_m"] = standoff
                        grasp_lift = 0.0
                        if (not target.get("edge_grasp") and accepted_grasp_targets["aim_base"][2] < LOW_SHELF_AIM_Z_MAX_M
                                and not observation_recovery):
                            grasp_height_limit = max(0.0, min(0.05, item["height"] / 2.0 - 0.03922 - 0.005))
                            absolute_lift = min(max(0., accepted_lift + lift), grasp_height_limit)
                            grasp_lift = target["center_base"][2] + absolute_lift - accepted_grasp_targets["aim_base"][2]
                        for key, original in accepted_grasp_targets.items():
                            target[key] = original + np.array([0.0, 0.0, grasp_lift])
                        try:
                            plan_align_once(start_arm, pad_angles, deadline=deadline, low_hint=low_hint)
                        except ValueError as error:
                            last_error = error
                            candidate_errors.append({
                                "extension_m": extension, "lateral_offset_m": lateral,
                                "lift_offset_m": lift, "radius_m": radius, "standoff_m": standoff,
                                "error": str(error),
                            })
                            continue
                        target["pregrasp_extension_m"] = float(target.get("pregrasp_extension_m", 0.0)) + extension
                        target["pregrasp_lateral_offset_m"] = float(target.get("pregrasp_lateral_offset_m", 0.0)) + lateral
                        target["pregrasp_lift_offset_m"] = accepted_lift + lift
                        target["pregrasp_workspace_repair_required"] = False
                        summary["alignment_planning"].update({
                            "pregrasp_extension_m": target["pregrasp_extension_m"],
                            "pregrasp_lateral_offset_m": target["pregrasp_lateral_offset_m"],
                            "pregrasp_lift_offset_m": target["pregrasp_lift_offset_m"],
                            "lift_offset_m": target["pregrasp_lift_offset_m"],
                            "grasp_height_offset_m": float(target["aim_base"][2] - target["center_base"][2]),
                            "grasp_height_increment_m": grasp_lift,
                            "grasp_height_applied_to_aim_contact_extract": True,
                            "pregrasp_radius_m": radius,
                            "pregrasp_workspace_repair_required": False,
                            "observation_recovery": observation_recovery,
                            "pregrasp_candidate_errors": candidate_errors,
                        })
                        print(
                            f"ALIGN_PREGRASP_DISTANCE={target['pregrasp_distance_m']:.3f} "
                            f"lateral={target['pregrasp_lateral_offset_m']:.3f} "
                            f"lift={target['pregrasp_lift_offset_m']:.3f} radius={radius:.4f}",
                            flush=True,
                        )
                        return
                    target["pregrasp_base"] = accepted_pregrasp
                    target["pregrasp_distance_m"] = accepted_distance
                    target["lidar_spine_standoff_m"] = accepted_standoff
                    target["pregrasp_lift_offset_m"] = accepted_lift
                    target.update(accepted_grasp_targets)
                    summary["pregrasp_candidate_errors"] = candidate_errors
                    raise ValueError(str(last_error or "align 没有满足雷达距离、700 mm 预抓取圆柱、碰撞、平行度和面内旋转约束的 IK 路径"))

                def book_radius_for_actions(actions, book_poses=None):
                    if book_poses is None:
                        book_poses = locked_book_poses(actions)
                    world = usd_world(base_prim, UsdGeom, Usd) @ book_poses
                    corners = world[:, :2, :3] @ book_corners(np.eye(4), item).T + world[:, :2, 3:4]
                    return float(np.linalg.norm(corners, axis=1).max())

                def attached_path_metrics(actions):
                    self_clearance, environment_clearance = collision.clearance_components(actions, item["name"])
                    book_poses = locked_book_poses(actions)
                    book_shelf_clearance = collision.book_shelf_clearance(actions, item["name"], book_poses)
                    book_neighbor_clearance = collision.book_neighbor_clearance(actions, item["name"], book_poses)
                    book_obstacle_clearance = np.minimum(book_shelf_clearance, book_neighbor_clearance)
                    return {
                        "self_clearance_min_m": float(self_clearance.min()),
                        "environment_clearance_min_m": float(environment_clearance.min()),
                        "book_shelf_clearance_min_m": float(book_shelf_clearance.min()),
                        "book_neighbor_clearance_min_m": float(book_neighbor_clearance.min()),
                        "book_obstacle_clearance_min_m": float(book_obstacle_clearance.min()),
                        "arm_max_radius_m": float(collision.arm_radial_max(actions).max()),
                        "book_max_radius_m": book_radius_for_actions(actions, book_poses),
                    }

                def presentation_path_metrics(start, goal, samples=120, return_actions=False):
                    actions = interpolate_joint_path(
                        kinematics, start, goal, max(args.steps_per_stage, samples - 1),
                        JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                    )
                    metrics = attached_path_metrics(actions)
                    return (metrics, actions) if return_actions else metrics

                def presentation_rrt_path(start, goal, seed, deadline=None, enforce_workspace=True, workspace_entry=False):
                    def attached_path_valid(path):
                        book_poses = locked_book_poses(path)
                        shelf_clearance = collision.book_shelf_clearance(path, item["name"], book_poses)
                        neighbor_clearance = collision.book_neighbor_clearance(path, item["name"], book_poses)
                        radii = collision.arm_radial_max(path)
                        workspace_valid = not enforce_workspace
                        if enforce_workspace and workspace_entry:
                            workspace_valid = (
                                radii[-1] <= WORKSPACE_RADIUS_M
                                and radii.max() <= max(float(radii[0]), WORKSPACE_RADIUS_M) + 1e-9
                            )
                        elif enforce_workspace:
                            workspace_valid = radii.max() <= WORKSPACE_RADIUS_M
                        return bool(
                            min(float(shelf_clearance.min()), float(neighbor_clearance.min())) >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                            and workspace_valid
                        )

                    return plan_joint_rrt_path(
                        kinematics, collision, start, goal,
                        target_id=item["name"],
                        self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                        environment_clearance_min=environment_collision_tolerance,
                        angular_step=JOINT_ROTATION_STEP_RAD,
                        lift_step=LIFT_TRANSLATION_STEP_M,
                        seed=seed, max_nodes=600,
                        path_validator=attached_path_valid,
                        edge_validation_scale=2.0,
                        deadline=min(time.monotonic() + 30.0, deadline) if deadline is not None else time.monotonic() + 30.0,
                    )

                def repair_presentation_endpoint(initial, position, rotation, position_tolerance, orientation_tolerance, planning_deadline, start_arm):
                    def metrics(candidate):
                        return attached_path_metrics(np.append(candidate, target["close_finger_position"])[None, :])

                    initial = np.asarray(initial, dtype=float).reshape(7)
                    initial_metrics = metrics(initial)
                    invalid = (
                        initial_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                        or initial_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                        or initial_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                        or initial_metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M
                    )
                    if not invalid:
                        return initial, {"repair_used": False}
                    candidate, repair_report = refine_collision_free_pose(
                        kinematics, collision, initial, position, rotation,
                        clearance_margin=SELF_COLLISION_TOLERANCE_M,
                        environment_clearance_margin=environment_collision_tolerance,
                        position_tolerance=position_tolerance,
                        parallelism_tolerance=orientation_tolerance,
                        deadline=min(planning_deadline, time.monotonic() + 12.0),
                    )
                    workspace_projection = False
                    if collision.arm_radial_max(np.append(candidate, target["close_finger_position"])) > WORKSPACE_RADIUS_M:
                        candidate = continuous_ik(
                            kinematics, candidate, position, rotation,
                            position_tolerance, orientation_tolerance,
                            collision=collision, arm_radius_max=WORKSPACE_RADIUS_M,
                            deadline=min(planning_deadline, time.monotonic() + 5.0),
                        )
                        workspace_projection = True
                    candidate = nearest_arm_branch(kinematics, start_arm, candidate)
                    pose = kinematics.pose(candidate)
                    position_error = float(np.linalg.norm(pose[:3, 3] - position))
                    orientation_error = float(np.linalg.norm(kinematics.rotation_log(pose[:3, :3] @ rotation.T)))
                    if position_error > position_tolerance or orientation_error > orientation_tolerance:
                        raise ValueError(
                            f"展示端点修复后的位姿误差超限: position={position_error:.6f}, "
                            f"orientation={math.degrees(orientation_error):.6f} deg"
                        )
                    repaired_metrics = metrics(candidate)
                    if (
                        repaired_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                        or repaired_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                        or repaired_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                        or repaired_metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M
                    ):
                        raise ValueError(f"展示端点修复后仍不满足约束: {json.dumps(json_value(repaired_metrics), ensure_ascii=False)}")
                    return candidate, {
                        "repair_used": True, "workspace_projection": workspace_projection,
                        "initial_metrics": initial_metrics, "repaired_metrics": repaired_metrics,
                        "solver_report": repair_report,
                    }

                def plan_presentation():
                    start = robot.get_joint_positions()[action_indices].copy()
                    start_arm = start[:7]
                    extract_rotation = target["contact_rotation"] if target.get("extract_rotation") is None else target["extract_rotation"]
                    requested_presentation_rotation = target["presentation_rotation"].copy()
                    diffusion_initial = diffusion_seed("prepare_presentation", target["extract_base"], requested_presentation_rotation)
                    planning_deadline = time.monotonic() + args.align_planning_timeout
                    position_tolerance, orientation_tolerance = solver_tolerances("prepare_presentation")
                    choices = []
                    candidate_errors = []
                    lift_candidates = (0.0, 0.08)
                    retract_candidates = (0.0, 0.05, 0.10, 0.15)
                    lateral_candidates = (0.0,)
                    lateral_sign = -float(np.sign(np.dot(target["extract_base"], target["row_direction"]))) or 1.0
                    if target["extract_base"][2] < LOW_SHELF_AIM_Z_MAX_M:
                        lift_candidates = (0.16, 0.24, 0.0, 0.08)
                        retract_candidates = (0.15, 0.10, 0.05, 0.0)
                        central_lateral = min(0.24, abs(float(np.dot(target["extract_base"], target["row_direction"]))))
                        lateral_candidates = tuple(dict.fromkeys((central_lateral, 0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24)))
                    candidate_poses = [
                        (
                            lift_delta, retract_distance, lateral_sign * lateral_offset,
                            target["extract_base"]
                            + target["opening_normal"] * retract_distance
                            + target["row_direction"] * (lateral_sign * lateral_offset)
                            + np.array([0.0, 0.0, lift_delta]),
                        )
                        for lift_delta in lift_candidates
                        for retract_distance in retract_candidates
                        for lateral_offset in lateral_candidates
                    ]
                    if args.ik_recovery and not args.separate_turn:
                        def folded_paths(start, goal, seed):
                            return turn_waypoints(
                                kinematics, collision, item["name"], locked_book_poses, start, goal,
                                seed=seed, deadline=min(planning_deadline, time.monotonic()+35.),
                                angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                                self_min=SELF_COLLISION_TOLERANCE_M, environment_min=environment_collision_tolerance,
                                clearance_min=POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
                            )

                        coupled = center_turn(
                            kinematics, start, target, attached_path_metrics,
                            angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                            self_min=SELF_COLLISION_TOLERANCE_M, environment_min=environment_collision_tolerance,
                            clearance_min=POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
                            deadline=min(time.monotonic()+22., planning_deadline),
                            waypoints=folded_paths if args.kinematic else None,
                            detour=(lambda a, b, seed: presentation_rrt_path(
                                a, b, seed=seed, deadline=planning_deadline)) if args.kinematic else None,
                        )
                        if coupled is not None:
                            choices.append(coupled)
                            candidate_poses = []
                            print(f"CENTER_TURN_IK={item['name']} frames={len(coupled['path'])-1}", flush=True)
                    for lift_delta, retract_distance, lateral_offset, candidate in candidate_poses:
                        if len(choices) >= 6:
                            break
                        for attempt in range(12 if target["extract_base"][2] < LOW_SHELF_AIM_Z_MAX_M else 6):
                                if time.monotonic() >= planning_deadline:
                                    candidate_errors.append({
                                        "stage": "planning_deadline", "lift_delta_m": lift_delta,
                                        "retract_distance_m": retract_distance, "attempt": attempt,
                                    })
                                    break
                                presentation_angle = 0.0 if target["extract_base"][2] >= LOW_SHELF_AIM_Z_MAX_M or attempt == 0 else math.radians(10.0 if attempt % 2 else -10.0)
                                present_rotation = target["presentation_rotation"] @ rotation_exp(
                                    np.array([0.0, presentation_angle, 0.0])
                                )
                                prepare_rotation = extract_rotation if target["extract_base"][2] >= LOW_SHELF_AIM_Z_MAX_M else present_rotation
                                initial = np.zeros(len(ARM_JOINTS)) if attempt % 2 == 0 else start_arm
                                if attempt == 0 and diffusion_initial is not None:
                                    initial = diffusion_initial
                                try:
                                    prepare_arm = nearest_arm_branch(
                                        kinematics,
                                        start_arm,
                                        kinematics.solve(
                                            initial,
                                            candidate,
                                            prepare_rotation,
                                            restarts=12,
                                            random_scale=2.5,
                                            max_iterations=250,
                                            position_tolerance=position_tolerance,
                                            orientation_tolerance=orientation_tolerance,
                                            seed=600 + attempt,
                                        ),
                                    )
                                except ValueError:
                                    continue
                                start_action = start.copy()
                                try:
                                    prepare_arm, prepare_repair = repair_presentation_endpoint(
                                        prepare_arm, candidate, prepare_rotation,
                                        position_tolerance, orientation_tolerance, planning_deadline, start_arm,
                                    )
                                except (ValueError, StopIteration) as error:
                                    candidate_errors.append({
                                        "stage": "prepare_endpoint_repair", "lift_delta_m": lift_delta,
                                        "retract_distance_m": retract_distance, "error": str(error),
                                    })
                                    continue
                                prepare_action = np.append(prepare_arm, target["close_finger_position"])
                                prepare_endpoint_metrics = attached_path_metrics(prepare_action[None, :])
                                if (
                                    prepare_endpoint_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                    or prepare_endpoint_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                    or prepare_endpoint_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                    or prepare_endpoint_metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M
                                ):
                                    candidate_errors.append({
                                        "stage": "prepare_endpoint", "lift_delta_m": lift_delta,
                                        "retract_distance_m": retract_distance, "metrics": prepare_endpoint_metrics,
                                    })
                                    continue
                                prepare_metrics, prepare_path = presentation_path_metrics(start_action, prepare_action, return_actions=True)
                                prepare_arm_radius = collision.arm_radial_max(prepare_action)
                                prepare_path_radius_limit = max(WORKSPACE_RADIUS_M, collision.arm_radial_max(start_action))
                                prepare_book_radius = book_radius_for_actions(prepare_action)
                                prepare_planner = "joint_interpolation"
                                if (
                                    prepare_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                    or prepare_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                    or prepare_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                    or prepare_arm_radius > WORKSPACE_RADIUS_M
                                    or prepare_metrics["arm_max_radius_m"] > prepare_path_radius_limit
                                ):
                                    direct_metrics = prepare_metrics
                                    if prepare_arm_radius > WORKSPACE_RADIUS_M:
                                        candidate_errors.append({
                                            "stage": "prepare_presentation", "lift_delta_m": lift_delta,
                                            "retract_distance_m": retract_distance, "arm_radius_m": prepare_arm_radius,
                                        })
                                        continue
                                    try:
                                        recovery = presentation_rrt_path(
                                            start_action, prepare_action, seed=args.seed + 600 + attempt,
                                            deadline=planning_deadline,
                                            workspace_entry=True,
                                        )
                                        prepare_path = recovery["actions"]
                                        prepare_metrics = attached_path_metrics(prepare_path)
                                        prepare_planner = "attached_book_rrt"
                                    except ValueError as error:
                                        print(
                                            f"PRESENTATION_RRT_REJECT={item['name']}/prepare_presentation "
                                            f"retract={retract_distance:.3f} lift={lift_delta:.3f} error={error}",
                                            flush=True,
                                        )
                                        candidate_errors.append({
                                            "stage": "prepare_presentation", "lift_delta_m": lift_delta,
                                            "retract_distance_m": retract_distance,
                                            "direct_metrics": direct_metrics, "error": str(error),
                                        })
                                        continue
                                    if (
                                        prepare_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                        or prepare_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                        or prepare_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                        or prepare_metrics["arm_max_radius_m"] > prepare_path_radius_limit
                                    ):
                                        candidate_errors.append({
                                            "stage": "prepare_presentation_rrt",
                                            "lift_delta_m": lift_delta, "retract_distance_m": retract_distance,
                                            "metrics": prepare_metrics,
                                        })
                                        continue
                                    print(
                                        f"PRESENTATION_RRT_PASS={item['name']}/prepare_presentation "
                                        f"frames={len(prepare_path) - 1} retract={retract_distance:.3f} lift={lift_delta:.3f}",
                                        flush=True,
                                    )
                                try:
                                    present_arm = nearest_arm_branch(
                                        kinematics,
                                        prepare_arm,
                                        kinematics.solve(
                                            np.zeros(len(ARM_JOINTS)) if attempt % 3 == 0 else prepare_arm,
                                            candidate,
                                            present_rotation,
                                            restarts=16,
                                            random_scale=2.5,
                                            max_iterations=250,
                                            position_tolerance=position_tolerance,
                                            orientation_tolerance=orientation_tolerance,
                                            seed=800 + attempt,
                                        ),
                                    )
                                except ValueError:
                                    continue
                                try:
                                    present_arm, present_repair = repair_presentation_endpoint(
                                        present_arm, candidate, present_rotation,
                                        position_tolerance, orientation_tolerance, planning_deadline, start_arm,
                                    )
                                except (ValueError, StopIteration) as error:
                                    candidate_errors.append({
                                        "stage": "present_endpoint_repair", "lift_delta_m": lift_delta,
                                        "retract_distance_m": retract_distance, "error": str(error),
                                    })
                                    continue
                                present_action = np.append(present_arm, target["close_finger_position"])
                                present_endpoint_metrics = attached_path_metrics(present_action[None, :])
                                if (
                                    present_endpoint_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                    or present_endpoint_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                    or present_endpoint_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                    or present_endpoint_metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M
                                ):
                                    candidate_errors.append({
                                        "stage": "present_endpoint", "lift_delta_m": lift_delta,
                                        "retract_distance_m": retract_distance, "metrics": present_endpoint_metrics,
                                    })
                                    continue
                                rotation_metrics, rotation_path = presentation_path_metrics(prepare_action, present_action, samples=180, return_actions=True)
                                rotation_planner = "joint_interpolation"
                                if (
                                    rotation_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                    or rotation_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                    or rotation_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                    or rotation_metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M
                                ):
                                    direct_metrics = rotation_metrics
                                    try:
                                        recovery = presentation_rrt_path(
                                            prepare_action, present_action, seed=args.seed + 800 + attempt,
                                            deadline=planning_deadline,
                                        )
                                        rotation_path = recovery["actions"]
                                        rotation_metrics = attached_path_metrics(rotation_path)
                                        rotation_planner = "attached_book_rrt"
                                    except ValueError as error:
                                        print(
                                            f"PRESENTATION_RRT_REJECT={item['name']}/rotate_to_user "
                                            f"retract={retract_distance:.3f} lift={lift_delta:.3f} error={error}",
                                            flush=True,
                                        )
                                        candidate_errors.append({
                                            "stage": "rotate_to_user", "lift_delta_m": lift_delta,
                                            "retract_distance_m": retract_distance,
                                            "direct_metrics": direct_metrics, "error": str(error),
                                        })
                                        continue
                                    if (
                                        rotation_metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                        or rotation_metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                        or rotation_metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                        or rotation_metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M
                                    ):
                                        candidate_errors.append({
                                            "stage": "rotate_to_user_rrt", "lift_delta_m": lift_delta,
                                            "retract_distance_m": retract_distance, "metrics": rotation_metrics,
                                        })
                                        continue
                                    print(
                                        f"PRESENTATION_RRT_PASS={item['name']}/rotate_to_user "
                                        f"frames={len(rotation_path) - 1} retract={retract_distance:.3f} lift={lift_delta:.3f}",
                                        flush=True,
                                    )
                                choices.append({
                                    "candidate": candidate.copy(), "prepare_arm": prepare_arm, "present_arm": present_arm,
                                    "prepare_metrics": prepare_metrics, "rotation_metrics": rotation_metrics,
                                    "prepare_endpoint_arm_radius_m": prepare_arm_radius,
                                    "prepare_endpoint_book_radius_m": prepare_book_radius,
                                    "path": np.concatenate((prepare_path, rotation_path[1:]), axis=0),
                                    "prepare_path": prepare_path, "rotation_path": rotation_path,
                                    "attempt": attempt, "retract_distance_m": retract_distance, "lift_delta_m": lift_delta,
                                    "lateral_offset_m": lateral_offset,
                                    "prepare_planner": prepare_planner, "rotation_planner": rotation_planner,
                                    "prepare_endpoint_repair": prepare_repair, "present_endpoint_repair": present_repair,
                                    "presentation_angle_deg": math.degrees(presentation_angle),
                                    "present_rotation": present_rotation.copy(),
                                })
                                if len(choices) >= 6:
                                    break
                    if not choices:
                        summary["presentation_planning"] = {"candidate_errors": candidate_errors}
                        raise ValueError("prepare_presentation/rotate_to_user 没有满足碰撞和 750 mm 圆柱约束的 IK 路径")
                    ranked = rank_paths(kinematics, [choice["path"] for choice in choices], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)
                    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
                    if not valid:
                        raise ValueError("展示阶段没有满足关节跳变与限位约束的完整路径")
                    valid.sort(key=lambda item: (
                        item["path_score"], item["max_normalized_control_step"], item["index"],
                    ))
                    selected = valid[0]
                    choice = choices[selected["index"]]
                    target["presentation_rotation"] = choice["present_rotation"].copy()
                    target["prepare_base"] = choice.get("prepare_base", choice["candidate"]).copy()
                    target["present_base"] = choice["candidate"].copy()
                    target["lower_base"] = choice["candidate"].copy()
                    target["lower_base"][2] = PRESENT_HEIGHT_WORLD_M - BASE_HEIGHT_M
                    tcp_to_book = np.linalg.inv(np.asarray(
                        summary["constraint_assist"]["tcp_world_at_lock"], dtype=float,
                    )) @ np.asarray(summary["constraint_assist"]["book_world_at_lock"], dtype=float)
                    target["extend_base"] = presentation_tcp_base(
                        tcp_to_book, target["presentation_rotation"], item["height"],
                    )
                    summary["presentation_planning"] = {
                        "attempt": choice["attempt"], "retract_distance_m": choice["retract_distance_m"],
                        "lift_delta_m": choice["lift_delta_m"], "lateral_offset_m": choice["lateral_offset_m"],
                        "prepare_base": target["prepare_base"],
                        "lower_base": target["lower_base"], "prepare_path": choice["prepare_metrics"],
                        "prepare_endpoint_arm_radius_m": choice["prepare_endpoint_arm_radius_m"],
                        "prepare_endpoint_book_radius_m": choice["prepare_endpoint_book_radius_m"],
                        "rotation_path": choice["rotation_metrics"], "path_selection": selected,
                        "prepare_planner": choice["prepare_planner"], "rotation_planner": choice["rotation_planner"],
                        "prepare_endpoint_repair": choice["prepare_endpoint_repair"],
                        "present_endpoint_repair": choice["present_endpoint_repair"],
                        "presentation_angle_deg": choice["presentation_angle_deg"],
                        "requested_presentation_rotation": requested_presentation_rotation,
                        "workspace_entry_stage": "prepare_presentation",
                    }
                    print(
                        f"PRESENTATION_PLAN_PASS={item['name']} attempt={choice['attempt']} "
                        f"score={selected['path_score']:.6f} tcp_length={selected['tcp_path_length_m']:.6f}",
                        flush=True,
                    )
                    return choice["prepare_arm"], choice["present_arm"], choice["prepare_path"], choice["rotation_path"]

                def plan_lower():
                    start = robot.get_joint_positions()[action_indices].copy()
                    start_arm = start[:7]
                    position_tolerance, orientation_tolerance = solver_tolerances("lower_to_1500")
                    planning_deadline = time.monotonic() + args.align_planning_timeout
                    base_position = np.asarray(target["lower_base"], dtype=float).copy()
                    diffusion_initial = diffusion_seed("lower_to_1500", base_position, target["presentation_rotation"])
                    radial_direction = -base_position[:2] / max(float(np.linalg.norm(base_position[:2])), 1e-12)
                    choices = []
                    candidate_errors = []
                    for inward_offset in (0.0, 0.02, 0.04, 0.06, 0.08):
                        goal_position = base_position.copy()
                        goal_position[:2] += radial_direction * inward_offset
                        for attempt in range(10):
                            if time.monotonic() >= planning_deadline:
                                break
                            try:
                                candidate = kinematics.solve(
                                    diffusion_initial if attempt == 0 and diffusion_initial is not None else (
                                        start_arm if attempt % 2 == 0 else np.zeros(len(ARM_JOINTS))
                                    ),
                                    goal_position, target["presentation_rotation"],
                                    restarts=16, random_scale=2.0, max_iterations=250,
                                    position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
                                    seed=500 + attempt + int(round(inward_offset * 1000)),
                                    deadline=min(planning_deadline, time.monotonic() + 12.0),
                                )
                            except ValueError as error:
                                candidate_errors.append({
                                    "inward_offset_m": inward_offset, "attempt": attempt, "error": str(error),
                                })
                                continue
                            candidate = nearest_arm_branch(kinematics, start_arm, candidate)
                            goal = np.append(candidate, target["close_finger_position"])
                            endpoint_metrics = attached_path_metrics(goal[None, :])
                            endpoint_valid = (
                                endpoint_metrics["self_clearance_min_m"] >= SELF_COLLISION_TOLERANCE_M
                                and endpoint_metrics["environment_clearance_min_m"] >= environment_collision_tolerance
                                and endpoint_metrics["book_obstacle_clearance_min_m"] >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                and endpoint_metrics["arm_max_radius_m"] <= WORKSPACE_RADIUS_M
                            )
                            if not endpoint_valid:
                                candidate_errors.append({
                                    "inward_offset_m": inward_offset, "attempt": attempt,
                                    "endpoint_metrics": endpoint_metrics,
                                })
                                continue
                            metrics, path = presentation_path_metrics(start, goal, samples=150, return_actions=True)
                            if (
                                metrics["self_clearance_min_m"] >= SELF_COLLISION_TOLERANCE_M
                                and metrics["environment_clearance_min_m"] >= environment_collision_tolerance
                                and metrics["book_obstacle_clearance_min_m"] >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                and metrics["arm_max_radius_m"] <= WORKSPACE_RADIUS_M
                            ):
                                choices.append({
                                    "candidate": candidate, "position": goal_position.copy(), "metrics": metrics,
                                    "path": path, "attempt": attempt, "inward_offset_m": inward_offset,
                                    "planner": "joint_interpolation",
                                })
                                continue
                            try:
                                recovery = presentation_rrt_path(
                                    start, goal, seed=args.seed + attempt + int(round(inward_offset * 1000)),
                                    deadline=planning_deadline,
                                )
                                metrics = attached_path_metrics(recovery["actions"])
                                if (
                                    metrics["self_clearance_min_m"] >= SELF_COLLISION_TOLERANCE_M
                                    and metrics["environment_clearance_min_m"] >= environment_collision_tolerance
                                    and metrics["book_obstacle_clearance_min_m"] >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                    and metrics["arm_max_radius_m"] <= WORKSPACE_RADIUS_M
                                ):
                                    choices.append({
                                        "candidate": candidate, "position": goal_position.copy(), "metrics": metrics,
                                        "path": recovery["actions"], "attempt": attempt,
                                        "inward_offset_m": inward_offset, "planner": "attached_book_rrt",
                                        "rrt_selection": recovery["selection"],
                                    })
                            except ValueError as error:
                                candidate_errors.append({
                                    "inward_offset_m": inward_offset, "attempt": attempt, "rrt_error": str(error),
                                })
                    if not choices:
                        summary["lower_planning"] = {"candidate_errors": candidate_errors}
                        raise ValueError("lower_to_1500 没有满足碰撞和圆柱约束的 IK 路径")
                    ranked = rank_paths(kinematics, [choice["path"] for choice in choices], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)
                    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
                    if not valid:
                        raise ValueError("lower_to_1500 没有满足单步关节跳变限制的完整路径")
                    valid.sort(key=lambda item: (
                        item["path_score"], item["max_normalized_control_step"], item["index"],
                    ))
                    selected = valid[0]
                    choice = choices[selected["index"]]
                    target["lower_base"] = choice["position"].copy()
                    summary["lower_planning"] = {
                        "path_selection": selected, "candidate_count": len(choices),
                        "inward_offset_m": choice["inward_offset_m"], "lower_base": target["lower_base"],
                        "planner": choice["planner"], "candidate_errors": candidate_errors,
                    }
                    print(
                        f"LOWER_PLAN_PASS={item['name']} attempt={choice['attempt']} "
                        f"inward={choice['inward_offset_m']:.3f} planner={choice['planner']} "
                        f"score={selected['path_score']:.6f}", flush=True,
                    )
                    return choice["candidate"], choice["path"]

                def plan_extend_once(*, direct_only):
                    start = targets[action_indices].copy()
                    start_arm = start[:7]
                    tcp_to_book = np.linalg.inv(np.asarray(
                        summary["constraint_assist"]["tcp_world_at_lock"], dtype=float
                    )) @ np.asarray(summary["constraint_assist"]["book_world_at_lock"], dtype=float)
                    base_world = usd_world(base_prim, UsdGeom, Usd)
                    target["extend_base"] = presentation_tcp_base(
                        tcp_to_book, target["presentation_rotation"], item["height"],
                    )
                    center_position = target["lower_base"].copy()
                    center_position[1] = target["extend_base"][1]
                    center_position[2] = target["extend_base"][2]
                    candidate_metrics = []

                    def solve_segment(segment, initial, position, enforce_workspace, success_limit=None):
                        segment_start = np.append(initial, target["close_finger_position"])
                        diffusion_initial = diffusion_seed("extend_to_user", position, target["presentation_rotation"])
                        choices = []
                        for attempt in range(24):
                            try:
                                candidate = kinematics.solve(
                                    diffusion_initial if attempt == 0 and diffusion_initial is not None else (
                                        initial if attempt % 2 == 0 else np.zeros(len(ARM_JOINTS))
                                    ),
                                    position, target["presentation_rotation"],
                                    restarts=16, random_scale=2.0, max_iterations=250,
                                    position_tolerance=0.006, orientation_tolerance=math.radians(3.0),
                                    seed=900 + attempt,
                                )
                            except ValueError as error:
                                candidate_metrics.append({"segment": segment, "attempt": attempt, "ik_error": str(error)})
                                continue
                            candidate = nearest_arm_branch(kinematics, initial, candidate)
                            goal = np.append(candidate, target["close_finger_position"])
                            metrics, path = presentation_path_metrics(segment_start, goal, samples=240, return_actions=True)
                            book_pose = base_world @ kinematics.pose(candidate) @ tcp_to_book
                            book_center = book_pose[:3, 3] + book_pose[:3, :3] @ np.array([0.0, 0.0, item["height"] / 2.0])
                            book_min_radius, book_max_radius = radial_bounds(book_corners(book_pose, item))
                            center_error = float(np.linalg.norm(book_center - PRESENTATION_BOOK_CENTER_WORLD))
                            candidate_metrics.append({
                                "segment": segment, "attempt": attempt, "candidate": candidate,
                                "book_center_world_m": book_center, "book_center_error_m": center_error, **metrics,
                            })
                            endpoint_metrics = attached_path_metrics(goal[None, :])
                            endpoint_valid = (
                                endpoint_metrics["self_clearance_min_m"] >= SELF_COLLISION_TOLERANCE_M
                                and endpoint_metrics["environment_clearance_min_m"] >= environment_collision_tolerance
                                and endpoint_metrics["book_obstacle_clearance_min_m"] >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                and (not enforce_workspace or endpoint_metrics["arm_max_radius_m"] <= WORKSPACE_RADIUS_M)
                                and (segment != "forward" or center_error <= presentation_center_tolerance)
                            )
                            direct_path_invalid = (
                                metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                or metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                or metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                or (enforce_workspace and metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M)
                            )
                            if direct_path_invalid and endpoint_valid and not direct_only:
                                def attached_path_valid(candidate_path):
                                    candidate_metrics_now = attached_path_metrics(candidate_path)
                                    return (
                                        candidate_metrics_now["book_obstacle_clearance_min_m"] >= POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                        and (not enforce_workspace or candidate_metrics_now["arm_max_radius_m"] <= WORKSPACE_RADIUS_M)
                                    )
                                try:
                                    recovery = plan_joint_rrt_path(
                                        kinematics, collision, segment_start, goal,
                                        target_id=item["name"],
                                        self_clearance_min=SELF_COLLISION_TOLERANCE_M,
                                        environment_clearance_min=environment_collision_tolerance,
                                        angular_step=JOINT_ROTATION_STEP_RAD,
                                        lift_step=LIFT_TRANSLATION_STEP_M,
                                        seed=900 + attempt, path_validator=attached_path_valid,
                                    )
                                    path = recovery["actions"]
                                    metrics = attached_path_metrics(path)
                                    candidate_metrics.append({
                                        "segment": segment, "attempt": attempt, "candidate": candidate,
                                        "book_center_world_m": book_center, "book_center_error_m": center_error,
                                        **metrics, "rrt_selection": recovery["selection"],
                                    })
                                except ValueError as error:
                                    candidate_metrics.append({
                                        "segment": segment, "attempt": attempt,
                                        "rrt_error": str(error),
                                    })
                            if (
                                metrics["self_clearance_min_m"] < SELF_COLLISION_TOLERANCE_M
                                or metrics["environment_clearance_min_m"] < environment_collision_tolerance
                                or metrics["book_obstacle_clearance_min_m"] < POST_EXTRACT_SHELF_CLEARANCE_MIN_M
                                or (enforce_workspace and metrics["arm_max_radius_m"] > WORKSPACE_RADIUS_M)
                                or (segment == "forward" and center_error > presentation_center_tolerance)
                            ):
                                continue
                            choices.append({
                                "candidate": candidate, "metrics": metrics, "path": path,
                                "book_center": book_center, "book_min_radius": book_min_radius,
                                "book_max_radius": book_max_radius, "attempt": attempt,
                            })
                            if success_limit is not None and len(choices) >= success_limit:
                                break
                        return choices

                    initial_center = center_position.copy()
                    center_choices = solve_segment("center", start_arm, center_position, True, success_limit=4)
                    # A diagonal exit changes the approach to the handoff. If holding
                    # the lower-stage X is infeasible, try the base centerline while
                    # retaining the same height, orientation, cylinder and clearance tests.
                    if not center_choices and args.extraction_mode == "free" and abs(center_position[0]) > 1e-6:
                        center_position[0] = 0.
                        print(f"EXTENSION_CENTER_RETRY={item['name']} x={initial_center[0]:.6f}->0", flush=True)
                        center_choices = solve_segment("center", start_arm, center_position, True, success_limit=4)
                    if not center_choices:
                        raise ValueError("extend_to_user/center 没有满足 IK、碰撞和圆柱约束的路径")
                    combined = []
                    for center in center_choices:
                        forward_choices = solve_segment(
                            "forward", center["candidate"], target["extend_base"], False, success_limit=4,
                        )
                        for forward in forward_choices:
                            combined.append({
                                "center": center, "forward": forward,
                                "path": np.concatenate((center["path"], forward["path"][1:]), axis=0),
                            })
                    if not combined:
                        raise ValueError("extend_to_user 没有从居中到 0.6 m 递书目标的完整路径")
                    ranked = rank_paths(kinematics, [choice["path"] for choice in combined], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)
                    ranked = sorted(ranked, key=lambda item: (
                        item["max_normalized_control_step"], item["weighted_tcp_path_length_m"],
                        item["normalized_joint_travel"], item["path_score"], item["index"],
                    ))
                    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
                    if not valid:
                        raise ValueError("extend_to_user 没有满足关节跳变与限位约束的完整路径")
                    selected = valid[0]
                    choice = combined[selected["index"]]
                    center, forward = choice["center"], choice["forward"]
                    summary["extension_planning"] = {
                        "direct_only": direct_only,
                        "initial_center_tcp_base": initial_center,
                        "centerline_retry": bool(initial_center[0] != center_position[0]),
                        "presentation_book_center_world_m": PRESENTATION_BOOK_CENTER_WORLD,
                        "presentation_book_center_tolerance_m": tolerances.get("present_center_m", PRESENT_BOOK_CENTER_TOLERANCE_M),
                        "center_tcp_base": center_position, "forward_tcp_base": target["extend_base"],
                        "predicted_book_center_world_m": forward["book_center"],
                        "center_path": center["metrics"], "forward_path": forward["metrics"],
                        "book_min_radius_m": forward["book_min_radius"], "book_max_radius_m": forward["book_max_radius"],
                        "candidate_metrics": candidate_metrics, "path_selection": selected,
                        "path_selection_priority": ["minimum_control_step", "weighted_tcp_path_length", "normalized_joint_travel"],
                        "complete_center_to_forward_candidate_count": len(combined),
                        "workspace_radius_enforced_for_centering": True,
                        "workspace_radius_enforced_for_forward_extension": False,
                    }
                    print(f"EXTENSION_FULL_PATH_PASS={item['name']} score={selected['path_score']:.6f}", flush=True)
                    return center["candidate"], forward["candidate"], center["path"], forward["path"]

                def plan_extend():
                    started = time.monotonic()
                    if args.prefer_direct_extension:
                        try:
                            plan = plan_extend_once(direct_only=True)
                        except ValueError as error:
                            summary["extension_direct_failure"] = str(error)
                            print(f"EXTENSION_DIRECT_FALLBACK={item['name']} {error}", flush=True)
                        else:
                            summary["extension_planning"]["planning_s"] = time.monotonic() - started
                            return plan
                    plan = plan_extend_once(direct_only=False)
                    summary["extension_planning"]["planning_s"] = time.monotonic() - started
                    return plan

                def joint_stage(stage_name, goal_arm, finger=0.0, enforce_arm_cylinder=False, exclude_target=False, workspace_entry=False, record_completion=True, planned_path=None):
                    nonlocal global_frame, current_contact_frame, current_contact_stage, observed_self_clearance, observed_environment_clearance
                    current_contact_stage = stage_name
                    if stage_name in ("raise", "environment_scan", "environment_scan_return"):
                        stage_yaw_anchors[stage_name] = float(robot.get_joint_positions()[arm_indices][1])
                    print(f"STAGE_START={item['name']}/{stage_name}", flush=True)
                    if args.status_file is not None:
                        write_json(args.status_file, {
                            "target_id": item["name"], "episode_index": episode_index + episode_offset,
                            "stage": stage_name, "physics_frame": global_frame,
                            "recorded_step": record_index, "completed_stages": summary["completed_stages"], "status": "running",
                        })
                    goal = targets.copy()
                    goal[arm_indices] = nearest_arm_branch(kinematics, robot.get_joint_positions()[arm_indices], goal_arm)
                    goal[dof_indices["finger_left_joint"]] = finger
                    goal[dof_indices["finger_right_joint"]] = finger
                    executed_frames = 0
                    cycle_limit = args.replan_max_cycles
                    cycle = 0
                    planned_index = 0
                    if planned_path is not None:
                        planned_path = np.asarray(planned_path, dtype=float).reshape((-1, len(ACTION_JOINTS)))
                        if len(planned_path) < 2 or not np.isfinite(planned_path).all():
                            raise ValueError(f"{stage_name} 提供的完整路径无效")
                    while cycle < cycle_limit:
                        start = robot.get_joint_positions().copy()
                        start_action = start[action_indices]
                        goal_action = np.append(
                            nearest_arm_branch(kinematics, start[arm_indices], goal[arm_indices]),
                            finger,
                        )
                        if planned_path is None:
                            full_path = interpolate_joint_path(
                                kinematics, start_action, goal_action, 1,
                                JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                            )
                        else:
                            if not 0 <= planned_index < len(planned_path):
                                raise RuntimeError(
                                    f"{stage_name} 路径进度无效: index={planned_index}, path_frames={len(planned_path) - 1}"
                                )
                            continuation = planned_path[planned_index:]
                            if len(continuation) > 1 and np.allclose(start_action, continuation[0], rtol=0., atol=1e-8):
                                connection = start_action[None]
                            else:
                                connection = interpolate_joint_path(
                                    kinematics, start_action, continuation[0], 1,
                                    JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M,
                                )
                            connection_frames = len(connection) - 1
                            full_path = connection
                            if len(continuation) > 1:
                                full_path = np.concatenate((full_path, continuation[1:]), axis=0)
                        if cycle == 0:
                            cycle_limit = max(
                                args.replan_max_cycles,
                                math.ceil((len(full_path) - 1) / (args.replan_execute - 2 if active_policy is not None else args.replan_execute)) + 20,
                            )
                        selection = rank_paths(kinematics, [full_path], JOINT_ROTATION_STEP_RAD, LIFT_TRANSLATION_STEP_M)[0]
                        self_path, environment_path = collision.clearance_components(
                            full_path, item["name"] if exclude_target else None,
                        )
                        radius_path = collision.arm_radial_max(full_path)
                        start_arm_radius = collision.arm_radial_max(start_action)
                        workspace_path = radius_path if not workspace_entry else radius_path[-1:]
                        workspace_radius_limit = max(WORKSPACE_RADIUS_M, start_arm_radius) + 0.002 if workspace_entry else WORKSPACE_RADIUS_M + 0.002
                        book_obstacle_min = None
                        if stage_name in ("prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"):
                            book_obstacle_min = attached_path_metrics(full_path)["book_obstacle_clearance_min_m"]
                            selection["book_obstacle_clearance_min_m"] = book_obstacle_min

                        def path_is_invalid():
                            return (
                                not selection["control_step_valid"]
                                or not selection["joint_limits_valid"]
                                or (
                                    stage_name in ("raise", "environment_scan", "environment_scan_return")
                                    and not base_yaw_path_metrics(
                                        full_path, stage_yaw_anchors[stage_name], MAX_STAGE_YAW_TRAVEL_RAD,
                                    )["base_yaw_path_valid"]
                                )
                                or self_path.min() < SELF_COLLISION_TOLERANCE_M
                                or environment_path.min() < environment_collision_tolerance
                                or (book_obstacle_min is not None and book_obstacle_min < POST_EXTRACT_SHELF_CLEARANCE_MIN_M)
                                or (enforce_arm_cylinder and workspace_path.max() > WORKSPACE_RADIUS_M + 0.002)
                                or (workspace_entry and radius_path.max() > workspace_radius_limit)
                            )

                        path_invalid = path_is_invalid() and not args.execute_infeasible
                        if path_invalid and stage_name in ("prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"):
                            try:
                                recovery = presentation_rrt_path(
                                    start_action, goal_action,
                                    seed=args.seed + cycle + (600 if stage_name == "prepare_presentation" else 800),
                                    enforce_workspace=enforce_arm_cylinder,
                                    workspace_entry=workspace_entry,
                                )
                                full_path = recovery["actions"]
                                selection = recovery["selection"]
                                self_path, environment_path = collision.clearance_components(
                                    full_path, item["name"] if exclude_target else None,
                                )
                                radius_path = collision.arm_radial_max(full_path)
                                workspace_path = radius_path if not workspace_entry else radius_path[-1:]
                                path_invalid = path_is_invalid()
                                if not path_invalid:
                                    planned_path = full_path.copy()
                                    planned_index = 0
                                summary.setdefault("presentation_rrt_recoveries", []).append({
                                    "stage": stage_name, "cycle": cycle,
                                    "success": not path_invalid, "selection": selection,
                                })
                            except ValueError as error:
                                summary.setdefault("presentation_rrt_recoveries", []).append({
                                    "stage": stage_name, "cycle": cycle, "success": False, "error": str(error),
                                })
                        if path_invalid:
                            raise RuntimeError(
                                f"{stage_name} 完整关节路径不可行: self={self_path.min():.6f}, "
                                f"environment={environment_path.min():.6f}, radius={workspace_path.max():.6f}, "
                                f"book_obstacle={book_obstacle_min}, control_step={selection['control_step_valid']}, "
                                f"joint_limits={selection['joint_limits_valid']}, enforce_workspace={enforce_arm_cylinder}"
                            )
                        steps = min(len(full_path) - 1, args.replan_execute)
                        summary["receding_horizon"]["planned_paths"].append({
                            "stage": stage_name, "cycle": cycle, "frame": global_frame,
                            "execution_frames": steps, "cycle_limit": cycle_limit,
                            "full_path_to_goal": True,
                            "planned_path_supplied": planned_path is not None,
                            "planned_path_index": planned_index,
                            **base_yaw_path_metrics(
                                full_path,
                                stage_yaw_anchors.get(stage_name),
                                MAX_STAGE_YAW_TRAVEL_RAD if stage_name in ("raise", "environment_scan", "environment_scan_return") else None,
                            ),
                            **selection,
                        })
                        print(
                            f"FULL_JOINT_PATH stage={stage_name} cycle={cycle} frames={len(full_path)-1} "
                            f"execute={steps} cycle_limit={cycle_limit} score={selection['path_score']:.6f} "
                            f"yaw={math.degrees(full_path[-1, 1] - full_path[0, 1]):.3f}deg", flush=True,
                        )
                        for local_frame in range(1, steps + 1):
                            targets[:] = start
                            targets[arm_indices] = full_path[local_frame, :7]
                            controlled_finger = nominal_finger_command(stage_name, full_path[local_frame, -1])
                            targets[dof_indices["finger_left_joint"]] = controlled_finger
                            targets[dof_indices["finger_right_joint"]] = controlled_finger
                            command_robot(targets.copy())
                            global_frame += 1
                            current_contact_frame = global_frame
                            executed_frames += 1
                            step_world(force_render=local_frame == steps)
                            require_post_extract_clearance(stage_name, enforce_arm_cylinder, workspace_radius_limit)
                            if global_frame == 1:
                                print(f"DRIVE_FIRST_COMMAND={{'joint_positions': {targets.tolist()}, 'velocity_mode': 'finite_difference'}}", flush=True)
                                print(f"DRIVE_FIRST_POSITIONS={robot.get_joint_positions().tolist()}", flush=True)
                                print(f"DRIVE_FIRST_EFFORTS={robot.get_measured_joint_efforts().tolist()}", flush=True)
                            if global_frame % 5 == 0 or local_frame == steps:
                                actual_action = robot.get_joint_positions()[action_indices]
                                self_clearance, environment_clearance = collision.clearance_components(
                                    actual_action, item["name"] if exclude_target else None
                                )
                                observed_self_clearance = min(observed_self_clearance, self_clearance)
                                observed_environment_clearance = min(observed_environment_clearance, environment_clearance)
                                radius = collision.arm_radial_max(actual_action)
                                workspace_due = enforce_arm_cylinder and (not workspace_entry or local_frame == steps)
                                if enforce_arm_cylinder and summary.get("constraint_assist"):
                                    record_book_workspace(stage_name)
                                if not args.execute_infeasible and (
                                    self_clearance < SELF_COLLISION_TOLERANCE_M
                                    or environment_clearance < environment_collision_tolerance
                                    or (enforce_arm_cylinder and radius > workspace_radius_limit)
                                    or (workspace_due and radius > WORKSPACE_RADIUS_M + 0.002)
                                ):
                                    raise RuntimeError(
                                        f"{stage_name} 路径检查失败: self={self_clearance:.6f}, "
                                        f"environment={environment_clearance:.6f}, radius={radius:.6f}"
                                    )
                            if global_frame % args.record_every == 0 or local_frame == steps:
                                record(stage_name, global_frame)
                        goal_arm = full_path[-1, :7].copy()
                        if planned_path is not None:
                            planned_index = min(
                                len(planned_path) - 1,
                                planned_index + max(0, steps - connection_frames),
                            )
                        if steps == len(full_path) - 1:
                            break
                        cycle += 1
                    else:
                        raise RuntimeError(f"{stage_name} 完整路径滚动执行超过 {cycle_limit} 个周期")
                    active_tcp = kinematics.pose(goal_arm)
                    target["active_tcp_base"] = active_tcp[:3, 3].copy()
                    target["active_rotation"] = active_tcp[:3, :3].copy()
                    goal[arm_indices] = goal_arm
                    settled = False
                    for settle_frame in range(JOINT_SETTLE_MAX_FRAMES):
                        settle_targets = goal.copy()
                        controlled_finger = nominal_finger_command(stage_name, settle_targets[dof_indices["finger_left_joint"]])
                        settle_targets[dof_indices["finger_left_joint"]] = controlled_finger
                        settle_targets[dof_indices["finger_right_joint"]] = controlled_finger
                        command_robot(settle_targets)
                        global_frame += 1
                        current_contact_frame = global_frame
                        step_world()
                        require_post_extract_clearance(stage_name, enforce_arm_cylinder, workspace_radius_limit)
                        if global_frame % 5 == 0:
                            actual_action = robot.get_joint_positions()[action_indices]
                            self_clearance, environment_clearance = collision.clearance_components(
                                actual_action, item["name"] if exclude_target else None
                            )
                            observed_self_clearance = min(observed_self_clearance, self_clearance)
                            observed_environment_clearance = min(observed_environment_clearance, environment_clearance)
                            radius = collision.arm_radial_max(actual_action)
                            if enforce_arm_cylinder and summary.get("constraint_assist"):
                                record_book_workspace(stage_name)
                            if not args.execute_infeasible and (
                                self_clearance < SELF_COLLISION_TOLERANCE_M
                                or environment_clearance < environment_collision_tolerance
                                or (enforce_arm_cylinder and radius > workspace_radius_limit)
                            ):
                                raise RuntimeError(f"{stage_name} 收尾时发生碰撞或越界")
                        actual_positions = robot.get_joint_positions()
                        actual_arm = actual_positions[arm_indices]
                        goal_arm_nearest = nearest_arm_branch(kinematics, actual_arm, goal_arm)
                        finger_error = max(
                            abs(actual_positions[dof_indices["finger_left_joint"]] - finger),
                            abs(actual_positions[dof_indices["finger_right_joint"]] - finger),
                        )
                        if np.max(np.abs(actual_arm - goal_arm_nearest)) <= 0.010 and finger_error <= finger_position_tolerance:
                            settled = True
                            break
                        if global_frame % args.record_every == 0:
                            record(stage_name, global_frame)
                    print(f"JOINT_SETTLE={item['name']}/{stage_name} frames={settle_frame + 1} settled={settled}", flush=True)
                    actual_arm = robot.get_joint_positions()[arm_indices]
                    arm_error = np.abs(actual_arm - nearest_arm_branch(kinematics, actual_arm, goal_arm))
                    max_arm_error = float(arm_error.max())
                    final_positions = robot.get_joint_positions()
                    finger_error = max(
                        abs(final_positions[dof_indices["finger_left_joint"]] - finger),
                        abs(final_positions[dof_indices["finger_right_joint"]] - finger),
                    )
                    summary["tracking_metrics"].append({
                        "stage": stage_name, "max_joint_error": max_arm_error,
                        "finger_position_error_m": finger_error, "settled": settled,
                        "executed_frames": executed_frames, "replan_interval_frames": args.replan_execute,
                    })
                    if finger_error > finger_position_tolerance and not args.execute_infeasible:
                        raise RuntimeError(f"{stage_name} 手指未到位: error={finger_error:.6f}")
                    if max_arm_error > tolerances["joint_error_rad"] and not args.execute_infeasible:
                        raise RuntimeError(f"{stage_name} 实际关节到位失败: max_error={max_arm_error:.6f}")
                    if record_completion:
                        summary["completed_stages"].append(stage_name)
                    print(
                        f"STAGE_COMPLETE={item['name']}/{stage_name} frames={executed_frames} "
                        f"record_completion={record_completion}", flush=True,
                    )

                def scan_environment_with_arm(raised_arm):
                    nonlocal lidars, latest_scans
                    if not args.arm_environment_scan:
                        return
                    report_path = args.arm_scan_report
                    if report_path is not None:
                        report_path.parent.mkdir(parents=True, exist_ok=True)
                    expected = {
                        "profile": ARM_SCAN_PROFILE,
                        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                        "scene_sha256": hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                        "sensor_config_sha256": hashlib.sha256(SENSOR_CONFIG_PATH.read_bytes()).hexdigest(),
                        "arm_model_sha256": hashlib.sha256((PROJECT_ROOT / "Gripper_models" / "vla_gripper_arm.urdf").read_bytes()).hexdigest(),
                        "base_yaw_limit_rad": BASE_YAW_LIMIT_RAD,
                    }
                    scan_dir = current_dir / "environment_scan"
                    scan_dir.mkdir(exist_ok=True)

                    def valid_cache(data):
                        return (
                            isinstance(data, dict)
                            and data.get("ready") is True
                            and all(data.get(key) == value for key, value in expected.items())
                            and len(data.get("views", [])) == 2
                            and all(Path(view["data_file"]).is_file() and view.get("used_for_thickness") is False for view in data["views"])
                        )

                    lock = nullcontext() if report_path is None else open(report_path.with_suffix(".lock"), "w", encoding="utf-8")
                    with lock:
                        if report_path is not None:
                            fcntl.flock(lock, fcntl.LOCK_EX)
                        try:
                            cached = None
                            if report_path is not None and report_path.is_file():
                                try:
                                    cached = json.loads(report_path.read_text(encoding="utf-8"))
                                except (OSError, json.JSONDecodeError):
                                    cached = None
                            if valid_cache(cached):
                                views = []
                                for original in cached["views"]:
                                    view = dict(original)
                                    source = Path(view["data_file"])
                                    destination = scan_dir / source.name
                                    shutil.copyfile(source, destination)
                                    view["file"] = f"environment_scan/{source.name}"
                                    view["data_file"] = str(destination)
                                    views.append(view)
                                summary["environment_map"].update({
                                    "arm_views": views,
                                    "arm_scan_scope": "shared_scene_centered_spatial_mapping_not_thickness",
                                    "arm_scan_reused": True,
                                    "arm_scan_report": str(report_path),
                                    "arm_scan_degraded": cached.get("degraded", False),
                                    "arm_scan_errors": cached.get("lidar_errors", []),
                                })
                                print(f"ARM_SCAN_REUSE={report_path} views={len(views)} degraded={cached.get('degraded', False)}", flush=True)
                                return

                            if not lidars:
                                lidars = create_lidars(stage, sensor_config, usd_modules)
                            summary["environment_map"]["mapping_lidar_created_before_parallel_grasp"] = True
                            lower, upper = kinematics.lower[1], kinematics.upper[1]
                            offsets = (-SCAN_YAW_OFFSET_RAD, SCAN_YAW_OFFSET_RAD)
                            if raised_arm[1] + offsets[1] > upper:
                                offsets = (-2.0 * SCAN_YAW_OFFSET_RAD, 0.0)
                            elif raised_arm[1] + offsets[0] < lower:
                                offsets = (0.0, 2.0 * SCAN_YAW_OFFSET_RAD)
                            views = []
                            scan_errors = []
                            for view_index, yaw_offset in enumerate(offsets):
                                scan_arm = np.asarray(raised_arm, dtype=float).copy()
                                scan_arm[1] += yaw_offset
                                joint_stage(
                                    "environment_scan", scan_arm, 0.0,
                                    enforce_arm_cylinder=True, record_completion=False,
                                )
                                try:
                                    refresh_lidar_scans()
                                except RuntimeError as error:
                                    latest_scans["up"] = np.empty((0, 3))
                                    scan_errors.append({"view": view_index, "error": str(error)})
                                    print(f"ARM_SCAN_DEGRADED={item['name']} view={view_index} lidar_points=0 use_rgbd", flush=True)
                                down_scan = refresh_down_rgbd(active_aim=False)
                                lidar_world = usd_world(lidars["up"]["authoring"].prims[0], UsdGeom, Usd)
                                action = robot.get_joint_positions()[action_indices].copy()
                                data_file = scan_dir / f"view_{view_index:02d}.npz"
                                np.savez_compressed(
                                    data_file,
                                    up=latest_scans["up"], rgb=down_scan["rgb"], depth=down_scan["depth"],
                                    camera_world=down_scan["camera_world"], lidar_world=lidar_world,
                                    joint_action=action,
                                )
                                views.append({
                                    "view": view_index, "yaw_offset_rad": yaw_offset,
                                    "joint_action": action, "up_point_count": len(latest_scans["up"]),
                                    "camera_world": down_scan["camera_world"], "lidar_world": lidar_world,
                                    "file": f"environment_scan/view_{view_index:02d}.npz",
                                    "data_file": str(data_file),
                                    "mount_position_fixed": True, "optical_aim_target": "scene_center", "used_for_thickness": False,
                                    "lidar_error": next((entry["error"] for entry in scan_errors if entry["view"] == view_index), None),
                                })
                                print(f"ARM_ENVIRONMENT_SCAN={item['name']} view={view_index} yaw={math.degrees(yaw_offset):.3f} points={len(latest_scans['up'])}", flush=True)
                            joint_stage(
                                "environment_scan_return", raised_arm, 0.0,
                                enforce_arm_cylinder=True, record_completion=False,
                            )
                            if report_path is not None:
                                write_json(report_path, {
                                    **expected, "ready": True, "views": views,
                                    "scan_directory": str(scan_dir),
                                    "yaw_offsets_rad": offsets,
                                    "mount_position_fixed": True,
                                    "optical_aim_target": "scene_center",
                                    "used_for_thickness": False,
                                    "degraded": bool(scan_errors),
                                    "lidar_errors": scan_errors,
                                    "valid_lidar_view_count": len(views) - len(scan_errors),
                                })
                            summary["environment_map"].update({
                                "arm_views": views,
                                "arm_scan_scope": "shared_scene_centered_spatial_mapping_not_thickness",
                                "arm_scan_reused": False,
                                "arm_scan_report": str(report_path) if report_path else None,
                                "arm_scan_yaw_offsets_rad": offsets,
                                "arm_scan_degraded": bool(scan_errors),
                                "arm_scan_errors": scan_errors,
                            })
                            print(f"ARM_SCAN_COMPLETE=views:{len(views)} yaw_offsets_deg={[math.degrees(value) for value in offsets]}", flush=True)
                        except Exception as error:
                            if report_path is not None:
                                write_json(report_path, {
                                    **expected, "ready": False, "error": str(error),
                                    "scan_directory": str(scan_dir),
                                })
                            raise
                        finally:
                            if report_path is not None:
                                fcntl.flock(lock, fcntl.LOCK_UN)

                def grasp_relative_pose_metrics():
                    constraint = summary.get("constraint_assist")
                    if constraint is None:
                        return None
                    gripper_world = usd_world(gripper_body, UsdGeom, Usd)
                    book_world = usd_world(book_prim, UsdGeom, Usd)
                    relative = np.linalg.inv(gripper_world) @ book_world
                    reference = np.asarray(constraint["gripper_to_book"], dtype=float)
                    difference = relative @ np.linalg.inv(reference)
                    return {
                        "position_error_m": float(np.linalg.norm(relative[:3, 3] - reference[:3, 3])),
                        "rotation_error_rad": float(np.linalg.norm(kinematics.rotation_log(difference[:3, :3]))),
                        "plane_error_rad": parallelism_error(relative[:3, :3], reference[:3, :3]),
                        "gripper_to_book": relative,
                        "gripper_world": gripper_world,
                        "book_world": book_world,
                    }

                def lock_target_book():
                    nonlocal global_frame, current_contact_frame, current_contact_stage
                    contact_check = {}
                    for name, contacts in finger_book_contacts().items():
                        contact_check[name] = {
                            "source": "target_book_contact_sensor_partitioned_by_dynamic_finger_path",
                            "point_count": len(contacts),
                            "normal_force_abs_sum_n": sum(abs(contact["normal_force_n"]) for contact in contacts),
                            "force_vector_world_n": sum(
                                (contact["force_vector_world_n"] for contact in contacts), start=np.zeros(3),
                            ),
                            "contacts": contacts,
                        }
                    book_world = usd_world(book_prim, UsdGeom, Usd)
                    front_center_world = book_world[:3, 3] + book_world[:3, :3] @ np.array([
                        0.0, -item["depth"] / 2.0, item["height"] / 2.0,
                    ])
                    finger_entry = {}
                    for side in ("left", "right"):
                        finger_world = usd_world(robot.finger_prim(f"finger_{side}"), UsdGeom, Usd)
                        finger_entry[side] = float((np.linalg.inv(finger_world) @ np.append(front_center_world, 1.0))[2])
                    summary["initial_grasp_contact_check"] = {
                        "required_normal_force_range_n": None if args.kinematic else [contact_force_min, contact_force_max],
                        "required_finger_entry_z_m": target["finger_entry_z_m"],
                        "finger_entry_tolerance_m": tolerances.get("actual_grasp_depth_m", INSERTION_DEPTH_TOLERANCE_M),
                        "measured_finger_entry_z_m": finger_entry,
                        "measured_before_fixed_joint": contact_check,
                    }
                    if args.kinematic:
                        actual_opening = gripper_opening(0.5 * (
                            robot.get_joint_positions()[dof_indices["finger_left_joint"]]
                            + robot.get_joint_positions()[dof_indices["finger_right_joint"]]
                        ))
                        grasp_geometry_valid = kinematic_grasp_ready(
                            actual_opening,
                            target["thickness_measurement"]["selected_width_m"],
                            args.kinematic_thickness_tolerance,
                        )
                        summary["kinematic_grasp_check"] = {
                            "actual_opening_m": actual_opening,
                            "measured_thickness_m": target["thickness_measurement"]["selected_width_m"],
                            "thickness_tolerance_m": args.kinematic_thickness_tolerance,
                            "passed": grasp_geometry_valid,
                            "force_simulated": False,
                        }
                        if not grasp_geometry_valid and not args.execute_infeasible:
                            raise RuntimeError(
                                f"运动学夹持间距与书厚不符: opening={actual_opening:.6f}, "
                                f"thickness={target['thickness_measurement']['selected_width_m']:.6f}"
                            )
                    else:
                        normal_forces = [contact_check[name]["normal_force_abs_sum_n"] for name in ("left", "right")]
                        if (min(normal_forces) < contact_force_min or max(normal_forces) > contact_force_max) and not args.execute_infeasible:
                            raise RuntimeError(f"夹持接触力未达到 {contact_force_min}-{contact_force_max} N，禁止创建固定关节: {normal_forces}")
                    if max(finger_entry.values()) > target["finger_entry_z_m"] + tolerances.get("actual_grasp_depth_m", INSERTION_DEPTH_TOLERANCE_M) and not args.execute_infeasible:
                        raise RuntimeError(f"实际书脊抓取深度不足: {finger_entry}")
                    gripper_world = usd_world(gripper_body, UsdGeom, Usd)
                    book_world = usd_world(book_prim, UsdGeom, Usd)
                    reference = np.linalg.inv(gripper_world) @ book_world
                    collision.attach_book(item["name"], reference)
                    tcp_world = gripper_world @ kinematics.tcp_offset
                    contact_in_book = np.linalg.inv(book_world) @ tcp_world
                    anchor_residual = tcp_world - book_world @ contact_in_book
                    summary["constraint_assist"] = {
                        "enabled": True,
                        "type": "kinematic_transform_lock" if args.kinematic else "physx_fixed_joint",
                        "body0_path": str(gripper_body.GetPath()),
                        "body1_path": str(book_prim.GetPath()),
                        "anchor_location": "physical_gripper_frame_to_book_origin",
                        "created_after_stage": "close",
                        "relative_pose_locked_at": current_contact_frame,
                        "gripper_world_at_lock": gripper_world,
                        "book_world_at_lock": book_world,
                        "tcp_world_at_lock": tcp_world,
                        "gripper_to_book": reference,
                        "local_pos0_m": reference[:3, 3].tolist(),
                        "local_pos1_m": [0.0, 0.0, 0.0],
                        "initial_anchor_position_error_m": float(np.linalg.norm(anchor_residual[:3, 3])),
                        "arm_and_neighbor_collision_filtering_changed": False,
                        "arm_links_kinematic": True,
                        "book_links_kinematic": bool(args.kinematic),
                        "arm_load_model": "kinematic_fk_animation" if args.kinematic else "ideal_fk_animation_with_dynamic_fingers",
                        "force_simulated": not args.kinematic,
                        "book_pose_override": bool(args.kinematic),
                        "pose_driver": "usd_xform_kinematic_lock" if args.kinematic else "physx_fixed_joint",
                        "physx_fixed_joint_path": None if args.kinematic else "/World/grasp_fixed_joint",
                    }
                    if not args.kinematic:
                        fixed_joint = UsdPhysics.FixedJoint.Define(stage, "/World/grasp_fixed_joint")
                        fixed_joint.CreateBody0Rel().SetTargets([gripper_body.GetPath()])
                        fixed_joint.CreateBody1Rel().SetTargets([book_prim.GetPath()])
                        fixed_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*reference[:3, 3].tolist()))
                        lock_quaternion = quaternion_from_rotation(reference[:3, :3])
                        fixed_joint.CreateLocalRot0Attr().Set(Gf.Quatf(
                            float(lock_quaternion[0]), Gf.Vec3f(*lock_quaternion[1:].tolist()),
                        ))
                        fixed_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                        fixed_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
                        fixed_joint.GetJointEnabledAttr().Set(True)
                    else:
                        UsdPhysics.RigidBodyAPI(book_prim).CreateKinematicEnabledAttr().Set(True)
                    print(f"CONSTRAINT_LOCK_READY={json.dumps(json_value(summary['constraint_assist']), ensure_ascii=False)}", flush=True)
                    current_contact_stage = "lock_relative_pose"
                    for settle_frame in range(1, 31):
                        settle_targets = targets.copy()
                        settle_targets[dof_indices["finger_left_joint"]] = target["close_finger_position"]
                        settle_targets[dof_indices["finger_right_joint"]] = target["close_finger_position"]
                        command_robot(settle_targets)
                        global_frame += 1
                        current_contact_frame = global_frame
                        step_world(force_render=True)
                        lock_metrics = grasp_relative_pose_metrics()
                        if settle_frame % 5 == 0:
                            print(
                                f"CONSTRAINT_LOCK_ERROR frame={settle_frame} "
                                f"position={lock_metrics['position_error_m'] * 1000.0:.6f}mm "
                                f"rotation={math.degrees(lock_metrics['rotation_error_rad']):.6f}deg",
                                flush=True,
                            )
                        if global_frame % args.record_every == 0 or settle_frame == 30:
                            record("lock_relative_pose", global_frame)
                    summary["constraint_assist"]["settled_position_error_m"] = lock_metrics["position_error_m"]
                    summary["constraint_assist"]["settled_rotation_error_rad"] = lock_metrics["rotation_error_rad"]
                    if (
                        lock_metrics["position_error_m"] > physical_lock_position_tolerance
                        or lock_metrics["rotation_error_rad"] > physical_lock_rotation_tolerance
                    ) and not args.execute_infeasible:
                        raise RuntimeError(
                            ("运动学锁定" if args.kinematic else "PhysX 固定关节")
                            + "静置后相对位姿漂移: "
                            f"position={lock_metrics['position_error_m'] * 1000.0:.6f} mm, "
                            f"rotation={math.degrees(lock_metrics['rotation_error_rad']):.6f} deg"
                        )
                    summary["completed_stages"].append("lock_relative_pose")
                    print("STAGE_COMPLETE=lock_relative_pose frames=30", flush=True)

                def current_grasp_tolerance():
                    if current_contact_stage == "align":
                        return pregrasp_parallelism_tolerance
                    if args.tolerance_profile == "visual" and (
                        summary.get("constraint_assist") or current_contact_stage in ("move_to_aim", "confirm_hold", "insert", "close")
                    ):
                        return post_grasp_tolerance_rad
                    return PARALLELISM_TOLERANCE_RAD

                def current_grasp_parallelism(actual_action, desired_rotation):
                    if summary.get("constraint_assist"):
                        return grasp_relative_pose_metrics()["plane_error_rad"]
                    actual_rotation = (usd_world(gripper_body, UsdGeom, Usd) @ kinematics.tcp_offset)[:3, :3]
                    return parallelism_error(actual_rotation, desired_rotation)

                def require_axis_alignment(stage_name):
                    nonlocal lidars, latest_scans
                    fk_world = usd_world(base_prim, UsdGeom, Usd) @ kinematics.pose(robot.get_joint_positions()[arm_indices])
                    usd_tcp = usd_world(gripper_body, UsdGeom, Usd) @ kinematics.tcp_offset
                    error = parallelism_error(usd_tcp[:3, :3], target["contact_rotation"])
                    approach_dot = float(usd_tcp[:3, 2] @ target["approach"])
                    alignment_tolerance = pregrasp_parallelism_tolerance if stage_name == "align" else current_grasp_tolerance()
                    summary.setdefault("axis_alignment_checks", []).append({
                        "stage": stage_name,
                        "parallelism_error_deg": math.degrees(error),
                        "approach_axis_dot": approach_dot,
                        "approach_axis_error_deg": math.degrees(math.acos(float(np.clip(approach_dot, -1.0, 1.0)))),
                        "approach_axis_faces_book": approach_dot > 0.0,
                        "alignment_tolerance_deg": math.degrees(alignment_tolerance),
                        "approach_axis": target["approach_axis"],
                        "source": "omniscient_scene_book_plane_with_lidar_alignment_assist" if args.omniscient else ("usd_gripper_body_and_prescan_rgbd_book_plane" if alignment_phase == "prescan_rgbd" else "usd_gripper_body_and_rgbd_book_plane"),
                        "fk_usd_position_error_m": float(np.linalg.norm(fk_world[:3, 3] - usd_tcp[:3, 3])),
                        "fk_usd_rotation_error_deg": math.degrees(float(np.linalg.norm(
                            kinematics.rotation_log(fk_world[:3, :3].T @ usd_tcp[:3, :3])
                        ))),
                    })
                    if error > alignment_tolerance and not args.execute_infeasible:
                        raise RuntimeError(
                            f"{stage_name} 实际夹爪平面未与书面平行: {math.degrees(error):.4f} deg"
                        )
                    if approach_dot <= 0.0 and not args.execute_infeasible:
                        raise RuntimeError(
                            f"{stage_name} 夹爪接近轴背向书本: dot={approach_dot:.6f}, axis={target['approach_axis']}"
                        )
                    if stage_name == "align" and error <= pregrasp_parallelism_tolerance and approach_dot > 0.0:
                        mapping_scan_already_created = bool(lidars)
                        if not lidars:
                            lidars = create_lidars(stage, sensor_config, usd_modules)
                            latest_scans = {name: np.empty((0, 3)) for name in lidars}
                        aim_lidars(lidars, target, item, usd_world, usd_modules)
                        sync_lidar_poses(lidars, usd_world, usd_modules)
                        summary["sensor_calibration"]["hand"] = hand_frame_report(
                            scene_path,
                            usd_world(gripper_body, UsdGeom, Usd),
                            usd_world(down_camera["rtx"].prims[0], UsdGeom, Usd) @ np.diag([1.0, -1.0, -1.0, 1.0]),
                            usd_world(down_camera["rtx"].prims[0], UsdGeom, Usd),
                            usd_world(lidars["up"]["authoring"].prims[0], UsdGeom, Usd),
                            down_optical_expected=down_camera.get("aim_pose"),
                            active_optical_aim=down_camera.get("active_optical_aim", False),
                            up_optical_expected=lidars["up"].get("aim_pose"),
                            up_active_aim=lidars["up"].get("active_optical_aim", False),
                        )
                        for sensor_report in summary["sensor_calibration"]["hand"].values():
                            if sensor_report["position_error_m"] > 0.001 or sensor_report["rotation_error_deg"] > 0.5:
                                raise RuntimeError(f"手上传感器外参校验失败: {sensor_report}")
                        summary["sensor_pipeline"]["up_lidar_created"] = True
                        summary["lidar_activation"] = {
                            "stage": stage_name,
                            "frame": global_frame,
                            "parallelism_error_deg": math.degrees(error),
                            "condition": "usd_gripper_parallel_and_facing_book",
                            "created_for_mapping_before_parallel": mapping_scan_already_created,
                            "precision_grasp_measurement_enabled": True,
                            "sensors": list(lidars),
                        }
                        print(f"UP_LIDAR_ENABLED frame={global_frame} parallelism={math.degrees(error):.6f}deg", flush=True)

                def require_preclose():
                    actual = gripper_opening(0.5 * (
                        robot.get_joint_positions()[dof_indices["finger_left_joint"]]
                        + robot.get_joint_positions()[dof_indices["finger_right_joint"]]
                    ))
                    expected = target["thickness_measurement"]["target_opening_m"]
                    error = abs(actual - expected)
                    summary["preclose_check"] = {
                        "actual_opening_m": actual,
                        "expected_opening_m": expected,
                        "error_m": error,
                    }
                    if error > max(0.002, 2.0 * finger_position_tolerance) and not args.execute_infeasible:
                        raise RuntimeError(f"预闭合开口不正确: actual={actual:.6f}, expected={expected:.6f}")

                def require_actual_contact_clearance():
                    nonlocal observed_nonparent_penetration, observed_arm_external_penetration
                    nonparent_negative_contacts = []
                    external_contacts = []
                    for contact in latest_arm_contacts:
                        if contact["separation_m"] >= 0.0:
                            continue
                        body0, body1 = contact["body0"], contact["body1"]
                        arm0, arm1 = body0 in arm_body_paths, body1 in arm_body_paths
                        if arm0 and arm1:
                            pair = frozenset((Path(body0).name, Path(body1).name))
                            if pair not in collision.parent_pairs:
                                nonparent_negative_contacts.append(contact)
                        elif arm0 or arm1:
                            arm_path = body0 if arm0 else body1
                            other_path = body1 if arm0 else body0
                            intended_grasp = (
                                Path(arm_path).name in ("finger_left", "finger_right")
                                and other_path == str(book_prim.GetPath())
                            )
                            if not intended_grasp:
                                external_contacts.append(contact)
                    if nonparent_negative_contacts:
                        observed_nonparent_penetration = min(
                            observed_nonparent_penetration,
                            min(contact["separation_m"] for contact in nonparent_negative_contacts),
                        )
                    internal_contacts = [
                        contact for contact in nonparent_negative_contacts
                        if contact["separation_m"] < -nonparent_penetration_tolerance
                    ]
                    if external_contacts:
                        observed_arm_external_penetration = min(
                            observed_arm_external_penetration,
                            min(contact["separation_m"] for contact in external_contacts),
                        )
                    external_violations = [
                        contact for contact in external_contacts
                        if contact["separation_m"] < -external_penetration_tolerance
                    ]
                    if (internal_contacts or external_violations) and not args.execute_infeasible:
                        summary["actual_contact_collision"] = {
                            "stage": current_contact_stage,
                            "frame": global_frame,
                            "nonparent_tolerance_m": nonparent_penetration_tolerance,
                            "arm_external_tolerance_m": external_penetration_tolerance,
                            "nonparent_contacts": internal_contacts,
                            "arm_external_contacts": external_violations,
                        }
                        raise RuntimeError(
                            f"{current_contact_stage} 实际接触穿透超限: "
                            f"nonparent={len(internal_contacts)}, arm_external={len(external_violations)}"
                        )

                def measure_checkpoint():
                    book_pose = usd_world(book_prim, UsdGeom, Usd)
                    corners = book_corners(book_pose, item)
                    minimum, maximum = radial_bounds(corners)
                    center = book_pose[:3, 3] + book_pose[:3, :3] @ np.array([0.0, 0.0, item["height"] / 2.0])
                    actual_action = robot.get_joint_positions()[action_indices]
                    arm_radius = collision.arm_radial_max(actual_action)
                    back_clearance = float((corners @ target["opening_normal"]).min()) - front_coordinate
                    return {
                        "book_pose": book_pose,
                        "book_min_radius_m": minimum,
                        "book_max_radius_m": maximum,
                        "arm_max_radius_m": arm_radius,
                        "book_center_height_world_m": float(center[2]),
                        "back_beyond_shelf_front_m": back_clearance,
                        "relative_drift_m": grasp_relative_pose_metrics()["position_error_m"],
                        "shelf_exit_detected": shelf_exit_detected,
                    }

                control_error = None
                try:
                    if scene_map and not args.omniscient:
                        static_measurement = scene_map.get("books", {}).get(item["name"], {}).get("measurement")
                        if static_measurement is not None:
                            apply_alignment_target(static_measurement)
                            summary["environment_map"]["target_measurement_applied"] = True
                            summary["environment_map"]["static_measurement"] = public_rgbd_measurement(static_measurement)
                            alignment_phase = "prescan_rgbd"
                            summary["alignment_phase"] = alignment_phase
                    capture_alignment_measurement("shelf")
                    raised_arm = plan_raise()
                    joint_stage("raise", raised_arm, enforce_arm_cylinder=True)
                    scan_environment_with_arm(raised_arm)
                    plan_align(targets[arm_indices].copy())
                    cartesian_stage(
                        "align", target["pregrasp_base"], target["rotation"], 0.0,
                        record_completion=False, planned_path=target.get("planned_align_path"),
                    )
                    capture_alignment_measurement("down")
                    plan_align(targets[arm_indices].copy())
                    cartesian_stage("align", target["pregrasp_base"], target["rotation"], 0.0,
                                    planned_path=target.get("planned_align_path"))
                    require_axis_alignment("align")
                    update_thickness_with_recovery()
                    joint_stage("preclose", targets[arm_indices].copy(), target["preclose_finger_position"])
                    require_preclose()
                    move_to_aim_with_recovery()
                    require_axis_alignment("move_to_aim")
                    current_contact_stage = "confirm_hold"
                    if dialogue is not None:
                        consent = summary["confirmation"] = dict(mode="explicit", holds=[], approved_target=None)
                        while True:
                            require_preclose()
                            require_axis_alignment("confirm_hold")
                            record("confirm_hold", global_frame)
                            rig = TITLE_CAMERA_BY_BOOKSHELF[item["bookshelf"]]
                            view = current_dir / f"aim_{len(consent['holds']):03d}_{item['name']}.png"
                            Image.fromarray(refresh_shelf_rgbd(rig)["rgb"]).save(view)
                            hold = dict(target_id=item["name"], stage="confirm_hold", image=str(view),
                                        physics_frame=global_frame, status="awaiting_confirmation",
                                        joints=robot.get_joint_positions().tolist(),
                                        completed_stages=list(summary["completed_stages"]))
                            if args.status_file:
                                write_json(args.status_file, hold)
                            consent["holds"].append(hold)
                            print("AWAIT_CONFIRMATION", item["name"], global_frame, flush=True)
                            since = time.monotonic()
                            reply = dialogue.wait(hold)
                            hold.update(wait_s=time.monotonic()-since, decision=reply["op"],
                                        resume_frame=global_frame, next_id=reply.get("next_id"))
                            if not np.array_equal(robot.get_joint_positions(), hold["joints"]):
                                raise Stopped("等待时姿态已变，需重新接近")
                            paused_now = sampling_pool.snapshot()["temporary_decorations"]
                            if reply["op"] == "confirm_grasp":
                                if item["name"] in paused_now:
                                    raise Stopped("目标已暂停")
                                consent["approved_target"] = item["name"]
                                break
                            if reply["op"] != "adjust_target":
                                raise Stopped("用户取消或重选")
                            selected = object_by_name.get(reply.get("next_id"))
                            adjacent(item, selected, paused_now)
                            try:
                                if active_policy is not None:
                                    raise ValueError("更换回退目标需要先重新尝试 IK")
                                new_target, path, metrics = shift_path(
                                    kinematics, collision, robot.get_joint_positions()[action_indices],
                                    selected, target, angular_step=JOINT_ROTATION_STEP_RAD,
                                    lift_step=LIFT_TRANSLATION_STEP_M, self_min=SELF_COLLISION_TOLERANCE_M,
                                    env_min=environment_collision_tolerance)
                            except ValueError as err:
                                hold["replan"] = str(err)
                                raise Stopped("无法原地平移，重新接近") from err
                            hold["shift"] = metrics
                            current_contact_stage = "adjust_target"
                            for waypoint in path[1:]:
                                targets[action_indices] = waypoint
                                targets[dof_indices["finger_right_joint"]] = waypoint[-1]
                                command_robot(targets)
                                global_frame += 1
                                current_contact_frame = global_frame
                                step_world()
                                if global_frame % args.record_every == 0:
                                    record("adjust_target", global_frame)
                            observed_self_clearance = min(observed_self_clearance, metrics["min_self_m"])
                            observed_environment_clearance = min(observed_environment_clearance, metrics["min_environment_m"])
                            item, target = selected, new_target
                            book_prim = book_prims[item["name"]]
                            initial_book_pose = initial_book_poses[item["name"]].copy()
                            contact_watch_paths = arm_body_paths | {str(book_prim.GetPath())}
                            # Keep the original approach and its sensor calibration auditable.
                            for field in ("target", "title_target_confirmation", "alignment_planning",
                                          "thickness_measurement", "preclose_check", "spatial_reconstruction",
                                          "lidar_measurement_capture", "lidar_measurement_attempts", "rgbd_alignment"):
                                if field in summary:
                                    hold[field] = summary.pop(field)
                            summary.update(target_id=item["name"], target=target, task_description=target_instruction(item),
                                           thickness_measurement=target["thickness_measurement"])
                            summary["omniscient_scene"]["target"] = dict(
                                name=item["name"], book_id=item["book_id"], title=item["title"],
                                instruction=target_instruction(item))
                            capture_alignment_measurement("shelf")
                            current_contact_stage = "confirm_hold"
                    hold_frames = 0 if dialogue else int(round(args.confirm_hold_seconds * 60.0))
                    for _ in range(hold_frames):
                        command_robot(targets.copy())
                        global_frame += 1
                        current_contact_frame = global_frame
                        step_world(force_render=True)
                        if global_frame % args.record_every == 0:
                            record("confirm_hold", global_frame)
                    record("confirm_hold", global_frame)
                    summary["completed_stages"].append("confirm_hold")
                    require_preclose()
                    require_axis_alignment("confirm_hold")
                    if dialogue and summary["confirmation"]["approved_target"] != item["name"]:
                        raise Stopped("没有当前目标的有效确认")
                    cartesian_stage(
                        "insert", target["contact_base"], target["contact_rotation"],
                        target["preclose_finger_position"], exclude_target=True,
                        planned_path=target.get("planned_insert_path"),
                    )
                    require_axis_alignment("insert")
                    cartesian_stage("close", target["contact_base"], target["contact_rotation"], target["close_finger_position"], exclude_target=True)
                    lock_target_book()
                    if args.extraction_mode == "free":
                        lock = summary["constraint_assist"]
                        relative = np.linalg.inv(lock["tcp_world_at_lock"]) @ lock["book_world_at_lock"]
                        extraction_planner = ExtractionPlanner(
                            kinematics, collision, item, target, relative, front_coordinate,
                            angular_step=JOINT_ROTATION_STEP_RAD, lift_step=LIFT_TRANSLATION_STEP_M,
                            self_min=SELF_COLLISION_TOLERANCE_M, environment_min=environment_collision_tolerance,
                            seed=args.seed,
                        )
                        summary["free_extraction"] = {"plans": [], "attempts": extraction_planner.attempts}
                    else:
                        target["extract_base"] = target["extract_base"].copy()
                        target["extract_base"][2] += EXTRACT_LIFT_M
                        target["extracted_book_center_world"] = target["extracted_book_center_world"].copy()
                        target["extracted_book_center_world"][2] += EXTRACT_LIFT_M
                        target["extract_lift_m"] = EXTRACT_LIFT_M
                    cartesian_stage("extract", target["extract_base"], target["contact_rotation"], target["close_finger_position"], exclude_target=True, enforce_arm_cylinder=True)
                    hold_after_shelf_exit()
                    extraction_clearance = measure_checkpoint()
                    summary["extraction_clearance_checkpoint"] = extraction_clearance
                    extraction_clearance["exit_buffer_is_diagnostic_only"] = extraction_planner is None
                    if extraction_planner is not None:
                        pose = extraction_clearance["book_pose"]
                        center = pose[:3, 3] + pose[:3, :3] @ extraction_planner.center
                        origin = lock["book_world_at_lock"]
                        delta = center - (origin[:3, 3] + origin[:3, :3] @ extraction_planner.center)
                        target["extracted_book_center_world"] = center
                        target["extract_lift_m"] = float(delta[2])
                        summary["free_extraction"].update(actual_delta_world_m=delta, required_exit_margin_m=EXIT_MARGIN_M)
                        if extraction_clearance["back_beyond_shelf_front_m"] < EXIT_MARGIN_M:
                            raise RuntimeError("抽书后书尾离架余量不足")
                    clearance_passed = (
                        extraction_workspace_reached
                        and post_extract_clearance_valid()
                    )
                    if not clearance_passed and not args.execute_infeasible:
                        raise RuntimeError(f"抽出/离架检查失败: {extraction_clearance}")
                    current_contact_stage = "prepare_presentation"
                    prepare_arm, present_arm, prepare_path, rotate_path = plan_presentation()
                    joint_stage(
                        "prepare_presentation", prepare_arm, target["close_finger_position"],
                        enforce_arm_cylinder=True, exclude_target=True, workspace_entry=True,
                        planned_path=prepare_path,
                    )
                    prepared_checkpoint = measure_checkpoint()
                    summary["prepared_checkpoint"] = prepared_checkpoint
                    if (
                        prepared_checkpoint["arm_max_radius_m"] > WORKSPACE_RADIUS_M + 0.005
                        or not post_extract_clearance_valid()
                    ) and not args.execute_infeasible:
                        raise RuntimeError(f"圆柱内准备检查失败: {prepared_checkpoint}")
                    joint_stage(
                        "rotate_to_user", present_arm, target["close_finger_position"],
                        enforce_arm_cylinder=True, exclude_target=True, planned_path=rotate_path,
                    )
                    current_contact_stage = "lower_to_1500"
                    lower_arm, lower_path = plan_lower()
                    joint_stage(
                        "lower_to_1500", lower_arm, target["close_finger_position"],
                        enforce_arm_cylinder=True, exclude_target=True, planned_path=lower_path,
                    )
                    extracted_checkpoint = measure_checkpoint()
                    checkpoint_passed = (
                        extracted_checkpoint["arm_max_radius_m"] <= WORKSPACE_RADIUS_M + 0.005
                        and extracted_checkpoint["back_beyond_shelf_front_m"] >= 0.0
                        and abs(extracted_checkpoint["book_center_height_world_m"] - PRESENT_HEIGHT_WORLD_M) <= tolerances["present_height_m"]
                        and extracted_checkpoint["relative_drift_m"] <= tolerances["relative_drift_m"]
                    )
                    if not checkpoint_passed and not args.execute_infeasible:
                        raise RuntimeError(f"降高/1500 mm 检查失败: {extracted_checkpoint}")
                    current_contact_stage = "extend_to_user"
                    center_arm, extend_arm, center_path, forward_path = plan_extend()
                    joint_stage(
                        "extend_to_user", center_arm, target["close_finger_position"],
                        enforce_arm_cylinder=True, exclude_target=True, record_completion=False,
                        planned_path=center_path,
                    )
                    joint_stage(
                        "extend_to_user", extend_arm, target["close_finger_position"],
                        enforce_arm_cylinder=False, exclude_target=True, planned_path=forward_path,
                    )
                except Stopped as error:
                    stop = dict(status="stopped", target_id=item["name"], reason=str(error),
                                stage=current_contact_stage, physics_frame=global_frame,
                                completed_stages=summary["completed_stages"], confirmation=summary["confirmation"])
                    write_json(current_dir / "stopped.json", stop)
                    if args.status_file:
                        write_json(args.status_file, stop)
                    break
                except Exception as error:
                    control_error = f"{type(error).__name__}: {error}"
                    summary["failure_reason"] = control_error
                    if not args.no_images:
                        try:
                            record(current_contact_stage, global_frame)
                        except Exception as record_error:
                            summary["record_error_after_failure"] = str(record_error)
                    summary["failure_diagnostics"] = {
                        "stage": current_contact_stage,
                        "frame": global_frame,
                        "actual_joint_positions": robot.get_joint_positions(),
                        "desired_joint_positions": targets,
                        "arm_contacts": latest_arm_contacts,
                    }
                    if args.status_file is not None:
                        write_json(args.status_file, {
                            "target_id": item["name"], "episode_index": episode_index + episode_offset,
                            "stage": current_contact_stage, "physics_frame": global_frame,
                            "recorded_step": record_index, "completed_stages": summary["completed_stages"],
                            "status": "failed", "failure_reason": control_error,
                        })
                    traceback.print_exc()
                    print(f"EPISODE_ABORT={item['name']} {control_error}", flush=True)
                finally:
                    steps_file.close()
                    contact_steps_file.close()
                    contact_steps_file = None

                final_book_pose = usd_world(book_prim, UsdGeom, Usd)
                final_corners = book_corners(final_book_pose, item)
                final_min_radius, final_max_radius = radial_bounds(final_corners)
                final_center = final_book_pose[:3, 3] + final_book_pose[:3, :3] @ np.array([0.0, 0.0, item["height"] / 2.0])
                final_center_error = float(np.linalg.norm(final_center - PRESENTATION_BOOK_CENTER_WORLD))
                final_forward_distance = float(np.dot(final_center, USER_DIRECTION))
                final_lateral_error = float(np.linalg.norm(
                    final_center[:2] - USER_DIRECTION[:2] * np.dot(final_center[:2], USER_DIRECTION[:2])
                ))
                if summary.get("constraint_assist"):
                    locked_tcp_rotation = np.asarray(summary["constraint_assist"]["tcp_world_at_lock"])[:3, :3]
                    locked_book_rotation = np.asarray(summary["constraint_assist"]["book_world_at_lock"])[:3, :3]
                    delta_rotation = target["presentation_rotation"] @ locked_tcp_rotation.T
                    expected_book_rotation = delta_rotation @ locked_book_rotation
                else:
                    delta_rotation = target["presentation_rotation"] @ target["contact_rotation"].T
                    expected_book_rotation = delta_rotation @ initial_book_pose[:3, :3]
                cosine = (np.trace(expected_book_rotation.T @ final_book_pose[:3, :3]) - 1.0) / 2.0
                book_rotation_deviation = math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
                final_state_error = None
                final_state_source = "robot_api"
                try:
                    final_positions = robot.get_joint_positions().astype(float)
                except Exception as error:
                    final_state_error = f"{type(error).__name__}: {error}"
                    if previous_positions is not None:
                        final_positions = previous_positions.copy()
                        final_state_source = "last_recorded_actual_state"
                    else:
                        final_positions = targets.copy()
                        final_state_source = "last_command_unmeasured"
                    print(f"FINAL_STATE_READ_ERROR={final_state_error}", flush=True)
                final_gripper_pose = usd_world(base_prim, UsdGeom, Usd) @ kinematics.pose(final_positions[arm_indices])
                book_tcp_distance = float(np.linalg.norm(final_center - final_gripper_pose[:3, 3]))
                gripper_alignment_error = math.degrees(float(np.linalg.norm(kinematics.rotation_log(
                    final_gripper_pose[:3, :3] @ target["presentation_rotation"].T
                ))))
                actual_self_clearance = observed_self_clearance
                actual_environment_clearance = observed_environment_clearance
                lock_metrics = grasp_relative_pose_metrics() if summary.get("constraint_assist") else None
                physical_lock_passed = bool(
                    lock_metrics is not None
                    and lock_metrics["position_error_m"] <= physical_lock_position_tolerance
                    and lock_metrics["rotation_error_rad"] <= physical_lock_rotation_tolerance
                )
                final_arm_radius = collision.arm_radial_max(final_positions[action_indices])
                post_extract_clearance_passed = post_extract_clearance_valid()
                success_checks = task_success_checks({
                    "control_error": control_error,
                    "final_state_error": final_state_error,
                    "execute_infeasible": args.execute_infeasible,
                    "completed_stages": summary["completed_stages"],
                    "extracted_checkpoint": extracted_checkpoint,
                    "final_center_error_m": final_center_error,
                    "final_center_height_m": float(final_center[2]),
                    "book_tcp_distance_m": book_tcp_distance,
                    "gripper_alignment_error_deg": gripper_alignment_error,
                    "actual_self_clearance_m": actual_self_clearance,
                    "actual_environment_clearance_m": actual_environment_clearance,
                    "nonparent_penetration_m": observed_nonparent_penetration,
                    "external_penetration_m": observed_arm_external_penetration,
                    "post_extract_clearance_passed": post_extract_clearance_passed,
                    "physical_lock_passed": physical_lock_passed,
                    "grasp_geometry_valid": summary.get("kinematic_grasp_check", {}).get("passed", True),
                    "thickness_validated": summary.get("thickness_measurement", {}).get("validated"),
                }, tolerances)
                success = all(success_checks.values())
                if lock_metrics is not None:
                    summary["constraint_assist"]["final_position_error_m"] = lock_metrics["position_error_m"]
                    summary["constraint_assist"]["final_rotation_error_rad"] = lock_metrics["rotation_error_rad"]
                recorded_steps = [json.loads(line) for line in (current_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
                scalar_forces = np.array([
                    step["physical_state"]["finger_contact_forces_n"] for step in recorded_steps
                ])
                force_metrics = {
                    "samples": len(scalar_forces),
                    "source_policy": "disabled_kinematic" if args.kinematic else FORCE_SOURCE,
                    "target_finger_vector_source": "disabled_kinematic" if args.kinematic else "target_book_contact_sensor_partitioned_by_dynamic_finger_path",
                    "simulated": not args.kinematic,
                    "force_vector_dimension": 3,
                    "finger_scalar_min_n": scalar_forces.min(axis=0).tolist() if len(scalar_forces) else [],
                    "finger_scalar_max_n": scalar_forces.max(axis=0).tolist() if len(scalar_forces) else [],
                    "full_vectors_recorded": not args.kinematic and all(
                        np.asarray(step["physical_state"]["finger_contact_force_vectors_world_n"]).shape == (2, 3)
                        for step in recorded_steps
                    ),
                    "book_contact_samples": sum(bool(step["physical_state"]["target_book_contacts"]) for step in recorded_steps),
                    "post_shelf_exit_reference": "disabled_kinematic" if args.kinematic else "finger_book_normal",
                    "force_resets": summary.get("force_resets", []),
                    "raw_physx_impulses_preserved": not args.kinematic,
                }
                if not success and not summary.get("failure_reason"):
                    summary["failure_reason"] = "视觉全流程验收未通过: " + ", ".join(
                        name for name, passed in success_checks.items() if not passed
                    )
                summary.update({
                    "success": success,
                    "final_state_read_error": final_state_error,
                    "final_state_source": final_state_source,
                    "actual_self_clearance_m": actual_self_clearance,
                    "actual_environment_clearance_m": actual_environment_clearance,
                    "actual_nonparent_penetration_min_m": observed_nonparent_penetration if np.isfinite(observed_nonparent_penetration) else None,
                    "actual_arm_external_penetration_min_m": observed_arm_external_penetration if np.isfinite(observed_arm_external_penetration) else None,
                    "self_collision_filter_scope": "parent_child_only",
                    "pad_rotation_constraint": "free_about_finger_y; finger_xz_plane_parallel_to_book_side",
                    "approach_axis_constraint": "gripper_local_z_must_face_book_approach_direction",
                    "post_extract_book_shelf_clearance_min_m": observed_book_shelf_clearance,
                    "post_extract_book_neighbor_clearance_min_m": observed_book_neighbor_clearance,
                    "post_extract_arm_shelf_clearance_min_m": observed_arm_shelf_clearance,
                    "post_extract_clearance_passed": post_extract_clearance_passed,
                    "final_arm_max_radius_m": final_arm_radius,
                    "recorded_steps": record_index,
                    "initial_book_pose": initial_book_pose,
                    "final_book_pose": final_book_pose,
                    "final_book_min_radius_m": final_min_radius,
                    "final_book_max_radius_m": final_max_radius,
                    "final_book_center_world_m": final_center,
                    "final_book_center_goal_world_m": PRESENTATION_BOOK_CENTER_WORLD,
                    "final_book_center_error_m": final_center_error,
                    "final_book_forward_distance_m": final_forward_distance,
                    "final_book_lateral_error_m": final_lateral_error,
                    "final_book_center_height_world_m": float(final_center[2]),
                    "final_book_rotation_deviation_deg": book_rotation_deviation,
                    "final_book_tcp_distance_m": book_tcp_distance,
                    "final_gripper_alignment_error_deg": gripper_alignment_error,
                    "book_rotation_allowed_after_grasp": True,
                    "extracted_checkpoint": extracted_checkpoint,
                    "contact_force_metrics": force_metrics,
                    "success_checks": success_checks,
                    "success_criteria": {
                        "acceptance_profile": args.tolerance_profile,
                        "physics_mode": "kinematic" if args.kinematic else "local",
                        "grasp_thickness_tolerance_m": args.kinematic_thickness_tolerance if args.kinematic else None,
                        "all_stages_completed": True,
                        "book_workspace_radius_enforced": False,
                        "extract_completion_requires_shelf_exit_and_arm_cylinder": True,
                        "workspace_entry_recovery_may_exceed_radius_before_completion": any(
                            recovery.get("selection", {}).get("workspace_entry_recovery", False)
                            for recovery in summary.get("extract_workspace_recoveries", [])
                        ),
                        "extracted_arm_max_radius_m": WORKSPACE_RADIUS_M + 0.005,
                        "book_height_world_m": [
                            PRESENT_HEIGHT_WORLD_M - tolerances["present_height_m"],
                            PRESENT_HEIGHT_WORLD_M + tolerances["present_height_m"],
                        ],
                        "final_book_center_world_m": PRESENTATION_BOOK_CENTER_WORLD,
                        "final_book_center_error_max_m": presentation_center_tolerance,
                        "extend_to_user_workspace_radius_enforced": False,
                        "post_extract_shelf_clearance_min_m": POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
                        "post_extract_neighbor_clearance_min_m": POST_EXTRACT_SHELF_CLEARANCE_MIN_M,
                        "final_book_tcp_distance_max_m": tolerances.get("final_book_tcp_m", 0.20),
                        "final_gripper_alignment_error_max_deg": tolerances.get("final_gripper_alignment_deg", 5.0),
                        "book_rotation_after_grasp": "allowed; only dropping is rejected",
                        "relative_drift_max_m": tolerances["relative_drift_m"],
                        "physical_lock_position_max_m": physical_lock_position_tolerance,
                        "physical_lock_rotation_max_rad": physical_lock_rotation_tolerance,
                    },
                })
                if active_policy is not None:
                    summary["policy"].update({
                        "calls": len(active_policy.metrics),
                        "fallback_rate": float(np.mean([
                            bool(item["fallback"]) for item in active_policy.metrics if item["policy_applied"]
                        ])) if active_policy.metrics else 0.0,
                        "metrics": active_policy.metrics,
                    })
                if active_policy is not None:
                    active_policy.close()
                if args.status_file is not None:
                    write_json(args.status_file, {
                        "target_id": item["name"],
                        "episode_index": episode_index + episode_offset,
                        "stage": current_contact_stage,
                        "physics_frame": global_frame,
                        "recorded_step": record_index,
                        "completed_stages": summary["completed_stages"],
                        "status": "success" if success else "failed",
                        "success": success,
                        "failure_reason": summary.get("failure_reason"),
                        "final_book_center_error_m": final_center_error,
                        "success_checks": success_checks,
                    })
                write_json(current_dir / "episode.json", summary)
                summaries.append(summary)
                if not args.batch_managed_sampling:
                    selection = sampling_pool.update([dict(
                        target_id=item["name"], episode_json=str((current_dir / "episode.json").resolve()),
                        status="success" if success else "control_failure", success=bool(success),
                        failure_stage=(summary.get("failure_diagnostics") or {}).get("stage"),
                        failure_reason=summary.get("failure_reason"),
                    )])
                    if not args.probe_decorations:
                        paused = set(selection["temporary_decorations"])
                        valid_books = [b for b in valid_books if b["name"] not in paused]
                        if args.targets:
                            args.targets = [n for n in args.targets if n not in paused]
                        if not valid_books or (requested_targets and requested_targets <= paused):
                            print("SAMPLING_EXHAUSTED 当前目标均已暂时移出采样池", flush=True)
                            break
                print(
                    f"EPISODE_COMPLETE={current_dir} target={item['name']} success={success} "
                    f"final_radius={final_min_radius:.4f} height={final_center[2]:.4f} steps={record_index}",
                    flush=True,
                )
            write_json(args.output / "collection_summary.json", {
                "episodes": summaries,
                "successful_episodes": sum(item["success"] for item in summaries),
                "action_joints": ACTION_JOINTS,
                "physics_mode": "kinematic" if args.kinematic else "local",
                "contains_attachment_or_book_pose_override": True,
                "contains_attachment": True,
                "contains_book_pose_override": bool(args.kinematic),
                "attachment_type": "kinematic_transform_lock" if args.kinematic else "physx_fixed_joint_after_close",
                "book_dynamics_simulated": not args.kinematic,
                "arm_dynamics_simulated": False,
                "finger_dynamics_simulated": not args.kinematic,
                "local_physics_scope": "disabled_kinematic_collision_checked_animation" if args.kinematic else "fingers_and_books; other_arm_links_fk_animation_with_colliders",
                "force_simulated": not args.kinematic,
                "force_vector_dimension": 3,
                "wrist_sensor_type": "up_high_precision_rtx_lidar_and_down_rgbd",
            })
            world.stop()
            contact_report_subscription = None
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if dialogue:
            dialogue.close()
        if active_policy is not None:
            active_policy.close()
        app.close()


if __name__ == "__main__":
    main()
