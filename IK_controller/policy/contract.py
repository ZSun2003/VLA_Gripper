import hashlib
import math
from pathlib import Path

import numpy as np

from IK_controller.episode_geometry import FINGER_SURFACE_GAP_M


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OBSERVATION_SCHEMA = "book_sensor_geometry_v2_relative_periodic"
LEGACY_OBSERVATION_SCHEMA = "book_sensor_geometry_v1"
ACTION_ENCODING = "relative_next_joint_v1"
LEGACY_ACTION_ENCODING = "absolute_joint_v1"
CHECKPOINT_FORMAT_VERSION = 2
STAGES = (
    "raise", "align", "preclose", "move_to_aim", "confirm_hold", "insert",
    "close", "lock_relative_pose", "extract", "prepare_presentation",
    "rotate_to_user", "lower_to_1500", "extend_to_user",
)
LOCKED_STAGES = STAGES[STAGES.index("lock_relative_pose"):]
ACTION_NAMES = (
    "lift_joint", "joint1", "joint2", "joint3", "joint4", "joint5",
    "gripper_joint", "finger_left_joint",
)
ACTION_DIM = len(ACTION_NAMES)
ACTION_STD_FLOOR = np.array([0.0005, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.0001])
PERIODIC_POSITION_NAMES = ACTION_NAMES[1:7]
LEGACY_TASK_GEOMETRY_HASHES = {LEGACY_OBSERVATION_SCHEMA: {"6c05b0a17e0c489a65c4190e8fa38a414cabd64faef198058a633381045fa588"}}
OBSERVATION_NAMES = (
    *(f"position_{name}" for name in (*ACTION_NAMES, "finger_right_joint")),
    *(f"position_{name}_sin" for name in PERIODIC_POSITION_NAMES),
    *(f"position_{name}_cos" for name in PERIODIC_POSITION_NAMES),
    *(f"velocity_{name}" for name in (*ACTION_NAMES, "finger_right_joint")),
    "tcp_x", "tcp_y", "tcp_z",
    "tcp_r00", "tcp_r10", "tcp_r20", "tcp_r01", "tcp_r11", "tcp_r21",
    "target_error_x", "target_error_y", "target_error_z",
    "target_error_rx", "target_error_ry", "target_error_rz",
    "left_force_x", "left_force_y", "left_force_z",
    "right_force_x", "right_force_y", "right_force_z",
    "left_normal_force", "right_normal_force",
    "lidar_thickness_m", "plane_parallelism_error_rad", "lidar_active",
    "lidar_point_fraction", "scene_target_prior_x", "scene_target_prior_y", "scene_target_prior_z",
    *(f"stage_{name}" for name in STAGES),
    "fixed_joint_locked", "force_epoch",
)
OBS_DIM = len(OBSERVATION_NAMES)
OBS_HORIZON = 4
ACTION_HORIZON = 5
REPLAN_INTERVAL = 1
SAMPLE_PHYSICS_FRAMES = 6
POLICY_REPLAN_PHYSICS_FRAMES = 4
PHYSICS_DT = 1.0 / 60.0


# Keep the v4 training identifier for the exact same URDF pair after the
# documentation-only edit. Any other byte change yields its own digest.
_DOCUMENTED_GEOMETRY = "c51bc7da31ba5cd2e89aea1cdbda8ee0747c7656b6feb03d05505702db6516ba"
_V4_GEOMETRY = "6b6964fc8b28bd526b1450c82c0c6834e1e5cc00bf91d0f193ad81e5628a447d"


def task_geometry_hash():
    digest = hashlib.sha256()
    # The names in the checkpoint contract predate the folder reorganization.
    for logical_name, path in (
        ("Gripper_models/vla_gripper_arm.urdf", "Gripper_models/vla_gripper_arm.urdf"),
        ("Environment_models/bookshelf.urdf", "Gripper_models/Environment_models/bookshelf.urdf"),
    ):
        digest.update(logical_name.encode())
        digest.update((PROJECT_ROOT / path).read_bytes())
    value = digest.hexdigest()
    return _V4_GEOMETRY if value == _DOCUMENTED_GEOMETRY else value


def geometry_hash_supported(metadata):
    schema = metadata.get("observation_schema")
    geometry_hash = metadata.get("task_geometry_hash")
    return geometry_hash == task_geometry_hash() or geometry_hash in LEGACY_TASK_GEOMETRY_HASHES.get(schema, set())


def rotation_log(rotation):
    rotation = np.asarray(rotation, dtype=float)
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


def rotation_exp(vector):
    vector = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def relative_joint_delta(reference, target):
    reference = np.asarray(reference, dtype=float)
    target = np.asarray(target, dtype=float)
    if reference.shape != target.shape or reference.shape[-1] < 7:
        raise ValueError("相对关节增量需要形状一致的七臂关节或八维动作")
    delta = target - reference
    delta[..., 1:7] = (delta[..., 1:7] + np.pi) % (2.0 * np.pi) - np.pi
    return delta.astype(np.float32)


def observation(
    positions,
    velocities,
    tcp_pose,
    target_pose,
    force_vectors,
    normal_forces,
    thickness,
    stage,
    parallelism,
    lidar_active,
    lidar_points,
    measured_center,
    locked,
    force_epoch,
):
    tcp_pose = np.asarray(tcp_pose, dtype=float)
    target_pose = np.asarray(target_pose, dtype=float)
    stage_index = STAGES.index(stage)
    one_hot = np.zeros(len(STAGES))
    one_hot[stage_index] = 1.0
    joint_positions = np.asarray(positions, dtype=float).reshape(9)
    periodic_positions = joint_positions[1:7]
    result = np.concatenate((
        joint_positions,
        np.sin(periodic_positions),
        np.cos(periodic_positions),
        np.asarray(velocities, dtype=float).reshape(9),
        tcp_pose[:3, 3],
        tcp_pose[:3, :2].reshape(-1, order="F"),
        target_pose[:3, 3] - tcp_pose[:3, 3],
        rotation_log(target_pose[:3, :3] @ tcp_pose[:3, :3].T),
        np.asarray(force_vectors, dtype=float).reshape(6),
        np.asarray(normal_forces, dtype=float).reshape(2),
        np.array([
            thickness, parallelism, float(bool(lidar_active)),
            min(float(lidar_points) / 10000.0, 1.0),
        ]),
        np.asarray(measured_center, dtype=float).reshape(3),
        one_hot,
        np.array([float(bool(locked)), float(force_epoch)]),
    ))
    if result.shape != (OBS_DIM,) or not np.isfinite(result).all():
        raise ValueError(f"无效策略观测: {result.shape}，期望 {(OBS_DIM,)}")
    return result.astype(np.float32)


def metadata(train_episodes, validation_episodes, test_episodes=None):
    return {
        "format_version": 2,
        "observation_schema": OBSERVATION_SCHEMA,
        "action_encoding": ACTION_ENCODING,
        "time_alignment": "observation_t_to_target_t_plus_1",
        "periodic_position_joints": list(PERIODIC_POSITION_NAMES),
        "runtime_preclose_gap_m": FINGER_SURFACE_GAP_M,
        "task_geometry_hash": task_geometry_hash(),
        "observation_names": list(OBSERVATION_NAMES),
        "obs_dim": OBS_DIM,
        "action_names": list(ACTION_NAMES),
        "action_dim": ACTION_DIM,
        "obs_horizon": OBS_HORIZON,
        "horizon": ACTION_HORIZON,
        "action_horizon": ACTION_HORIZON,
        "replan_interval": REPLAN_INTERVAL,
        "dt": SAMPLE_PHYSICS_FRAMES * PHYSICS_DT,
        "horizon_physics_frames": ACTION_HORIZON * SAMPLE_PHYSICS_FRAMES,
        "execute_physics_frames": POLICY_REPLAN_PHYSICS_FRAMES,
        "policy_replan_interval_physics_frames": POLICY_REPLAN_PHYSICS_FRAMES,
        "policy_start_step": 0,
        "task": "book_extract_present_0600",
        "observation_description": "raw and periodic proprioception, PhysX force vectors, up-lidar or scene-manifest thickness, and scene-manifest initial target-center prior; RGB-D confirms the title target or guides non-omniscient alignment, but is not a policy image input",
        "action_description": "relative next-step seven-arm-joint deltas and left-finger delta from the current measured state; right finger mirrors left",
        "dynamic_book_pose_truth_used_as_policy_input": False,
        "omniscient_initial_scene_geometry_supported": True,
        "thickness_source": "episode_specific_scene_manifest_or_up_lidar",
        "all_book_geometry_use": "expert_collision_planner_and_residual_projector; diffusion_observation_schema_unchanged",
        "scene_manifest_initial_target_center_used": True,
        "rgbd_images_used_as_policy_input": False,
        "language_instruction_source": "book_title_target_instruction_v1",
        "language_conditioning": "episode_text_for_VLA_and_residual_metadata; state_diffusion_uses_geometry_not_text_embedding",
        "lidar_metadata_recorded_without_images": True,
        "thickness_before_valid_lidar_measurement_m": 0.0,
        "thickness_normalization": "raw_meters_without_clipping",
        "train_episodes": train_episodes,
        "validation_episodes": validation_episodes,
        "test_episodes": test_episodes or [],
    }
