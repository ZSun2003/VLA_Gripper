from dataclasses import dataclass
import math

import numpy as np

from IK_controller.episode_geometry import SHELF_FRONT_OFFSET_M, WORKSPACE_RADIUS_M, axis_unit, book_corners
from IK_controller.policy.contract import rotation_exp, rotation_log


RESIDUAL_NAMES = ("tcp_x", "tcp_y", "tcp_z", "rot_x", "rot_y", "rot_z", "finger")
RESIDUAL_DIM = len(RESIDUAL_NAMES)
POSITION_MASK_STAGES = {"raise", "align", "preclose", "move_to_aim", "insert", "extract", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"}
ROTATION_MASK_STAGES = {"raise", "align", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"}


@dataclass(frozen=True)
class ResidualLimits:
    translation_m: float = 0.004
    rotation_rad: float = math.radians(2.0)
    finger_m: float = 0.0005
    baseline_translation_trust_m: float = 0.006
    baseline_rotation_trust_rad: float = math.radians(3.0)
    lift_step_m: float = 0.001
    joint_step_rad: float = math.radians(0.25)


class SafeResidualProjector:
    def __init__(self, kinematics, collision, target_id, item, tcp_to_book=None, limits=None):
        self.kinematics = kinematics
        self.collision = collision
        self.target_id = target_id
        self.item = item
        self.tcp_to_book = None if tcp_to_book is None else np.asarray(tcp_to_book, dtype=float)
        self.shelf_exit_detected = False
        self.limits = limits or ResidualLimits()

    def valid_path(self, candidate, phase, start_action):
        actions = np.asarray(start_action, dtype=float) + np.linspace(0.0, 1.0, 16)[:, None] * (
            np.asarray(candidate, dtype=float) - np.asarray(start_action, dtype=float)
        )
        target_id = self.target_id if phase in ("close", "lock_relative_pose", "extract", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user") else None
        self_clearance, environment_clearance = self.collision.clearance_components(actions, target_id)
        if float(self_clearance.min()) < -0.030 or float(environment_clearance.min()) < -0.003:
            return False, {"self_clearance_m": float(self_clearance.min()), "environment_clearance_m": float(environment_clearance.min())}
        workspace_required = phase in ("prepare_presentation", "rotate_to_user", "lower_to_1500")
        radius_limit = WORKSPACE_RADIUS_M + 0.002
        if phase == "extract":
            start_radius = float(self.collision.arm_radial_max(start_action))
            radii = self.collision.arm_radial_max(actions)
            entering_workspace = start_radius > radius_limit
            valid_radius = (
                float(radii.max()) <= start_radius + 0.001
                if entering_workspace
                else float(radii.max()) <= radius_limit
            )
            if not valid_radius:
                return False, {
                    "reason": "arm_workspace_radius", "arm_radius_start_m": start_radius,
                    "arm_radius_end_m": float(radii[-1]), "arm_radius_max_m": float(radii.max()),
                    "workspace_entry_recovery": entering_workspace,
                }
        elif workspace_required and float(self.collision.arm_radial_max(actions).max()) > radius_limit:
            return False, {"reason": "workspace_radius"}
        if self.tcp_to_book is not None and phase in ("extract", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"):
            poses = np.array([self.kinematics.pose(action[:7]) @ self.tcp_to_book for action in actions])
            if phase == "extract":
                opening_normal = axis_unit(np.array([
                    math.sin(self.item["yaw"]), -math.cos(self.item["yaw"]), 0.0,
                ]))
                shelf_front = np.asarray(
                    self.collision.bookshelf_placements[self.item["bookshelf"]]["position"], dtype=float,
                ) + opening_normal * SHELF_FRONT_OFFSET_M
                front_coordinate = float(shelf_front @ opening_normal)
                rear_clearance = np.asarray([
                    float((book_corners(pose, self.item) @ opening_normal).min()) - front_coordinate
                    for pose in poses
                ])
                if self.shelf_exit_detected:
                    shelf_clearance = float(self.collision.book_shelf_clearance(
                        actions, self.target_id, poses,
                    ).min())
                    neighbor_clearance = float(self.collision.book_neighbor_clearance(
                        actions, self.target_id, poses,
                    ).min())
                    if shelf_clearance < 0.0 or neighbor_clearance < 0.0:
                        return False, {
                            "reason": "post_extract_book_obstacle_clearance",
                            "book_shelf_clearance_m": shelf_clearance,
                            "book_neighbor_clearance_m": neighbor_clearance,
                        }
                    if rear_clearance.min() < 0.0:
                        return False, {
                            "reason": "book_reentered_shelf",
                            "book_rear_clearance_min_m": float(rear_clearance.min()),
                        }
                else:
                    exit_indices = np.flatnonzero(rear_clearance >= 0.0)
                    if len(exit_indices):
                        first_exit = int(exit_indices[0])
                        after_exit = actions[first_exit:]
                        after_poses = poses[first_exit:]
                        shelf_clearance = float(self.collision.book_shelf_clearance(
                            after_exit, self.target_id, after_poses,
                        ).min())
                        neighbor_clearance = float(self.collision.book_neighbor_clearance(
                            after_exit, self.target_id, after_poses,
                        ).min())
                        if shelf_clearance < 0.0 or neighbor_clearance < 0.0:
                            return False, {
                                "reason": "post_extract_book_obstacle_clearance",
                                "book_shelf_clearance_m": shelf_clearance,
                                "book_neighbor_clearance_m": neighbor_clearance,
                            }
                        if rear_clearance[0] >= 0.0 and rear_clearance[-1] < 0.0:
                            return False, {"reason": "book_reentered_shelf", "book_rear_clearance_m": float(rear_clearance[-1])}
            else:
                shelf_clearance = float(self.collision.book_shelf_clearance(actions, self.target_id, poses).min())
                neighbor_clearance = float(self.collision.book_neighbor_clearance(actions, self.target_id, poses).min())
                if shelf_clearance < 0.0 or neighbor_clearance < 0.0:
                    return False, {
                        "reason": "book_obstacle_clearance",
                        "book_shelf_clearance_m": shelf_clearance,
                        "book_neighbor_clearance_m": neighbor_clearance,
                    }
        return True, {"self_clearance_m": float(self_clearance.min()), "environment_clearance_m": float(environment_clearance.min())}

    def project(self, expert_action, proposed_action=None, residual=None, phase="align"):
        expert = np.asarray(expert_action, dtype=float).reshape(8)
        proposed = expert.copy() if proposed_action is None else np.asarray(proposed_action, dtype=float).reshape(8)
        correction = np.zeros(RESIDUAL_DIM) if residual is None else np.asarray(residual, dtype=float).reshape(RESIDUAL_DIM)
        info = {"phase": phase, "fallback": False, "fraction": 1.0, "projected": True}
        if not np.isfinite(expert).all() or not np.isfinite(proposed).all() or not np.isfinite(correction).all():
            info.update(fallback=True, fraction=0.0, reason="nonfinite_action")
            return expert, info
        if np.allclose(expert, proposed, rtol=0.0, atol=1e-9) and not np.any(correction):
            info["projected"] = False
            info["equivalence_tolerance"] = 1e-9
            return expert.copy(), info
        correction = np.clip(correction, -1.0, 1.0)
        correction[:3] *= float(phase in POSITION_MASK_STAGES)
        correction[3:6] *= float(phase in ROTATION_MASK_STAGES)
        correction[6] *= float(phase in ("preclose", "close"))
        reference = self.kinematics.pose(expert[:7])
        proposed_pose = self.kinematics.pose(proposed[:7])
        position_trust = 0.0 if phase in ("close", "lock_relative_pose") else self.limits.baseline_translation_trust_m
        rotation_trust = self.limits.baseline_rotation_trust_rad if phase == "raise" else math.radians(0.25)
        residual_rotation = self.limits.rotation_rad if phase == "raise" else math.radians(0.1)
        position_delta = np.clip(
            proposed_pose[:3, 3] - reference[:3, 3],
            -position_trust,
            position_trust,
        )
        angle_delta = rotation_log(proposed_pose[:3, :3] @ reference[:3, :3].T)
        angle_delta = np.clip(angle_delta, -rotation_trust, rotation_trust)
        desired_position = reference[:3, 3] + position_delta + correction[:3] * self.limits.translation_m
        desired_rotation = rotation_exp(angle_delta + correction[3:6] * residual_rotation) @ reference[:3, :3]
        finger = float(np.clip(
            proposed[-1] + correction[6] * self.limits.finger_m,
            expert[-1] - self.limits.finger_m,
            expert[-1] + self.limits.finger_m,
        ))
        reasons = []
        for fraction in (1.0, 0.5, 0.25, 0.0):
            position = reference[:3, 3] + fraction * (desired_position - reference[:3, 3])
            rotation = rotation_exp(fraction * rotation_log(desired_rotation @ reference[:3, :3].T)) @ reference[:3, :3]
            if fraction == 0.0:
                info.update(fallback=bool(reasons), fraction=0.0, reasons=reasons)
                return expert.copy(), info
            try:
                arm = self.kinematics.solve(
                    expert[:7], position, rotation, restarts=2, random_scale=0.02,
                    max_iterations=100, position_tolerance=0.0015,
                    orientation_tolerance=math.radians(0.5), seed=42,
                )
            except ValueError as error:
                reasons.append(str(error))
                continue
            delta = arm - expert[:7]
            delta[0] = np.clip(delta[0], -self.limits.lift_step_m, self.limits.lift_step_m)
            delta[1:] = np.clip(delta[1:], -self.limits.joint_step_rad, self.limits.joint_step_rad)
            candidate = np.append(expert[:7] + delta, finger)
            valid, metrics = self.valid_path(candidate, phase, expert)
            if valid:
                info.update(fraction=fraction, reasons=reasons, **metrics)
                return candidate, info
            reasons.append(metrics)
        info.update(fallback=True, fraction=0.0, reasons=reasons)
        return expert.copy(), info
