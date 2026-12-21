import math
import time

import numpy as np

from IK_controller.policy.contract import rotation_exp, rotation_log
from IK_controller.episode_geometry import parallelism_error


def nearest_arm_branch(kinematics, start, goal):
    start = np.asarray(start, dtype=float).reshape(7)
    result = np.asarray(goal, dtype=float).reshape(7).copy()
    for index, joint in enumerate(kinematics.arm_specs):
        if joint["kind"] not in ("revolute", "continuous"):
            continue
        center = int(round((start[index] - result[index]) / (2.0 * math.pi)))
        candidates = [
            result[index] + 2.0 * math.pi * turn
            for turn in range(center - 2, center + 3)
            if kinematics.lower[index] - 1e-12 <= result[index] + 2.0 * math.pi * turn <= kinematics.upper[index] + 1e-12
        ]
        if candidates:
            result[index] = min(candidates, key=lambda value: abs(value - start[index]))
    return result


def base_yaw_path_metrics(path, reference, max_delta):
    if max_delta is None:
        return {"base_yaw_path_valid": True}
    yaw = np.asarray(path, dtype=float).reshape((-1, 8))[:, 1]
    reference = float(reference)
    yaw_range = float(np.ptp(yaw))
    max_change = float(np.max(np.abs(yaw - reference)))
    return {
        "base_yaw_reference_rad": reference,
        "base_yaw_range_rad": yaw_range,
        "base_yaw_max_change_rad": max_change,
        "base_yaw_limit_rad": float(max_delta),
        "base_yaw_path_valid": bool(yaw_range <= max_delta + 1e-9 and max_change <= max_delta + 1e-9),
    }


def continuous_ik(
    kinematics, reference, position, rotation, position_tolerance, orientation_tolerance,
    max_joint_delta=None, max_lift_delta=None, collision=None, arm_radius_max=None,
    joint_bounds=None, deadline=None,
):
    from scipy.optimize import least_squares

    reference = np.asarray(reference, dtype=float).reshape(7)
    position = np.asarray(position, dtype=float).reshape(3)
    rotation = np.asarray(rotation, dtype=float).reshape((3, 3))
    ranges = np.maximum(kinematics.upper - kinematics.lower, 1e-9)
    lower = kinematics.lower.copy()
    upper = kinematics.upper.copy()
    if joint_bounds is not None:
        lower, upper = np.asarray(joint_bounds[0], dtype=float).copy(), np.asarray(joint_bounds[1], dtype=float).copy()
    if max_joint_delta is not None:
        if max_joint_delta <= 0:
            raise ValueError("连续 IK 的关节增量上限必须为正数")
        lower[1:] = np.maximum(lower[1:], reference[1:] - max_joint_delta)
        upper[1:] = np.minimum(upper[1:], reference[1:] + max_joint_delta)
    if max_lift_delta is not None:
        if max_lift_delta <= 0:
            raise ValueError("连续 IK 的升降增量上限必须为正数")
        lower[0] = max(lower[0], reference[0] - max_lift_delta)
        upper[0] = min(upper[0], reference[0] + max_lift_delta)
    initial = np.clip(reference, lower + 1e-10, upper - 1e-10)
    continuity_weight = 1.0 if max_joint_delta is not None or max_lift_delta is not None else 0.05
    if arm_radius_max is not None and collision is None:
        raise ValueError("圆柱约束 IK 需要碰撞模型")
    radius_target = None if arm_radius_max is None else arm_radius_max - 0.0002
    radius_tolerance = min(position_tolerance, 0.002)
    radius_cache = {}

    def radius(q):
        key = np.asarray(q, dtype=float).tobytes()
        if key not in radius_cache:
            radius_cache[key] = collision.arm_radial_max(np.append(q, 0.0))
        return radius_cache[key]

    def radius_residual(q):
        if radius_target is None:
            return np.empty(0)
        return np.array([max(0.0, radius(q) - radius_target) / radius_tolerance])

    def objective(q):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError("连续 IK 超过时间上限")
        pose = kinematics.pose(q)
        position_error = (pose[:3, 3] - position) / position_tolerance
        rotation_error = rotation_log(pose[:3, :3] @ rotation.T) / orientation_tolerance
        continuity = continuity_weight * (q - reference) / ranges
        return np.concatenate((position_error, rotation_error, continuity, radius_residual(q)))

    def objective_jacobian(q):
        raw = kinematics.jacobian(q, rotation)
        result = np.zeros((13 + (radius_target is not None), len(reference)))
        result[:3] = raw[:3] / position_tolerance
        result[3:6] = raw[3:6] / (orientation_tolerance * kinematics.orientation_weight)
        result[6:13] = continuity_weight * np.diag(1.0 / ranges)
        if radius_target is not None:
            for index in range(len(reference)):
                step = 1e-5 * max(ranges[index], 1e-3)
                plus = q.copy()
                minus = q.copy()
                plus[index] += step
                minus[index] -= step
                derivative = (radius(plus) - radius(minus)) / (2.0 * step)
                if radius(q) > radius_target:
                    result[-1, index] = derivative / radius_tolerance
        return result

    result = least_squares(
        objective, initial, jac=objective_jacobian, bounds=(lower, upper),
        x_scale=ranges, diff_step=1e-5, max_nfev=80,
        ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    candidate = nearest_arm_branch(kinematics, reference, result.x)
    pose = kinematics.pose(candidate)
    position_error = float(np.linalg.norm(pose[:3, 3] - position))
    orientation_error = float(np.linalg.norm(rotation_log(pose[:3, :3] @ rotation.T)))
    if position_error > position_tolerance or orientation_error > orientation_tolerance:
        raise ValueError(
            f"连续 IK 未达到位姿容差: position={position_error:.6f}, "
            f"orientation={math.degrees(orientation_error):.6f} deg"
        )
    if arm_radius_max is not None and radius(candidate) > arm_radius_max + 1e-9:
        raise ValueError(f"连续 IK 未满足机械臂圆柱约束: radius={radius(candidate):.6f}")
    return candidate


def global_continuous_ik(kinematics, reference, position, rotation, position_tolerance, orientation_tolerance, seed, restarts=6, collision=None, arm_radius_max=None, joint_bounds=None, deadline=None):
    reference = np.asarray(reference, dtype=float).reshape(7)
    if restarts < 1:
        raise ValueError("连续 IK 至少需要一个初值")
    rng = np.random.default_rng(seed)
    lower, upper = (kinematics.lower, kinematics.upper) if joint_bounds is None else joint_bounds
    errors = []
    for index in range(restarts):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError("多初值连续 IK 超过时间上限")
        initial = reference if index == 0 else rng.uniform(lower, upper)
        try:
            return continuous_ik(
                kinematics, initial, position, rotation,
                position_tolerance, orientation_tolerance,
                collision=collision, arm_radius_max=arm_radius_max,
                joint_bounds=joint_bounds, deadline=deadline,
            )
        except ValueError as error:
            errors.append(str(error))
    raise ValueError(f"多初值连续 IK 未收敛: {errors}")


def solve_ik_with_global_fallback(
    kinematics, initial, position, rotation, *, seed, restarts, random_scale,
    max_iterations, position_tolerance, orientation_tolerance, fallback_seed,
    fast_fallback=False, joint_bounds=None, deadline=None,
):
    if not fast_fallback:
        try:
            return kinematics.solve(
                initial, position, rotation,
                restarts=restarts, random_scale=random_scale, max_iterations=max_iterations,
                position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
                seed=seed, joint_bounds=joint_bounds, deadline=deadline,
            )
        except ValueError as original_error:
            try:
                return global_continuous_ik(
                    kinematics, initial, position, rotation,
                    position_tolerance, orientation_tolerance, fallback_seed,
                    joint_bounds=joint_bounds, deadline=deadline,
                )
            except ValueError as refinement_error:
                raise ValueError(f"{original_error}; {refinement_error}") from refinement_error
    try:
        return kinematics.solve(
            initial, position, rotation,
            restarts=min(restarts, 3), random_scale=random_scale,
            max_iterations=min(max_iterations, 120),
            position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
            seed=seed, joint_bounds=joint_bounds, deadline=deadline,
        )
    except ValueError as quick_error:
        try:
            return global_continuous_ik(
                kinematics, initial, position, rotation,
                position_tolerance, orientation_tolerance, fallback_seed,
                restarts=max(6, min(restarts, 12)),
                joint_bounds=joint_bounds, deadline=deadline,
            )
        except ValueError as refinement_error:
            try:
                return kinematics.solve(
                    initial, position, rotation,
                    restarts=restarts, random_scale=random_scale, max_iterations=max_iterations,
                    position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
                    seed=seed, joint_bounds=joint_bounds, deadline=deadline,
                )
            except ValueError as final_error:
                raise ValueError(f"{quick_error}; {refinement_error}; {final_error}") from final_error


def path_metrics(kinematics, actions):
    actions = np.asarray(actions, dtype=float).reshape((-1, 8))
    if len(actions) < 2:
        raise ValueError("完整路径至少需要起点和一个目标点")
    arm = actions[:, :7]
    delta = np.diff(arm, axis=0)
    angular = np.abs(delta[:, 1:])
    lift = np.abs(delta[:, 0])
    ranges = np.maximum(kinematics.upper - kinematics.lower, 1e-9)
    normalized_travel = np.linalg.norm(delta / ranges, axis=1)
    poses = (kinematics.poses(arm) if hasattr(kinematics, "poses")
             else np.asarray([kinematics.pose(action[:7]) for action in actions]))
    translation = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    rotation = np.asarray([
        np.linalg.norm(rotation_log(poses[index + 1, :3, :3] @ poses[index, :3, :3].T))
        for index in range(len(poses) - 1)
    ])
    tcp_length = float(translation.sum() + 0.10 * rotation.sum())
    direct = float(
        np.linalg.norm(poses[-1, :3, 3] - poses[0, :3, 3])
        + 0.10 * np.linalg.norm(rotation_log(poses[-1, :3, :3] @ poses[0, :3, :3].T))
    )
    max_angular = float(angular.max()) if angular.size else 0.0
    max_lift = float(lift.max()) if lift.size else 0.0
    lower_violation = np.maximum(kinematics.lower - arm, 0.0)
    upper_violation = np.maximum(arm - kinematics.upper, 0.0)
    return {
        "frames": int(len(actions) - 1),
        "joint_travel_rad": float(angular.sum()),
        "lift_travel_m": float(lift.sum()),
        "max_joint_step_rad": max_angular,
        "max_lift_step_m": max_lift,
        "max_finger_step_m": float(np.abs(np.diff(actions[:, -1])).max()),
        "tcp_path_length_m": float(translation.sum()),
        "rotation_path_rad": float(rotation.sum()),
        "weighted_tcp_path_length_m": tcp_length,
        "normalized_joint_travel": float(normalized_travel.sum()),
        "max_normalized_joint_step": float(np.linalg.norm(delta / ranges, axis=1).max()),
        "joint_limit_max_violation": float(max(lower_violation.max(), upper_violation.max())),
        "path_score": float(normalized_travel.sum() + tcp_length / max(direct, 0.010)),
    }


def rank_paths(kinematics, paths, angular_step, lift_step, finger_step=0.0005):
    ranked = []
    for index, path in enumerate(paths):
        metrics = path_metrics(kinematics, path)
        metrics["max_normalized_control_step"] = max(
            metrics["max_joint_step_rad"] / angular_step,
            metrics["max_lift_step_m"] / lift_step,
            metrics["max_finger_step_m"] / finger_step,
        )
        metrics["control_step_valid"] = bool(metrics["max_normalized_control_step"] <= 1.0 + 1e-6)
        metrics["joint_limits_valid"] = bool(metrics["joint_limit_max_violation"] <= 1e-8)
        ranked.append({"index": index, **metrics})
    return sorted(ranked, key=lambda item: (
        item["path_score"], item["max_normalized_control_step"],
        item["weighted_tcp_path_length_m"], item["index"],
    ))


def interpolate_joint_path(kinematics, start, goal, minimum_steps, angular_step, lift_step, finger_step=0.0005):
    start = np.asarray(start, dtype=float).reshape(8)
    goal = np.asarray(goal, dtype=float).reshape(8).copy()
    goal[:7] = nearest_arm_branch(kinematics, start[:7], goal[:7])
    steps = max(
        int(minimum_steps),
        int(math.ceil(1.5 * float(np.max(np.abs(goal[1:7] - start[1:7]))) / angular_step)),
        int(math.ceil(1.5 * abs(goal[0] - start[0]) / lift_step)),
        int(math.ceil(1.5 * abs(goal[-1] - start[-1]) / finger_step)),
    )
    progress = np.linspace(0.0, 1.0, steps + 1)
    return start[None, :] + progress[:, None] * (goal - start)[None, :]


def select_joint_path(kinematics, candidates, minimum_steps, angular_step, lift_step):
    paths = [
        interpolate_joint_path(kinematics, candidate["start"], candidate["goal"], minimum_steps, angular_step, lift_step)
        for candidate in candidates
    ]
    ranked = rank_paths(kinematics, paths, angular_step, lift_step)
    valid = [item for item in ranked if item["control_step_valid"] and item["joint_limits_valid"]]
    if not valid:
        raise ValueError("没有满足关节限位与单步跳变限制的完整路径")
    selected = valid[0]
    return paths[selected["index"]], selected, ranked


def approach_roll_paths(kin, start, end, normal, approach_axis, plane_limit, angular_step, lift_step):
    """Keep the measured start and checked IK endpoint, roll the wrist in between."""
    path = interpolate_joint_path(kin, start, end, 1, angular_step, lift_step)
    # Stay on the endpoint branch used by the insertion planner.
    if not np.allclose(path[-1], end, atol=1e-8, rtol=0):
        return
    rotations = kin.poses(path[:, :7])[:, :3, :3]
    if np.min(rotations[:, :, 2] @ approach_axis) <= 0.:
        return
    cosines = np.abs(rotations[:, :, 1] @ normal)
    peak = int(np.argmin(cosines))
    if peak in (0, len(path)-1) or cosines[peak] >= math.cos(plane_limit):
        return
    # gripper_joint rotates about tool Z. Roll the pad normal (tool Y)
    # toward the projection of the desired normal onto the local XY plane.
    x, y, _ = rotations[peak].T @ normal
    correction = math.remainder(math.atan2(-x, y), math.pi)
    for fraction in (.25, .5, 1.):
        via = path[peak].copy()
        via[6] += fraction * correction
        if not kin.lower[6] <= via[6] <= kin.upper[6]:
            continue
        a = interpolate_joint_path(kin, start, via, 1, angular_step, lift_step)
        b = interpolate_joint_path(kin, via, end, 1, angular_step, lift_step)
        if not (np.allclose(a[-1], via, atol=1e-8, rtol=0) and np.allclose(b[-1], end, atol=1e-8, rtol=0)):
            continue
        yield np.vstack((a, b[1:]))


def plan_cartesian_path(
    kinematics,
    collision,
    start_action,
    desired_position,
    desired_rotation,
    finger,
    minimum_steps,
    cartesian_step,
    rotation_step,
    angular_step,
    lift_step,
    position_tolerance,
    orientation_tolerance,
    target_id=None,
    self_clearance_min=-0.030,
    environment_clearance_min=-0.003,
    seed=42,
    variants=3,
    max_frames=1500,
    pose_refiner=None,
    previous_path=None,
    previous_executed=0,
    parallelism_max_rad=None,
    arm_radius_max=None,
    path_validator=None,
    base_yaw_reference=None,
    max_base_yaw_delta=None,
    deadline=None,
    joint_space_first=False,
    preferred_endpoint=None,
    approach_recovery_axis=None,
):
    start_action = np.asarray(start_action, dtype=float).reshape(8)
    start_arm = start_action[:7].copy()
    if (base_yaw_reference is None) != (max_base_yaw_delta is None):
        raise ValueError("偏航参考角和路径偏航上限必须同时提供")
    if max_base_yaw_delta is not None and max_base_yaw_delta <= 0.0:
        raise ValueError("路径偏航上限必须为正数")
    joint_bounds = None
    start_pose = kinematics.pose(start_arm)
    start_position = start_pose[:3, 3]
    start_rotation = start_pose[:3, :3]
    desired_position = np.asarray(desired_position, dtype=float).reshape(3)
    desired_rotation = np.asarray(desired_rotation, dtype=float).reshape((3, 3))
    delta_rotation = rotation_log(start_rotation.T @ desired_rotation)
    distance = float(np.linalg.norm(desired_position - start_position))
    base_steps = max(
        int(minimum_steps),
        int(math.ceil(1.5 * distance / cartesian_step)),
        int(math.ceil(1.5 * float(np.linalg.norm(delta_rotation)) / rotation_step)),
        int(math.ceil(1.5 * abs(finger - start_action[-1]) / 0.0005)),
    )
    candidates = []
    diagnostics = []

    def solve(initial, position, rotation, position_limit, orientation_limit, solve_seed, endpoint=False):
        attempts = (
            (8, 0.2, 200, position_limit, orientation_limit),
            (4, 1.0, 200, position_limit, orientation_limit),
            (12, 1.5, 250, position_limit, orientation_limit),
            (12, 1.5, 250, position_tolerance, orientation_limit),
        ) if endpoint else (
            (1, 0.0, 120, position_limit, orientation_limit),
            (4, 0.25, 160, position_limit, orientation_limit),
            (8, 0.75, 200, position_tolerance, orientation_limit),
        )
        last_error = None
        for restarts, scale, iterations, position_limit_now, orientation_limit_now in attempts:
            if deadline is not None and time.monotonic() >= deadline:
                raise ValueError("路径规划超过时间上限")
            try:
                result = kinematics.solve(
                    initial, position, rotation,
                    restarts=restarts, random_scale=scale, max_iterations=iterations,
                    position_tolerance=position_limit_now,
                    orientation_tolerance=orientation_limit_now,
                    seed=solve_seed, joint_bounds=joint_bounds, deadline=deadline,
                )
                if (
                    endpoint
                    and arm_radius_max is not None
                    and collision.arm_radial_max(np.append(result, finger)) > arm_radius_max + 1e-9
                ):
                    raise ValueError("IK 端点超出机械臂圆柱约束")
                return result
            except ValueError as error:
                last_error = error
        if endpoint:
            try:
                result = global_continuous_ik(
                    kinematics, initial, position, rotation,
                    position_limit, orientation_limit, solve_seed + 900000,
                    collision=collision, arm_radius_max=arm_radius_max if endpoint else None,
                    joint_bounds=joint_bounds, deadline=deadline,
                )
                if (
                    arm_radius_max is not None
                    and collision.arm_radial_max(np.append(result, finger)) > arm_radius_max + 1e-9
                ):
                    raise ValueError("连续 IK 端点超出机械臂圆柱约束")
                return result
            except ValueError as error:
                last_error = f"{last_error}; {error}"
        raise ValueError(str(last_error))

    def solve_endpoint(initial, position, rotation, solve_seed):
        try:
            return solve(
                initial, position, rotation,
                position_tolerance, orientation_tolerance, solve_seed, endpoint=True,
            )
        except ValueError as error:
            last_error = error
        try:
            result = global_continuous_ik(
                kinematics, initial, position, rotation,
                position_tolerance, orientation_tolerance, solve_seed + 900000,
                restarts=12, collision=collision, arm_radius_max=arm_radius_max,
                joint_bounds=joint_bounds, deadline=deadline,
            )
            if (
                arm_radius_max is not None
                and collision.arm_radial_max(np.append(result, finger)) > arm_radius_max + 1e-9
            ):
                raise ValueError("连续 IK 端点超出机械臂圆柱约束")
            return result
        except ValueError as error:
            raise ValueError(f"{last_error}; {error}") from error

    def add_candidate(path, variant, subdivision, mode, refined_waypoints=0):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError("路径规划超过时间上限")
        if not np.isfinite(path).all():
            raise ValueError("完整路径包含 NaN 或 Infinity")
        metrics = path_metrics(kinematics, path)
        metrics["refined_waypoints"] = refined_waypoints
        metrics.update(base_yaw_path_metrics(path, base_yaw_reference, max_base_yaw_delta))
        endpoint_arm_max_radius_m = None
        path_arm_max_radius_m = None
        if arm_radius_max is not None:
            arm_radii = collision.arm_radial_max(path)
            endpoint_arm_max_radius_m = float(arm_radii[-1])
            path_arm_max_radius_m = float(arm_radii.max())
        metrics["endpoint_arm_max_radius_m"] = endpoint_arm_max_radius_m
        metrics["path_arm_max_radius_m"] = path_arm_max_radius_m
        validator_valid = True
        if path_validator is not None:
            validator_valid, validator_metrics = path_validator(path)
            metrics.update(validator_metrics)
        max_control_step = max(
            metrics["max_joint_step_rad"] / angular_step,
            metrics["max_lift_step_m"] / lift_step,
            metrics["max_finger_step_m"] / 0.0005,
        )
        self_clearance, environment_clearance = collision.clearance_components(path, target_id)
        max_parallelism = None
        if parallelism_max_rad is not None:
            max_parallelism = max(
                parallelism_error(kinematics.pose(action[:7])[:3, :3], desired_rotation)
                for action in path
            )
        selected = {
            "variant": variant, "subdivision": subdivision, "mode": mode,
            "self_clearance_min_m": float(self_clearance.min()),
            "environment_clearance_min_m": float(environment_clearance.min()),
            "max_parallelism_error_rad": max_parallelism,
            **metrics, "max_normalized_control_step": float(max_control_step),
        }
        if (
            max_control_step > 1.0 + 1e-6
            or metrics["joint_limit_max_violation"] > 1e-8
            or self_clearance.min() < self_clearance_min
            or environment_clearance.min() < environment_clearance_min
            or (max_parallelism is not None and max_parallelism > parallelism_max_rad)
            or (endpoint_arm_max_radius_m is not None and endpoint_arm_max_radius_m > arm_radius_max + 1e-9)
            or not validator_valid
            or not metrics["base_yaw_path_valid"]
        ):
            diagnostics.append(selected)
            return False
        candidates.append({"path": path, "metrics": selected})
        return True

    def selected_result():
        if not candidates:
            raise ValueError(f"没有到达阶段目标的完整无碰撞路径: {diagnostics[-8:]}")
        ranked = sorted(candidates, key=lambda item: (
            item["metrics"]["path_score"], item["metrics"]["max_normalized_control_step"],
            item["metrics"]["weighted_tcp_path_length_m"], item["metrics"]["variant"],
        ))
        return {
            "actions": ranked[0]["path"],
            "selection": ranked[0]["metrics"],
            "candidates": [item["metrics"] for item in candidates],
            "failed_candidates": diagnostics,
            "full_path_to_goal": True,
        }

    if joint_space_first:
        endpoints = [] if preferred_endpoint is None else [np.asarray(preferred_endpoint, dtype=float).reshape(7)]
        if not endpoints:
            for variant in range(variants):
                if deadline is not None and time.monotonic() >= deadline:
                    raise ValueError("关节空间路径规划超过时间上限")
                variant_seed = int(seed) + 10000 * variant
                try:
                    endpoint = solve_ik_with_global_fallback(
                        kinematics,
                        start_arm if variant % 2 == 0 else np.zeros(7),
                        desired_position, desired_rotation,
                        seed=variant_seed, restarts=6, random_scale=2.0,
                        max_iterations=180, position_tolerance=position_tolerance,
                        orientation_tolerance=orientation_tolerance,
                        fallback_seed=variant_seed + 900000, fast_fallback=True,
                        joint_bounds=joint_bounds, deadline=deadline,
                    )
                    endpoints.append(endpoint)
                except ValueError as error:
                    diagnostics.append({"variant": variant, "mode": "joint_space_first", "error": str(error)})
        for variant, endpoint in enumerate(endpoints):
            endpoint = nearest_arm_branch(kinematics, start_arm, endpoint)
            path = interpolate_joint_path(
                kinematics, start_action, np.append(endpoint, finger),
                1, angular_step, lift_step,
            )
            add_candidate(path, variant, 1, "joint_space_first")
        if candidates:
            return selected_result()

    if previous_path is not None:
        previous = np.asarray(previous_path, dtype=float).reshape((-1, 8))
        if 0 <= previous_executed < len(previous) - 1:
            previous_pose = kinematics.pose(previous[-1, :7])
            endpoint_position_error = float(np.linalg.norm(previous_pose[:3, 3] - desired_position))
            endpoint_rotation_error = float(np.linalg.norm(rotation_log(previous_pose[:3, :3] @ desired_rotation.T)))
            if (
                endpoint_position_error <= position_tolerance
                and endpoint_rotation_error <= orientation_tolerance
                and abs(previous[-1, -1] - finger) <= 0.0005
            ):
                continuation = np.concatenate((start_action[None, :], previous[previous_executed:]), axis=0)
                if add_candidate(continuation, -1, 1, "receding_suffix"):
                    variants = 0
                elif approach_recovery_axis is not None and parallelism_max_rad is not None and previous_executed == 0:
                    # Alignment may finish within its Cartesian tolerance while
                    # still several control steps away from the next IK path.
                    if diagnostics[-1]["max_normalized_control_step"] > 1.0 + 1e-6:
                        bridge = interpolate_joint_path(
                            kinematics, start_action, previous[0], 1, angular_step, lift_step,
                        )
                        if (len(bridge) + len(previous) - 2 <= max_frames
                                and np.allclose(bridge[-1], previous[0], rtol=0, atol=1e-8)
                                and np.min(kinematics.poses(bridge[:, :7])[:, :3, 2] @ approach_recovery_axis) > 0):
                            joined = np.vstack((bridge, previous[1:]))
                            if add_candidate(joined, -1, 1, "approach_joint_bridge"):
                                return selected_result()
                    for adjusted in approach_roll_paths(
                            kinematics, start_action, previous[-1], desired_rotation[:, 1],
                            approach_recovery_axis, parallelism_max_rad, angular_step, lift_step):
                        if add_candidate(adjusted, -1, 1, "approach_wrist_roll"):
                            return selected_result()

    for variant in range(variants):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError("路径规划超过时间上限")
        variant_seed = int(seed) + 10000 * variant
        try:
            endpoint = solve_endpoint(
                start_arm if variant % 2 == 0 else np.zeros(7),
                desired_position, desired_rotation, variant_seed,
            )
        except ValueError as error:
            diagnostics.append({"variant": variant, "error": str(error)})
            continue
        endpoint = nearest_arm_branch(kinematics, start_arm, endpoint)
        joint_path = interpolate_joint_path(
            kinematics, start_action, np.append(endpoint, finger),
            1, angular_step, lift_step,
        )
        add_candidate(joint_path, variant, 1, "joint_space_complete")
        planned_steps = base_steps
        if planned_steps > max_frames:
            diagnostics.append({"variant": variant, "error": f"完整路径需要 {planned_steps} 帧，超过 {max_frames}"})
            continue
        waypoint_position_tolerance = min(
            position_tolerance, max(0.0005, 0.25 * distance / planned_steps),
        )
        waypoint_orientation_tolerance = min(
            orientation_tolerance,
            max(math.radians(0.1), 0.25 * float(np.linalg.norm(delta_rotation)) / planned_steps),
        )
        for subdivision in (1, 2, 4):
            steps = planned_steps * subdivision
            if steps > max_frames:
                break
            arm_path = [start_arm.copy()]
            refined_waypoints = 0
            failed = None
            for frame in range(1, steps + 1):
                if deadline is not None and time.monotonic() >= deadline:
                    failed = f"waypoint_{frame}: 路径规划超过时间上限"
                    break
                progress = frame / steps
                position = start_position + progress * (desired_position - start_position)
                rotation = start_rotation @ rotation_exp(progress * delta_rotation)
                try:
                    q = solve(
                        arm_path[-1], position, rotation,
                        waypoint_position_tolerance, waypoint_orientation_tolerance,
                        variant_seed + frame,
                    )
                except ValueError as error:
                    failed = f"waypoint_{frame}: {error}"
                    break
                candidate = nearest_arm_branch(kinematics, arm_path[-1], q)
                difference = candidate - arm_path[-1]
                if (
                    np.max(np.abs(difference[1:])) > max(0.10, 4.0 * angular_step)
                    or abs(difference[0]) > 4.0 * lift_step
                ):
                    try:
                        refined = continuous_ik(
                            kinematics, arm_path[-1], position, rotation,
                            position_tolerance, orientation_tolerance,
                            max_joint_delta=max(0.10, 4.0 * angular_step),
                            max_lift_delta=4.0 * lift_step,
                            joint_bounds=joint_bounds, deadline=deadline,
                        )
                    except ValueError:
                        refined = None
                        if pose_refiner is not None:
                            try:
                                refined = nearest_arm_branch(
                                    kinematics, arm_path[-1], pose_refiner(arm_path[-1], position, rotation),
                                )
                            except ValueError:
                                refined = None
                    ranges = np.maximum(kinematics.upper - kinematics.lower, 1e-9)
                    if refined is not None and np.linalg.norm((refined - arm_path[-1]) / ranges) < np.linalg.norm(difference / ranges):
                        candidate = refined
                        refined_waypoints += 1
                difference = candidate - arm_path[-1]
                subdivisions = max(
                    1,
                    int(math.ceil(float(np.max(np.abs(difference[1:]))) / angular_step)),
                    int(math.ceil(abs(difference[0]) / lift_step)),
                )
                branch_start = arm_path[-1].copy()
                arm_path.extend(
                    branch_start + fraction * difference
                    for fraction in np.linspace(0.0, 1.0, subdivisions + 1)[1:]
                )
            if failed is not None:
                diagnostics.append({"variant": variant, "subdivision": subdivision, "error": failed})
                continue
            finger_path = start_action[-1] + np.linspace(0.0, 1.0, len(arm_path)) * (finger - start_action[-1])
            path = np.column_stack((np.asarray(arm_path), finger_path))
            add_candidate(path, variant, subdivision, "cartesian_complete", refined_waypoints)
            break
    return selected_result()


def plan_joint_rrt_path(
    kinematics, collision, start_action, goal_action, *, target_id=None,
    self_clearance_min, environment_clearance_min, angular_step, lift_step,
    seed=42, max_nodes=400, steer_normalized=0.10, path_validator=None,
    deadline=None, edge_validation_scale=1.0,
):
    start = np.asarray(start_action, dtype=float).reshape(8)
    goal = np.asarray(goal_action, dtype=float).reshape(8).copy()
    goal[:7] = nearest_arm_branch(kinematics, start[:7], goal[:7])
    if max_nodes < 2 or steer_normalized <= 0.0 or edge_validation_scale < 1.0:
        raise ValueError("RRT 节点数、扩展步长和边检查步长倍率必须为正数")
    ranges = np.maximum(kinematics.upper - kinematics.lower, 1e-9)
    local_lower = np.maximum(kinematics.lower, np.minimum(start[:7], goal[:7]) - 0.10 * ranges)
    local_upper = np.minimum(kinematics.upper, np.maximum(start[:7], goal[:7]) + 0.10 * ranges)

    def validator_valid(path):
        if path_validator is None:
            return True
        result = path_validator(path)
        return bool(result[0] if isinstance(result, tuple) else result)

    def edge_between(first, second, coarse=False):
        scale = edge_validation_scale if coarse else 1.0
        edge = interpolate_joint_path(
            kinematics, first, second, 1, angular_step * scale, lift_step * scale,
        )
        self_clearance, environment_clearance = collision.clearance_components(edge, target_id)
        valid = (
            np.isfinite(edge).all()
            and self_clearance.min() >= self_clearance_min
            and environment_clearance.min() >= environment_clearance_min
            and validator_valid(edge)
        )
        return edge if valid else None

    if deadline is not None and time.monotonic() >= deadline:
        raise ValueError("RRT 搜索超过时间上限")
    direct = edge_between(start, goal)
    if direct is not None:
        selected = rank_paths(kinematics, [direct], angular_step, lift_step)[0]
        selected.update({
            "planner": "joint_rrt", "rrt_nodes": 1, "rrt_shortcuts": 0,
            "rrt_shortcut_search_completed": True, "rrt_shortcut_deadline_reached": False,
        })
        return {
            "actions": direct, "selection": selected, "candidates": [selected],
            "failed_candidates": [], "full_path_to_goal": True,
        }
    rng = np.random.default_rng(seed)
    nodes = [start]
    parents = [-1]
    found = None
    for iteration in range(max_nodes - 1):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError(f"RRT 搜索超过时间上限: nodes={len(nodes)}/{max_nodes}")
        sample = goal if rng.random() < 0.20 else np.append(
            rng.uniform(local_lower, local_upper) if rng.random() < 0.85 else rng.uniform(kinematics.lower, kinematics.upper),
            goal[-1],
        )
        distances = [
            float(np.linalg.norm((node[:7] - sample[:7]) / ranges))
            for node in nodes
        ]
        nearest_index = int(np.argmin(distances))
        nearest = nodes[nearest_index]
        difference = (sample[:7] - nearest[:7]) / ranges
        distance = float(np.linalg.norm(difference))
        if distance < 1e-12:
            continue
        scale = min(1.0, steer_normalized / distance)
        candidate = nearest.copy()
        candidate[:7] += (sample[:7] - nearest[:7]) * scale
        edge = edge_between(nearest, candidate, coarse=True)
        if edge is None:
            continue
        nodes.append(edge[-1])
        parents.append(nearest_index)
        if len(nodes) % 2:
            continue
        connection = edge_between(nodes[-1], goal, coarse=True)
        if connection is None:
            continue
        indices = []
        index = len(nodes) - 1
        while index >= 0:
            indices.append(index)
            index = parents[index]
        indices.reverse()
        raw = [nodes[indices[0]]]
        for first, second in zip(indices, indices[1:]):
            segment = interpolate_joint_path(
                kinematics, nodes[first], nodes[second], 1, angular_step, lift_step,
            )
            raw.extend(segment[1:])
        raw.extend(connection[1:])
        found = np.asarray(raw)
        break
    if found is None:
        raise ValueError(f"RRT 在 {len(nodes)} 个节点内没有找到完整无碰撞路径")

    def travel(path):
        return float(np.linalg.norm(np.diff(path[:, :7], axis=0) / ranges, axis=1).sum())

    best = found
    best_cost = travel(best)
    shortcuts = 0
    shortcut_deadline_reached = False
    for _ in range(80):
        if deadline is not None and time.monotonic() >= deadline:
            shortcut_deadline_reached = True
            break
        first, second = sorted(rng.choice(len(best), size=2, replace=False))
        if second - first < 2:
            continue
        edge = edge_between(best[first], best[second], coarse=True)
        if edge is None:
            continue
        candidate = np.concatenate((best[:first + 1], edge[1:], best[second + 1:]), axis=0)
        cost = travel(candidate)
        if cost < best_cost - 1e-9:
            best, best_cost = candidate, cost
            shortcuts += 1
    dense = [best[0]]
    for first, second in zip(best[:-1], best[1:]):
        dense.extend(interpolate_joint_path(
            kinematics, first, second, 1, angular_step, lift_step,
        )[1:])
    best = np.asarray(dense)
    self_clearance, environment_clearance = collision.clearance_components(best, target_id)
    if self_clearance.min() < self_clearance_min or environment_clearance.min() < environment_clearance_min or not validator_valid(best):
        raise ValueError("RRT 最终路径未通过完整碰撞复核")
    selected = rank_paths(kinematics, [best], angular_step, lift_step)[0]
    selected.update({
        "planner": "joint_rrt", "rrt_nodes": len(nodes), "rrt_shortcuts": shortcuts,
        "rrt_shortcut_search_completed": not shortcut_deadline_reached,
        "rrt_shortcut_deadline_reached": shortcut_deadline_reached,
        "self_clearance_min_m": float(self_clearance.min()),
        "environment_clearance_min_m": float(environment_clearance.min()),
    })
    return {
        "actions": best, "selection": selected, "candidates": [selected],
        "failed_candidates": [], "full_path_to_goal": True,
    }


def plan_joint_space_recovery(
    kinematics, collision, start_action, desired_position, desired_rotation, finger, *,
    target_id, self_clearance_min, environment_clearance_min, angular_step, lift_step,
    position_tolerance, orientation_tolerance, path_validator, seed=42,
    max_endpoints=8, deadline=None,
):
    start = np.asarray(start_action, dtype=float).reshape(8)
    errors = []
    for endpoint_index in range(max_endpoints):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError(f"关节空间恢复超过时间上限: {errors[-4:]}")
        endpoint_seed = int(seed) + endpoint_index
        try:
            endpoint = solve_ik_with_global_fallback(
                kinematics, start[:7] if endpoint_index % 2 == 0 else np.zeros(7),
                desired_position, desired_rotation,
                seed=endpoint_seed, restarts=5, random_scale=2.0, max_iterations=180,
                position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
                fallback_seed=endpoint_seed + 900, fast_fallback=True,
                deadline=min(deadline, time.monotonic() + 8.0) if deadline is not None else time.monotonic() + 8.0,
            )
            goal = np.append(nearest_arm_branch(kinematics, start[:7], endpoint), finger)
            endpoint_valid, endpoint_metrics = path_validator(np.stack((start, goal)))
            self_clearance, environment_clearance = collision.clearance_components(goal, target_id)
            if (
                not endpoint_valid
                or self_clearance < self_clearance_min
                or environment_clearance < environment_clearance_min
            ):
                errors.append({
                    "endpoint_index": endpoint_index, "endpoint_metrics": endpoint_metrics,
                    "self_clearance_m": self_clearance, "environment_clearance_m": environment_clearance,
                })
                continue
            plan = plan_joint_rrt_path(
                kinematics, collision, start, goal, target_id=target_id,
                self_clearance_min=self_clearance_min,
                environment_clearance_min=environment_clearance_min,
                angular_step=angular_step, lift_step=lift_step,
                seed=endpoint_seed, max_nodes=600, path_validator=path_validator,
                deadline=min(deadline, time.monotonic() + 25.0) if deadline is not None else time.monotonic() + 25.0,
            )
        except ValueError as error:
            errors.append({"endpoint_index": endpoint_index, "error": str(error)})
            continue
        final_valid, final_metrics = path_validator(plan["actions"])
        if not final_valid:
            raise ValueError("关节空间恢复的最终完整路径未通过约束复核")
        plan["selection"].update(final_metrics)
        plan["selection"].update({
            "recovery_strategy": "collision_checked_joint_space_connection",
            "endpoint_index": endpoint_index, "endpoint_seed": endpoint_seed,
            "endpoint_metrics": endpoint_metrics,
        })
        return plan
    raise ValueError(f"关节空间恢复没有满足完整约束的终点和连接路径: {errors[-8:]}")


def high_observation_grasp_seed(
    kinematics, start_arm, aim_position, pregrasp_position, rotation, *,
    seed, aim_position_tolerance, aim_orientation_tolerance,
    pregrasp_position_tolerance, pregrasp_orientation_tolerance, deadline=None,
):
    aim = solve_ik_with_global_fallback(
        kinematics, np.zeros(7), aim_position, rotation,
        seed=1000 + seed, restarts=3, random_scale=2.0, max_iterations=200,
        position_tolerance=aim_position_tolerance, orientation_tolerance=aim_orientation_tolerance,
        fallback_seed=9000 + seed, fast_fallback=True,
        deadline=min(deadline, time.monotonic() + 15.0) if deadline is not None else time.monotonic() + 15.0,
    )
    pregrasp = solve_ik_with_global_fallback(
        kinematics, start_arm, pregrasp_position, rotation,
        seed=seed + 1, restarts=8, random_scale=1.5, max_iterations=220,
        position_tolerance=pregrasp_position_tolerance,
        orientation_tolerance=pregrasp_orientation_tolerance,
        fallback_seed=901 + seed, fast_fallback=True,
        deadline=min(deadline, time.monotonic() + 15.0) if deadline is not None else time.monotonic() + 15.0,
    )
    return {"aim_arm": aim, "pregrasp_arm": pregrasp}
