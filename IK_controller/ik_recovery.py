"""Additional IK routes with a rigidly attached book. All poses are in base coordinates."""
import math
import time

import numpy as np

from IK_controller.episode_geometry import BASE_HEIGHT_M, PRESENT_HEIGHT_WORLD_M, WORKSPACE_RADIUS_M
from IK_controller.motion_planning import (base_yaw_path_metrics, continuous_ik, interpolate_joint_path, nearest_arm_branch,
                                rank_paths, solve_ik_with_global_fallback)
from IK_controller.policy.contract import rotation_exp
from IK_controller.Workspace_Scan import collision_metrics


def pending_approach(path, executed, measured, angular_step, lift_step):
    """A parallel pad can be on a different IK branch from the next segment."""
    if path is None or executed >= len(path) - 1:
        return False
    remaining = np.abs(path[-1, :7] - np.asarray(measured)[:7])
    return bool(remaining[0] > lift_step or np.max(remaining[1:]) > angular_step)


def low_shelf_observation(target):
    """Bias low shelf alignment toward a branch that can fold for the turn."""
    center = target["center_base"]
    if center[2] >= .35:
        return None
    edge = target.get("edge_grasp")
    if edge:
        if abs(edge["angle_deg"]) <= 45.:
            return None
        # Start at contact pitch and swing the wrist through the steeper
        # entry angle. Re-apply only the residual offset after remeasurement.
        side = -np.sign(center @ target["row_direction"]) or 1.
        return dict(offset=(-.01 - target.get("pregrasp_extension_m", 0.),
                            .08 * side - target.get("pregrasp_lateral_offset_m", 0.),
                            -target.get("pregrasp_lift_offset_m", 0.)),
                    pad_deg=math.copysign(45., edge["angle_deg"]), raise_fraction=.5)
    across = float(center @ target["row_direction"])
    if target["approach"][1] < -.99 and .10 < abs(across) <= WORKSPACE_RADIUS_M / 2:
        # Look past the corner of the column before reaching down the row.
        lateral = -math.copysign(.12, across) - target.get("pregrasp_lateral_offset_m", 0.)
        vertical = .22 - target.get("pregrasp_lift_offset_m", 0.)
        return dict(offset=(0., lateral, vertical), pad_deg=0., raise_fraction=.5)
    if target["approach"][0] > -.99 or abs(center[1]) > .10:
        return None
    side = 1. if center[1] > 0 else -1.
    # Bias the observation away from the wrist singularity at the centre.
    shift = .12 if abs(center[1]) < .025 else .045
    row = target["row_direction"]
    desired_y = center[1] + side * shift
    lateral = (desired_y - target["pregrasp_base"][1]) * row[1]
    vertical = center[2] + .22 - target["pregrasp_base"][2]
    return dict(offset=(0., lateral, vertical), pad_deg=60., raise_fraction=.7 if side > 0 else .5,
                seed=np.array([.20, 1.1*side, -.44, 2.04, 1.79, -.46*side, -2.09*side]))


def middle_shelf_observation(target):
    """Move the observation away from the column, keeping the original grasp point."""
    center = target["center_base"]
    across = float(center @ target["row_direction"])
    if target.get("edge_grasp") or not .35 <= center[2] < .75 or abs(across) > WORKSPACE_RADIUS_M / 2:
        return None
    lateral = math.copysign(.12, across) - target.get("pregrasp_lateral_offset_m", 0.)
    lift = .08 - target.get("pregrasp_lift_offset_m", 0.)
    return dict(offset=(0., lateral, lift), pad_deg=-45., seed=np.zeros(7))


def curved_approach(kin, collision, target, observation, rotation, *, angular_step, lift_step,
                    self_min, environment_min, yaw_reference, max_yaw, plane_tolerance, deadline):
    """Interpolate the pad orientation in Cartesian space and solve through insertion."""
    finger = target["preclose_finger_position"]
    begin = kin.pose(observation)
    p0, r0 = begin[:3, 3], begin[:3, :3]
    aim, contact = target["aim_base"], target["contact_base"].copy()
    edge = target.get("edge_grasp") or {}
    pitch = math.radians(edge.get("angle_deg", 0.))
    # A steep entry can clear the palm at aim but trap the forearm near the
    # spine. Flatten the pitch during insertion, preserving projected depth.
    final_pitch = float(np.clip(pitch, -math.pi/4, math.pi/4))
    pitch_change = final_pitch - pitch
    contact_rotation = rotation @ rotation_exp(np.array([0., pitch_change, 0.]))
    if pitch_change:
        contact[2] = aim[2] - edge["dz_m"] - target["insertion_depth"] * math.tan(final_pitch/2)
    row = target["row_direction"]
    inward = -np.sign(aim @ row) * row
    delta = kin.rotation_log(r0.T @ rotation)
    # The offset reaches its maximum halfway to aim and vanishes at both ends.
    for lateral, height in ((.04, .08), (0., 0.), (.06, 0.), (.085, .12), (.025, -.04)):
        if time.monotonic() >= deadline:
            break
        arch = inward * lateral + [0., 0., height]
        parts = [np.append(observation, finger)[None]]
        try:
            for insert in (False, True):
                count = 10 if insert else 20
                for i in range(1, count + 1):
                    u = i / count
                    if insert:
                        xyz = aim + u * (contact - aim)
                        change = pitch_change * min(1., 2*u)
                        rot = rotation @ rotation_exp(np.array([0., change, 0.]))
                        if pitch_change:
                            xyz[2] = aim[2] - edge["dz_m"] - target["insertion_depth"] * math.tan((pitch+change)/2)
                    else:
                        xyz = p0 + u * (aim - p0) + 4 * u * (1-u) * arch
                        rot = r0 @ rotation_exp(delta * u)
                    previous = parts[-1][-1]
                    arm = continuous_ik(kin, previous[:7], xyz, rot, .0005 if insert else .001,
                                        math.radians(.1), deadline=deadline)
                    parts.append(interpolate_joint_path(
                        kin, previous, np.append(arm, finger), 1, angular_step, lift_step)[1:])
                if not insert:
                    split = sum(map(len, parts)) - 1
        except (ValueError, StopIteration):
            continue
        path = np.concatenate(parts)
        if not base_yaw_path_metrics(path, yaw_reference, max_yaw)["base_yaw_path_valid"]:
            continue
        poses = kin.poses(path[:, :7])
        face = poses[:, :3, 2] @ target["approach"]
        parallel = np.abs(poses[:, :3, 1] @ rotation[:, 1])
        if (face.min() <= 0 or parallel.min() < math.cos(plane_tolerance)
                or parallel[split:].min() < math.cos(math.radians(.5))):
            continue
        sc, ec = collision.clearance_components(path, target["target_id"])
        if sc.min() < self_min or ec.min() < environment_min:
            continue
        score = rank_paths(kin, [path], angular_step, lift_step)[0]
        if not (score["control_step_valid"] and score["joint_limits_valid"]):
            continue
        score.update(planner="curved_approach_ik", lateral_m=lateral, height_m=height,
                     entry_pitch_deg=math.degrees(pitch), contact_pitch_deg=math.degrees(final_pitch),
                     approach_axis_min_dot=float(face.min()), self_clearance_min_m=float(sc.min()),
                     environment_clearance_min_m=float(ec.min()), includes_insertion=True)
        return {"actions": path[:split+1], "insertion": path[split:], "selection": score,
                "contact_base": contact, "contact_rotation": contact_rotation, "aim_rotation": rotation}
    return None


def edge_grasp(kin, collision, item, target, start_arm, *, angular_step, lift_step,
               self_min, environment_min, max_yaw, deadline):
    """Try a different height or in-plane angle when a straight insertion is obstructed."""
    name = item["name"]
    finger = target["preclose_finger_position"]
    base_rot = np.asarray(target["contact_rotation"])
    base = np.asarray(target["contact_base"])
    aim = np.asarray(target["aim_base"])
    initial = np.zeros(7)
    ref = collision.transforms(np.r_[initial, finger])
    links = ("gripper", "finger_left", "finger_right")
    local = {link: np.linalg.inv(kin.pose(initial)) @ ref[link][0] for link in links}
    pairs = [(link, obstacle) for link in links for obstacle in collision.scene_boxes if obstacle != name]
    boxes = collision.environment_arm_boxes | collision.scene_boxes
    n = max(2, int(np.ceil(np.linalg.norm(base-aim)/.001))+1)
    scene = {k: np.broadcast_to(v, (n,4,4)) for k,v in collision.scene_transforms.items()}

    def minimum(rot, dz):
        tcp = np.repeat(np.eye(4)[None], n, axis=0)
        tcp[:, :3, :3] = rot
        tcp[:, :3, 3] = np.linspace(aim, base, n) + [0., 0., dz]
        return float(collision_metrics(scene | {link:tcp @ local[link] for link in links}, boxes, pairs).min())

    nominal = minimum(base_rot, 0.)
    if nominal >= environment_min:
        return None
    height_limit = max(0., item["height"]/2-.045)
    # Preserve the original projected insertion depth at the book's front center.
    depth = target["insertion_depth"]
    trials = [(0., z) for z in (.05, .07, .09, height_limit, -.05, -.07)]
    for deg in (55, -55, 56, -56, 60, -60, -45, 45, -30, 30, -15, 15):
        angle = math.radians(deg)
        trials.append((angle, -depth*math.tan(angle/2)))
    for j, (angle, dz) in enumerate(trials):
        if time.monotonic() >= deadline:
            break
        if abs(dz) > height_limit:
            continue
        rot = base_rot @ rotation_exp(np.array([0., angle, 0.]))
        gap = minimum(rot, dz)
        if gap < environment_min:
            continue
        offset = np.array([0., 0., dz])
        for i, seed in enumerate((initial, start_arm)):
            try:
                end = min(deadline, time.monotonic()+4.)
                a = solve_ik_with_global_fallback(
                    kin, seed, aim+offset, rot, seed=1042+j+i, restarts=5, random_scale=2.,
                    max_iterations=180, position_tolerance=.0005, orientation_tolerance=math.radians(.25),
                    fallback_seed=9042+j+i, fast_fallback=True, deadline=end)
                a = nearest_arm_branch(kin, start_arm, a)
                path = [np.r_[a, finger][None]]
                prev = a
                for u in np.linspace(.1, 1., 10):
                    b = continuous_ik(kin, prev, aim+offset+(base-aim)*u, rot,
                                      .0005, math.radians(.25), deadline=end)
                    segment = interpolate_joint_path(kin, np.r_[prev,finger], np.r_[b,finger],
                                                     1, angular_step, lift_step)
                    path.append(segment[1:])
                    prev = b
            except (ValueError, StopIteration):
                continue
            path = np.concatenate(path)
            sc, ec = collision.clearance_components(path, name)
            if (sc.min() >= self_min and ec.min() >= environment_min
                    and np.max(np.abs(path[:, 1]-start_arm[1])) <= max_yaw):
                return dict(angle_deg=math.degrees(angle), dz_m=dz, rotation=rot, aim_arm=a, path=path,
                            nominal_min_m=nominal, insertion_min_m=float(ec.min()))
    return None


def turn_waypoints(kin, collision, name, book_poses, start, goal, *, seed, deadline,
                   angular_step, lift_step, self_min, environment_min, clearance_min):
    """Look for a folded intermediate posture between the exit and an IK turn goal."""
    rng = np.random.default_rng(seed)
    spread = np.array([.13, .45, .55, .52, .78, .40, .62])
    # Keep the wall-clock deadline even when a corner needs more samples.
    for trial in range(12):
        if time.monotonic() >= deadline:
            return
        # Screen many two-segment paths together. These samples only reject.
        a = np.broadcast_to(start, (320, 8))
        b = np.broadcast_to(goal, a.shape)
        pivots = a + (b-a) * rng.uniform(.15, .85, (len(a), 1))
        pivots[:, :7] += rng.normal(size=(len(a), 7)) * spread * (1.5 if trial % 2 else 1.)
        pivots[:, :7] = np.clip(pivots[:, :7], kin.lower, kin.upper)
        paths = np.concatenate((np.linspace(a, pivots, 9, axis=1),
                                np.linspace(pivots, b, 9, axis=1)[:, 1:]), axis=1)
        radii = collision.arm_radial_max(paths.reshape(-1, 8))
        keep = np.flatnonzero(radii.reshape(len(a), -1).max(axis=1) <= WORKSPACE_RADIUS_M)
        if not len(keep):
            continue
        actions = paths[keep].reshape(-1, 8)
        gaps = collision.book_obstacle_clearance(actions, name, book_poses(actions))
        keep = keep[gaps.reshape(len(keep), -1).min(axis=1) >= clearance_min]
        if not len(keep):
            continue
        actions = paths[keep].reshape(-1, 8)
        sc, ec = collision.clearance_components(actions, name, book_poses(actions))
        valid = (sc >= self_min) & (ec >= environment_min) & (collision.arm_shelf_clearance(actions) >= clearance_min)
        keep = keep[valid.reshape(len(keep), -1).all(axis=1)]
        length = np.max(abs(a[:, 1:7]-pivots[:, 1:7]), axis=1) + np.max(abs(b[:, 1:7]-pivots[:, 1:7]), axis=1)
        for index in keep[np.argsort(length[keep])]:
            if time.monotonic() >= deadline:
                return
            via = pivots[index]
            first = interpolate_joint_path(kin, start, via, 1, angular_step, lift_step)
            last = interpolate_joint_path(kin, via, goal, 1, angular_step, lift_step)
            if not np.allclose(first[-1], via, atol=1e-8, rtol=0):
                continue
            dense = np.vstack((first, last[1:]))
            if collision.arm_shelf_clearance(dense).min() >= clearance_min:
                yield dense


def center_turn(kin, start, target, metrics, *, angular_step, lift_step, self_min, environment_min,
                clearance_min, deadline, detour=None, waypoints=None):
    """Search simultaneous inward motion and rotation before trying separate RRT segments."""
    start = np.asarray(start, dtype=float)
    pos = kin.pose(start[:7])[:3, 3]
    z0 = PRESENT_HEIGHT_WORLD_M - BASE_HEIGHT_M
    z = float(np.clip(pos[2], z0, z0 + .2))
    side = .04 if pos[1] >= 0. else -.04
    rot = np.asarray(target["presentation_rotation"])
    finger = target["close_finger_position"]

    def valid(report):
        return (report["self_clearance_min_m"] >= self_min
                and report["environment_clearance_min_m"] >= environment_min
                and report["book_obstacle_clearance_min_m"] >= clearance_min
                and report["arm_max_radius_m"] <= WORKSPACE_RADIUS_M)

    def checked_turn(path, attempt, goal, q, planner):
        if (not np.allclose(path[0], start, rtol=0., atol=1e-7)
                or not np.allclose(path[-1], q, rtol=0., atol=1e-7)
                or np.max(np.abs(path[:, -1]-finger)) > 1e-6):
            return None
        score = rank_paths(kin, [path], angular_step, lift_step)[0]
        if not (score["control_step_valid"] and score["joint_limits_valid"]):
            return None
        mid = len(path)//2
        prepare, rotate = path[:mid+1], path[mid:]
        first, last = metrics(prepare), metrics(rotate)
        if not valid(first) or not valid(last):
            return None
        pivot = metrics(path[mid:mid+1])
        delta = goal - pos
        return dict(candidate=goal, prepare_arm=path[mid, :7].copy(), present_arm=q[:7],
                    prepare_base=kin.pose(path[mid, :7])[:3, 3], prepare_metrics=first, rotation_metrics=last,
                    prepare_endpoint_arm_radius_m=pivot["arm_max_radius_m"],
                    prepare_endpoint_book_radius_m=pivot["book_max_radius_m"],
                    path=path, prepare_path=prepare, rotation_path=rotate,
                    attempt=attempt, retract_distance_m=float(delta @ target["opening_normal"]),
                    lift_delta_m=float(delta[2]), lateral_offset_m=float(delta @ target["row_direction"]),
                    prepare_planner="coupled_center_ik", rotation_planner=planner,
                    prepare_endpoint_repair=None, present_endpoint_repair=None,
                    presentation_angle_deg=0., present_rotation=rot.copy())

    detour_goals = []
    # Try both sides of the centerline, keeping the book close to its original height first.
    goals = [(0., side, z), (0., -side, z), (.06, 0., z),
             (0., side, z0), (0., -side, z0), (.08, 0., z0), (0., 0., z0+.08)]
    for j, xyz in enumerate(dict.fromkeys(goals)):
        for i, initial in enumerate((start[:7], np.zeros(7))):
            if time.monotonic() >= deadline:
                break
            goal = np.array(xyz)
            try:
                arm = kin.solve(initial, goal, rot, restarts=3, random_scale=2., max_iterations=100,
                                seed=600+2*j+i, position_tolerance=.008, orientation_tolerance=math.radians(3.),
                                deadline=min(deadline, time.monotonic()+1.5))
            except (ValueError, StopIteration):
                continue
            q = np.append(nearest_arm_branch(kin, start[:7], arm), finger)
            if not np.isfinite(q).all() or not valid(metrics(q[None])):
                continue
            detour_goals.append((2*j+i, goal, q))
            path = interpolate_joint_path(kin, start, q, 2, angular_step, lift_step)
            # Sparse checks can only reject. Acceptance always uses every control frame.
            if not valid(metrics(path[::max(1, len(path)//48)])):
                continue
            result = checked_turn(path, 2*j+i, goal, q, "coupled_center_ik")
            if result is not None:
                return result

    # The arm and book can each clear the shelf at the endpoint but clip
    # a corner during the turn. Try an attached-book route to the same IK
    # goals before falling back to separate prepare and rotate searches.
    if detour is not None:
        for attempt, goal, q in detour_goals[:3]:
            try:
                path = detour(start, q, seed=600+attempt)["actions"]
            except (ValueError, StopIteration):
                continue
            result = checked_turn(path, attempt, goal, q, "coupled_center_rrt")
            if result is not None:
                return result
    if waypoints is not None:
        for attempt, goal, q in detour_goals[:3]:
            for path in waypoints(start, q, seed=600+attempt):
                # The same full-resolution checks apply to every new route.
                result = checked_turn(path, attempt, goal, q, "coupled_center_waypoint")
                if result is not None:
                    return result
    return None
