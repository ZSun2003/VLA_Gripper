"""Plan an attached book's exit in 3D, in the robot base frame."""
import math
import time

import numpy as np
from IK_controller.fine_books import CLEAR

from IK_controller.episode_geometry import WORKSPACE_RADIUS_M, book_corners
from IK_controller.motion_planning import (
    continuous_ik, interpolate_joint_path, nearest_arm_branch,
    plan_joint_rrt_path, rank_paths, solve_ik_with_global_fallback,
)
from IK_controller.policy.contract import rotation_exp


# A book starts in contact with its supporting shelf. Allow only numerical
# noise there during planning. Once clear, the book cannot go back inside.
SUPPORT_EPS_M = 1e-5
EXIT_MARGIN_M = 0.020
GOAL_MARGIN_M = 0.030


def rear_distances(poses, item, normal, front_coordinate):
    """Signed distance of the rearmost of all eight corners to the shelf lip."""
    poses = np.asarray(poses).reshape(-1, 4, 4)
    local = book_corners(np.eye(4), item)
    projections = np.einsum("nij,jk,i->nk", poses[:, :3, :3], local.T, normal)
    return projections.min(axis=1) + poses[:, :3, 3] @ normal - front_coordinate


def exit_order_valid(rear, already_out):
    outside = np.asarray(rear) >= 0
    return bool(outside.all() if already_out else not np.any(outside[:-1] & ~outside[1:]))


class ExtractionPlanner:
    def __init__(self, kin, collision, item, target, tcp_to_book, front_coordinate, *,
                 angular_step, lift_step, self_min, environment_min, seed):
        self.kin, self.collision, self.item = kin, collision, item
        self.name = item["name"]
        self.normal = np.asarray(target["opening_normal"], dtype=float)
        self.row = np.asarray(target["row_direction"], dtype=float)
        self.relative = np.asarray(tcp_to_book, dtype=float)
        self.front = front_coordinate
        self.angular_step, self.lift_step = angular_step, lift_step
        self.self_min, self.env_min, self.seed = self_min, environment_min, seed
        self.center = np.array([0., 0., item["height"] / 2])
        self.attempts = []

    def poses(self, path):
        # Vectorized FK for the entire path, with the measured rigid grasp transform.
        gripper = self.collision.transforms(path)["gripper"]
        return gripper @ self.kin.tcp_offset @ self.relative

    def correction_safe(self, actual, proposed, reference, following, *, already_out):
        # A correction may cross the lip one frame early. Check the return to
        # the planned path too, including the anchor used at a replan boundary.
        splice = [actual, proposed, reference]
        if following is not None:
            splice.append(following)
        valid, _ = self.check_book(np.stack(splice), already_out=already_out, full=False)
        return valid

    def check_book(self, actions, *, already_out=False, full=True):
        poses = self.poses(actions)
        rear = rear_distances(poses, self.item, self.normal, self.front)
        shelf = self.collision.book_shelf_clearance(actions, self.name, poses)
        neighbor = self.collision.book_neighbor_clearance(actions, self.name, poses)
        outside = rear >= 0
        gap = self.collision.book_arm_clearance(actions, self.name, poses)
        valid = (np.all(gap >= CLEAR) and exit_order_valid(rear, already_out)
                 and np.all(shelf >= np.where(outside, 0., -SUPPORT_EPS_M))
                 and neighbor.min() >= 0.)
        if outside.any():
            arm_shelf = self.collision.arm_shelf_clearance(actions[outside])
            valid = valid and arm_shelf.min() >= 0.
        radii = self.collision.arm_radial_max(actions)
        # At grasp the arm can extend beyond the cylinder. After the arm has
        # retracted into it with the book outside, do not leave it again.
        entered = np.flatnonzero(outside & (radii <= WORKSPACE_RADIUS_M))
        if len(entered):
            valid = valid and radii[entered[0]:].max() <= WORKSPACE_RADIUS_M + 1e-9
        if full:
            valid = valid and rear[-1] >= EXIT_MARGIN_M and radii[-1] <= WORKSPACE_RADIUS_M
        centers = poses[:, :3, 3] + poses[:, :3, :3] @ self.center
        delta = centers[-1] - centers[0]
        return bool(valid), {
            "book_shelf_clearance_min_m": float(shelf.min()),
            "book_neighbor_clearance_min_m": float(neighbor.min()),
            "book_rear_beyond_shelf_front_m": float(rear[-1]),
            "endpoint_arm_max_radius_m": float(radii[-1]),
            "book_delta_base_m": delta.tolist(),
            "lift_m": float(delta[2]), "lateral_m": float(delta @ self.row),
            "workspace_entry_recovery": bool(radii[0] > WORKSPACE_RADIUS_M),
        }

    def validate(self, actions, already_out):
        if len(actions) < 2 or not np.isfinite(actions).all():
            raise ValueError("抽书路径为空或包含无效数值")
        sel = rank_paths(self.kin, [actions], self.angular_step, self.lift_step)[0]
        if not sel["control_step_valid"] or not sel["joint_limits_valid"]:
            raise ValueError("抽书路径超过关节限位或控制步长")
        sc, ec = self.collision.clearance_components(actions, self.name, self.poses(actions))
        if sc.min() < self.self_min or ec.min() < self.env_min:
            raise ValueError(f"机械臂碰撞代理超限 self={sc.min():.5f} environment={ec.min():.5f}")
        valid, metrics = self.check_book(actions, already_out=already_out)
        if not valid:
            raise ValueError(f"书本路径或工作半径不合格 {metrics}")
        sel.update(metrics, self_clearance_min_m=float(sc.min()), environment_clearance_min_m=float(ec.min()))
        return sel

    def between(self, start, end):
        return interpolate_joint_path(self.kin, start, end, 1, self.angular_step, self.lift_step)

    def book_goal(self, initial, lift, lateral, tilt, margin=GOAL_MARGIN_M):
        # Rotate about the book center, not the origin on its bottom face.
        goal = initial.copy()
        goal[:3, :3] = rotation_exp(self.row * math.radians(tilt)) @ initial[:3, :3]
        goal[:3, 3] += (initial[:3, :3] - goal[:3, :3]) @ self.center
        goal[:3, 3] += self.row * lateral + np.array([0., 0., lift])
        rear = rear_distances(goal, self.item, self.normal, self.front)[0]
        goal[:3, 3] += self.normal * max(0., margin - rear)
        return goal

    def waypoint_path(self, start, initial, goal, tilt, finger, deadline, *, corner_yaw_deg=0.):
        # Dense joint interpolation between Cartesian waypoints is checked again
        # at the actual control step. The object is never teleported.
        a = initial[:3, 3] + initial[:3, :3] @ self.center
        b = goal[:3, 3] + goal[:3, :3] @ self.center
        steps = max(20 if corner_yaw_deg else 2, math.ceil(np.linalg.norm(b - a) / .018))
        tcp_from_book = np.linalg.inv(self.relative)
        path = [start[None]]
        q = start
        for u in np.linspace(0., 1., steps+1)[1:]:
            pose = initial.copy()
            pose[:3, :3] = rotation_exp(self.row * math.radians(tilt) * u) @ initial[:3, :3]
            pose[:3, 3] = a + (b-a) * u - pose[:3, :3] @ self.center
            if corner_yaw_deg:
                # Bring the front edge toward the centre while keeping the
                # section still in the shelf inside its original book slot.
                inward = -np.sign(a @ self.row) * self.row
                yaw = math.radians(corner_yaw_deg) * u
                half = self.item["depth"] / 2
                advance = (b-a) @ self.normal * u
                lateral = ((b-a) @ inward * min(1., 3*u)
                           + np.clip(advance-half, -half, half) * math.sin(yaw))
                pose[:3, :3] = rotation_exp(np.cross(self.normal, inward) * yaw) @ pose[:3, :3]
                pose[:3, 3] = (a + advance*self.normal + lateral*inward
                               + [0., 0., (b-a)[2]*u] - pose[:3, :3] @ self.center)
            tcp = pose @ tcp_from_book
            arm = continuous_ik(self.kin, q[:7], tcp[:3, 3], tcp[:3, :3],
                                .001, math.radians(.25), deadline=deadline)
            segment = self.between(q, np.append(arm, finger))
            path.append(segment[1:])
            q = segment[-1]
        return np.concatenate(path)

    def retract_after_exit(self, actions, already_out, deadline):
        """Find a short joint motion into the cylinder after clearing a corner shelf."""
        start = actions[-1]
        if self.collision.arm_radial_max(start) <= WORKSPACE_RADIUS_M:
            return actions
        valid, report = self.check_book(actions, already_out=already_out, full=False)
        if not valid or report["book_rear_beyond_shelf_front_m"] < EXIT_MARGIN_M:
            raise ValueError("尚无可安全侧收的离架位姿")
        sc, ec = self.collision.clearance_components(actions, self.name, self.poses(actions))
        if sc.min() < self.self_min or ec.min() < self.env_min:
            raise ValueError(f"收拢前路径碰撞 self={sc.min():.5f} environment={ec.min():.5f}")

        # The grasp is rigid. Once outside, the book can rotate with the wrist.
        # Use FK to screen short retractions, then validate their full sweeps.
        rng = np.random.default_rng(self.seed)
        scale = np.array([.1, .35, .46, .36, .5, .35, .18])
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            candidates = np.tile(start, (1024, 1))
            candidates[:, :7] = np.clip(start[:7] + rng.normal(size=(1024, 7)) * scale,
                                        self.kin.lower, self.kin.upper)
            radii = self.collision.arm_radial_max(candidates)
            kept = np.flatnonzero(radii <= WORKSPACE_RADIUS_M - .002)
            if not len(kept):
                continue
            poses = self.poses(candidates[kept])
            rear = rear_distances(poses, self.item, self.normal, self.front)
            sc, ec = self.collision.clearance_components(candidates[kept], self.name, self.poses(candidates[kept]))
            kept = kept[(rear >= EXIT_MARGIN_M) & (sc >= self.self_min) & (ec >= self.env_min)]
            cost = np.linalg.norm(candidates[kept] - start, axis=1) + radii[kept]
            for i in kept[np.argsort(cost)[:8]]:
                if time.monotonic() >= deadline:
                    break
                path = self.between(start, candidates[i])
                if not self.check_book(path, already_out=True)[0]:
                    continue
                sc, ec = self.collision.clearance_components(path, self.name, self.poses(path))
                if sc.min() >= self.self_min and ec.min() >= self.env_min:
                    return np.vstack((actions, path[1:]))
        raise ValueError("书已离架，但没有找到携书收拢至工作半径内的无碰路径")

    def plan(self, start, finger, *, previous, executed, already_out, deadline, recovery_seed=None):
        start = np.asarray(start, dtype=float)
        def checked(actions, method):
            sel = self.validate(actions, already_out)
            sel["planner"] = method
            return {"actions": actions, "selection": sel, "full_path_to_goal": True}

        if previous is not None and executed < len(previous)-1:
            # Reconnect from the actual state after a policy correction. With
            # exact IK tracking no extra frame is needed for a zero-length link.
            remaining = previous[executed:]
            if np.allclose(start, remaining[0], rtol=0, atol=1e-8):
                path = np.vstack([start, remaining[1:]])
            else:
                path = np.vstack([self.between(start, remaining[0]), remaining[1:]])
            try:
                return checked(path, "verified_suffix")
            except ValueError as exc:
                self.attempts.append({"method": "verified_suffix", "error": str(exc)})

        initial = self.poses(start[None])[0]
        side = -np.sign(initial[:3, 3] @ self.row) or 1.
        variants = [
            (.035, 0., 0.), (.018, .006 * side, 0.), (.012, 0., 0.),
            (.032, 0., 6.), (.032, 0., -6.), (.055, -.005 * side, 0.),
            (.005, 0., 0.), (.002, 0., 0.),
        ]
        corner = abs(initial[:3, 3] @ self.row) > WORKSPACE_RADIUS_M / 2
        if corner:
            variants.insert(1, (.035, .016 * side, 0.))
        # At low, central grasps a shallow exit can fold the elbow into the
        # column. Try a higher arc only after the smaller lifts have failed.
        if initial[2, 3] < .35:
            variants.append((.100, 0., 0.))
        # Keep a horizontal exit as a fallback for a book with no headroom.
        variants.append((0., 0., 0.))
        waypoints = [(lift, lateral, tilt, 0.) for lift, lateral, tilt in variants]
        if corner:
            waypoints.insert(2, (.018, .016 * side, 0., 4.))
        for lift, lateral, tilt, yaw in waypoints:
            if time.monotonic() >= deadline:
                break
            goal = self.book_goal(initial, lift, lateral, tilt, .035 if yaw else GOAL_MARGIN_M)
            try:
                actions = self.waypoint_path(start, initial, goal, tilt, finger, deadline, corner_yaw_deg=yaw)
                path = self.retract_after_exit(actions, already_out, min(deadline, time.monotonic()+8.))
                result = checked(path, "book_waypoints" if path is actions else "book_waypoints_retract")
                result["selection"].update(tilt_deg=tilt, inward_yaw_deg=yaw)
                return result
            except ValueError as exc:
                self.attempts.append({"lift_m": lift, "lateral_m": lateral, "tilt_deg": tilt,
                                      "inward_yaw_deg": yaw, "error": str(exc)})

        # Search arbitrary joint-space detours and different redundant IK branches.
        # An intermediate edge need not have exited. Only the full path must exit.
        seeds = [(start[:7] if i % 2 == 0 else np.zeros(7), v) for i, v in enumerate(variants)]
        if recovery_seed is not None:
            seeds.insert(0, (recovery_seed, variants[0]))
        for i, (initial_arm, (lift, lateral, tilt)) in enumerate(seeds):
            if time.monotonic() >= deadline:
                break
            goal = self.book_goal(initial, lift, lateral, tilt)
            tcp = goal @ np.linalg.inv(self.relative)
            try:
                arm = solve_ik_with_global_fallback(
                    self.kin, initial_arm, tcp[:3, 3], tcp[:3, :3],
                    seed=self.seed+i, fallback_seed=self.seed+900+i, restarts=6, random_scale=2.,
                    max_iterations=180, position_tolerance=.003, orientation_tolerance=math.radians(.5),
                    fast_fallback=True, deadline=min(deadline, time.monotonic()+5.))
                end = np.append(nearest_arm_branch(self.kin, start[:7], arm), finger)
                if not self.check_book(end[None], already_out=True)[0]:
                    raise ValueError("终点未离架或机械臂未收拢")
                plan = plan_joint_rrt_path(
                    self.kin, self.collision, start, end, target_id=self.name,
                    self_clearance_min=self.self_min, environment_clearance_min=self.env_min,
                    angular_step=self.angular_step, lift_step=self.lift_step, seed=self.seed+i,
                    path_validator=lambda edge: self.check_book(edge, already_out=already_out, full=False)[0],
                    deadline=min(deadline, time.monotonic()+8.), edge_validation_scale=2.)
                return checked(plan["actions"], "book_joint_rrt")
            except ValueError as exc:
                self.attempts.append({"method": "book_joint_rrt", "lift_m": lift, "error": str(exc)})
        raise ValueError(f"三维抽书未找到满足碰撞和工作空间约束的路径 {self.attempts[-2:]}")
