import itertools
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from IK_controller.fine_books import BookGuard, CLEAR, LINKS
from IK_controller.episode_geometry import BASE_HEIGHT_M
from IK_controller.Workspace_Scan import box_clearance, collision_metrics, fit_boxes, forward_kinematics, joint_motion, load_model, parse_origin


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINGER_PAD_THICKNESS_M = 0.017
FINGER_PAD_Y_CENTER_M = FINGER_PAD_THICKNESS_M / 2.0


def yaw_transform(yaw, position):
    transform = np.eye(4)
    transform[:3, :3] = np.array([
        [math.cos(yaw), -math.sin(yaw), 0.0],
        [math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    transform[:3, 3] = position
    return transform


class CollisionModel:
    def __init__(self, manifest_path, bookshelf_path=None, focus_bookshelf=None, pose_provider=None):
        self.pose_provider = pose_provider
        self.joints, self.ordered, bounds, point_sets = load_model()
        self.arm_boxes = fit_boxes(bounds, point_sets)
        self.coarse_arm_boxes = {
            name: [{"center": 0.5 * (lower + upper), "half": 0.5 * (upper - lower)}]
            for name, (lower, upper) in bounds.items()
        }
        self.environment_arm_boxes = {
            name: self.arm_boxes[name]
            for name in self.arm_boxes
        }
        self.arm_names = set(self.arm_boxes)
        self.parent_pairs = {frozenset((joint["parent"], joint["child"])) for joint in self.joints.values()}
        manifest = __import__("json").loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.bookshelf_placements = {placement["name"]: placement for placement in manifest["bookshelf_placements"]}
        self.book_names = {item["name"] for item in manifest["objects"] if item["kind"] == "book"}
        self.book_specs = {item["name"]: item for item in manifest["objects"] if item["kind"] == "book"}
        # Retain obstacles on the adjacent shelves even for focused searches.
        self.book_guard = BookGuard(self.book_specs) if self.book_specs else None
        self.detach_book()
        self.scene_boxes = {}
        self.scene_transforms = {}
        for item in manifest["objects"]:
            if focus_bookshelf is not None and item["bookshelf"] != focus_bookshelf and item["kind"] != "book":
                continue
            height = item["height"]
            if item["kind"] == "book":
                half = np.array([item["width"], item["depth"], height]) / 2.0
            else:
                half = np.array([item["width"], item["width"], height]) / 2.0
            transform = yaw_transform(item["yaw"], item["position"])
            transform[2, 3] -= BASE_HEIGHT_M
            self.scene_transforms[item["name"]] = transform
            self.scene_boxes[item["name"]] = [{"center": np.array([0.0, 0.0, height / 2.0]), "half": half}]
        bookshelf_path = bookshelf_path or PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf.urdf"
        root = ET.parse(bookshelf_path).getroot()
        for placement in manifest["bookshelf_placements"]:
            if focus_bookshelf is not None and placement["name"] != focus_bookshelf:
                continue
            placement_transform = yaw_transform(placement["yaw"], placement["position"])
            placement_transform[2, 3] -= BASE_HEIGHT_M
            for index, collision in enumerate(root.findall("link/collision")):
                box = collision.find("geometry/box")
                if box is None:
                    continue
                name = f"{placement['name']}_structure_{index}"
                self.scene_transforms[name] = placement_transform @ parse_origin(collision.find("origin"))
                self.scene_boxes[name] = [{
                    "center": np.zeros(3),
                    "half": np.fromstring(box.get("size"), sep=" ") / 2.0,
                }]
        ignored_pairs = self.parent_pairs
        self.self_pairs = [
            pair
            for pair in itertools.combinations(sorted(self.arm_names), 2)
            if frozenset(pair) not in ignored_pairs
        ]
        self.cross_pairs = {}

    def transforms(self, action):
        if self.pose_provider is not None:
            self.scene_transforms.update(self.pose_provider())
        actions = np.atleast_2d(np.asarray(action, dtype=float))
        full = np.concatenate((actions, actions[:, -1:]), axis=1)
        transforms = forward_kinematics(full, self.ordered)
        for joint_name in ("finger_left_joint", "finger_right_joint"):
            joint = self.joints[joint_name]
            transforms[joint["child"]] = (
                transforms[joint["parent"]]
                @ joint["origin"]
                @ joint_motion(joint, actions[:, -1])
            )
        transforms = {name: value for name, value in transforms.items() if name in self.arm_names}
        transforms.update({
            name: np.broadcast_to(value, (len(actions), 4, 4))
            for name, value in self.scene_transforms.items()
        })
        return transforms

    def attach_book(self, name, relative):
        if name not in self.book_names:
            raise ValueError("Unknown book " + name)
        self.attached_name = name
        self.relative = np.asarray(relative, dtype=float).copy()

    def detach_book(self):
        self.attached_name = self.relative = None

    def _book_gaps(self, transforms, target_id=None, target_poses=None, measured=False):
        count = len(transforms["gripper"])
        if self.book_guard is None:
            return np.tile([np.inf, -1, -1], (count, 1))
        if target_poses is not None:
            target_poses = np.broadcast_to(target_poses, (count, 4, 4))
        elif not measured and self.attached_name is not None:
            target_id = self.attached_name
            target_poses = transforms["gripper"] @ self.relative
        return self.book_guard.check(transforms, self.scene_transforms, target_id, target_poses, cutoff=.05)

    def book_arm_clearance(self, action, target_id=None, target_poses=None, *, measured=False):
        gaps = self._book_gaps(self.transforms(action), target_id, target_poses, measured)
        return float(gaps[0, 0]) if np.asarray(action).ndim == 1 else gaps[:, 0]

    def require_book_clearance(self, action, *, measured=False):
        gaps = self._book_gaps(self.transforms(action), measured=measured)
        gap, link, book = gaps[np.argmin(gaps[:, 0])]
        if not np.isfinite(gap) and self.book_guard is not None:
            raise RuntimeError("书本碰撞检测数据无效")
        if gap < CLEAR:
            raise RuntimeError(f"书本与臂身距离不足 {self.book_guard.names[int(book)]} "
                               f"{LINKS[int(link)]} {gap*1000:.3f} mm")

    def _environment_pairs(self, target_id):
        if target_id not in self.cross_pairs:
            self.cross_pairs[target_id] = [
                (link, item)
                for link in sorted(self.arm_names)
                for item in self.scene_boxes
                if item not in self.book_names or
                (link in ("finger_left", "finger_right") and item != target_id)
            ]
        return self.cross_pairs[target_id]

    def clearance_components(self, action, target_id=None, target_poses=None):
        single = np.asarray(action).ndim == 1
        transforms = self.transforms(action)
        self_minimum = collision_metrics(transforms, self.arm_boxes, self.self_pairs)
        cross_minimum = collision_metrics(
            transforms, self.environment_arm_boxes | self.scene_boxes, self._environment_pairs(target_id)
        )
        gaps = self._book_gaps(transforms, target_id, target_poses)[:, 0]
        # Legacy visual tolerances for other collision pairs never excuse a book collision.
        cross_minimum = np.minimum(cross_minimum, np.where(gaps >= CLEAR, gaps, -np.inf))
        if single:
            return float(self_minimum[0]), float(cross_minimum[0])
        return self_minimum, cross_minimum

    def clearance(self, action, target_id=None):
        return min(self.clearance_components(action, target_id))

    def book_shelf_clearance(self, action, target_id, target_poses=None):
        single = np.asarray(action).ndim == 1
        transforms = self.transforms(action)
        if target_poses is not None:
            poses = np.asarray(target_poses, dtype=float).reshape((-1, 4, 4))
            transforms[target_id] = poses
        structures = [name for name in self.scene_boxes if "_structure_" in name]
        pairs = [(target_id, name) for name in structures]
        clearance = collision_metrics(transforms, self.scene_boxes, pairs)
        return float(clearance[0]) if single else clearance

    def book_neighbor_clearance(self, action, target_id, target_poses=None):
        single = np.asarray(action).ndim == 1
        transforms = self.transforms(action)
        if target_poses is not None:
            poses = np.asarray(target_poses, dtype=float).reshape((-1, 4, 4))
            transforms[target_id] = poses
        pairs = [(target_id, name) for name in sorted(self.book_names - {target_id})]
        clearance = collision_metrics(transforms, self.scene_boxes, pairs)
        return float(clearance[0]) if single else clearance

    def book_obstacle_clearance(self, action, target_id, target_poses=None):
        shelf = self.book_shelf_clearance(action, target_id, target_poses)
        neighbor = self.book_neighbor_clearance(action, target_id, target_poses)
        return np.minimum(shelf, neighbor)

    def arm_shelf_clearance(self, action):
        single = np.asarray(action).ndim == 1
        transforms = self.transforms(action)
        structures = [name for name in self.scene_boxes if "_structure_" in name]
        pairs = [(arm, name) for arm in sorted(self.arm_names) for name in structures]
        clearance = collision_metrics(transforms, self.environment_arm_boxes | self.scene_boxes, pairs)
        return float(clearance[0]) if single else clearance

    def arm_radial_max(self, action, include_fixed_base=False):
        single = np.asarray(action).ndim == 1
        transforms = self.transforms(action)
        count = len(np.atleast_2d(action))
        maximum = np.zeros(count)
        for name in self.arm_names:
            if name == "base" and not include_fixed_base:
                continue
            box = self.coarse_arm_boxes[name][0]
            center = box["center"]
            half = box["half"]
            corners = np.array([
                center + np.array([x * half[0], y * half[1], z * half[2]])
                for x in (-1.0, 1.0)
                for y in (-1.0, 1.0)
                for z in (-1.0, 1.0)
            ])
            points = np.einsum("nij,kj->nki", transforms[name][:, :3, :3], corners)
            points += transforms[name][:, None, :3, 3]
            radii = np.linalg.norm(points[:, :, :2], axis=2)
            maximum = np.maximum(maximum, radii.max(axis=1))
        return float(maximum[0]) if single else maximum

    def worst_pairs(self, action, target_id=None, limit=8):
        transforms = self.transforms(action)
        boxes = self.environment_arm_boxes | self.scene_boxes
        results = []
        pairs = self.self_pairs + self._environment_pairs(target_id)
        gap, link, book = self._book_gaps(transforms, target_id)[0]
        if link >= 0:
            results.append((float(gap), LINKS[int(link)], self.book_guard.names[int(book)]))
        for name0, name1 in pairs:
            for box0 in boxes[name0]:
                for box1 in boxes[name1]:
                    value = float(box_clearance(transforms[name0], transforms[name1], box0, box1)[0])
                    results.append((value, name0, name1))
        return sorted(results)[:limit]

    def path_components(self, start, goal, target_id, samples=15):
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        actions = start + np.linspace(0.0, 1.0, samples)[:, None] * (goal - start)
        self_clearance, environment_clearance = self.clearance_components(actions, target_id)
        return float(self_clearance.min()), float(environment_clearance.min())

    def path_clearance(self, start, goal, target_id, samples=15):
        return min(self.path_components(start, goal, target_id, samples))
