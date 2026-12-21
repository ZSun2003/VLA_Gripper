import json
import math
from pathlib import Path


def quaternion_from_rotation(rotation):
    trace = rotation[0][0] + rotation[1][1] + rotation[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return (
            (rotation[2][1] - rotation[1][2]) / scale,
            (rotation[0][2] - rotation[2][0]) / scale,
            (rotation[1][0] - rotation[0][1]) / scale,
            0.25 * scale,
        )
    index = max(range(3), key=lambda axis: rotation[axis][axis])
    if index == 0:
        scale = math.sqrt(1.0 + rotation[0][0] - rotation[1][1] - rotation[2][2]) * 2.0
        return (
            0.25 * scale,
            (rotation[0][1] + rotation[1][0]) / scale,
            (rotation[0][2] + rotation[2][0]) / scale,
            (rotation[2][1] - rotation[1][2]) / scale,
        )
    if index == 1:
        scale = math.sqrt(1.0 + rotation[1][1] - rotation[0][0] - rotation[2][2]) * 2.0
        return (
            (rotation[0][1] + rotation[1][0]) / scale,
            0.25 * scale,
            (rotation[1][2] + rotation[2][1]) / scale,
            (rotation[0][2] - rotation[2][0]) / scale,
        )
    scale = math.sqrt(1.0 + rotation[2][2] - rotation[0][0] - rotation[1][1]) * 2.0
    return (
        (rotation[0][2] + rotation[2][0]) / scale,
        (rotation[1][2] + rotation[2][1]) / scale,
        0.25 * scale,
        (rotation[1][0] - rotation[0][1]) / scale,
    )


TCP_INSERTION_DEPTH_M = 0.036
BASE_HEIGHT_M = 1.03


class SceneCatalog:
    def __init__(self, manifest_path, frame_id="base_link", pregrasp_distance=0.12):
        self.manifest_path = Path(manifest_path)
        self.frame_id = frame_id
        self.pregrasp_distance = float(pregrasp_distance)
        if not 0.0 <= self.pregrasp_distance <= 0.5:
            raise ValueError("pregrasp_distance 必须在 0 到 0.5 米之间")
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if data.get("units") != "m":
            raise ValueError("场景清单必须使用米作为单位")
        self.objects = {item["name"]: item for item in data["objects"]}

    def target(self, target_id):
        if target_id not in self.objects:
            raise ValueError(f"场景中不存在目标 {target_id}")
        item = self.objects[target_id]
        if not item.get("graspable", True):
            raise ValueError(f"目标 {target_id} 不在可控抓取范围内")
        center = [float(value) for value in item["position"]]
        center[2] += 0.5 * float(item["height"])
        return self.poses_for_item(item, center, item["depth"] / 2.0 - TCP_INSERTION_DEPTH_M)

    def poses_for_center(self, center, front_offset=0.0, target_id=None):
        if target_id not in self.objects:
            raise ValueError("RGBD 几何重建必须提供有效的 target_id")
        return self.poses_for_item(self.objects[target_id], center, front_offset)

    def poses_for_item(self, item, center, front_offset=0.0):
        center = [float(value) for value in center]
        yaw = float(item["yaw"])
        opening_normal = [math.sin(yaw), -math.cos(yaw), 0.0]
        tangent = [math.cos(yaw), math.sin(yaw), 0.0]
        approach = [-value for value in opening_normal]
        contact = [center[index] + opening_normal[index] * front_offset for index in range(3)]
        contact[2] -= BASE_HEIGHT_M
        pregrasp = [contact[index] - approach[index] * self.pregrasp_distance for index in range(3)]
        up = [
            approach[1] * tangent[2] - approach[2] * tangent[1],
            approach[2] * tangent[0] - approach[0] * tangent[2],
            approach[0] * tangent[1] - approach[1] * tangent[0],
        ]
        rotation = [
            [-up[0], tangent[0], approach[0]],
            [-up[1], tangent[1], approach[1]],
            [-up[2], tangent[2], approach[2]],
        ]
        quaternion = quaternion_from_rotation(rotation)
        return (
            self.pose(pregrasp, quaternion),
            self.pose(contact, quaternion),
        )

    def pose(self, position, quaternion):
        return {
            "frame_id": self.frame_id,
            "position": dict(zip(("x", "y", "z"), position)),
            "orientation": dict(zip(("x", "y", "z", "w"), quaternion)),
        }
