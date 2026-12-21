import math
import threading

import cv2
from cv_bridge import CvBridge
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from tf_transformations import quaternion_matrix
from vla_gripper_msgs.msg import RGBDTarget
from vla_gripper_msgs.srv import MeasureTarget

from .rgbd_geometry import CameraIntrinsics, measure_book, project
from .scene_catalog import SceneCatalog, TCP_INSERTION_DEPTH_M


COLOR_RGB = {
    "red": (1.0, 0.0, 0.0),
    "orange": (1.0, 0.5, 0.0),
    "yellow": (1.0, 1.0, 0.0),
    "green": (0.0, 0.65, 0.0),
    "cyan": (0.0, 1.0, 1.0),
    "blue": (0.0, 0.0, 1.0),
    "purple": (0.5, 0.0, 0.5),
    "white": (1.0, 1.0, 1.0),
}
SHELF_BOTTOM = {"space_350_lower": 1.10, "space_350_middle": 1.48, "space_350_upper": 1.86}


class RGBDTargetNode(Node):
    def __init__(self):
        super().__init__("rgbd_target")
        self.declare_parameter("scene_manifest", "")
        self.declare_parameter("scene_frame", "base_link")
        self.declare_parameter("rgb_topic", "/camera/rgb/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/rgb/camera_info")
        self.declare_parameter("pregrasp_distance", 0.12)
        self.declare_parameter("roi_padding_px", 12.0)
        self.declare_parameter("depth_tolerance", 0.08)
        self.declare_parameter("dimension_tolerance", 0.08)
        self.declare_parameter("max_plane_rms", 0.02)
        manifest = self.get_parameter("scene_manifest").value
        if not manifest:
            raise ValueError("RGBD 目标测量需要 scene_manifest")
        self.scene_frame = self.get_parameter("scene_frame").value
        self.catalog = SceneCatalog(manifest, self.scene_frame, self.get_parameter("pregrasp_distance").value)
        self.padding = float(self.get_parameter("roi_padding_px").value)
        self.depth_tolerance = float(self.get_parameter("depth_tolerance").value)
        self.dimension_tolerance = float(self.get_parameter("dimension_tolerance").value)
        self.max_plane_rms = float(self.get_parameter("max_plane_rms").value)
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.lock = threading.Lock()
        self.latest = None
        self.publisher = self.create_publisher(RGBDTarget, "/vla/rgbd_target", 10)
        self.create_subscription(String, "/vla/measure_target", self.request_callback, 10)
        self.create_service(MeasureTarget, "/vla/measure_target_service", self.service_callback)
        rgb = message_filters.Subscriber(self, Image, self.get_parameter("rgb_topic").value)
        depth = message_filters.Subscriber(self, Image, self.get_parameter("depth_topic").value)
        info = message_filters.Subscriber(self, CameraInfo, self.get_parameter("camera_info_topic").value)
        self.synchronizer = message_filters.ApproximateTimeSynchronizer([rgb, depth, info], 10, 0.05)
        self.synchronizer.registerCallback(self.frame_callback)

    def frame_callback(self, rgb, depth, info):
        try:
            color = self.bridge.imgmsg_to_cv2(rgb, desired_encoding="rgb8")
            values = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
            if depth.encoding == "16UC1":
                values = values.astype(np.float32) * 0.001
            else:
                values = values.astype(np.float32)
            values = np.squeeze(values)
            if values.shape != color.shape[:2]:
                raise ValueError("RGB 与深度图尺寸不同；请先发布对齐后的深度图")
            intrinsics = CameraIntrinsics(info.k[0], info.k[4], info.k[2], info.k[5])
            if min(intrinsics.fx, intrinsics.fy) <= 0.0:
                raise ValueError("相机内参无效")
            with self.lock:
                self.latest = (color, values, intrinsics, depth.header.frame_id, rgb.header.stamp)
        except Exception as error:
            self.get_logger().error(f"RGBD 帧转换失败: {error}")

    def request_callback(self, message):
        result = self.measure(message.data)
        self.publisher.publish(result)

    def service_callback(self, request, response):
        result = self.measure(request.target_id)
        response.success = result.valid
        response.message = result.detail
        response.target = result
        return response

    def measure(self, target_id):
        result = RGBDTarget()
        result.target_id = target_id
        try:
            with self.lock:
                if self.latest is None:
                    raise ValueError("尚未收到同步 RGBD 帧")
                color, depth, intrinsics, camera_frame, stamp = self.latest
            item = self.catalog.objects.get(target_id)
            if item is None or item["kind"] != "book" or not item.get("graspable", True):
                raise ValueError(f"目标不是可控范围内的书: {target_id}")
            transform = self.tf_buffer.lookup_transform(self.scene_frame, camera_frame, rclpy.time.Time())
            matrix = quaternion_matrix([
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ])
            matrix[:3, 3] = [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ]
            points = self.scene_points(item)
            camera_points = {key: self.transform_point(matrix, value) for key, value in points.items()}
            masks, mask_detail = self.make_masks(color, depth, intrinsics, camera_points, item)
            vertical = matrix[:3, :3] @ np.array([0.0, 0.0, 1.0])
            measured = measure_book(depth, intrinsics, masks["spine"], masks["back"], masks["front"], vertical)
            if abs(measured["length"] - item["depth"]) > self.dimension_tolerance:
                raise ValueError(f"测量长度 {measured['length']:.3f} m 与目标书长不一致")
            if abs(measured["height"] - item["height"]) > self.dimension_tolerance:
                raise ValueError(f"测量高度 {measured['height']:.3f} m 与目标书高不一致")
            if measured["plane_rms"] > self.max_plane_rms:
                raise ValueError(f"平面拟合误差过大: {measured['plane_rms']:.4f} m")
            inverse = np.linalg.inv(matrix)
            center = self.transform_point(inverse, measured["position"])
            spine = self.transform_point(inverse, measured["spine_position"])
            prior = self.transform_point(inverse, camera_points["center"])
            if np.linalg.norm(center - prior) > 0.20:
                raise ValueError("测量目标偏离先验 ROI 超过 0.20 m，可能存在错误目标关联")
            pregrasp, grasp = self.catalog.poses_for_center(
                center, measured["length"] / 2.0 - TCP_INSERTION_DEPTH_M, target_id=target_id,
            )
            result.target_pose = self.pose_message(grasp, stamp)
            center_pose = dict(grasp)
            center_pose["frame_id"] = self.scene_frame
            center_pose["position"] = dict(zip(("x", "y", "z"), center))
            result.center_pose = self.pose_message(center_pose, stamp)
            result.pregrasp_pose = self.pose_message(pregrasp, stamp)
            spine_pose = dict(grasp)
            spine_pose["frame_id"] = self.scene_frame
            spine_pose["position"] = dict(zip(("x", "y", "z"), spine))
            result.spine_pose = self.pose_message(spine_pose, stamp)
            result.length = measured["length"]
            result.height = measured["height"]
            result.setback = measured["setback"]
            result.plane_rms = measured["plane_rms"]
            result.spine_points = measured["spine_points"]
            result.back_points = measured["back_points"]
            result.front_points = measured["front_points"]
            result.valid = True
            result.detail = f"RGBD 测量成功；{mask_detail}"
            result.header.stamp = stamp
            result.header.frame_id = self.scene_frame
        except Exception as error:
            result.valid = False
            result.detail = str(error)
            self.get_logger().warn(f"目标 {target_id} RGBD 测量失败: {error}")
        return result

    def scene_points(self, item):
        yaw = float(item["yaw"])
        normal = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        tangent = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        bottom = np.asarray(item["position"], dtype=float)
        center = bottom + np.array([0.0, 0.0, 0.5 * item["height"]])
        spine = center + normal * (0.5 * item["depth"])
        back = center - normal * (0.5 * item["depth"])
        back[2] = bottom[2] + item["height"] + min(0.025, 0.5 * (SHELF_BOTTOM[item["shelf"]] + 0.30 - bottom[2] - item["height"]))
        front = spine.copy()
        front[2] = SHELF_BOTTOM[item["shelf"]] - 0.015
        return {"center": center, "spine": spine, "back": back, "front": front, "normal": normal, "tangent": tangent}

    def make_masks(self, color, depth, intrinsics, points, item):
        masks = {}
        for name in ("spine", "back", "front"):
            uv = project(points[name], intrinsics)
            z = points[name][2]
            if name == "spine":
                half_width = intrinsics.fx * item["width"] * 0.5 / z + self.padding
                half_height = intrinsics.fy * item["height"] * 0.5 / z + self.padding
            else:
                half_width = intrinsics.fx * max(item["width"], 0.04) / z + self.padding
                half_height = self.padding
            try:
                roi = self.roi(depth.shape, uv, half_width, half_height)
            except ValueError as error:
                raise ValueError(
                    f"{name} ROI 无效: uv={uv.tolist()}, depth={z:.4f}, image={depth.shape}"
                ) from error
            near = np.isfinite(depth) & (np.abs(depth - z) <= self.depth_tolerance)
            masks[name] = roi & near
        hsv = cv2.cvtColor(color, cv2.COLOR_RGB2HSV)
        reference = np.uint8([[[value * 255 for value in COLOR_RGB[item["color"]]]]])
        target_hsv = cv2.cvtColor(reference, cv2.COLOR_RGB2HSV)[0, 0]
        if item["color"] == "white":
            color_mask = (hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 80)
        else:
            hue_distance = np.abs(hsv[:, :, 0].astype(float) - float(target_hsv[0]))
            hue_distance = np.minimum(hue_distance, 180.0 - hue_distance)
            color_mask = (hue_distance <= 18.0) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 40)
        colored = masks["spine"] & color_mask
        if np.count_nonzero(colored) >= 30:
            masks["spine"] = colored
            return masks, "书脊使用颜色和深度分割"
        return masks, "颜色点不足，书脊使用 ROI 内深度分割"

    @staticmethod
    def roi(shape, uv, half_width, half_height):
        mask = np.zeros(shape, dtype=bool)
        x0 = max(0, int(math.floor(uv[0] - half_width)))
        x1 = min(shape[1], int(math.ceil(uv[0] + half_width + 1)))
        y0 = max(0, int(math.floor(uv[1] - half_height)))
        y1 = min(shape[0], int(math.ceil(uv[1] + half_height + 1)))
        if x0 >= x1 or y0 >= y1:
            raise ValueError("目标 ROI 不在图像内")
        mask[y0:y1, x0:x1] = True
        return mask

    @staticmethod
    def transform_point(matrix, point):
        return (matrix @ np.append(np.asarray(point, dtype=float), 1.0))[:3]

    def pose_message(self, value, stamp):
        from .task_manager import pose_to_message

        message = pose_to_message(value)
        message.header.stamp = stamp
        return message


def main():
    rclpy.init()
    node = RGBDTargetNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
