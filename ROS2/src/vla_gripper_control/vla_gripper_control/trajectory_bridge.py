import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from .trajectory_validation import validate_trajectory


class TrajectoryBridge(Node):
    def __init__(self):
        super().__init__("trajectory_bridge")
        self.declare_parameter("trajectory_action", "/rebotarm/follow_joint_trajectory")
        self.declare_parameter("allowed_joints", ["lift_joint", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint"])
        self.declare_parameter("joint_names", ["lift_joint", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint"])
        self.declare_parameter("lower_limits", [0.0, -6.283185307179586, -2.0943951023931953, -1.0471975511965976, -1.5707963267948966, -1.5707963267948966, -6.283185307179586])
        self.declare_parameter("upper_limits", [0.5, 6.283185307179586, 2.0943951023931953, 3.141592653589793, 1.8325957145940461, 1.5707963267948966, 6.283185307179586])
        self.declare_parameter("result_timeout", 60.0)
        self.allowed_joints = list(self.get_parameter("allowed_joints").value)
        joint_names = list(self.get_parameter("joint_names").value)
        lower = list(self.get_parameter("lower_limits").value)
        upper = list(self.get_parameter("upper_limits").value)
        if not len(joint_names) == len(lower) == len(upper):
            raise ValueError("joint_names、lower_limits、upper_limits 长度必须一致")
        self.joint_limits = dict(zip(joint_names, zip(lower, upper)))
        self.result_timeout = float(self.get_parameter("result_timeout").value)
        self.callback_group = ReentrantCallbackGroup()
        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter("trajectory_action").value,
            callback_group=self.callback_group,
        )
        self.status_publisher = self.create_publisher(String, "/vla/trajectory_status", 10)
        self.create_subscription(
            JointTrajectory,
            "/vla/joint_trajectory",
            self.trajectory_callback,
            10,
            callback_group=self.callback_group,
        )
        self.create_service(
            Trigger,
            "/vla/stop",
            self.stop_callback,
            callback_group=self.callback_group,
        )
        self.lock = threading.Lock()
        self.active_goal = None

    def publish_status(self, text):
        self.get_logger().info(text)
        self.status_publisher.publish(String(data=text))

    def trajectory_callback(self, message):
        with self.lock:
            if self.active_goal is not None:
                self.publish_status("轨迹被拒绝：已有活动轨迹，请先调用 /vla/stop")
                return
            self.active_goal = False
        try:
            self.execute_trajectory(message)
        finally:
            with self.lock:
                if self.active_goal is False:
                    self.active_goal = None

    def execute_trajectory(self, message):
        points = [
            (
                list(point.positions),
                point.time_from_start.sec + point.time_from_start.nanosec * 1e-9,
            )
            for point in message.points
        ]
        error = validate_trajectory(message.joint_names, points, self.allowed_joints, self.joint_limits)
        if error:
            self.publish_status(f"轨迹被拒绝: {error}")
            return
        if not self.client.wait_for_server(timeout_sec=5.0):
            self.publish_status("轨迹执行服务器不可用")
            return
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = message
        send_future = self.client.send_goal_async(goal)
        if not self.wait_future(send_future, 5.0):
            self.publish_status("发送轨迹目标超时")
            return
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.publish_status("底层控制器拒绝轨迹")
            return
        with self.lock:
            self.active_goal = goal_handle
        self.publish_status(f"开始执行 {len(message.points)} 点轨迹")
        try:
            result_future = goal_handle.get_result_async()
            if not self.wait_future(result_future, self.result_timeout):
                goal_handle.cancel_goal_async()
                self.publish_status("轨迹执行超时，已请求取消")
                return
            action_result = result_future.result()
            if action_result is None:
                self.publish_status("轨迹执行返回空结果")
                return
            if action_result.status == GoalStatus.STATUS_SUCCEEDED:
                error_code = action_result.result.error_code
                self.publish_status(f"轨迹执行完成，控制器错误码={error_code}")
            else:
                self.publish_status(f"轨迹未成功结束，状态={action_result.status}")
        finally:
            with self.lock:
                if self.active_goal is goal_handle:
                    self.active_goal = None

    @staticmethod
    def wait_future(future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        return future.done()

    def stop_callback(self, _request, response):
        with self.lock:
            goal_handle = self.active_goal
        if goal_handle is None or goal_handle is False:
            response.success = True
            response.message = "当前没有活动轨迹"
            return response
        goal_handle.cancel_goal_async()
        response.success = True
        response.message = "已请求取消活动轨迹"
        self.publish_status(response.message)
        return response


def main():
    rclpy.init()
    node = TrajectoryBridge()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
