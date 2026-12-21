import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rebotarm_msgs.action import MoveToPose
from rebotarm_msgs.srv import MoveToPoseIK
from vla_gripper_msgs.action import MoveCoordinate


class DriverCoordinate(Node):
    def __init__(self):
        super().__init__("driver_coordinate")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("joint_names", ["lift_joint", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint"])
        self.declare_parameter("arm_namespace", "rebotarm")
        self.declare_parameter("result_timeout", 45.0)
        self.target_frame = self.get_parameter("target_frame").value
        self.joint_names = list(self.get_parameter("joint_names").value)
        self.result_timeout = float(self.get_parameter("result_timeout").value)
        namespace = self.get_parameter("arm_namespace").value.strip("/")
        self.callback_group = ReentrantCallbackGroup()
        self.ik = self.create_client(
            MoveToPoseIK,
            f"/{namespace}/move_to_pose_ik",
            callback_group=self.callback_group,
        )
        self.move = ActionClient(
            self,
            MoveToPose,
            f"/{namespace}/move_to_pose",
            callback_group=self.callback_group,
        )
        self.lock = threading.Lock()
        self.busy = False
        self.cancel_event = threading.Event()
        self.downstream_goal = None
        self.server = ActionServer(
            self,
            MoveCoordinate,
            "/vla/move_coordinate",
            execute_callback=self.execute,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.callback_group,
        )

    def goal_callback(self, _goal):
        with self.lock:
            if self.busy:
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def cancel_callback(self, _goal_handle):
        self.cancel_event.set()
        with self.lock:
            goal = self.downstream_goal
        if goal is not None:
            goal.cancel_goal_async()
        return CancelResponse.ACCEPT

    def execute(self, goal_handle):
        self.cancel_event.clear()
        goal = goal_handle.request
        result = MoveCoordinate.Result()
        result.joint_names = self.joint_names
        try:
            error = self.validate_goal(goal)
            if error:
                result.message = error
                goal_handle.abort()
                return result
            request = MoveToPoseIK.Request()
            request.target_pose = goal.target_pose.pose
            if not self.ik.wait_for_service(timeout_sec=5.0):
                result.message = "官方 MoveToPoseIK 服务不可用"
                goal_handle.abort()
                return result
            future = self.ik.call_async(request)
            if not self.wait_future(future, 10.0):
                result.message = "IK 求解超时或被取消"
                if self.cancel_event.is_set():
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                return result
            response = future.result()
            if response is None or not response.success:
                result.message = response.message if response is not None else "IK 服务返回空结果"
                goal_handle.abort()
                return result
            if len(response.q_solution) != len(self.joint_names) or not all(
                math.isfinite(value) for value in response.q_solution
            ):
                result.message = "IK 返回的关节数量或数值无效"
                goal_handle.abort()
                return result
            result.joint_positions = list(response.q_solution)
            if not goal.execute:
                result.success = True
                result.message = "IK 检查成功，未执行运动"
                goal_handle.succeed()
                return result
            move_goal = MoveToPose.Goal()
            move_goal.target_pose = goal.target_pose.pose
            move_goal.duration = goal.duration
            if not self.move.wait_for_server(timeout_sec=5.0):
                result.message = "官方 MoveToPose action 不可用"
                goal_handle.abort()
                return result
            send_future = self.move.send_goal_async(
                move_goal,
                feedback_callback=lambda feedback: self.forward_feedback(goal_handle, feedback.feedback),
            )
            if not self.wait_future(send_future, 5.0):
                result.message = "发送官方坐标目标超时或被取消"
                goal_handle.canceled() if self.cancel_event.is_set() else goal_handle.abort()
                return result
            downstream = send_future.result()
            if downstream is None or not downstream.accepted:
                result.message = "官方控制器拒绝坐标目标"
                goal_handle.abort()
                return result
            with self.lock:
                self.downstream_goal = downstream
            if self.cancel_event.is_set():
                downstream.cancel_goal_async()
            result_future = downstream.get_result_async()
            if not self.wait_future(result_future, self.result_timeout + goal.duration):
                downstream.cancel_goal_async()
                result.message = "坐标运动超时或被取消"
                goal_handle.canceled()
                return result
            action_result = result_future.result()
            if action_result is None:
                result.message = "官方坐标运动返回空结果"
                goal_handle.abort()
                return result
            if self.cancel_event.is_set() or action_result.status == GoalStatus.STATUS_CANCELED:
                result.message = "坐标运动已取消"
                goal_handle.canceled()
                return result
            result.success = bool(action_result.result.success)
            result.message = action_result.result.message
            if result.success:
                goal_handle.succeed()
            else:
                goal_handle.abort()
            return result
        except Exception as error:
            result.success = False
            result.message = f"坐标控制异常: {error}"
            goal_handle.abort()
            return result
        finally:
            with self.lock:
                self.busy = False
                self.downstream_goal = None

    def validate_goal(self, goal):
        if goal.target_pose.header.frame_id != self.target_frame:
            return f"目标坐标系必须是 {self.target_frame}"
        if goal.duration <= 0.0 or not math.isfinite(goal.duration):
            return "duration 必须为有限正数"
        pose = goal.target_pose.pose
        values = [
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ]
        if not all(math.isfinite(value) for value in values):
            return "目标位姿含非有限值"
        norm = math.sqrt(sum(value * value for value in values[3:]))
        if abs(norm - 1.0) > 1e-3:
            return "目标四元数必须归一化"
        return None

    def forward_feedback(self, goal_handle, feedback):
        message = MoveCoordinate.Feedback()
        message.current_pose.header.frame_id = self.target_frame
        message.current_pose.pose = feedback.current_pose
        message.progress = feedback.progress
        goal_handle.publish_feedback(message)

    def wait_future(self, future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.cancel_event.is_set():
                return False
            time.sleep(0.01)
        return future.done()


def main():
    rclpy.init()
    node = DriverCoordinate()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
