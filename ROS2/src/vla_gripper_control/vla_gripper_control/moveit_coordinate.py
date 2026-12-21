import math
import threading
import time

from builtin_interfaces.msg import Duration
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetMotionPlan, GetPositionIK
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from vla_gripper_msgs.action import MoveCoordinate


class MoveItCoordinate(Node):
    def __init__(self):
        super().__init__("moveit_coordinate")
        self.declare_parameter("group_name", "arm")
        self.declare_parameter("joint_names", ["lift_joint", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint"])
        self.declare_parameter("ik_link_name", "gripper_tcp")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter("ready_point", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.declare_parameter("ik_timeout", 3.0)
        self.declare_parameter("planning_time", 5.0)
        self.declare_parameter("result_timeout", 45.0)
        self.declare_parameter("velocity_scaling", 0.25)
        self.declare_parameter("acceleration_scaling", 0.25)
        self.group_name = self.get_parameter("group_name").value
        self.joint_names = list(self.get_parameter("joint_names").value)
        self.ik_link_name = self.get_parameter("ik_link_name").value
        self.target_frame = self.get_parameter("target_frame").value
        self.ready_point = [float(value) for value in self.get_parameter("ready_point").value]
        self.ik_timeout = float(self.get_parameter("ik_timeout").value)
        self.planning_time = float(self.get_parameter("planning_time").value)
        self.result_timeout = float(self.get_parameter("result_timeout").value)
        self.velocity_scaling = float(self.get_parameter("velocity_scaling").value)
        self.acceleration_scaling = float(self.get_parameter("acceleration_scaling").value)
        if len(self.ready_point) != len(self.joint_names):
            raise ValueError("ready_point 与 joint_names 长度不一致")
        self.latest_joints = {}
        self.joint_lock = threading.Lock()
        self.callback_group = ReentrantCallbackGroup()
        self.create_subscription(
            JointState,
            self.get_parameter("joint_state_topic").value,
            self.joint_state_callback,
            qos_profile_sensor_data,
            callback_group=self.callback_group,
        )
        self.ik = self.create_client(GetPositionIK, "/compute_ik", callback_group=self.callback_group)
        self.planner = self.create_client(GetMotionPlan, "/plan_kinematic_path", callback_group=self.callback_group)
        self.execute_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory",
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

    def joint_state_callback(self, message):
        with self.joint_lock:
            for name, position in zip(message.name, message.position):
                self.latest_joints[name] = float(position)

    def current_joints(self, allow_ready_fallback=False):
        deadline = time.monotonic() + 3.0
        while rclpy.ok() and time.monotonic() < deadline and not self.cancel_event.is_set():
            with self.joint_lock:
                if all(name in self.latest_joints for name in self.joint_names):
                    return [self.latest_joints[name] for name in self.joint_names]
            time.sleep(0.02)
        return list(self.ready_point) if allow_ready_fallback else None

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
            current = self.current_joints(allow_ready_fallback=not goal.execute)
            if current is None:
                result.message = "执行前未收到完整关节状态"
                goal_handle.abort()
                return result
            solution = self.compute_ik(goal.target_pose, current)
            if solution is None and any(abs(a - b) > 1e-9 for a, b in zip(current, self.ready_point)):
                solution = self.compute_ik(goal.target_pose, self.ready_point)
            if solution is None:
                result.message = "IK 求解失败或被取消"
                if self.cancel_event.is_set():
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                return result
            result.joint_positions = solution
            if not goal.execute:
                result.success = True
                result.message = "MoveIt IK 检查成功，未执行运动"
                goal_handle.succeed()
                return result
            trajectory = self.plan(current, solution)
            if trajectory is None:
                result.message = "MoveIt 轨迹规划失败或被取消"
                if self.cancel_event.is_set():
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                return result
            if not self.execute_client.wait_for_server(timeout_sec=5.0):
                result.message = "MoveIt ExecuteTrajectory action 不可用"
                goal_handle.abort()
                return result
            started = time.monotonic()
            send_future = self.execute_client.send_goal_async(ExecuteTrajectory.Goal(trajectory=trajectory))
            if not self.wait_future(send_future, 5.0):
                result.message = "发送 MoveIt 轨迹超时或被取消"
                goal_handle.canceled() if self.cancel_event.is_set() else goal_handle.abort()
                return result
            downstream = send_future.result()
            if downstream is None or not downstream.accepted:
                result.message = "MoveIt 拒绝轨迹"
                goal_handle.abort()
                return result
            with self.lock:
                self.downstream_goal = downstream
            if self.cancel_event.is_set():
                downstream.cancel_goal_async()
            result_future = downstream.get_result_async()
            while rclpy.ok() and not result_future.done():
                if self.cancel_event.is_set() or time.monotonic() - started > self.result_timeout:
                    downstream.cancel_goal_async()
                    break
                feedback = MoveCoordinate.Feedback()
                feedback.progress = min(1.0, (time.monotonic() - started) / goal.duration)
                goal_handle.publish_feedback(feedback)
                time.sleep(0.05)
            if not result_future.done():
                result.message = "轨迹执行超时或被取消"
                goal_handle.canceled()
                return result
            action_result = result_future.result()
            if action_result is None:
                result.message = "MoveIt 返回空结果"
                goal_handle.abort()
                return result
            if self.cancel_event.is_set() or action_result.status == GoalStatus.STATUS_CANCELED:
                result.message = "坐标运动已取消"
                goal_handle.canceled()
                return result
            moveit_result = action_result.result
            result.success = moveit_result.error_code.val == MoveItErrorCodes.SUCCESS
            result.message = moveit_result.error_code.message or (
                "MoveIt 坐标运动完成" if result.success else f"MoveIt 错误码 {moveit_result.error_code.val}"
            )
            if result.success:
                goal_handle.succeed()
            else:
                goal_handle.abort()
            return result
        except Exception as error:
            result.success = False
            result.message = f"MoveIt 坐标控制异常: {error}"
            goal_handle.abort()
            return result
        finally:
            with self.lock:
                self.busy = False
                self.downstream_goal = None

    def compute_ik(self, target_pose, seed):
        if not self.ik.wait_for_service(timeout_sec=5.0):
            return None
        request = GetPositionIK.Request()
        request.ik_request.group_name = self.group_name
        request.ik_request.robot_state = RobotState(
            is_diff=False,
            joint_state=JointState(name=self.joint_names, position=seed),
        )
        request.ik_request.avoid_collisions = True
        request.ik_request.ik_link_name = self.ik_link_name
        request.ik_request.pose_stamped = target_pose
        request.ik_request.timeout = self.duration(self.ik_timeout)
        future = self.ik.call_async(request)
        if not self.wait_future(future, self.ik_timeout + 3.0):
            return None
        response = future.result()
        if response is None or response.error_code.val != MoveItErrorCodes.SUCCESS:
            if response is not None:
                self.get_logger().warn(
                    f"IK 错误码={response.error_code.val}: {response.error_code.message}"
                )
            return None
        joint_map = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
        if not all(name in joint_map and math.isfinite(joint_map[name]) for name in self.joint_names):
            return None
        return [float(joint_map[name]) for name in self.joint_names]

    def plan(self, current, target):
        if not self.planner.wait_for_service(timeout_sec=5.0):
            return None
        request = GetMotionPlan.Request()
        motion = request.motion_plan_request
        motion.group_name = self.group_name
        motion.pipeline_id = "ompl"
        motion.planner_id = "RRTConnect"
        motion.allowed_planning_time = self.planning_time
        motion.num_planning_attempts = 3
        motion.max_velocity_scaling_factor = self.velocity_scaling
        motion.max_acceleration_scaling_factor = self.acceleration_scaling
        motion.start_state = RobotState(
            is_diff=True,
            joint_state=JointState(name=self.joint_names, position=current),
        )
        motion.goal_constraints = [
            Constraints(
                joint_constraints=[
                    JointConstraint(
                        joint_name=name,
                        position=value,
                        tolerance_above=0.01,
                        tolerance_below=0.01,
                        weight=1.0,
                    )
                    for name, value in zip(self.joint_names, target)
                ]
            )
        ]
        future = self.planner.call_async(request)
        if not self.wait_future(future, self.planning_time + 5.0):
            return None
        response = future.result()
        if response is None or response.motion_plan_response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        return response.motion_plan_response.trajectory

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
        if abs(math.sqrt(sum(value * value for value in values[3:])) - 1.0) > 1e-3:
            return "目标四元数必须归一化"
        if not 0.0 < self.velocity_scaling <= 1.0 or not 0.0 < self.acceleration_scaling <= 1.0:
            return "速度和加速度缩放必须在 (0, 1] 内"
        return None

    @staticmethod
    def duration(seconds):
        return Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))

    def wait_future(self, future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            if self.cancel_event.is_set():
                return False
            time.sleep(0.01)
        return future.done()


def main():
    rclpy.init()
    node = MoveItCoordinate()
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
