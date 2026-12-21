import json
import math
import threading
import time
import uuid

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vla_gripper_msgs.action import ExecuteTask, MoveCoordinate
from vla_gripper_msgs.msg import TaskCommand, TaskStatus
from vla_gripper_msgs.srv import ExecuteCommand, MeasureTarget

from .scene_catalog import SceneCatalog
from .task_state import TaskState


def pose_to_message(value):
    message = PoseStamped()
    message.header.frame_id = value["frame_id"]
    for key, coordinate in value["position"].items():
        setattr(message.pose.position, key, coordinate)
    for key, coordinate in value["orientation"].items():
        setattr(message.pose.orientation, key, coordinate)
    return message


def valid_pose(message):
    position = message.pose.position
    orientation = message.pose.orientation
    values = [position.x, position.y, position.z, orientation.x, orientation.y, orientation.z, orientation.w]
    return (
        bool(message.header.frame_id)
        and all(math.isfinite(value) for value in values)
        and abs(math.sqrt(sum(value * value for value in values[3:])) - 1.0) <= 1e-3
    )


class TaskManager(Node):
    def __init__(self):
        super().__init__("task_manager")
        self.declare_parameter("scene_manifest", "")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("pregrasp_distance", 0.12)
        self.declare_parameter("coordinate_action", "/vla/move_coordinate")
        self.declare_parameter("move_duration", 4.0)
        self.declare_parameter("action_timeout", 45.0)
        self.declare_parameter("task_timeout", 7200.0)
        self.declare_parameter("task_action", "/vla/execute_task")
        self.declare_parameter("use_rgbd_targets", False)
        self.use_rgbd_targets = bool(self.get_parameter("use_rgbd_targets").value)
        manifest = self.get_parameter("scene_manifest").value
        self.catalog = None
        if manifest:
            self.catalog = SceneCatalog(
                manifest,
                self.get_parameter("target_frame").value,
                self.get_parameter("pregrasp_distance").value,
            )
        self.move_duration = float(self.get_parameter("move_duration").value)
        self.action_timeout = float(self.get_parameter("action_timeout").value)
        self.task_timeout = float(self.get_parameter("task_timeout").value)
        if self.move_duration <= 0.0 or self.action_timeout <= 0.0 or self.task_timeout <= 0.0:
            raise ValueError("运动时长和 action_timeout 必须大于零")
        self.state = TaskState()
        self.lock = threading.Lock()
        self.active_goal = None
        self.active_grasp_pose = None
        self.callback_group = ReentrantCallbackGroup()
        status_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.status_publisher = self.create_publisher(TaskStatus, "/vla/status", status_qos)
        self.confirmed_publisher = self.create_publisher(TaskCommand, "/vla/confirmed_target", 10)
        self.create_subscription(TaskCommand, "/vla/command", self.command_callback, 10)
        self.create_subscription(String, "/vla/command_json", self.json_callback, 10)
        self.create_service(
            ExecuteCommand,
            "/vla/execute_command",
            self.execute_callback,
            callback_group=self.callback_group,
        )
        self.coordinate = ActionClient(
            self,
            MoveCoordinate,
            self.get_parameter("coordinate_action").value,
            callback_group=self.callback_group,
        )
        self.task = ActionClient(
            self, ExecuteTask, self.get_parameter("task_action").value,
            callback_group=self.callback_group,
        )
        self.stop = self.create_client(Trigger, "/vla/stop", callback_group=self.callback_group)
        self.measure_target = self.create_client(
            MeasureTarget,
            "/vla/measure_target_service",
            callback_group=self.callback_group,
        )
        self.publish_status()

    def status_message(self):
        message = TaskStatus(**self.state.snapshot())
        message.book_center_world.x, message.book_center_world.y, message.book_center_world.z = self.state.book_center_world
        return message

    def publish_status(self):
        self.status_publisher.publish(self.status_message())

    def json_callback(self, message):
        try:
            data = json.loads(message.data)
            command = TaskCommand()
            command.command_id = str(data.get("command_id", ""))
            command.op = str(data.get("op", ""))
            command.target_id = str(data.get("target_id", ""))
            command.candidate_ids = [str(value) for value in data.get("candidate_ids", [])]
            command.requires_confirmation = bool(data.get("requires_confirmation", False))
            command.reason = str(data.get("reason", ""))
            command.adjustment = str(data.get("adjustment", ""))
            command.record_video = bool(data.get("record_video", True))
            command.output_directory = str(data.get("output_directory", ""))
            command.policy_profile = str(data.get("policy_profile", ""))
            if "target_pose" in data:
                command.target_pose = pose_to_message(data["target_pose"])
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            self.get_logger().error(f"JSON 指令无效: {error}")
            return
        self.handle_command(command)

    def command_callback(self, command):
        self.handle_command(command)

    def execute_callback(self, request, response):
        accepted, message = self.handle_command(request.command)
        response.accepted = accepted
        response.message = message
        with self.lock:
            response.status = self.status_message()
        return response

    def handle_command(self, command):
        if not command.command_id:
            command.command_id = uuid.uuid4().hex
        operation = command.op
        if operation == "execute_task":
            if not command.target_id:
                return False, "缺少 target_id"
            with self.lock:
                generation = self.state.select_task(command.command_id, command.target_id, command.policy_profile)
                previous_goal = self.active_goal
                self.active_grasp_pose = None
            if previous_goal is not None:
                previous_goal.cancel_goal_async()
            self.publish_status()
            threading.Thread(
                target=self.run_full_task,
                args=(generation, command.record_video, command.output_directory, command.policy_profile),
                daemon=True,
            ).start()
            return True, "已接受全流程任务，模型控制器正在启动"
        if operation in ("approach", "adjust_target"):
            if not command.target_id:
                return False, "缺少 target_id"
            if not command.requires_confirmation:
                return False, "approach/adjust_target 必须要求确认"
            pregrasp = grasp = None
            if not self.use_rgbd_targets:
                try:
                    pregrasp, grasp = self.resolve_target(command)
                except ValueError as error:
                    return False, str(error)
            with self.lock:
                generation = self.state.select(command.command_id, command.target_id)
                self.active_grasp_pose = grasp
                previous_goal = self.active_goal
                if self.use_rgbd_targets:
                    self.state.detail = "等待本次 RGBD 目标测量"
            if previous_goal is not None:
                previous_goal.cancel_goal_async()
            self.publish_status()
            if self.use_rgbd_targets:
                target = self.measure_and_move
                arguments = (generation, command.target_id)
                message = "已接受目标，等待 RGBD 测量"
            else:
                target = self.move_to_pregrasp
                arguments = (generation, pregrasp)
                message = "已接受目标，正在移动；完成后等待确认"
            threading.Thread(target=target, args=arguments, daemon=True).start()
            return True, message
        if operation == "confirm_grasp":
            with self.lock:
                accepted, message = self.state.confirm(command.command_id, command.target_id)
                grasp = self.active_grasp_pose
            if accepted:
                confirmed = TaskCommand()
                confirmed.command_id = command.command_id
                confirmed.op = "confirm_grasp"
                confirmed.target_id = command.target_id
                confirmed.target_pose = grasp
                self.confirmed_publisher.publish(confirmed)
            self.publish_status()
            return accepted, message
        if operation == "request_clarification":
            with self.lock:
                accepted, message = self.state.clarify(
                    command.command_id,
                    list(command.candidate_ids),
                    command.reason,
                )
                if not self.state.ready_for_grasp and self.state.state == "IDLE":
                    self.active_grasp_pose = None
            self.publish_status()
            return accepted, message
        if operation == "reset":
            with self.lock:
                goal = self.active_goal
                self.active_grasp_pose = None
                self.state.reset(command.command_id)
            if goal is not None:
                goal.cancel_goal_async()
            if self.stop.service_is_ready():
                self.stop.call_async(Trigger.Request())
            self.publish_status()
            return True, self.state.detail
        return False, f"未知操作: {operation}"

    def resolve_target(self, command):
        if valid_pose(command.target_pose):
            return command.target_pose, command.target_pose
        if self.catalog is None:
            raise ValueError("指令没有有效 target_pose，且未配置 scene_manifest")
        pregrasp, grasp = self.catalog.target(command.target_id)
        return pose_to_message(pregrasp), pose_to_message(grasp)

    def measure_and_move(self, generation, target_id):
        if not self.measure_target.wait_for_service(timeout_sec=5.0):
            self.finish_motion(generation, False, "RGBD 测量服务不可用")
            return
        future = self.measure_target.call_async(MeasureTarget.Request(target_id=target_id))
        if not self.wait_future(future, 15.0):
            self.finish_motion(generation, False, "RGBD 测量超时")
            return
        response = future.result()
        if response is None or not response.success:
            detail = response.message if response is not None else "RGBD 测量返回空结果"
            self.finish_motion(generation, False, detail)
            return
        with self.lock:
            if generation != self.state.generation:
                return
            self.active_grasp_pose = response.target.target_pose
        self.move_to_pregrasp(generation, response.target.pregrasp_pose)

    def move_to_pregrasp(self, generation, pregrasp):
        if not self.coordinate.wait_for_server(timeout_sec=5.0):
            self.finish_motion(generation, False, "坐标运动 action 不可用")
            return
        goal = MoveCoordinate.Goal()
        goal.target_pose = pregrasp
        goal.duration = self.move_duration
        goal.execute = True
        send_future = self.coordinate.send_goal_async(goal)
        if not self.wait_future(send_future, 5.0):
            self.finish_motion(generation, False, "发送预抓取目标超时")
            return
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.finish_motion(generation, False, "坐标运动目标被拒绝")
            return
        with self.lock:
            if generation != self.state.generation:
                goal_handle.cancel_goal_async()
                return
            self.active_goal = goal_handle
        result_future = goal_handle.get_result_async()
        if not self.wait_future(result_future, self.action_timeout):
            goal_handle.cancel_goal_async()
            self.finish_motion(generation, False, "预抓取运动超时，已请求取消")
            return
        action_result = result_future.result()
        with self.lock:
            if self.active_goal is goal_handle:
                self.active_goal = None
        if action_result is None:
            self.finish_motion(generation, False, "坐标运动返回空结果")
            return
        result = action_result.result
        self.finish_motion(generation, result.success, result.message)

    def task_feedback(self, generation, feedback):
        with self.lock:
            if generation != self.state.generation:
                return
            self.state.stage = feedback.stage
            self.state.progress = feedback.progress
            self.state.detail = feedback.detail
        self.publish_status()

    def run_full_task(self, generation, record_video, output_directory, policy_profile):
        try:
            if not self.task.wait_for_server(timeout_sec=10.0):
                with self.lock:
                    self.state.finish_task(generation, False, "全流程任务 Action 不可用")
                self.publish_status()
                return
            with self.lock:
                command_id = self.state.command_id
                target_id = self.state.current_target
            goal = ExecuteTask.Goal()
            goal.task_id = command_id
            goal.policy_profile = policy_profile
            goal.target_ids = [target_id]
            goal.seed = 42
            goal.record_video = record_video
            goal.output_directory = output_directory
            goal.tolerance_profile = "visual"
            goal.replan_horizon = 0
            goal.replan_execute = 10
            send_future = self.task.send_goal_async(
                goal,
                feedback_callback=lambda message: self.task_feedback(generation, message.feedback),
            )
            if not self.wait_future(send_future, 10.0):
                with self.lock:
                    self.state.finish_task(generation, False, "发送全流程任务超时")
                self.publish_status()
                return
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                with self.lock:
                    self.state.finish_task(generation, False, "全流程任务被拒绝")
                self.publish_status()
                return
            with self.lock:
                if generation != self.state.generation:
                    goal_handle.cancel_goal_async()
                    return
                self.active_goal = goal_handle
            result_future = goal_handle.get_result_async()
            if not self.wait_future(result_future, self.task_timeout):
                goal_handle.cancel_goal_async()
                with self.lock:
                    self.state.finish_task(generation, False, "全流程任务超时，已请求取消")
                self.publish_status()
                return
            action_result = result_future.result()
            with self.lock:
                if self.active_goal is goal_handle:
                    self.active_goal = None
                if action_result is None:
                    self.state.finish_task(generation, False, "全流程任务返回空结果")
                else:
                    result = action_result.result
                    self.state.result_path = result.episode_json
                    self.state.video_path = result.video_path
                    self.state.book_center_world = [
                        result.book_center_world.x,
                        result.book_center_world.y,
                        result.book_center_world.z,
                    ]
                    self.state.book_center_error_m = result.book_center_error_m
                    self.state.finish_task(generation, result.success, result.message)
            self.publish_status()
        except Exception as error:
            with self.lock:
                self.state.finish_task(generation, False, f"全流程任务异常: {error}")
            self.publish_status()

    def finish_motion(self, generation, success, detail):
        with self.lock:
            updated = self.state.finish_motion(generation, success, detail)
        if updated:
            self.publish_status()

    @staticmethod
    def wait_future(future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        return future.done()


def main():
    rclpy.init()
    node = TaskManager()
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
