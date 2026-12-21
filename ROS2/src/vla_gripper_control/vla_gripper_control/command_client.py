import argparse
import json
import time

import rclpy
from vla_gripper_msgs.msg import TaskCommand, TaskStatus
from vla_gripper_msgs.srv import ExecuteCommand


def main():
    parser = argparse.ArgumentParser(description="向 VLA 任务状态机发送一条语义指令")
    parser.add_argument("operation", choices=("execute_task", "approach", "adjust_target", "confirm_grasp", "reset", "request_clarification"))
    parser.add_argument("target_id", nargs="?", default="")
    parser.add_argument("--candidate-ids", nargs="*", default=[])
    parser.add_argument("--reason", default="")
    parser.add_argument("--adjustment", default="")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", default="", help="ROS2 output_root 下的独立任务目录")
    parser.add_argument("--policy-profile", default="", help="可选的 Diffusion+TQC 检查点目录名，例如 policy_v1")
    parser.add_argument("--wait", action="store_true", help="等待全流程终态并输出结果")
    parser.add_argument("--timeout", type=float, default=7200.0)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("vla_command_client")
    client = node.create_client(ExecuteCommand, "/vla/execute_command")
    try:
        if not client.wait_for_service(timeout_sec=30.0):
            raise RuntimeError("/vla/execute_command 服务不可用")
        command = TaskCommand()
        command.op = args.operation
        command.target_id = args.target_id
        command.requires_confirmation = args.operation in ("approach", "adjust_target")
        command.candidate_ids = args.candidate_ids
        command.reason = args.reason
        command.adjustment = args.adjustment
        command.record_video = not args.no_video
        command.output_directory = args.output
        command.policy_profile = args.policy_profile
        future = client.call_async(ExecuteCommand.Request(command=command))
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
        response = future.result()
        if response is None:
            raise RuntimeError("指令服务超时")
        status = response.status
        print(json.dumps({
            "accepted": response.accepted,
            "message": response.message,
            "state": status.state,
            "current_target": status.current_target,
            "awaiting_confirmation": status.awaiting_confirmation,
            "ready_for_grasp": status.ready_for_grasp,
            "candidate_ids": list(status.candidate_ids),
            "stage": status.stage,
            "progress": status.progress,
            "task_active": status.task_active,
            "result_path": status.result_path,
            "video_path": status.video_path,
            "policy_profile": status.policy_profile,
        }, ensure_ascii=False, indent=2))
        if not response.accepted:
            raise SystemExit(1)
        if args.wait:
            if args.operation != "execute_task":
                raise ValueError("--wait 仅支持 execute_task")
            final = []
            node.create_subscription(
                TaskStatus,
                "/vla/status",
                lambda status: final.append(status) if status.command_id == response.status.command_id else None,
                10,
            )
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.5)
                if final and final[-1].state in ("SUCCEEDED", "ERROR"):
                    status = final[-1]
                    print(json.dumps({
                        "state": status.state,
                        "detail": status.detail,
                        "stage": status.stage,
                        "progress": status.progress,
                        "result_path": status.result_path,
                        "video_path": status.video_path,
                        "book_center_error_m": status.book_center_error_m,
                    }, ensure_ascii=False, indent=2))
                    if status.state != "SUCCEEDED":
                        raise RuntimeError(status.detail)
                    break
            else:
                raise TimeoutError(f"全流程等待超过 {args.timeout:.1f} 秒")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
