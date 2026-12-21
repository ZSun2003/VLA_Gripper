import argparse
import json

import rclpy
from rclpy.action import ActionClient
from vla_gripper_msgs.action import MoveCoordinate


def main():
    parser = argparse.ArgumentParser(description="移动 gripper_tcp 到 base_link 下的指定坐标")
    parser.add_argument("x", type=float)
    parser.add_argument("y", type=float)
    parser.add_argument("z", type=float)
    parser.add_argument("--qx", type=float, default=0.0)
    parser.add_argument("--qy", type=float, default=0.0)
    parser.add_argument("--qz", type=float, default=0.0)
    parser.add_argument("--qw", type=float, default=1.0)
    parser.add_argument("--frame", default="base_link")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--check", action="store_true", help="只做 IK 检查，不执行运动")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("coordinate_client")
    client = ActionClient(node, MoveCoordinate, "/vla/move_coordinate")
    try:
        if not client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("/vla/move_coordinate action 不可用")
        goal = MoveCoordinate.Goal()
        goal.target_pose.header.frame_id = args.frame
        goal.target_pose.pose.position.x = args.x
        goal.target_pose.pose.position.y = args.y
        goal.target_pose.pose.position.z = args.z
        goal.target_pose.pose.orientation.x = args.qx
        goal.target_pose.pose.orientation.y = args.qy
        goal.target_pose.pose.orientation.z = args.qz
        goal.target_pose.pose.orientation.w = args.qw
        goal.duration = args.duration
        goal.execute = not args.check
        future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
        handle = future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("坐标目标被拒绝")
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future, timeout_sec=60.0)
        action_result = result_future.result()
        if action_result is None:
            raise RuntimeError("坐标运动超时")
        result = action_result.result
        print(json.dumps({
            "success": result.success,
            "message": result.message,
            "joint_names": list(result.joint_names),
            "joint_positions": list(result.joint_positions),
        }, ensure_ascii=False, indent=2))
        if not result.success:
            raise SystemExit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
