import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from vla_gripper_msgs.msg import PhysicalState

from .dynamics import PhysicalStateEstimator


class PhysicalStateNode(Node):
    def __init__(self):
        super().__init__("physical_state")
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("tcp_frame", "gripper_tcp")
        self.declare_parameter("filter_alpha", 0.25)
        self.base_frame = self.get_parameter("base_frame").value
        self.tcp_frame = self.get_parameter("tcp_frame").value
        self.estimator = PhysicalStateEstimator(self.get_parameter("filter_alpha").value)
        self.joint_names = []
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(PhysicalState, "/vla/physical_state", 10)
        self.create_subscription(
            JointState,
            self.get_parameter("joint_state_topic").value,
            self.callback,
            qos_profile_sensor_data,
        )

    def callback(self, message):
        if not message.name or len(message.name) != len(message.position):
            self.get_logger().warn("忽略无效 JointState")
            return
        if message.name != self.joint_names:
            self.joint_names = list(message.name)
            self.estimator = PhysicalStateEstimator(self.get_parameter("filter_alpha").value)
        positions = np.asarray(message.position, dtype=float)
        if not np.isfinite(positions).all():
            self.get_logger().warn("忽略含非有限关节位置的 JointState")
            return
        velocities = np.asarray(message.velocity, dtype=float) if len(message.velocity) == len(message.name) else None
        if velocities is not None and not np.isfinite(velocities).all():
            velocities = None
        timestamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        velocity, acceleration = self.estimator.joints(timestamp, positions, velocities)
        state = PhysicalState()
        state.header = message.header
        state.header.frame_id = self.base_frame
        state.joint_names = self.joint_names
        state.positions = positions.tolist()
        state.velocities = velocity.tolist()
        state.accelerations = acceleration.tolist()
        efforts_valid = (
            len(message.effort) == len(message.name)
            and np.isfinite(np.asarray(message.effort, dtype=float)).all()
        )
        state.efforts = list(message.effort) if efforts_valid else [0.0] * len(message.name)
        state.effort_source = "joint_state" if efforts_valid else "unavailable_zero"
        state.velocity_source = "joint_state" if velocities is not None else "position_finite_difference"
        state.acceleration_source = "filtered_finite_difference"
        try:
            transform = self.tf_buffer.lookup_transform(self.base_frame, self.tcp_frame, rclpy.time.Time())
            position = [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ]
            quaternion = [
                transform.transform.rotation.w,
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
            ]
            linear, angular, linear_acc, angular_acc = self.estimator.tcp(timestamp, position, quaternion)
            state.tcp_pose.header = state.header
            state.tcp_pose.pose.position.x = position[0]
            state.tcp_pose.pose.position.y = position[1]
            state.tcp_pose.pose.position.z = position[2]
            state.tcp_pose.pose.orientation.w = quaternion[0]
            state.tcp_pose.pose.orientation.x = quaternion[1]
            state.tcp_pose.pose.orientation.y = quaternion[2]
            state.tcp_pose.pose.orientation.z = quaternion[3]
            state.tcp_linear_velocity.x = linear[0]
            state.tcp_linear_velocity.y = linear[1]
            state.tcp_linear_velocity.z = linear[2]
            state.tcp_angular_velocity.x = angular[0]
            state.tcp_angular_velocity.y = angular[1]
            state.tcp_angular_velocity.z = angular[2]
            state.tcp_linear_acceleration.x = linear_acc[0]
            state.tcp_linear_acceleration.y = linear_acc[1]
            state.tcp_linear_acceleration.z = linear_acc[2]
            state.tcp_angular_acceleration.x = angular_acc[0]
            state.tcp_angular_acceleration.y = angular_acc[1]
            state.tcp_angular_acceleration.z = angular_acc[2]
        except Exception:
            state.velocity_source += "; tcp_unavailable"
        self.publisher.publish(state)


def main():
    rclpy.init()
    node = PhysicalStateNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
