import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster


class ModelFrames(Node):
    def __init__(self):
        super().__init__("model_frames")
        self.declare_parameter("base_frame", "base")
        self.declare_parameter("base_alias_frame", "base_link")
        self.declare_parameter("gripper_frame", "gripper")
        self.declare_parameter("tcp_frame", "gripper_tcp")
        self.declare_parameter("tcp_translation", [0.0, 0.0, 0.1539])
        translation = self.get_parameter("tcp_translation").value
        if len(translation) != 3:
            raise ValueError("tcp_translation 必须是 XYZ 三元组")
        frames = []
        alias = TransformStamped()
        alias.header.stamp = self.get_clock().now().to_msg()
        alias.header.frame_id = self.get_parameter("base_frame").value
        alias.child_frame_id = self.get_parameter("base_alias_frame").value
        alias.transform.rotation.w = 1.0
        frames.append(alias)
        tcp = TransformStamped()
        tcp.header.stamp = alias.header.stamp
        tcp.header.frame_id = self.get_parameter("gripper_frame").value
        tcp.child_frame_id = self.get_parameter("tcp_frame").value
        tcp.transform.translation.x, tcp.transform.translation.y, tcp.transform.translation.z = translation
        tcp.transform.rotation.w = 1.0
        frames.append(tcp)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.broadcaster.sendTransform(frames)


def main():
    rclpy.init()
    node = ModelFrames()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
