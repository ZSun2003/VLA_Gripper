import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("vla_gripper_control")
    official_moveit = FindPackageShare("rebotarm_moveit_config")
    official_bringup = FindPackageShare("rebotarm_bringup")
    use_hardware = LaunchConfiguration("use_hardware")
    use_moveit = LaunchConfiguration("use_moveit")
    use_expert = LaunchConfiguration("use_expert")
    use_rviz = LaunchConfiguration("use_rviz")
    use_rgbd = LaunchConfiguration("use_rgbd")
    arm_namespace = LaunchConfiguration("arm_namespace")
    project_root = LaunchConfiguration("project_root")
    config = PathJoinSubstitution([package_share, "config", "control.yaml"])
    moveit_backend = PythonExpression(["'", use_moveit, "' == 'true' and '", use_expert, "' != 'true'"])
    driver_backend = PythonExpression(["'", use_moveit, "' != 'true' and '", use_expert, "' != 'true'"])
    joint_states = PythonExpression([
        "'/' + '", arm_namespace, "' + '/joint_states' if '",
        use_hardware, "' == 'true' else '/joint_states'",
    ])
    trajectory_action = PythonExpression([
        "'/' + '", arm_namespace, "' + '/follow_joint_trajectory' if '", use_moveit,
        "' != 'true' else ('/' + '", arm_namespace, "' + '/follow_joint_trajectory' if '", use_hardware,
        "' == 'true' else '/rebotarm_controller/follow_joint_trajectory')",
    ])
    default_root = os.environ.get("VLA_GRIPPER_ROOT", str(Path(__file__).resolve().parents[4]))
    return LaunchDescription([
        DeclareLaunchArgument("use_expert", default_value="true"),
        DeclareLaunchArgument("use_hardware", default_value="false"),
        DeclareLaunchArgument("use_moveit", default_value="false"),
        DeclareLaunchArgument("use_rviz", default_value="false"),
        DeclareLaunchArgument("use_rgbd", default_value="false"),
        DeclareLaunchArgument("arm_namespace", default_value="rebotarm"),
        DeclareLaunchArgument("channel", default_value="can0"),
        DeclareLaunchArgument("project_root", default_value=default_root),
        DeclareLaunchArgument(
            "scene_manifest",
            default_value=PathJoinSubstitution([package_share, "config", "bookshelf_scene.json"]),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([official_moveit, "launch", "demo.launch.py"]),
            ),
            launch_arguments={"model": "rs", "use_rviz": use_rviz}.items(),
            condition=IfCondition(PythonExpression(["'", use_moveit, "' == 'true' and '", use_hardware, "' == 'false'"])),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([official_moveit, "launch", "hardware.launch.py"]),
            ),
            launch_arguments={
                "model": "rs", "use_rviz": use_rviz, "arm_namespace": arm_namespace,
            }.items(),
            condition=IfCondition(PythonExpression(["'", use_moveit, "' == 'true' and '", use_hardware, "' == 'true'"])),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([official_bringup, "launch", "driver.launch.py"]),
            ),
            launch_arguments={
                "model": "rs", "channel": LaunchConfiguration("channel"), "arm_namespace": arm_namespace,
            }.items(),
            condition=IfCondition(use_hardware),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([official_bringup, "launch", "fake_rs_bringup.launch.py"]),
            ),
            launch_arguments={"arm_namespace": arm_namespace, "use_rviz": use_rviz}.items(),
            condition=IfCondition(PythonExpression(["'", driver_backend, "' == 'true' and '", use_hardware, "' != 'true'"])),
        ),
        Node(
            package="vla_gripper_control", executable="moveit_coordinate",
            name="moveit_coordinate", output="screen",
            parameters=[config, {"joint_state_topic": joint_states}], condition=IfCondition(moveit_backend),
        ),
        Node(
            package="vla_gripper_control", executable="driver_coordinate",
            name="driver_coordinate", output="screen",
            parameters=[config, {"arm_namespace": arm_namespace}], condition=IfCondition(driver_backend),
        ),
        Node(
            package="vla_gripper_control", executable="trajectory_bridge",
            name="trajectory_bridge", output="screen",
            parameters=[config, {"trajectory_action": trajectory_action}],
        ),
        Node(
            package="vla_gripper_control", executable="model_frames",
            name="model_frames", output="screen", parameters=[config],
        ),
        Node(
            package="vla_gripper_control", executable="physical_state",
            name="physical_state", output="screen",
            parameters=[config, {"joint_state_topic": joint_states}],
        ),
        Node(
            package="vla_gripper_control", executable="rgbd_target",
            name="rgbd_target", output="screen",
            parameters=[config, {"scene_manifest": LaunchConfiguration("scene_manifest")}],
            condition=IfCondition(use_rgbd),
        ),
        Node(
            package="vla_gripper_control", executable="expert_task_server",
            name="expert_task_server", output="screen",
            parameters=[config, {
                "project_root": project_root,
                "python_executable": PathJoinSubstitution([project_root, ".venv", "bin", "python"]),
                "output_root": PathJoinSubstitution([project_root, "IK_controller", "data", "ros2_tasks"]),
            }],
            condition=IfCondition(use_expert),
        ),
        Node(
            package="vla_gripper_control", executable="task_manager",
            name="task_manager", output="screen",
            parameters=[config, {
                "scene_manifest": LaunchConfiguration("scene_manifest"),
                "use_rgbd_targets": ParameterValue(use_rgbd, value_type=bool),
            }],
        ),
    ])
