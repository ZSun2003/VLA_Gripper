cmake_minimum_required(VERSION 3.8)
project(vla_gripper_msgs)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TaskCommand.msg"
  "msg/TaskStatus.msg"
  "msg/RGBDTarget.msg"
  "msg/PhysicalState.msg"
  "srv/ExecuteCommand.srv"
  "srv/MeasureTarget.srv"
  "action/MoveCoordinate.action"
  "action/ExecuteTask.action"
  DEPENDENCIES geometry_msgs std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
