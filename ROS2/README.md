# ROS2 · 消息与任务执行

`src/vla_gripper_msgs` 定义取书任务、坐标移动、测量结果和状态接口。`src/vla_gripper_control` 包含任务管理器、专家控制服务、RGB-D 目标估计、MoveIt 与驱动适配器、轨迹验证和桥接节点。

## 构建

本地开发使用 ROS 2 Jazzy 和 colcon。`pixi.toml` 提供可选环境定义。还需要 Seeed reBot Arm B601-RS 官方 ROS 2 源码，其 `src` 目录应包含 `rebotarm_msgs`、`rebotarmcontroller`、`rebotarm_moveit_config` 和 `rebotarm_bringup`。第三方源码及编译结果留在本地。

使用已激活的 ROS 2 环境，并在项目根目录执行以下命令。若已将官方仓库放在 `ROS2/vendor/Seeed_reBot_Arm_B601-RS_Databank/`，可以省略第一行。

```bash
export REBOT_ROS2_SRC=/path/to/rebotarm_ros2/src
bash ROS2/build.sh
source ROS2/install/setup.bash
ros2 interface show vla_gripper_msgs/action/ExecuteTask
```

使用 Pixi 时可在 `ROS2/` 内运行 `pixi run build`，随后在同一 Pixi 环境中加载 `install/setup.bash`。

## 仿真入口

先准备 [默认书架场景](../Gripper_models/README.md)、关节网格和 Isaac Sim 环境。安装后的启动文件需要明确项目根目录和清单路径。以下配置使用专家仿真。

```bash
ros2 launch vla_gripper_control control.launch.py \
  project_root:="$PWD" \
  scene_manifest:="$PWD/Gripper_models/Environment_models/bookshelf_scene.json" \
  use_expert:=true use_hardware:=false
```

节点参数在 `src/vla_gripper_control/config/control.yaml`。实机驱动、CAN 和 MoveIt 配置需在目标设备上单独验证。
