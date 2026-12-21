# VLA Gripper · 中文语音取书机械臂

系统把中文语音或文字转换为书架上的目标。机械臂先停在候选书前，用户可以左右微调、换书或取消。收到对当前目标的明确确认后，机械臂才执行插入、夹取、离架和递书。

在线规划优先尝试逆运动学（IK）及恢复路径，必要时才调用滚动时域扩散策略。语音演示使用已通过校验的关节轨迹，省去现场重新规划的时间。两种方式都保留确认步骤。

## 项目结构

| 目录 | 职责 |
| --- | --- |
| [VOICE](VOICE/README.md) | 麦克风、中文识别、个性化校正、对话和轨迹回放 |
| [VLA](VLA/README.md) | OpenVLA 场景理解、语义动作、LoRA 训练及评估 |
| [ROS2](ROS2/README.md) | ROS 2 消息、动作、任务服务与轨迹桥接 |
| [IK_controller](IK_controller/README.md) | 正逆运动学、碰撞检测、取书规划和扩散策略 |
| [Gripper_models](Gripper_models/README.md) | 机械臂与书架 URDF、传感器和参数化场景生成 |
| `.venv/` | 本地 Isaac Sim 运行环境，按机器单独安装 |
| `runs/` | 本地训练结果、仿真记录、策略权重及私有配置 |

## 从源码开始

以下命令在项目根目录运行。基础测试覆盖关节运动学、IK 重试顺序、书目采样及书本离架几何，不需要显卡、机械臂、STL 或模型权重。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r IK_controller/requirements.txt
python -m unittest -q IK_controller.tests.test_ik_first \
  IK_controller.tests.test_book_sampling \
  IK_controller.tests.test_extraction_planning.ExitGeometry
```

如果已有 Isaac Sim 环境，可以直接使用兼容的 Python 解释器运行测试。开发时使用 Linux 和 Python 3.12。建议将语音识别、仿真和策略训练各自的依赖分开安装。

要运行完整仿真，先按 [建模说明](Gripper_models/README.md) 准备网格、书单和场景，再按 [VLA 说明](VLA/README.md) 准备相机图和模型。语音演示还需要与场景相符的轨迹库。ROS 2 是独立的控制入口。

## 版本管理范围

本仓库只提供源码、模型结构描述、轻量配置和测试。OpenVLA 基座、第三方源码、训练数据、权重、CAD 网格、书脊纹理、录音、个人语音特征、视频、运行日志、虚拟环境和 SSH 凭据均由使用者在本地准备。`.gitignore` 限制提交范围。发布前可用 `git diff --cached --stat` 检查待提交文件。
