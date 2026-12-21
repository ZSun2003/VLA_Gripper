# IK_controller · 取书规划与碰撞检测

`Manual_Ctrl.py` 从机械臂 URDF 读取关节、限位和工具中心点。`Workspace_Scan.py` 提供正运动学和网格处理。只计算关节姿态时可直接使用 URDF。完整碰撞检查需要 [机械臂 STL 文件](../Gripper_models/README.md)。

## 从定位到递书

1. `episode_geometry.py` 和 `sensor_spatial.py` 根据书架和目标计算接近位姿。`rgbd_measure.py`、`lidar_measure.py` 提供测量结果。
2. `motion_planning.py`、`ik_recovery.py` 生成和筛选路径。`reader_gate.py` 等待与当前停靠位置匹配的确认，支持相邻目标微调。
3. `extraction_planning.py` 检查书本角点和离架方向，允许斜向离架。`collision_model.py`、`fine_books.py`、`book_boxes.cpp` 和 `swept_books.py` 检查机械臂、书本和环境的几何关系。两指接触与其余臂身的碰撞分开处理。
4. `collect_expert_demos.py` 在 Isaac Sim 中串联接近、抓取、离架、转向和递书。`batch_collect.py` 负责批次执行与重试。`book_sampling.py` 暂停反复无可达路径的目标，保留其碰撞几何和书架位置。

## 规划模式

| `--planner` | 批量仿真的行为 |
| --- | --- |
| `ik-first` | 默认。先尝试 IK 和可用的恢复路径，必要时只在失败阶段回退到策略 |
| `ik-only` | 仅使用 IK，无需策略权重 |
| `diffusion` | 使用学习策略，便于对照测试 |

`policy/` 包含扩散模型、残差控制、训练与推理进程。回退需要独立的 `IK_controller/.venv-policy/` 和 `runs/IK_controller/<策略名>/` 下的扩散权重、残差权重及归一化数据。公开仓库保留训练代码和依赖清单。当前默认策略名为 `policy_v4_title`。

## 验证

```bash
python -m IK_controller.batch_collect --help
python -m IK_controller.collect_expert_demos --help
python -m unittest -q IK_controller.tests.test_ik_first \
  IK_controller.tests.test_book_sampling \
  IK_controller.tests.test_extraction_planning.ExitGeometry
```

完整测试还需要本机的 `IK_controller/data/scene_batches/` 冻结场景、STL、相机图和支持套接字的环境。使用 `python -m unittest discover -s IK_controller/tests -q` 运行。精细碰撞模块还会使用 C++17 编译器。RLDS 和策略训练的附加依赖分列在 `requirements-rlds.txt` 和 `requirements-policy.txt` 中。
