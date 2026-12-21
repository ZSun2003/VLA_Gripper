# Gripper_models · 机械臂与书架

`vla_gripper_arm.urdf` 定义升降底座、各关节、夹爪和双指。`Environment_models/bookshelf.urdf` 定义书柜几何，`Environment_models/sensor_config.json` 记录传感器参数。`Generate_Bookshelf_Scene.py` 根据种子生成三面书架、书本、书脊资产和场景清单。

## 准备场景

从项目根目录运行。生成器使用 Pillow 和支持中文的字体，可用 `--font` 指定字体路径。私有书单默认位于 `Gripper_models/Book_List.md`。自定义书单可用 `--book-list` 指定，按编号递增，书名和编号均需唯一。001 到 250 用于大部头，251 到 500 用于小部头。每组需有足够的书名。

```text
- 001｜《示例长篇》
- 251｜《示例短篇》
```

演示布局在默认书单和种子 42 下按固定编号选书。新书单建议使用独立文件名。以下命令将输出写入单独的目录，已有场景可继续保留。

```bash
python -m Gripper_models.Generate_Bookshelf_Scene --seed 42 \
  --book-list Gripper_models/Book_List.md \
  --output runs/scene42/bookshelf_scene.urdf \
  --full-scene-output runs/scene42/vla_gripper_bookshelf_scene.urdf \
  --sensor-scene-output runs/scene42/bookshelf_sensor_scene.urdf
```

完整仿真需要在 `Gripper_models/STL_files/` 下放置与 URDF 匹配的九个网格。文件名区分大小写。

- `Base.STL`、`Lift_module.STL`
- `Link1_module.STL` 至 `Link5_module.STL`
- `Gripper_module.STL`、`Finger_module_2.STL`（双指共用）

## 查看与采集

生成器省略输出参数时会更新 `Gripper_models/Environment_models/` 下的默认场景。`View_Experiment.py` 读取该场景，`View_Cameras.py` 显示传感器，`Run_HPC_Sensors.py` 执行传感器采集。使用仿真环境运行 `python -m Gripper_models.View_Experiment`。

更换网格、书架、书目或场景后，需重新校验相机图与轨迹。网格、字体、生成的纹理、完整场景和个人书单均未提交。
