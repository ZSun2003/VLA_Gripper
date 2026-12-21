# VLA · 中文取书与视觉定位

Reader v6 结合中文、当前对话状态和书架相机图，预测书名、位置、颜色或对话动作。`reader_slots.py` 负责语义输出，`reader_language.py` 和 `reader_inputs.py` 将结果与书架清单核对。`reader.py` 通过控制通道连接 IK。每次更换候选书后都要重新确认。

## 本地资源

| 路径（相对 VLA） | 用途 |
| --- | --- |
| `source/openvla-7b/` | OpenVLA-7B 基座与处理器。按需运行 `python -m VLA.download_source` |
| `finetuned/openvla-7b-book-dialogue-lora-v4-scene848/` | 当前 v6 训练配置指定的初始化适配器 |
| `reader_v6/` | 推理时加载的 LoRA 适配器 |
| `shelf_views/` | 三个视角的 RGB 图及记录场景、图像校验值的 `source.json` |
| `reader_slot_data/` | 训练、验证、测试样本与分割清单 |

仓库包含词汇、对话模板和训练配置。基座、适配器、相机图和生成数据需单独准备。使用兼容 CUDA 的 PyTorch 和 `VLA/requirements.txt` 中的依赖。模型加载使用本地代码，仅使用可信的模型目录。

## 运行

以下命令从项目根目录执行。在线仿真需要具备 Isaac Sim 和模型依赖的 `.venv`。显式指定 `--manifest` 可以选择场景，程序会校验对应相机图。

```bash
bash VLA/run_reader.sh --help
bash VLA/run_reader.sh --ik-only
```

准备好扩散策略后，可省略 `--ik-only` 启用 IK 失败后的回退。语音演示的轨迹回放入口见 [VOICE](../VOICE/README.md)。

## 微调与评估

在有对应场景、书架预扫和初始适配器的环境中执行。评估同时读取普通指令集和槽位标签。

```bash
python -m VLA.reader_data
python -m VLA.reader_data --slots
python -m VLA.finetune_lora --config VLA/reader_slots_finetune.json
python -m VLA.reader_eval --version v6 --split test --output runs/reader_eval
```

切换书单、暂时移出采样的书目或布局后，需要同步更新数据集与预扫图。历史对照实验的版本选项仅用于自行提供相应适配器的场景。
