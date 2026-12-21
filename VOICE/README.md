# VOICE · 从中文语音到取书指令

本机用 Seeed Studio ReSpeaker XVF3800 USB 4-Mic Array 采集语音。FunASR Paraformer 在本机转写中文，程序再把文本和控制状态送到 HPC。远端运行 OpenVLA、意图分类和 Isaac Sim 回放。

## 模块

- `audio_io.py` 校验设备、采样并检测起止点。`speech.py` 负责中文识别。
- `pronunciation.py`、`lexicon.py` 处理多音字和同音词。`personal.py`、`patterns.py`、`prosody.py` 从复核过的录音学习语速、停顿、音量及说话人特征。
- `brain.py`、`intent.py`、`dialogue.py` 结合书架清单处理书名、方位、颜色、分类推荐、微调、重选、取消和确认。
- `server.py`、`scene.py` 和 `tracks.py` 负责回放。`validate_paths.py`、`mesh_audit.py` 和 `publish_paths.py` 用于离线验收。轨迹与场景、网格或校验索引不匹配时，程序会停止。

## 本机准备

在单独的语音环境中安装 `VOICE/requirements.txt`，并准备 ALSA 的 `arecord`、音频播放工具和 FFmpeg。可用 `VOICE_PYTHON` 指定解释器，`VOICE_ASR` 指向 Paraformer 模型目录，`VOICE_SPEAKER` 指向 CAM++ 说话人模型目录。

```bash
export VOICE_PYTHON="$(command -v python3)"
bash VOICE/start.sh calibrate
```

录音和对话需要与书架对应的本地清单。`sources.json` 保存物体 ID 到书名和示范来源的映射，`recording_positions.json` 固定练习题的书架顺序，`title_changes.json` 记录旧名和新名。保留已有录音时应保持题号稳定。校准、录音、声学特征和个人档案不随仓库发布。

```bash
bash VOICE/start.sh record
bash VOICE/start.sh review
```

## 连接远端

在 HPC 部署同一版代码、`.venv`、[Reader 权重与相机图](../VLA/README.md)、`VOICE/intent_v6.npz`、匹配的场景和 `VOICE/verified/` 轨迹库。新场景需单独规划并验收，不能复用其他布局的校验值。

将 `VOICE_HPC_PATH` 设为远端项目目录。用 `VOICE_SSH_FILE` 指向仓库外权限为 600 的私有文件。第一行采用 `ssh -p PORT USER@HOST` 格式，第二行存放口令。连接时会验证本机已信任的 SSH 主机密钥。

准备好本地与远端资源后，从项目根目录运行 `bash VOICE/start.sh`。例如先说“帮我拿一下最上层左边的蓝色书”，看清停靠位置后说“往左移一本”或“换成量子力学”，确认目标后再说“就是这本”。
