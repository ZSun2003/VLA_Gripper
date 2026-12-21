"""Play a saved take through the PC's analog output without rerouting other apps."""

import json
import subprocess


def internal_sink(nodes):
    for node in nodes:
        props = (node.get("info") or {}).get("props", {})
        name = props.get("node.name", "")
        label = props.get("node.description", "").lower()
        if (
            props.get("media.class") == "Audio/Sink"
            and name.startswith(("alsa_output.pci-", "alsa_output.platform-"))
            and ("speaker" in label or "扬声器" in label or "analog-stereo" in name)
            and not any(word in label for word in ("hdmi", "displayport", "respeaker"))
        ):
            return node["id"], name
    raise ValueError("没找到电脑扬声器。可以展开“浏览器播放”使用系统默认输出。")


def play(path, volume):
    if type(volume) is not int or not 5 <= volume <= 100:
        raise ValueError("请检查回放音量")
    try:
        nodes = json.loads(subprocess.check_output(["pw-dump"], timeout=3))
        sink, name = internal_sink(nodes)
        level = subprocess.check_output(["wpctl", "get-volume", str(sink)], text=True, timeout=2)
        if "MUTED" in level or "Volume: 0.00" in level:
            raise ValueError("电脑扬声器已静音或音量为零，请先在系统声音设置中调高音量。")
        return subprocess.Popen(
            [
                "pw-play",
                "--target",
                name,
                "--volume",
                str(volume / 100),
                "--properties",
                '{"node.dont-fallback":true,"node.dont-reconnect":true}',
                str(path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise ValueError("无法启动电脑扬声器。请检查 PipeWire 或使用浏览器播放。") from exc
