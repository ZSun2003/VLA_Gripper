from pathlib import Path
from functools import lru_cache
import argparse
import json
import subprocess

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PANELS = (
    ("image_debug_front", "正面近景（非控制输入）"),
    ("image_debug_side", "侧面近景（插入深度）"),
    ("image_debug_oblique", "斜向近景（双侧接触）"),
    ("image_lidar", "传感器测量（RGB-D / 激光雷达）"),
)


def main():
    parser = argparse.ArgumentParser(description="将带额外近景的完整失败 episode 编码为四视角诊断视频")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--font", type=Path, default=PROJECT_ROOT / "Gripper_models/Environment_models" / "fonts" / "NotoSansCJK-Bold.ttc")
    args = parser.parse_args()
    episode = args.episode.resolve()
    summary = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if summary["success"]:
        parser.error("该 episode 已成功，不能使用失败案例标题；请使用 encode_episode_video.py")
    if not args.font.is_file():
        raise FileNotFoundError(f"中文字体不存在: {args.font}")
    records = [json.loads(line) for line in (episode / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    required = [key for key, _ in PANELS]
    if not records or any(not all(record.get(key) for key in required) for record in records):
        raise ValueError("缺少多视角图像；请使用带 --debug-views 的完整采集，不能用普通 episode 代替")
    if not summary.get("debug_view_cameras"):
        raise ValueError("episode 未记录诊断相机外参")

    @lru_cache(maxsize=None)
    def font(size):
        return ImageFont.truetype(str(args.font), size)

    def text(draw, position, value, size=20, fill=(235, 238, 242)):
        draw.text(position, str(value), font=font(size), fill=fill)

    def wrapped(draw, value, width, size=22):
        lines = []
        line = ""
        for character in str(value):
            candidate = line + character
            if line and draw.textlength(candidate, font=font(size)) > width:
                lines.append(line)
                line = character
            else:
                line = candidate
        if line:
            lines.append(line)
        return lines

    def panel(record, key):
        path = episode / record[key]
        image = Image.open(path).convert("RGB")
        if image.size != (640, 360):
            raise ValueError(f"图像尺寸应为 640x360: {path}, 实际 {image.size}")
        return image

    output = (args.output or episode / "failure_multiview.mp4").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = 60.0 / summary["record_every"]
    process = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x960",
            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    def compose(record, terminal=False):
        canvas = Image.new("RGB", (1280, 960), (18, 22, 28))
        draw = ImageDraw.Draw(canvas)
        text(draw, (16, 8), "失败案例｜仿真原始记录", 28, (255, 125, 110))
        subtitle = (
            f"{summary['target_id']} | seed {summary.get('scene_id', '?')} | "
            f"{record['stage']} | t={record['timestamp']:.2f}s | visual 宽松验收"
        )
        text(draw, (16, 45), subtitle, 20)
        for index, (key, label) in enumerate(PANELS):
            x = (index % 2) * 640
            y = 78 + (index // 2) * 390
            canvas.paste(panel(record, key), (x, y))
            text(draw, (x + 12, y + 362), label, 19, (205, 220, 235))
        physical = record["physical_state"]
        kinematic = summary.get("physics_mode") == "kinematic"
        if kinematic:
            text(draw, (16, 866), "运动学模式：夹持间距验收＋书本位姿锁定；力仿真关闭", 22)
        else:
            forces = physical.get("finger_contact_normal_forces_n", physical["finger_contact_forces_n"])
            text(draw, (16, 866), f"左／右法向接触力：{forces[0]:.3f} / {forces[1]:.3f} N", 22)
        model_label = "机械臂运动学＋锁定书本；仅做 IK 与碰撞可行性验证" if kinematic else "机械臂 FK 动画＋finger／书本局部物理仿真；非实机验证"
        text(draw, (16, 902), model_label, 18, (175, 188, 202))
        text(draw, (16, 930), "失败记录不纳入模仿训练；最终判定以 episode.json 为准", 18, (175, 188, 202))
        if terminal:
            draw.rectangle((0, 648, 1280, 856), fill=(68, 20, 24))
            reason = record.get("terminal_failure") or summary.get("failure_reason") or "未通过最终验收"
            text(draw, (18, 660), "FAILED｜实际终止原因", 27, (255, 135, 125))
            for index, line in enumerate(wrapped(draw, reason, 1240, 24)[:3]):
                text(draw, (18, 706 + index * 34), line, 24)
        return canvas

    try:
        for record in records:
            process.stdin.write(compose(record).tobytes())
        final = compose(records[-1], terminal=True)
        for _ in range(max(1, round(fps * 3))):
            process.stdin.write(final.tobytes())
    except BrokenPipeError as error:
        details = process.stderr.read().decode(errors="replace")
        process.wait()
        raise RuntimeError(f"ffmpeg 编码失败: {details}") from error
    process.stdin.close()
    details = process.stderr.read().decode(errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg 编码失败: {details}")
    print(
        f"VIDEO_COMPLETE={output} success=False frames={len(records)} "
        f"fps={fps:g} resolution=1280x960 failure={summary.get('failure_reason')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
