"""Frame-accurate export via the same VLA session, approval gate, poses and simulated camera."""

import json
import subprocess
import time

from PIL import Image
import numpy as np

from .camera import VIEWS, look
from .server import Player
from .tracks import HERE, check

OUT = HERE / "movie038_safe"


def camera_at(t):
    # Each cut has its own gentle dolly. Never interpolate poses through shelf walls.
    for i, (lo, hi, a, b) in enumerate(
        (
            (0, 8, 25, 1),
            (8, 15.5, 18, 2),
            (15.5, 19.5, 3, 3),
            (19.5, 29.35, 13, 13),
            (29.35, 39.75, 2, 18),
            (39.75, 52.5, 19, 19),
            (52.5, 59.68, 24, 24),
        )
    ):
        if t < hi:
            p = np.clip((t - lo) / (hi - lo), 0.0, 1.0)
            p = p * p * (3 - 2 * p)
            eye, aim = np.array(VIEWS[a]) * (1 - p) + np.array(VIEWS[b]) * p
            if i == 0:
                eye += (eye - aim) * (0.06 * (1 - p))
            elif i == 1:
                aim[2] += 0.07
            elif i == 2:
                eye += (eye - aim) * (0.16 * (1 - p))
                aim[2] += 0.07 * (1 - p)
            elif i == 3:
                aim[0] -= 0.017
                aim[2] += 0.012
            elif i == 4:
                aim[2] += 0.04
                aim[0] -= 0.045
            elif i == 5:
                aim[0] += 0.075 * p
                eye[1] -= 0.12 * p
            elif i == 6:
                aim[0] += 0.07 * (p - 0.75)
                eye += (eye - aim) * (0.04 - 0.025 * p)
            return i, eye, aim
    raise ValueError("轨迹时间超出录制范围")


class FilmPlayer(Player):
    def frame_at(self, track, seconds, settle=0):
        _, eye, aim = camera_at(seconds)
        look(self.scene, eye, aim)
        super().frame_at(track, seconds, settle)

    def play(self, track, start, end, mode):
        check(
            track.key == "object_038" and self.current == track.name and self.speed == 4,
            "录制目标或速度不符",
        )
        check(
            (mode == "approach" and start == 0 and end == track.stop and self.approved is None)
            or (
                mode == "present"
                and self.approved == track.name
                and start == track.stop
                and end == track.end
            ),
            "未取得本次目标的独立批准",
        )
        OUT.mkdir(exist_ok=True)
        item = self.shelf.books[track.name]
        n = round((end - start) * self.fps / self.speed)
        self.send(
            dict(
                event="motion",
                mode=mode,
                book=track.name,
                track=track.key,
                start=start,
                end=end,
                stop=track.stop,
                approved=self.approved,
                frames=n,
                trajectory_sha256=track.info["hash"],
            )
        )
        if mode == "approach":
            q, w, _ = track.sample(0)
            self.scene.pose(q, track.name, w)
            look(self.scene, *VIEWS[13])
            Image.fromarray(self.scene.capture(9)).save(OUT / "spine.png")
            self.send(dict(event="spine", point=self.scene.pointer(item)))
        then = time.monotonic()
        filename = OUT / (mode + ".mp4")
        proc = subprocess.Popen(
            [
                "/usr/bin/ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1920x1080",
                "-framerate",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-vf",
                "scale=out_color_matrix=bt709",
                "-c:v",
                "libx264",
                "-threads",
                "6",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(filename),
            ],
            stdin=subprocess.PIPE,
            env={"PATH": "/usr/bin:/bin"},
        )
        meta = []
        last = -1
        try:
            for j, sec in enumerate(np.linspace(start, end, n)):
                q, world, stage = track.sample(sec)
                self.scene.pose(q, track.name, world)
                if mode == "approach":
                    check(np.max(abs(world - track.poses[0])) < 1e-5, "确认前书本已移动")
                shot, eye, aim = camera_at(sec)
                look(self.scene, eye, aim)
                image = self.scene.capture(8 if shot != last or j == n - 1 else 1)
                last = shot
                check(image.shape == (1080, 1920, 3), "渲染尺寸不符")
                self.last_image = image
                self.frame += 1
                proc.stdin.write(np.ascontiguousarray(image).tobytes())
                meta.append(
                    dict(f=j, t=float(sec), stage=stage, shot=shot, point=self.scene.pointer(item))
                )
                if j % 60 == 0:
                    self.send(dict(event="export", mode=mode, frame=j, n=n))
        finally:
            proc.stdin.close()
            proc.wait()
        check(proc.returncode == 0, "视频编码失败")
        filename.with_suffix(".json").write_text(json.dumps(meta))
        self.send(
            dict(
                event="arrived", mode=mode, elapsed=round(time.monotonic() - then, 2), rendered=n, at=end
            )
        )
