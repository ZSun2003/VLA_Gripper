"""HPC replay service. Private SSH stdio only, never a network listener."""

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Queue, Empty
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
from PIL import Image
from IK_controller.book_sampling import BookSampling
from VLA.reader_inputs import Shelf, read, describe
from .tracks import HERE, ROOT, verified_index, Track, check, scene_files


def encoded(rgb):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class Player:
    def __init__(self, scene, send, speed=4.0, fps=12):
        self.scene, self.send, self.speed, self.fps = scene, send, speed, fps
        manifest = read(scene_files()[0])
        self.pool = BookSampling(manifest)
        self.shelf = Shelf(manifest, self.pool.snapshot()["temporary_decorations"])
        self.index = verified_index()["tracks"]
        self.shelf.paused.update(self.shelf.books.keys() - self.index.keys())
        self.stack = []
        self.approved = None
        self.last_image = None
        self.finished = False
        self.frame = 0

    @property
    def current(self):
        return self.stack[-1].name if self.stack and not self.finished else None

    def frame_at(self, track, seconds, settle=0):
        q, world, stage = track.sample(seconds)
        self.scene.pose(q, track.name, world)
        self.last_image = self.scene.capture(settle)
        self.frame += 1
        self.send(
            dict(
                event="frame",
                jpeg=encoded(self.last_image),
                number=self.frame,
                stage=stage,
                at=round(seconds, 3),
                duration=round(track.end, 3),
                book=track.name,
            )
        )

    def play(self, track, start, end, mode):
        check(
            end <= track.stop
            or (mode == "present" and self.approved == track.name and self.current == track.name),
            "未批准当前书本，不能插入",
        )
        item = self.shelf.books[track.name]
        self.scene.view(item, mode == "shift")
        duration = abs(end - start) / self.speed
        self.send(
            dict(
                event="motion",
                mode=mode,
                book=track.name,
                label=describe(item),
                track=track.key,
                start=start,
                end=end,
                stop=track.stop,
                duration=duration,
                frames=track.info["frames"],
                approved=self.approved,
            )
        )
        started = time.monotonic()
        n = 0
        # Sample by wall clock. Network backpressure drops intermediate display frames,
        # never a gate, a trajectory end, or the final pose.
        while True:
            elapsed = time.monotonic() - started
            u = min(1.0, elapsed / max(0.001, duration))
            at = start + (end - start) * u if u < 1 else end
            self.frame_at(track, at, 4 if u == 1 else 0)
            if u >= 1:
                break
            n += 1
            time.sleep(max(0.0, min(duration, n / self.fps) - (time.monotonic() - started)))
        self.send(
            dict(
                event="arrived",
                mode=mode,
                book=track.name,
                elapsed=round(time.monotonic() - started, 3),
                rendered=n + 1,
                at=end,
            )
        )

    def overview(self):
        self.scene.pose(np.zeros(9))
        self.scene.view(None)
        self.last_image = self.scene.capture(6)
        self.frame += 1
        self.send(
            dict(
                event="frame",
                jpeg=encoded(self.last_image),
                number=self.frame,
                stage="idle",
                book=None,
                at=0,
                duration=0,
            )
        )

    def clear(self):
        self.approved = None
        # An unapproved selection is retreated along the exact recorded path.
        if not self.finished:
            for t in reversed(self.stack):
                self.play(t, t.stop, 0, "retreat")
        self.stack = []
        self.finished = False
        self.overview()

    def available(self, name):
        return (
            name in self.index
            and name not in self.shelf.paused
            and name not in self.pool.snapshot()["temporary_decorations"]
        )

    def act(self, op, name):
        if op in ("request_clarification", "ignore"):
            return
        if op == "reset":
            self.clear()
            return
        check(self.available(name), "书本暂停取书或没有经过验证的轨迹")
        before = self.current
        if op == "confirm_grasp":
            check(before and before == name and self.approved is None, "非法确认")
            self.approved = name
            t = self.stack[-1]
            self.play(t, t.stop, t.end, "present")
            end = self.scene.world(name)
            err = float(np.max(abs(end - t.poses[-1])))
            center = end[:3, 3] + end[:3, 2] * self.shelf.books[name]["height"] / 2
            diff = float(np.linalg.norm(center - [0.6, 0.0, 1.5]) * 1000)
            check(err < 1.0e-5 and abs(diff - t.info["error_mm"]) < 0.05, "递书末帧与验收记录不一致")
            self.finished = True
            self.send(
                dict(
                    event="delivered",
                    book=name,
                    center_error_mm=round(diff, 3),
                    pose_max_diff=err,
                    trajectory=t.key,
                    planner_calls=0,
                )
            )
            return
        check(op in ("approach", "adjust_target"), "未知动作")
        self.approved = None
        if op == "adjust_target":
            check(
                before and name in (self.shelf.neighbor(before, 1), self.shelf.neighbor(before, -1)),
                "微调只能移动至相邻书本",
            )
        edge = f"{before}-{name}"
        if before == name:
            return
        demo_shift = False
        if os.environ.get("VOICE_SHOWCASE") == "1" and op == "adjust_target":
            from .demo_rules import EDGE
            demo_shift = edge == EDGE
        if (edge in self.index or demo_shift) and len(self.stack) == 1:
            prev = self.stack[-1]
            if demo_shift:
                from .demo_shift import load_shift
                shifted = load_shift(prev)
            else:
                shifted = Track(edge)
            check(np.max(abs(prev.q[prev.aim] - shifted.q[0])) < 1.0e-5, "横移记录起点不符")
            self.stack.append(shifted)
            self.play(shifted, 0, shifted.stop, "shift")
        else:
            if self.stack:
                self.clear()
            t = Track(name)
            self.stack = [t]
            self.play(t, 0, t.stop, "approach")
        t = self.stack[-1]
        self.scene.view(self.shelf.books[name], True)
        self.frame_at(t, t.stop, 6)
        check(np.max(abs(self.scene.world(name) - t.poses[0])) < 1.0e-5, "书本在确认前发生位移")


class Session:
    def __init__(self, send, player, brain):
        self.send = send
        self.p = player
        self.brain = brain
        self.ticket = None
        self.live = None
        self.turn = 0
        self.demo_step = 0 if os.environ.get("VOICE_SHOWCASE") == "1" else None
        self.tmp = tempfile.TemporaryDirectory(prefix="aim_", dir=HERE)
        self.fresh = True

    def ready(self, reason=None):
        current = self.p.current
        if current and (self.live is None or self.live[0] != current):
            file = Path(self.tmp.name) / f"aim_{self.turn}_{current}.png"
            Image.fromarray(self.p.last_image).save(file)
            self.live = (current, str(file))
        if not current:
            self.live = None
        self.ticket = secrets.token_hex(16)
        state = "held" if current else "done" if self.p.finished else "ready"
        self.send(
            dict(
                event="ready",
                ticket=self.ticket,
                state=state,
                book=current,
                label=describe(self.p.shelf.books[current]) if current else None,
                reason=reason,
                pointer=self.p.scene.pointer(self.p.shelf.books[current]) if current else None,
                number=self.p.frame,
            )
        )

    def receive(self, request):
        if not self.ticket or request.get("ticket") != self.ticket:
            self.send(dict(event="stale", reason="输入已过期，请等当前停靠完成后再说。"))
            return
        self.ticket = None
        self.turn += 1
        if request.get("reset") is True:
            self.p.clear()
            if self.demo_step is not None:
                self.demo_step = 3 if 3 <= self.demo_step < 6 else 0
            self.fresh = True
            self.ready("已回到初始场景")
            return
        text = request.get("text", "")
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 160:
            self.ready("请说一条简短的中文指令。")
            return
        current = self.p.current
        if self.demo_step is not None:
            from .demo_rules import TURNS, TITLES, utterance
            if not utterance(self.demo_step, text):
                return self.ready("与本句演示不符，请重新录音。")
            _, need_op, before, need_book = TURNS[self.demo_step]
            if (current != before or self.p.shelf.books[need_book]["title"] != TITLES[need_book]
                    or (request.get("affirmed") is True) != (need_op == "confirm_grasp")):
                return self.ready("当前停靠或批准状态不符，保持暂停。")
        self.send(dict(event="thinking", text=text, book=current))
        reply = self.brain(
            dict(
                text=text,
                current=current,
                photo=self.live[1] if current else None,
                affirmed=request.get("affirmed") is True,
                fresh=self.fresh,
            )
        )
        self.fresh = False
        op, target = reply["op"], reply.get("target_id")
        if self.demo_step is not None and (op, target) != (need_op, need_book):
            return self.ready((reply.get("reason") or "识别的动作或目标不一致。") + " 保持暂停。")
        self.send(
            dict(
                event="decision",
                op=op,
                book=target,
                current=current,
                grounding=reply["grounding"],
                intent=reply.get("intent"),
                model=reply["model"]["adapter"],
                live=reply["model"]["live"],
                raw=reply["model"]["raw"],
                seconds=reply["model"]["seconds"],
                reason=reply["reason"],
                candidates=[describe(self.p.shelf.books[n]) for n in reply["candidates"]][:6],
            )
        )
        if op == "confirm_grasp":
            check(
                current and target == current and request.get("affirmed") is True,
                "没有当前目标的独立批准",
            )
        self.p.act(op, target)
        if self.demo_step is not None:
            self.demo_step += 1
        if op in ("reset", "confirm_grasp"):
            self.fresh = True
        self.ready(None if op == "ignore" and current is None else reply["reason"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument(
        "--film", action="store_true", help="Export the object_038 demonstration at 1080p"
    )
    args = parser.parse_args()
    check(1 <= args.speed <= 32 and 3 <= args.fps <= 24, "速度或显示帧率超出范围")
    # Reserve the SSH output pipe for JSON. Kit and Transformers write native logs on fd 1.
    output = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)

    def send(msg):
        data = (
            json.dumps(msg, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
        view = memoryview(data)
        while view:
            view = view[output.write(view) :]

    worker = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", "VOICE.brain"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def ask(req):
        if req is not None:
            print(json.dumps(req, ensure_ascii=False), file=worker.stdin, flush=True)
        data = worker.stdout.readline()
        if not data:
            raise RuntimeError("HPC 上的 VLA 进程意外退出")
        return json.loads(data)

    scene = None
    session = None
    try:
        send(dict(event="startup", message="正在 HPC 加载 OpenVLA 和 Isaac Sim"))
        from .scene import Scene

        if args.film:
            from .film import FilmPlayer
            from .camera import light

            scene = Scene(args.gui, width=1920)
            light(scene)
            p = FilmPlayer(scene, send, args.speed, 30)
        else:
            scene = Scene(args.gui)
            p = Player(scene, send, args.speed, args.fps)
        model = ask(None)
        send(dict(event="loaded", **model, speed=args.speed, paths=len(p.index)))
        session = Session(send, p, ask)
        p.overview()
        session.ready()
        # GUI updates do not advance recorded joint time during a hold.
        requests = Queue()

        def receive():
            for line in sys.stdin:
                requests.put(line)
            requests.put(None)

        threading.Thread(target=receive, daemon=True).start()
        while scene.app.is_running():
            try:
                line = requests.get(timeout=0.05 if args.gui else 2)
            except Empty:
                if args.gui:
                    scene.app.update()
                continue
            if not line:
                break
            cmd = json.loads(line)
            if cmd.get("quit"):
                break
            session.receive(cmd)
    except BrokenPipeError:
        pass
    except Exception as exc:
        traceback.print_exc()
        send(dict(event="error", message=str(exc)[:250]))
        raise
    finally:
        if session:
            session.tmp.cleanup()
        worker.stdin.close()
        try:
            worker.wait(6)
        except subprocess.TimeoutExpired:
            worker.terminate()
            worker.wait(5)
        if scene:
            scene.close()


if __name__ == "__main__":
    main()
