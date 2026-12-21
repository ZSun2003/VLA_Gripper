"""Local-only console. Remote sessions receive text and a gate ticket, never mic audio."""

from argparse import ArgumentParser
import base64
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from .audio_io import HERE, CAL, listen, save, device
from .speech import Mandarin, decode
from .link import Remote
from .playback import play

from .curriculum import FRONT, FRONT_GROUP, PROMPTS, SECTIONS, TITLE_GROUP, TITLE_PRACTICE, hint
from .personal import Personal, archive, pauses, annotation, HOME

STAGE_LABEL = {
    "raise": "抬升",
    "align": "对齐",
    "preclose": "调整开度",
    "move_to_aim": "接近书本",
    "confirm_hold": "等候确认",
    "insert": "插入",
    "close": "夹紧",
    "extract": "离架",
    "adjust_target": "左右微调",
    "prepare_presentation": "收臂",
    "rotate_to_user": "转身",
    "lower_to_1500": "调整高度",
    "extend_to_user": "递书",
}


class Desk:
    showcase = False
    console = "console.html"

    def __init__(self, args):
        self.args = args
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.asr = None
        self.ticket = None
        self.arm = False
        self.generation = 0
        self.remote = None
        self.busy = False
        self.frame = None
        self.playback = None
        self.personal = Personal(getattr(args, "samples_folder", HOME))
        self.files, existing = archive(self.personal.folder)
        self.file_dir = self.personal.folder / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
        )
        self.data = dict(
            record_only=args.record_only,
            speed=args.speed,
            phase="offline" if args.record_only else "loading",
            asr=False,
            mic="off",
            playing=None,
            status="加载本地中文识别",
            error="",
            message="",
            label="",
            book=None,
            stage="",
            frame=0,
            ratio=0,
            history=[],
            prompts=PROMPTS,
            sections=SECTIONS,
            title_group=TITLE_GROUP,
            front_group=FRONT_GROUP,
            front_start=SECTIONS.index(FRONT_GROUP),
            front_points=[[x/2560, y/1440] for _, x, y, _ in FRONT],
            hints=[hint(i) for i in range(len(PROMPTS))],
            clips=existing,
            profile=self.personal.describe(),
            learning="",
            record=None,
            hpc=False,
        )
        for r in self.data["clips"]:
            r["verified"] = self.personal.labels.get(r["file"], "")
            if r["verified"]:
                r["reading"] = annotation(r["verified"])

    def update(self, **attrs):
        with self.lock:
            self.data.update(attrs)

    def snapshot(self):
        with self.lock:
            return json.dumps(
                dict(self.data, armed=self.arm, can_speak=bool(self.ticket), busy=self.busy),
                ensure_ascii=False,
            ).encode()

    def log(self, text, agent=False):
        with self.lock:
            self.data["history"] = (self.data["history"] + [dict(agent=agent, text=text)])[-24:]

    def disarm(self):
        with self.lock:
            self.arm = False
            self.generation += 1
            self.update(mic="off")

    def load(self):
        try:
            self.asr = Mandarin()
            self.update(status="中文识别已就绪")
            if not CAL.exists():
                raise RuntimeError("请先执行 ./VOICE/start.sh calibrate")
            card, _ = device()
            self.update(device=card, asr=True)
        except Exception as e:
            self.update(error=str(e)[:180])

    def worker(self):
        try:
            self.remote = Remote(self.args.speed, self.args.fps, self.args.gui, showcase=self.showcase)
            for msg in self.remote.messages():
                if self.quit.is_set():
                    break
                self.on_event(msg)
            if not self.quit.is_set():
                raise RuntimeError("HPC 已断开，请重启控制台")
        except Exception as e:
            if self.quit.is_set():
                return
            self.disarm()
            self.ticket = None
            self.update(
                phase="offline",
                hpc=False,
                error="远端连接中断，请检查 SSH 和 VOICE/reports/remote-*.log。" + type(e).__name__,
            )
            print("HPC connection stopped", type(e).__name__, file=sys.stderr)
        finally:
            if self.remote and not self.quit.is_set():
                self.remote.close()

    def on_event(self, msg):
        event = msg["event"]
        with self.lock:
            if event == "frame":
                self.frame = base64.b64decode(msg["jpeg"])
                self.update(
                    frame=msg["number"],
                    stage=STAGE_LABEL.get(msg["stage"], ""),
                    ratio=msg["at"] / max(msg["duration"], 0.01),
                )
            elif event == "startup":
                self.update(message=msg["message"])
            elif event == "loaded":
                self.update(hpc=True, model=msg["model"])
            elif event == "motion":
                title = {
                    "approach": "前往目标",
                    "shift": "移动到相邻书本",
                    "retreat": "沿原路退回",
                    "present": "已批准，正在递书",
                }[msg["mode"]]
                self.update(phase="playing", label=msg["label"], book=msg["book"], message=title)
            elif event == "decision":
                self.update(inference=msg["seconds"])
                info = msg.get("intent") or {}
                if msg["op"] == "ignore":
                    # Do not keep unrelated speech in the transcript.
                    if self.data["history"] and not self.data["history"][-1]["agent"]:
                        self.data["history"].pop()
                if info.get("category") and msg["op"] == "approach":
                    self.log(
                        f"从{info['candidate_count']}本可选书中按{info['category']}挑选。可以说“换一本”。",
                        True,
                    )
                if msg["op"] == "reset":
                    self.disarm()
                    self.log("已取消，本次不会抓取。", True)
                elif msg["op"] == "request_clarification":
                    choices = "、".join(msg["candidates"]) if len(msg["candidates"]) > 1 else ""
                    self.log((msg["reason"] or "请补充说明。") + choices, True)
            elif event == "delivered":
                self.disarm()
                self.log(f"递书完成，书心误差 {msg['center_error_mm']:.2f} mm。", True)
            elif event == "ready":
                self.ticket = msg["ticket"]
                self.update(pointer=msg.get("pointer"))
                phase = msg["state"]
                if phase == "held":
                    info = "请确认、左右微调或取消"
                    if not msg["reason"]:
                        self.log("已对准" + msg["label"] + "，请确认。", True)
                elif phase == "done":
                    info = "递书完成，可以发起下一次任务"
                else:
                    info = "请说书名或书架位置"
                self.update(
                    phase=phase,
                    message=msg["reason"] or info,
                    label=msg["label"] or (self.data["label"] if phase == "done" else ""),
                    book=msg["book"],
                    mic="off",
                )
                self.maybe_listen()
            elif event == "stale":
                self.disarm()
                self.update(error="输入已过期，已暂停语音。请重新启动控制台。")

    def maybe_listen(self):
        with self.lock:
            if self.arm and self.ticket and not self.busy and self.asr:
                self.begin(None)

    def begin(self, record):
        with self.lock:
            if self.busy or not self.asr:
                raise ValueError("识别尚未就绪或录音进行中")
            if record is not None:
                if type(record) != int or not 0 <= record < len(PROMPTS):
                    raise ValueError("无效样本序号")
                if self.data["phase"] in {"held", "playing", "thinking"}:
                    raise ValueError("请先结束当前取书任务再录制样本")
                self.disarm()
            elif not self.ticket:
                raise ValueError("请等待仿真到位")
            self.stop_playback()
            self.generation += 1
            self.busy = True
            self.update(record=record, mic="opening", error="")
            threading.Thread(
                target=self.take, args=(record, self.ticket, self.generation), daemon=True
            ).start()

    def take(self, record, ticket, generation):
        def active():
            return (
                not self.quit.is_set()
                and self.generation == generation
                and (record is not None or ticket == self.ticket)
            )

        def indicate(state):
            if active():
                self.update(mic=state)

        try:
            pause = (
                2.45
                if record is not None
                else max(
                    self.personal.profile.get("tail", 0.8), 1.15 if self.data["phase"] == "held" else 0.8
                )
            )
            if self.showcase:
                pause = max(pause, 1.65 if self.data["step"] == 0 else 1.25)
            x = listen(active, indicate, timeout=20 if record is not None else 30, pause=pause)
            if not active():
                return
            if x is None:
                self.disarm()
                self.update(error="没有检测到清晰语音，麦克风已关闭，请重新开始。")
                return
            indicate("decoding")
            result = decode(self.asr, x, timing=record is not None)
            if record is None:
                result = self.personal.apply(x, result, self.asr)
            with self.lock:
                if not active():
                    return
                if record is not None:
                    self.store_clip(record, x, result)
                    return
                if self.showcase:
                    self.accept_demo(x, result, ticket)
                    return
                if self.data["phase"] == "held" and not result["affirmed"]:
                    if result["text"] in {"就是他", "就是她", "没错就是他", "没错就是她"}:
                        self.log("确认用语有歧义，保持暂停。请单独说“确认抓取”或“就这个”。", True)
                        self.update(message="等待确认，请说“确认抓取”或“就这个”")
                        return
                if not result["command"]:
                    self.disarm()
                    self.update(error="未听清中文，请点击重新说话。")
                    return
                correction = {"name_retry": "书名复核 · ", "repeat_retry": "停顿复核 · "}
                self.log(
                    (
                        correction.get(result.get("source"), "个人纠错 · ")
                        if result.get("learned")
                        else ""
                    )
                    + result["text"]
                    + (" → " + result["command"] if result["text"] != result["command"] else "")
                )
                self.ticket = None
                self.update(phase="thinking", message="OpenVLA 正在定位", asr_ms=result["asr_ms"])
                self.remote.send(ticket=ticket, text=result["command"], affirmed=result["affirmed"])
        except Exception as e:
            self.disarm()
            self.update(error=str(e)[:180])
        finally:
            with self.lock:
                self.busy = False
                self.update(record=None, mic="off")
                self.maybe_listen()

    def store_clip(self, index, audio, result):
        self.file_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        name = f"{index + 1:02d}_{datetime.now():%H%M%S_%f}.wav"
        save(self.file_dir / name, audio)
        entry = dict(file=name, index=index, prompt=PROMPTS[index], timing=pauses(audio), **result)
        if SECTIONS[index] == FRONT_GROUP:
            entry["prompt_target"] = f"object_{FRONT[index - SECTIONS.index(FRONT_GROUP)][0]:03}"
        if SECTIONS[index] == TITLE_GROUP:
            entry["prompt_target"] = TITLE_PRACTICE[index - SECTIONS.index(TITLE_GROUP)][0]
        with (self.file_dir / "manifest.jsonl").open("a") as out:
            print(json.dumps(entry, ensure_ascii=False), file=out)
        (self.file_dir / "manifest.jsonl").chmod(0o600)
        key = self.file_dir.name + "__" + name
        self.files[key] = self.file_dir / name
        self.data["clips"].append(dict(entry, file=key, verified=""))

    def fit(self):
        try:
            profile = self.personal.train(lambda i, n: self.update(learning=f"正在学习第 {i} / {n} 条"))
            self.update(profile=profile)
        except Exception as exc:
            self.update(error=str(exc)[:160])
        finally:
            with self.lock:
                self.busy = False
                self.update(learning="")

    def stop_playback(self):
        with self.lock:
            proc = self.playback
            self.playback = None
            self.update(playing=None)
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def wait_playback(self, proc):
        try:
            failed = proc.wait(timeout=20) != 0
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            failed = True
        with self.lock:
            if self.playback is proc:
                self.playback = None
                self.update(playing=None)
                if failed:
                    self.update(error="回放失败，请检查电脑扬声器连接。")

    def action(self, op, index, key=None, text=None, volume=40):
        with self.lock:
            if op == "replay":
                if self.busy or self.arm or self.data["phase"] in {"playing", "thinking"} or (
                    self.data["phase"] == "held" and not self.showcase
                ):
                    raise ValueError("请先停止收音或等待任务完成")
                if (
                    not isinstance(key, str)
                    or key not in self.files
                    or not any(
                        row["file"] == key and row["index"] == index for row in self.data["clips"]
                    )
                ):
                    raise ValueError("请先选择已有的录音")
                self.stop_playback()
                self.playback = play(self.files[key], volume)
                self.update(playing=key, error="")
                threading.Thread(target=self.wait_playback, args=(self.playback,), daemon=True).start()
            elif op == "stop_replay":
                self.stop_playback()
            elif op in ("mark", "fit"):
                if self.busy or self.arm or self.data["phase"] in {"held", "playing", "thinking"}:
                    raise ValueError("请等待任务完成再编辑样本")
                self.update(error="")
                if op == "mark":
                    row = next(
                        (r for r in self.data["clips"] if r["file"] == key and r["index"] == index), None
                    )
                    if row is None:
                        raise ValueError("请先录音")
                    self.personal.mark(key, text)
                    row.update(verified=text.strip(), reading=annotation(text) if text else "")
                    self.update(profile=self.personal.describe())
                else:
                    self.busy = True
                    self.update(learning="启动本地声线学习")
                    threading.Thread(target=self.fit, daemon=True).start()
            elif op == "stop":
                self.stop_playback()
                self.disarm()
            elif op == "record":
                self.begin(index)
            elif op == "start":
                if not self.ticket or self.busy or not self.asr or not self.data["hpc"]:
                    raise ValueError("请稍候")
                self.arm = True
                self.maybe_listen()
            elif op == "reset":
                if not self.ticket or self.data["record"] is not None:
                    raise ValueError("请等待停靠")
                self.disarm()
                old = self.ticket
                self.ticket = None
                self.update(phase="thinking", message="正在复位")
                self.remote.send(ticket=old, reset=True)
            elif op == "exit":
                self.stop_playback()
                self.disarm()
                self.quit.set()
            else:
                raise ValueError("无效操作")


def main(desk_class=Desk):
    parser = ArgumentParser()
    parser.add_argument("--record-only", action="store_true")
    parser.add_argument("--front", action="store_true", help="只录音，正面书架方位与颜色练习")
    parser.add_argument("--titles", action="store_true", help="只录音，补录新书名和分卷读法")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--review-latest", action="store_true", help="打开最后一条已保存的录音")
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if args.front or args.titles:
        args.record_only = True
    if desk_class.showcase and args.record_only:
        parser.error("语音演示需要连接仿真")
    if not (1 <= args.speed <= 32 and 3 <= args.fps <= 24):
        parser.error("速度应为 1 至 32，帧率应为 3 至 24")
    os.umask(0o077)
    desk = desk_class(args)
    prefix = "/" + secrets.token_urlsafe(24) + "/"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def do_GET(self):
            if not self.path.startswith(prefix):
                return self.reply(b"{}", status=404)
            path = self.path[len(prefix) :].split("?")[0]
            if not path:
                return self.reply((HERE / desk.console).read_bytes(), "text/html; charset=utf-8")
            if path == "state":
                return self.reply(desk.snapshot())
            if path == "front.png":
                from VLA.reader_inputs import ROOT, manifest_default, verify_views

                folder = ROOT / "shelf_views"
                try:
                    verify_views(manifest_default(), folder)
                    return self.reply((folder / "top_east_rgb.png").read_bytes(), "image/png")
                except (OSError, ValueError, KeyError):
                    return self.reply(b"{}", status=409)
            if path == "frame" and desk.frame:
                return self.reply(desk.frame, "image/jpeg")
            if path.startswith("clip/") and path[5:] in desk.files:
                return self.reply(desk.files[path[5:]].read_bytes(), "audio/wav")
            return self.reply(b"{}", status=404)

        def do_POST(self):
            if (
                self.path != prefix + "control"
                or self.headers.get("Origin") != origin
                or self.headers.get("Content-Type") != "application/json"
                or self.headers.get("Host") != self.server.server_name_url
            ):
                return self.reply(b"{}", status=403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("输入过长")
                obj = json.loads(self.rfile.read(size))
                desk.action(
                    obj.get("op"),
                    obj.get("index"),
                    obj.get("key"),
                    obj.get("text"),
                    obj.get("volume", 40),
                )
                self.reply(b'{"ok":true}')
            except (ValueError, AttributeError) as exc:
                self.reply(json.dumps({"error": str(exc)}).encode(), status=400)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as http:
        http.server_name_url = "127.0.0.1:" + str(http.server_port)
        origin = "http://" + http.server_name_url
        url = origin + prefix
        print("本地控制台", url, flush=True)
        threading.Thread(target=desk.load, daemon=True).start()
        if not args.record_only:
            threading.Thread(target=desk.worker, daemon=True).start()
        if not args.no_open:
            page = url + "#latest" if args.review_latest and args.record_only else url
            if args.front:
                page = url + "#front"
            elif args.titles:
                page = url + "#titles"
            threading.Thread(target=webbrowser.open, args=(page,), daemon=True).start()
        http.timeout = 0.5
        try:
            while not desk.quit.is_set():
                http.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            desk.quit.set()
            desk.stop_playback()
            desk.disarm()
            if desk.remote:
                desk.remote.close()


if __name__ == "__main__":
    main()
