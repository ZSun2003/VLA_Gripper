"""Manual, one utterance per stop. Only the checked Mandarin text leaves this computer."""

import json
import time
from datetime import datetime

from .audio_io import save
from .demo_rules import TITLES, TURNS, recognized
from .desktop import Desk, main


class DemoDesk(Desk):
    showcase = True
    console = "demo.html"

    def __init__(self, args):
        super().__init__(args)
        self.file_dir = self.file_dir.parent / "demos" / self.file_dir.name
        self.files = {}
        self.pending = None
        self.reset_to = None
        self.moves = []
        self.delivered = None
        self.update(
            prompts=[line for line, *_ in TURNS],
            clips=[],
            step=0,
            heard="",
            last_clip=None,
            sections=[],
            hints=[],
            front_points=[],
            history=[],
            selected="",
            completed=[],
            outcome="",
            decision_ok=False,
            pointer=None,
            attempts=0,
        )

    def write(self, name, **fields):
        self.file_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.file_dir / name).open("a", encoding="utf-8") as f:
            print(
                json.dumps(dict(received_at=time.time(), **fields), ensure_ascii=False),
                file=f,
            )

    def accept_demo(self, audio, result, ticket):
        i = self.data["step"]
        line, op, prior, _ = TURNS[i]
        cmd = recognized(i, result)
        name = f"{i + 1:02}_{datetime.now():%H%M%S_%f}.wav"
        self.file_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        save(self.file_dir / name, audio)
        self.files[name] = self.file_dir / name
        self.data["clips"].append(dict(file=name, index=i))
        self.write(
            "turns.jsonl", index=i, file=name, prompt=line, sent=cmd, recognition=result
        )
        self.update(
            heard=result["text"], last_clip=name, attempts=self.data["attempts"] + 1
        )
        if not cmd:
            self.update(
                error=(
                    "两次识别未能确认这句批准语，已保持暂停。请单独读屏幕上的句子。"
                    if op == "confirm_grasp"
                    else "没听清这句指令，机械臂保持原位。请再读一次。"
                )
            )
            return
        if prior != self.data["book"] or (prior and self.data["phase"] != "held"):
            self.update(error="当前停靠目标与演示不一致，请重新开始本段。")
            return
        self.pending = i
        self.moves = []
        self.delivered = None
        self.ticket = None
        self.update(
            phase="thinking",
            message="正在核对语音与书架位置",
            asr_ms=result["asr_ms"],
            decision_ok=False,
            pointer=None,
        )
        self.remote.send(ticket=ticket, text=cmd, affirmed=result["affirmed"])

    def on_event(self, msg):
        with self.lock:
            event = msg["event"]
            super().on_event(msg)
            if event == "frame":
                # Save exactly what was displayed for a later review, without any SSH tickets.
                if self.pending is not None:
                    folder = self.file_dir / "frames"
                    folder.mkdir(mode=0o700, exist_ok=True)
                    (folder / f"{msg['number']:06d}.jpg").write_bytes(self.frame)
                    self.write(
                        "frames.jsonl",
                        index=self.pending,
                        number=msg["number"],
                        stage=msg["stage"],
                        seconds=msg["at"],
                        book=msg["book"],
                    )
                return
            self.write(
                "events.jsonl", **{k: v for k, v in msg.items() if k != "ticket"}
            )
            if event == "motion":
                self.moves.append(msg["mode"])
                self.update(selected=TITLES.get(msg["book"], ""), pointer=None)
            elif event == "delivered":
                self.delivered = msg["book"]
                self.update(
                    outcome=f"已递出《{TITLES[msg['book']]}》",
                    selected=TITLES[msg["book"]],
                )
            elif event == "decision" and self.pending is not None:
                _, op, prior, target = TURNS[self.pending]
                self.update(
                    decision_ok=(msg["op"], msg["current"], msg["book"])
                    == (op, prior, target)
                )
            elif event == "ready":
                if self.reset_to is not None:
                    self.update(
                        step=self.reset_to,
                        selected="",
                        outcome="",
                        heard="",
                        last_clip=None,
                        completed=self.data["completed"][: self.reset_to],
                        error="",
                    )
                    self.reset_to = None
                elif self.pending is not None:
                    i, self.pending = self.pending, None
                    _, op, prior, target = TURNS[i]
                    done = op == "confirm_grasp"
                    expected = (
                        ["present"]
                        if done
                        else ["shift"]
                        if op == "adjust_target"
                        else ["retreat", "approach"]
                        if prior
                        else ["approach"]
                    )
                    arrived = (
                        (msg["state"] == "done" and self.delivered == target)
                        if done
                        else (msg["state"] == "held" and msg["book"] == target)
                    )
                    if self.data["decision_ok"] and arrived and self.moves == expected:
                        self.update(
                            step=i + 1,
                            completed=self.data["completed"] + [self.data["last_clip"]],
                            selected=TITLES[target],
                            outcome=self.data["outcome"]
                            if done
                            else f"已对准《{TITLES[target]}》",
                            error="",
                        )
                    else:
                        self.update(
                            error=msg.get("reason")
                            or "目标或动作未通过校验，请重新开始本段。"
                        )

    def action(self, op, index, key=None, text=None, volume=40):
        with self.lock:
            i = self.data["step"]
            if op == "record":
                if type(index) is not int or index != i or i >= len(TURNS):
                    raise ValueError("请等待下一句提示")
                if (
                    self.busy
                    or not self.ticket
                    or not self.data["hpc"]
                    or not self.data["asr"]
                    or self.data["book"] != TURNS[i][2]
                    or self.pending is not None
                ):
                    raise ValueError("请等待机械臂到位")
                self.begin(None)
            elif op == "reset":
                if not self.ticket or self.busy or self.pending is not None:
                    raise ValueError("请等待当前动作结束")
                self.reset_to = 3 if 3 <= i < 6 else 0
                self.update(pointer=None)
                super().action(op, None)
            elif op == "replay":
                if not self.ticket or not self.data["clips"]:
                    raise ValueError("请等待本句结束")
                last = self.data["clips"][-1]
                super().action(op, last["index"], last["file"], volume=volume)
            elif op in ("stop", "stop_replay", "exit"):
                super().action(op, None)
            else:
                raise ValueError("请使用演示页的录音按钮")


if __name__ == "__main__":
    main(DemoDesk)
