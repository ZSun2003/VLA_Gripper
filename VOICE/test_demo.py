"""Offline checks for both demo turns, with no mic, camera or network."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from VLA.reader_inputs import Shelf, read

from .demo import DemoDesk
from .demo_rules import TURNS, recognized
from .demo_shift import load_shift
from .dialogue import Dialogue
from .server import Player, Session
from .test_voice import Stub
from .tracks import Track, scene_files


class DemoChecks(unittest.TestCase):
    def test_ik_continuity(self):
        a, b = Track("object_028"), Track("object_027")
        t = load_shift(a)
        np.testing.assert_array_equal(t.q[0], a.q[a.aim])
        np.testing.assert_array_equal(t.q[t.aim :], b.q[b.aim :])
        np.testing.assert_array_equal(t.poses[t.aim :], b.poses[b.aim :])
        self.assertLess(abs(t.poses[: t.aim + 1] - b.poses[0]).max(), 1e-6)
        self.assertEqual(t.sample(t.stop)[2], "confirm_hold")
        self.assertRaises(ValueError, load_shift, b)

    def test_only_the_requested_utterance(self):
        for i, (line, op, _, _) in enumerate(TURNS):
            r = dict(
                text=line,
                command=line,
                approval_check=line,
                affirmed=op == "confirm_grasp",
            )
            self.assertEqual(recognized(i, r), line)
            for bad in (
                "不确定",
                "确定吗",
                "还没确认",
                "不对，就是这本",
                "他刚才说确定",
                "算了",
                "不是这本往右移一本",
                "我不要泛函分析这本书",
                "确定？",
            ):
                self.assertIsNone(
                    recognized(i, dict(r, text=bad, command=bad, approval_check=bad))
                )
            if op == "confirm_grasp":
                self.assertIsNone(recognized(i, dict(r, affirmed=False)))
                self.assertIsNone(recognized(i, dict(r, approval_check="我不确定")))
                self.assertIsNone(recognized(i, dict(r, text="不能确定")))
                self.assertIsNone(recognized(0, r))

    def test_convention_is_opt_in(self):
        with patch.dict(os.environ, {"VOICE_SHOWCASE": "0"}):
            shelf = Shelf(read(scene_files()[0]))
            bot = Dialogue(shelf, Stub(), Stub())
            self.assertNotEqual(bot.handle(dict(text=TURNS[0][0]))["op"], "approach")
            for text in ("确定", "对的就是这本"):
                self.assertNotEqual(
                    bot.handle(dict(text=text, affirmed=True, current="object_027"))[
                        "op"
                    ],
                    "confirm_grasp",
                )

    @patch.dict(os.environ, {"VOICE_SHOWCASE": "1"})
    def test_server_gates(self):
        p = Player(Mock(), Mock())
        send, brain = Mock(), Mock()
        s = Session(send, p, brain)
        self.addCleanup(s.tmp.cleanup)
        s.ready()
        s.receive(dict(ticket=s.ticket, text="确定", affirmed=True))
        brain.assert_not_called()
        self.assertEqual(s.demo_step, 0)
        brain.return_value = {"op": "approach", "target_id": "object_027"}
        s.receive(dict(ticket=s.ticket, text=TURNS[0][0], affirmed=False))
        self.assertIsNone(p.current)
        self.assertEqual(s.demo_step, 0)
        s.demo_step = 2
        p.stack = [Track("object_027")]
        s.live = ("object_027", "test")
        s.ready()
        s.receive(dict(ticket=s.ticket, text=TURNS[2][0], affirmed=False))
        self.assertIsNone(p.approved)
        self.assertEqual(s.demo_step, 2)

    @patch.dict(os.environ, {"VOICE_SHOWCASE": "1"})
    def test_sequence(self):
        shelf = Shelf(read(scene_files()[0]))
        stub = Stub()
        stub.classify = lambda lines: [
            dict(label="闲聊", score=0.93, margin=0.88) for _ in lines
        ]
        bot = Dialogue(shelf, stub, stub)
        with tempfile.TemporaryDirectory() as path:
            d = DemoDesk(
                SimpleNamespace(
                    record_only=False,
                    speed=4,
                    fps=6,
                    gui=False,
                    samples_folder=Path(path),
                )
            )
            d.remote = Mock()

            def ready(state, book=None):
                d.on_event(
                    dict(
                        event="ready",
                        state=state,
                        book=book,
                        label=book,
                        reason=None,
                        ticket="mock",
                    )
                )

            ready("ready")
            d.accept_demo(
                np.zeros(16000),
                dict(command="确定", text="确定", affirmed=True),
                d.ticket,
            )
            d.remote.send.assert_not_called()
            for i, (line, op, before, book) in enumerate(TURNS):
                self.assertEqual(d.data["step"], i)
                self.assertEqual(d.data["book"], before)
                approve = op == "confirm_grasp"
                d.accept_demo(
                    np.zeros(16000),
                    dict(
                        command=line,
                        text=line,
                        asr_ms=5,
                        affirmed=approve,
                        approval_check=line,
                    ),
                    d.ticket,
                )
                req = d.remote.send.call_args.kwargs
                self.assertEqual(req["text"], line)
                r = bot.handle(dict(req, current=before))
                self.assertEqual((r["op"], r["target_id"]), (op, book))
                d.on_event(
                    dict(
                        event="decision", op=op, book=book, current=before, seconds=0.1
                    )
                )
                for mode in (
                    ["present"]
                    if approve
                    else ["shift"]
                    if i == 1
                    else ["retreat", "approach"]
                    if i == 4
                    else ["approach"]
                ):
                    d.on_event(
                        dict(
                            event="motion",
                            mode=mode,
                            label="测试",
                            book=before if mode == "retreat" else book,
                        )
                    )
                    d.on_event(
                        dict(
                            event="frame",
                            number=10 + i,
                            stage="raise",
                            at=0,
                            duration=1,
                            book=book,
                            jpeg="YWJj",
                        )
                    )
                    d.on_event(dict(event="arrived", at=1, book=book))
                if approve:
                    d.on_event(dict(event="delivered", book=book, center_error_mm=1))
                    ready("done")
                else:
                    ready("held", book)
                self.assertEqual(d.data["step"], i + 1)
            self.assertEqual(len(d.data["completed"]), 6)
            self.assertNotIn("ticket", (d.file_dir / "events.jsonl").read_text())
            d.action("reset", None)
            ready("ready")
            self.assertEqual(d.data["step"], 0)


if __name__ == "__main__":
    unittest.main()
