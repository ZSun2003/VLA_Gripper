"""Offline checks. Neither microphone nor GPU is opened by these tests."""

from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch, Mock
import numpy as np
from .tracks import BANK, HERE, Track, scene_files
from .speech import decode, waveform, prepare
from .audio_io import detect, BLOCK, CAL
from .server import Player, Session
from .desktop import Desk
from .dialogue import Dialogue
from .lexicon import correct
from VLA.reader_inputs import Shelf, read


class Stub:
    adapter = Path("reader_v6")

    def classify(self, lines):
        return [dict(label="指定目标", score=0.66, margin=0.26) for _ in lines]

    def predict(self, prompt, view, live):
        return dict(prediction={}, raw="", adapter="reader_v6", seconds=0, live=bool(live))


class Checks(unittest.TestCase):
    def setUp(self):
        self.shelf = Shelf(read(scene_files()[0]))
        self.shelf.paused.update({"object_013", "object_049", "object_084", "object_107"})
        self.bot = Dialogue(self.shelf, Stub(), Stub(), random.Random(77))

    def ask(self, text, current=None, affirmed=False):
        return self.bot.handle(dict(text=text, current=current, affirmed=affirmed))

    def test_catalog_speech(self):
        from .curriculum import inventory, as_spoken, changes, TITLE_PRACTICE
        from .catalog import catalog

        self.assertEqual(len(inventory), 103)
        available = {b["id"]: b["title"] for b in catalog()}
        self.assertEqual(len(available), 101)
        for key, b in self.shelf.books.items():
            result = self.ask(correct("帮我拿一下" + as_spoken(b["title"])))
            self.assertEqual(result["target_id"], key if key in available else None, b["title"])
        for key, cmd in TITLE_PRACTICE:
            self.assertEqual(self.ask(correct(cmd))["target_id"], key, cmd)
        for key, c in changes.items():
            self.assertEqual(available[key], c["new"])
            self.assertIsNone(self.ask("帮我拿一下" + as_spoken(c["old"]))["target_id"])
        for heard in ("金瓶梅瓷画", "迈象基地", "太平广济"):
            reply = self.ask(correct("帮我拿一下" + heard))
            self.assertIn("已从当前书目移除", reply["reason"])
            self.assertIsNone(reply["target_id"])
        for line in (
            "三体第二部和第三部",
            "三体第四部",
            "三体二和三体三",
            "毛选第二卷",
            "不要拿三体",
        ):
            self.assertIsNone(self.ask("帮我拿一下" + line)["target_id"], line)

    def test_bank(self):
        index = read(BANK / "index.json")["tracks"]
        self.assertEqual(len(index), 103)
        self.assertEqual(len(index.keys() & self.shelf.books.keys()), 101)
        self.assertEqual(len(self.shelf.paused & index.keys()), 0)
        for k in index:
            t = Track(k)
            self.assertTrue(np.all(np.diff(t.t) > 0))
            self.assertTrue(0 < t.stop < t.end)
            self.assertTrue((abs(t.poses[: t.aim + 1] - t.poses[0]) < 1e-5).all())
            self.assertLessEqual(int(t.stages[t.aim]), 4)
            self.assertTrue((t.stages[t.aim + 1 :] >= 5).any())
            for at, i in ((0, 0), (t.stop, t.aim), (t.end, -1)):
                q, pose, _ = t.sample(at)
                np.testing.assert_allclose(q, t.q[i], atol=1e-7)
                np.testing.assert_allclose(pose, t.poses[i], atol=1e-6)
            h = self.shelf.books[t.name]["height"]
            self.assertAlmostEqual(
                1000 * np.linalg.norm(pose[:3, 3] + pose[:3, 2] * h / 2 - [0.6, 0, 1.5]),
                t.info["error_mm"],
                places=3,
            )
            if t.info["source"]:
                prev = Track(t.info["source"])
                np.testing.assert_allclose(prev.q[prev.aim], t.q[0], atol=1e-6)

    def test_ignore(self):
        for text in [
            "今天天气很好",
            "哎呀",
            "哈哈哈",
            "今晚吃什么",
            "爱因斯坦传很棒啊",
            "我昨天看完了战争与和平",
            "你刚才说确认抓取",
            "你喜欢白夜行吗",
            "帮我拿杯咖啡",
            "这本书好看吗",
        ]:
            self.assertEqual(self.ask(text)["op"], "ignore", text)

    def test_no_forged_consent(self):
        book = "object_080"
        for s in ["确认抓取", "就这个", "确认"]:
            self.assertNotEqual(self.ask(s, None, True)["op"], "confirm_grasp")
            self.assertNotEqual(self.ask(s, book, False)["op"], "confirm_grasp")
            self.assertEqual(self.ask(s, book, True)["op"], "confirm_grasp")
        for s in [
            "哎呀确认",
            "今天没有确认",
            "往左移然后确认",
            "先别确认",
            "不确认",
            "还没确认",
            "你说确认",
            "你可以拿了吧",
            "他刚才说确认抓取",
            "不想要这本了",
        ]:
            self.assertNotEqual(self.ask(s, book, True)["op"], "confirm_grasp", s)
        self.assertNotEqual(self.ask("确认", book, True)["op"], "confirm_grasp")
        self.assertEqual(self.ask("往左移", book)["op"], "adjust_target")

    def test_variety(self):
        r = self.ask("帮我随便拿一本传记类作品下来")
        picks = []
        for _ in range(8):
            self.assertEqual(r["op"], "approach")
            self.assertEqual(r["intent"]["category"], "人物传记")
            self.assertNotEqual(r["target_id"], "object_078")
            picks.append(r["target_id"])
            r = self.ask("换一本吧", picks[-1])
        self.assertEqual(len(set(picks)), 8)
        self.assertEqual(self.ask("有没有适合推理迷的书")["intent"]["category"], "推理悬疑")
        self.assertEqual(self.ask("那本爱因斯坦传很不错啊帮我拿下来看看")["target_id"], "object_083")
        self.assertEqual(self.ask("哈哈哈帮我拿一下战争与和平")["target_id"], "object_080")

    def test_unavailable(self):
        self.shelf.paused.add("object_083")
        self.assertEqual(self.ask("帮我拿一下爱因斯坦传")["op"], "request_clarification")
        self.assertEqual(self.ask("帮我拿一下辞源核战争与和平")["op"], "request_clarification")
        self.assertEqual(self.ask("有没有养花方面的书")["op"], "request_clarification")
        for _ in range(30):
            self.assertNotIn(self.ask("随便帮我拿一本书")["target_id"], self.shelf.paused)

    def test_expired_ticket(self):
        send, brain = Mock(), Mock()
        p = SimpleNamespace(current=None, finished=False, frame=1)
        session = Session(send, p, brain)
        try:
            session.ready()
            old = session.ticket
            session.ready()
            session.receive(dict(text="确认", ticket=old, affirmed=True))
            self.assertEqual(send.call_args.args[0]["event"], "stale")
            brain.assert_not_called()
        finally:
            session.tmp.cleanup()

    def test_wrong_target(self):
        player = Player(Mock(), Mock())
        t = Track("object_080")
        player.stack = [t]
        self.assertRaises(ValueError, player.play, t, t.stop, t.end, "present")
        self.assertRaises(ValueError, player.act, "confirm_grasp", "object_081")
        self.assertRaises(ValueError, player.act, "adjust_target", "object_071")

    def test_reapproach(self):
        scene = Mock()
        p = Player(scene, Mock())
        p.play = Mock()
        p.frame_at = Mock()
        p.overview = Mock()
        p.stack = [Track("object_080")]
        dest = p.shelf.neighbor("object_080", 1)
        scene.world.return_value = Track(dest).poses[0]
        p.act("adjust_target", dest)
        self.assertEqual([c.args[-1] for c in p.play.call_args_list], ["retreat", "approach"])
        self.assertEqual(p.current, dest)
        self.assertIsNone(p.approved)

    def test_polyphones(self):
        from .pronunciation import pronunciation, TITLES, spoken

        for t in TITLES:
            self.assertEqual(correct(t), t)
            if t.endswith("传"):
                self.assertEqual(pronunciation(t)[-1], "zhuan4", t)
        for sentence, expected in [
            ("白夜行传给我", "白夜xing2chuan2给我"),
            ("看完传记传给你", "看完zhuan4记chuan2给你"),
            ("还没看完无人生还", "hai2没看完无人生huan2"),
            ("从右数第三本数学书", "从右shu3第三本shu4学书"),
            ("第三卷卷起来", "第三juan4juan3起来"),
            ("银行第一行", "银hang2第一hang2"),
            ("重新称重看重量", "chong2新称重看zhong4量"),
            ("音乐和快乐", "音yue4和快le4"),
        ]:
            self.assertEqual(spoken(sentence), expected)
        for src, dest in [
            ("帮我拿爱因斯坦专", "帮我拿爱因斯坦传"),
            ("那本爱印斯坦砖很不错啊", "那本爱因斯坦传很不错啊"),
            ("给我一本专辑类作品", "给我一本传记类作品"),
            ("帮我找本数学书", "帮我找本数学书"),
            ("把第三卷卷起来", "把第三卷卷起来"),
            ("播放音乐专辑", "播放音乐专辑"),
            ("还没确认", "还没确认"),
        ]:
            self.assertEqual(correct(src), dest)

    def test_compound_control(self):
        for text in ["能不能把白夜行拿过来", "把白夜行传给我"]:
            self.assertEqual(self.ask(text)["target_id"], "object_071")
        for text in ["帮我拿一本传记类都停下来", "停下来", "还没确认", "还没看完无人生还"]:
            self.assertIsNone(self.ask(text)["target_id"])

    def test_audio(self):
        cal = read(CAL)
        self.assertIsNone(prepare(np.zeros(16000)))
        mic = np.zeros((100, BLOCK, cal["channels"]), np.float32)
        self.assertIsNone(detect(iter(mic), cal))
        mic[4:22, :, 1] = 0.1
        self.assertIsNotNone(detect(iter(mic), cal))
        self.assertIsNone(detect(iter(mic), cal, active=lambda: False))
        m = Mock()
        m.transcribe.side_effect = [dict(text=s, seconds=0.6) for s in ("确认", "不确认")]
        self.assertFalse(decode(m, np.ones(14000, np.float32))["affirmed"])
        self.assertEqual(correct("还没确认"), "还没确认")
        self.assertEqual(correct("帮我拿一本专辑类作品"), "帮我拿一本传记类作品")

    def test_replay(self):
        from .playback import internal_sink

        def node(n, kind, label):
            return {
                "id": n,
                "info": {
                    "props": {
                        "media.class": "Audio/Sink",
                        "node.name": "alsa_output." + kind,
                        "node.description": label,
                    }
                },
            }

        nodes = [
            node(82, "usb-array.analog-stereo", "reSpeaker"),
            node(58, "pci-1", "HDMI"),
            node(59, "pci-2", "Speaker + Headphones"),
        ]
        self.assertEqual(internal_sink(nodes)[0], 59)
        self.assertRaises(ValueError, internal_sink, nodes[:2])
        with tempfile.TemporaryDirectory() as root:
            desk = Desk(SimpleNamespace(record_only=True, speed=4, samples_folder=Path(root)))
            desk.asr = Mock()
            desk.store_clip(0, waveform(HERE / "samples/war.wav"), dict(text="示例"))
            key = desk.data["clips"][0]["file"]
            self.assertRaises(ValueError, desk.action, "replay", 0, "../../outside")
            desk.busy = True
            self.assertRaises(ValueError, desk.action, "replay", 0, key)
            desk.busy = False
            with patch("VOICE.desktop.play") as play, patch("VOICE.desktop.threading.Thread"):
                play.return_value.poll.return_value = None
                desk.action("replay", 0, key, volume=40)
                play.assert_called_once_with(desk.files[key], 40)
                self.assertEqual(desk.data["playing"], key)
                desk.action("record", 0)
                play.return_value.terminate.assert_called_once()
                self.assertIsNone(desk.data["playing"])

    def test_recordings_are_local(self):
        with tempfile.TemporaryDirectory() as root:
            desk = Desk(SimpleNamespace(record_only=True, speed=4, samples_folder=Path(root)))
            desk.file_dir = Path(root) / "test"
            desk.asr = Mock()
            desk.remote = Mock()
            self.assertFalse(desk.busy or desk.arm or desk.file_dir.exists())
            a = waveform(HERE / "samples/war.wav")
            desk.asr.transcribe.return_value = dict(
                text="帮我拿一下战争与和平", seconds=len(a) / 16000
            )
            with patch("VOICE.desktop.listen", return_value=a):
                desk.take(0, None, desk.generation)
                desk.take(0, None, desk.generation - 1)
            desk.remote.send.assert_not_called()
            meta = desk.file_dir / "manifest.jsonl"
            clip = desk.file_dir / json.loads(meta.read_text())["file"]
            np.testing.assert_allclose(a, waveform(clip), atol=1 / 32768)
            for path in [desk.file_dir, meta, clip]:
                self.assertEqual(path.stat().st_mode & 0o077, 0)


if __name__ == "__main__":
    unittest.main()
