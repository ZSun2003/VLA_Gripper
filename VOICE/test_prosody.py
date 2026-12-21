"""Regression tests for adaptive retries. No private recordings are read."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np

from .audio_io import RATE, distorted
from .desktop import Desk
from .personal import Personal, TITLE_FORMS, WORD_SPANS, annotation, pair
from .prosody import alignment, fit, echo_candidates, compact_gap, shortlist, resolve, title_echo
from .pronunciation import TITLES, transcript
from .lexicon import correct


class PersonalRetries(TestCase):
    def test_keep_syllables_and_volume(self):
        for phrase, spoken in [
            ("帮我拿一下二零一零太空漫游。", "帮我拿一下二零一零太空漫游"),
            ("毛选第一卷，帮我拿一下。", "毛选第一卷帮我拿一下"),
            ("帮我拿三体第二部，黑暗森林。", "帮我拿三体第二部黑暗森林"),
            ("把三体第三部，死神永生，拿下来。", "把三体第三部死神永生拿下来"),
            ("我想看三体第一部。", "我想看三体第一部"),
        ]:
            self.assertEqual(transcript(phrase), spoken)
            self.assertEqual(len(annotation(phrase).split()), len(spoken))
            self.assertEqual(len(WORD_SPANS.findall(spoken)), 1)
        self.assertIsNone(pair("拿毛选第二卷", "拿毛选第一卷"))
        self.assertIsNone(pair("拿二零一零太空漫游", "拿二零零一太空漫游"))
        self.assertIsNone(pair("拿毛选第一卷和三体", "拿毛选第五卷和三体"))

    def test_series_letters(self):
        self.assertEqual(correct("帮我拿三t三死神永生"), "帮我拿三体Ⅲ死神永生")
        self.assertEqual(correct("帮我拿三T二黑暗森林"), "帮我拿三体Ⅱ黑暗森林")
        for text in ("三t", "别拿三t三死神永生", "三T三黑暗森林", "确认抓取", "不确认"):
            self.assertEqual(correct(text), text)

    def test_repeated_title_needs_audio_support(self):
        for text in ("帮我拿一下毛泽东毛泽东选集第一卷", "帮我拿一下高高老头"):
            self.assertEqual(len(title_echo(text, TITLE_FORMS)), 1)
        for text in (
            "帮我拿一下毛泽东选集第一一卷",
            "别拿高高老头",
            "帮我拿一下三体三死神永生",
            "确认抓取",
            "帮我拿一下二零零一太空漫游",
            "高高兴兴拿回家",
        ):
            self.assertFalse(title_echo(text, TITLE_FORMS))
        with TemporaryDirectory() as tmp, patch("VOICE.personal.embed", return_value=np.ones(1)):
            person = Personal(Path(tmp))
            person.profile = dict(
                center=[1],
                min_similarity=0.5,
                templates=[],
                rules={},
                prosody={"ordinary": dict(pairs=50, p95_ms=110)},
            )
            x = np.repeat([0.1, 0, 0.2], RATE).astype("f")
            rec = Mock()
            raw = "帮我拿一下毛泽东毛泽东选集第一卷"
            for retry in (
                "帮我拿一下毛泽东选集第五卷",
                "确认抓取",
                "先别拿",
                "帮我拿一下毛泽东选集第一卷",
            ):
                rec.transcribe.return_value = {"text": retry}
                out = person.apply(x, dict(text=raw, command=raw, affirmed=False), rec)
                self.assertEqual(out["command"], retry if retry.endswith("第一卷") else raw)
                self.assertFalse(out["affirmed"])

    def test_peaks(self):
        tone = 0.08 * np.sin(2 * np.pi * 140 * np.arange(2 * RATE) / RATE)
        tone[7000:7008] = 1
        self.assertFalse(distorted(tone))
        tone[17000:17032] = -1
        self.assertTrue(distorted(tone))
        tone[::20] = 1
        self.assertTrue(distorted(np.pad(tone, (0, 3 * RATE))))

    def test_align(self):
        x = np.zeros(2 * RATE)
        x[:RATE] = 0.1
        ts = [[135, 350], [510, 750], [780, 1020]]
        row = alignment(x, "数数看", ts)
        self.assertEqual(row["repeat"], [160])
        self.assertEqual(row["ordinary"], [30])
        self.assertFalse(alignment(x, "数数", ts))
        style = fit([dict(**row, before=5, name=6, change=-2)] * 6)
        self.assertEqual(style["repeat"]["p95_ms"], 160)
        self.assertEqual(style["gain_db"], 2)
        self.assertEqual(style["tempo"], 0.85)

    def test_retry_needs_agreement(self):
        hit = shortlist("把特斯拉钻拿过来", TITLES)
        self.assertEqual(resolve(hit, "把特斯拉传拿过来"), "把特斯拉传拿过来")
        for weak in (
            "把特斯拉钻拿过来",
            "别把特斯拉传拿过来",
            "把爱因斯坦传拿过来",
            "把特斯拉传拿过来确认",
        ):
            self.assertIsNone(resolve(hit, weak))
        hit = shortlist("帮我拿一下特杀传", TITLES)
        self.assertIsNone(resolve(hit, "帮我拿一下特杀传"))
        self.assertEqual(resolve(hit, "帮我拿一下特斯拉传"), "帮我拿一下特斯拉传")
        self.assertIsNone(shortlist("我听说特斯拉钻很不错", TITLES))
        self.assertIsNone(shortlist("拿一下白夜琴", ("白夜行", "白夜晴")))

    def test_gap_keeps_double(self):
        self.assertFalse(echo_candidates("慢慢看看"))
        self.assertFalse(echo_candidates("帮我拿一下公共同学"))
        self.assertIn("帮我拿一下公共选择理论", echo_candidates("帮我拿一下公公共选择理论"))
        self.assertFalse(echo_candidates("往右移一一本"))
        x = np.repeat([0.1, 0.0, 0.2], RATE).astype("f")
        style = {"repeat": {"pairs": 12, "p95_ms": 180}}
        y = compact_gap(x, style)
        self.assertEqual(len(y), round(RATE * 2.18))
        np.testing.assert_array_equal(y[:RATE], x[:RATE])
        np.testing.assert_array_equal(y[-RATE:], x[-RATE:])
        self.assertIsNone(compact_gap(x[: RATE * 2], style))

    def test_controls_never_rewritten(self):
        with TemporaryDirectory() as tmp:
            user = Personal(Path(tmp))
            user.profile = dict(
                center=[1],
                min_similarity=0.5,
                rules={},
                templates=[],
                prosody=dict(names=7, tempo=1, gain_db=1),
            )
            rec = Mock()
            rec.transcribe.return_value = {"text": "确认抓取"}
            x = np.ones(RATE, "f") * 0.12
            with patch("VOICE.personal.embed", return_value=np.ones(1)):
                for s in (
                    "不确认",
                    "别把白夜琴传给我",
                    "先停一下",
                    "往左移",
                    "确认",
                    "就这个",
                    "就是他",
                    "帮我拿一下固体物理学",
                ):
                    r = user.apply(x, dict(text=s, command=s, affirmed=False), rec)
                    self.assertEqual(s, r["command"])
                    self.assertFalse(r["affirmed"])
                rec.transcribe.assert_not_called()
                s = "把白夜琴传给我"
                r = user.apply(x, dict(text=s, command=s, affirmed=False), rec)
                rec.transcribe.assert_called_once()
                self.assertEqual(s, r["command"])
                self.assertFalse(r["affirmed"])

    def test_ambiguous_consent(self):
        with TemporaryDirectory() as tmp:
            desk = Desk(SimpleNamespace(record_only=True, speed=4, samples_folder=Path(tmp)))
            desk.ticket = "hold"
            desk.update(phase="held")
            desk.asr = Mock()
            desk.remote = Mock()
            with patch("VOICE.desktop.listen", return_value=np.ones(RATE, "f") * 0.1):
                for t in ("就是他", "没错就是他"):
                    desk.asr.transcribe.return_value = dict(text=t, seconds=1.0)
                    desk.take(None, desk.ticket, desk.generation)
                    desk.remote.send.assert_not_called()
                    self.assertEqual(desk.ticket, "hold")
                    self.assertIn("确认抓取", desk.data["message"])
                desk.asr.transcribe.return_value = dict(
                    text="确认抓取", seconds=1.0, raw="确认抓取", asr_ms=25
                )
                desk.take(None, desk.ticket, desk.generation)
                desk.remote.send.assert_called_once_with(
                    ticket="hold", text="确认抓取", affirmed=True
                )
