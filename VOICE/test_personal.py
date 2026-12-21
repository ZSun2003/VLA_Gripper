"""Train and exercise the personal profile using temporary synthetic inputs only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from scipy.signal import resample_poly
from .desktop import Desk
from .personal import Personal, pauses, pair
from .audio_io import RATE, HERE, BLOCK, detect
from .speech import waveform
from .patterns import distance, pattern


class Adaptation(TestCase):
    def test_vocabulary(self):
        self.assertEqual(
            pair("帮我拿一下爱因斯坦站", "帮我拿一下爱因斯坦传"), ("爱因斯坦站", "爱因斯坦传")
        )
        self.assertIsNone(pair("不确认", "我确认"))
        self.assertIsNone(pair("确认", "就这个"))
        self.assertIsNone(pair("帮我拿一下白夜行", "帮我拿一下白夜航"))
        self.assertIsNone(pair("不要拿爱因斯坦专", "不要拿爱因斯坦传"))

    def test_gap(self):
        tone = (0.08 * np.sin(2 * np.pi * 190 * np.arange(RATE * 4) / RATE)).astype(np.float32)
        tone[int(0.8 * RATE) : int(1.8 * RATE)] = 0
        tone[int(2.45 * RATE) :] = 0
        timing = pauses(tone)
        self.assertTrue(any(0.96 <= x <= 1.04 for x in timing["gaps"]), timing)
        cfg = dict(channel=1, channels=2, start_dbfs=-43, end_dbfs=-46)
        mic = np.repeat(tone.reshape(-1, BLOCK, 1), 2, axis=2)
        untrained = detect(iter(mic), cfg)
        longer = detect(iter(mic), dict(cfg, pause=1.4))
        self.assertLess(len(untrained), RATE * 1.8)
        self.assertGreater(len(longer), RATE * 3.7)
        print("Gap 1.0 s, baseline and adapted segments:", len(untrained) / RATE, len(longer) / RATE)

    def test_local_only(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            desk = Desk(SimpleNamespace(speed=4, record_only=True, samples_folder=root))

            def sample(k):
                return waveform(HERE / "samples" / (k + ".wav"))

            expected = json.loads((HERE / "samples/expected.json").read_text())
            for index, k in [
                (0, "war"),
                (12, "chuan"),
                (9, "casual"),
                (10, "bio"),
                (13, "murder"),
                (2, "blue"),
            ]:
                x = sample(k)
                if k == "blue":
                    x = np.concatenate(
                        (x[: len(x) // 2], np.zeros(int(1.1 * RATE), np.float32), x[len(x) // 2 :])
                    )
                desk.store_clip(index, x, dict(text=expected[k], command=expected[k], affirmed=False))
                desk.action("mark", index, desk.data["clips"][-1]["file"], expected[k])
            self.assertFalse(desk.personal.profile)
            info = desk.personal.train()
            print("Synthetic profile", info)
            self.assertGreaterEqual(info["tail"], 1.2)
            self.assertGreaterEqual(info["patterns"], 3)
            session = Desk(SimpleNamespace(speed=4, record_only=True, samples_folder=root))
            self.assertEqual(len(session.data["clips"]), 6)
            self.assertEqual(session.personal.describe(), info)
            raw = "帮我拿一下战争与河平"
            source = sample("war")
            noisy = resample_poly(source, 101, 100).astype(np.float32)
            print(
                "Template distances",
                distance(pattern(source), pattern(noisy)),
                distance(pattern(source), pattern(sample("blue"))),
            )
            # Use a small gain change and additive noise; the ASR typo here is injected.
            x = source * 0.73 + np.random.default_rng(73).normal(0, 0.00025, len(source)).astype(
                np.float32
            )
            result = session.personal.apply(x, dict(text=raw, command=raw, affirmed=False))
            self.assertEqual(result["command"], expected["war"], result)
            self.assertEqual(result["source"], "acoustic_template")
            for other in ("确认", "不确认", "等一下", "往右移", "帮我拿一下爱因斯坦传"):
                r = session.personal.apply(x, dict(text=other, command=other, affirmed=False))
                self.assertEqual(r["command"], other)
                self.assertFalse(r["affirmed"])
            with patch(
                "VOICE.personal.embed", return_value=-np.array(session.personal.profile["center"])
            ):
                unknown = session.personal.apply(x, dict(text=raw, command=raw, affirmed=False))
                self.assertEqual(unknown["command"], raw)
            self.assertEqual((root / "personal.json").stat().st_mode & 0o077, 0)
            session.personal.mark(desk.data["clips"][0]["file"], "")
            self.assertFalse(Personal(root).profile)
