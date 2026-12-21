"""Regression checks for the current shelf and strict playback gate."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from IK_controller.collision_model import CollisionModel
from IK_controller.fine_books import BookGuard, LINKS, CLEAR
from IK_controller.swept_books import certify
from .tracks import Track, OriginalTrack, scene_files, verified_index, BANK


class StrictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = CollisionModel(scene_files()[0])

    def tearDown(self):
        self.m.detach_book()

    def test_held_target_cannot_hit_link2(self):
        old = OriginalTrack("object_038")
        new = Track(old.name)
        self.assertEqual(set(self.m.book_guard.counts), set(LINKS))
        self.assertNotIn("finger_left", LINKS)
        self.assertIn("gripper", LINKS)
        m = self.m
        poses = old.poses.copy()
        poses[:, 2, 3] -= 1.03
        q = old.q[:, :8]
        d = m.book_arm_clearance(q, old.name, poses)
        i = int(d.argmin())
        self.assertLess(d[i], -0.01)
        m.attach_book(old.name, np.linalg.inv(m.transforms(q[i])["gripper"][0]) @ poses[i])
        self.assertLess(m.clearance_components(q[i], old.name)[1], -0.04)
        with self.assertRaisesRegex(RuntimeError, "link2"):
            m.require_book_clearance(q[i])
        m.detach_book()
        poses = new.poses.copy()
        poses[:, 2, 3] -= 1.03
        self.assertGreater(m.book_arm_clearance(new.q[:, :8], new.name, poses).min(), 0.026)

    def test_midsegment_crossing(self):
        arm = self.m.transforms(np.zeros((2, 8)))
        gd = BookGuard({"moving": dict(width=0.04, depth=0.05, height=0.16)})
        book = np.tile(np.eye(4), (2, 1, 1))
        book[0, 0, 3] = -0.85
        book[1, 0, 3] = 0.85
        world = {"moving": book[0]}
        self.assertTrue((gd.check(arm, world, "moving", book)[:, 0] > CLEAR).all())
        result = certify(
            gd, self.m.transforms, world, np.zeros((8, 7)), "moving", np.zeros((2, 8)), book, max_depth=6
        )
        self.assertFalse(result["ok"])
        self.assertGreater(result["subdivisions"], 0)

    def test_paused_and_stale_files_blocked(self):
        idx = verified_index()
        self.assertEqual(set(idx["paused"]), {f"object_{n:03}" for n in [12, 13, 35, 49, 84, 107]})
        for k in idx["paused"]:
            with self.assertRaises(ValueError):
                Track(k)
        with tempfile.TemporaryDirectory() as folder, patch("VOICE.tracks.BANK", Path(folder)):
            (Path(folder) / "index.json").write_bytes((BANK / "index.json").read_bytes())
            (Path(folder) / "object_038.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "数据校验失败"):
                Track("object_038")
            (Path(folder) / "index.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "索引"):
                Track("object_038")

    def test_shortcuts_keep_contact_and_approval(self):
        base = Path(__file__).parent / "reports" / "clearance" / "baseline" / "candidate"
        for k in verified_index()["tracks"]:
            t = Track(k)
            with np.load(base / (k + ".npz"), allow_pickle=False) as old:
                i, j = int(old["aim"]), t.aim
                b = int(np.flatnonzero(old["stages"] >= 9)[0])
                end = int(np.flatnonzero(t.stages >= 9)[0])
                for field in ["q", "poses"]:
                    np.testing.assert_allclose(
                        getattr(t, field)[j:end], old[field][i:b], atol=1e-10, rtol=0
                    )
                    np.testing.assert_allclose(getattr(t, field)[-1], old[field][-1], atol=1e-10, rtol=0)
                self.assertLess(t.end, old["t"][-1])
                a, b = [abs(np.diff(q, axis=0)).sum(axis=0) for q in (t.q, old["q"])]
                self.assertLessEqual(a[1:7].sum(), b[1:7].sum() + 1.0e-6)
                self.assertLessEqual(a[0], b[0] + 1.0e-6)
                self.assertLessEqual(a[7:].sum(), b[7:].sum() + 1.0e-6)
