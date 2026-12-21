"""Exercise temporary sampling holds without touching any user's live book list."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from IK_controller.book_sampling import BookSampling, no_path, sampling_objects


class SamplingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.scene = dict(objects=[
            dict(name="book", kind="book", book_id="1", title="甲", position=[.1, .2, .3]),
            dict(name="neighbor", kind="book", book_id="2", title="乙", position=[.1, .3, .3]),
            dict(name="fixed", kind="book", graspable=False),
            dict(name="box", kind="obstacle"),
        ])
        self.pool = BookSampling(self.scene, self.directory)

    def failure(self, n, **changes):
        row = dict(target_id="book", status="control_failure", success=False, failure_stage="align",
                   failure_reason="ValueError: align 候选搜索超过时间上限", episode_json=str(n))
        row.update(changes)
        return row

    def test_deduplication_and_collision_scene_unchanged(self):
        original = deepcopy(self.scene)
        for n in [1, 1, 2]:
            self.assertFalse(self.pool.update([self.failure(n)])["temporary_decorations"])
        record = self.pool.update([self.failure(3)])
        self.assertEqual(record["sampleable_targets"], ["neighbor"])
        self.assertEqual(record["temporary_decorations"], ["book"])
        objects = sampling_objects(self.scene, self.directory)
        self.assertEqual(len(objects), len(original["objects"]))
        self.assertFalse(objects[0]["graspable"])
        self.assertTrue(objects[0]["temporary_decoration"])
        self.assertEqual(objects[0]["position"], original["objects"][0]["position"])
        self.assertEqual(self.scene, original)
        self.assertEqual(BookSampling(self.scene, self.directory).snapshot(), record)

    def test_never_penalize_non_path_failures(self):
        for status in ("timeout", "out_of_scope", "process_failure"):
            self.assertFalse(no_path(self.failure(0, status=status)))
        for error in ("TypeError: 没有满足规定的路径", "相机没有找到目标路径", "雷达未测到书厚",
                      "视觉全流程验收未通过", "等待超时", "滚动规划在 125 个周期内未收敛"):
            self.assertFalse(no_path(self.failure(0, failure_reason=error)))
        self.assertTrue(no_path(self.failure(0, failure_reason="三维抽书未找到满足碰撞和工作空间约束的路径",
                                             failure_stage="extract")))
        self.assertFalse(no_path(self.failure(0, failure_stage="confirm_hold")))

    def test_success_and_manual_restore_clear_only_selected_book(self):
        rows = [self.failure(i, target_id=name) for name in ("book", "neighbor") for i in range(3)]
        self.pool.update(rows)
        after = self.pool.update([self.failure(4, status="success", success=True)])
        self.assertEqual(after["sampleable_targets"], ["book"])
        self.assertEqual(self.pool.update(restore=["neighbor"])["books"], {})
        self.assertEqual(self.pool.update([self.failure(5)])["temporary_decorations"], [])

    def test_scope_includes_book_and_neighbor_geometry(self):
        self.pool.update([self.failure(i) for i in range(3)])
        self.scene["book_list"] = "/another/path"
        self.assertEqual(BookSampling(self.scene, self.directory).snapshot()["temporary_decorations"], ["book"])
        for index, key, replacement in [(0, "title", "丙"), (1, "position", [.12, .31, .33])]:
            moved = deepcopy(self.scene)
            moved["objects"][index][key] = replacement
            self.assertFalse(BookSampling(moved, self.directory).snapshot()["temporary_decorations"])

    def test_concurrent_writers_preserve_each_result(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: self.pool.update([self.failure(i)]), range(8)))
        self.assertEqual(len(json.loads(self.pool.path.read_text())["books"]["book"]["failures"]), 8)
