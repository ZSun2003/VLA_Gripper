"""Tests without GPU for language safety, generation labels, IPC and measured IK poses."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import socket
import unittest

import numpy as np
from IK_controller.Manual_Ctrl import CartesianKinematics
from IK_controller.collision_model import CollisionModel
from IK_controller.episode_geometry import book_episode_target
from IK_controller.reader_gate import Channel, Stopped, adjacent, shift_path
from VLA.reader_challenge import challenge
from VLA.reader_data import samples
from VLA.reader_inputs import ROOT, Shelf, read, manifest_default, verify_views
from VLA.reader_language import Reader
from VLA.reader_slots import decide, slot_prompt


class Guess:
    action_format = "slots"

    def __init__(self, **prediction):
        self.prediction = prediction
        self.calls = []

    def predict(self, prompt, view, live_image):
        self.calls.append((prompt, view, live_image))
        return {"prediction": self.prediction}


def scene():
    paused = ["object_013", "object_049", "object_084", "object_107"]
    return Shelf(read(manifest_default()), paused)


class ChineseControl(unittest.TestCase):
    def setUp(self):
        self.shelf = scene()
        self.model = Guess(op="yes")  # Adversarial over-approval.
        self.reader = Reader(self.shelf, self.model)

    def check(self, text, operation, target=None, current=None):
        result = self.reader.handle(text, current)
        self.assertEqual((result["op"], result["target_id"]), (operation, target), result)
        return result

    def test_real_book_names(self):
        self.check("帮我拿一下战争与和平", "approach", "object_080")
        self.check("拿取书架上的《三体Ⅱ：黑暗森林》", "approach", "object_019")
        self.check("把泰晤士世界历史地图集拿下来", "approach", "object_062")
        self.check("《少年维特的烦恼》", "request_clarification")
        self.check("拿少年维特的烦恼", "request_clarification")
        self.check("把《辞源》和辞海给我", "request_clarification")
        self.check("把战争与和平或者巴黎圣母院拿下来", "request_clarification")

    def test_incomplete_place_and_conflicting_count(self):
        self.check("把那个书架最上层、倒数第二最左边的那本书帮我拿下来", "request_clarification")
        self.check("右边书架", "request_clarification")
        self.check("从右数第二本", "approach", "object_071")
        self.check("确认", "request_clarification")
        self.check("往右移", "adjust_target", "object_072", "object_071")
        self.check("确认", "request_clarification")
        self.check("就这个", "confirm_grasp", "object_072", "object_072")

    def test_deictic_default(self):
        self.reader.rack = "bookshelf_north"
        self.check("最上层倒数第二本", "approach", "object_071")
        self.check("最上层第二本", "request_clarification")
        self.check("从右数", "approach", "object_071")
        self.check("最上层从右数第零本", "request_clarification")
        self.check("最上层从右数第89本", "request_clarification")

    def test_color_followup(self):
        self.check("帮我拿一下书柜最下层右边的那本蓝色的书", "request_clarification")
        r = self.check("左侧书架", "request_clarification")
        self.assertEqual(r["candidates"], ["object_083", "object_080"])
        self.check("最右边的那一本", "approach", "object_083")
        self.check("不是这本，往左移", "adjust_target", "object_082", "object_083")
        self.check("就这个", "confirm_grasp", "object_082", "object_082")

    def test_proposal_does_not_bypass_consent(self):
        self.check("确认", "request_clarification")
        self.check("往右移", "request_clarification")
        for text in ["不确认", "确认？", "就这个吗", "稍等", "不要确认", "确认，往右移", "先别拿", "我没说确认"]:
            self.check(text, "request_clarification", current="object_080")
        self.check("不是这本", "request_clarification", current="object_080")
        self.check("确认", "request_clarification", current="object_080")
        self.check("往右移", "adjust_target", "object_081", "object_080")
        self.check("先等等", "request_clarification", current="object_081")
        self.check("确认", "confirm_grasp", "object_081", "object_081")
        self.check("取消", "reset", current="object_081")

    def test_combined_approval_must_be_an_affirmative_statement(self):
        self.check("对，就是它", "request_clarification")
        for phrase in ("对，就是它？", "不是说对就是它", "还没说对就是它", "对，就是它吗"):
            self.reader = Reader(self.shelf, self.model)
            self.check(phrase, "request_clarification", current="object_071")
        for phrase in ("对，就是它", "好的，就是这本", "是的，就它了"):
            self.reader = Reader(self.shelf, self.model)
            self.check(phrase, "confirm_grasp", "object_071", "object_071")

    def test_invalid_or_hallucinated(self):
        self.reader.model = Guess(op="title", value="战争与和平")
        r = self.check("帮我拿一下巴黎圣母院", "approach", "object_072")
        self.assertEqual(r["proposal"]["target_id"], "object_080")
        self.assertEqual(r["bound_proposal"]["target_id"], "object_072")
        self.assertEqual(r["grounding"], "vla_with_reference")
        r = self.check("帮我拿一下战争与和平", "approach", "object_080")
        self.assertEqual(r["grounding"], "vla_validated")
        for slots in [{"op": {}}, {"op": "position", "value": []}, {"op": "title", "value": ""},
                      {"op": "color", "value": "正面中层左银色"}]:
            self.assertEqual(decide(slots, self.reader, None), {})

    def test_model_branch_cannot_silently_change_intent(self):
        self.reader.model = Guess(op="position", value="右侧上层左三")
        r = self.check("帮我拿一下巴黎圣母院", "approach", "object_072")
        self.assertEqual(r["bound_proposal"], r["proposal"])
        self.assertEqual(r["grounding"], "scene_guard")
        r = self.check("右侧书架最上层从右数第二本", "approach", "object_071")
        self.assertEqual(r["grounding"], "vla_with_reference")
        self.reader.model = Guess(op="title", value="战争与和平")
        self.check("不要帮我拿战争与和平", "request_clarification", current="object_080")
        self.check("别确认", "request_clarification", current="object_080")

    def test_temporary_decorations_still_count_and_block_movement(self):
        self.check("帮我拿一下深度学习", "request_clarification")
        self.check("左侧书架下层从左数第十二本", "request_clarification")
        self.check("往右移", "request_clarification", current="object_083")
        self.check("往右移", "request_clarification", current="object_072")
        self.check("确认", "request_clarification", current="object_084")
        self.assertEqual(self.shelf.neighbor("object_083", 1), "object_084")
        self.assertIsNone(self.shelf.neighbor("object_072", 1))

    def test_actual_camera_input_and_no_target_hint(self):
        verify_views(manifest_default(), ROOT/"shelf_views")
        self.reader.handle("往右移", "object_071", "live.png")
        self.assertEqual(self.model.calls, [(slot_prompt("往右移", True), "top_south_rgb.png", "live.png")])
        self.assertNotIn("object_", self.model.calls[0][0])

    def test_independent_splits_and_labels(self):
        seen = set()
        for split, seed in (("train",5129), ("dev",1901), ("test",8723)):
            direct = samples(self.shelf,split,seed)
            slots = samples(self.shelf,split,seed,slots=True)
            texts = {r["instruction"] for r in direct}
            self.assertFalse(seen & texts)
            seen.update(texts)
            for a, b in zip(direct, slots, strict=True):
                self.assertEqual((a["instruction"], a["current"]), (b["instruction"], b["current"]))
                self.assertEqual(decide(json.loads(b["response"]), self.reader, a["current"]),
                                 json.loads(a["response"]), b["instruction"])
        extra = challenge(self.shelf)
        self.assertFalse(seen.intersection(r["instruction"] for r in extra))
        self.assertEqual({json.loads(r["response"])["target_id"] for r in extra if r["sample_type"] == "title"},
                         self.shelf.books.keys() - self.shelf.paused)


class Protocol(unittest.TestCase):
    def channels(self):
        a, b = socket.socketpair()
        a.settimeout(3)
        b.settimeout(3)
        return Channel(a), Channel(b)

    def test_valid_ticket_is_specific_to_one_stop(self):
        a, b = self.channels()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        with ThreadPoolExecutor(1) as pool:
            state = dict(target_id="object_071", physics_frame=20)
            first = pool.submit(a.wait, state)
            msg = b.receive()
            self.assertFalse(first.done())
            b.send(dict(ticket=msg["ticket"], target_id="object_071", op="adjust_target", next_id="object_072"))
            self.assertEqual(first.result(timeout=2)["next_id"], "object_072")
            second = pool.submit(a.wait, dict(target_id="object_072", physics_frame=101))
            next_msg = b.receive()
            self.assertNotEqual(msg["ticket"], next_msg["ticket"])
            b.send(dict(ticket=msg["ticket"], target_id="object_072", op="confirm_grasp"))
            with self.assertRaises(Stopped):
                second.result(timeout=2)

    def test_disconnect_and_wrong_id_stop(self):
        for disconnect in (False, True):
            a, b = self.channels()
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(a.wait, {"target_id": "object_080"})
                msg = b.receive()
                if not disconnect:
                    b.send(dict(ticket=msg["ticket"], target_id="object_081", op="confirm_grasp"))
                b.close()
                with self.assertRaises(Stopped):
                    pending.result(timeout=2)
            a.close()

    def test_physical_neighbors(self):
        shelf = scene()
        b = shelf.books
        adjacent(b["object_071"], b["object_072"], shelf.paused)
        for current, target in [("object_071","object_069"), ("object_072","object_073"),
                                ("object_083","object_084"), ("object_083","object_083")]:
            with self.assertRaises(Stopped):
                adjacent(b[current], b[target], shelf.paused)


class ShiftMotion(unittest.TestCase):
    def test_sideways_ik_stops_at_aim(self):
        poses = read(ROOT.parent/"runs/IK_controller/vla_reader_20261219/aims.json")
        shelf = scene()
        kin = CartesianKinematics()
        collision = CollisionModel(manifest_default())
        for current, step in (("object_071",1), ("object_083",-1), ("object_080",1)):
            start = np.array(poses[current])
            goal = book_episode_target(shelf.books[current])
            goal["contact_rotation"] = kin.pose(start[:7])[:3,:3]
            args = (kin, collision, start, shelf.books[shelf.neighbor(current, step)], goal)
            limits = dict(angular_step=math.radians(.25), lift_step=.001, self_min=-.030, env_min=-.040)
            if current == "object_080":
                with self.assertRaises(ValueError):
                    shift_path(*args, **limits)
                continue
            target, moves, info = shift_path(*args, **limits)
            self.assertEqual(len(moves)-1, info["frames"])
            self.assertGreater(info["insertion_preview_frames"], 0)
            np.testing.assert_allclose(kin.pose(moves[-1,:7])[:3,3], target["aim_base"], atol=.0005)
            np.testing.assert_allclose(target["planned_insert_path"][0], moves[-1])
            self.assertGreater(np.linalg.norm(target["contact_base"] - target["aim_base"]), .03)
