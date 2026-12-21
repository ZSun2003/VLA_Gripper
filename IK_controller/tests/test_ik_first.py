"""Tests for policy isolation, motion retries and batched forward kinematics."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from IK_controller.Manual_Ctrl import CartesianKinematics
from IK_controller import batch_collect as batch


class Selection(unittest.TestCase):
    def simulate(self, outcomes, mode="ik-first"):
        runs = []
        def run(scene, book, dest, config, model):
            dest.mkdir()
            runs.append((model["profile"], bool(getattr(config, "separate_turn", False)),
                         getattr(config, "policy_stage", None)))
            state, phase, turn = outcomes.pop(0)
            return dict(success=state=="success", status=state, failure_stage=phase,
                        turn_planner=turn, policy_profile=model["profile"],
                        failure_reason=None if state=="success" else "ValueError: IK path unavailable")
        args = SimpleNamespace(planner=mode, policy_profile="model")
        with TemporaryDirectory() as folder, patch.object(batch, "run_book", side_effect=run), \
                patch.object(batch, "policy_configuration", return_value={"profile":"model"}) as lookup:
            results = batch.run_book_attempts({}, {"name":"book"}, Path(folder), 5, args, {"profile":"expert"})
            self.assertEqual(len(runs), len(list(Path(folder).glob("*/attempt_result.json"))))
            return runs, results, lookup.call_count

    def test_success_never_loads_weights(self):
        runs, _, loads = self.simulate([("success", None, None)])
        self.assertEqual((runs, loads), ([("expert", False, None)], 0))

    def test_retries_untried_ik_before_model(self):
        runs, _, loads = self.simulate([("control_failure", "extend_to_user", "coupled_center_ik"),
                                        ("success", None, None)])
        self.assertEqual(runs, [("expert", False, None), ("expert", True, None)])
        self.assertEqual(loads, 0)

    def test_last_resort_confined_to_failed_stage(self):
        runs, results, loads = self.simulate([("control_failure", "lower_to_1500", "coupled_center_ik"),
                                              ("control_failure", "prepare_presentation", None), ("success", None, None)])
        self.assertEqual(runs, [("expert",False,None), ("expert",True,None),
                                ("model",True,"prepare_presentation")])
        self.assertEqual(loads, 1)
        self.assertEqual(results[-1]["fallback_from"], 6)

    def test_no_retry_loop(self):
        runs, _, loads = self.simulate([("control_failure", "align", None)]*2)
        self.assertEqual(runs, [("expert", False, None), ("model", False, "align")])
        self.assertEqual(loads, 1)

    def test_no_policy_for_ik_only_or_process_failures(self):
        self.assertEqual(self.simulate([("control_failure","align",None)], "ik-only")[2], 0)
        self.assertEqual(self.simulate([("process_failure","insert",None)])[2], 0)
        self.assertFalse(batch.retry_with_diffusion(dict(status="control_failure", success=False,
                        failure_stage="align", failure_reason="相机图像缺失", policy_profile="expert")))

    def test_timeout_requires_evidence_of_a_motion_phase(self):
        with TemporaryDirectory() as d:
            r = dict(policy_profile="expert", status="timeout", output_directory=d)
            self.assertFalse(batch.retry_with_diffusion(r))
            batch.write_json(Path(d)/"status.json", dict(stage="align"))
            self.assertTrue(batch.retry_with_diffusion(r))


class Kinematics(unittest.TestCase):
    def test_vectorized_fk_matches_scalar(self):
        k = CartesianKinematics()
        q = np.random.default_rng(42).uniform(k.lower, k.upper, (50,7))
        np.testing.assert_allclose(k.poses(q), np.stack([k.pose(x) for x in q]), atol=1e-12, rtol=0)
