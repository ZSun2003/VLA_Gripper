"""Run with .venv/bin/python -m unittest discover -s IK_controller/tests from project root."""
import json
import math
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from IK_controller.Manual_Ctrl import CartesianKinematics
from IK_controller.collision_model import CollisionModel
from IK_controller.ik_recovery import (center_turn, curved_approach, edge_grasp, low_shelf_observation,
                            middle_shelf_observation, pending_approach, turn_waypoints)
from IK_controller.motion_planning import (continuous_ik, interpolate_joint_path, nearest_arm_branch,
                                plan_cartesian_path, plan_joint_rrt_path)
from IK_controller.episode_geometry import (
    BASE_HEIGHT_M, SHELF_FRONT_OFFSET_M, WORKSPACE_RADIUS_M, book_corners, book_episode_target, parallelism_error,
)
from IK_controller.extraction_planning import EXIT_MARGIN_M, ExtractionPlanner, exit_order_valid, rear_distances
from IK_controller.policy.contract import rotation_exp


class ExitGeometry(unittest.TestCase):
    def test_tilted_book_requires_all_corners_to_exit(self):
        item = dict(width=.03, depth=.17, height=.25)
        normal = np.array([0., 1., 0.])
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 1, 3] = .20
        poses[1, :3, :3] = rotation_exp(np.array([math.radians(25), 0., 0.]))
        poses[2, :3, :3] = rotation_exp(np.array([math.radians(-25), 0., 0.]))
        expected = [min(book_corners(p, item) @ normal) - .1 for p in poses]
        actual = rear_distances(poses, item, normal, .1)
        np.testing.assert_allclose(actual, expected)
        self.assertGreater(actual[0], 0.)
        self.assertLess(actual[1], 0.)

    def test_curved_motion_allowed_but_no_reentry(self):
        self.assertTrue(exit_order_valid([-.05, -.06, -.01, .01, .005, .02], False))
        self.assertFalse(exit_order_valid([-.01, .01, -.01, .02], False))
        self.assertFalse(exit_order_valid([-.01, .02], True))
        self.assertTrue(exit_order_valid([.02, .01, .03], True))


class FrozenScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        batches = root / "IK_controller/data/scene_batches"
        scene = batches / "frozen_seed42_v1/scenes/seed_42/bookshelf_scene.json"
        if not scene.is_file():
            scene = batches / "approach_fk_fix_regression_v1/scenes/seed_42/bookshelf_scene.json"
        cls.items = {x["name"]: x for x in json.loads(scene.read_text())["objects"]}
        item = cls.items["object_030"]
        cls.target = book_episode_target(item)
        # Recorded arm joints after grasping this book. Reconstruct the lock in base coordinates.
        cls.q = np.array([.3841362977, .109554143, -.027942773, -.492416109, -1.050437481,
                          -.109554194, 3.141592934, cls.target["close_finger_position"]])
        cls.c = CollisionModel(scene)
        kin = CartesianKinematics()
        relative = np.linalg.inv(kin.pose(cls.q[:7])) @ cls.c.scene_transforms[item["name"]]
        shelf = cls.c.bookshelf_placements[item["bookshelf"]]
        front = np.array(shelf["position"]) @ cls.target["opening_normal"] + SHELF_FRONT_OFFSET_M
        cls.planner = ExtractionPlanner(
            kin, cls.c, item, cls.target, relative, front, angular_step=math.radians(.25),
            lift_step=.001, self_min=-.03, environment_min=-.04, seed=42,
        )
        cls.path = cls.plan()["actions"]

    @classmethod
    def plan(cls):
        return cls.planner.plan(cls.q, cls.q[-1], previous=None, executed=0,
                                already_out=False, deadline=time.monotonic()+20.)

    def test_lifts_while_still_inside(self):
        poses = self.planner.poses(self.path)
        rear = rear_distances(poses, self.planner.item, self.planner.normal, self.planner.front)
        self.assertGreater(rear[-1], EXIT_MARGIN_M)
        self.assertGreater(poses[rear < 0, 2, 3].max() - poses[0, 2, 3], .01)
        self.assertLessEqual(self.c.arm_radial_max(self.path[-1]), WORKSPACE_RADIUS_M)
        self.assertTrue(self.planner.check_book(self.path)[0])

    def test_parallel_pads_can_be_on_wrong_approach_branch(self):
        # Measured pose at the second alignment for object 094 and the actual
        # next approach's selected start. A plane-only test stopped here.
        kin = self.planner.kin
        start = np.array([.0011933982, -.4117191561, -1.7191933680, 1.7534468898, .3594797825,
                          .703209792, -.9865491701, 0.])
        end = np.array([.3100574412, -3.1976522193, .038352255, 1.2625197091, 1.8325957146,
                        -.261378484, -1.6288290981, 0.])
        t = book_episode_target(self.items["object_094"])
        desired = t["contact_rotation"] @ rotation_exp(np.array([0., math.radians(75), 0.]))
        pose = kin.pose(start[:7])
        self.assertLess(np.linalg.norm(pose[:3, 3]-t["pregrasp_base"]), .006)
        self.assertLess(parallelism_error(pose, desired), math.radians(1.5))
        self.assertGreater(np.linalg.norm(kin.rotation_log(pose[:3,:3] @ desired.T)), math.radians(119))
        step = math.radians(.25)
        path = interpolate_joint_path(kin, start, end, 1, step, .001)
        sc, ec = self.c.clearance_components(path)
        self.assertGreaterEqual(sc.min(), -.03)
        self.assertGreaterEqual(ec.min(), -.04)
        self.assertTrue(pending_approach(path, 0, start, step, .001))
        self.assertFalse(pending_approach(path, len(path)-1, end, step, .001))
        self.assertFalse(pending_approach(path, 0, end, step, .001))

    def test_low_shelf_observation_and_exit(self):
        kin = self.planner.kin
        home = kin.pose(np.zeros(7))
        yaw = math.radians(175)
        opts = dict(angular_step=math.radians(.25), lift_step=.001, self_min=-.03, environment_min=-.04)
        self.assertIsNone(low_shelf_observation(self.target))
        for name in ("object_008", "object_007", "object_006"):
            with self.subTest(name=name):
                item = self.items[name]
                t = book_episode_target(item)
                hint = low_shelf_observation(t)
                self.assertIsNotNone(hint)
                if hint["raise_fraction"] == .5:
                    start = np.array([0., -.202316458, -1.33187804, 1.207452836, 1.35482811, .05607735, 1.28914847])
                else:
                    delta = kin.rotation_log(home[:3, :3].T @ t["rotation"])
                    rot = home[:3, :3] @ rotation_exp(hint["raise_fraction"] * delta)
                    start = kin.solve(np.zeros(7), np.r_[home[:2, 3], .55], rot, seed=100, restarts=8,
                                      random_scale=1.5, max_iterations=250, position_tolerance=.005,
                                      orientation_tolerance=math.radians(2.))
                _, lateral, height = hint["offset"]
                t["pregrasp_base"] = t["pregrasp_base"] + t["row_direction"] * lateral + [0., 0., height]
                np.testing.assert_allclose(low_shelf_observation(t)["offset"], 0., atol=1e-8)
                for key in ("aim_base", "contact_base"):
                    t[key][2] += min(.05, item["height"]/2 - .04422)
                rot = t["contact_rotation"] @ rotation_exp(np.array([0., math.radians(60), 0.]))
                q = continuous_ik(kin, hint["seed"], t["pregrasp_base"], rot, .013, math.radians(1.4))
                q = nearest_arm_branch(kin, start, q)
                align = interpolate_joint_path(kin, np.r_[start, 0.], np.r_[q, 0.], 1, math.radians(.25), .001)
                sc, ec = self.c.clearance_components(align)
                self.assertGreaterEqual(sc.min(), opts["self_min"])
                self.assertGreaterEqual(ec.min(), opts["environment_min"])
                result = curved_approach(kin, self.c, t, q, t["contact_rotation"], **opts,
                                         yaw_reference=start[1], max_yaw=yaw, plane_tolerance=math.radians(15),
                                         deadline=time.monotonic()+35.)
                self.assertIsNotNone(result)
                grasp = result["insertion"][-1].copy()
                self.assertLessEqual(abs(grasp[1]-start[1]), yaw)
                grasp[-1] = t["close_finger_position"]
                rel = np.linalg.inv(kin.pose(grasp[:7])) @ self.c.scene_transforms[name]
                origin = self.c.bookshelf_placements[item["bookshelf"]]["position"]
                front = np.dot(origin, t["opening_normal"]) + SHELF_FRONT_OFFSET_M
                planner = ExtractionPlanner(kin, self.c, item, t, rel, front, seed=42, **opts)
                plan = planner.plan(grasp, grasp[-1], previous=None, executed=0, already_out=False,
                                    deadline=time.monotonic()+35.)
                self.assertTrue(planner.check_book(plan["actions"])[0])
                if name == "object_007":
                    self.assertGreater(plan["selection"]["lift_m"], .09)

    def test_remeasurement_does_not_accumulate_observation_offsets(self):
        kin = self.planner.kin
        for name, yaw, offset in (("object_001", 45., (-.01, .08, 0.)),
                                  ("object_076", 0., (0., .12, .22))):
            with self.subTest(name=name):
                t = book_episode_target(self.items[name])
                if name == "object_001":
                    t["edge_grasp"] = {"angle_deg": 55.}
                hint = low_shelf_observation(t)
                self.assertEqual(hint["pad_deg"], yaw)
                np.testing.assert_allclose(hint["offset"], offset)
                extension, lateral, vertical = hint["offset"]
                t["pregrasp_base"] += t["approach"] * extension + t["row_direction"] * lateral + [0., 0., vertical]
                t.update(pregrasp_lift_offset_m=vertical, pregrasp_lateral_offset_m=lateral,
                         pregrasp_extension_m=extension)
                np.testing.assert_allclose(low_shelf_observation(t)["offset"], 0., atol=1e-8)
                # Actual raise endpoints from the frozen scene, before either measurement.
                start = np.array([0., -.202316458, -1.33187804, 1.207452836, 1.35482811, .05607735, 1.28914847]
                                 if name == "object_001" else
                                 [0., -.827544214, -1.79707654, 2.00614943, .61227538, .20717897, .27451796])
                rot = t["contact_rotation"] @ rotation_exp(np.array([0., math.radians(yaw), 0.]))
                q = kin.solve(start, t["pregrasp_base"], rot, seed=202, restarts=3, random_scale=2.5,
                              max_iterations=150, position_tolerance=.015, orientation_tolerance=math.radians(1.5))
                path = interpolate_joint_path(kin, np.r_[start, 0.], np.r_[nearest_arm_branch(kin, start, q), 0.],
                                              1, math.radians(.25), .001)
                sc, ec = self.c.clearance_components(path)
                self.assertGreaterEqual(sc.min(), -.03)
                self.assertGreaterEqual(ec.min(), -.04)

    def test_middle_observation_preserves_grasp_and_is_idempotent(self):
        t = book_episode_target(self.items["object_020"])
        hint = middle_shelf_observation(t)
        np.testing.assert_allclose(hint["offset"], [0., .12, .08])
        _, side, up = hint["offset"]
        t["pregrasp_base"] += t["row_direction"]*side + [0., 0., up]
        t.update(pregrasp_lateral_offset_m=side, pregrasp_lift_offset_m=up)
        np.testing.assert_allclose(middle_shelf_observation(t)["offset"], 0.)
        kin = self.planner.kin
        rot = t["contact_rotation"] @ rotation_exp(np.array([0., math.radians(hint["pad_deg"]), 0.]))
        q = continuous_ik(kin, hint["seed"], t["pregrasp_base"], rot, .013, math.radians(1.4))
        start = np.array([0., -.202316458, -1.20078526, 1.03324839, 1.39793969, .05607735, 1.28914846])
        path = interpolate_joint_path(kin, np.append(start, 0.), np.append(q, 0.), 1, math.radians(.25), .001)
        sc, ec = self.c.clearance_components(path)
        self.assertGreaterEqual(sc.min(), -.03)
        self.assertGreaterEqual(ec.min(), -.04)
        result = curved_approach(kin, self.c, t, q, t["contact_rotation"], angular_step=math.radians(.25),
                                 lift_step=.001, self_min=-.03, environment_min=-.04, yaw_reference=start[1],
                                 max_yaw=math.radians(175), plane_tolerance=math.radians(15),
                                 deadline=time.monotonic()+25.)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(kin.pose(result["insertion"][-1, :7])[:3, 3], t["contact_base"], atol=.0005)
        self.assertIsNone(middle_shelf_observation(book_episode_target(self.items["object_007"])))
        self.assertIsNone(middle_shelf_observation(book_episode_target(self.items["object_030"])))

    def check_replanned_corner(self, item, obstacle):
        """If the old grasp has become infeasible, require a complete, safer IK replacement."""
        from VOICE.tracks import OriginalTrack, Track
        from IK_controller.fine_books import CLEAR

        key = item["name"]
        old = OriginalTrack(key)
        # The old curves for 001 and 025 crossed other books, even before grasping.
        pre = old.q[:old.aim + 1, :8]
        gap = self.c.book_arm_clearance(pre, key)
        self.assertLess(gap.min(), 0.)
        pairs = self.c.worst_pairs(pre[gap.argmin()], key)
        self.assertTrue(any(name == obstacle and value < 0 for value, _, name in pairs))
        t = Track(key)
        self.assertEqual(t.stages[t.aim], 4)
        self.assertEqual(t.stages[t.aim+1], 5)
        np.testing.assert_allclose(t.poses[:t.aim+1], np.broadcast_to(t.poses[0],t.poses[:t.aim+1].shape))
        q = t.q[:, :8]
        poses = t.poses.copy()
        poses[:, 2, 3] -= BASE_HEIGHT_M
        self.assertGreaterEqual(self.c.book_arm_clearance(q, key, poses).min(), CLEAR)
        start = np.flatnonzero(t.stages == 7)[0]
        end = np.flatnonzero(t.stages == 9)[0]
        turn = np.flatnonzero(t.stages == 12)[0]
        self.assertGreater(end - start, 2)
        self.assertLessEqual(self.c.arm_radial_max(q[end:turn]).max(), WORKSPACE_RADIUS_M)
        g = self.c.transforms(q[start:])["gripper"]
        self.assertAlmostEqual(t.q[start, 7], item["width"]/2 - .0557, places=6)
        relative = np.linalg.inv(g) @ poses[start:]
        np.testing.assert_allclose(relative, np.broadcast_to(relative[0],relative.shape), atol=1e-6)
        self.assertGreaterEqual(self.c.book_obstacle_clearance(q[start:], key, poses[start:]).min(), -1e-6)
        center = t.poses[-1, :3, 3] + t.poses[-1, :3, 2] * item["height"] / 2
        np.testing.assert_allclose(center, [.6, 0, 1.5], atol=1e-6)

    def test_corner_approach_and_retraction(self):
        # End of preclose in the failed seed-42 corner episode. Test the
        # continuous approach, insertion and attached-book sweep together.
        item = self.items["object_025"]
        t = book_episode_target(item)
        q = np.array([.355498155915, 1.53407554278, .41879739060, 1.07323144236,
                      1.64626646256, -.25979671649, -1.60921213039])
        opts = dict(angular_step=math.radians(.25), lift_step=.001, self_min=-.03, environment_min=-.04)
        kin = self.planner.kin
        approach = curved_approach(kin, self.c, t, q, t["contact_rotation"], yaw_reference=-.20231646,
                                   max_yaw=math.radians(175), plane_tolerance=math.radians(15),
                                   deadline=time.monotonic()+25., **opts)
        if approach is None:
            return self.check_replanned_corner(item, "object_055")
        self.assertIsNotNone(approach)
        np.testing.assert_array_equal(approach["actions"][-1], approach["insertion"][0])
        grasp = approach["insertion"][-1].copy()
        tcp = kin.pose(grasp[:7])
        self.assertLess(np.linalg.norm(tcp[:3, 3] - t["contact_base"]), .0005)
        grasp[-1] = t["close_finger_position"]
        rel = np.linalg.inv(tcp) @ self.c.scene_transforms[item["name"]]
        origin = self.c.bookshelf_placements[item["bookshelf"]]["position"]
        front = np.dot(origin, t["opening_normal"]) + SHELF_FRONT_OFFSET_M
        planner = ExtractionPlanner(kin, self.c, item, t, rel, front, seed=42, **opts)
        result = planner.plan(grasp, grasp[-1], previous=None, executed=0, already_out=False,
                              deadline=time.monotonic()+25.)
        self.assertEqual(result["selection"]["planner"], "book_waypoints_retract")
        self.assertTrue(planner.check_book(result["actions"])[0])
        np.testing.assert_allclose(result["actions"][:, -1], grasp[-1], atol=1e-10)

    def test_join_measured_preclose_to_valid_aim_path(self):
        # The last measured arm configuration for object_080 was still
        # 0.066 rad from the start of the prevalidated approach.
        kin = self.planner.kin
        finger = -.037027157
        measured = np.array([.037255804, -.921884994, -1.75028013, 1.78151272, 1.52275713,
                             .63549781, .00336813, finger])
        nominal = np.array([.044770834, -.924743112, -1.7570486, 1.73606406, 1.58885278,
                            .64012052, -.01586924, finger])
        aim = np.array([0., -2.15831041, -.30221134, 2.96715466, -1.094147, -.58751408, 0., finger])
        angle = math.radians(.25)
        path = interpolate_joint_path(kin, nominal, aim, 1, angle, .001)
        pose = kin.pose(aim[:7])
        opts = dict(kinematics=kin, collision=self.c, start_action=measured, desired_position=pose[:3, 3],
                    desired_rotation=pose[:3, :3], finger=finger, minimum_steps=1, cartesian_step=.001,
                    rotation_step=.01, angular_step=angle, lift_step=.001, position_tolerance=.003,
                    orientation_tolerance=math.radians(.1), target_id="object_080", environment_clearance_min=-.04,
                    parallelism_max_rad=math.radians(15), previous_path=path, variants=0)
        with self.assertRaises(ValueError):
            plan_cartesian_path(**opts)
        result = plan_cartesian_path(**opts, approach_recovery_axis=pose[:3, 2])
        self.assertEqual(result["selection"]["mode"], "approach_joint_bridge")
        self.assertLessEqual(result["selection"]["max_normalized_control_step"], 1.)
        np.testing.assert_allclose(result["actions"][0], measured)
        np.testing.assert_allclose(result["actions"][-len(path):], path, atol=1e-8)
        with self.assertRaises(ValueError):
            plan_cartesian_path(**opts, approach_recovery_axis=-pose[:3, 2])

    def test_roll_recovery_preserves_endpoints_and_checks_collisions(self):
        # Measured starts and prechecked aim goals from the two middle-shelf failures.
        samples = [
            ("object_089", [0., -2.40209028, -1.76406152, 2.14713757, .20784548, -.55597752, .67511973],
             [.064526918, -.995867278, -.474012217, 1.814385606, .230422783, .574928639, 0.]),
            ("object_092", [0., -.76967759, -1.78700697, 2.18432780, .21362115, .52794101, -.61676171],
             [.05843587, -2.09718247, -.52722981, 1.90719394, .19083207, -.52638575, 0.]),
        ]
        kin = self.planner.kin
        limit, step = math.radians(15.), math.radians(.25)
        for name, initial, goal in samples:
            t = book_episode_target(self.items[name])
            finger = t["preclose_finger_position"]
            a, b = np.append(initial, finger), np.append(goal, finger)
            direct = interpolate_joint_path(kin, a, b, 1, step, .001)
            args = dict(kinematics=kin, collision=self.c, start_action=a, desired_position=t["aim_base"],
                        desired_rotation=t["contact_rotation"], finger=finger, minimum_steps=1,
                        cartesian_step=.001, rotation_step=.01, angular_step=step, lift_step=.001,
                        position_tolerance=.003, orientation_tolerance=math.radians(.1), target_id=name,
                        environment_clearance_min=-.04, parallelism_max_rad=limit, previous_path=direct, variants=0)
            with self.assertRaises(ValueError):
                plan_cartesian_path(**args)
            plan = plan_cartesian_path(**args, approach_recovery_axis=t["approach"])
            self.assertEqual(plan["selection"]["mode"], "approach_wrist_roll")
            self.assertLess(plan["selection"]["max_parallelism_error_rad"], limit)
            self.assertLessEqual(plan["selection"]["max_normalized_control_step"], 1.)
            np.testing.assert_allclose(plan["actions"][[0, -1]], [a, b], atol=1e-8)
            with self.assertRaises(ValueError):
                plan_cartesian_path(**args, approach_recovery_axis=-t["approach"])
            with patch.object(self.c, "clearance_components", return_value=(np.array([.1]), np.array([-.05]))):
                with self.assertRaises(ValueError):
                    plan_cartesian_path(**args, approach_recovery_axis=t["approach"])

    def test_folded_turn_after_low_shelf_extraction(self):
        start = [.089978752, -1.45557485, .07233054, 3.00845554, -1.21933295, math.pi/2, -.130706]
        pose = np.array([[-.10491075, -.99336936, .0470218, -.23284566],
                         [.90648248, -.11496658, -.40629077, -.17264362],
                         [.40900274, .00000017, .91253316, 1.15436243-BASE_HEIGHT_M],
                         [0., 0., 0., 1.]])
        self.check_folded_turn("object_003", start, pose)

    def test_folded_turn_after_north_corner_extraction(self):
        start = [.06791922, 3.02930831, .53425375, 3.04604728, -1.44854966, 1.53367329, -.15576799]
        pose = np.array([[.75275003, .08074260, -.65333607, -.03872662],
                         [-.04798151, .99653940, .06787487, .25801989],
                         [.65655553, -.01974476, .75401922, 1.05665021-BASE_HEIGHT_M],
                         [0., 0., 0., 1.]])
        self.check_folded_turn("object_036", start, pose)

    def check_folded_turn(self, name, joints, pose):
        t = book_episode_target(self.items[name])
        kin = self.planner.kin
        start = np.append(joints, t["close_finger_position"])
        relative = np.linalg.inv(kin.pose(start[:7])) @ pose
        opts = dict(angular_step=math.radians(.25), lift_step=.001, self_min=-.03, environment_min=-.04,
                    clearance_min=0.)

        def poses(p):
            return kin.poses(p[:, :7]) @ relative

        def metrics(p):
            sc, ec = self.c.clearance_components(p, name)
            return dict(self_clearance_min_m=sc.min(), environment_clearance_min_m=ec.min(),
                        book_obstacle_clearance_min_m=self.c.book_obstacle_clearance(p, name, poses(p)).min(),
                        arm_max_radius_m=self.c.arm_radial_max(p).max(),
                        book_max_radius_m=np.linalg.norm(poses(p)[:, :2, 3], axis=1).max())

        def waypoints(a, b, seed):
            yield from turn_waypoints(kin, self.c, name, poses, a, b, seed=seed,
                                      deadline=time.monotonic()+40., **opts)

        result = center_turn(kin, start, t, metrics, deadline=time.monotonic()+30., waypoints=waypoints, **opts)
        self.assertIsNotNone(result)
        self.assertEqual(result["rotation_planner"], "coupled_center_waypoint")
        path = result["path"]
        self.assertLessEqual(self.c.arm_radial_max(path).max(), WORKSPACE_RADIUS_M)
        self.assertGreaterEqual(self.c.arm_shelf_clearance(path).min(), 0.)
        self.assertGreaterEqual(metrics(path)["book_obstacle_clearance_min_m"], 0.)
        np.testing.assert_allclose(path[:, -1], start[-1], atol=1e-9)
        np.testing.assert_array_equal(result["prepare_path"][-1], result["rotation_path"][0])

    def test_corner_center_detour_after_extraction(self):
        # Frozen scene #25 at the recorded extraction checkpoint, batch d.
        name = "object_025"
        item = self.items[name]
        t = book_episode_target(item)
        kin = self.planner.kin
        start = np.array([.18174143564, -1.61289699785, -.71100278887, 1.08672815882,
                          -math.pi/2, math.pi/2, -3.11530828752, t["close_finger_position"]])
        pose = np.array([[.0395448757, -.999113902, -.0144087838, -.2406923278],
                         [.938731923, .0420881248, -.342068658, .2535609864],
                         [.342371991, .000001077, .939564484, 1.7256899465-BASE_HEIGHT_M],
                         [0., 0., 0., 1.]])
        rel = np.linalg.inv(kin.pose(start[:7])) @ pose
        step = math.radians(.25)

        def book_gap(p):
            return self.c.book_obstacle_clearance(p, name, kin.poses(p[:, :7]) @ rel).min()

        def metrics(p):
            sc, ec = self.c.clearance_components(p, name)
            poses = kin.poses(p[:, :7]) @ rel
            xy = poses[:, :2, :3] @ book_corners(np.eye(4), item).T + poses[:, :2, 3:4]
            return dict(self_clearance_min_m=sc.min(), environment_clearance_min_m=ec.min(),
                        book_obstacle_clearance_min_m=book_gap(p), arm_max_radius_m=self.c.arm_radial_max(p).max(),
                        book_max_radius_m=np.linalg.norm(xy, axis=1).max())

        def detour(a, b, seed):
            return plan_joint_rrt_path(
                kin, self.c, a, b, target_id=name, self_clearance_min=-.03, environment_clearance_min=-.04,
                angular_step=step, lift_step=.001, seed=seed, max_nodes=600, edge_validation_scale=2.,
                path_validator=lambda p: self.c.arm_radial_max(p).max() <= WORKSPACE_RADIUS_M and book_gap(p) >= 0,
                deadline=time.monotonic()+35.)

        turn = center_turn(kin, start, t, metrics, angular_step=step, lift_step=.001, self_min=-.03,
                           environment_min=-.04, clearance_min=0., deadline=time.monotonic()+35., detour=detour)
        self.assertIsNotNone(turn)
        self.assertEqual(turn["rotation_planner"], "coupled_center_rrt")
        self.assertGreaterEqual(book_gap(turn["path"]), 0.)
        self.assertGreaterEqual(self.c.arm_shelf_clearance(turn["path"]).min(), 0.)
        self.assertLessEqual(self.c.arm_radial_max(turn["path"]).max(), WORKSPACE_RADIUS_M)
        np.testing.assert_array_equal(turn["prepare_path"][-1], turn["rotation_path"][0])

    def test_steep_grasp_keeps_depth_and_turns_out_of_corner(self):
        item = self.items["object_001"]
        t = book_episode_target(item)
        kin = self.planner.kin
        raised = np.array([0., -.202316458, -1.33187804, 1.207452836, 1.35482811, .05607735, 1.28914847])
        observation = np.array([.045369145717, -1.19606682841, .29276759154, 1.84435431918,
                                1.35440139255, .71890613259, 2.07716324817])
        opts = dict(angular_step=math.radians(.25), lift_step=.001, self_min=-.03, environment_min=-.04)
        yaw = math.radians(175)
        edge = edge_grasp(kin, self.c, item, t, raised, **opts, max_yaw=yaw, deadline=time.monotonic()+25.)
        if edge is None:
            return self.check_replanned_corner(item, "object_083")
        self.assertIsNotNone(edge)
        t["edge_grasp"] = edge
        for key in ("aim_base", "contact_base"):
            t[key][2] += edge["dz_m"]
        result = curved_approach(kin, self.c, t, observation, edge["rotation"], **opts,
                                 yaw_reference=raised[1], max_yaw=yaw, plane_tolerance=math.radians(15),
                                 deadline=time.monotonic()+25.)
        self.assertIsNotNone(result)
        spine = t["center_base"] + t["opening_normal"] * item["depth"] / 2
        q = result["insertion"][-1].copy()
        tcp = kin.pose(q[:7])
        self.assertAlmostEqual((tcp[:3, 3] - spine) @ tcp[:3, 2], t["insertion_depth"], delta=.0005)
        self.assertGreater(result["selection"]["entry_pitch_deg"], result["selection"]["contact_pitch_deg"])
        q[-1] = t["close_finger_position"]
        rel = np.linalg.inv(tcp) @ self.c.scene_transforms[item["name"]]
        origin = self.c.bookshelf_placements[item["bookshelf"]]["position"]
        front = np.dot(origin, t["opening_normal"]) + SHELF_FRONT_OFFSET_M
        e = ExtractionPlanner(kin, self.c, item, t, rel, front, seed=42, **opts)
        plan = e.plan(q, q[-1], previous=None, executed=0, already_out=False, deadline=time.monotonic()+25.)
        self.assertGreater(plan["selection"]["inward_yaw_deg"], 0)
        self.assertTrue(e.check_book(plan["actions"])[0])

    def test_resume_without_losing_a_frame(self):
        for i in (10, len(self.path)-2):
            r = self.planner.plan(self.path[i], self.q[-1], previous=self.path, executed=i,
                                  already_out=i == len(self.path)-2, deadline=time.monotonic()+10.)
            np.testing.assert_allclose(r["actions"], self.path[i:])

    def test_rejects_midpath_collision_and_short_exit(self):
        obstacle = np.full(len(self.path), .02)
        obstacle[len(obstacle)//2] = -.002
        for name in ("book_shelf_clearance", "book_neighbor_clearance"):
            with patch.object(self.c, name, return_value=obstacle):
                self.assertFalse(self.planner.check_book(self.path)[0])
        self.assertFalse(self.planner.check_book(self.path[:10])[0])
        self.assertTrue(self.planner.check_book(self.path[:10], full=False)[0])

    def test_rejects_leaving_cylinder_after_entry(self):
        radii = np.full(len(self.path), WORKSPACE_RADIUS_M - .002)
        radii[-2] += .005
        with patch.object(self.c, "arm_radial_max", return_value=radii):
            self.assertFalse(self.planner.check_book(self.path)[0])

    def test_policy_cannot_cross_lip_then_snap_back_to_an_inside_waypoint(self):
        p = self.planner
        rear = rear_distances(p.poses(self.path), p.item, p.normal, p.front)
        i = int(np.flatnonzero(rear >= 0.)[0])
        actual, early = self.path[i-3], self.path[i]
        self.assertTrue(p.check_book(np.stack([actual, early]), full=False)[0])
        self.assertFalse(p.correction_safe(actual, early, self.path[i-2], self.path[i-1], already_out=False))
        self.assertFalse(p.correction_safe(actual, early, self.path[i-1], None, already_out=False))
        self.assertTrue(p.correction_safe(actual, early, self.path[i], self.path[i+1], already_out=False))

    def test_finds_lower_exit_with_reduced_headroom(self):
        real = self.c.book_shelf_clearance
        start_z = self.planner.poses(self.q[None])[0, 2, 3]
        def low_ceiling(actions, name, poses):
            return np.minimum(real(actions, name, poses), start_z + .016 - poses[:, 2, 3])
        with patch.object(self.c, "book_shelf_clearance", side_effect=low_ceiling):
            result = self.plan()
        self.assertLess(result["selection"]["lift_m"], .016)
        self.assertGreater(result["selection"]["book_rear_beyond_shelf_front_m"], EXIT_MARGIN_M)


if __name__ == "__main__":
    unittest.main()
