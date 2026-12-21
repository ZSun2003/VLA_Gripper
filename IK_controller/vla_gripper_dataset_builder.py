import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


REQUIRED_STAGES = [
    "raise", "align", "preclose", "move_to_aim", "confirm_hold", "insert", "close", "lock_relative_pose",
    "extract", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user",
]


class VlaGripperBookshelf(tfds.core.GeneratorBasedBuilder):
    MANUAL_DOWNLOAD_INSTRUCTIONS = "将成功 episode_* 目录放在 manual_dir 根目录。"
    VERSION = tfds.core.Version("4.0.0")
    RELEASE_NOTES = {
        "1.0.0": "Isaac Sim expert book grasp demonstrations",
        "2.0.0": "Ideal kinematic demonstrations with 8D joint proprio and unsimulated force metadata",
        "3.0.0": "Dynamic book demonstrations, dual lidar range observations and full 3D contact force vectors",
        "4.0.0": "Book-title instructions in the trajectory-level language_instruction input",
    }

    def _info(self):
        return tfds.core.DatasetInfo(
            builder=self,
            description="Book-title-conditioned grasps with range and RGB-D observations",
            features=tfds.features.FeaturesDict({
                "task": tfds.features.FeaturesDict({
                    "language_instruction": tfds.features.Text(),
                }),
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image_primary": tfds.features.Image(shape=(360, 640, 3)),
                        "image_lidar": tfds.features.Image(shape=(360, 640, 3)),
                        "image_wrist": tfds.features.Image(shape=(360, 640, 3)),
                        "joint_state": tfds.features.Tensor(shape=(14,), dtype=tf.float32),
                        "finger_contact_forces": tfds.features.Tensor(shape=(2,), dtype=tf.float32),
                        "finger_contact_force_vectors_world": tfds.features.Tensor(shape=(2, 3), dtype=tf.float32),
                        "finger_contact_normal_forces": tfds.features.Tensor(shape=(2,), dtype=tf.float32),
                        "target_book_linear_velocity_world": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "target_book_angular_velocity_world": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "target_book_net_contact_force_world": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "finger_contact_force_source": tfds.features.Text(),
                        "gripper_opening_m": tfds.features.Scalar(dtype=tf.float32),
                        "target_book_width_m": tfds.features.Scalar(dtype=tf.float32),
                        "joint_positions": tfds.features.Tensor(shape=(9,), dtype=tf.float32),
                        "joint_velocities": tfds.features.Tensor(shape=(9,), dtype=tf.float32),
                        "joint_accelerations": tfds.features.Tensor(shape=(9,), dtype=tf.float32),
                        "joint_efforts": tfds.features.Tensor(shape=(9,), dtype=tf.float32),
                        "tcp_position": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "tcp_rotation": tfds.features.Tensor(shape=(3, 3), dtype=tf.float32),
                        "target_center": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "target_contact": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "target_rotation": tfds.features.Tensor(shape=(3, 3), dtype=tf.float32),
                        "target_dimensions": tfds.features.Tensor(shape=(3,), dtype=tf.float32),
                        "target_mass_kg": tfds.features.Scalar(dtype=tf.float32),
                        "parallelism_error_rad": tfds.features.Scalar(dtype=tf.float32),
                        "stage": tfds.features.Text(),
                    }),
                    "action": tfds.features.Tensor(shape=(8,), dtype=tf.float32),
                    "task_description": tfds.features.Text(),
                    "reward": tfds.features.Scalar(dtype=tf.float32),
                    "discount": tfds.features.Scalar(dtype=tf.float32),
                    "is_first": tfds.features.Scalar(dtype=tf.bool),
                    "is_last": tfds.features.Scalar(dtype=tf.bool),
                    "terminal": tfds.features.Scalar(dtype=tf.bool),
                }),
            }),
            supervised_keys=None,
        )

    def _split_generators(self, dl_manager):
        root = Path(dl_manager.manual_dir)
        episodes = sorted(path for path in root.glob("episode_*") if (path / "episode.json").is_file())
        successful = []
        for path in episodes:
            summary = json.loads((path / "episode.json").read_text(encoding="utf-8"))
            automatic_success = summary.get("success") and summary.get("completed_stages") == REQUIRED_STAGES
            manual_success = summary.get("success") and summary.get("collection_mode") == "manual" and summary.get("human_accepted")
            if automatic_success or manual_success:
                successful.append(path)
        if len(successful) < 2:
            raise ValueError("至少需要两条成功示范，才能建立训练和验证划分")
        summaries = {path: json.loads((path / "episode.json").read_text(encoding="utf-8")) for path in successful}
        scene_ids = sorted({summary.get("scene_id", "default") for summary in summaries.values()})
        if len(scene_ids) > 1:
            validation_ids = set(scene_ids[::5])
            if len(validation_ids) == len(scene_ids):
                validation_ids = {scene_ids[-1]}
            validation = [
                path for path in successful
                if summaries[path].get("scene_id", "default") in validation_ids
            ]
        else:
            target_ids = sorted({summary["target_id"] for summary in summaries.values()})
            if len(target_ids) < 2:
                raise ValueError("同场景 RLDS 划分至少需要两本不同目标书")
            validation = [path for path in successful if summaries[path]["target_id"] == target_ids[-1]]
        train = [path for path in successful if path not in validation]
        if not train or not validation:
            raise ValueError("训练或验证划分为空；请采集更多不同书本或场景的成功示范")
        return {
            "train": self._generate_examples(train),
            "validation": self._generate_examples(validation),
        }

    def _generate_examples(self, episodes):
        for episode in episodes:
            summary = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
            target = summary["target"]
            if not target.get("title") or target["title"] not in summary.get("task_description", ""):
                raise ValueError(f"VLA episode 指令没有使用对应书名: {episode}")
            records = [json.loads(line) for line in (episode / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
            physics = summary["target"]["book_physics"]
            dimensions = [physics["width_m"], physics["depth_m"], physics["height_m"]]
            steps = []
            for index, record in enumerate(records):
                physical = record["physical_state"]
                last = index == len(records) - 1
                steps.append({
                    "observation": {
                        "image_primary": str(episode / record["image_primary"]),
                        "image_lidar": str(episode / record["image_lidar"]),
                        "image_wrist": str(episode / record["image_lidar"]),
                        "joint_state": np.asarray(
                            physical["positions"][:7] + [physical["positions"][7]]
                            + np.asarray(physical["finger_contact_force_vectors_world_n"], dtype=np.float32).ravel().tolist(),
                            dtype=np.float32,
                        ),
                        "finger_contact_forces": np.asarray(physical["finger_contact_forces_n"], dtype=np.float32),
                        "finger_contact_force_vectors_world": np.asarray(physical["finger_contact_force_vectors_world_n"], dtype=np.float32),
                        "finger_contact_normal_forces": np.asarray(physical["finger_contact_normal_forces_n"], dtype=np.float32),
                        "target_book_linear_velocity_world": np.asarray(physical["target_book_linear_velocity_world"], dtype=np.float32),
                        "target_book_angular_velocity_world": np.asarray(physical["target_book_angular_velocity_world"], dtype=np.float32),
                        "target_book_net_contact_force_world": np.asarray(physical["target_book_net_contact_force_world_n"], dtype=np.float32),
                        "finger_contact_force_source": physical.get("finger_contact_force_source", "unknown"),
                        "gripper_opening_m": np.asarray(physical["gripper_opening_m"], dtype=np.float32),
                        "target_book_width_m": np.asarray(physical["target_book_width_m"], dtype=np.float32),
                        "joint_positions": np.asarray(physical["positions"], dtype=np.float32),
                        "joint_velocities": np.asarray(physical["velocities"], dtype=np.float32),
                        "joint_accelerations": np.asarray(physical["accelerations"], dtype=np.float32),
                        "joint_efforts": np.asarray(physical["efforts"], dtype=np.float32),
                        "tcp_position": np.asarray(physical["tcp_base"], dtype=np.float32)[:3, 3],
                        "tcp_rotation": np.asarray(physical["tcp_base"], dtype=np.float32)[:3, :3],
                        "target_center": np.asarray(summary["target"]["center_base"], dtype=np.float32),
                        "target_contact": np.asarray(summary["target"]["contact_base"], dtype=np.float32),
                        "target_rotation": np.asarray(summary["target"]["rotation"], dtype=np.float32),
                        "target_dimensions": np.asarray(dimensions, dtype=np.float32),
                        "target_mass_kg": np.asarray(physics["mass_kg"], dtype=np.float32),
                        "parallelism_error_rad": np.asarray(physical["grasp_plane_parallelism_error_rad"], dtype=np.float32),
                        "stage": record["stage"],
                    },
                    "action": np.asarray(record["action"], dtype=np.float32),
                    "task_description": summary["task_description"],
                    "reward": float(last),
                    "discount": 1.0,
                    "is_first": index == 0,
                    "is_last": last,
                    "terminal": last,
                })
            yield episode.name, {
                "steps": steps,
                "task": {"language_instruction": summary["task_description"]},
            }
