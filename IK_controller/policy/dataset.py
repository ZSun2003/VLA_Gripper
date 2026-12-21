import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "IK_controller"))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset

from IK_controller.policy.contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_STD_FLOOR,
    LOCKED_STAGES,
    OBS_HORIZON,
    relative_joint_delta,
    STAGES,
    metadata,
    observation,
)


STAGE_GOALS = {
    "raise": ("raise_base", "raise_rotation"),
    "align": ("pregrasp_base", "rotation"),
    "preclose": ("aim_base", "contact_rotation"),
    "move_to_aim": ("aim_base", "contact_rotation"),
    "confirm_hold": ("aim_base", "contact_rotation"),
    "insert": ("contact_base", "contact_rotation"),
    "close": ("contact_base", "contact_rotation"),
    "lock_relative_pose": ("contact_base", "contact_rotation"),
    "extract": ("extract_base", "contact_rotation"),
    "prepare_presentation": ("prepare_base", "contact_rotation"),
    "rotate_to_user": ("present_base", "presentation_rotation"),
    "lower_to_1500": ("lower_base", "presentation_rotation"),
    "extend_to_user": ("extend_base", "presentation_rotation"),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def goal_for_step(step, target):
    goal = step["physical_state"].get("policy_target_tcp_base")
    if goal is not None:
        return np.asarray(goal, dtype=float)
    position_key, rotation_key = STAGE_GOALS[step["stage"]]
    result = np.eye(4)
    result[:3, :3] = target[rotation_key]
    result[:3, 3] = target[position_key]
    return result


def step_observation(step, target):
    physical = step["physical_state"]
    return observation(
        physical["positions"],
        physical["velocities"],
        physical["tcp_base"],
        goal_for_step(step, target),
        physical["finger_contact_force_vectors_world_n"],
        np.abs(physical["finger_contact_normal_forces_n"]),
        physical["target_book_width_m"] if (
            target.get("thickness_measurement", {}).get("selected_source") == "scene_manifest_omniscient"
            or step.get("lidar_active", False)
        ) else 0.0,
        step["stage"],
        physical["grasp_plane_parallelism_error_rad"],
        step.get("lidar_active", False),
        step.get("lidar_point_counts", {}).get("up", 0),
        physical.get("target_book_center_prior_world", target["center_world"]),
        step["stage"] in LOCKED_STAGES,
        physical["force_epoch"],
    )


def episode_arrays(episode_dir, allow_kinematic=False):
    episode_dir = Path(episode_dir)
    result = read_json(episode_dir / "episode.json")
    if not result.get("success") or not result.get("completed_stages"):
        raise ValueError(f"只接受完整成功 episode: {episode_dir}")
    if result["completed_stages"] != list(STAGES):
        raise ValueError(f"episode 阶段不完整: {episode_dir}")
    physics_mode = result.get("physics_mode", "local")
    if physics_mode == "kinematic" and not allow_kinematic:
        raise ValueError("运动学 episode 只有显式允许后才能训练，不能冒充全力学样本")
    if physics_mode != "kinematic" and not result.get("contact_force_metrics", {}).get("full_vectors_recorded"):
        raise ValueError(f"episode 缺少完整三维力向量: {episode_dir}")
    target = result["target"]
    if not target.get("title") or not target.get("book_id"):
        raise ValueError(f"episode 缺少书名或书目编号: {episode_dir}")
    instruction = result.get("task_description")
    if instruction != target.get("instruction") or target["title"] not in instruction:
        raise ValueError(f"episode 指令没有使用对应书名: {episode_dir}")
    steps = [json.loads(line) for line in (episode_dir / "steps.jsonl").read_text().splitlines()]
    if len(steps) <= ACTION_HORIZON:
        raise ValueError(f"episode 太短: {episode_dir}")
    observations = np.stack([step_observation(step, result["target"]) for step in steps[:-1]])
    states = np.asarray([step["physical_state"]["positions"] for step in steps[:-1]], dtype=np.float32)
    next_states = np.asarray([step["physical_state"]["positions"] for step in steps[1:]], dtype=np.float32)
    teacher_actions = np.asarray([step["action"] for step in steps[1:]], dtype=np.float32)
    actions = relative_joint_delta(states[:, :ACTION_DIM], teacher_actions)
    if actions.shape != (len(steps) - 1, ACTION_DIM) or not np.isfinite(actions).all():
        raise ValueError(f"动作维度或数值无效: {episode_dir} {actions.shape}")
    lock = result["constraint_assist"]
    tcp_to_book = np.linalg.inv(lock["tcp_world_at_lock"]) @ lock["book_world_at_lock"]
    extras = {
        "states": states,
        "next_states": next_states,
        "teacher_actions": teacher_actions,
        "target_poses": np.asarray([goal_for_step(step, result["target"]) for step in steps[:-1]], dtype=np.float64),
        "timestamps": np.asarray([step["timestamp"] for step in steps[:-1]], dtype=np.float64),
        "phase_ids": np.asarray([STAGES.index(step["stage"]) for step in steps[:-1]], dtype=np.int16),
        "tcp_to_book": tcp_to_book,
        "book_height_m": np.asarray(result["target"]["book_physics"]["height_m"]),
        "source_preclose_gap_m": np.asarray(result["target"]["finger_surface_gap_m"]),
        "target_id": np.asarray(result["target_id"]),
        "instruction": np.asarray(instruction),
        "book_title": np.asarray(target["title"]),
        "book_id": np.asarray(str(target["book_id"])),
        "physics_mode": np.asarray(physics_mode),
        "omniscient_mode": np.asarray(bool(result.get("omniscient_mode", False))),
        "thickness_source": np.asarray(target.get("thickness_measurement", {}).get("selected_source", "up_lidar")),
        "scene_id": np.asarray(str(result.get("scene_id", ""))),
        "source_episode": np.asarray(str(episode_dir)),
        "scene_manifest": np.asarray(str(result.get("scene_manifest") or PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json")),
        "scene_urdf": np.asarray(str(result.get("scene_urdf") or PROJECT_ROOT / "Gripper_models/Environment_models" / "vla_gripper_bookshelf_scene.urdf")),
        "lidar_active_frames": np.asarray(sum(bool(step.get("lidar_active")) for step in steps[:-1])),
        "lidar_point_samples": np.asarray(sum(step.get("lidar_point_counts", {}).get("up", 0) > 0 for step in steps[:-1])),
        "lidar_max_points": np.asarray(max([step.get("lidar_point_counts", {}).get("up", 0) for step in steps[:-1]] or [0])),
        "success": np.asarray([True]),
    }
    return observations, actions, extras


def save_dataset(output, inputs, holdout_target=None, test_target=None, holdout_scene=None, test_scene=None, allow_kinematic=False):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"训练输出目录必须为空: {output}")
    if (holdout_scene or test_scene) and (holdout_target or test_target):
        raise ValueError("按场景划分与按书本划分不能混用")
    scene_split = bool(holdout_scene or test_scene)
    source = []
    for root in inputs:
        for directory in sorted(Path(root).glob("episode_*")):
            result = read_json(directory / "episode.json")
            if result.get("success"):
                source.append((directory, result["target_id"], str(result.get("scene_id", ""))))
    if len(source) < 2:
        raise ValueError("至少需要两个不同成功 episode，不能伪造训练/验证划分")
    if scene_split and any(not scene for _, _, scene in source):
        raise ValueError("按场景划分要求每个成功 episode 都包含 scene_id")
    if scene_split:
        holdout_scene = holdout_scene or sorted({scene for _, _, scene in source if scene != test_scene})[-1]
    else:
        holdout_target = holdout_target or sorted({target for _, target, _ in source if target != test_target})[-1]
    holdout = holdout_scene if scene_split else holdout_target
    test = test_scene if scene_split else test_target
    train = [entry for entry in source if entry[2 if scene_split else 1] not in {holdout, test}]
    validation = [entry for entry in source if entry[2 if scene_split else 1] == holdout]
    test_entries = [entry for entry in source if entry[2 if scene_split else 1] == test]
    if not train or not validation:
        raise ValueError(f"目标 {holdout} 无法形成独立训练/验证划分")
    if test and not test_entries:
        raise ValueError(f"目标 {test} 无法形成独立测试集")
    summaries = {}
    splits = (("train", train), ("validation", validation), ("test", test_entries)) if test else (("train", train), ("validation", validation))
    for split, episodes in splits:
        split_dir = output / split
        (split_dir / "episodes").mkdir(parents=True, exist_ok=True)
        descriptions = []
        for index, (directory, target, scene) in enumerate(episodes):
            observations, actions, extras = episode_arrays(directory, allow_kinematic=allow_kinematic)
            descriptions.append({
                "source": str(directory), "target_id": target, "scene_id": scene,
                "instruction": str(extras["instruction"]),
                "book_title": str(extras["book_title"]),
                "book_id": str(extras["book_id"]),
                "physics_mode": str(extras["physics_mode"]),
                "omniscient_mode": bool(extras["omniscient_mode"]),
                "thickness_source": str(extras["thickness_source"]),
                "steps": len(actions), "preclose_gap_m": float(extras["source_preclose_gap_m"]),
                "lidar_active_frames": int(extras["lidar_active_frames"]),
                "lidar_point_samples": int(extras["lidar_point_samples"]),
                "lidar_max_points": int(extras["lidar_max_points"]),
            })
            path = split_dir / "episodes" / f"episode_{index:06d}.npz"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, observations=observations, actions=actions, **extras)
            os.replace(temporary, path)
        contract = metadata(
            [entry["source"] for entry in descriptions] if split == "train" else [],
            [entry["source"] for entry in descriptions] if split == "validation" else [],
            [entry["source"] for entry in descriptions] if split == "test" else [],
        )
        contract["split_strategy"] = "scene_id" if scene_split else "target_id"
        modes = {entry["physics_mode"] for entry in descriptions}
        if len(modes) != 1:
            raise ValueError(f"同一数据划分不能混合物理模式: {sorted(modes)}")
        contract["physics_mode"] = modes.pop()
        contract["omniscient_modes"] = sorted({entry["omniscient_mode"] for entry in descriptions})
        contract["thickness_sources"] = sorted({entry["thickness_source"] for entry in descriptions})
        contract["scene_ids"] = sorted({entry["scene_id"] for entry in descriptions})
        (split_dir / "metadata.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
        arrays = [load_episode(path) for path in sorted((split_dir / "episodes").glob("*.npz"))]
        summaries[split] = {
            **contract,
            "episodes": descriptions,
            "steps": int(sum(len(array["actions"]) for array in arrays)),
            "training_windows": int(sum(len(array["actions"]) - ACTION_HORIZON + 1 for array in arrays)),
            "phase_frame_counts": {
                stage: int(sum(np.count_nonzero(array["phase_ids"] == index) for array in arrays))
                for index, stage in enumerate(STAGES)
            },
        }
    (output / "dataset_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def require_lidar_episodes(episodes):
    missing = [
        str(episode["source_episode"])
        for episode in episodes
        if int(episode.get("lidar_point_samples", 0)) <= 0
    ]
    if missing:
        raise ValueError(f"以下 episode 没有真实雷达点云记录，不能用于新训练: {missing}")


def load_metadata(root):
    data = read_json(Path(root) / "metadata.json")
    for key in ("obs_dim", "action_dim", "obs_horizon", "horizon", "observation_schema", "task_geometry_hash"):
        if key not in data:
            raise ValueError(f"数据集缺少契约字段 {key}")
    data.setdefault("action_encoding", "absolute_joint_v1")
    return data


def load_episode(path, contract=None):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: np.asarray(archive[key]) for key in archive.files}
    if contract is not None:
        expected = (len(result["actions"]), contract["obs_dim"])
        if result["observations"].shape != expected:
            raise ValueError(f"观测维度错误: {result['observations'].shape} != {expected}")
        if result["actions"].shape != (len(result["actions"]), contract["action_dim"]):
            raise ValueError("动作维度错误")
    if not np.isfinite(result["observations"]).all() or not np.isfinite(result["actions"]).all():
        raise ValueError("数据包含 NaN 或 Infinity")
    if contract is not None and contract["action_encoding"] == "relative_next_joint_v1":
        for key in ("states", "next_states", "teacher_actions", "target_poses", "phase_ids"):
            if key not in result or len(result[key]) != len(result["actions"]):
                raise ValueError(f"相对动作数据缺少时间对齐字段 {key}")
        if result["states"].shape != result["next_states"].shape or not np.isfinite(result["next_states"]).all():
            raise ValueError("当前/下一状态形状或数值无效")
    return result


class WindowDataset(Dataset):
    def __init__(self, root, stride=1, balance_phases=False, max_windows=None):
        self.root = Path(root)
        self.metadata = load_metadata(self.root)
        self.episodes = [load_episode(path, self.metadata) for path in sorted((self.root / "episodes").glob("*.npz"))]
        if not self.episodes:
            raise ValueError(f"数据集为空: {self.root}")
        self.indices = [
            (episode, start)
            for episode, array in enumerate(self.episodes)
            for start in range(0, len(array["actions"]) - self.metadata["horizon"] + 1, stride)
        ]
        if max_windows is not None:
            if max_windows <= 0:
                raise ValueError("max_windows 必须为正数")
            self.indices = self.indices[:max_windows]
        self.sample_weights = None
        if balance_phases:
            phases = np.asarray([self.episodes[episode]["phase_ids"][start] for episode, start in self.indices], dtype=np.int64)
            counts = np.bincount(phases, minlength=len(STAGES))
            if not np.any(counts):
                raise ValueError("阶段均衡训练没有可用窗口")
            self.sample_weights = torch.tensor(1.0 / counts[phases], dtype=torch.float64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode, start = self.indices[index]
        array = self.episodes[episode]
        history_start = max(0, start - self.metadata["obs_horizon"] + 1)
        history = array["observations"][history_start:start + 1]
        if len(history) < self.metadata["obs_horizon"]:
            history = np.concatenate((
                np.repeat(array["observations"][:1], self.metadata["obs_horizon"] - len(history), axis=0),
                history,
            ))
        result = {
            "obs": torch.from_numpy(np.ascontiguousarray(history, dtype=np.float32)),
            "action": torch.from_numpy(np.ascontiguousarray(
                array["actions"][start:start + self.metadata["horizon"]], dtype=np.float32,
            )),
            "episode_index": torch.tensor(episode, dtype=torch.long),
            "step": torch.tensor(start, dtype=torch.long),
            "instruction": str(array.get("instruction", "")),
            "book_title": str(array.get("book_title", "")),
            "book_id": str(array.get("book_id", "")),
        }
        if self.metadata["action_encoding"] == "relative_next_joint_v1":
            result["reference_actions"] = torch.from_numpy(np.ascontiguousarray(
                array["states"][start:start + self.metadata["horizon"], :self.metadata["action_dim"]], dtype=np.float32,
            ))
            result["teacher_absolute_actions"] = torch.from_numpy(np.ascontiguousarray(
                array["teacher_actions"][start:start + self.metadata["horizon"]], dtype=np.float32,
            ))
        return result


def normalization_stats(root):
    contract = load_metadata(root)
    arrays = [load_episode(path, contract) for path in sorted((Path(root) / "episodes").glob("*.npz"))]
    observations = np.concatenate([array["observations"] for array in arrays]).astype(np.float64)
    actions = np.concatenate([array["actions"] for array in arrays]).astype(np.float64)
    return {
        "obs_mean": observations.mean(axis=0).astype(np.float32),
        "obs_std": np.maximum(observations.std(axis=0), 1e-6).astype(np.float32),
        "action_mean": actions.mean(axis=0).astype(np.float32),
        "action_std": np.maximum(actions.std(axis=0), ACTION_STD_FLOOR).astype(np.float32),
    }


def main():
    parser = argparse.ArgumentParser(description="将完整物理专家 episode 转换为 Diffusion 动作块数据集")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout-target")
    parser.add_argument("--test-target")
    parser.add_argument("--holdout-scene")
    parser.add_argument("--test-scene")
    parser.add_argument("--allow-kinematic", action="store_true", help="显式允许无力学的运动学成功轨迹，不冒充全力向量样本")
    args = parser.parse_args()
    print(json.dumps(save_dataset(
        args.output, args.inputs, args.holdout_target, args.test_target,
        holdout_scene=args.holdout_scene, test_scene=args.test_scene,
        allow_kinematic=args.allow_kinematic,
    ), indent=2))


if __name__ == "__main__":
    main()
