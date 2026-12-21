import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnvWrapper

from IK_controller.Manual_Ctrl import CartesianKinematics
from IK_controller.collision_model import CollisionModel
from IK_controller.policy.contract import (
    ACTION_DIM,
    STAGES,
    observation as make_observation,
    relative_joint_delta,
    rotation_log,
)
from IK_controller.policy.dataset import load_episode, load_metadata
from IK_controller.policy.diffusion_policy import load_policy_checkpoint
from IK_controller.motion_planning import nearest_arm_branch
from IK_controller.policy.residual import RESIDUAL_DIM, SafeResidualProjector


class BookResidualEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dataset, project_root, seed=42, max_steps=None, closed_loop=False, balance_stages=False):
        super().__init__()
        self.root = Path(project_root)
        self.contract = load_metadata(dataset)
        self.episodes = [load_episode(path, self.contract) for path in sorted((Path(dataset) / "episodes").glob("*.npz"))]
        if not self.episodes:
            raise ValueError("残差训练需要真实专家 episode")
        self.lidar_observation_valid = all(int(episode.get("lidar_point_samples", 0)) > 0 for episode in self.episodes)
        self.action_encoding = self.contract["action_encoding"]
        self.closed_loop = bool(closed_loop)
        self.balance_stages = bool(balance_stages)
        if self.closed_loop and self.action_encoding != "relative_next_joint_v1":
            raise ValueError("运动学闭环状态反馈要求相对动作数据")
        self.kinematics = CartesianKinematics()
        self.collision_models = {}
        self.scene_items = {}
        self.collision = None
        self.items = None
        self.scene_manifest = None
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.contract["obs_dim"] + ACTION_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (RESIDUAL_DIM,), dtype=np.float32)
        self.max_steps = max_steps or self.contract["horizon"]
        self.rng = np.random.default_rng(seed)
        self.episode = None
        self.index = 0
        self.steps = 0
        self._baseline = None
        self.live_positions = None
        self.live_velocity = None

    def set_baseline(self, action):
        self._baseline = np.asarray(action, dtype=float).reshape(ACTION_DIM).copy()

    def set_evaluation_cursor(self, episode_index, start):
        self.evaluation_cursor = {"episode_index": episode_index, "start": start}

    def use_episode_scene(self):
        default = self.root / "Gripper_models/Environment_models" / "bookshelf_scene.json"
        if "scene_manifest" not in self.episode and str(self.episode.get("scene_id") or "") not in ("", "42"):
            raise ValueError("随机场景数据集缺少 scene_manifest；必须重新转换，不能回退到默认书架")
        manifest_path = Path(str(self.episode.get("scene_manifest") or default)).expanduser().resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"episode 对应的场景清单不存在: {manifest_path}")
        key = str(manifest_path)
        if key not in self.collision_models:
            self.collision_models[key] = CollisionModel(manifest_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.scene_items[key] = {item["name"]: item for item in manifest["objects"]}
        self.scene_manifest = key
        self.collision = self.collision_models[key]
        self.items = self.scene_items[key]

    def channel(self, name):
        index = self.contract["observation_names"].index(name)
        observation_index = min(self.index, len(self.episode["observations"]) - 1)
        return float(self.episode["observations"][observation_index, index])

    def live_observation(self):
        tcp = self.kinematics.pose(self.live_positions[:7])
        target = self.episode["target_poses"][min(self.index, len(self.episode["target_poses"]) - 1)]
        forces = np.array([
            [self.channel(f"{side}_force_{axis}") for axis in ("x", "y", "z")]
            for side in ("left", "right")
        ])
        normals = np.abs([self.channel("left_normal_force"), self.channel("right_normal_force")])
        prior = np.array([self.channel(f"scene_target_prior_{axis}") for axis in ("x", "y", "z")])
        stage = STAGES[int(self.episode["phase_ids"][min(self.index, len(self.episode["phase_ids"]) - 1)])]
        parallelism = float(np.linalg.norm(rotation_log(target[:3, :3] @ tcp[:3, :3].T)))
        return make_observation(
            self.live_positions,
            self.live_velocity,
            tcp,
            target,
            forces,
            normals,
            self.channel("lidar_thickness_m"),
            stage,
            parallelism,
            bool(self.channel("lidar_active")),
            self.channel("lidar_point_fraction") * 10000.0,
            prior,
            bool(self.channel("fixed_joint_locked")),
            self.channel("force_epoch"),
        )

    def current_observation(self):
        observation_index = min(self.index, len(self.episode["actions"]) - 1)
        baseline = self.episode["actions"][observation_index] if self._baseline is None else self._baseline
        observation = self.live_observation() if self.closed_loop else self.episode["observations"][observation_index]
        return np.concatenate((observation, baseline)).astype(np.float32)

    def random_start(self, available):
        if not self.balance_stages:
            return int(self.rng.integers(available))
        phase = int(self.rng.integers(len(STAGES)))
        candidates = [
            start for start in range(available)
            if np.all(self.episode["phase_ids"][start:start + self.max_steps] == phase)
        ]
        return int(self.rng.choice(candidates)) if candidates else int(self.rng.integers(available))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is None:
            options = getattr(self, "evaluation_cursor", None)
        self.evaluation_cursor = None
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "episode_index" in options:
            episode_index = int(options["episode_index"]) % len(self.episodes)
        else:
            episode_index = int(self.rng.integers(len(self.episodes)))
        self.episode = self.episodes[episode_index]
        self.episode_index = episode_index
        self.use_episode_scene()
        relative = self.action_encoding == "relative_next_joint_v1"
        available = len(self.episode["actions"]) - self.max_steps + int(relative)
        if available < 1:
            raise ValueError("episode 长度不足")
        start = int(options.get("start", 0)) if options else None
        self.index = min(max(start, 0), available - 1) if start is not None else self.random_start(available)
        self.steps = 0
        self._baseline = None
        phase = STAGES[int(self.episode["phase_ids"][self.index])]
        target_id = str(self.episode["target_id"])
        self.projector = SafeResidualProjector(
            self.kinematics,
            self.collision,
            target_id,
            self.items[target_id],
            self.episode["tcp_to_book"],
        )
        self.projector_phase = phase
        if relative:
            self.live_positions = self.episode["states"][self.index].astype(float).copy()
            self.live_velocity = np.array([
                self.channel(f"velocity_{name}")
                for name in self.contract["action_names"] + ["finger_right_joint"]
            ])
        return self.current_observation(), {
            "target_id": target_id, "episode_index": episode_index, "scene_manifest": self.scene_manifest,
            "instruction": str(self.episode.get("instruction", "")), "book_title": str(self.episode.get("book_title", "")),
        }

    def action_references(self):
        baseline = self.episode["actions"][self.index] if self._baseline is None else self._baseline
        if self.action_encoding == "relative_next_joint_v1":
            recorded_teacher = np.asarray(self.episode["teacher_actions"][self.index], dtype=float)
            current = self.live_positions[:ACTION_DIM] if self.closed_loop else self.episode["states"][self.index, :ACTION_DIM]
            teacher = np.append(nearest_arm_branch(self.kinematics, current[:7], recorded_teacher[:7]), recorded_teacher[-1])
            proposed_arm = nearest_arm_branch(self.kinematics, current[:7], current[:7] + baseline[:7])
            proposed = np.append(proposed_arm, current[-1] + baseline[-1])
            next_positions = self.episode["next_states"][self.index]
        else:
            teacher = np.asarray(self.episode["actions"][self.index], dtype=float)
            proposed = baseline
            next_positions = self.episode["states"][self.index + 1]
        return teacher, proposed, next_positions

    def step(self, residual):
        phase = STAGES[int(self.episode["phase_ids"][self.index])]
        self.projector_phase = phase
        teacher, proposed, next_positions = self.action_references()
        candidate, projection = self.projector.project(teacher, proposed, residual, phase)
        expected_tcp = self.kinematics.pose(next_positions[:7])
        candidate_tcp = self.kinematics.pose(candidate[:7])
        tcp_error = float(np.linalg.norm(candidate_tcp[:3, 3] - expected_tcp[:3, 3]))
        if self.action_encoding == "relative_next_joint_v1":
            arm_error = float(np.linalg.norm(relative_joint_delta(next_positions[:7], candidate[:7])))
        else:
            arm_error = float(np.linalg.norm(candidate[:7] - next_positions[:7]))
        correction = np.clip(np.asarray(residual, dtype=float), -1.0, 1.0)
        reward = -20.0 * tcp_error - 2.0 * arm_error - 0.02 * float(correction @ correction)
        if projection["fallback"]:
            reward -= 0.5
        proposed_tcp = self.kinematics.pose(proposed[:7])
        teacher_tcp = self.kinematics.pose(teacher[:7])
        info = {
            **projection,
            "teacher_tcp_error_m": tcp_error,
            "teacher_arm_error": arm_error,
            "baseline_tcp_delta_m": float(np.linalg.norm(proposed_tcp[:3, 3] - teacher_tcp[:3, 3])),
            "phase": phase,
            "target_id": str(self.episode["target_id"]),
            "episode_index": self.episode_index,
            "closed_loop": self.closed_loop,
            "tcp_within_tolerance": tcp_error <= 0.006,
            "is_success": tcp_error <= 0.006 and not projection["fallback"],
        }
        if self.closed_loop:
            previous = self.live_positions.copy()
            self.live_positions[:ACTION_DIM] = candidate
            self.live_positions[-1] = candidate[-1]
            self.live_velocity = (self.live_positions - previous) / self.contract["dt"]
        self.steps += 1
        self.index += 1
        self._baseline = None
        truncated = self.steps >= self.max_steps
        return self.current_observation(), float(reward), False, truncated, info


class CentralDiffusionVecEnv(VecEnvWrapper):
    def __init__(self, env, checkpoint, device="auto", inference_steps=8, replan_interval=1, seed=42):
        super().__init__(env)
        self.policy, self.checkpoint = load_policy_checkpoint(checkpoint, device=device)
        self.obs_dim = self.policy.obs_dim
        self.inference_steps = inference_steps
        if not 1 <= replan_interval <= self.policy.horizon:
            raise ValueError("replan_interval 必须位于动作块长度范围内")
        self.replan_interval = replan_interval
        self.sample_seed = seed
        self.plan_count = 0
        self.chunk_index = 0
        self.chunks = None
        self.history = None

    def reset(self, **kwargs):
        observations = self.venv.reset(**kwargs)
        self.history = np.repeat(observations[:, None, :self.obs_dim], self.policy.obs_horizon, axis=1)
        self.chunks = None
        self.chunk_index = 0
        self.plan_count = 0
        return observations

    def step_async(self, actions):
        if self.chunks is None or self.chunk_index >= self.replan_interval:
            with torch.inference_mode():
                chunks = self.policy.sample(
                    self.history,
                    num_inference_steps=self.inference_steps,
                    seed=self.sample_seed + self.plan_count,
                )
            self.chunks = chunks.detach().cpu().numpy()
            self.chunk_index = 0
            self.plan_count += 1
        for index in range(self.num_envs):
            self.venv.env_method("set_baseline", self.chunks[index, self.chunk_index], indices=index)
        self.chunk_index += 1
        self.venv.step_async(actions)

    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        self.history = np.concatenate((self.history[:, 1:], observations[:, None, :self.obs_dim]), axis=1)
        return observations, rewards, dones, infos
