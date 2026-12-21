from collections import deque
import pickle

import numpy as np
import torch

from IK_controller.policy.contract import ACTION_DIM
from IK_controller.policy.diffusion_policy import load_policy_checkpoint
from IK_controller.motion_planning import nearest_arm_branch
from IK_controller.policy.residual import SafeResidualProjector


class BookPolicyRuntime:
    def __init__(self, diffusion_checkpoint, residual_checkpoint, normalization_path, kinematics, collision, target_id, item, device="auto", inference_steps=8, seed=42, replan_frames=None):
        from sb3_contrib import TQC

        self.policy, self.metadata = load_policy_checkpoint(diffusion_checkpoint, device=device)
        self.action_encoding = self.metadata["dataset_metadata"].get("action_encoding", "absolute_joint_v1")
        expected_obs_dim = self.metadata["dataset_metadata"]["obs_dim"]
        if self.policy.obs_dim != expected_obs_dim or self.policy.action_dim != ACTION_DIM:
            raise ValueError("Diffusion 检查点的观测/动作维度不匹配")
        if self.action_encoding not in ("relative_next_joint_v1", "absolute_joint_v1"):
            raise ValueError(f"不支持的动作编码: {self.action_encoding}")
        self.tqc = TQC.load(residual_checkpoint, device=device)
        if getattr(self.tqc, "book_action_encoding", "absolute_joint_v1") != self.action_encoding:
            raise ValueError("TQC 检查点动作编码不匹配")
        if getattr(self.tqc, "book_raw_observation_names", []) != list(self.policy.raw_observation_names):
            raise ValueError("TQC 与 Diffusion 的原始观测通道不一致")
        for name, expected in (
            ("book_observation_schema", self.metadata["dataset_metadata"]["observation_schema"]),
            ("book_geometry_hash", self.metadata["dataset_metadata"]["task_geometry_hash"]),
        ):
            if getattr(self.tqc, name, None) != expected:
                raise ValueError(f"TQC 检查点 {name} 不匹配")
        with open(normalization_path, "rb") as stream:
            self.normalizer = pickle.load(stream)
        if self.policy.raw_observation_names:
            from IK_controller.policy.normalization import BookVecNormalize
            if not isinstance(self.normalizer, BookVecNormalize):
                raise ValueError("原始厚度输入必须使用 BookVecNormalize")
        self.kinematics = kinematics
        self.projector = SafeResidualProjector(kinematics, collision, target_id, item)
        self.inference_steps = inference_steps
        self.seed = seed
        self.sample_frames = self.metadata["dataset_metadata"]["execute_physics_frames"] if replan_frames is None else int(replan_frames)
        if self.sample_frames <= 0:
            raise ValueError("Diffusion 重规划间隔必须为正整数物理帧")
        self.replan_source = "checkpoint" if replan_frames is None else "explicit_runtime_request"
        self.history = deque(maxlen=self.policy.obs_horizon)
        self.sample_count = 0
        self.metrics = []

    def plan(self, observation):
        """Sample an absolute joint horizon for planning, never for unvalidated execution."""
        obs = np.asarray(observation, dtype=np.float32)
        self.history.append(obs)
        with torch.inference_mode():
            chunk = self.policy.sample(np.stack(self.history), num_inference_steps=self.inference_steps,
                                       seed=self.seed + self.sample_count).detach().cpu().numpy()
        self.sample_count += 1
        if self.action_encoding == "relative_next_joint_v1":
            chunk = obs[:ACTION_DIM] + np.cumsum(chunk, axis=0)
        if chunk.shape != (self.policy.horizon, ACTION_DIM) or not np.isfinite(chunk).all():
            raise ValueError("无效的 Diffusion 关节序列")
        return chunk

    def act(self, observation, teacher_action, phase, frame, tcp_to_book=None, shelf_exit=False):
        teacher = np.asarray(teacher_action, dtype=float).reshape(ACTION_DIM)
        self.projector.shelf_exit_detected = bool(shelf_exit)
        if frame % self.sample_frames != 0:
            return teacher.copy(), {"policy_applied": False, "reason": "between_replans"}
        self.history.append(np.asarray(observation, dtype=np.float32))
        self.projector.tcp_to_book = tcp_to_book
        with torch.inference_mode():
            chunk = self.policy.sample(
                np.stack(self.history),
                num_inference_steps=self.inference_steps,
                seed=self.seed + self.sample_count,
            )
        learned_action = chunk[0].detach().cpu().numpy()
        if self.action_encoding == "relative_next_joint_v1":
            current = np.asarray(observation, dtype=float).reshape(-1)[:ACTION_DIM]
            proposed = np.append(nearest_arm_branch(self.kinematics, current[:7], current[:7] + learned_action[:7]), current[-1] + learned_action[-1])
        else:
            proposed = learned_action
        normalized = self.normalizer.normalize_obs(
            np.concatenate((observation, learned_action))[None].astype(np.float32)
        )
        residual, _ = self.tqc.predict(normalized, deterministic=True)
        candidate, projection = self.projector.project(
            teacher, proposed, residual[0], phase,
        )
        self.sample_count += 1
        metrics = {
            "frame": frame,
            "phase": phase,
            "policy_applied": True,
            "shelf_exit_detected": self.projector.shelf_exit_detected,
            "action_encoding": self.action_encoding,
            "baseline_action": learned_action,
            "residual_action": residual[0],
            "candidate_action": candidate,
            **projection,
        }
        self.metrics.append(metrics)
        return candidate, metrics
