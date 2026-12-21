import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import VecNormalize
from IK_controller.policy.normalization import BookVecNormalize
from IK_controller.policy.diffusion_policy import _torch_load

from IK_controller.policy.contract import STAGES
from IK_controller.policy.dataset import load_episode, load_metadata
from IK_controller.policy.residual import RESIDUAL_DIM
from IK_controller.policy.train_residual import make_env


def evaluation_starts(episode, horizon, per_episode, phase_balanced, per_phase, relative):
    available = len(episode["actions"]) - horizon + int(relative)
    if not phase_balanced:
        return [int(start) for start in np.linspace(0, available - 1, min(per_episode, available), dtype=int)]
    starts = []
    for phase in range(len(STAGES)):
        candidates = [
            start for start in range(available)
            if np.all(episode["phase_ids"][start:start + horizon] == phase)
        ]
        for index in np.linspace(0, len(candidates) - 1, min(per_phase, len(candidates)), dtype=int):
            starts.append(candidates[index])
    return starts


def rollouts(env, dataset, model=None, rollouts_per_episode=8, phase_balanced=False, rollouts_per_phase=2):
    contract = load_metadata(dataset)
    episodes = [load_episode(path, contract) for path in sorted((Path(dataset) / "episodes").glob("*.npz"))]
    rows = []
    relative = contract["action_encoding"] == "relative_next_joint_v1"
    for episode_index, episode in enumerate(episodes):
        starts = evaluation_starts(
            episode, env.get_attr("max_steps")[0], rollouts_per_episode,
            phase_balanced, rollouts_per_phase, relative,
        )
        for start in starts:
            env.env_method("set_evaluation_cursor", episode_index=episode_index, start=int(start))
            observations = env.reset()
            records = []
            rewards = []
            done = False
            while not done:
                if model is None:
                    action = np.zeros((1, RESIDUAL_DIM), dtype=np.float32)
                else:
                    action, _ = model.predict(observations, deterministic=True)
                observations, reward, dones, infos = env.step(action)
                records.append(infos[0])
                rewards.append(float(reward[0]))
                done = bool(dones[0])
            tolerance = [bool(row.get("tcp_within_tolerance", row["teacher_tcp_error_m"] <= 0.006)) for row in records]
            rows.append({
                "episode_index": episode_index,
                "target_id": str(episode["target_id"]),
                "start": int(start),
                "reward": float(np.mean(rewards)),
                "tcp_error_m": float(np.mean([row["teacher_tcp_error_m"] for row in records])),
                "step_success_rate": float(np.mean([row["is_success"] for row in records])),
                "all_steps_passed": all(row["is_success"] for row in records),
                "tcp_within_tolerance_rate": float(np.mean(tolerance)),
                "all_steps_within_tolerance": all(tolerance),
                "fallback_rate": float(np.mean([row["fallback"] for row in records])),
                "baseline_tcp_delta_m": float(np.mean([row["baseline_tcp_delta_m"] for row in records])),
                "phases": sorted({row["phase"] for row in records}),
            })
    return {
        "rollouts": len(rows),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "mean_tcp_error_m": float(np.mean([row["tcp_error_m"] for row in rows])),
        "step_success_rate": float(np.mean([row["step_success_rate"] for row in rows])),
        "rollout_success_rate": float(np.mean([row["all_steps_passed"] for row in rows])),
        "tcp_within_tolerance_rate": float(np.mean([row["tcp_within_tolerance_rate"] for row in rows])),
        "window_tolerance_only_rate": float(np.mean([row["all_steps_within_tolerance"] for row in rows])),
        "fallback_rate": float(np.mean([row["fallback_rate"] for row in rows])),
        "baseline_tcp_delta_m": float(np.mean([row["baseline_tcp_delta_m"] for row in rows])),
        "phase_coverage": sorted({phase for row in rows for phase in row["phases"]}),
        "details": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="在留出 episode 上对比专家、Diffusion 和 Diffusion+TQC 残差")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--rollouts-per-episode", type=int, default=8)
    parser.add_argument("--phase-balanced", action="store_true")
    parser.add_argument("--rollouts-per-phase", type=int, default=2)
    parser.add_argument("--closed-loop", action="store_true")
    args = parser.parse_args()
    if args.rollouts_per_episode <= 0 or args.rollouts_per_phase <= 0 or args.inference_steps <= 0:
        parser.error("评估窗口数和推理步数必须为正数")
    results = {}
    expert = make_env(args.validation, 1, 123, closed_loop=args.closed_loop)
    results["expert_zero_residual"] = rollouts(
        expert, args.validation,
        rollouts_per_episode=args.rollouts_per_episode,
        phase_balanced=args.phase_balanced,
        rollouts_per_phase=args.rollouts_per_phase,
    )
    expert.close()
    diffusion = make_env(args.validation, 1, 123, diffusion=args.diffusion_checkpoint, device=args.device, closed_loop=args.closed_loop, inference_steps=args.inference_steps)
    results["diffusion_zero_residual"] = rollouts(
        diffusion, args.validation,
        rollouts_per_episode=args.rollouts_per_episode,
        phase_balanced=args.phase_balanced,
        rollouts_per_phase=args.rollouts_per_phase,
    )
    diffusion.close()
    learned = make_env(args.validation, 1, 123, diffusion=args.diffusion_checkpoint, device=args.device, closed_loop=args.closed_loop, inference_steps=args.inference_steps)
    raw_names = _torch_load(args.diffusion_checkpoint)["model_config"].get("raw_observation_names", [])
    normalizer_class = BookVecNormalize if "lidar_thickness_m" in raw_names else VecNormalize
    normalized = normalizer_class.load(args.normalization, learned)
    normalized.training = False
    normalized.norm_reward = False
    model = TQC.load(args.residual_checkpoint, device=args.device)
    contract = load_metadata(args.validation)
    assert model.book_observation_schema == contract["observation_schema"]
    assert model.book_geometry_hash == contract["task_geometry_hash"]
    assert getattr(model, "book_action_encoding", "absolute_joint_v1") == contract["action_encoding"]
    results["diffusion_tqc_residual"] = rollouts(
        normalized, args.validation, model, args.rollouts_per_episode,
        args.phase_balanced, args.rollouts_per_phase,
    )
    normalized.close()
    results["scope"] = "held_out_kinematic_residual_evaluation_not_full_physical_task_success"
    results["evaluation_protocol"] = {
        "phase_balanced": args.phase_balanced,
        "closed_loop_kinematic_proprioception": args.closed_loop,
        "recorded_exteroception_when_closed_loop": args.closed_loop,
        "rollouts_per_episode": args.rollouts_per_episode,
        "rollouts_per_phase": args.rollouts_per_phase,
        "inference_steps": args.inference_steps,
        "phase_count": len(STAGES),
        "fallback_is_not_physical_failure": True,
    }
    results["diffusion_checkpoint"] = str(args.diffusion_checkpoint)
    results["residual_checkpoint"] = str(args.residual_checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in result.items() if key not in ("details", "phase_coverage")} for name, result in results.items() if isinstance(result, dict) and "details" in result}, indent=2))


if __name__ == "__main__":
    main()
