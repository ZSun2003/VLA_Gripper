import argparse
import json
import pickle
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "IK_controller"))
sys.path.insert(0, str(PROJECT_ROOT))

from sb3_contrib import TQC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from IK_controller.policy.normalization import BookVecNormalize

from IK_controller.policy.contract import geometry_hash_supported, task_geometry_hash
from IK_controller.policy.dataset import load_metadata
from IK_controller.policy.diffusion_policy import resolve_device, seed_everything
from IK_controller.policy.residual_env import BookResidualEnv, CentralDiffusionVecEnv


REFERENCE = "https://github.com/ZSun2003/In_Hand_Manipulation_PROJECT/blob/main/Diffusion/train_residual.py"


def make_env(dataset, workers, seed, diffusion=None, device="auto", inference_steps=8, max_steps=None, replan_interval=1, closed_loop=False, balance_stages=False):
    factories = [
        (lambda index=index: BookResidualEnv(
            dataset, PROJECT_ROOT, seed=seed + index, max_steps=max_steps,
            closed_loop=closed_loop, balance_stages=balance_stages,
        ))
        for index in range(workers)
    ]
    env = DummyVecEnv(factories) if workers == 1 else SubprocVecEnv(factories, start_method="spawn")
    if diffusion is not None:
        env = CentralDiffusionVecEnv(
            env, diffusion, device=device, inference_steps=inference_steps, seed=seed,
            replan_interval=replan_interval,
        )
    return VecMonitor(env)


def main():
    parser = argparse.ArgumentParser(description="在 Diffusion 基线上训练书本任务的有界 TQC 残差策略")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gradient-steps", type=int, default=-1)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--learning-starts", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--diffusion-device", default="auto")
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--replan-interval", type=int, default=1)
    parser.add_argument("--closed-loop", action="store_true", help="传递候选关节状态；力/雷达等外部观测仍取记录值")
    parser.add_argument("--balance-stages", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-vecnormalize", type=Path)
    parser.add_argument("--resume-replay-buffer", type=Path)
    parser.add_argument("--save-replay-buffer", action="store_true")
    parser.add_argument("--save-every", type=int, default=10000)
    args = parser.parse_args()
    if min(args.timesteps, args.workers, args.batch_size, args.buffer_size, args.learning_starts) <= 0:
        parser.error("训练步数、并行数、batch、buffer 和 learning-starts 必须为正数")
    if args.buffer_size < args.learning_starts:
        parser.error("buffer-size 不能小于 learning-starts")
    if args.gradient_steps == 0 or args.gradient_steps < -1:
        parser.error("gradient-steps 必须为正数，或 -1（每个环境转移更新一次）")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    metadata = load_metadata(args.dataset)
    if metadata.get("language_instruction_source") != "book_title_target_instruction_v1":
        raise ValueError("残差训练必须使用包含书名指令的新数据集")
    if not geometry_hash_supported(metadata):
        raise ValueError("当前机械臂/场景几何与训练数据不一致")
    env = make_env(
        args.dataset, args.workers, args.seed,
        diffusion=args.diffusion_checkpoint, device=args.diffusion_device,
        inference_steps=args.inference_steps,
        replan_interval=args.replan_interval,
        closed_loop=args.closed_loop,
        balance_stages=args.balance_stages,
    )
    if not all(env.get_attr("lidar_observation_valid")):
        raise ValueError("残差训练要求每个 episode 都有真实雷达点云记录")
    if args.resume:
        normalization_path = args.resume_vecnormalize or args.resume.with_suffix(".vecnormalize.pkl")
        normalized = BookVecNormalize.load(normalization_path, env)
    else:
        normalized = BookVecNormalize(env, training=True, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0, gamma=0.995)
    normalized.training = True
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        model = TQC.load(args.resume, env=normalized, device=device)
        for name, expected in (("book_observation_schema", metadata["observation_schema"]), ("book_geometry_hash", metadata["task_geometry_hash"])):
            if getattr(model, name, None) != expected:
                raise ValueError(f"残差检查点 {name} 不匹配")
        if getattr(model, "book_action_encoding", "absolute_joint_v1") != metadata["action_encoding"]:
            raise ValueError("残差检查点动作编码不匹配")
        if getattr(model, "book_raw_observation_names", []) != ["lidar_thickness_m"]:
            raise ValueError("旧残差模型不能直接续训到原始厚度输入，请使用新输出目录从头训练")
        if args.resume_replay_buffer:
            with open(args.resume_replay_buffer, "rb") as stream:
                replay_n_envs = pickle.load(stream).n_envs
            if replay_n_envs != normalized.num_envs:
                raise ValueError(
                    f"回放池为 {replay_n_envs} 环境，当前为 {normalized.num_envs} 环境；"
                    "改变并行数时请省略 --resume-replay-buffer，重新收集预热经验"
                )
            model.load_replay_buffer(args.resume_replay_buffer)
    else:
        model = TQC(
            "MlpPolicy", normalized,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            tau=0.005,
            gamma=0.995,
            train_freq=(1, "step"),
            gradient_steps=args.gradient_steps,
            ent_coef="auto_0.1",
            top_quantiles_to_drop_per_net=2,
            policy_kwargs={"net_arch": {"pi": [256, 256], "qf": [256, 256]}, "n_critics": 2, "n_quantiles": 25},
            device=device,
            seed=args.seed,
            verbose=1,
        )
    model.book_observation_schema = metadata["observation_schema"]
    model.book_geometry_hash = metadata["task_geometry_hash"]
    model.book_action_encoding = metadata["action_encoding"]
    model.book_raw_observation_names = ["lidar_thickness_m"]
    model.batch_size = args.batch_size
    model.gradient_steps = args.gradient_steps
    replay_warm_started = bool(args.resume and args.resume_replay_buffer)
    model.learning_starts = (
        int(model.num_timesteps) + args.learning_starts
        if args.resume and not replay_warm_started else args.learning_starts
    )
    callback = CheckpointCallback(
        save_freq=max(args.save_every // args.workers, 1),
        save_path=str(args.output / "snapshots"),
        name_prefix="residual_tqc",
        save_replay_buffer=args.save_replay_buffer,
        save_vecnormalize=True,
    ) if args.save_every else None
    print(json.dumps({
        "algorithm": "TQC_residual_on_Diffusion",
        "device": str(device),
        "workers": args.workers,
        "timesteps": args.timesteps,
        "observation_schema": metadata["observation_schema"],
        "reference": REFERENCE,
        "scope": "kinematic_residual_training_requires_full_physics_evaluation",
    }), flush=True)
    initial_timesteps = int(model.num_timesteps)
    started = time.monotonic()
    try:
        model.learn(total_timesteps=args.timesteps, callback=callback, reset_num_timesteps=args.resume is None)
        training_seconds = time.monotonic() - started
        model.save(args.output / "residual_tqc.zip")
        normalized.save(args.output / "residual_tqc.vecnormalize.pkl")
        if args.save_replay_buffer:
            model.save_replay_buffer(args.output / "residual_tqc.replay_buffer.pkl")
        report = {
            "algorithm": "TQC",
            "baseline": "action_chunk_diffusion_with_central_batched_ddim",
            "timesteps": args.timesteps,
            "num_timesteps": int(model.num_timesteps),
            "new_timesteps": int(model.num_timesteps) - initial_timesteps,
            "training_wall_time_s": training_seconds,
            "environment_steps_per_second": (int(model.num_timesteps) - initial_timesteps) / training_seconds,
            "diffusion_replan_interval_dataset_steps": args.replan_interval,
            "policy_replan_frames": metadata["execute_physics_frames"],
            "language_instruction_source": metadata.get("language_instruction_source"),
            "diffusion_inference_steps": args.inference_steps,
            "action_encoding": metadata["action_encoding"],
            "closed_loop_kinematic_proprioception": args.closed_loop,
            "recorded_exteroception_during_closed_loop": args.closed_loop,
            "scene_geometry_source": "episode_scene_manifest",
            "raw_observation_names": ["lidar_thickness_m"],
            "balance_stages": args.balance_stages,
            "workers": args.workers,
            "batch_size": int(model.batch_size),
            "gradient_steps": int(model.gradient_steps),
            "learning_starts_absolute": int(model.learning_starts),
            "replay_buffer_warm_started": replay_warm_started,
            "resume_checkpoint": str(args.resume) if args.resume else None,
            "network_architecture": model.policy_kwargs["net_arch"],
            "n_critics": 2,
            "n_quantiles": 25,
            "top_quantiles_to_drop_per_net": 2,
            "ent_coef": "auto_0.1",
            "observation_schema": metadata["observation_schema"],
            "task_geometry_hash": metadata["task_geometry_hash"],
            "checkpoint": str(args.output / "residual_tqc.zip"),
            "normalization": str(args.output / "residual_tqc.vecnormalize.pkl"),
            "scope": "bounded_kinematic_residual_not_full_physical_success",
            "reference_implementation": REFERENCE,
        }
        (args.output / "residual_training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        normalized.close()


if __name__ == "__main__":
    main()
