import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, WeightedRandomSampler

from IK_controller.Manual_Ctrl import CartesianKinematics
from IK_controller.policy.contract import CHECKPOINT_FORMAT_VERSION, geometry_hash_supported, rotation_log, task_geometry_hash
from IK_controller.policy.dataset import WindowDataset, normalization_stats, require_lidar_episodes
from IK_controller.policy.diffusion_policy import DiffusionPolicy, ExponentialMovingAverage, _torch_load, load_policy_checkpoint, resolve_device, seed_everything


REFERENCE = "https://github.com/ZSun2003/In_Hand_Manipulation_PROJECT/tree/main/Diffusion"
SELECTION_METRIC = "max_tcp_position_rmse_over_6mm_and_rotation_rmse_over_0_5deg"


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(item) for item in value)
    return value


def save_checkpoint(path, policy, ema, optimizer, scheduler, metadata, epoch, step, best, history, args, deployment_score=None, deployment_metrics=None):
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": policy.model_config(),
        "model_state": cpu_state(policy.state_dict()),
        "ema_state": ema.state_dict(cpu=True),
        "optimizer_state": cpu_state(optimizer.state_dict()),
        "scheduler_state": cpu_state(scheduler.state_dict()),
        "dataset_metadata": metadata,
        "task_geometry_hash": task_geometry_hash(),
        "epoch": epoch,
        "global_step": step,
        "best_validation_loss": best,
        "best_deployment_score": deployment_score,
        "deployment_metrics": deployment_metrics,
        "deployment_state_key": "ema_state",
        "selection_metric": SELECTION_METRIC,
        "history": history,
        "train_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "reference_implementation": REFERENCE,
        "algorithm": "state_conditioned_action_chunk_ddpm_ddim_ema",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def evaluate_loss(policy, loader, device):
    policy.eval()
    losses = []
    generator = torch.Generator(device="cpu").manual_seed(20261204)
    with torch.no_grad():
        for batch in loader:
            loss = policy.compute_loss(
                batch["obs"].to(device),
                batch["action"].to(device),
                generator=generator,
            )
            losses.append(float(loss))
    policy.train()
    return float(np.mean(losses)) if losses else float("inf")


def evaluate_actions(policy, loader, device, inference_steps):
    policy.eval()
    errors = []
    normalized_errors = []
    predicted_chunks = []
    target_chunks = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= 8:
                break
            predicted = policy.sample(
                batch["obs"].to(device),
                num_inference_steps=inference_steps,
                seed=1000 + index,
            )
            target = batch["action"].to(device)
            errors.append((predicted - target).cpu().numpy())
            normalized_errors.append(((predicted - target) / policy.action_std).cpu().numpy())
            if loader.dataset.metadata["action_encoding"] == "relative_next_joint_v1":
                predicted_for_pose = batch["reference_actions"].to(device) + predicted
                target_for_pose = batch["teacher_absolute_actions"].to(device)
            else:
                predicted_for_pose = predicted
                target_for_pose = target
            predicted_chunks.append(predicted_for_pose.cpu().numpy())
            target_chunks.append(target_for_pose.cpu().numpy())
    policy.train()
    if not errors:
        return {}
    error = np.concatenate(errors)
    normalized_error = np.concatenate(normalized_errors)
    action_nrmse = np.sqrt(np.square(normalized_error).mean(axis=(0, 1)))
    predicted = np.concatenate(predicted_chunks).reshape(-1, 8)
    target = np.concatenate(target_chunks).reshape(-1, 8)
    kinematics = CartesianKinematics()
    tcp_errors = []
    rotation_errors = []
    for candidate, expected in zip(predicted, target):
        candidate_pose = kinematics.pose(candidate[:7])
        expected_pose = kinematics.pose(expected[:7])
        tcp_errors.append(candidate_pose[:3, 3] - expected_pose[:3, 3])
        rotation_errors.append(rotation_log(candidate_pose[:3, :3] @ expected_pose[:3, :3].T))
    violations = (predicted[:, :7] < kinematics.lower) | (predicted[:, :7] > kinematics.upper)
    tcp_position_rmse = float(np.sqrt(np.square(tcp_errors).mean()))
    tcp_rotation_rmse = float(np.sqrt(np.square(rotation_errors).mean()))
    selection_score = max(tcp_position_rmse / 0.006, tcp_rotation_rmse / np.deg2rad(0.5))
    return {
        "action_rmse": np.sqrt(np.square(error).mean(axis=(0, 1))).tolist(),
        "action_mae": np.abs(error).mean(axis=(0, 1)).tolist(),
        "action_nrmse": action_nrmse.tolist(),
        "selection_score": selection_score,
        "selection_metric": SELECTION_METRIC,
        "tcp_position_rmse_m": tcp_position_rmse,
        "tcp_rotation_rmse_rad": tcp_rotation_rmse,
        "joint_limit_violation_rate": float(violations.mean()),
        "windows": int(error.shape[0]),
        "ddim_inference_steps": inference_steps,
    }


def deployed_ema_policy(policy, ema, device):
    candidate = DiffusionPolicy(**policy.model_config()).to(device)
    candidate.load_state_dict(ema.state_dict())
    candidate.eval()
    return candidate


def main():
    parser = argparse.ArgumentParser(description="训练书本任务动作块 Diffusion Policy，复用 in-hand DDPM/DDIM/EMA")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--prediction-type", choices=("epsilon", "x0"), default="epsilon")
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--balance-stages", action="store_true")
    parser.add_argument("--train-windows-limit", type=int)
    parser.add_argument("--validation-windows-limit", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        parser.error("epochs、batch-size 和 learning-rate 必须为正数")
    if args.val_every <= 0 or args.log_every <= 0:
        parser.error("val-every 和 log-every 必须为正数")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    train = WindowDataset(args.dataset, balance_phases=args.balance_stages, max_windows=args.train_windows_limit)
    validation = WindowDataset(args.validation, max_windows=args.validation_windows_limit)
    require_lidar_episodes(train.episodes + validation.episodes)
    for key in ("obs_dim", "action_dim", "obs_horizon", "horizon", "observation_schema", "task_geometry_hash", "action_encoding"):
        if train.metadata[key] != validation.metadata[key]:
            raise ValueError(f"训练/验证契约不一致: {key}")
    if not geometry_hash_supported(train.metadata):
        raise ValueError("当前机械臂/场景几何与数据集不一致")
    if train.metadata.get("physics_mode", "local") != validation.metadata.get("physics_mode", "local"):
        raise ValueError("训练/验证的物理模式不一致")
    metadata = dict(train.metadata)
    if metadata.get("language_instruction_source") != "book_title_target_instruction_v1":
        raise ValueError("新训练必须重新转换包含书名指令的 episode，不能沿用颜色指令数据")
    metadata["validation_sources"] = validation.metadata["validation_episodes"]
    sampler = None
    if args.balance_stages:
        sampler = WeightedRandomSampler(
            train.sample_weights,
            num_samples=len(train),
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0)
    policy = DiffusionPolicy(
        obs_dim=train.metadata["obs_dim"], action_dim=train.metadata["action_dim"],
        obs_horizon=train.metadata["obs_horizon"], horizon=train.metadata["horizon"],
        num_diffusion_steps=args.diffusion_steps, hidden_dim=args.hidden_dim,
        depth=args.depth, dropout=args.dropout, prediction_type=args.prediction_type,
        raw_observation_names=("lidar_thickness_m",),
    ).to(device)
    policy.set_normalization(normalization_stats(args.dataset))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ema = ExponentialMovingAverage(policy, decay=args.ema_decay)
    start_epoch = 0
    step = 0
    best = float("inf")
    best_score = float("inf")
    history = []
    if args.resume:
        resumed, checkpoint = _torch_load(args.resume)
        if checkpoint["dataset_metadata"]["observation_schema"] != metadata["observation_schema"]:
            raise ValueError("恢复训练契约不一致")
        if checkpoint["dataset_metadata"].get("action_encoding", "absolute_joint_v1") != metadata["action_encoding"]:
            raise ValueError("恢复训练动作编码不一致")
        if checkpoint["model_config"].get("raw_observation_names", []) != list(policy.raw_observation_names):
            raise ValueError("恢复训练的原始观测通道不一致")
        policy.load_state_dict(checkpoint["model_state"])
        if checkpoint.get("ema_state"):
            ema.load_state_dict(checkpoint["ema_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = checkpoint["epoch"] + 1
        step = checkpoint["global_step"]
        best = checkpoint.get("best_validation_loss", best)
        best_score = checkpoint.get("best_deployment_score", best_score)
        history = checkpoint.get("history", [])
    print(json.dumps({
        "device": str(device), "train_windows": len(train), "validation_windows": len(validation),
        "obs_dim": policy.obs_dim, "action_dim": policy.action_dim, "horizon": policy.horizon,
        "action_encoding": metadata["action_encoding"], "balance_stages": args.balance_stages,
        "prediction_type": args.prediction_type, "inference_steps": args.inference_steps,
        "selection_metric": SELECTION_METRIC, "raw_observation_names": policy.raw_observation_names, "reference": REFERENCE,
    }), flush=True)
    policy.train()
    stop = False
    for epoch in range(start_epoch, args.epochs):
        losses = []
        for batch in train_loader:
            loss = policy.compute_loss(batch["obs"].to(device), batch["action"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Diffusion loss 出现 NaN 或 Infinity")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            ema.update(policy)
            step += 1
            losses.append(float(loss.detach()))
            if step % args.log_every == 0:
                print(f"DIFFUSION epoch={epoch} step={step} loss={np.mean(losses):.8f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                stop = True
                break
        scheduler.step()
        record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)), "lr": optimizer.param_groups[0]["lr"]}
        if (epoch + 1) % args.val_every == 0 or stop or epoch + 1 == args.epochs:
            record["validation_loss"] = evaluate_loss(policy, validation_loader, device)
            best = min(best, record["validation_loss"])
            candidate = deployed_ema_policy(policy, ema, device)
            record["deployed_ema_loss"] = evaluate_loss(candidate, validation_loader, device)
            metrics = evaluate_actions(candidate, validation_loader, device, args.inference_steps)
            record["deployment_metrics"] = metrics
            record["deployment_score"] = metrics["selection_score"]
            if metrics["selection_score"] < best_score:
                best_score = metrics["selection_score"]
                save_checkpoint(args.output, policy, ema, optimizer, scheduler, metadata, epoch, step, best, history + [record], args, best_score, metrics)
        history.append(record)
        print(f"DIFFUSION_METRICS={json.dumps(record)}", flush=True)
        save_checkpoint(
            args.output.with_name(args.output.stem + "_last.pt"), policy, ema, optimizer, scheduler,
            metadata, epoch, step, best, history, args, best_score,
            record.get("deployment_metrics"),
        )
        if stop:
            break
    evaluation_policy, evaluation_checkpoint = load_policy_checkpoint(args.output, device=device, use_ema=True)
    evaluation = evaluate_loss(evaluation_policy, validation_loader, device)
    metrics = evaluate_actions(evaluation_policy, validation_loader, device, args.inference_steps)
    result = {
        "best_validation_diffusion_loss": best,
        "final_validation_diffusion_loss": evaluation,
        "best_deployment_score": best_score,
        "selection_metric": SELECTION_METRIC,
        "selected_checkpoint_step": evaluation_checkpoint["global_step"],
        "prediction_type": evaluation_policy.prediction_type,
        "raw_observation_names": list(evaluation_policy.raw_observation_names),
        "inference_steps": args.inference_steps,
        "optimizer_steps": step,
        "train_episodes": len(train.episodes),
        "validation_episodes": len(validation.episodes),
        "train_windows": len(train),
        "validation_windows": len(validation),
        "balanced_phases": args.balance_stages,
        "train_windows_limit": args.train_windows_limit,
        "validation_windows_limit": args.validation_windows_limit,
        "validation_action_metrics": metrics,
        "scope": "offline_imitation_not_full_physical_success",
        "checkpoint": str(args.output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (args.output.parent / "diffusion_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    runtime = {
        "inference_steps": args.inference_steps,
        "prediction_type": args.prediction_type,
        "action_encoding": metadata["action_encoding"],
        "observation_schema": metadata["observation_schema"],
        "raw_observation_names": list(evaluation_policy.raw_observation_names),
        "diffusion_checkpoint": args.output.name,
        "residual_checkpoint": "residual_tqc/residual_tqc.zip",
        "normalization": "residual_tqc/residual_tqc.vecnormalize.pkl",
    }
    (args.output.parent / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
