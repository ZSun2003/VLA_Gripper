import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "IK_controller"))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from IK_controller.Manual_Ctrl import CartesianKinematics
from IK_controller.collision_model import CollisionModel
from IK_controller.policy.ipc import receive, send
from IK_controller.policy.runtime import BookPolicyRuntime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--scene-manifest", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--replan-frames", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest_path = (args.scene_manifest or PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json").resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next(item for item in manifest["objects"] if item["name"] == args.target_id)
    try:
        runtime = BookPolicyRuntime(
            args.diffusion_checkpoint,
            args.residual_checkpoint,
            args.normalization,
            CartesianKinematics(),
            CollisionModel(manifest_path),
            args.target_id,
            item,
            device=args.device,
            inference_steps=args.inference_steps,
            seed=args.seed,
            replan_frames=args.replan_frames,
        )
    except Exception:
        import importlib.util
        print({
            "executable": sys.executable,
            "prefix": sys.prefix,
            "path": sys.path,
            "sb3_contrib_spec": importlib.util.find_spec("sb3_contrib"),
        }, file=sys.stderr, flush=True)
        raise
    input_stream = sys.stdin.buffer
    output_stream = sys.stdout.buffer
    send(output_stream, {
        "ready": True,
        "sample_frames": runtime.sample_frames,
        "replan_source": runtime.replan_source,
        "action_encoding": runtime.action_encoding,
        "prediction_type": runtime.policy.prediction_type,
        "prediction_horizon": runtime.policy.horizon,
        "executed_chunk_prefix": 1,
        "inference_steps": runtime.inference_steps,
        "obs_dim": runtime.policy.obs_dim,
        "scene_manifest": str(manifest_path),
        "raw_observation_names": list(runtime.policy.raw_observation_names),
    })
    while True:
        request = receive(input_stream)
        if request is None or request.get("command") == "close":
            break
        try:
            if request.get("command") == "plan":
                send(output_stream, {"ok": True, "horizon": runtime.plan(request["observation"])})
                continue
            if request.get("scene_transforms"):
                runtime.projector.collision.scene_transforms.update(request["scene_transforms"])
            candidate, metrics = runtime.act(
                request["observation"],
                request["teacher_action"],
                request["phase"],
                request["frame"],
                request.get("tcp_to_book"),
                shelf_exit=request.get("shelf_exit", False),
            )
            send(output_stream, {"ok": True, "candidate": candidate, "metrics": metrics})
        except Exception as error:
            if request.get("command") == "plan":
                send(output_stream, {"ok": False, "error": f"{type(error).__name__}: {error}"})
                continue
            send(output_stream, {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "candidate": np.asarray(request["teacher_action"], dtype=float),
                "metrics": {"policy_applied": True, "fallback": True, "fraction": 0.0, "worker_error": str(error)},
            })


if __name__ == "__main__":
    main()
