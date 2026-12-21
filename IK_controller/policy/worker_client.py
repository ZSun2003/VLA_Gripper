from pathlib import Path
import pickle
import struct
import subprocess

import numpy as np

from IK_controller.policy.ipc import receive, send


class PolicyWorkerClient:
    def __init__(self, python_executable, diffusion_checkpoint, residual_checkpoint, normalization_path, target_id, scene_manifest=None, device="auto", inference_steps=8, seed=42, log_path=None, replan_frames=None):
        python_executable = Path(python_executable).expanduser().absolute()
        if not python_executable.is_file():
            raise FileNotFoundError(f"独立策略 Python 不存在: {python_executable}")
        project_root = Path(__file__).resolve().parents[2]
        self.log_path = Path(log_path) if log_path is not None else project_root / "runs" / "IK_controller" / f"policy_worker_{target_id}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("w", encoding="utf-8")
        command = [
            str(python_executable),
            str(project_root / "IK_controller" / "policy" / "worker.py"),
            "--diffusion-checkpoint", str(diffusion_checkpoint),
            "--residual-checkpoint", str(residual_checkpoint),
            "--normalization", str(normalization_path),
            "--target-id", target_id,
        ]
        if scene_manifest is not None:
            command.extend(["--scene-manifest", str(scene_manifest)])
        command.extend([
            "--device", device,
            "--inference-steps", str(inference_steps),
            "--seed", str(seed),
        ])
        if replan_frames is not None:
            if int(replan_frames) <= 0:
                raise ValueError("Diffusion 重规划间隔必须为正整数")
            command.extend(["--replan-frames", str(int(replan_frames))])
        self.process = subprocess.Popen(command, cwd=project_root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        ready = receive(self.process.stdout)
        if not ready or not ready.get("ready"):
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=5)
            self.log.close()
            raise RuntimeError(f"策略工作进程启动失败，详见 {self.log_path}")
        self.sample_frames = int(ready["sample_frames"])
        if replan_frames is not None and self.sample_frames != int(replan_frames):
            self.process.terminate()
            self.process.wait(timeout=5)
            self.log.close()
            raise ValueError(f"策略进程重规划间隔不匹配: {self.sample_frames} != {replan_frames}")
        self.contract = ready
        self.metrics = []
        self.closed = False

    def plan(self, observation, phase, frame):
        if self.closed:
            raise RuntimeError("策略工作进程已关闭")
        send(self.process.stdin, {"command": "plan", "observation": np.asarray(observation, dtype=np.float32)})
        response = receive(self.process.stdout)
        if not response or not response.get("ok"):
            raise RuntimeError(f"Diffusion 预测序列不可用: {(response or {}).get('error')}")
        horizon = np.asarray(response["horizon"], dtype=float)
        if horizon.shape != (self.contract["prediction_horizon"], 8) or not np.isfinite(horizon).all():
            raise ValueError("Diffusion 预测序列形状或数值异常")
        self.metrics.append(dict(frame=frame, phase=phase, policy_applied=True, planning_only=True,
                                 horizon=horizon.tolist(), fallback=False))
        return horizon

    def act(self, observation, teacher_action, phase, frame, tcp_to_book=None, scene_transforms=None, shelf_exit=False):
        teacher = np.asarray(teacher_action, dtype=float)
        if frame % self.sample_frames != 0:
            return teacher.copy(), {"policy_applied": False, "reason": "between_replans"}
        if self.closed:
            raise RuntimeError("策略工作进程已关闭")
        send(self.process.stdin, {
            "observation": np.asarray(observation, dtype=np.float32),
            "teacher_action": teacher,
            "phase": phase,
            "frame": frame,
            "tcp_to_book": tcp_to_book,
            "scene_transforms": scene_transforms or {},
            "shelf_exit": bool(shelf_exit),
        })
        response = receive(self.process.stdout)
        if response is None:
            raise RuntimeError(f"策略工作进程意外退出，详见 {self.log_path}")
        metrics = response.get("metrics", {})
        if not response.get("ok"):
            metrics = {**metrics, "worker_error": response.get("error", "unknown")}
        self.metrics.append(metrics)
        return np.asarray(response["candidate"], dtype=float), metrics

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                send(self.process.stdin, {"command": "close"})
                self.process.wait(timeout=15)
        except (BrokenPipeError, subprocess.TimeoutExpired, OSError):
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        finally:
            self.log.close()
