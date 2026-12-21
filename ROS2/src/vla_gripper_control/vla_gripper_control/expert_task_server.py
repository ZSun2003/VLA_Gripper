import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from vla_gripper_msgs.action import ExecuteTask


STAGES = (
    "raise", "align", "preclose", "move_to_aim", "confirm_hold", "insert",
    "close", "lock_relative_pose", "extract", "prepare_presentation",
    "rotate_to_user", "lower_to_1500", "extend_to_user",
)


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


class ExpertTaskServer(Node):
    def __init__(self):
        super().__init__("expert_task_server")
        self.declare_parameter("project_root", "")
        self.declare_parameter("output_root", "")
        self.declare_parameter("python_executable", "")
        self.declare_parameter("ld_preload", "")
        self.declare_parameter("task_timeout", 7200.0)
        root = self.get_parameter("project_root").value or os.environ.get("VLA_GRIPPER_ROOT", "")
        self.root = Path(root).expanduser().resolve()
        collector = self.root / "IK_controller" / "collect_expert_demos.py"
        manifest = self.root / "Gripper_models/Environment_models" / "bookshelf_scene.json"
        if not collector.is_file() or not manifest.is_file():
            raise ValueError("project_root 必须包含 IK_controller/collect_expert_demos.py 和场景清单")
        self.collector = collector
        self.encoder = self.root / "IK_controller" / "encode_episode_video.py"
        self.manifest = manifest
        self.output_root = Path(
            self.get_parameter("output_root").value or self.root / "IK_controller" / "data" / "ros2_tasks"
        ).expanduser().resolve()
        self.output_root.relative_to(self.root)
        self.python = self.get_parameter("python_executable").value or str(self.root / ".venv" / "bin" / "python")
        self.ld_preload = self.get_parameter("ld_preload").value
        self.task_timeout = float(self.get_parameter("task_timeout").value)
        if self.task_timeout <= 0.0:
            raise ValueError("task_timeout 必须大于零")
        self.callback_group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.busy = False
        self.cancel_event = threading.Event()
        self.process = None
        self.status_publisher = self.create_publisher(String, "/vla/expert_worker_status", 10)
        self.server = ActionServer(
            self,
            ExecuteTask,
            "/vla/execute_task",
            execute_callback=self.execute,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.callback_group,
        )

    def goal_callback(self, _goal):
        with self.lock:
            if self.busy:
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def cancel_callback(self, _goal_handle):
        self.cancel_event.set()
        return CancelResponse.ACCEPT

    def prepare(self, goal):
        targets = list(dict.fromkeys(goal.target_ids))
        if not targets:
            raise ValueError("target_ids 不能为空")
        manifest = read_json(self.manifest)
        available = {item["name"] for item in manifest["objects"] if item.get("graspable", True)}
        unknown = sorted(set(targets) - available)
        if unknown:
            raise ValueError(f"不可抓取或不存在的目标: {unknown}")
        if goal.tolerance_profile not in ("strict", "bootstrap", "visual"):
            raise ValueError("tolerance_profile 必须为 strict、bootstrap 或 visual")
        if goal.replan_horizon != 0 or goal.replan_execute != 10:
            raise ValueError("每次必须规划到阶段目标的完整路径，replan_horizon=0，且每 10 个物理帧重新规划")
        task_id = goal.task_id or uuid.uuid4().hex[:12]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            raise ValueError("task_id 只能包含字母、数字、点、下划线和连字符")
        if goal.output_directory:
            if Path(goal.output_directory).is_absolute():
                raise ValueError("output_directory 必须是 output_root 下的相对路径")
            output = (self.output_root / goal.output_directory).resolve()
        else:
            output = self.output_root / task_id
        output.relative_to(self.output_root)
        if output == self.output_root:
            raise ValueError("输出目录不能等于 output_root")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"输出目录已存在且非空: {output}")
        output.mkdir(parents=True, exist_ok=True)
        if goal.policy_profile:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", goal.policy_profile):
                raise ValueError("policy_profile 只能包含字母、数字、点、下划线和连字符")
            policy_root = self.root / "runs" / "IK_controller" / goal.policy_profile
            required = [
                policy_root / "diffusion.pt",
                policy_root / "residual_tqc" / "residual_tqc.zip",
                policy_root / "residual_tqc" / "residual_tqc.vecnormalize.pkl",
                self.root / "IK_controller" / ".venv-policy" / "bin" / "python",
            ]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"策略检查点不完整: {missing}")
        return task_id, targets, output

    def command(self, goal, targets, output, status_file):
        command = [
            self.python,
            str(self.collector),
            "--episodes", str(len(targets)),
            "--targets", *targets,
            "--seed", str(goal.seed),
            "--tolerance-profile", goal.tolerance_profile,
            "--steps-per-stage", "45",
            "--record-every", "6",
            "--replan-horizon", str(goal.replan_horizon),
            "--replan-execute", str(goal.replan_execute),
            "--status-file", str(status_file),
            "--output", str(output),
        ]
        if not goal.record_video:
            command.append("--no-images")
        if goal.policy_profile:
            policy_root = self.root / "runs" / "IK_controller" / goal.policy_profile
            runtime = read_json(policy_root / "runtime.json") or {}
            if not isinstance(runtime, dict):
                raise ValueError("策略 runtime.json 必须是对象")
            inference_steps = int(runtime.get("inference_steps", 8))
            if not 1 <= inference_steps <= 1000:
                raise ValueError("策略推理步数必须位于 1–1000")
            command.extend([
                "--diffusion-checkpoint", str(policy_root / "diffusion.pt"),
                "--residual-checkpoint", str(policy_root / "residual_tqc" / "residual_tqc.zip"),
                "--residual-normalization", str(policy_root / "residual_tqc" / "residual_tqc.vecnormalize.pkl"),
                "--policy-python", str(self.root / "IK_controller" / ".venv-policy" / "bin" / "python"),
                "--policy-device", "auto",
                "--policy-inference-steps", str(inference_steps),
            ])
        return command

    def publish_feedback(self, goal_handle, task_id, status, detail=""):
        status = status or {}
        feedback = ExecuteTask.Feedback()
        feedback.task_id = task_id
        feedback.target_id = str(status.get("target_id", ""))
        feedback.stage = str(status.get("stage", "initializing"))
        feedback.physics_frame = int(status.get("physics_frame", 0))
        completed = len(status.get("completed_stages", []))
        feedback.progress = min(1.0, completed / len(STAGES))
        feedback.detail = detail or f"已完成 {completed}/{len(STAGES)} 个阶段"
        goal_handle.publish_feedback(feedback)
        self.status_publisher.publish(String(data=json.dumps({
            "task_id": task_id,
            "stage": feedback.stage,
            "target_id": feedback.target_id,
            "physics_frame": feedback.physics_frame,
            "progress": feedback.progress,
            "detail": feedback.detail,
        })))

    def stop_process(self):
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def encode_videos(self, output, log):
        videos = []
        for episode in sorted(output.glob("episode_*")):
            if not (episode / "steps.jsonl").is_file():
                continue
            destination = self.root / "runs" / "IK_controller" / "videos" / f"{output.name}_{episode.name}.mp4"
            destination.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                self.python, str(self.encoder), "--episode", str(episode), "--output", str(destination),
            ], cwd=self.root, env=self.environment(), stdout=log, stderr=subprocess.STDOUT,
                timeout=300, check=True)
            videos.append(str(destination))
        return videos

    def environment(self):
        environment = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
            environment.pop(name, None)
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
        if self.ld_preload:
            environment["LD_PRELOAD"] = self.ld_preload
        icd = self.root / "Gripper_models/Environment_models" / "nvidia_egl_vulkan_icd.json"
        if icd.is_file():
            environment["VK_ICD_FILENAMES"] = str(icd)
            environment["VK_DRIVER_FILES"] = str(icd)
        return environment

    def execute(self, goal_handle):
        self.cancel_event.clear()
        goal = goal_handle.request
        result = ExecuteTask.Result()
        log = None
        try:
            task_id, targets, output = self.prepare(goal)
            status_file = output / "status.json"
            result.output_directory = str(output)
            result.total_episodes = len(targets)
            command = self.command(goal, targets, output, status_file)
            with (output / "worker.log").open("w", encoding="utf-8") as log:
                log.write(" ".join(command) + "\n")
                log.flush()
                self.process = subprocess.Popen(
                    command,
                    cwd=self.root,
                    env=self.environment(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                started = time.monotonic()
                while self.process.poll() is None:
                    if self.cancel_event.is_set() or time.monotonic() - started > self.task_timeout:
                        self.stop_process()
                        result.message = "任务已取消" if self.cancel_event.is_set() else "任务超时"
                        goal_handle.canceled() if self.cancel_event.is_set() else goal_handle.abort()
                        return result
                    self.publish_feedback(goal_handle, task_id, read_json(status_file))
                    time.sleep(0.5)
                if self.process.returncode != 0:
                    raise RuntimeError(f"专家进程退出码 {self.process.returncode}；详见 {output / 'worker.log'}")
                self.publish_feedback(goal_handle, task_id, read_json(status_file), "专家进程已结束，正在核验结果")
                summary = read_json(output / "collection_summary.json")
                if summary is None:
                    raise RuntimeError("专家进程未生成 collection_summary.json")
                episodes = summary.get("episodes", [])
                result.successful_episodes = int(summary.get("successful_episodes", 0))
                result.success = bool(episodes) and result.successful_episodes == len(targets)
                if episodes:
                    final = episodes[-1]
                    result.completed_stages = final.get("completed_stages", [])
                    result.episode_json = str(output / f"episode_{final['episode_index']:06d}" / "episode.json")
                    center = final.get("final_book_center_world_m", [0.0, 0.0, 0.0])
                    result.book_center_world.x, result.book_center_world.y, result.book_center_world.z = center
                    result.book_center_error_m = float(final.get("final_book_center_error_m", float("inf")))
                failures = [f"{item.get('target_id')}: {item.get('failure_reason', '未知失败')}"
                            for item in episodes if not item.get("success")]
                result.message = "全流程完成" if result.success else "; ".join(failures) or "结果不完整"
                result.artifact_paths = [str(output / "collection_summary.json"), str(output / "worker.log")]
                if goal.record_video:
                    videos = self.encode_videos(output, log)
                    result.artifact_paths.extend(videos)
                    result.video_path = videos[-1] if videos else ""
                if result.success:
                    goal_handle.succeed()
                else:
                    goal_handle.abort()
                return result
        except Exception as error:
            result.success = False
            result.message = f"{type(error).__name__}: {error}"
            goal_handle.abort()
            return result
        finally:
            self.stop_process()
            if log is not None and not log.closed:
                log.close()
            self.process = None
            with self.lock:
                self.busy = False


def main():
    rclpy.init()
    node = ExpertTaskServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
