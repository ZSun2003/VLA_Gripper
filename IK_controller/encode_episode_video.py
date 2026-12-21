from pathlib import Path
import argparse
import json
import subprocess

import cv2


def main():
    parser = argparse.ArgumentParser(description="将专家 episode 的外部图像和 RGB-D/雷达空间信息编码为完整运动视频")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="允许缺少 episode.json 的中断采集；视频明确标记未完成")
    parser.add_argument("--record-every", type=int, default=6)
    args = parser.parse_args()
    if args.record_every <= 0:
        parser.error("record-every 必须为正数")
    episode = args.episode.resolve()
    output = args.output or episode / "episode.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = not (episode / "episode.json").is_file()
    if partial:
        if not args.allow_partial:
            raise FileNotFoundError("完整 episode.json 不存在；如需编码中断采集，请显式使用 --allow-partial")
        status_path = episode.parent / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        summary = {
            "target_id": status["target_id"],
            "record_every": args.record_every,
            "success": False,
            "failure_reason": "timeout_or_incomplete_capture",
        }
    else:
        summary = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (episode / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    if not records:
        raise ValueError("episode 没有图像帧")
    fps = 60.0 / summary["record_every"]
    process = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1280x430", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    def write_frame(frame):
        try:
            process.stdin.write(frame.tobytes())
        except BrokenPipeError as error:
            details = process.stderr.read().decode(errors="replace")
            process.wait()
            raise RuntimeError(f"ffmpeg 编码失败: {details}") from error

    for record_index, record in enumerate(records):
        primary = cv2.imread(str(episode / record["image_primary"]))
        lidar_path = record.get("image_lidar", record.get("image_wrist"))
        wrist = cv2.imread(str(episode / lidar_path))
        if primary is None or wrist is None:
            if partial and record_index > 0:
                records = records[:record_index]
                print(f"PARTIAL_VIDEO_TRIM index={record_index} reason=missing_image", flush=True)
                break
            raise FileNotFoundError(f"缺少图像帧: {record['index']}")
        canvas = cv2.hconcat([primary, wrist])
        canvas = cv2.copyMakeBorder(canvas, 70, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        label = f"{summary['target_id']} | {record['stage']} | t={record['timestamp']:.2f}s"
        constraint = summary.get("constraint_assist")
        if constraint and record["timestamp"] >= constraint["relative_pose_locked_at"] / 60.0:
            label += " | PHYSX FIXED JOINT" if constraint.get("type") == "physx_fixed_joint" else " | LOCKED POSE"
        cv2.putText(canvas, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        physical = record.get("physical_state", {})
        forces = physical.get("finger_contact_forces_n")
        if forces is not None:
            book_z = physical.get("book_pose_world", [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])[2][3]
            vectors = physical.get("finger_contact_force_vectors_world_n")
            if vectors is not None:
                import numpy as np
                forces = np.linalg.norm(np.asarray(vectors, dtype=float), axis=1)
            details = f"|F| L/R={forces[0]:.2f}/{forces[1]:.2f} N | book base z={book_z:.3f} m"
            if "gripper_opening_m" in physical:
                details += f" | opening={physical['gripper_opening_m'] * 1000:.1f} mm"
            if physical.get("finger_contact_force_source"):
                kinematic = (
                    summary.get("physics_mode") == "kinematic"
                    or physical.get("force_reference_mode") == "disabled_kinematic"
                )
                source = "off (kinematic)" if kinematic else {
                    "ideal_normal_stiffness": "model",
                    "physx_contact_sensor": "PhysX",
                    "not_simulated_ideal_kinematic": "off (ideal)",
                    "physx_contact_impulse_all_components": "PhysX 3D",
                }.get(physical["finger_contact_force_source"], "unknown")
                details += f" | force={source}"
            if "gripper_book_position_error_m" in physical:
                lock_position = physical["gripper_book_position_error_m"] * 1000.0
                lock_rotation = physical["gripper_book_rotation_error_rad"] * 180.0 / 3.141592653589793
                details += f" | lock error={lock_position:.2f} mm / {lock_rotation:.3f} deg"
            cv2.putText(canvas, details, (12, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
        write_frame(canvas)
    final = canvas.copy()
    final[:70] = 0
    text = "SUCCESS" if summary["success"] else (
        "INCOMPLETE - TIMEOUT" if partial else
        "FAILED - SAFETY STOP" if summary.get("failure_reason") else "FAILED / INFEASIBLE"
    )
    color = (40, 220, 40) if summary["success"] else (40, 40, 240)
    cv2.putText(final, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    if not summary["success"]:
        cv2.putText(
            final, "Incomplete grasp; see episode.json for the failure reason",
            (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
    for _ in range(max(1, int(fps * 2))):
        write_frame(final)
    process.stdin.close()
    error = process.stderr.read().decode(errors="replace")
    status = process.wait()
    if status != 0:
        raise RuntimeError(f"ffmpeg 编码失败: {error}")
    print(f"VIDEO_COMPLETE={output} success={summary['success']} partial={partial} frames={len(records)}", flush=True)


if __name__ == "__main__":
    main()
