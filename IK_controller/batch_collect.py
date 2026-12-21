import argparse
from copy import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from IK_controller.episode_geometry import TOLERANCE_PROFILES, book_episode_target
from IK_controller.book_instructions import target_instruction
from IK_controller.book_sampling import BookSampling, FAILURE_LIMIT
from IK_controller.visualize_batch import category, render_batch
from Gripper_models.Generate_Bookshelf_Scene import build_sensor_scene


GENERATOR = PROJECT_ROOT / "Gripper_models/Generate_Bookshelf_Scene.py"
COLLECTOR = PROJECT_ROOT / "IK_controller" / "collect_expert_demos.py"
SOURCE_FILES = [
    PROJECT_ROOT / "IK_controller" / "batch_collect.py",
    PROJECT_ROOT / "IK_controller" / "book_sampling.py",
    PROJECT_ROOT / "IK_controller" / "reader_gate.py",
    GENERATOR,
    COLLECTOR,
    PROJECT_ROOT / "IK_controller" / "episode_geometry.py",
    PROJECT_ROOT / "IK_controller" / "extraction_planning.py",
    PROJECT_ROOT / "IK_controller" / "ik_recovery.py",
    PROJECT_ROOT / "IK_controller" / "book_instructions.py",
    PROJECT_ROOT / "Gripper_models/Book_List.md",
    PROJECT_ROOT / "IK_controller" / "motion_planning.py",
    PROJECT_ROOT / "IK_controller" / "visualize_batch.py",
    PROJECT_ROOT / "IK_controller" / "encode_episode_video.py",
    PROJECT_ROOT / "IK_controller" / "encode_failure_video.py",
    PROJECT_ROOT / "IK_controller/Manual_Ctrl.py",
    PROJECT_ROOT / "IK_controller/Workspace_Scan.py",
    PROJECT_ROOT / "IK_controller" / "collision_model.py",
    PROJECT_ROOT / "IK_controller" / "local_physical_arm.py",
    PROJECT_ROOT / "IK_controller" / "rgbd_measure.py",
    PROJECT_ROOT / "IK_controller" / "lidar_measure.py",
    PROJECT_ROOT / "IK_controller" / "sensor_spatial.py",
    PROJECT_ROOT / "IK_controller" / "scene_prescan.py",
    PROJECT_ROOT / "Gripper_models/Environment_models" / "sensor_config.json",
    PROJECT_ROOT / "IK_controller" / "policy" / "runtime.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "residual.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "contract.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "dataset.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "train_diffusion.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "train_residual.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "residual_env.py",
    PROJECT_ROOT / "IK_controller" / "vla_gripper_dataset_builder.py",
    PROJECT_ROOT / "IK_controller" / "convert_demos.py",
    PROJECT_ROOT / "IK_controller" / "run_oft_training.py",
    PROJECT_ROOT / "VLA" / "hierarchical_policy.py",
    PROJECT_ROOT / "VLA" / "generate_instruction_data.py",
    PROJECT_ROOT / "VLA" / "finetune_config.json",
    PROJECT_ROOT / "VLA" / "oft_config.json",
    PROJECT_ROOT / "IK_controller" / "policy" / "diffusion_policy.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "worker.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "worker_client.py",
    PROJECT_ROOT / "IK_controller" / "policy" / "normalization.py",
]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hash():
    digest = hashlib.sha256()
    for path in SOURCE_FILES:
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def automatic_world_count(max_workers, active_worlds, gpu_reserve_mib, world_gpu_mib, cpu_per_world, world_ram_mib=12288, ram_reserve_gib=16):
    if min(max_workers, gpu_reserve_mib, world_gpu_mib, world_ram_mib) <= 0 or active_worlds < 0 or cpu_per_world <= 0 or ram_reserve_gib < 0:
        raise ValueError("资源配额必须为正数，active-worlds 和内存预留不能为负数")
    command = [
        "nvidia-smi", "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout
        gpu_total_mib = int(output.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        raise RuntimeError(f"自动并发需要可查询的 NVIDIA GPU: {error}") from error
    cpu_total = float(len(os.sched_getaffinity(0)))
    quota_path = Path("/sys/fs/cgroup/cpu.max")
    if quota_path.is_file():
        fields = quota_path.read_text(encoding="utf-8").split()
        if fields[0] != "max":
            cpu_total = min(cpu_total, int(fields[0]) / int(fields[1]))
    ram_path = Path("/sys/fs/cgroup/memory.max")
    if ram_path.is_file():
        text = ram_path.read_text(encoding="utf-8").strip()
        ram_total_mib = float("inf") if text == "max" else int(text) / (1024 ** 2)
    else:
        ram_total_mib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 2)
    capacities = {
        "gpu": int((gpu_total_mib - gpu_reserve_mib) // world_gpu_mib),
        "cpu": int(max(cpu_total - 2.0, 0.0) // cpu_per_world),
        "ram": int((ram_total_mib - ram_reserve_gib * 1024) // world_ram_mib),
    }
    total = max(0, min(max_workers, *capacities.values()))
    workers = max(total - active_worlds, 0)
    if workers < 1:
        raise RuntimeError(f"资源不足或现有 world 已占满并发额度: active={active_worlds}, capacity={total}, limits={capacities}")
    return workers, {
        "selection": "auto",
        "active_worlds": active_worlds,
        "selected_new_worlds": workers,
        "total_world_limit": total,
        "max_workers": max_workers,
        "capacities": capacities,
        "limiting_resource": min(capacities, key=capacities.get),
        "gpu_total_mib": gpu_total_mib,
        "gpu_reserve_mib": gpu_reserve_mib,
        "world_gpu_mib": world_gpu_mib,
        "cpu_quota_cores": cpu_total,
        "cpu_reserve_cores": 2.0,
        "cpu_per_world": cpu_per_world,
        "ram_total_mib": ram_total_mib,
        "ram_reserve_mib": ram_reserve_gib * 1024,
        "world_ram_mib": world_ram_mib,
        "note": "按总资源预算扣除已有 world；实际吞吐须由运行监测验证，不以占满显存为唯一目标",
    }


def environment():
    result = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        result.pop(name, None)
    result["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    result["PYTHONUNBUFFERED"] = "1"
    result["OMNI_KIT_ACCEPT_EULA"] = "YES"
    threads = os.environ.get("BATCH_CPU_THREADS", "8")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        result[name] = threads
    result["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/usr/lib/x86_64-linux-gnu/libgcc_s.so.1"
    icd = PROJECT_ROOT / "Gripper_models/Environment_models" / "nvidia_egl_vulkan_icd.json"
    if icd.is_file():
        result["VK_ICD_FILENAMES"] = str(icd)
        result["VK_DRIVER_FILES"] = str(icd)
    return result


FROZEN_SCENE_HASHES = {
    "bookshelf_scene.json": "ae544a16909e6cd94798c39efe8304ddd99da6b817f79cfbea5cf87ead653f32",
    "bookshelf_scene.urdf": "fed7ca03d493ae3a816b101a03ca99bdfdbd79be6c2ddd968fa905168bace504",
    "vla_gripper_bookshelf_scene.urdf": "4a36e0ae97ec05b206a5e387b47b25d76e9a9402cdc80b32b7e6418cbe94c9df",
    "bookshelf_sensor_scene.urdf": "19d9bcf7e241f1af61720ba5991f86489f8dc377f26dd5a0c35543d88e7fa00f",
}
FROZEN_SPINE_ASSETS_SHA256 = "d14690ce374d5cf07462d30c3aaa7beed538f7e36c87e1498fa4c8bc2d9fd40a"


def inspect_frozen_scene(root):
    root = Path(root).resolve()
    paths = {name: root / name for name in FROZEN_SCENE_HASHES}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"冻结场景缺少文件，禁止重新生成: {missing}")
    hashes = {name: file_hash(path) for name, path in paths.items()}
    mismatched = {
        name: {"expected": FROZEN_SCENE_HASHES[name], "actual": hashes[name]}
        for name in hashes if hashes[name] != FROZEN_SCENE_HASHES[name]
    }
    if mismatched:
        raise ValueError(f"冻结场景哈希不匹配，禁止重新生成或更换书本: {mismatched}")
    manifest = read_json(paths["bookshelf_scene.json"])
    if int(manifest.get("seed", -1)) != 42:
        raise ValueError("冻结场景必须使用 seed=42")
    books = [item for item in manifest["objects"] if item["kind"] == "book"]
    if not books or any(not str(item.get("title", "")).strip() or not item.get("book_id") for item in books):
        raise ValueError("冻结场景中的每本书都必须保留非空书名和 book_id")
    titles = [
        {"name": item["name"], "book_id": item["book_id"], "title": item["title"]}
        for item in books
    ]
    titles_sha256 = hashlib.sha256(
        json.dumps(titles, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    missing_assets = []
    for scene_path in (path for name, path in paths.items() if name.endswith(".urdf")):
        for element in ET.parse(scene_path).getroot().findall(".//*[@filename]"):
            filename = element.get("filename")
            if filename and not Path(filename).is_absolute():
                asset = (root / filename).resolve()
                try:
                    asset.relative_to(PROJECT_ROOT)
                except ValueError as error:
                    raise ValueError(f"冻结场景资源超出项目目录: {asset}") from error
                if not asset.is_file():
                    missing_assets.append(str(asset))
    for item in books:
        for key in ("spine_texture", "spine_mesh"):
            asset = (root / item[key]).resolve()
            try:
                asset.relative_to(root)
            except ValueError as error:
                raise ValueError(f"书脊资源必须位于冻结目录内: {asset}") from error
            if not asset.is_file():
                missing_assets.append(str(asset))
    if missing_assets:
        raise FileNotFoundError(f"冻结场景资源不完整，禁止重新生成: {sorted(set(missing_assets))}")
    spine_digest = hashlib.sha256()
    for path in sorted(path for path in (root / "book_spines").glob("*") if path.is_file()):
        spine_digest.update(path.relative_to(root).as_posix().encode())
        spine_digest.update(b"\0")
        spine_digest.update(path.read_bytes())
    spine_assets_sha256 = spine_digest.hexdigest()
    if spine_assets_sha256 != FROZEN_SPINE_ASSETS_SHA256:
        raise ValueError(
            f"冻结书脊资源哈希不匹配: expected={FROZEN_SPINE_ASSETS_SHA256}, actual={spine_assets_sha256}"
        )
    report = {
        "frozen_scene": True,
        "titles_frozen": True,
        "source_directory": str(root),
        "scene_file_sha256": hashes,
        "book_titles_sha256": titles_sha256,
        "spine_assets_sha256": spine_assets_sha256,
        "book_count": len(books),
    }
    return paths["vla_gripper_bookshelf_scene.urdf"], paths["bookshelf_scene.json"], report


def generate_scene(seed, root, environment, font_path, sensor_scene=False):
    destination = root / "scenes" / f"seed_{seed}"
    manifest_path = destination / "bookshelf_scene.json"
    scene_path = destination / "vla_gripper_bookshelf_scene.urdf"
    sensor_path = destination / "bookshelf_sensor_scene.urdf"
    if manifest_path.is_file() and scene_path.is_file():
        if sensor_scene and (
            not sensor_path.is_file()
            or ET.parse(sensor_path).getroot().find("./link[@name='world']") is None
        ):
            ET.ElementTree(build_sensor_scene(ET.parse(destination / "bookshelf_scene.urdf").getroot())).write(
                sensor_path, encoding="utf-8", xml_declaration=True,
            )
        return scene_path, manifest_path
    temporary = root / "scenes" / f".seed_{seed}.tmp"
    if temporary.exists():
        raise FileExistsError(f"场景临时目录已存在，请先检查: {temporary}")
    temporary.mkdir(parents=True)
    try:
        command = [
            sys.executable, str(GENERATOR), "--seed", str(seed),
            "--output", str(temporary / "bookshelf_scene.urdf"),
            "--full-scene-output", str(temporary / "vla_gripper_bookshelf_scene.urdf"),
            "--font", str(font_path),
        ]
        if sensor_scene:
            command.extend(["--sensor-scene-output", str(temporary / "bookshelf_sensor_scene.urdf")])
        with (temporary / "generation.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        temporary_manifest = temporary / "bookshelf_scene.json"
        temporary_scene = temporary / "vla_gripper_bookshelf_scene.urdf"
        if not temporary_manifest.is_file() or not temporary_scene.is_file():
            raise FileNotFoundError("场景生成器没有生成完整 URDF 和 JSON 清单")
        if sensor_scene and not (temporary / "bookshelf_sensor_scene.urdf").is_file():
            raise FileNotFoundError("场景生成器没有生成无机械臂的预扫描场景")
        os.replace(temporary, destination)
    except Exception:
        error_log = temporary / "generation.log"
        if error_log.is_file():
            error_destination = root / "scene_generation_errors" / f"seed_{seed}.log"
            error_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(error_log, error_destination)
        shutil.rmtree(temporary)
        raise
    return scene_path, manifest_path


def policy_configuration(profile):
    if not profile:
        return {"profile": "expert", "inference_steps": 8}
    root = PROJECT_ROOT / "runs" / "IK_controller" / profile
    required = [
        root / "diffusion.pt",
        root / "residual_tqc" / "residual_tqc.zip",
        root / "residual_tqc" / "residual_tqc.vecnormalize.pkl",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"策略检查点不完整: {missing}")
    runtime_path = root / "runtime.json"
    runtime = read_json(runtime_path) if runtime_path.is_file() else {}
    if not isinstance(runtime, dict):
        raise ValueError("策略 runtime.json 必须是对象")
    inference_steps = int(runtime.get("inference_steps", 8))
    if not 1 <= inference_steps <= 1000:
        raise ValueError("推理步数必须位于 1–1000")
    python = (PROJECT_ROOT / "IK_controller" / ".venv-policy" / "bin" / "python").absolute()
    if not python.is_file():
        raise FileNotFoundError(f"独立策略 Python 不存在: {python}")
    return {
        "profile": profile,
        "root": root,
        "python": python,
        "inference_steps": inference_steps,
        "checkpoint_hashes": {
            "diffusion": file_hash(required[0]),
            "residual_tqc": file_hash(required[1]),
            "normalization": file_hash(required[2]),
        },
    }


def stop_process_group(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.communicate(timeout=15)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.communicate(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    process.communicate()


def result_from_episode(path):
    data = None
    for _ in range(50):
        try:
            data = read_json(path)
            break
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            time.sleep(0.1)
    if data is None:
        return {}
    force = data.get("contact_force_metrics") or {}
    constraint = data.get("constraint_assist") or {}
    return {
        "episode_json": str(path),
        "physics_mode": data.get("physics_mode", "local"),
        "omniscient_mode": bool(data.get("omniscient_mode", False)),
        "kinematic_attachment": constraint.get("type") == "kinematic_transform_lock",
        "success": bool(data.get("success")),
        "failure_reason": data.get("failure_reason"),
        "failure_stage": (data.get("failure_diagnostics") or {}).get("stage"),
        "completed_stages": data.get("completed_stages", []),
        "recorded_steps": data.get("recorded_steps", 0),
        "final_book_center_error_m": data.get("final_book_center_error_m"),
        "actual_arm_external_penetration_min_m": data.get("actual_arm_external_penetration_min_m"),
        "actual_nonparent_penetration_min_m": data.get("actual_nonparent_penetration_min_m"),
        "post_extract_clearance_passed": data.get("post_extract_clearance_passed"),
        "full_force_vectors_recorded": force.get("full_vectors_recorded"),
        "force_vector_dimension": force.get("force_vector_dimension"),
        "policy_calls": (data.get("policy") or {}).get("calls", 0),
        "policy_fallback_rate": (data.get("policy") or {}).get("fallback_rate", 0.0),
        "policy_contract": (data.get("policy") or {}).get("contract"),
        "turn_planner": (data.get("presentation_planning") or {}).get("prepare_planner"),
        "edge_grasp_used": bool(data.get("edge_grasp")),
        "extension_direct": (data.get("extension_planning") or {}).get("direct_only"),
        "fixed_joint_assist": constraint.get("type") == "physx_fixed_joint",
        "grasp_geometry_valid": (data.get("kinematic_grasp_check") or {}).get("passed"),
    }


def reconcile_result(result):
    if result["status"] == "out_of_scope":
        return result
    episode_path = Path(result.get("episode_json") or Path(result["output_directory"]) / "episode_000000" / "episode.json")
    actual = result_from_episode(episode_path)
    updated = dict(result)
    if actual.get("success"):
        updated.update(actual)
        updated["status"] = "success"
        updated["success"] = True
        updated["failure_reason"] = None
    elif actual:
        updated.update(actual)
        updated["status"] = "control_failure"
        updated["success"] = False
    else:
        updated["status"] = "timeout" if result["status"] == "timeout" else "process_failure"
        updated["success"] = False
        if not updated.get("failure_reason"):
            updated["failure_reason"] = "episode.json 尚未生成或不可读"
    return updated


def run_scene_prescan(scene, args, env):
    report_path = args.output / "environment_scans" / f"seed_{scene['seed']}" / "scan.json"
    if report_path.is_file():
        previous = read_json(report_path)
        valid = (
            previous.get("scanner_sha256") == file_hash(PROJECT_ROOT / "IK_controller" / "scene_prescan.py")
            and previous.get("manifest_sha256") == file_hash(scene["manifest"])
            and previous.get("scene_sha256") == file_hash(scene["sensor_urdf"])
            and previous.get("sensor_config_sha256") == file_hash(PROJECT_ROOT / "Gripper_models/Environment_models" / "sensor_config.json")
            and (report_path.parent / "pointcloud.npz").is_file()
        )
        if valid:
            print(f"PRESCAN_REUSE={report_path}", flush=True)
            return report_path
    log_path = report_path.parent / "prescan.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(PROJECT_ROOT / "IK_controller" / "scene_prescan.py"),
        "--scene-urdf", str(scene["sensor_urdf"]),
        "--scene-manifest", str(scene["manifest"]),
        "--output", str(report_path.parent),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=args.prescan_timeout)
        except subprocess.TimeoutExpired:
            stop_process_group(process)
            raise RuntimeError(f"场景预扫描超过 {args.prescan_timeout} 秒: {log_path}")
    if returncode != 0 or not report_path.is_file():
        raise RuntimeError(f"场景预扫描失败: returncode={returncode}, log={log_path}")
    print(f"PRESCAN_SCENE_COMPLETE={report_path}", flush=True)
    return report_path


def run_book(scene, book, output, args, policy):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, str(COLLECTOR),
        "--episodes", "1", "--targets", book["name"], "--batch-managed-sampling",
        "--seed", str(scene["seed"]),
        "--scene-urdf", str(scene["urdf"]),
        "--scene-manifest", str(scene["manifest"]),
        "--tolerance-profile", args.tolerance_profile,
        "--extraction-mode", args.extraction_mode,
        "--kinematic-thickness-tolerance", str(args.kinematic_thickness_tolerance),
        "--steps-per-stage", "45",
        "--record-every", "6",
        "--replan-execute", str(args.replan_execute),
        "--align-planning-timeout", str(args.align_planning_timeout),
        "--status-file", str(output / "status.json"),
        "--output", str(output),
    ]
    if scene.get("prescan_report"):
        command.extend(["--environment-map", str(scene["prescan_report"])])
    if args.environment_prescan and not args.omniscient:
        command.extend([
            "--arm-environment-scan",
            "--arm-scan-report", str(args.output / "environment_scans" / f"seed_{scene['seed']}" / "arm_scan.json"),
        ])
    if args.kinematic:
        command.append("--kinematic")
    if args.prefer_direct_extension:
        command.append("--prefer-direct-extension")
    if args.ik_recovery:
        command.append("--ik-recovery")
    if getattr(args, "separate_turn", False):
        command.append("--separate-turn")
    command.append("--omniscient" if args.omniscient else "--no-omniscient")
    if args.no_images:
        command.append("--no-images")
    if args.debug_views:
        command.append("--debug-views")
    if policy["profile"] != "expert":
        if getattr(args, "policy_stage", None):
            command.extend(["--policy-stage", args.policy_stage])
        command.extend([
            "--diffusion-checkpoint", str(policy["root"] / "diffusion.pt"),
            "--residual-checkpoint", str(policy["root"] / "residual_tqc" / "residual_tqc.zip"),
            "--residual-normalization", str(policy["root"] / "residual_tqc" / "residual_tqc.vecnormalize.pkl"),
            "--policy-python", str(policy["python"]),
            "--policy-device", "auto",
            "--policy-inference-steps", str(policy["inference_steps"]),
            "--policy-replan-frames", str(args.policy_replan_frames),
        ])
    result = {
        "scene_id": str(scene["seed"]),
        "target_id": book["name"],
        "policy_profile": policy["profile"],
        "output_directory": str(output),
        "book": {
            **{key: book[key] for key in ("bookshelf", "shelf", "row_index", "width", "depth", "height")},
            "title": book["title"], "book_id": book["book_id"],
            "instruction": book.get("instruction") or target_instruction(book),
        },
        "scene_urdf": str(scene["urdf"]),
        "scene_manifest": str(scene["manifest"]),
        "frozen_scene": bool(scene.get("frozen_scene")),
        "titles_frozen": bool(scene.get("titles_frozen")),
    }
    with (output / "collector.log").open("w", encoding="utf-8") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=PROJECT_ROOT, env=environment(),
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=args.per_target_timeout)
            status = "completed"
        except subprocess.TimeoutExpired:
            stop_process_group(process)
            returncode = process.returncode
            status = "timeout"
    result.update(result_from_episode(output / "episode_000000" / "episode.json"))
    if status == "timeout":
        result["success"] = False
        result["failure_reason"] = f"单本任务超过 {args.per_target_timeout} 秒，已终止对应进程组"
        result["failure_stage"] = "timeout"
    elif result.get("success") and returncode == 0:
        status = "success"
    elif not result.get("episode_json") or returncode != 0:
        status = "process_failure"
    else:
        status = "control_failure"
    result.update({
        "status": status,
        "success": status == "success",
        "process_returncode": returncode,
        "wall_time_s": time.monotonic() - started,
    })
    if status != "success" and not result.get("failure_reason"):
        result["failure_reason"] = f"collector_exit_code_{returncode}"
    write_json(output / "batch_result.json", result)
    return result


def retry_with_diffusion(result):
    """Fallback is for exhausted motion planning, never for simulator/setup errors."""
    if result.get("success") or result.get("policy_profile") != "expert":
        return False
    status = result.get("status")
    stage = result.get("failure_stage")
    if status == "timeout":
        try:
            state = read_json(Path(result["output_directory"]) / "status.json")
        except (OSError, ValueError):
            return False
        stage = state.get("stage")
    elif status != "control_failure":
        return False
    if any(token in (result.get("failure_reason") or "") for token in (
            "相机", "测厚", "雷达未", "雷达无", "RGB-D", "LiDAR", "NameError", "TypeError", "KeyError",
            "AttributeError", "IndexError", "UnboundLocalError", "传感器", "未测到")):
        return False
    return stage in {"raise", "align", "preclose", "move_to_aim", "insert", "close", "extract",
                     "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user"}


def run_book_attempts(scene, book, folder, first_attempt, args, policy):
    """Start a fresh simulator per attempt. No policy model is loaded in the IK process."""
    rows = []
    run_args = args
    retry = False
    for offset in range(3):
        number = first_attempt + offset
        destination = folder / f"attempt_{number:03d}"
        actual = policy
        if retry:
            try:
                actual = policy_configuration(args.policy_profile)
            except (OSError, ValueError) as error:
                rows[-1]["fallback_unavailable"] = str(error)
                write_json(folder / f"attempt_{number-1:03d}" / "attempt_result.json", rows[-1])
                break
            stage = rows[-1]["failure_stage"]
            if stage == "timeout":
                stage = read_json(Path(rows[-1]["output_directory"])/"status.json")["stage"]
            # Reproduce the failed IK route, including a separate turn if it
            # was needed. Only change the stage that exhausted its IK options.
            run_args = copy(run_args)
            run_args.policy_stage = stage
            print(f"IK_EXHAUSTED={book['name']} stage={stage} retry={actual['profile']}", flush=True)
        try:
            row = run_book(scene, book, destination, run_args, actual)
        except Exception as error:
            row = out_of_scope_result(scene, book, f"{type(error).__name__}: {error}", actual)
            row.update(status="process_failure", output_directory=str(destination))
        row.update(attempt=number, planner="ik" if actual["profile"] == "expert" else "receding_horizon_diffusion",
                   fallback_from=number-1 if retry else None,
                   policy_stage=getattr(run_args, "policy_stage", None),
                   separate_turn=bool(getattr(run_args, "separate_turn", False)),
                   inference_steps=actual.get("inference_steps") if actual["profile"] != "expert" else 0,
                   checkpoint_hashes=actual.get("checkpoint_hashes", {}))
        if retry:
            row["ik_failure"] = rows[-1].get("failure_reason")
        rows.append(row)
        if destination.is_dir():
            write_json(destination / "attempt_result.json", row)
        if retry or not retry_with_diffusion(row):
            break
        if not offset and row.get("turn_planner") == "coupled_center_ik":
            # The combined path passed the turn checks but a later stage failed.
            # Try the original two-segment IK planner before loading any model.
            run_args = copy(args)
            run_args.separate_turn = True
            print(f"IK_RETRY_SEPARATE_TURN={book['name']}", flush=True)
        elif args.planner == "ik-first":
            retry = True
        else:
            break
    return rows


def out_of_scope_result(scene, book, reason, policy):
    return {
        "scene_id": str(scene["seed"]),
        "target_id": book["name"],
        "policy_profile": policy["profile"],
        "status": "out_of_scope",
        "success": False,
        "failure_reason": reason,
        "failure_stage": "geometry_preflight",
        "wall_time_s": 0.0,
        "book": {
            **{key: book[key] for key in ("bookshelf", "shelf", "row_index", "width", "depth", "height")},
            "title": book["title"], "book_id": book["book_id"],
            "instruction": book.get("instruction") or target_instruction(book),
        },
        "scene_urdf": str(scene["urdf"]),
        "scene_manifest": str(scene["manifest"]),
        "frozen_scene": bool(scene.get("frozen_scene")),
        "titles_frozen": bool(scene.get("titles_frozen")),
    }


def latest_book_results(results):
    latest = {}
    for row in results:
        if row.get("target_id") and row.get("status") != "out_of_scope":
            latest[(row["scene_id"], row["target_id"])] = row
    return list(latest.values())


def summarize(config, scenes, results, started, status, stop_reason):
    attempted = [row for row in results if row["status"] != "out_of_scope" and row.get("target_id")]
    succeeded = [row for row in attempted if row["success"]]
    latest_by_book = {
        (row["scene_id"], row["target_id"]): row
        for row in latest_book_results(results)
    }
    books_succeeded = sum(bool(row["success"]) for row in latest_by_book.values())
    counts = {
        "attempted": len(attempted),
        "skipped_temporary_decorations": sum(len(s.get("skipped_temporary_decorations", [])) for s in scenes.values()),
        "unique_books_attempted": len(latest_by_book),
        "books_succeeded": books_succeeded,
        "ik_succeeded": sum(r["success"] and r.get("policy_profile") == "expert" for r in latest_by_book.values()),
        "diffusion_retries": sum(r.get("fallback_from") is not None for r in attempted),
        "diffusion_recovered": sum(r["success"] and r.get("fallback_from") is not None for r in latest_by_book.values()),
        "enumerated_targets": sum(bool(row.get("target_id")) for row in results),
        "unreachable": sum(category(row) == "unreachable" for row in results if row.get("target_id")),
        "succeeded": len(succeeded),
        "control_failure": sum(row["status"] == "control_failure" for row in attempted),
        "process_failure": sum(row["status"] == "process_failure" for row in attempted),
        "timeout": sum(row["status"] == "timeout" for row in attempted),
        "out_of_scope": sum(row["status"] == "out_of_scope" for row in results),
        "scene_generation_failure": sum(row["status"] == "scene_generation_failure" for row in scenes.values()),
    }
    return {
        "batch_id": config["batch_id"],
        "status": status,
        "stop_reason": stop_reason,
        "config": config,
        "scenes": scenes,
        "counts": counts,
        "attempt_success_rate": len(succeeded) / len(attempted) if attempted else None,
        "book_success_rate": books_succeeded / len(latest_by_book) if latest_by_book else None,
        "book_success_rate_definition": "每个 scene_id/target_id 只取最新一次 attempt；待测试书本不计入分母",
        "elapsed_s": time.monotonic() - started,
        "results": results,
        "note": "成功仅来自 episode.json；失败尝试不进入模仿训练集；批量任务完成不等于全部物理成功",
    }


def write_summary(root, summary):
    write_json(Path(root) / "batch_summary.json", summary)
    render_batch(root)


def main():
    parser = argparse.ArgumentParser(description="按 seed 生成独立场景，枚举全部书本，逐本隔离采集并可视化不可达目标")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--frozen-scene-dir", type=Path, help="固定 seed=42 场景目录；校验 URDF、清单和传感器场景哈希，不生成或重命名书本")
    parser.add_argument("--max-scenes", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=0, help="0 表示不限制本数，枚举场景内所有合格目标")
    parser.add_argument("--targets", nargs="+", help="仅用于小规模验证的目标 ID；默认枚举所有合格书本")
    parser.add_argument("--probe-decorations", action="store_true",
                        help="复测 --targets 指定的临时装饰书，成功后自动恢复采样")
    parser.add_argument("--workers", default="auto", help="正整数或 auto；auto 按 GPU、CPU 配额和内存共同计算总 world 数")
    parser.add_argument("--max-workers", type=int, default=8, help="auto 模式的 world 总数上限")
    parser.add_argument("--active-worlds", type=int, default=0, help="auto 模式需要扣除的已有 Isaac world 数")
    parser.add_argument("--gpu-reserve-mib", type=int, default=8192)
    parser.add_argument("--world-gpu-mib", type=int, default=4096)
    parser.add_argument("--cpu-per-world", type=float, default=3.0)
    parser.add_argument("--world-ram-mib", type=int, default=12288)
    parser.add_argument("--ram-reserve-gib", type=int, default=16)
    parser.add_argument("--per-target-timeout", type=float, default=3600.0)
    parser.add_argument("--total-timeout", type=float, default=0.0)
    parser.add_argument("--environment-prescan", action="store_true", help="非全知模式下先用无机械臂的全部 RGB-D 建图，再进行机械臂多视角扫描；全知模式跳过几何预扫")
    parser.add_argument("--prescan-timeout", type=float, default=1800.0)
    parser.add_argument("--replan-execute", type=int, default=10, choices=(10,), help="固定每 10 个物理帧从实际状态规划完整剩余路径")
    parser.add_argument("--policy-replan-frames", type=int, default=4, help="Diffusion 每隔多少个物理帧重新推理")
    parser.add_argument("--align-planning-timeout", type=float, default=120.0, help="每次对齐候选搜索的墙钟时间上限，秒")
    parser.add_argument("--tolerance-profile", choices=tuple(TOLERANCE_PROFILES), default="visual")
    parser.add_argument("--kinematic", action="store_true", help="禁用刚体动力学，使用运动学锁定检查 IK、碰撞和路径")
    parser.add_argument("--extraction-mode", choices=("free", "legacy"), default="free",
                        help="free 搜索三维离架路径，legacy 用原有目标和离架判据做对照")
    parser.add_argument("--prefer-direct-extension", action="store_true",
                        help="递书先验证完整的居中与前伸 IK 直连路径，无解时再搜索绕行")
    parser.add_argument("--omniscient", action=argparse.BooleanOptionalAction, default=True, help="默认使用全部初始场景几何；相机仅确认书名目标，雷达辅助对齐；--no-omniscient 可关闭")
    parser.add_argument("--kinematic-thickness-tolerance", type=float, default=0.003, help="运动学抓取间距与雷达测厚的最大绝对误差，米")
    parser.add_argument("--planner", choices=("ik-first", "ik-only", "diffusion"), default="ik-first",
                        help="默认先用纯 IK，规划失败后才在同一场景重新启动滚动 Diffusion")
    parser.add_argument("--policy-profile", default="policy_v4_title",
                        help="仅在 Diffusion 回退或指定 diffusion 对照时使用的策略权重")
    parser.add_argument("--ik-recovery", action=argparse.BooleanOptionalAction, default=True,
                        help="额外搜索夹持姿态和同步收拢转向路径")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--debug-views", action="store_true", help="保存不参与控制的三个额外近景，用于失败诊断视频")
    parser.add_argument("--font", type=Path, default=PROJECT_ROOT / "Gripper_models/Environment_models" / "fonts" / "NotoSansCJK-Bold.ttc")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="跳过已完成目标；超时目标使用新 attempt 目录")
    parser.add_argument("--retry-failures", action="store_true", help="与 --resume 连用；仅重试失败目标，保留成功轨迹")
    parser.add_argument("--allow-source-update", action="store_true", help="与 --resume 连用；冻结场景和策略不变时允许更新控制代码并记录来源历史")
    parser.add_argument("--reconcile-only", action="store_true", help="只根据实际 episode 文件修正汇总，不启动新仿真")
    args = parser.parse_args()
    if args.probe_decorations and not args.targets:
        parser.error("--probe-decorations 需要明确指定 --targets")
    if args.retry_failures and not args.resume:
        parser.error("--retry-failures 必须与 --resume 连用")
    if args.allow_source_update and not args.resume:
        parser.error("--allow-source-update 必须与 --resume 连用")
    if args.debug_views and args.no_images:
        parser.error("--debug-views 不能与 --no-images 同时使用")
    if args.kinematic_thickness_tolerance <= 0.0 or args.policy_replan_frames <= 0 or args.align_planning_timeout <= 0.0:
        parser.error("运动学抓取间距容差、Diffusion 重规划间隔和对齐搜索时限必须为正数")
    if args.max_scenes <= 0 or args.per_target_timeout <= 0 or args.max_workers <= 0 or args.active_worlds < 0:
        parser.error("场景数、并行上限和单本超时必须为正数；已有 world 数不能为负数")
    if min(args.gpu_reserve_mib, args.world_gpu_mib, args.world_ram_mib) <= 0 or args.cpu_per_world <= 0 or args.ram_reserve_gib < 0:
        parser.error("world 资源估计和 GPU 预留必须为正数，内存预留不能为负数")
    worker_request = args.workers.strip().lower()
    if args.reconcile_only or args.generate_only:
        args.workers = 1
        resource_plan = {"selection": "not_applicable", "reason": "不启动物理 world"}
    elif worker_request == "auto":
        args.workers, resource_plan = automatic_world_count(
            args.max_workers, args.active_worlds, args.gpu_reserve_mib,
            args.world_gpu_mib, args.cpu_per_world, args.world_ram_mib, args.ram_reserve_gib,
        )
    else:
        try:
            args.workers = int(worker_request)
        except ValueError:
            parser.error("--workers 必须是正整数或 auto")
        resource_plan = {"selection": "fixed", "selected_new_worlds": args.workers}
    if args.workers <= 0:
        parser.error("--workers 必须是正整数或 auto")
    if args.max_attempts < 0 or args.total_timeout < 0 or args.prescan_timeout <= 0:
        parser.error("总本数和总超时不能为负数，预扫超时必须为正数")
    seeds = args.seeds or list(range(args.seed_start, args.seed_start + args.max_scenes))
    if len(seeds) > args.max_scenes:
        seeds = seeds[:args.max_scenes]
    if len(set(seeds)) != len(seeds):
        parser.error("seed 不能重复")
    if args.frozen_scene_dir is not None and seeds != [42]:
        parser.error("--frozen-scene-dir 固定使用 --seed-start 42 和 --max-scenes 1")
    frozen_info = inspect_frozen_scene(args.frozen_scene_dir)[2] if args.frozen_scene_dir is not None else None
    args.output = args.output.resolve()
    font_path = args.font.resolve()
    if not font_path.is_file():
        raise FileNotFoundError(f"中文字体不存在: {font_path}")
    if args.planner == "ik-first":
        args.prefer_direct_extension = True
    if args.planner != "ik-only" and not args.policy_profile:
        parser.error("启用 Diffusion 时需要有效的 --policy-profile")
    policy = policy_configuration(args.policy_profile if args.planner == "diffusion" else "")
    config = {
        "batch_id": args.output.name,
        "seeds": seeds,
        "max_scenes": args.max_scenes,
        "frozen_scene": frozen_info is not None,
        "titles_frozen": frozen_info is not None,
        "frozen_scene_dir": frozen_info["source_directory"] if frozen_info else None,
        "frozen_scene_sha256": frozen_info["scene_file_sha256"] if frozen_info else {},
        "book_titles_sha256": frozen_info["book_titles_sha256"] if frozen_info else None,
        "spine_assets_sha256": frozen_info["spine_assets_sha256"] if frozen_info else None,
        "max_attempts": args.max_attempts,
        "targets": args.targets or [],
        "workers": args.workers,
        "worker_request": worker_request,
        "resource_plan": resource_plan,
        "per_target_timeout_s": args.per_target_timeout,
        "align_planning_timeout_s": args.align_planning_timeout,
        "total_timeout_s": args.total_timeout,
        "environment_prescan": args.environment_prescan,
        "prescan_used_for_geometry": bool(args.environment_prescan and not args.omniscient),
        "omniscient": bool(args.omniscient),
        "prescan_timeout_s": args.prescan_timeout,
        "full_path_to_stage_goal": True,
        "replan_execute": args.replan_execute,
        "tolerance_profile": args.tolerance_profile,
        "physics_mode": "kinematic" if args.kinematic else "local",
        "extraction_mode": args.extraction_mode,
        "prefer_direct_extension": args.prefer_direct_extension,
        "kinematic_thickness_tolerance_m": args.kinematic_thickness_tolerance,
        "enumerate_all_books_including_graspable_false": True,
        "temporary_decoration_after_no_path": FAILURE_LIMIT,
        "probe_decorations": args.probe_decorations,
        "policy_profile": policy["profile"],
        "planner": args.planner,
        "ik_recovery": args.ik_recovery,
        "fallback_profile": args.policy_profile if args.planner == "ik-first" else None,
        "inference_steps": policy["inference_steps"],
        "policy_replan_frames": args.policy_replan_frames,
        "checkpoint_hashes": policy.get("checkpoint_hashes", {}),
        "no_images": args.no_images,
        "debug_views": args.debug_views,
        "font": str(font_path),
        "font_sha256": file_hash(font_path),
        "generate_only": args.generate_only,
        "retry_failures": args.retry_failures,
        "allow_source_update": args.allow_source_update,
        "source_sha256": source_hash(),
        "source_history": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    started = time.monotonic()
    if args.reconcile_only:
        previous = read_json(args.output / "batch_summary.json")
        previous_config = previous["config"]
        previous_config.setdefault("source_history", [])
        current_hash = source_hash()
        if previous_config["source_sha256"] != current_hash:
            previous_config["source_history"].append({
                "from": previous_config["source_sha256"],
                "to": current_hash,
                "at": datetime.now(timezone.utc).isoformat(),
            })
            previous_config["source_sha256"] = current_hash
        reconciled = [reconcile_result(row) for row in previous["results"]]
        failed = any(row["status"] in ("control_failure", "process_failure", "timeout") for row in latest_book_results(reconciled))
        status = "completed_with_errors" if failed else "completed"
        write_json(args.output / "batch_config.json", previous_config)
        summary = summarize(previous_config, previous["scenes"], reconciled, started, status, "reconciled_from_episode")
        write_summary(args.output, summary)
        print(json.dumps({"status": status, "counts": summary["counts"]}, ensure_ascii=False, indent=2))
        return
    previous_results = []
    if args.output.exists() and any(args.output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"批量输出目录非空，请使用新目录或 --resume: {args.output}")
        previous_config_path = args.output / "batch_config.json"
        previous = read_json(previous_config_path)
        for key, default in (("planner", "ik-only" if previous["policy_profile"] == "expert" else "diffusion"),
                             ("ik_recovery", False), ("fallback_profile", None), ("probe_decorations", False)):
            if previous.get(key, default) != config[key]:
                raise ValueError(f"断点续跑配置不一致: {key}")
        if previous.get("extraction_mode", "legacy") != config["extraction_mode"]:
            raise ValueError("断点续跑配置不一致: extraction_mode；旧批次请指定 --extraction-mode legacy")
        if previous.get("prefer_direct_extension", False) != config["prefer_direct_extension"]:
            raise ValueError("断点续跑配置不一致: prefer_direct_extension")
        for key in ("policy_profile", "inference_steps", "targets", "checkpoint_hashes", "tolerance_profile", "physics_mode", "omniscient", "kinematic_thickness_tolerance_m", "environment_prescan", "prescan_timeout_s", "policy_replan_frames", "align_planning_timeout_s", "frozen_scene", "titles_frozen", "frozen_scene_dir", "frozen_scene_sha256", "book_titles_sha256", "spine_assets_sha256"):
            if previous.get(key, config[key]) != config[key]:
                raise ValueError(f"断点续跑配置不一致: {key}")
        if previous["source_sha256"] != config["source_sha256"]:
            if not args.allow_source_update:
                raise ValueError("断点续跑配置不一致: source_sha256；如需在冻结场景下更新控制代码，请显式使用 --allow-source-update")
            if not config["frozen_scene"]:
                raise ValueError("--allow-source-update 目前只允许经过哈希校验的冻结场景")
            config["source_history"] = previous.get("source_history", []) + [{
                "from": previous["source_sha256"], "to": config["source_sha256"],
                "at": datetime.now(timezone.utc).isoformat(),
            }]
            print(f"SOURCE_UPDATE_ACCEPTED={config['source_history'][-1]}", flush=True)
        previous_results = read_json(args.output / "batch_summary.json")["results"]
    else:
        if args.resume:
            raise FileNotFoundError("--resume 需要已有 batch_config.json 和 batch_summary.json")
    args.output.mkdir(parents=True, exist_ok=True)
    print("BATCH_RESOURCES=" + json.dumps(resource_plan, ensure_ascii=False), flush=True)
    write_json(args.output / "batch_config.json", config)
    results = [reconcile_result(row) for row in previous_results]
    completed_statuses = ("success", "out_of_scope") if args.retry_failures else ("success", "control_failure", "process_failure", "out_of_scope")
    completed = {
        (row["scene_id"], row["target_id"])
        for row in results
        if row["status"] in completed_statuses
    }
    attempts = len(latest_book_results(results))
    scenes = {}
    work = []
    stop_reason = "generated_only" if args.generate_only else ("limits_reached" if args.max_attempts else "all_books_enumerated")
    started = time.monotonic()
    env = environment()
    for seed in seeds:
        try:
            if frozen_info is not None:
                scene_path, manifest_path, frozen_info = inspect_frozen_scene(args.frozen_scene_dir)
                print("FROZEN_SCENE=" + json.dumps(frozen_info, ensure_ascii=False), flush=True)
            else:
                scene_path, manifest_path = generate_scene(
                    seed, args.output, env, font_path, sensor_scene=args.environment_prescan,
                )
            manifest = read_json(manifest_path)
            scene = {
                "seed": seed, "urdf": scene_path, "manifest": manifest_path,
                "frozen_scene": frozen_info is not None, "titles_frozen": frozen_info is not None,
            }
            if args.environment_prescan:
                scene["sensor_urdf"] = scene_path.parent / "bookshelf_sensor_scene.urdf"
            scenes[str(seed)] = {
                "scene_urdf": str(scene_path),
                "scene_manifest": str(manifest_path),
                "manifest_sha256": file_hash(manifest_path),
                "scene_sha256": file_hash(scene_path),
                "frozen_scene": frozen_info is not None,
                "titles_frozen": frozen_info is not None,
                "status": "frozen" if frozen_info is not None else "generated",
            }
            if args.environment_prescan:
                scenes[str(seed)]["sensor_scene_sha256"] = file_hash(scene["sensor_urdf"])
            if args.environment_prescan and not args.omniscient and not args.generate_only:
                scene["prescan_report"] = run_scene_prescan(scene, args, env)
                scenes[str(seed)]["status"] = "prescanned"
                scenes[str(seed)]["prescan_report"] = str(scene["prescan_report"])
            books = [item for item in manifest["objects"] if item["kind"] == "book"]
            if args.targets:
                by_name = {item["name"]: item for item in books}
                unknown = set(args.targets) - set(by_name)
                if unknown:
                    raise ValueError(f"目标不存在或不可抓取: {sorted(unknown)}")
                books = [by_name[name] for name in args.targets]
            scenes[str(seed)]["enumerated_book_count"] = len(books)
            pool = BookSampling(manifest)
            scene["sampling_pool"] = pool
            selection = pool.snapshot()
            paused = set(selection["temporary_decorations"])
            skipped = [b["name"] for b in books if b["name"] in paused and not args.probe_decorations]
            books = [b for b in books if b["name"] not in skipped]
            scenes[str(seed)].update(
                sampling_layout_sha256=pool.layout, sampling_targets=[b["name"] for b in books if b.get("graspable", True)],
                skipped_temporary_decorations=skipped, temporary_decorations=sorted(paused))
            if skipped:
                print(f"SKIP_TEMPORARY_DECORATIONS seed={seed} targets={skipped}", flush=True)
            for book in books:
                if (str(seed), book["name"]) in completed:
                    continue
                try:
                    book_episode_target(book)
                except ValueError as error:
                    result = out_of_scope_result(scene, book, str(error), policy)
                    result["attempt"] = 0
                    results.append(result)
                    continue
                if args.max_attempts and attempts >= args.max_attempts:
                    stop_reason = "max_attempts"
                    break
                if args.total_timeout and time.monotonic() - started >= args.total_timeout:
                    stop_reason = "total_timeout"
                    break
                if not args.generate_only:
                    work.append((scene, book))
                    attempts += 1
            if stop_reason in ("max_attempts", "total_timeout"):
                break
        except Exception as error:
            scenes[str(seed)] = {
                "status": "frozen_scene_validation_failure" if frozen_info is not None else "scene_generation_failure",
                "failure_reason": f"{type(error).__name__}: {error}",
            }
            stop_reason = "scene_errors_present"
    status = "generated_only" if args.generate_only else "running"
    write_summary(args.output, summarize(config, scenes, results, started, status, stop_reason))
    if not args.generate_only and work:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {}
            for scene, book in work:
                previous_attempts = [row for row in results if row["scene_id"] == str(scene["seed"]) and row["target_id"] == book["name"]]
                attempt = max([row.get("attempt", 1) for row in previous_attempts], default=0) + 1
                output = args.output / "episodes" / f"seed_{scene['seed']}" / book["name"]
                while any((output / f"attempt_{idx:03d}").exists() for idx in range(attempt, attempt+3)):
                    attempt += 1
                future = executor.submit(run_book_attempts, scene, book, output, attempt, args, policy)
                futures[future] = (scene, book, attempt)
            try:
                for future in as_completed(futures):
                    scene, book, attempt = futures[future]
                    try:
                        completed_attempts = future.result()
                    except Exception as error:
                        result = out_of_scope_result(scene, book, f"{type(error).__name__}: {error}", policy)
                        result.update(status="process_failure", attempt=attempt)
                        completed_attempts = [result]
                    results.extend(completed_attempts)
                    result = completed_attempts[-1]
                    updated = scene["sampling_pool"].update(completed_attempts)
                    scenes[str(scene["seed"])]["temporary_decorations"] = updated["temporary_decorations"]
                    write_summary(args.output, summarize(config, scenes, results, started, status, stop_reason))
                    print(
                        f"BATCH_BOOK scene={scene['seed']} target={book['name']} "
                        f"status={result['status']} seconds={result['wall_time_s']:.1f}",
                        flush=True,
                    )
            except KeyboardInterrupt:
                stop_reason = "interrupted"
                for future in futures:
                    future.cancel()
                status = "interrupted"
    if stop_reason == "interrupted":
        status = "interrupted"
    elif args.generate_only:
        status = "generated_only"
    elif stop_reason in ("max_attempts", "total_timeout", "scene_errors_present"):
        status = "completed_with_errors"
    elif any(row["status"] in ("control_failure", "process_failure", "timeout") for row in latest_book_results(results)):
        status = "completed_with_errors"
    else:
        status = "completed"
    summary = summarize(config, scenes, results, started, status, stop_reason)
    write_json(args.output / "batch_summary.json", summary)
    print(json.dumps({"status": status, "stop_reason": stop_reason, "counts": summary["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
