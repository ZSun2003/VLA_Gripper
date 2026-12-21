from pathlib import Path
import sys
import argparse
import json
import shutil

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from IK_controller import vla_gripper_dataset_builder
import tensorflow_datasets as tfds
from tensorflow_datasets.core.utils import gcs_utils


def main():
    parser = argparse.ArgumentParser(description="将成功 Isaac 专家示范转换为 OFT RLDS")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    for episode in args.input.glob("episode_*"):
        target = args.output / episode.name
        target.mkdir(exist_ok=True)
        for name in ("episode.json", "steps.jsonl"):
            (target / name).write_bytes((episode / name).read_bytes())
        for image in (episode / "images").glob("*.jpg"):
            (target / "images").mkdir(exist_ok=True)
            (target / "images" / image.name).write_bytes(image.read_bytes())
    import tensorflow as tf

    dataset_info = args.output / "vla_gripper_bookshelf" / str(vla_gripper_dataset_builder.VlaGripperBookshelf.VERSION) / "dataset_info.json"
    version_dir = dataset_info.parent
    if version_dir.is_dir():
        cached = json.loads(dataset_info.read_text(encoding="utf-8")) if dataset_info.is_file() else None
        empty_stale_cache = cached is None and not any(version_dir.iterdir())
        placeholder_cache = (
            cached is not None and "features" not in cached and set(cached) == {"name", "version"}
            and all(path == dataset_info for path in version_dir.iterdir())
        )
        if empty_stale_cache or placeholder_cache:
            shutil.rmtree(version_dir)
        elif cached is not None and "features" not in cached:
            raise ValueError(f"无法识别不完整的 RLDS 缓存，请检查: {dataset_info}")
    gcs_utils._is_gcs_disabled = True
    builder = vla_gripper_dataset_builder.VlaGripperBookshelf(data_dir=str(args.output))
    builder.download_and_prepare(
        download_config=tfds.core.download.DownloadConfig(manual_dir=str(args.output), try_download_gcs=False)
    )
    datasets = builder.as_dataset()
    counts = {name: sum(1 for _ in dataset) for name, dataset in datasets.items()}
    if not counts.get("train") or not counts.get("validation"):
        raise RuntimeError(f"RLDS 划分为空: {counts}")
    sample = next(iter(datasets["train"]))
    language_instruction = sample["task"]["language_instruction"].numpy().decode("utf-8")
    if "《" not in language_instruction or "》" not in language_instruction:
        raise RuntimeError(f"轨迹级语言输入没有使用书名: {language_instruction}")
    sample_step = next(iter(sample["steps"]))
    if sample_step["action"].shape != (8,):
        raise RuntimeError(f"动作维度错误: {sample_step['action'].shape}")
    observation = sample_step["observation"]
    if observation["image_wrist"].shape != (360, 640, 3):
        raise RuntimeError(f"手部传感器图像维度错误: {observation['image_wrist'].shape}")
    if observation["joint_state"].shape != (14,):
        raise RuntimeError(f"本体状态维度错误: {observation['joint_state'].shape}")
    if observation["finger_contact_force_vectors_world"].shape != (2, 3):
        raise RuntimeError(f"力向量维度错误: {observation['finger_contact_force_vectors_world'].shape}")
    summary = {
        "episodes": counts,
        "features": list(sample_step["observation"].keys()),
        "action_shape": list(sample_step["action"].shape),
        "joint_state_shape": list(observation["joint_state"].shape),
        "force_vector_shape": list(observation["finger_contact_force_vectors_world"].shape),
        "output": str(args.output),
        "language_instruction": language_instruction,
        "instruction_source": "book_title_target_instruction_v1",
        "dataset_version": str(vla_gripper_dataset_builder.VlaGripperBookshelf.VERSION),
        "dataset_info_features": list(builder.info.features),
        "offline_gcs_disabled": True,
        "failed_episodes_included": False,
        "full_user_flow_required_for_automatic": True,
        "manual_human_acceptance_allowed": True,
    }
    (args.output / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
