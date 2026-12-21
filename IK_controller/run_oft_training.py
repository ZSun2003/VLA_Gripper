from pathlib import Path
import argparse
import json
import os
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent / "VLA"


def main():
    parser = argparse.ArgumentParser(description="使用真实 RLDS 示范动作启动 OpenVLA-OFT FP32 微调")
    parser.add_argument("--config", type=Path, default=ROOT / "oft_config.json")
    parser.add_argument("--max-steps", type=int, help="覆盖配置中的训练步数")
    parser.add_argument("--save-freq", type=int, help="覆盖配置中的检查点保存间隔")
    parser.add_argument("--val-freq", type=int, help="覆盖配置中的验证间隔")
    parser.add_argument("--print-command", action="store_true", help="只打印解析后的训练命令，不检查或读取示范数据")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for argument, key in ((args.max_steps, "max_steps"), (args.save_freq, "save_freq"), (args.val_freq, "val_freq")):
        if argument is not None:
            if argument <= 0:
                parser.error(f"{key} 必须为正数")
            config[key] = argument
    source_code = ROOT / "source" / "openvla-oft"
    source_model = (ROOT / config["source_model"]).resolve()
    data_root = (ROOT / config["data_root_dir"]).resolve()
    run_root = (ROOT / config["run_root_dir"]).resolve()
    dataset_path = data_root / config["dataset_name"]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes",
        "1",
        "--nproc-per-node",
        "1",
        str(Path(__file__).resolve().parent / "launch_oft.py"),
        "--vla_path",
        str(source_model),
        "--data_root_dir",
        str(data_root),
        "--dataset_name",
        config["dataset_name"],
        "--run_root_dir",
        str(run_root),
        "--training_dtype",
        config["training_dtype"],
        "--use_l1_regression",
        str(config["use_l1_regression"]),
        "--use_diffusion",
        str(config["use_diffusion"]),
        "--use_film",
        str(config["use_film"]),
        "--num_images_in_input",
        str(config["num_images_in_input"]),
        "--use_proprio",
        str(config["use_proprio"]),
        "--batch_size",
        str(config["batch_size"]),
        "--grad_accumulation_steps",
        str(config["gradient_accumulation_steps"]),
        "--learning_rate",
        str(config["learning_rate"]),
        "--max_steps",
        str(config["max_steps"]),
        "--use_val_set",
        "True",
        "--val_freq",
        str(config["val_freq"]),
        "--save_freq",
        str(config["save_freq"]),
        "--save_latest_checkpoint_only",
        "True",
        "--image_aug",
        "True",
        "--lora_rank",
        str(config["lora_rank"]),
        "--merge_lora_during_training",
        str(config["merge_lora_during_training"]),
        "--wandb_entity",
        os.environ.get("WANDB_ENTITY", "local"),
        "--wandb_project",
        "vla-gripper",
    ]
    printable = f"cd {shlex.quote(str(source_code))} && " + shlex.join(command)
    if args.print_command:
        print(printable)
        return
    dataset_info = sorted(dataset_path.glob("*/dataset_info.json"))
    if not dataset_info:
        raise FileNotFoundError(
            f"缺少真实 RLDS 示范数据: {dataset_path}/<版本>/dataset_info.json。"
            "请先采集并转换 Seeed 抓取示范；不会用随机动作或中文语义样本替代。"
        )
    required_version = config.get("required_dataset_version")
    if required_version:
        dataset_info = [
            path for path in dataset_info
            if json.loads(path.read_text(encoding="utf-8")).get("version") == required_version
        ]
        if not dataset_info:
            raise ValueError(f"必须使用包含书名语言输入的 RLDS {required_version}")
    conversion_summary_path = data_root / "conversion_summary.json"
    conversion_summary = json.loads(conversion_summary_path.read_text(encoding="utf-8")) if conversion_summary_path.is_file() else {}
    if conversion_summary.get("instruction_source") != config.get("language_instruction_source"):
        raise ValueError("RLDS 没有经过书名指令校验，请先使用新版转换器生成数据")
    run_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_code) + os.pathsep + environment.get("PYTHONPATH", "")
    print(f"OFT_DATASET_VERIFIED={dataset_path}", flush=True)
    print(printable, flush=True)
    subprocess.run(command, cwd=source_code, env=environment, check=True)


if __name__ == "__main__":
    main()
