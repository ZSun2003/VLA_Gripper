from pathlib import Path
import argparse
import os


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "source" / "openvla-7b"


def main():
    parser = argparse.ArgumentParser(description="下载 OpenVLA-7B 源模型到 VLA/source")
    parser.add_argument("--repo-id", default="openvla/openvla-7b")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = parser.parse_args()
    os.environ["HF_ENDPOINT"] = args.endpoint
    from huggingface_hub import snapshot_download

    args.output.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=args.output,
        local_dir_use_symlinks=False,
        max_workers=8,
    )
    print(f"SOURCE_MODEL_READY={path}")


if __name__ == "__main__":
    main()
