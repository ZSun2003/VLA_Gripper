from pathlib import Path
import sys
import argparse
import json
import re

import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from VLA.semantic_grounding import SemanticGrounder
from VLA.task_semantics import DialogueState, build_prompt, get_object, scene_context


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="BF16 部署：生成一条中文书架高层指令并校验状态跳转")
    parser.add_argument("instruction", help="中文书名、空间、颜色、确认、微调或重置指令")
    parser.add_argument("--manifest", type=Path, default=ROOT.parent / "Gripper_models/Environment_models" / "bookshelf_scene.json")
    parser.add_argument("--bookshelf", choices=("bookshelf_west", "bookshelf_south", "bookshelf_north"))
    parser.add_argument("--shelf", choices=("space_350_lower", "space_350_middle", "space_350_upper"))
    parser.add_argument("--current-target", help="确认/微调时的当前 object_id")
    parser.add_argument("--source", type=Path, default=ROOT / "source" / "openvla-7b")
    parser.add_argument("--adapter", type=Path, default=ROOT / "finetuned" / "openvla-7b-book-dialogue-lora-v4-scene848")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    objects = manifest["objects"]
    title_match = re.search(r"《([^》]+)》", args.instruction)
    requested_title = title_match.group(1) if title_match else None
    if requested_title is None:
        requested_title = next(
            (
                title
                for title in sorted({item["title"] for item in objects if item.get("title")}, key=len, reverse=True)
                if title in args.instruction
            ),
            None,
        )
    title_matches = []
    if requested_title is not None:
        title_matches = [item for item in objects if item.get("title") == requested_title and item.get("graspable", True)]
        if not title_matches:
            raise ValueError(f"场景中没有书名《{requested_title}》")
        args.bookshelf = title_matches[0]["bookshelf"]
        args.shelf = title_matches[0]["shelf"]
    if args.current_target:
        current = get_object(objects, args.current_target)
        args.bookshelf = current["bookshelf"]
        args.shelf = current["shelf"]
    vocabulary = json.loads((ROOT / "vocabulary.json").read_text(encoding="utf-8"))
    for argument, key in (("bookshelf", "bookshelf"), ("shelf", "shelf")):
        if getattr(args, argument) is not None:
            continue
        for candidate, variants in vocabulary[key].items():
            aliases = variants["train"] + variants["held_out"]
            if any(alias in args.instruction for alias in sorted(aliases, key=len, reverse=True)):
                setattr(args, argument, candidate)
                break
    if args.bookshelf is None:
        args.bookshelf = "bookshelf_west"
    if args.shelf is None:
        args.shelf = "space_350_lower"
    context = scene_context(
        objects,
        args.bookshelf,
        args.shelf,
        current_target=args.current_target,
        awaiting_confirmation=bool(args.current_target),
        include_neighbors=bool(args.current_target),
    )
    if title_matches:
        context["title_matches"] = [
            {
                "id": item["name"],
                "title": item["title"],
                "bookshelf": item["bookshelf"],
                "shelf": item["shelf"],
            }
            for item in title_matches
        ]
    prompt = build_prompt(context, args.instruction)
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.source, trust_remote_code=True)
    base = AutoModelForVision2Seq.from_pretrained(
        args.source,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, args.adapter).to("cuda:0", dtype=torch.bfloat16)
    model.eval()
    image = Image.open(ROOT / "data" / "images" / f"{args.bookshelf}.png").convert("RGB")
    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    with torch.no_grad():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
    new_tokens = generated[0, inputs["input_ids"].shape[1]:]
    text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    start, end = text.find("{"), text.rfind("}")
    model_prediction = {}
    if start >= 0 and end >= start:
        try:
            model_prediction = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    prediction, grounding_mode = SemanticGrounder(objects).resolve(
        args.instruction,
        args.bookshelf,
        args.shelf,
        current_target=args.current_target,
        model_prediction=model_prediction,
    )
    if not prediction:
        raise ValueError(f"模型没有输出有效 JSON，场景定位层也无法解析指令: {text}")
    operation = prediction.get("op")
    if operation not in {"approach", "confirm_grasp", "adjust_target", "reset", "request_clarification"}:
        raise ValueError(f"模型返回了未知操作: {operation}")
    target_id = prediction.get("target_id")
    target = get_object(objects, target_id) if target_id else None
    for candidate_id in prediction.get("candidate_ids", []):
        get_object(objects, candidate_id)
    if operation in ("approach", "adjust_target") and prediction.get("requires_confirmation") is not True:
        raise ValueError("移动或微调目标必须设置 requires_confirmation=true")
    if operation == "approach" and target is not None:
        if title_matches and target["name"] not in {item["name"] for item in title_matches}:
            raise ValueError("模型返回的目标与用户指定书名不符")
        if not title_matches and (target["bookshelf"], target["shelf"]) != (args.bookshelf, args.shelf):
            raise ValueError("模型返回的目标不在指定书架隔间内")
    state = DialogueState()
    state.current_target = args.current_target
    state.awaiting_confirmation = bool(args.current_target)
    state.apply(prediction)
    print(
        json.dumps(
            {
                "deployment_dtype": "bf16",
                "grounding_mode": grounding_mode,
                "model_raw_output": text,
                "instruction": args.instruction,
                "bookshelf": args.bookshelf,
                "shelf": args.shelf,
                "prediction": prediction,
                "current_target": state.current_target,
                "awaiting_confirmation": state.awaiting_confirmation,
                "confirmed_target": state.confirmed_target,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
