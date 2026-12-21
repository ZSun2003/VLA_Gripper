from collections import defaultdict
from pathlib import Path
import argparse
import json

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parent


def stratified_samples(records, limit):
    if limit <= 0 or len(records) <= limit:
        return records
    groups = defaultdict(list)
    for record in records:
        groups[record["sample_type"]].append(record)
    selected = []
    while len(selected) < limit:
        for sample_type in sorted(groups):
            if groups[sample_type] and len(selected) < limit:
                selected.append(groups[sample_type].pop(0))
    return selected


def parse_prediction(text):
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("输出中没有 JSON")
    return json.loads(text[start:end + 1])


def main():
    parser = argparse.ArgumentParser(description="评估 LoRA 模型在未见过同义表达上的 JSON 指令输出")
    parser.add_argument("--source", type=Path, default=ROOT / "source" / "openvla-7b")
    parser.add_argument("--adapter", type=Path, default=ROOT / "finetuned" / "openvla-7b-book-dialogue-lora")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "validation.jsonl")
    parser.add_argument("--max-samples", type=int, default=64, help="0 表示全部")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--merge", action="store_true", help="先在当前精度合并 LoRA，再转换到部署精度")
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = stratified_samples(records, args.max_samples)
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    processor = AutoProcessor.from_pretrained(args.source, trust_remote_code=True)
    base = AutoModelForVision2Seq.from_pretrained(
        args.source,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    if args.merge:
        model = model.merge_and_unload()
    model = model.to("cuda:0", dtype=dtype)
    model.eval()
    totals = defaultdict(int)
    by_type = defaultdict(lambda: defaultdict(int))
    predictions = []
    for index, record in enumerate(records, 1):
        image = Image.open(ROOT / record["image"]).convert("RGB")
        inputs = processor(record["prompt"], image).to("cuda:0", dtype=dtype)
        with torch.no_grad():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=not args.disable_cache)
        new_tokens = generated[0, inputs["input_ids"].shape[1]:]
        text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        expected = json.loads(record["response"])
        actual = None
        result = {
            "sample_id": record["sample_id"],
            "sample_type": record["sample_type"],
            "instruction": record["instruction"],
            "expected": expected,
            "generated": text,
        }
        try:
            actual = parse_prediction(text)
            result["prediction"] = actual
            exact = actual == expected
            operation_correct = actual.get("op") == expected.get("op")
            target_correct = actual.get("target_id") == expected.get("target_id")
            totals["valid_json"] += 1
            by_type[record["sample_type"]]["valid_json"] += 1
        except (ValueError, json.JSONDecodeError) as error:
            exact = operation_correct = target_correct = False
            result["error"] = str(error)
        totals["exact"] += int(exact)
        totals["operation_correct"] += int(operation_correct)
        if expected.get("target_id") is not None:
            totals["target_applicable"] += 1
            totals["target_correct"] += int(target_correct)
        if expected.get("candidate_ids") is not None:
            totals["candidate_applicable"] += 1
            totals["candidate_correct"] += int(actual.get("candidate_ids") == expected.get("candidate_ids")) if isinstance(actual, dict) else 0
        by_type[record["sample_type"]]["count"] += 1
        by_type[record["sample_type"]]["exact"] += int(exact)
        by_type[record["sample_type"]]["operation_correct"] += int(operation_correct)
        predictions.append(result)
        if index % 10 == 0 or index == len(records):
            print(f"EVAL {index}/{len(records)} exact={totals['exact'] / index:.3f} op={totals['operation_correct'] / index:.3f}", flush=True)
    count = len(records)
    summary = {
        "samples": count,
        "exact_json_accuracy": totals["exact"] / count,
        "valid_json_rate": totals["valid_json"] / count,
        "operation_accuracy": totals["operation_correct"] / count,
        "target_accuracy": totals["target_correct"] / max(1, totals["target_applicable"]),
        "target_samples": totals["target_applicable"],
        "candidate_accuracy": totals["candidate_correct"] / max(1, totals["candidate_applicable"]),
        "candidate_samples": totals["candidate_applicable"],
        "by_type": {key: dict(value) for key, value in by_type.items()},
        "held_out_vocabulary": all(record.get("lexical_split") == "held_out" for record in records),
        "deployment_dtype": args.dtype,
        "merged_before_dtype_conversion": args.merge,
        "grasp_success_evaluated": False,
    }
    results_dir = args.results_dir or args.adapter
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "evaluation_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (results_dir / "validation_predictions.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in predictions), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
