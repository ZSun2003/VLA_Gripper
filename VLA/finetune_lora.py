from collections import Counter
from pathlib import Path
import argparse
import json
import math
import random
import time
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


ROOT = Path(__file__).resolve().parent


def load_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mark_span(weights, input_ids, token_ids, value, start):
    for index in range(start, len(input_ids) - len(token_ids) + 1):
        if input_ids[index:index + len(token_ids)] == token_ids:
            weights[index:index + len(token_ids)] = [value] * len(token_ids)


def answer_loss_weights(tokenizer, input_ids, prompt_length, response, target_weight, operation_weight):
    weights = [0.0] * prompt_length + [1.0] * (len(input_ids) - prompt_length)
    mark_span(
        weights,
        input_ids,
        tokenizer(response["op"], add_special_tokens=False)["input_ids"],
        operation_weight,
        prompt_length,
    )
    target_ids = []
    if response.get("target_id"):
        target_ids.append(response["target_id"])
    target_ids.extend(response.get("candidate_ids", []))
    for target_id in target_ids:
        mark_span(
            weights,
            input_ids,
            tokenizer(target_id, add_special_tokens=False)["input_ids"],
            target_weight,
            prompt_length,
        )
    return weights


def weighted_causal_loss(output, batch):
    labels = batch["labels"]
    weights = batch["loss_weights"]
    patch_count = output.logits.shape[1] - labels.shape[1]
    if patch_count:
        labels = torch.cat(
            [labels[:, :1], torch.full((labels.shape[0], patch_count), -100, dtype=labels.dtype, device=labels.device), labels[:, 1:]],
            dim=1,
        )
        weights = torch.cat(
            [weights[:, :1], torch.zeros((weights.shape[0], patch_count), dtype=weights.dtype, device=weights.device), weights[:, 1:]],
            dim=1,
        )
    targets = labels[:, 1:]
    weights = weights[:, 1:]
    mask = targets != -100
    # Only answer tokens contribute. Avoid allocating another full vocabulary
    # distribution for the much longer image and shelf context.
    losses = F.cross_entropy(output.logits[:, :-1][mask].float(), targets[mask], reduction="none")
    return (losses * weights[mask]).sum() / weights[mask].sum().clamp_min(1e-8)


@lru_cache(maxsize=4)
def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class InstructionDataset(Dataset):
    def __init__(self, records, processor, max_length, target_weight=10.0, operation_weight=5.0):
        self.records = records
        self.processor = processor
        self.max_length = max_length
        self.target_weight = target_weight
        self.operation_weight = operation_weight
        self.pad_token_id = processor.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = processor.tokenizer.eos_token_id

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = load_image(ROOT / record["image"])
        full_text = record["prompt"] + record["response"] + self.processor.tokenizer.eos_token
        inputs = self.processor(full_text, image)
        input_ids = inputs["input_ids"][0].tolist()
        prompt_ids = self.processor.tokenizer(record["prompt"], add_special_tokens=True)["input_ids"]
        if len(input_ids) > self.max_length:
            raise ValueError(f"{record['sample_id']} 长度 {len(input_ids)} 超过 max_length={self.max_length}")
        if len(prompt_ids) >= len(input_ids):
            raise ValueError(f"{record['sample_id']} 没有可训练的答案 token")
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):].copy()
        response = json.loads(record["response"])
        loss_weights = answer_loss_weights(
            self.processor.tokenizer,
            input_ids,
            len(prompt_ids),
            response,
            self.target_weight,
            self.operation_weight,
        )
        if record.get("reader_weighted"):
            for j in range(len(prompt_ids), len(input_ids)):
                if tokenizer_digit(self.processor.tokenizer, input_ids[j]):
                    loss_weights[j] = self.target_weight
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "loss_weights": loss_weights,
            "pixel_values": inputs["pixel_values"][0],
        }

    def collate(self, features):
        longest = max(len(feature["input_ids"]) for feature in features)

        def pad(values, fill):
            return values + [fill] * (longest - len(values))

        return {
            "input_ids": torch.tensor([pad(feature["input_ids"], self.pad_token_id) for feature in features], dtype=torch.long),
            "attention_mask": torch.tensor([pad(feature["attention_mask"], 0) for feature in features], dtype=torch.long),
            "labels": torch.tensor([pad(feature["labels"], -100) for feature in features], dtype=torch.long),
            "loss_weights": torch.tensor([pad(feature["loss_weights"], 0.0) for feature in features], dtype=torch.float32),
            "pixel_values": torch.stack([feature["pixel_values"] for feature in features]),
        }


def tokenizer_digit(tokenizer, token_id):
    return tokenizer.convert_ids_to_tokens(token_id).lstrip("▁").isdigit()


def move_batch(batch, device, dtype):
    return {
        key: value.to(device=device, dtype=dtype) if key == "pixel_values" else value.to(device=device)
        for key, value in batch.items()
    }


def validation_loss(model, loader, device, dtype):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device, dtype)
            output = model(**{key: batch[key] for key in ("input_ids", "attention_mask", "pixel_values")})
            losses.append(float(weighted_causal_loss(output, batch)))
    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    parser = argparse.ArgumentParser(description="OpenVLA-7B 中文书架高层指令 LoRA 微调")
    parser.add_argument("--config", type=Path, default=ROOT / "finetune_config.json")
    parser.add_argument("--max-steps", type=int, help="覆盖配置；用于小规模真实训练检查")
    parser.add_argument("--output", type=Path, help="覆盖微调模型输出目录")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    if args.output is not None:
        config["output_dir"] = str(args.output)
    source = (ROOT / config["source_model"]).resolve()
    output_dir = (ROOT / config["output_dir"]).resolve()
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA 微调需要 CUDA GPU")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForVision2Seq, AutoProcessor, get_cosine_schedule_with_warmup

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[config["training_dtype"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("当前显卡不支持 BF16 训练")
    processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        source,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if config.get("init_adapter"):
        init_adapter = Path(config["init_adapter"])
        if not init_adapter.is_absolute():
            init_adapter = ROOT / init_adapter
        model = PeftModel.from_pretrained(model, init_adapter.resolve(), is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    if dtype == torch.bfloat16:
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
    model.print_trainable_parameters()
    device = torch.device("cuda:0")
    model.to(device)
    model.train()
    train_records = load_records(ROOT / config["train_data"])
    validation_records = load_records(ROOT / config["validation_data"])
    train_data = InstructionDataset(
        train_records,
        processor,
        config["max_length"],
        config["target_token_weight"],
        config["operation_token_weight"],
    )
    sampler = None
    shuffle = True
    if config["balance_sample_types"]:
        counts = Counter(record["sample_type"] for record in train_records)
        weights = [1.0 / math.sqrt(counts[record["sample_type"]]) for record in train_records]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        shuffle = False
    train_loader = DataLoader(
        train_data,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        sampler=sampler,
        collate_fn=train_data.collate,
    )
    validation_subset = Subset(
        InstructionDataset(
            validation_records,
            processor,
            config["max_length"],
            config["target_token_weight"],
            config["operation_token_weight"],
        ),
        range(min(config["validation_max_samples"], len(validation_records))),
    )
    validation_loader = DataLoader(
        validation_subset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=validation_subset.dataset.collate,
    )
    steps_per_epoch = math.ceil(len(train_loader) / config["gradient_accumulation_steps"])
    total_steps = steps_per_epoch * config["epochs"]
    if config["max_steps"] > 0:
        total_steps = min(total_steps, config["max_steps"])
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        fused=True,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 20),
        num_training_steps=total_steps,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_adapter(path, step):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path, safe_serialization=True)
        processor.save_pretrained(path)
        (path / "training_state.json").write_text(json.dumps({"optimizer_step": step}, indent=2), encoding="utf-8")
        print(f"ADAPTER_SAVED={path}", flush=True)

    optimizer_step = 0
    micro_step = 0
    running_losses = []
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(config["epochs"]):
        for batch in train_loader:
            batch = move_batch(batch, device, dtype)
            output = model(**{key: batch[key] for key in ("input_ids", "attention_mask", "pixel_values")})
            batch_loss = weighted_causal_loss(output, batch)
            loss = batch_loss / config["gradient_accumulation_steps"]
            loss.backward()
            running_losses.append(float(batch_loss.detach()))
            micro_step += 1
            if micro_step % config["gradient_accumulation_steps"] != 0:
                continue
            torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            if optimizer_step % config["log_every"] == 0 or optimizer_step == 1:
                recent = running_losses[-config["log_every"] * config["gradient_accumulation_steps"]:]
                elapsed = time.time() - started
                print(
                    f"TRAIN step={optimizer_step}/{total_steps} epoch={epoch + 1} "
                    f"loss={sum(recent) / len(recent):.6f} lr={scheduler.get_last_lr()[0]:.6g} "
                    f"elapsed={elapsed:.1f}s peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
                    flush=True,
                )
            if config["save_every"] and optimizer_step % config["save_every"] == 0 and optimizer_step < total_steps:
                save_adapter(output_dir / "checkpoints" / f"step_{optimizer_step:04d}", optimizer_step)
            if optimizer_step >= total_steps:
                break
        if optimizer_step >= total_steps:
            break
    final_validation_loss = validation_loss(model, validation_loader, device, dtype)
    save_adapter(output_dir, optimizer_step)
    summary = {
        "source_model": str(source),
        "output_dir": str(output_dir),
        "train_samples": len(train_records),
        "validation_samples": len(validation_records),
        "optimizer_steps": optimizer_step,
        "final_train_loss": running_losses[-1],
        "validation_loss": final_validation_loss,
        "elapsed_seconds": time.time() - started,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "balance_sample_types": config["balance_sample_types"],
        "training_dtype": config["training_dtype"],
        "deployment_dtype": config["deployment_dtype"],
        "held_out_vocabulary_validation": True,
        "includes_low_level_grasp_demos": False,
        "grasp_success_validated": False,
        "config": config,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FINETUNE_COMPLETE={output_dir}; VALIDATION_LOSS={final_validation_loss:.6f}", flush=True)


if __name__ == "__main__":
    main()
