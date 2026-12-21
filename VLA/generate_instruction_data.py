from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import random
import sys

from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from VLA.task_semantics import (
    BOOKSHELF_ALIASES,
    COLOR_ALIASES,
    SHELF_ALIASES,
    SHELF_ORDER,
    SIZE_ALIASES,
    books_in_row,
    build_prompt,
    response_text,
    scene_context,
)


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
from IK_controller.book_sampling import sampling_objects

VOCABULARY_PATH = ROOT / "vocabulary.json"
NUMBER_TEXT = "零一二三四五六七八九"


def chinese_number(value):
    if value < 10:
        return NUMBER_TEXT[value]
    if value < 20:
        return "十" + (NUMBER_TEXT[value % 10] if value % 10 else "")
    tens, units = divmod(value, 10)
    return NUMBER_TEXT[tens] + "十" + (NUMBER_TEXT[units] if units else "")


class Vocabulary:
    def __init__(self, path, rng, held_out=False):
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.rng = rng
        self.variant = "held_out" if held_out else "train"

    def pick(self, key, subkey=None):
        data = self.data[key] if subkey is None else self.data[key][subkey]
        return self.rng.choice(data[self.variant])

    def request(self, target):
        prefix = self.pick("request_prefix")
        suffix = self.pick("request_suffix")
        if prefix == "请把":
            return f"{prefix}{target}拿来{suffix}"
        if prefix == "把这本书拿来：":
            return f"把{target}拿来{suffix}"
        return f"{prefix}{target}{suffix}"


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="生成中文书架指令 LoRA 数据；验证集使用未参与训练的同义表达")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json")
    parser.add_argument("--overview", type=Path, default=PROJECT_ROOT / "Gripper_models/Environment_models" / "hpc_results" / "final_overview.png")
    parser.add_argument("--vocabulary", type=Path, default=VOCABULARY_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instruction-mode", choices=("title", "mixed"), default="title", help="title 使用书名作为抓取指令；mixed 保留空间、尺寸和颜色描述")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    objects = sampling_objects(manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(exist_ok=True)
    overview = Image.open(args.overview).convert("RGB")
    crops = {
        "bookshelf_west": (0, 360, 640, 720),
        "bookshelf_north": (640, 360, 1280, 720),
        "bookshelf_south": (1920, 0, 2560, 360),
    }
    for bookshelf, box in crops.items():
        overview.crop(box).save(image_dir / f"{bookshelf}.png")
    overview.save(image_dir / "overview.png")
    for bookshelf in BOOKSHELF_ALIASES:
        for shelf in SHELF_ORDER:
            books_in_row(objects, bookshelf, shelf)
    books = [item for item in objects if item["kind"] == "book" and item.get("graspable", True)]
    if not books:
        parser.error("没有可用于指令采样的书本")
    titled = [item for item in books if item["title"]]
    if args.instruction_mode == "title" and len(titled) != len(books):
        raise ValueError("书名指令模式要求场景内每本书都有书名")

    def generate(held_out):
        rng = random.Random(args.seed + (1000 if held_out else 0))
        vocabulary = Vocabulary(args.vocabulary, rng, held_out)
        records = []

        def add(instruction, response, item, sample_type, context=None):
            if context is None:
                context = scene_context(objects, item["bookshelf"], item["shelf"])
            if sample_type in ("book_title", "ambiguous_title"):
                context["title_matches"] = [
                    {
                        "id": candidate["name"],
                        "title": candidate["title"],
                        "bookshelf": candidate["bookshelf"],
                        "shelf": candidate["shelf"],
                    }
                    for candidate in titled
                    if candidate["title"] == item["title"]
                ]
            records.append(
                {
                    "sample_id": f"{'heldout' if held_out else 'train'}_{len(records):06d}",
                    "sample_type": sample_type,
                    "lexical_split": "held_out" if held_out else "train",
                    "image": f"data/images/{item['bookshelf']}.png",
                    "instruction": instruction,
                    "prompt": build_prompt(context, instruction),
                    "response": response,
                    "target_id": item["name"],
                }
            )

        def spatial_instruction(item):
            row = books_in_row(objects, item["bookshelf"], item["shelf"])
            index = item["book_row_index"]
            reverse_index = len(row) - index + 1
            style = rng.choice(("left_forward", "right_forward", "left_reverse", "right_reverse", "leftmost", "rightmost"))
            if style == "leftmost" and index != 1:
                style = "left_forward"
            if style == "rightmost" and index != len(row):
                style = "right_forward"
            number = reverse_index if style in ("right_forward", "right_reverse") else index
            ordinal = vocabulary.pick("ordinal", style).format(n=chinese_number(number))
            bookshelf = vocabulary.pick("bookshelf", item["bookshelf"])
            shelf = vocabulary.pick("shelf", item["shelf"])
            noun = vocabulary.pick("book_noun")
            return vocabulary.request(f"{bookshelf}{shelf}{ordinal}{noun}")

        for item in books:
            for _ in range(1 if held_out else 6):
                title_mode = args.instruction_mode == "title"
                add(
                    vocabulary.request(f"《{item['title']}》") if title_mode else spatial_instruction(item),
                    response_text("approach", target_id=item["name"], requires_confirmation=True),
                    item,
                    "book_title" if title_mode else "spatial_ordinal",
                )
            if args.instruction_mode == "title":
                continue
            row = books_in_row(objects, item["bookshelf"], item["shelf"])
            bookshelf = vocabulary.pick("bookshelf", item["bookshelf"])
            shelf = vocabulary.pick("shelf", item["shelf"])
            attribute_style = rng.choice(("color", "color", "tallest", "shortest", "thickest", "thinnest", "size", "thick_color"))
            if attribute_style == "color":
                matches = [candidate for candidate in row if candidate["color"] == item["color"]]
                color = vocabulary.pick("color", item["color"])
                noun = vocabulary.pick("book_noun")
                if len(matches) == 1:
                    instruction = vocabulary.request(f"{bookshelf}{shelf}那本{color}的{noun}")
                    response = response_text("approach", target_id=item["name"], requires_confirmation=True)
                    sample_type = "color"
                else:
                    instruction = vocabulary.request(f"{bookshelf}{shelf}那本{color}的{noun}")
                    response = response_text(
                        "request_clarification",
                        candidate_ids=[candidate["name"] for candidate in matches],
                        reason=vocabulary.pick("clarification_reason"),
                    )
                    sample_type = "ambiguous_color"
            elif attribute_style in ("tallest", "shortest", "thickest", "thinnest"):
                key = "width" if attribute_style in ("thickest", "thinnest") else "height"
                reverse = attribute_style in ("tallest", "thickest")
                expected = (max if reverse else min)(candidate[key] for candidate in row)
                matches = [candidate for candidate in row if candidate[key] == expected]
                if item not in matches:
                    continue
                size = vocabulary.pick("size", attribute_style)
                noun = vocabulary.pick("book_noun")
                instruction = vocabulary.request(f"{bookshelf}{shelf}{size}的{noun}")
                if len(matches) == 1:
                    response = response_text("approach", target_id=item["name"], requires_confirmation=True)
                    sample_type = "size_superlative"
                else:
                    response = response_text(
                        "request_clarification",
                        candidate_ids=[candidate["name"] for candidate in matches],
                        reason=vocabulary.pick("clarification_reason"),
                    )
                    sample_type = "ambiguous_size"
            elif attribute_style == "size":
                size = vocabulary.pick("size", item["size_class"])
                noun = vocabulary.pick("book_noun")
                matches = [candidate for candidate in row if candidate["size_class"] == item["size_class"]]
                instruction = vocabulary.request(f"{bookshelf}{shelf}那本{size}{noun}")
                if len(matches) == 1:
                    response = response_text("approach", target_id=item["name"], requires_confirmation=True)
                    sample_type = "size_class"
                else:
                    response = response_text(
                        "request_clarification",
                        candidate_ids=[candidate["name"] for candidate in matches],
                        reason=vocabulary.pick("clarification_reason"),
                    )
                    sample_type = "ambiguous_size"
            else:
                thick_candidates = sorted(row, key=lambda candidate: candidate["width"], reverse=True)[: max(1, len(row) // 3)]
                if item not in thick_candidates:
                    continue
                color = vocabulary.pick("color", item["color"])
                thick = vocabulary.pick("size", "thick")
                instruction = vocabulary.request(f"{bookshelf}{shelf}那本{color}的{thick}书")
                matches = [candidate for candidate in thick_candidates if candidate["color"] == item["color"]]
                if len(matches) == 1:
                    response = response_text("approach", target_id=item["name"], requires_confirmation=True)
                    sample_type = "color_thickness"
                else:
                    response = response_text(
                        "request_clarification",
                        candidate_ids=[candidate["name"] for candidate in matches],
                        reason=vocabulary.pick("clarification_reason"),
                    )
                    sample_type = "ambiguous_color"
            add(instruction, response, item, sample_type)

        for item in titled:
            matches = [candidate for candidate in titled if candidate["title"] == item["title"]]
            instruction = vocabulary.request(f"《{item['title']}》")
            if len(matches) == 1:
                response = response_text("approach", target_id=item["name"], requires_confirmation=True)
                sample_type = "book_title"
            else:
                response = response_text(
                    "request_clarification",
                    candidate_ids=[candidate["name"] for candidate in matches],
                    reason=vocabulary.pick("clarification_reason"),
                )
                sample_type = "ambiguous_title"
            add(instruction, response, item, sample_type)

        for index, item in enumerate(books):
            context = scene_context(
                objects,
                item["bookshelf"],
                item["shelf"],
                current_target=item["name"],
                awaiting_confirmation=True,
            )
            if index % (3 if held_out else 2) == 0:
                add(
                    vocabulary.pick("confirm"),
                    response_text("confirm_grasp", target_id=item["name"]),
                    item,
                    "confirmation",
                    context,
                )
            if index % (4 if held_out else 3) == 0 and item["book_row_count"] > 1:
                row = books_in_row(objects, item["bookshelf"], item["shelf"])
                position = item["book_row_index"]
                directions = []
                if position > 1:
                    directions.append(("adjust_left", -1))
                if position < len(row):
                    directions.append(("adjust_right", 1))
                direction, delta = rng.choice(directions)
                target = row[position - 1 + delta]
                add(
                    vocabulary.pick(direction),
                    response_text(
                        "adjust_target",
                        target_id=target["name"],
                        requires_confirmation=True,
                        adjustment=f"{direction}_{abs(delta)}",
                    ),
                    item,
                    "adjust_book",
                    context,
                )
            if index % (7 if held_out else 5) == 0:
                shelf_index = SHELF_ORDER.index(item["shelf"])
                directions = []
                if (shelf_index < len(SHELF_ORDER) - 1
                        and books_in_row(objects, item["bookshelf"], SHELF_ORDER[shelf_index+1])):
                    directions.append(("adjust_up", 1))
                if shelf_index > 0 and books_in_row(objects, item["bookshelf"], SHELF_ORDER[shelf_index-1]):
                    directions.append(("adjust_down", -1))
                if not directions:
                    continue
                direction, delta = rng.choice(directions)
                target_shelf = SHELF_ORDER[shelf_index + delta]
                target_row = books_in_row(objects, item["bookshelf"], target_shelf)
                target = target_row[min(item["book_row_index"], len(target_row)) - 1]
                context = scene_context(
                    objects,
                    item["bookshelf"],
                    item["shelf"],
                    current_target=item["name"],
                    awaiting_confirmation=True,
                    include_neighbors=True,
                )
                add(
                    vocabulary.pick(direction),
                    response_text(
                        "adjust_target",
                        target_id=target["name"],
                        requires_confirmation=True,
                        adjustment=direction,
                    ),
                    item,
                    "adjust_shelf",
                    context,
                )
            if index % (9 if held_out else 7) == 0:
                add(vocabulary.pick("reset"), response_text("reset"), item, "reset", context)
        return records

    train = generate(False)
    validation = generate(True)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)
    summary = {
        "seed": args.seed,
        "instruction_mode": args.instruction_mode,
        "source_manifest": str(args.manifest),
        "sampleable_book_count": len(books),
        "temporary_decorations": [item["name"] for item in objects if item.get("temporary_decoration")],
        "train_count": len(train),
        "validation_count": len(validation),
        "train_types": dict(sorted(Counter(record["sample_type"] for record in train).items())),
        "validation_types": dict(sorted(Counter(record["sample_type"] for record in validation).items())),
        "validation_is_held_out_vocabulary": True,
        "coordinate_frame": "用户站在+X开口朝-X看；书排序号按面对该书架从左到右",
        "operations": ["approach", "confirm_grasp", "adjust_target", "reset", "request_clarification"],
        "low_level_grasp_demos_included": False,
    }
    (args.output / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
