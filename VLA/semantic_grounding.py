import json
import re
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from VLA.task_semantics import SHELF_ORDER, books_in_row, get_object, response_text


ROOT = Path(__file__).resolve().parent
NUMBER_TEXT = "零一二三四五六七八九"


def parse_number(text):
    if text.isdigit():
        return int(text)
    if "十" in text:
        tens, units = text.split("十", 1)
        return (NUMBER_TEXT.index(tens) if tens else 1) * 10 + (NUMBER_TEXT.index(units) if units else 0)
    return NUMBER_TEXT.index(text)


def normalized(text):
    return re.sub(r"[\s，。！？,.!?、]", "", text)


class SemanticGrounder:
    def __init__(self, objects, vocabulary_path=ROOT / "vocabulary.json"):
        self.objects = objects
        self.vocabulary = json.loads(Path(vocabulary_path).read_text(encoding="utf-8"))

    def aliases(self, key, subkey=None):
        data = self.vocabulary[key] if subkey is None else self.vocabulary[key][subkey]
        return list(dict.fromkeys(data["train"] + data["held_out"]))

    def exact_operation(self, instruction, key):
        text = normalized(instruction)
        return any(text == normalized(alias) for alias in self.aliases(key))

    def matching_alias(self, instruction, key, subkey):
        aliases = sorted(self.aliases(key, subkey), key=len, reverse=True)
        return next((alias for alias in aliases if alias in instruction), None)

    def clarify(self, candidate_ids, model_prediction):
        reason = "当前描述不唯一，请增加颜色、位置或书名信息"
        if model_prediction.get("op") == "request_clarification" and model_prediction.get("reason"):
            reason = model_prediction["reason"]
        return json.loads(response_text("request_clarification", candidate_ids=candidate_ids, reason=reason))

    @staticmethod
    def approach(target_id):
        return json.loads(response_text("approach", target_id=target_id, requires_confirmation=True))

    def unique_or_clarify(self, matches, model_prediction):
        if len(matches) == 1:
            return self.approach(matches[0]["name"])
        if not matches:
            raise ValueError("场景中没有符合描述的书")
        return self.clarify([item["name"] for item in matches], model_prediction)

    def title(self, instruction, model_prediction):
        bracketed = re.search(r"《([^》]+)》", instruction)
        titles = {item["title"] for item in self.objects if item.get("title")}
        title = bracketed.group(1) if bracketed else next(
            (candidate for candidate in sorted(titles, key=len, reverse=True) if candidate in instruction),
            None,
        )
        if title is None:
            return None
        matches = [item for item in self.objects if item.get("title") == title and item.get("graspable", True)]
        if not matches:
            raise ValueError(f"书名《{title}》不在可控抓取范围内")
        return self.unique_or_clarify(matches, model_prediction)

    def ordinal(self, instruction, row):
        number_pattern = rf"(?P<n>[0-9{NUMBER_TEXT}十]+)"
        matches = []
        for style in self.vocabulary["ordinal"]:
            for alias in self.aliases("ordinal", style):
                if "{n}" not in alias:
                    continue
                pattern = re.escape(alias).replace(re.escape("{n}"), number_pattern)
                match = re.search(pattern, instruction)
                if match:
                    matches.append((len(match.group(0)), style, parse_number(match.group("n"))))
        if not matches:
            for style in ("leftmost", "rightmost"):
                if any(alias in instruction for alias in self.aliases("ordinal", style)):
                    return 1 if style == "leftmost" else len(row)
            return None
        _, style, number = max(matches)
        if style in ("left_forward", "left_reverse"):
            index = number
        else:
            index = len(row) - number + 1
        if not 1 <= index <= len(row):
            raise ValueError(f"这一排只有 {len(row)} 本书，序号 {number} 超出范围")
        return index

    def adjust(self, instruction, current_target):
        current = get_object(self.objects, current_target)
        for operation in ("adjust_left", "adjust_right", "adjust_up", "adjust_down"):
            if not self.exact_operation(instruction, operation):
                continue
            if operation in ("adjust_left", "adjust_right"):
                row = books_in_row(self.objects, current["bookshelf"], current["shelf"])
                delta = -1 if operation == "adjust_left" else 1
                index = current["book_row_index"] - 1 + delta
                if not 0 <= index < len(row):
                    raise ValueError("当前目标的一侧没有相邻书")
                target = row[index]
                adjustment = f"{operation}_1"
            else:
                shelf_index = SHELF_ORDER.index(current["shelf"])
                shelf_index += 1 if operation == "adjust_up" else -1
                if not 0 <= shelf_index < len(SHELF_ORDER):
                    raise ValueError("当前隔间的该方向没有其他隔间")
                target_shelf = SHELF_ORDER[shelf_index]
                row = books_in_row(self.objects, current["bookshelf"], target_shelf)
                target = row[min(current["book_row_index"], len(row)) - 1]
                adjustment = operation
            return json.loads(response_text(
                "adjust_target",
                target_id=target["name"],
                requires_confirmation=True,
                adjustment=adjustment,
            ))
        return None

    def attributes(self, instruction, row, model_prediction):
        color = next(
            (
                key
                for key in self.vocabulary["color"]
                if self.matching_alias(instruction, "color", key)
            ),
            None,
        )
        superlative = next(
            (
                key
                for key in ("tallest", "shortest", "thickest", "thinnest")
                if self.matching_alias(instruction, "size", key)
            ),
            None,
        )
        if superlative:
            dimension = "width" if superlative in ("thickest", "thinnest") else "height"
            reverse = superlative in ("tallest", "thickest")
            expected = (max if reverse else min)(item[dimension] for item in row)
            matches = [item for item in row if item[dimension] == expected]
            if color:
                matches = [item for item in matches if item["color"] == color]
            return self.unique_or_clarify(matches, model_prediction)
        if color and self.matching_alias(instruction, "size", "thick"):
            thick = sorted(row, key=lambda item: item["width"], reverse=True)[: max(1, len(row) // 3)]
            matches = [item for item in thick if item["color"] == color]
            return self.unique_or_clarify(matches, model_prediction)
        if color:
            matches = [item for item in row if item["color"] == color]
            return self.unique_or_clarify(matches, model_prediction)
        size_class = next(
            (
                key
                for key in ("large", "small")
                if self.matching_alias(instruction, "size", key)
            ),
            None,
        )
        if size_class:
            matches = [item for item in row if item["size_class"] == size_class]
            return self.unique_or_clarify(matches, model_prediction)
        return None

    def resolve(self, instruction, bookshelf, shelf, current_target=None, model_prediction=None):
        model_prediction = model_prediction or {}
        if self.exact_operation(instruction, "reset"):
            return {"op": "reset"}, "vocabulary"
        if current_target:
            adjusted = self.adjust(instruction, current_target)
            if adjusted is not None:
                return adjusted, "dialogue"
            if self.exact_operation(instruction, "confirm"):
                return json.loads(response_text("confirm_grasp", target_id=current_target)), "dialogue"
        titled = self.title(instruction, model_prediction)
        if titled is not None:
            return titled, "title"
        row = books_in_row(self.objects, bookshelf, shelf)
        position = self.ordinal(instruction, row)
        if position is not None:
            return self.approach(row[position - 1]["name"]), "ordinal"
        attribute_instruction = instruction
        for key in ("bookshelf", "shelf"):
            for subkey in self.vocabulary[key]:
                for alias in self.aliases(key, subkey):
                    attribute_instruction = attribute_instruction.replace(alias, "")
        attributes = self.attributes(attribute_instruction, row, model_prediction)
        if attributes is not None:
            return attributes, "attributes"
        return model_prediction, "model"
