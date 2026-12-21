"""Shared scene representation for language training and online VLA inference."""
from pathlib import Path
import hashlib
import json

from VLA.task_semantics import build_prompt, scene_context, COLOR_ALIASES, SHELF_ORDER

ROOT = Path(__file__).resolve().parent
RACKS = {"west": "正面", "north": "右侧", "south": "左侧"}
LEVELS = dict(zip(SHELF_ORDER, ("下层", "中层", "上层")))
V4 = "openvla-7b-book-dialogue-lora-v4-scene848"
V3 = "openvla-7b-book-dialogue-lora-v3-resume"
V5 = "reader_v5"
VIEWS = {"bookshelf_west": "top_east", "bookshelf_south": "top_north", "bookshelf_north": "top_south"}


def manifest_default():
    for batch in ("titles_seed42_v1", "frozen_seed42_v1", "approach_fk_fix_regression_v1"):
        path = ROOT.parent / f"IK_controller/data/scene_batches/{batch}/scenes/seed_42/bookshelf_scene.json"
        if path.is_file():
            return path
    generated = ROOT.parent / "Gripper_models/Environment_models/bookshelf_scene.json"
    if generated.is_file():
        return generated
    raise FileNotFoundError("找不到书架场景，请先生成场景或指定 --manifest")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_views(manifest, folder):
    index = read(folder / "source.json")
    if index["manifest_sha256"] != digest(manifest):
        raise ValueError("相机图与当前书架清单不匹配，请重新预扫")
    for rig in VIEWS.values():
        name = rig + "_rgb.png"
        if digest(folder / name) != index["images"][name]:
            raise ValueError(f"相机图校验失败 {name}")


def describe(item):
    return (RACKS[item["bookshelf"].split("_")[-1]] + "书架" + LEVELS[item["shelf"]]
            + f"左起第{item['row_index']}本《{item['title']}》")


class Shelf:
    """Always count actual spines, including books currently excluded from sampling."""
    def __init__(self, manifest, paused=()):
        self.books = {o["name"]: o for o in manifest["objects"] if o["kind"] == "book"}
        self.paused = set(paused) | {k for k, b in self.books.items() if not b.get("graspable", True)}
        self.rows = {}
        for b in self.books.values():
            self.rows.setdefault((b["bookshelf"], b["shelf"]), []).append(b)
        for row in self.rows.values():
            row.sort(key=lambda b: b["row_index"])
        self.titles = sorted({b["title"] for b in self.books.values() if b.get("title")}, key=len, reverse=True)

    def row(self, name):
        b = self.books[name]
        return self.rows[b["bookshelf"], b["shelf"]]

    def neighbor(self, name, step):
        row = self.row(name)
        j = row.index(self.books[name]) + step
        return row[j]["name"] if 0 <= j < len(row) else None

    def inputs(self, text, row_key, current=None, legacy=False):
        # Only the row is retrieved. No answer ID or matching index is provided.
        rack, level = row_key
        if legacy:
            ctx = scene_context([dict(b, graspable=True) for b in self.books.values()], rack, level,
                                current_target=current, awaiting_confirmation=bool(current))
        else:
            row = self.rows[row_key]
            ctx = dict(bookshelf=rack, shelf=level,
                       columns="id/左起/右起/颜色/书名/可取",
                       books=[[b["name"], i+1, len(row)-i, COLOR_ALIASES[b["color"]],
                               b["title"], int(b["name"] not in self.paused)] for i,b in enumerate(row)],
                       current_target=current, awaiting_confirmation=bool(current))
            if current:
                ctx["left"] = self.neighbor(current, -1)
                ctx["right"] = self.neighbor(current, 1)
        return build_prompt(ctx, text), VIEWS[rack] + "_rgb.png"
