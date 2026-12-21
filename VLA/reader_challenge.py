"""A second, fixed, independently labelled set of Chinese user requests on seed 42."""
import argparse
import json
from pathlib import Path
from random import Random

from IK_controller.book_sampling import BookSampling
from VLA.reader_eval import evaluate, records
from VLA.reader_inputs import ROOT, Shelf, manifest_default, read, digest, COLOR_ALIASES
from VLA.reader_model import ReaderModel
from VLA.reader_slots import V6


def challenge(shelf):
    rng = Random(73241)
    cases = []

    def add(kind, text, op="request_clarification", target=None, current=None, step=None):
        action = dict(op=op)
        if target:
            action.update(target_id=target)
        if op in ("approach", "adjust_target"):
            action["requires_confirmation"] = True
        if step:
            action["adjustment"] = "adjust_left_1" if step < 0 else "adjust_right_1"
        cases.append(dict(sample_type=kind, instruction=text, current=current,
                          response=json.dumps(action, ensure_ascii=False, separators=(",", ":"))))

    for b in shelf.books.values():
        label = rng.choice(["我今天想看《{}》，给我拿过来吧", "请替我从架上取出{}",
                            "能不能递一下那本{}呀", "麻烦找来《{}》给我读", "我想要{}这本书"])
        text = label.format(b["title"])
        if b["name"] in shelf.paused:
            add("paused", text)
        else:
            add("title", text, "approach", b["name"])
    for (rack, level), row in shelf.rows.items():
        place = {"bookshelf_west": "正前方书柜", "bookshelf_south": "左手边书架",
                 "bookshelf_north": "右手边书柜"}[rack]
        layer = {"space_350_upper": "顶层", "space_350_lower": "底层", "space_350_middle": "中间层"}[level]
        for side, books in [("左", row), ("右", row[::-1])]:
            available = [b for b in books if b["name"] not in shelf.paused]
            b = rng.choice(available)
            rank = books.index(b) + 1
            add("position", f"帮我把{place}{layer}从{side}往{'右' if side=='左' else '左'}第{rank}本带过来",
                "approach", b["name"])
            b = rng.choice(available)
            color = b["color"]
            first = next(item for item in books if item["color"] == color)
            text = f"我说的是{place}{layer}最靠{side}的那本{COLOR_ALIASES[color]}书"
            if first["name"] in shelf.paused:
                add("paused_color", text)
            else:
                add("color", text, "approach", first["name"])
        j = rng.choice([i for i in range(1, len(row)-1) if all(
            x["name"] not in shelf.paused for x in row[i-1:i+2])])
        current = row[j]["name"]
        for step, side in [(-1, "左"), (1, "右")]:
            add("move", f"稍微向{side}挪动一下吧", "adjust_target", row[j+step]["name"], current, step)
        add("approval", rng.choice(["动手吧", "就按这个目标", "好，就这本", "请抓取当前目标"]),
            "confirm_grasp", current, current)
        add("hold", rng.choice(["还没确认呢", "我没说确认", "先别动手", "暂停一会儿", "不是这一本"]),
            current=current)
        add("cancel", rng.choice(["放弃当前目标", "终止这次选择", "刚才说错了重新来"]),
            "reset", current=current)
    for text in ("确认？", "就这个吗", "别抓，等我说确认", "不要往左移", "确认一下是不是它", "向右移然后确认",
                 "先不要确认，等我口令", "我还在想", "不是这个目标", "还没说可以拿了"):
        add("hard_negative", text, current="object_080")
    for text in ("这本是正确的", "执行抓取", "往左边移一下", "稍微向右移动一点吧", "帮忙取一下《不存在的书名》",
                 "把那个书架最上层、倒数第二最左边的那本书帮我拿下来", "帮我拿一下书柜最下层右边的那本蓝色的书"):
        add("underspecified", text)
    rng.shuffle(cases)
    return [dict(x, sample_id=f"challenge_{i:04d}") for i,x in enumerate(cases)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = manifest_default()
    scene = read(path)
    shelf = Shelf(scene, BookSampling(scene).snapshot()["temporary_decorations"])
    cases = challenge(shelf)
    seen = {r["instruction"] for split in ("train", "dev", "test")
            for r in records(ROOT / f"reader_data/{split}.jsonl")}
    assert not seen.intersection(x["instruction"] for x in cases)
    model = ReaderModel(path, ROOT / V6)
    report = evaluate(model, shelf, cases, args.output, "v6")
    dataset = args.output/"cases.jsonl"
    dataset.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in cases))
    report.update(split="challenge", samples_sha256=digest(dataset))
    (args.output/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(report["metrics"]["all"])


if __name__ == "__main__":
    main()
