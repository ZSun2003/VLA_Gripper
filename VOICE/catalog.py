"""Export only currently enabled books that have a verified path, in physical order."""

import csv
import json
from .tracks import verified_index, HERE, scene_files
from VLA.reader_inputs import read, Shelf, LEVELS, RACKS
from IK_controller.book_sampling import BookSampling


def catalog():
    scene = read(scene_files()[0])
    sh = Shelf(scene)
    state = BookSampling(scene).snapshot()
    latest = read(HERE / "reports/hpc_inventory.json")
    ids = set(state["sampleable_targets"]) & verified_index()["tracks"].keys()
    if (
        state["layout_sha256"] != latest["layout"]
        or {k: sh.books[k]["title"] for k in ids} != latest["eligible"]
    ):
        raise RuntimeError("本机与 HPC 书目不同，请先核对采样名单")
    rows = []
    for rack in ("south", "west", "north"):
        for level, label in reversed(LEVELS.items()):
            for b in sh.rows["bookshelf_" + rack, level]:
                if b["name"] in ids:
                    rows.append(
                        dict(
                            id=b["name"],
                            title=b["title"],
                            rack=RACKS[rack],
                            level=label,
                            position=b["row_index"],
                        )
                    )
    if len(rows) != len(ids) or len({r["title"] for r in rows}) != len(rows):
        raise ValueError("书目有缺漏或重名")
    return rows


def export():
    rows = catalog()
    (HERE / "book_positions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    with (HERE / "可取书目.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["书名", "书架", "层位", "从左数第几本", "仿真编号"])
        for r in rows:
            w.writerow([r[k] for k in ("title", "rack", "level", "position", "id")])
    doc = [
        f"# 可取书目 · {len(rows)} 本",
        "",
        "按面对每座书架时从左到右排列，已剔除装饰书。左起位置按实际书脊计数。",
    ]
    for rack in ("左侧", "正面", "右侧"):
        group = [r for r in rows if r["rack"] == rack]
        doc += [
            "",
            f"## {rack}书架 · {len(group)} 本",
            "",
            "| 左起 | 上层 | 中层 | 下层 |",
            "|---:|---|---|---|",
        ]
        for i in range(1, max(r["position"] for r in group) + 1):
            doc += [
                "| "
                + str(i)
                + " | "
                + " | ".join(
                    next((r["title"] for r in group if r["position"] == i and r["level"] == level), "")
                    for level in ("上层", "中层", "下层")
                )
                + " |"
            ]
    (HERE / "可取书目.md").write_text("\n".join(doc) + "\n")
    print(len(rows))


if __name__ == "__main__":
    export()
