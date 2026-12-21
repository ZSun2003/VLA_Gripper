"""Evaluate text → intent → OpenVLA → inventory validation, without running the simulator."""

import json
import random
from pathlib import Path
from .dialogue import Dialogue
from .topics import TOPICS
from .intent import Intent, CHECKS
from VLA.reader_inputs import Shelf, read, manifest_default
from VLA.reader_model import ReaderModel
from IK_controller.book_sampling import BookSampling

HERE = Path(__file__).resolve().parent


def run():
    scene = read(manifest_default())
    pool = BookSampling(scene)
    shelf = Shelf(scene, pool.snapshot()["temporary_decorations"])
    model = ReaderModel(manifest_default())
    intent = Intent(model)
    rng = random.Random(492)
    result = []
    targets = [83, 80, 71, 46, 15, 30, 10]
    for label, lines in CHECKS.items():
        for i, text in enumerate(lines):
            reply = Dialogue(shelf, model, intent, rng).handle(dict(text=text))
            op = reply["op"]
            obj = reply["target_id"]
            number = int(obj[-3:]) if obj else None
            if label == "闲聊":
                ok = op == "ignore"
            elif label == "指定目标":
                expected = targets[i]
                if "正面书架" in text:
                    # "第一本" without a side needs disambiguation.
                    ok = op == "request_clarification" and not obj
                else:
                    ok = op == "approach" and number == expected
            else:
                ok = (
                    op == "approach"
                    and reply["intent"]["category"] == label
                    and (not TOPICS[label][0] or obj[-3:] in TOPICS[label][0].split())
                )
            record = dict(
                text=text,
                expected=label,
                op=op,
                book=obj,
                reason=reply["reason"],
                model=reply["model"]["raw"],
                grounding=reply["grounding"],
                intent=reply["intent"],
                ok=ok,
            )
            result.append(record)
            if not ok:
                print("MISS", text, op, obj, reply["reason"], flush=True)
    report = dict(
        count=len(result),
        passed=sum(r["ok"] for r in result),
        incorrect_chat_motion=sum(r["expected"] == "闲聊" and r["book"] is not None for r in result),
    )
    print(report, flush=True)
    (HERE / "language_report.json").write_text(
        json.dumps(dict(**report, rows=result), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    run()
