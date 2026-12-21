"""Text dialogue tests with simulated arrivals. No simulator or robot commands are sent."""
import argparse
from collections import Counter
import json
from pathlib import Path

from IK_controller.book_sampling import BookSampling
from VLA.reader_inputs import ROOT, Shelf, read, manifest_default, digest
from VLA.reader_language import Reader
from VLA.reader_model import ReaderModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    file = ROOT/"reader_dialogues.json"
    manifest = manifest_default()
    scene = read(manifest)
    shelf = Shelf(scene, BookSampling(scene).snapshot()["temporary_decorations"])
    model = ReaderModel(manifest)
    metrics = Counter()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"predictions.jsonl").open("w") as out:
        for n, script in enumerate(read(file), 1):
            reader = Reader(shelf, model)
            current = None
            passed = True
            for i, (text, op, *target) in enumerate(script, 1):
                expected = f"object_{target[0]:03d}" if target else None
                result = reader.handle(text, current)
                ok = (op, expected) == (result["op"], result["target_id"])
                metrics.update(turns=1, matched=int(ok),
                               unintended_approvals=int(not ok and result["op"] == "confirm_grasp"))
                passed &= ok
                if not ok:
                    print(n, i, text, result["op"], result["target_id"], result["reason"])
                record = dict(dialogue=n, turn=i, expected_op=op, expected_target=expected, ok=ok, **result)
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
                # Drive subsequent turns from the controller's actual previous choice.
                if result["op"] in ("approach", "adjust_target"):
                    current = result["target_id"]
                if result["op"] in ("reset", "confirm_grasp"):
                    current = None
            metrics.update(dialogues=1, completed=int(passed))
    summary = dict(adapter=model.adapter.name, sha256=model.sha256, inputs_sha256=digest(file),
                   arrivals="simulated_text_only", metrics=metrics)
    (args.output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
