"""Replay archived OpenVLA output without another generation, retaining raw metrics."""
import argparse
import json
from collections import Counter
from pathlib import Path

from VLA.reader_inputs import ROOT, Shelf, manifest_default, read
from VLA.reader_language import Reader
from VLA.reader_slots import slot_prompt


class Replay:
    action_format = "slots"

    def predict(self, prompt, view, live_image):
        assert prompt == slot_prompt(self.text, bool(self.current))
        if live_image:
            assert Path(live_image).name == self.image
        else:
            assert view == self.image
        try:
            answer = json.loads(self.raw)
        except ValueError:
            answer = None
        return dict(prediction=answer if isinstance(answer, dict) else {}, raw=self.raw)


def replay(path):
    """Check exact action parity at each recorded turn, including changes of target."""
    model = Replay()
    shelf = Shelf(read(manifest_default()), read(ROOT/"reader_slot_data/split.json")["paused"])
    reader = Reader(shelf, model)
    dialogue = path.name == "dialogue.jsonl"
    counts = Counter()
    audit = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if dialogue:
            if r["event"] == "at_aim":
                reader.rejected = False
            if r["event"] != "utterance":
                continue
            model.text = r["text"]
            model.image = Path(r["model"]["image"]).name
            model.raw = r["model"]["raw"]
            old = {key: r[key] for key in ("op", "target_id")}
            live = model.image if r["model"]["live"] else None
            expected = old
        else:
            reader = Reader(shelf, model)
            model.text, model.image, model.raw = r["instruction"], r["view"], r["raw"]
            old = r["guarded"]
            expected = r["expected"]
            live = None
        model.current = r["at_aim"]
        result = reader.handle(model.text, model.current, live)
        assert result["proposal"] == r["proposal"], (path, r)
        assert all(result[k] == old[k] for k in ("op", "target_id")), (path, r)
        matches = {field: all(obj.get(k) == expected.get(k) for k in ("op", "target_id"))
                   for field, obj in [("generated", result["proposal"]),
                                      ("with_reference", result["bound_proposal"]), ("guarded", result)]}
        audit.append(dict(text=model.text, current=model.current, original=old, binding=result["bound_proposal"],
                          source=result["grounding"], **matches))
        counts.update({"count": 1, **{k: int(v) for k,v in matches.items()}})
    assert counts["count"]
    return dict(source=path.parent.name, comparison="recorded_action" if dialogue else "label",
                metrics=counts, cases=audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--dialogues", action="store_true")
    args = parser.parse_args()
    files = [args.runs/d/"predictions.jsonl" for d in ("eval_v6", "eval_challenge")]
    if args.dialogues:
        sessions = sorted((args.runs/"e2e6").glob("*/dialogue.jsonl"))
        assert len(sessions) == 4
        files.extend(sessions)
    reports = [replay(path) for path in files]
    for result in reports:
        print(result["source"], result["metrics"])
    (args.runs/"replay.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))
