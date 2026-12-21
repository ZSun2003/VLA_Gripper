"""Evaluate actual OpenVLA generations against independent labels and log guard corrections."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from IK_controller.book_sampling import BookSampling
from VLA.reader_inputs import ROOT, V3, V4, V5, Shelf, digest, manifest_default, read
from VLA.reader_language import Reader
from VLA.reader_model import ReaderModel
from VLA.reader_slots import V6


def equals(action, expected):
    return all(action.get(k) == expected.get(k) for k in ("op", "target_id"))


class AnnotatedRow:
    """The original ID baselines get a row as input, even on early confirmations."""
    def __init__(self, model, shelf, case, legacy):
        self.model = model
        self.prompt, self.view = shelf.inputs(
            case["instruction"], tuple(case["row"]), case["current"], legacy=legacy)
        if not legacy:
            assert self.prompt == case["prompt"]

    def predict(self, *args):
        return self.model.predict(self.prompt, self.view)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def evaluate(model, shelf, cases, output, version, slot_cases=None):
    counts = defaultdict(Counter)
    timings = []
    output.mkdir(parents=True, exist_ok=False)
    legacy = version in ("v3", "v4")
    slots = version == "v6"
    assert slots == (model.action_format == "slots")
    if slot_cases:
        assert len(slot_cases) == len(cases)
    with (output / "predictions.jsonl").open("w") as fp:
        for index, r in enumerate(cases):
            runtime = model if slots else AnnotatedRow(model, shelf, r, legacy)
            final = Reader(shelf, runtime).handle(r["instruction"], r["current"])
            observed = final["model"]
            action = final["proposal"]
            expected = json.loads(r["response"])
            scores = dict(operation=action.get("op") == expected["op"],
                          raw_match=equals(action, expected), exact=action == expected,
                          with_reference=equals(final["bound_proposal"], expected),
                          guarded_match=equals(final, expected))
            if slots and slot_cases:
                labelled = slot_cases[index]
                assert (r["instruction"], r["current"]) == (labelled["instruction"], labelled["current"])
                scores["slots_exact"] = observed["prediction"] == json.loads(labelled["response"])
            result = dict(sample=r["sample_id"], kind=r["sample_type"], expected=expected,
                          instruction=r["instruction"], at_aim=r["current"], raw=observed["raw"],
                          view=Path(observed["image"]).name, time_s=observed["seconds"], proposal=action,
                          bound_proposal=final["bound_proposal"],
                          guarded={k: final[k] for k in ("op", "target_id")}, grounding=final["grounding"],
                          **scores)
            for k in (r["sample_type"], "all"):
                counts[k].update({"count": 1, **{m: int(v) for m, v in scores.items()}})
            timings.append(result["time_s"])
            print(json.dumps(result, ensure_ascii=False), file=fp, flush=True)
            if (index+1) % 20 == 0:
                print(index+1, counts["all"], flush=True)
    return dict(adapter=model.adapter.name, sha256=model.sha256, legacy=legacy,
                input_mode="online_slots" if slots else "annotated_row_id",
                median_latency_s=statistics.median(timings), metrics=counts)


def main():
    parser = argparse.ArgumentParser()
    choices = {"v3": ROOT/"finetuned"/V3, "v4": ROOT/"finetuned"/V4,
               "v4compact": ROOT/"finetuned"/V4, "v5": ROOT/V5, "v6": ROOT/V6}
    parser.add_argument("--version", choices=choices, required=True)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = manifest_default()
    scene = read(manifest)
    dataset = ROOT / "reader_data"
    metadata = read(dataset / "split.json")
    assert metadata["scene"] == digest(manifest)
    assert metadata["paused"] == BookSampling(scene).snapshot()["temporary_decorations"]
    shelf = Shelf(scene, metadata["paused"])
    path = dataset / (args.split+".jsonl")
    assert metadata[args.split]["sha256"] == digest(path)
    labels = None
    if args.version == "v6":
        label_path = ROOT/"reader_slot_data"/path.name
        assert read(label_path.parent/"split.json")[args.split]["sha256"] == digest(label_path)
        labels = records(label_path)
    model = ReaderModel(manifest, args.adapter or choices[args.version])
    report = evaluate(model, shelf, records(path), args.output, args.version, labels)
    report.update(split=args.split, samples_sha256=digest(path))
    (args.output/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(report["metrics"]["all"])


if __name__ == "__main__":
    main()
