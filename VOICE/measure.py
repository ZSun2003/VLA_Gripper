"""Local replay benchmark, one row per user-reviewed input. Never sends the recordings."""

import json
import os
from .personal import Personal, HOME, archive, HERE, atomic
from .speech import waveform, Mandarin, decode
from .audio_io import CAL, detect, BLOCK
import numpy as np

REAL = HERE / "reports" / "real"


def segment(x, pause, improved=False):
    cfg = json.loads(CAL.read_text())
    cfg["pause"] = pause
    blocks = np.pad(x, (0, 32000))[: (len(x) + 32000) // BLOCK * BLOCK].reshape(-1, BLOCK)
    a = detect((np.repeat(b[:, None], cfg["channels"], axis=1) for b in blocks), cfg)
    if not improved and a is not None and (np.abs(a) >= 0.999).mean() > 0.005:
        raise RuntimeError("声音削波，请稍远离麦克风")
    return a


def partition(person, rows):
    # Keep both demo utterances and all identical transcripts out of adaptation.
    from VLA.reader_language import norm

    wanted = {7, 13, 31, 70, 134, 209, 219, 85, 54, 203}
    groups = {
        norm(person.labels[r["file"]])
        for r in rows
        if r["file"] in person.labels and (r["index"] + 1 in wanted or (r["index"] + 1) % 6 == 0)
    }
    return {key for key, t in person.labels.items() if norm(t) in groups}


def evaluate(task):
    files, records = archive(HOME)
    person = Personal()
    legacy = task == "baseline"
    test = partition(person, records) if task == "trial" else set()
    if legacy:
        person.profile = json.loads((REAL / "prior_model.json").read_text())
        label = "before"
    else:
        label = task
        person.train(exclude=test, save=False)
        print("trained", person.describe(), len(test))
        atomic(REAL / (task + "_model.json"), person.profile)
        if task == "trial":
            atomic(REAL / "excluded.json", sorted(test))
    model = Mandarin()
    with (REAL / (label + ".jsonl")).open("w") as f:
        for e in sorted(records, key=lambda e: e["index"]):
            key = e["file"]
            if key not in person.labels:
                continue
            row = dict(index=e["index"], file=key, heldout=key in test)
            try:
                x = waveform(files[key])
                wave = segment(x, person.profile["tail"], not legacy)
                if wave is None:
                    raise RuntimeError("未检测到声音")
                res = person.apply(wave, decode(model, wave), None if legacy else model)
                row.update(res)
            except RuntimeError as exc:
                row.update(error=str(exc), text="", command="", affirmed=False)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            if row.get("retry") or row.get("error") or e["index"] + 1 in (7, 70, 209):
                print(row)
            if (e["index"] + 1) % 40 == 0:
                print(e["index"] + 1, flush=True)


def summary():
    from VLA.reader_language import norm
    from .curriculum import as_spoken, inventory
    from .dialogue import APPROVALS

    labels = Personal().labels

    def rows(key):
        return [json.loads(s) for s in (REAL / (key + ".jsonl")).read_text().splitlines()]

    def score(sample):
        def exact(r):
            return norm(as_spoken(r["command"])) == norm(as_spoken(labels[r["file"]]))

        books = [r for r in sample if 117 <= r["index"] + 1 <= 219]
        approved = [r for r in sample if norm(labels[r["file"]]) in APPROVALS]
        return dict(
            n=len(sample),
            match=sum(map(exact, sample)),
            books=len(books),
            title_match=sum(map(exact, books)),
            blocked=sum("error" in r for r in sample),
            positives=len(approved),
            confirmed=sum(r["affirmed"] for r in approved),
            false_confirm=sum(r["affirmed"] for r in sample if r not in approved),
            differences=[r["index"] + 1 for r in sample if not exact(r)],
        )

    before, trial, final = map(rows, ("before", "trial", "final"))
    for part in [before, trial, final]:
        if {r["file"] for r in part} != set(labels):
            raise ValueError("核对名单已改变，请使用同一批录音复测。")
    results = dict(
        before=score(before), trial=score([r for r in trial if r["heldout"]]), final=score(final)
    )
    variants = rows("stress")
    for kind in ("name", "repeat"):
        group = [r for r in variants if r["kind"] == kind]
        results[kind] = dict(
            n=len(group),
            before=sum(r["before"]["exact"] for r in group),
            after=sum(r["after"]["exact"] for r in group),
            complete=sum(r["after"]["complete"] for r in group),
        )
    inference = rows("vla")
    controls = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 29, 31}
    sent = [
        r
        for r in final
        if 117 <= r["index"] + 1 <= 219 or r["index"] + 1 in controls or 69 <= r["index"] + 1 <= 91
    ]
    valid = total = 0
    for row, reply in zip(sent, inference[1:], strict=True):
        if row["command"] != reply["intent"]["original"]:
            raise ValueError("HPC 识别记录不匹配")
        j = row["index"] + 1
        if 117 <= j <= 219:
            total += 1
            valid += int(
                reply["target_id"] == inventory[j - 117]["id"]
                and reply["op"] == "approach"
                and reply["grounding"] == "vla_validated"
            )
    results["hpc"] = dict(model=inference[0]["model"], requests=len(sent), titles=total, validated=valid)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    atomic(REAL / "summary.json", results)


if __name__ == "__main__":
    import argparse

    os.umask(0o077)
    REAL.mkdir(exist_ok=True, parents=True, mode=0o700)
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("trial", "baseline", "final", "summary"))
    args = parser.parse_args()
    if args.task == "summary":
        summary()
    else:
        evaluate(args.task)
