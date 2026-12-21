"""Reproducible AI speech → local ASR → SSH → OpenVLA → Isaac Sim test."""

import argparse
import base64
import json
import time
from .audio_io import HERE, CAL, BLOCK, detect
from .speech import Mandarin, waveform, decode
from .link import Remote
from .topics import TOPICS
import numpy as np


def clips():
    recognizer = Mandarin()
    cfg = json.loads(CAL.read_text())
    out = {}
    expected = json.loads((HERE / "samples/expected.json").read_text())
    for k, sentence in expected.items():
        audio = waveform(HERE / "samples" / (k + ".wav"))
        x = np.pad(audio, (4800, 18500))
        x = x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK)
        mic = np.zeros((len(x), BLOCK, cfg["channels"]), np.float32)
        mic[:, :, cfg["channel"]] = x
        heard = detect(iter(mic), cfg)
        info = (
            decode(recognizer, heard)
            if heard is not None
            else {"text": "", "command": "", "affirmed": False}
        )
        out[k] = dict(expected=sentence, **info)
        if info["command"] != sentence or k in ("no", "yes", "this", "approve"):
            print(k, info["text"], info["command"], info["affirmed"], flush=True)
    (HERE / "reports/ai_decode.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(
        "ASR",
        len(out),
        sum(r["text"] == r["expected"] for r in out.values()),
        sum(r["command"] == r["expected"] for r in out.values()),
        flush=True,
    )
    return out


# Only the local recognition output is sent. Ground truth is reserved for assertions.
SCENARIOS = {
    "poly": [
        ("bank", "ignore", None),
        ("chuan", "approach", 71),
        ("decline", "request_clarification", None),
        ("approve", "confirm_grasp", 71),
        ("bio_title", "approach", 83),
        ("this", "confirm_grasp", 83),
        ("volume", "approach", 60),
        ("yes", "confirm_grasp", 60),
    ],
    "casual": [
        ("filler", "ignore", None),
        ("laugh", "ignore", None),
        ("meal", "ignore", None),
        ("weather", "ignore", None),
        ("praise", "ignore", None),
        ("casual", "approach", 83),
        ("unsafe", "ignore", None),
        ("chat_title", "ignore", None),
        ("approve", "confirm_grasp", 83),
    ],
    "genre": [
        ("bio", "approach", "人物传记"),
        ("another", "approach", "人物传记"),
        ("this", "confirm_grasp", "人物传记"),
        ("mystery", "approach", "推理悬疑"),
        ("yes", "confirm_grasp", "推理悬疑"),
    ],
    "unclear": [
        ("double", "request_clarification", None),
        ("nobook", "request_clarification", None),
        ("chat_approval", "ignore", None),
        ("other", "ignore", None),
    ],
    "title": [("war", "approach", 80), ("this", "confirm_grasp", 80)],
    "right": [
        ("right_top", "approach", 71),
        ("right", "adjust_target", 72),
        ("yes", "confirm_grasp", 72),
    ],
    "left": [
        ("blue_info", "request_clarification", None),
        ("south", "request_clarification", None),
        ("farthest", "approach", 83),
        ("left", "adjust_target", 82),
        ("approve", "confirm_grasp", 82),
    ],
    "reject": [
        ("yes", "request_clarification", None),
        ("dictionary", "approach", 30),
        ("no", "request_clarification", None),
        ("decline", "request_clarification", None),
        ("stop", "reset", None),
    ],
}


def run(args):
    report = HERE / "reports" / args.label
    report.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    link = Remote(args.speed, args.fps)
    try:
        inputs = clips()
        with (report / "events.jsonl").open("w") as log:
            tests = [(case, *turn) for case in args.cases for turn in SCENARIOS[case]]
            last = None
            index = 0
            delivered = []
            holds = []
            frames = 0
            current = None
            previous = None
            decision = None
            for msg in link.messages():
                event = msg["event"]
                if event == "frame":
                    frames += 1
                    last = msg.pop("jpeg")
                    if frames % 35 == 0:
                        print("frames", frames, msg["stage"], msg["at"], flush=True)
                    continue

                def record(obj):
                    print(
                        json.dumps(
                            dict(clock_s=round(time.monotonic() - start, 3), **obj), ensure_ascii=False
                        ),
                        file=log,
                        flush=True,
                    )

                record({k: v for k, v in msg.items() if k != "ticket"})
                if event == "ready":
                    if current:
                        case, key, op, n = current
                        assert decision is not None, "Missing VLA decision"
                        if op in ("approach", "adjust_target"):
                            assert (
                                msg["state"] == "held"
                                and msg["book"] == decision["book"]
                                and msg.get("pointer")
                            ), msg
                            holds.append(int(msg["book"][-3:]))
                        if op in ("ignore", "request_clarification"):
                            assert (
                                msg["state"] == previous["state"]
                                and msg["number"] == previous["number"]
                                and msg["book"] == previous["book"]
                            ), msg
                        if op == "confirm_grasp":
                            assert msg["state"] == "done", msg
                        if op == "reset":
                            assert msg["state"] == "ready", msg
                        (report / f"{index:02d}_{case}_{key}.jpg").write_bytes(base64.b64decode(last))
                    if index == len(tests):
                        break
                    decision = None
                    current = tests[index]
                    index += 1
                    case, key, op, n = current
                    sample = inputs[key]
                    text = sample["command"]
                    if msg["state"] == "held":
                        time.sleep(1.1)
                    print("TURN", case, key, text, msg["state"], flush=True)
                    record(dict(event="asr", case=case, clip=key, **sample))
                    link.send(ticket=msg["ticket"], text=text, affirmed=sample["affirmed"])
                    previous = msg
                elif event == "decision":
                    print("VLA", msg["op"], msg.get("book"), msg.get("reason"), flush=True)
                    case, key, op, n = current
                    decision = msg
                    assert msg["op"] == op, msg
                    if isinstance(n, str):
                        assert msg["book"][-3:] in TOPICS[n][0].split(), msg
                        if op == "approach":
                            assert msg["intent"]["category"] == n and msg["book"] != previous["book"]
                    else:
                        assert msg["book"] == (f"object_{n:03d}" if n else None), msg
                    assert msg["model"] == "reader_v6"
                    if op == "confirm_grasp":
                        assert msg["live"] and previous["book"] == msg["book"]
                elif event == "motion":
                    assert current[2] not in ("ignore", "request_clarification"), msg
                    assert msg["end"] <= msg["stop"] or (
                        msg["approved"] == msg["book"] and msg["mode"] == "present"
                    )
                elif event == "delivered":
                    delivered.append(msg)
                    assert msg["planner_calls"] == 0 and msg["pose_max_diff"] < 1.0e-5
                elif event in ("loaded", "startup"):
                    print(msg, flush=True)
            assert index == len(tests) and len(delivered) == sum(t[2] == "confirm_grasp" for t in tests)
            result = dict(
                speed=args.speed,
                frames=frames,
                turns=index,
                holds=holds,
                delivered=delivered,
                seconds=round(time.monotonic() - start, 2),
                cases=args.cases,
            )
            (report / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            print("PASS", result, flush=True)
    finally:
        link.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=float, default=4)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--cases", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--label", default="e2e")
    run(p.parse_args())
