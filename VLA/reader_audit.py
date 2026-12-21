"""Audit end-to-end evidence, including live photographs, hold frames and simulated book poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from VLA.reader_inputs import read
from VLA.test_reader_tasks import CASES


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def audit(directory, label):
    expected_text, expected_stops, expected_state = CASES[label]
    events = list(rows(directory/"dialogue.jsonl"))
    select = lambda name: [r for r in events if r["event"] == name]
    assert len(select("session")) == len(select("start")) == 1
    assert select("end")[0]["status"] == expected_state
    assert [r["text"] for r in select("utterance")] == expected_text
    assert [r["target_id"] for r in select("at_aim")] == expected_stops
    assert [r["target_id"] for r in select("wait_probe")] == expected_stops
    decisions = select("decision")
    log = directory/select("start")[0]["folder"]
    episode = log/"episode_000000"
    complete = expected_state == "success"
    report = read(episode/("episode.json" if complete else "stopped.json"))
    consent = report["confirmation"]
    assert consent["mode"] == "explicit"
    assert consent["approved_target"] == (expected_stops[-1] if complete else None)
    assert report["target_id"] == expected_stops[-1]
    checks = []
    pre = ["raise", "align", "preclose", "move_to_aim"]
    assert [r["target_id"] for r in consent["holds"]] == expected_stops
    for i, (hold, decision, probe) in enumerate(zip(consent["holds"], decisions, select("wait_probe"), strict=True)):
        assert hold["physics_frame"] == hold["resume_frame"] == probe["frame"]
        assert hold["wait_s"] >= probe["duration"] >= 2.25
        assert hold["completed_stages"] == pre
        target = hold["target_id"]
        assert target == decision["target_id"]
        assert hold["decision"] == decision["op"]
        assert hold["decision"] == ("adjust_target" if i+1 < len(expected_stops)
                                    else "confirm_grasp" if complete else "reset")
        photo = episode / Path(hold["image"]).name
        with Image.open(photo) as img:
            assert img.width >= 100 and img.height >= 100
            img.verify()
        if hold["decision"] == "adjust_target":
            assert hold["next_id"] == expected_stops[i+1]
            assert hold["physics_frame"] + hold["shift"]["frames"] == consent["holds"][i+1]["physics_frame"]
        replies = [u for u in select("utterance") if u["at_aim"] == target]
        assert replies and all(u["model"]["live"] and Path(u["model"]["image"]).name == photo.name for u in replies)
        assert replies[-1]["op"] == decision["op"]
        checks.append(dict(book=target, frame=hold["physics_frame"], decision=hold["decision"],
                           wait_s=round(hold["wait_s"], 3), shift_frames=hold.get("shift", {}).get("frames"),
                           image=photo.name))
    assert all(e["model"]["adapter"] == select("utterance")[0]["model"]["adapter"] for e in select("utterance"))
    confirmed = [u["target_id"] for u in select("utterance") if u["op"] == "confirm_grasp"]
    assert confirmed == ([expected_stops[-1]] if complete else [])
    first_insert = None
    final_frame = checks[-1]["frame"]
    predecessor = expected_stops[0]
    old_pose = None
    old_book_error = []
    for step in rows(episode/"steps.jsonl"):
        frame = round(step["timestamp"] * 60)
        stage = step["stage"]
        if stage in ("insert", "close", "extract", "lock_relative_pose", "prepare_presentation",
                     "rotate_to_user", "lower_to_1500", "extend_to_user"):
            assert complete and step["target_id"] == consent["approved_target"]
            assert frame >= final_frame
        if stage == "insert" and first_insert is None:
            first_insert = frame
        state = step["physical_state"]
        if old_pose is None and step["target_id"] == predecessor:
            old_pose = np.array(state["book_pose_world"])
        if len(expected_stops) > 1 and step["target_id"] != predecessor:
            other = state["neighbor_book_poses_world"][predecessor]
            old_book_error.append(float(np.max(np.abs(old_pose-other))))
    if len(expected_stops) > 1:
        assert old_book_error and max(old_book_error) < 1e-6
    assert complete == (first_insert is not None)
    if complete:
        assert first_insert > final_frame
        assert report["success"] and len(report["completed_stages"]) == 13
        assert len(report["success_checks"]) == 17 and all(report["success_checks"].values())
        assert report["policy"]["calls"] == 0
    else:
        assert report["completed_stages"] == pre and not (episode/"episode.json").exists()
    return dict(case=label, status=expected_state, target=report["target_id"], holds=checks,
                first_insert_frame=first_insert, stages=len(report["completed_stages"]),
                checks=len(report.get("success_checks", {})),
                center_error_mm=round(1000*report["final_book_center_error_m"], 3) if complete else None,
                previous_pose_max_diff=max(old_book_error) if old_book_error else None,
                diffusion_calls=report.get("policy", {}).get("calls", 0),
                model=select("utterance")[0]["model"]["adapter"],
                model_sha256=select("session")[0]["model_sha256"],
                utterances=len(select("utterance")),
                validated=sum(e["grounding"] == "vla_validated" for e in select("utterance")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    results = [audit(args.folder/label, label) for label in args.cases]
    for r in results:
        print(r["case"], r["status"], r["target"], r["center_error_mm"], r["first_insert_frame"])
    if set(args.cases) == set(CASES):
        (args.folder/"audit.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
