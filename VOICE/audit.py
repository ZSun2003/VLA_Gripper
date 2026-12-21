"""Replay every approved IK sample in Isaac Sim and bound every interpolation interval."""

import json
import numpy as np
from .tracks import HERE, Track, scene_files, verified_index, check, OriginalTrack
from .scene import Scene
from IK_controller.fine_books import BookGuard, LINKS
from IK_controller.swept_books import certify, lever_matrix
from IK_controller.Workspace_Scan import forward_kinematics, load_model


def audit(scene):
    data = verified_index()
    items = {
        b["name"]: b for b in json.loads(scene_files()[0].read_text())["objects"] if b["kind"] == "book"
    }
    gd = BookGuard(items)
    check(gd.counts == data["boxes"], "碰撞盒数量不一致")
    _, ordered, bounds, _ = load_model()
    ext = {
        k: ((lo.astype(float) + hi) * 0.5, (hi.astype(float) - lo) * 0.5)
        for k, (lo, hi) in bounds.items()
    }
    lever = lever_matrix(ordered, ext)

    def fk(q):
        return {k: scene.base @ v for k, v in forward_kinematics(q, ordered[:7]).items()}

    # Keep the four originally blocked books and any new pauses in all obstacle queries.
    check(set(items) == (items.keys() & data["tracks"].keys()) | data["paused"].keys(), "有未复核的书")
    init = gd.check(fk(np.zeros((1, 9))), scene.origins, cutoff=0.01)
    check(init[0, 0] > 0.0006, "初始场景间距不足")
    rows = {}
    rejected = {}
    for key, reason in data["paused"].items():
        rec = {"reason": reason, "origin": scene.origins[key][:3, 3].tolist()}
        if (HERE / "tracks" / (key + ".npz")).exists():
            t = OriginalTrack(key)
            res = certify(gd, fk, scene.origins, lever, key, t.q, t.poses)
            check(not res["ok"], "暂停书本复测与预期不一致")
            rec["rejected_path"] = res
        else:
            p = scene.origins[key]
            width = items[key]["width"]
            rec["side_overlap_mm"] = 1000 * (abs(p[:2, 0] @ p[:2, 3]) + width * 0.5 - 0.370)
            check(rec["side_overlap_mm"] > 0, "初始书位发生变化")
        rejected[key] = rec
    for key in data["tracks"]:
        t = Track(key)
        name = t.name
        rec = certify(gd, fk, scene.origins, lever, name, t.q, t.poses)
        check(rec["ok"], f"臂身间距不合格 {key} {rec}")
        initial = float(np.max(abs(t.poses[: t.aim + 1] - scene.origins[name])))
        check(
            initial < 1e-5 and t.stages[t.aim] == 4 and t.stages[t.aim + 1] >= 5, "停靠位置错误 " + key
        )
        check(np.isfinite(t.q).all() and np.all(np.diff(t.t) > 0), "轨迹无效")
        diff = 0.0
        stage = 0
        full = fk(t.q)
        for i, (q, book) in enumerate(zip(t.q, t.poses, strict=True)):
            scene.pose(q, name, book)
            if i == t.aim:
                scene.view(items[name], True)
                rec["pointer"] = scene.pointer(items[name])
                check(rec["pointer"] is not None, "停靠画面无法定位目标")
            if i % 20 == 0 or i == t.aim or i == len(t.t) - 1 or t.stages[i] != t.stages[i - 1]:
                diff = max(
                    diff,
                    float(np.max(abs(scene.world(name) - book))),
                    max(float(np.max(abs(scene.world(k) - full[k][i]))) for k in LINKS),
                )
                stage += 1
        pose = scene.world(name)
        center = pose[:3, 3] + pose[:3, 2] * items[name]["height"] / 2
        err = float(np.linalg.norm(center - [0.6, 0.0, 1.5]) * 1000)
        check(
            diff < 1e-5 and err < 15 and abs(err - t.info["error_mm"]) < 0.05,
            f"仿真位姿不符 {key} {diff} {err}",
        )
        rec.update(
            center_mm=err,
            frames=len(t.q),
            world_checks=stage,
            max_pose_diff=diff,
            initial_diff=initial,
            hash=t.info["hash"],
        )
        rows[key] = rec
        if len(rows) % 10 == 0 or len(rows) == 1:
            print("tested", len(rows), key, flush=True)
    report = dict(
        books=len(items),
        count=len(rows),
        main=len(items.keys() & rows.keys()),
        paused=rejected,
        frames=sum(r["frames"] for r in rows.values()),
        worst_pose=max(r["max_pose_diff"] for r in rows.values()),
        max_error_mm=max(r["center_mm"] for r in rows.values()),
        boxes=gd.counts,
    )
    print("AUDIT", report["count"], report["frames"], report["worst_pose"], flush=True)
    (HERE / "audit_safe.json").write_text(
        json.dumps(dict(**report, tracks=rows), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    scene = Scene()
    try:
        audit(scene)
    finally:
        scene.close()
