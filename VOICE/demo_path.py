"""Offline only. Construct and certify the empty-hand change of target."""

import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from IK_controller.swept_books import certify, lever_matrix

from .corners import ik
from .demo_rules import EDGE, TITLES
from .repair import environ, geometry, guard, obstacles
from .route import Check, Pads
from .simplify import SPEED, eased
from .tracks import HERE, Track, check, sha

OUT = HERE / "reports/demo_six"


def arc(a, b, g):
    # Orient and align early. The last 24% approaches along the shelf normal.
    qa, qb = a.q[a.aim], b.q[b.aim]
    endpoints = np.stack([qa, qb])
    f = g.fk(endpoints)["gripper"]
    linear, t = eased(endpoints, step=1 / 60)
    s = (linear[:, 3] - qa[3]) / (qb[3] - qa[3])
    z = np.minimum(1, s / 0.76)
    z = z * z * (3 - 2 * z)
    goal = np.tile(np.eye(4), (len(t), 1, 1))
    goal[:, :3, :3] = Slerp([0, 1], Rotation.from_matrix(f[:, :3, :3]))(z).as_matrix()
    goal[:, :3, 3] = f[0, :3, 3] + s[:, None] * (f[1, :3, 3] - f[0, :3, 3])
    goal[:, 0, 3] += 0.018 * 4 * s * (1 - s)
    goal[:, 1, 3] = f[0, 1, 3] + z * (f[1, 1, 3] - f[0, 1, 3])
    q, ok = ik(goal, linear[:, 3], -1, qa[7] + z * (qb[7] - qa[7]))
    q[:, 6] = np.unwrap(q[:, 6])
    check(ok.all() and np.max(abs(q[[0, -1]] - endpoints)) < 1e-8, "微调端点不一致")
    q[[0, -1]] = endpoints
    check(
        np.max(abs(np.diff(q, axis=0)) / np.diff(t)[:, None] / SPEED) <= 1.00001,
        "关节超速",
    )
    check((q >= g.bounds[:, 0]).all() and (q <= g.bounds[:, 1]).all(), "关节越界")
    return q, t


def fingers(q, g, lever, pads):
    # Use the triangle inequality to bound any pad point from the gripper
    # origin, including its prismatic motion. Bisect until each interval passes.
    radius = max(
        np.linalg.norm(g.ordered[j]["origin"][:3, 3])
        + max(abs(g.bounds[j]))
        + np.linalg.norm(abs(box["center"]) + box["half"])
        for j in (7, 8)
        for box in obstacles().arm_boxes[g.ordered[j]["child"]]
    )
    arm = lever[-1].copy()
    arm[1:] += radius
    left, right = q[:-1], q[1:]
    sampled = pads.gap(g.fk(q), q).min()
    check(sampled >= 0.00075, "空爪端点离障碍物过近")
    for depth in range(15):
        mid = (left + right) * 0.5
        gap = pads.gap(g.fk(mid), mid)
        sampled = min(sampled, gap.min())
        delta = abs(right - left) * 0.5
        unresolved = gap < 0.0006 + 2e-7 + delta[:, :7] @ arm + delta[:, 7:].max(axis=1)
        if not unresolved.any():
            return dict(sample_mm=float(sampled * 1000), certified_mm=0.6, depth=depth)
        check(sampled >= 0.0006, "空爪间距不足")
        mid = mid[unresolved]
        left, right = (
            np.vstack((left[unresolved], mid)),
            np.vstack((mid, right[unresolved])),
        )
    raise ValueError("空爪扫掠无法验收")


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    g = geometry()
    lever = lever_matrix(g.ordered, g.ext)
    tracks = {key: Track(key) for key in TITLES}
    a, b = (tracks[n] for n in EDGE.split("-"))
    q, t = arc(a, b, g)
    p = np.tile(b.poses[0], (len(q), 1, 1))
    ch = Check(27)
    report = {}
    for key, (name, joints, poses) in {
        **{k: (k, r.q, r.poses) for k, r in tracks.items()},
        EDGE: (b.name, q, p),
    }.items():
        rec = certify(guard(), g.fk, g.initial, lever, name, joints, poses)
        gaps = g.gaps(joints, name, poses, 0.004, precise=True)
        rec["mesh_min_or_bound_mm"] = float(min(x.min() for x in gaps.values()) * 1000)
        check(rec["ok"] and rec["mesh_min_or_bound_mm"] >= 0.6, key + " 臂身间距不足")
        if key == EDGE:
            rec["empty_fingers"] = fingers(q, g, lever, Pads(ch))
            rec["body_shelf_mm"] = float(ch.gap(q, cap=0.04).min() * 1000)
            _, arm, self_min = environ(q, name, p)
            check(arm.min() >= 0 and self_min.min() >= -0.030001, "超出原验收范围")
            check(rec["body_shelf_mm"] >= 2.0, "靠近书架")
            rec["duration_s"] = float(t[-1])
            rec["joint_travel_rad"] = float(abs(np.diff(q, axis=0)).sum(0)[1:7].sum())
        else:
            rec["hash"] = tracks[key].info["hash"]
        report[key] = rec
        print(
            key, rec["sample_mm"], rec["mesh_min_or_bound_mm"], rec.get("empty_fingers")
        )
    path = HERE / "demo_shift.npz"
    np.savez_compressed(path, q=q, t=t)
    report[EDGE]["hash"] = sha(path)
    print(sha(path))
    (OUT / "clearance.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
