"""Validate repaired paths and stored originals without accepting stale records."""

import multiprocessing as mp
import json
import numpy as np
from scipy.spatial.transform import Rotation
from IK_controller.swept_books import certify, lever_matrix
from .repair import geometry, guard, entry, obstacles, environ, NEW, OUT
from .tracks import OriginalTrack as Track, sha
from .clearance import centers


def load_path(key, folder):
    t = Track(key)
    with np.load(folder / (key + ".npz"), allow_pickle=False) as data:
        for k in ("t", "q", "poses", "stages"):
            setattr(t, k, data[k].copy())
        t.aim = int(data["aim"])
        t.end = float(t.t[-1])
        t.stop = float(t.t[t.aim])
    return t


def inspect(key):
    g = geometry()
    gd = guard()
    t = load_path(key, NEW)
    name = t.name
    q = t.q
    p = t.poses
    lev = lever_matrix(g.ordered, g.ext)
    rec = certify(gd, g.fk, g.initial, lev, name, q, p)
    a = entry(t, 7)
    b = entry(t, 9)
    c = entry(t, 12)
    hold = t.aim
    check = lambda x: round(float(x), 6)
    center = centers(p, g.books[name])
    rel = np.linalg.inv(g.fk(q[a:])["gripper"]) @ p[a:]
    changes = np.linalg.norm(rel[:, :3, 3] - rel[0, :3, 3], axis=1)
    tangent = rel[:, :3, :3] @ rel[0, :3, :3].T
    angles = np.linalg.norm(Rotation.from_matrix(tangent).as_rotvec(), axis=1) * 180 / np.pi
    dt = np.diff(t.t)
    startdiff = np.max(abs(p[: hold + 1] - g.initial[name]))
    speed = np.max(abs(np.diff(q, axis=0)) / dt[:, None], axis=0)
    rec.update(
        frames=len(q),
        duration=check(t.end),
        before=check(startdiff),
        final_mm=check(1000 * np.linalg.norm(center[-1, :3, 3] - [0.6, 0.0, 1.5])),
        limit=check(max((g.bounds[:, 0] - q).max(), (q - g.bounds[:, 1]).max())),
        max_rate=check(max(speed / np.array([0.2, 1, 1, 1, 1, 1.5, 1, 0.1, 0.1]))),
        drift_mm=check(1000 * changes.max()),
        drift_deg=check(angles.max()),
        hold=hold,
        confirmed=bool(
            t.stages[hold] == 4 and t.stages[hold + 1] >= 5 and not (t.stages[:hold] > 4).any()
        ),
        stages=len(np.unique(t.stages)),
        hash=sha(NEW / (key + ".npz")),
    )
    if rec["ok"]:
        m = obstacles()
        radius = m.arm_radial_max(q[b:c, :8]).max()
        book, arm, selfd = environ(q[a:], name, p[a:])
        rec.update(
            radius_mm=check(radius * 1000),
            book_env_mm=check(max(-1, min(0.01, book.min())) * 1000),
            arm_shelf_mm=check(min(0.01, arm.min()) * 1000),
            self_mm=check(min(0.01, selfd.min()) * 1000),
        )
    return key, rec


def validate():
    geometry()
    guard()
    obstacles()
    keys = sorted(f.stem for f in NEW.glob("*.npz"))
    with mp.get_context("fork").Pool(8) as pool:
        data = {}
        for key, r in pool.imap(inspect, keys, chunksize=1):
            data[key] = r
            if not r["ok"]:
                print("reject", key, r["sample_mm"], r.get("unsafe_at"))
            if len(data) % 15 == 0:
                print("checked", len(data))
    (OUT / "audit.json").write_text(json.dumps(data, indent=1))
    print("ok", sum(r["ok"] for r in data.values()), "of", len(data))


if __name__ == "__main__":
    validate()
