"""Recompute safe joint corridors for frozen IK paths and retain the original approvals."""

import json
from functools import lru_cache
import multiprocessing as mp
import numpy as np
from .clearance import geometry, OUT, LINKS
from .tracks import OriginalTrack as Track, scene_files
from .recheck import guard
from IK_controller.collision_model import CollisionModel
from IK_controller.Workspace_Scan import collision_metrics

NEW = OUT / "candidate"


def step(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def window(n, a, b, c, d):
    i = np.arange(n)
    return step((i - a) / max(1, b - a)) * step((d - i) / max(1, d - c))


@lru_cache(None)
def obstacles():
    return CollisionModel(scene_files()[0])


def entry(t, stage):
    return int(np.flatnonzero(t.stages >= stage)[0])


def margins(q, name, p):
    g = geometry()
    return guard().check(g.fk(q), g.initial, name, p, cutoff=0.04)


def environ(q, name, p):
    model = obstacles()
    world = p.copy()
    world[:, 2, 3] -= 1.03
    fk = model.transforms(q[:, :8])
    fk[name] = world
    structures = [n for n in model.scene_boxes if "_structure_" in n]
    neighbors = [n for n in model.scene_boxes if n != name]
    book = collision_metrics(fk, model.scene_boxes, [(name, n) for n in neighbors])
    arm = collision_metrics(
        fk, model.arm_boxes | model.scene_boxes, [(k, s) for k in model.arm_boxes for s in structures]
    )
    self_min = collision_metrics(fk, model.arm_boxes, model.self_pairs)
    return book, arm, self_min


def transport(t, verbose=False, ramp=72):
    """Displace the elbow corridor. Counterrotate joint4 to keep the book orientation."""
    name = t.name
    g = geometry()
    q = t.q
    p = t.poses
    a = entry(t, 9)
    v = margins(q[a:], name, p[a:])[:, 0]
    ii = np.flatnonzero(v < 0.007)
    if not len(ii):
        return 0
    b = a + int(ii[0])
    c = a + int(ii[-1])
    start = max(a, b - ramp)
    end = min(c + ramp, len(q) - 1)
    w = window(len(q), start, b, c, end)
    sl = slice(start, end + 1)
    qs = q[sl]
    ps = p[sl]
    gr = g.fk(qs)["gripper"]
    relative = np.linalg.inv(gr) @ ps
    for delta in [0.42, 0.31, 0.24, 0.18, 0.12, 0.08, 0.50, 0.58, 0.66, 0.75, 0.85, 0.94]:
        qq = qs.copy()
        gain = delta * w[sl]
        qq[:, 2] += gain
        qq[:, 4] -= gain
        if (qq[:, 4] < g.bounds[4, 0] - 1e-6).any():
            continue
        fg = g.fk(qq)["gripper"]
        # Compensate the upward displacement with the linear axis where available.
        down = np.minimum(np.maximum(0.0, qq[:, 0]), np.maximum(0.0, fg[:, 2, 3] - gr[:, 2, 3]))
        qq[:, 0] -= down
        fg[:, 2, 3] -= down
        pp = fg @ relative
        clearance = margins(qq, name, pp)[:, 0]
        if clearance.min() < 0.005:
            if verbose:
                print("min", delta, clearance.min(), b, c, start + np.argmin(clearance))
            continue
        book, arm, selfd = environ(qq, name, pp)
        if min(book.min(), arm.min()) < -1e-5 or selfd.min() < -0.030001:
            if verbose:
                print("env", delta, book.min(), arm.min(), selfd.min())
            continue
        radial = obstacles().arm_radial_max(qq[:, :8])
        if radial[: max(1, entry(t, 12) - start)].max() > 0.37502:
            continue
        t.q[sl] = qq
        t.poses[sl] = pp
        return delta
    return None


def approach(t):
    # Contract the swing of link4 during alignment, preserving hand orientation.
    name = t.name
    g = geometry()
    i = entry(t, 2)
    w = window(len(t.q), i - 90, i - 10, entry(t, 3) + 10, entry(t, 3) + 92)
    wh = np.flatnonzero(w > 0)
    qs = t.q[wh].copy()
    sign = -1 if qs[len(qs) // 2, 2] > 0 else 1
    for change in [0.13, 0.18, 0.25, 0.34, 0.45, 0.55]:
        for other in (3, 4):
            q = qs.copy()
            q[:, 2] += sign * change * w[wh]
            q[:, other] -= sign * change * w[wh]
            if np.min(q - g.bounds[:, 0]) < -1e-5 or np.min(g.bounds[:, 1] - q) < -1e-5:
                continue
            d = margins(q, name, t.poses[wh])
            if d[:, 0].min() < 0.003:
                continue
            _, arm, selfd = environ(q, name, t.poses[wh])
            if arm.min() < -1e-5 or selfd.min() < -0.030001:
                continue
            t.q[wh] = q
            return change
    return None


def dump(t, path):
    np.savez_compressed(path, t=t.t, q=t.q, poses=t.poses, stages=t.stages, aim=t.aim)


def run(key):
    t = Track(key)
    val = transport(t, ramp=32 if key[-3:] in ("010", "011", "047") else 72)
    if key in ("object_002", "object_083", "object_106"):
        approach(t)
    m = margins(t.q, t.name, t.poses)
    i = np.argmin(m[:, 0])
    dump(t, NEW / (key + ".npz"))
    return key, val, i, LINKS[int(m[i, 1])], guard().names[int(m[i, 2])], round(float(m[i, 0]) * 1000, 3)


if __name__ == "__main__":
    NEW.mkdir(exist_ok=True)
    keys = list(json.loads((OUT / "fine_old.json").read_text()))
    obstacles()
    geometry()
    guard()
    with mp.get_context("fork").Pool(8) as pool:
        for r in pool.imap(run, keys, chunksize=1):
            print(*r, flush=True)
