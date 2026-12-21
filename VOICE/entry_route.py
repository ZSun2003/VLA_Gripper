"""Reconnect the final approved stop without sweeping fingers through books during alignment."""

from .bridge import Router, line, key
from .repair import geometry, guard, obstacles, dump, entry, NEW
from .validate_paths import inspect, load_path
import numpy as np
import multiprocessing as mp


def reconnect(n):
    r = Router(n, seed=807)
    t = load_path(key(n), NEW)
    i = entry(t, 3) - 1
    start, end = t.q[i], t.q[t.aim]
    if not np.all(r.allowed(np.stack([start, end]), "approach")):
        print(n, "endpoint")
        return
    for j in range(120):
        path = r.bridge(start, end, "approach", 10)
        if not path:
            step = start.copy()
            step[0] = r.rng.uniform(0.01, 0.49)
            step[1:7] = end[1:7] * r.rng.uniform(0.45, 1.1)
            step[2:7] *= r.rng.uniform(0.12, 0.72)
            if not r.edge(start, step, "approach"):
                continue
            seg = r.bridge(step, end, "approach", 30)
            if seg:
                path = [start] + seg
        if not path:
            continue
        rows = []
        for a, b in zip(path, path[1:]):
            m = max(
                1, int(np.ceil(np.max(abs(a - b) / np.array([0.0025] + [0.014] * 6 + [0.00065] * 2))))
            )
            rows.extend(line(a, b, m + 1)[1:])
        a = np.array(rows)
        if not r.allowed(a, "approach").all():
            continue
        pre = t.q[: i + 1]
        hold = len(pre) + len(a)
        q = np.vstack([pre, a, t.q[t.aim :]])
        stage = np.r_[t.stages[: i + 1], np.full(len(a), 3, dtype=np.int16), t.stages[t.aim :]]
        poses = np.concatenate([np.tile(r.c.p, (hold, 1, 1)), t.poses[t.aim :]])
        t.q = q
        t.stages = stage
        t.poses = poses
        t.aim = hold
        t.t = np.arange(len(q)) / 15.0
        dump(t, NEW / (key(n) + ".npz"))
        print(n, "success", j, len(q), inspect(key(n))[1]["ok"], flush=True)
        return
    print(n, "failed", flush=True)


if __name__ == "__main__":
    obstacles()
    guard()
    geometry()
    with mp.get_context("fork").Pool(6) as pool:
        pool.map(reconnect, [1, 14, 36, 50, 60, 95])
