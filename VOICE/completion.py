"""Connect hard-to-reach books to a complete IK approach, confirmation, and handover."""

import multiprocessing as mp
import numpy as np
from .bridge import Router, key, line
from .repair import obstacles, geometry, guard, Track, dump, NEW, OUT
from .validate_paths import inspect, load_path


def make(r, plan):
    reach, pre, post, made, end = plan
    q = [np.zeros(9)]
    st = [0]

    def to(p, stage):
        n = max(
            1, int(np.ceil(np.max(abs(p - q[-1]) / np.array([0.0025] + [0.014] * 6 + [0.00065] * 2))))
        )
        q.extend(line(q[-1], p, n + 1)[1:])
        st.extend([stage] * n)

    x = reach[0].copy()
    x[7:] = 0.0
    to(x, 0)
    to(x, 1)
    to(reach[0], 2)
    for a in reach[1:]:
        to(a, 3)
    to(pre[0], 4)
    hold = len(q) - 1
    for a in pre[1:]:
        to(a, 5)
    to(post[0], 6)
    to(post[0], 7)
    lock = len(q) - 1
    for a in post[1:]:
        to(a, 8)
    to(made[0], 8)
    to(made[0], 9)
    for a in made[1:]:
        to(a, 10)
    to(made[-1], 11)
    to(end, 12)
    t = Track(key(r.n))
    t.q = np.array(q)
    t.aim = hold
    t.stages = np.array(st, dtype=np.int16)
    t.poses = np.tile(r.c.p, (len(q), 1, 1))
    t.poses[lock:] = r.g.fk(t.q[lock:])["gripper"] @ r.rel
    assert np.max(abs(t.poses[lock] - r.c.p)) < 1e-6
    t.t = np.arange(len(q)) / 15.0
    return t


def test(n):
    rows = np.load(OUT / (key(n) + "_ready.npy"))
    for seed in range(3):
        r = Router(n, seed)
        for i, row in enumerate(rows[:: max(1, len(rows) // 24)]):
            a = r.plan(row)
            if a is None:
                continue
            t = make(r, a)
            dump(t, NEW / (key(n) + ".npz"))
            _, m = inspect(key(n))
            print(
                n,
                seed,
                i,
                [
                    m.get(x)
                    for x in (
                        "ok",
                        "limit",
                        "sample_mm",
                        "book_env_mm",
                        "arm_shelf_mm",
                        "self_mm",
                        "radius_mm",
                        "drift_mm",
                        "max_rate",
                    )
                ],
                flush=True,
            )
            if (
                m["ok"]
                and m["limit"] < 1e-6
                and m["book_env_mm"] >= -0.001
                and m["self_mm"] >= -30.001
                and m["radius_mm"] <= 375.02
                and m["max_rate"] <= 1.0001
            ):
                np.save(OUT / (key(n) + "_found.npy"), row)
                return
        print(n, seed, r.stats, flush=True)
    print(n, "unresolved", flush=True)


if __name__ == "__main__":
    import sys

    obstacles()
    geometry()
    guard()
    if not sys.argv[1:]:
        t = load_path(key(10), NEW)
        if inspect(key(10))[1]["max_rate"] > 1:
            t.t *= 1.10
            dump(t, NEW / (key(10) + ".npz"))
    with mp.get_context("fork").Pool(7) as pool:
        pool.map(test, list(map(int, sys.argv[1:])) or [1, 14, 25, 26, 36, 50, 95])
