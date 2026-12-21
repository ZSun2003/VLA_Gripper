"""Shorten free-space motion only, retaining the recorded grip, extraction and endpoints."""

import math
import json
import shutil
import multiprocessing as mp
import numpy as np
from scipy.spatial.transform import Rotation
from .route import Check, Pads
from .repair import NEW, OUT, geometry, guard, obstacles, entry, dump
from .tracks import sha
from .validate_paths import load_path, inspect
from IK_controller.Workspace_Scan import collision_metrics

BASE = OUT / "baseline"
ORIGINAL = BASE / "candidate"
BASELINE = json.loads((BASE / "audit.json").read_text())
# Inclination, angular and linear speed limits in the stored (1x) timeline.
SPEED = np.array([0.043] + [0.206] * 6 + [0.016, 0.016])


def stats(q, seconds):
    travel = abs(np.diff(q, axis=0)).sum(axis=0)
    return np.array([seconds, np.sum(travel[1:7]), travel[0], sum(travel[7:])])


def timing(q):
    travel = np.abs(np.diff(q, axis=0)) / SPEED
    return np.maximum(0.12, np.max(travel, axis=-1)) + 0.72


def eased(points, step=1 / 15):
    rows = [points[0]]
    times = [0.0]
    for a, b, dt in zip(points, points[1:], timing(points)):
        n = math.ceil(dt / step)
        dt = n * step
        t = np.arange(1, n + 1) * step
        accel = min(0.72, dt / 2.0)
        u = np.where(
            t <= accel,
            0.5 * t * t / accel,
            np.where(t >= dt - accel, dt - accel - 0.5 * (dt - t) ** 2 / accel, t - 0.5 * accel),
        ) / (dt - accel)
        rows.extend(a + (b - a) * u[:, None])
        rows[-1] = b
        times.extend(times[-1] + t)
    return np.asarray(rows), np.asarray(times)


def rigid(f, q, ta, tb):
    rel0 = np.linalg.inv(f["gripper"][0]) @ ta
    rel1 = np.linalg.inv(f["gripper"][-1]) @ tb
    # Preserve the measured sub-millimetre endpoint residual without a pose jump.
    u = np.linspace(0.0, 1.0, len(q))
    u = u * u * (3.0 - 2.0 * u)
    rel = np.tile(rel0, (len(q), 1, 1))
    rel[:, :3, 3] += u[:, None] * (rel1[:3, 3] - rel0[:3, 3])
    w = Rotation.from_matrix(rel0[:3, :3].T @ rel1[:3, :3]).as_rotvec()
    rel[:, :3, :3] = rel0[:3, :3] @ Rotation.from_rotvec(u[:, None] * w).as_matrix()
    p = f["gripper"] @ rel
    p[0] = ta
    p[-1] = tb
    return p


class Shorten:
    def __init__(self, key):
        self.key = key
        t = self.t = load_path(key, ORIGINAL)
        self.m = obstacles()
        self.ch = Check(int(t.name[-3:]))
        self.pads = Pads(self.ch)
        self.rng = np.random.default_rng(int(t.name[-3:]) + 481)
        self.steps = []
        self.report = []

    def safe(self, q, a, b, phase, full):
        c = self.ch
        g = c.g
        f = g.fk(q)
        p = None
        if phase == "reach":
            if np.min(self.pads.gap(f, q)) < 0.00075:
                return None
        else:
            p = rigid(f, q, self.t.poses[a], self.t.poses[b])
            if p[:, 2, 2].min() < min(0.94, self.t.poses[a : b + 1, 2, 2].min() - 0.0001):
                return None
            if phase == "turn" and c.radius(f, q).max() > 0.375:
                return None
            if np.min(c.bookgap(p)) < 0.001:
                return None
        if c.gd.check(f, c.fixed, c.k, p, cutoff=0.005)[:, 0].min() < 0.002:
            return None
        if not full:
            return True
        if (
            self.key == "object_038"
            and guard().check(f, g.initial, c.k, p, cutoff=0.03)[:, 0].min() < 0.018
        ):
            return None
        m = self.m
        selfd = collision_metrics(m.transforms(q[:, :8]), m.arm_boxes, m.self_pairs)
        if selfd.min() < -0.030001:
            return None
        if p is None:
            p = np.tile(self.t.poses[0], (len(q), 1, 1))
        return p

    def shorten(self, a, b, phase):
        t = self.t
        old = t.q[a : b + 1]
        previous = stats(old, t.t[b] - t.t[a])
        cost = np.array([1.0, 0.65, 9.0, 2.0])
        # Direct segment is the minimum joint travel between two fixed endpoints.
        # If obstructed, try retained waypoints, then perturb the middle of the bend.
        first = old[0]
        last = old[-1]
        opts = [np.stack([first, last])]
        idx = np.linspace(0, len(old) - 1, 17, dtype=int)[1:-1]
        opts.extend(np.stack([first, q, last]) for q in old[idx])
        if phase == "reach":
            n = 88
            u = self.rng.uniform(0.17, 0.85, (n, 1))
            pivot = (1 - u) * first + u * last
            for i in range(n):
                if i < 50:
                    delta = (last - first) * self.rng.normal(size=9) * 0.42
                    pivot[i] = np.clip(
                        pivot[i] + delta, np.minimum(first, last), np.maximum(first, last)
                    )
                else:
                    pivot[i] = old[self.rng.choice(idx)]
                    pivot[i, :7] += self.rng.normal(size=7) * [0.055, 0.35, 0.34, 0.27, 0.38, 0.29, 0.24]
                    pivot[i] = np.clip(pivot[i], self.ch.g.bounds[:, 0], self.ch.g.bounds[:, 1])
                    pivot[i, 7:] = last[7:]
                pivot[i, 8] = pivot[i, 7]
                opts.append(np.stack([first, pivot[i], last]))
            for k in range(1, len(idx) - 1, 2):
                for j in range(k + 1, len(idx), 3):
                    opts.append(np.stack([first, old[idx[k]], old[idx[j]], last]))
        choices = []
        for s in opts:
            now = stats(s, np.ceil(timing(s) * 15).sum() / 15)
            if now[0] > previous[0] - 0.25 or np.any(now[1:] > previous[1:] + 1.0e-7):
                continue
            choices.append((float(now @ cost), s))
        for _, s in sorted(choices, key=lambda z: z[0]):
            test = np.concatenate([np.linspace(qa, qb, 30) for qa, qb in zip(s, s[1:])])
            if self.safe(test, a, b, phase, False) is None:
                continue
            q, sec = eased(s)
            p = self.safe(q, a, b, phase, True)
            if p is None:
                continue
            if phase == "reach":
                stages = np.full(len(q), 3, dtype=int)
                stages[: max(1, len(q) // 4)] = 1
                stages[0] = 0
                # Finger preclosure runs concurrently with the new free-space approach.
                stages[len(q) // 4 : len(q) // 2] = 2
            elif phase == "turn":
                stages = np.where(sec < sec[-1] * 0.28, 9, 10)
                stages[-1] = 11
            else:
                stages = np.full(len(q), 12)
            self.steps.append((a, b, sec, q, p, stages))
            self.report.append(
                (phase, len(s), previous.tolist(), stats(q, sec[-1]).tolist(), a, b, s.tolist())
            )
            return

    def merge(self):
        t = self.t
        for a, b, sec, q, p, st in reversed(self.steps):
            # Include each endpoint exactly once. Keep the original approval stop.
            if t.aim >= b:
                t.aim += len(q) - 1 - (b - a)
            t.t = np.r_[t.t[: a + 1], t.t[a] + sec[1:], t.t[a] + sec[-1] + (t.t[b + 1 :] - t.t[b])]
            t.q = np.vstack([t.q[: a + 1], q[1:], t.q[b + 1 :]])
            t.poses = np.concatenate([t.poses[: a + 1], p[1:], t.poses[b + 1 :]])
            t.stages = np.r_[t.stages[: a + 1], st[1:], t.stages[b + 1 :]].astype(np.int16)
        return t


def run(key):
    s = Shorten(key)
    t = s.t
    before = stats(t.q, t.end)
    if "-" not in key:
        horizon = entry(t, 4) - 1
        best = None
        for offset in (0, 14, 32, 59, 86, 118, 164, 221, 280):
            stop = horizon - offset
            if stop < 100 or stop < entry(t, 3) - 1:
                break
            s.shorten(0, stop, "reach")
            if s.steps:
                step = s.steps.pop()
                report = s.report.pop()
                gain = (np.array(report[2]) - np.array(report[3])) @ np.array([1, 0.65, 9, 2])
                if best is None or best[0] < gain:
                    best = (gain, step, report)
                if gain > 27 or len(step[2]) < 0.5 * stop:
                    break
        if best:
            s.steps.append(best[1])
            s.report.append(best[2])
    a = entry(t, 9) - 1
    b = entry(t, 12) - 1
    s.shorten(a, b, "turn")
    s.shorten(b, len(t.q) - 1, "extend")
    t = s.merge()
    after = stats(t.q, t.t[-1])
    result = NEW / (key + ".npz")
    if s.steps:
        dump(t, result)
        _, r = inspect(key)
        valid = (
            r["ok"]
            and r["confirmed"]
            and r["limit"] <= 1.0e-6
            and r["before"] < 1.0e-5
            and r["final_mm"] <= 15.0
            and r["drift_mm"] <= 1.0
            and r["drift_deg"] < 0.2
            and r["max_rate"] <= 1.00001
            and r["radius_mm"] <= 375.02
            and r["book_env_mm"] >= -0.001
            and r["self_mm"] >= -30.001
            and r["arm_shelf_mm"] >= -40
            and np.all(after <= before + 0.00001)
        )
    else:
        valid = False
    if not valid:
        shutil.copyfile(ORIGINAL / result.name, result)
        after = before
    print(key, valid, [a[0] for a in s.report], np.round(before, 2), np.round(after, 2), flush=True)
    return key, dict(
        changed=bool(valid), old=before.tolist(), new=after.tolist(), parts=s.report, hash=sha(result)
    )


if __name__ == "__main__":
    import sys

    keys = ["object_" + a.zfill(3) for a in sys.argv[1:]] or [k for k, r in BASELINE.items() if r["ok"]]
    geometry()
    guard()
    obstacles()
    with mp.get_context("fork").Pool(7) as pool:
        data = dict(pool.imap_unordered(run, keys, chunksize=1))
    if not sys.argv[1:]:
        (OUT / "costs.json").write_text(json.dumps(data, indent=1, sort_keys=True))
