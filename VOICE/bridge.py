"""Joint-space connections for the corner grasps. Use measured finger separation throughout."""

from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from .route import Check, Pads, PI, solve_grasp, unwrap
from .corners import ik, key, grasp, CORNERS
from .repair import geometry, guard, obstacles, OUT
from .clearance import centers


def line(a, b, n):
    return a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)


def near(q, r):
    q = q.copy()
    for j in [1, 6]:
        v = q[..., j]
        nv = v + 2 * PI * np.round((r[j] - v) / (2 * PI))
        q[..., j] = np.where(abs(nv) <= 2 * PI, nv, v)
    return q


def upright(p):
    return np.arccos(np.clip(p[..., 2, 2], -1, 1))


class Router:
    def __init__(self, n, seed=0):
        self.n = n
        self.c = Check(n)
        self.rng = np.random.default_rng(1024 * n + seed)
        self.g = self.c.g
        self.pads = Pads(self.c)
        self.stats = Counter()

    def allowed(self, q, kind):
        c = self.c
        f = self.g.fk(q)
        p = f["gripper"] @ self.rel if kind != "approach" else None
        gap = c.gd.check(f, c.fixed, c.k, p, cutoff=0.006)
        ok = gap[:, 0] > 0.0011
        if kind == "approach":
            ok &= self.pads.gap(f, q) > 0.001
        if p is not None:
            ok &= c.bookgap(p) > 0.0015
            ok &= p[:, 2, 2] > 0.30
        if kind == "turn":
            ok &= c.radius(f, q) < 0.3745
        return ok

    def edge(self, a, b, kind):
        n = max(
            10,
            int(
                np.max(
                    abs(a - b) / np.array([0.004, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035, 0.01, 0.01])
                )
            )
            + 2,
        )
        return self.allowed(line(a, b, n), kind).all()

    def stow(self, q):
        # Try a short inward fold after the rear edge passes the shelf plane.
        c = self.c
        g = self.g
        N = 12500 if self.n == 12 else 1800
        d = self.rng.normal(size=(N, 9)) * np.array([0.06, 0.13, 0.36, 0.27, 0.3, 0.32, 0.3, 0.0, 0.0])
        if self.n == 12:
            d[N // 2 :, 2] += 1.12
            d[N // 2 :, 6] *= 3.0
        d[: N // 2, 4] = -d[: N // 2, 3] - d[: N // 2, 2]
        d[: N // 2, 5:] = 0.0
        s = np.clip(q + d, g.bounds[:, 0], g.bounds[:, 1])
        f = g.fk(s)
        rad = c.radius(f, s)
        p = f["gripper"] @ self.rel
        center = centers(p, c.book)[:, :3, 3]
        r = np.linalg.norm(center[:, :2], axis=1)
        cost = np.linalg.norm(d[:, :7], axis=1) + 0.7 * upright(p) + 2 * r + 3 * abs(center[:, 2] - 1.57)
        ids = np.where((rad < 0.367) & (r < 0.34) & (upright(p) < 0.84))[0]
        ids = ids[np.argsort(cost[ids])]
        result = []
        for i in ids[:32]:
            if self.edge(q, s[i], "fold"):
                result.append(s[i])
                if len(result) == 4:
                    break
        return result

    def goals(self, reference):
        c = self.c
        end = np.eye(4)
        end[:3, :3] = Rotation.from_euler("z", -PI / 2).as_matrix()
        end[:3, 3] = [0.60, 0.0, 1.5 - c.book["height"] / 2]
        G = end @ np.linalg.inv(self.rel)
        branch = -1 if reference[3] < 0 else 1
        a, ok = ik(G, np.linspace(-1.047, 3.13, 242), branch, c.c)
        a = near(a[ok], reference)
        if not len(a):
            return []
        a = a[self.allowed(a, "extend")]
        if not len(a):
            return []
        # Folded, facing the user. Keep the actual grasp frame for every book.
        q2, e = np.meshgrid(np.linspace(-1.78, -0.32, 32), np.linspace(0.35, 2.62, 34))
        if branch == -1:
            q2, e = np.meshgrid(np.linspace(-0.35, 1.78, 50), np.linspace(-1.047, 0.5, 42))
        r = np.tile(a[0], (e.size, 1))
        r[:, 2] = q2.ravel()
        r[:, 3] = e.ravel()
        r[:, 4] = a[0, 2:5].sum() - r[:, 2] - r[:, 3]
        r[:, 0] = 0.12
        f = self.g.fk(r)
        p = centers(f["gripper"] @ self.rel, c.book)
        r[:, 0] = np.clip(r[:, 0] + 1.5 - p[:, 2, 3], 0.0, 0.5)
        ok = (r[:, 4] < 1.82) & (r[:, 4] > -1.5707) & (p[:, 0, 3] > 0.095) & (p[:, 0, 3] < 0.34)
        r = r[ok]
        if not len(r):
            return []
        r = r[self.allowed(r, "turn")]
        if not len(r):
            return []
        cost = np.linalg.norm(r[:, 2:5] - [-1.25, 1.65, 1.24], axis=1)
        out = []
        for j in np.argsort(cost)[:: max(1, len(r) // 10)][:9]:
            score = np.linalg.norm(a[:, :7] - r[j, :7], axis=1) + abs(a[:, 0] - 0.13)
            for i in np.argsort(score)[:: max(len(a) // 5, 1)]:
                if self.edge(r[j], a[i], "extend"):
                    out.append((r[j], a[i]))
                    break
        return out

    def bridge(self, start, end, kind, tries):
        if self.edge(start, end, kind):
            return [start, end]
        scale = np.array([0.115, 0.8, 0.63, 0.56, 0.66, 0.64, 0.62, 0.0, 0.0])
        for j in range(tries):
            m = self.rng.uniform(0.16, 0.84)
            mid = start * (1 - m) + end * m
            delta = self.rng.normal(size=9) * scale * self.rng.uniform(0.23, 1.25)
            if kind == "turn" and j % 2 == 0:
                delta[4] = -delta[2] - delta[3]
            mid = np.clip(mid + delta, self.g.bounds[:, 0], self.g.bounds[:, 1])
            if self.edge(start, mid, kind) and self.edge(mid, end, kind):
                return [start, mid, end]
        return None

    def plan(self, row):
        c = self.c
        # Completely outside at the stop, even for a steeply inclined fingertip.
        theta = np.radians(row[0])
        stand = max(0.095, row[1] + 0.055 * np.cos(theta) + 0.03922 * abs(np.sin(theta)) + 0.005)
        pre, v, _ = solve_grasp(c, row, np.linspace(stand, 0, 75), True)
        post, o, bk = solve_grasp(c, row, np.linspace(0, 0.24, 175))
        if not v.all() or not o.all():
            self.stats["reach"] += 1
            return
        both = unwrap(np.vstack([pre, post]))
        pre, post = both[: len(pre)], both[len(pre) :]
        if abs(np.diff(both, axis=0)).max() > 0.18:
            self.stats["jump"] += 1
            return
        self.rel = np.linalg.inv(grasp(*row[:4]))
        if c.gap(pre).min() < 0.0011 or c.gap(post, bk).min() < 0.0011 or c.bookgap(bk).min() < -2e-7:
            self.stats["grip"] += 1
            return
        stows = self.stow(post[-1])
        if not stows:
            self.stats["stow"] += 1
            return
        choices = self.goals(stows[0])
        if not choices:
            self.stats["goal"] += 1
            return
        start = np.zeros(9)
        start[0] = min(0.25, pre[0, 0] + 0.04)
        start[7:] = c.o
        reach = self.bridge(start, pre[0], "approach", 95)
        if not reach:
            self.stats["in"] += 1
            return
        for stow in stows[:2]:
            for r, end in choices[:4]:
                made = self.bridge(stow, r, "turn", 16)
                if made:
                    return reach, pre, post, made, end
        self.stats["turn"] += 1


def test(n):
    file = OUT / (key(n) + "_ready.npy")
    if not file.exists():
        return
    rows = np.load(file)
    r = Router(n)
    for i, row in enumerate(rows[:30]):
        ans = r.plan(row)
        if ans:
            print(n, "OK", i, r.stats, flush=True)
            np.save(OUT / (key(n) + "_found.npy"), row)
            return
    print(n, "FAIL", r.stats, flush=True)


if __name__ == "__main__":
    import multiprocessing as mp

    obstacles()
    geometry()
    guard()
    with mp.get_context("fork").Pool(7) as pool:
        pool.map(test, CORNERS)
