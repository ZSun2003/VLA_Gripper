"""Construct and verify corner reaches, including the extraction and the return with a rigid book."""

import numpy as np
from itertools import product
from .corners import key, ik, pull, CORNERS
from .repair import geometry, guard, obstacles, OUT
from .clearance import centers
from IK_controller.fine_books import BookGuard, Shape, native, P
from IK_controller.Workspace_Scan import joint_motion
import math

PI = math.pi


def boxshape(half):
    x, y, z = half
    return Shape([[-x, -y, -z], [x, y, z], [x, -y, z]], 3.0)


class Check:
    def __init__(self, n):
        self.k = k = key(n)
        self.g = g = geometry()
        self.book = b = g.books[k]
        self.c = b["width"] / 2 - 0.0557
        self.o = self.c + 0.0015
        self.p = g.initial[k]
        self.fixed = dict(g.initial)
        self.walls = {}
        m = obstacles()
        for name in m.scene_boxes:
            if "structure" not in name:
                continue
            pose = m.scene_transforms[name].copy()
            half = m.scene_boxes[name][0]["half"]
            pose[2, 3] += 1.03 - half[2]
            self.fixed[name] = pose
            self.walls[name] = dict(width=2 * half[0], depth=2 * half[1] - 0.001, height=2 * half[2])
        self.gd = BookGuard(g.books | self.walls)
        hh = [
            [g.books[n][z] * 0.5 for z in ("width", "depth", "height")]
            if n in g.books
            else m.scene_boxes[n][0]["half"]
            for n in self.gd.names
            if n != k
        ]
        self.fixedP = np.ascontiguousarray([self.fixed[n] for n in self.gd.names if n != k], dtype=float)
        self.half = np.ascontiguousarray(hh, dtype=float)
        self.shape = boxshape(np.array([b["width"], b["depth"], b["height"]]) * 0.5)
        self.ptrs = (P * 1)(self.shape.ptr)
        self.corner = {
            k: box[0]["center"] + np.array(list(product([-1, 1], repeat=3))) * box[0]["half"]
            for k, box in m.coarse_arm_boxes.items()
            if k != "base"
        }

    def bookgap(self, p, cap=0.005):
        a = np.ascontiguousarray(centers(p, self.book), dtype=float)
        off = np.zeros((len(a), 2))
        result = np.zeros((len(a), 3))
        native().evaluate(
            self.ptrs,
            1,
            len(self.half),
            len(a),
            a.ctypes.data,
            self.fixedP.ctypes.data,
            self.half.ctypes.data,
            -1,
            None,
            off.ctypes.data,
            cap,
            result.ctypes.data,
        )
        return result[:, 0]

    def radius(self, f, q):
        for i in [7, 8]:
            j = self.g.ordered[i]
            f[j["child"]] = f["gripper"] @ j["origin"] @ joint_motion(j, q[:, i])
        out = np.zeros(len(q))
        for k, p in self.corner.items():
            a = (f[k][:, :2, :3] @ p.T) + f[k][:, :2, 3:4]
            out = np.maximum(out, (a[:, 0] ** 2 + a[:, 1] ** 2).max(1))
        return np.sqrt(out)

    def gap(self, q, p=None, cap=0.01):
        f = self.g.fk(q)
        r = self.gd.check(f, self.fixed, self.k, p, cutoff=cap)
        return r[:, 0]


def solve_grasp(ch, data, d, approach=False):
    a, dy, z, s, e, b, turn, side, lift, rate = np.moveaxis(data, -1, 0)
    G, p = pull(int(ch.k[-3:]), data, d, 0 if approach else turn, 0 if approach else side, lift)
    q, ok = ik(G, e + d * rate, b, ch.o if approach else ch.c)
    return q, ok, p


def unwrap(q):
    for j in (1, 6):
        t = np.unwrap(q[:, j])
        if max(t) > 2 * PI:
            t = t - 2 * PI
        if min(t) < -2 * PI:
            t = t + 2 * PI
        q[:, j] = t
    return q


def candidates(n, src="_both", count=600, verbose=False):
    ch = Check(n)
    path = OUT / (ch.k + src + ".npy")
    if not path.exists():
        return []
    data = np.load(path)
    # Prefer a wide finger contact and small pitch. Both pads remain parallel.
    cost = (
        abs(data[:, 0]) / 90
        + abs(data[:, 1] - 0.032) * 9
        + np.maximum(0, data[:, 2] - ch.book["height"] + 0.008) * 6
    )
    data = data[np.argsort(cost)]
    if len(data) > count:
        rng = np.random.default_rng(491)
        data = np.vstack(
            [data[: count // 3], data[rng.choice(len(data), count * 2 // 3, replace=False)]]
        )
    start = len(data)
    events = []
    for approach, dd in [(False, np.linspace(0, 0.24, 49)), (True, np.linspace(0.01, 0.095, 20))]:
        for d in dd:
            if not len(data):
                break
            q, good, p = solve_grasp(ch, data, d, approach)
            gap = ch.gap(q, p if not approach else None, 0.004)
            good &= gap > 0.0015
            if d and not approach:
                good &= ch.bookgap(p) > -1e-7
            data = data[good]
            events.append(len(data))
    passed = []
    for row in data[:120]:
        pre, vi, _ = solve_grasp(ch, row, np.linspace(0.095, 0, 45), True)
        post, vo, p = solve_grasp(ch, row, np.linspace(0, 0.24, 121))
        q = unwrap(np.vstack([pre, post]))
        if not vi.all() or not vo.all() or abs(np.diff(q, axis=0)).max() > 0.32:
            continue
        d = ch.gap(q, np.concatenate([np.broadcast_to(ch.p, (len(pre), 4, 4)), p]), 0.005)
        if np.min(d) < 0.0011:
            continue
        passed.append(row)
    print(
        n,
        start,
        "after filters",
        len(data),
        "ready",
        len(passed),
        ("sample", np.round(passed[0], 3)) if passed else events[::5],
        flush=True,
    )
    np.save(OUT / (ch.k + "_ready.npy"), np.array(passed))
    return passed


def checkpass(n):
    return len(candidates(n))


if __name__ == "__main__":
    import multiprocessing as mp

    obstacles()
    guard()
    geometry()
    with mp.get_context("fork").Pool(7) as pool:
        pool.map(checkpass, CORNERS)


class Pads:
    """Additional clearance constraint for the empty-hand approach to the slot."""

    def __init__(self, ch):
        m = obstacles()
        self.parts = []
        self.fixed = np.ascontiguousarray(list(ch.fixed.values()), dtype=float)
        self.half = np.ascontiguousarray([m.scene_boxes[k][0]["half"] for k in ch.fixed], dtype=float)
        self.model = ch.g
        for i in (7, 8):
            j = ch.g.ordered[i]
            for box in m.arm_boxes[j["child"]]:
                self.parts.append((i, j, box["center"], boxshape(box["half"])))
        self.ptrs = (P * len(self.parts))(*(s.ptr for i, j, b, s in self.parts))

    def gap(self, f, q):
        mats = []
        for i, j, b, s in self.parts:
            a = f["gripper"] @ j["origin"] @ joint_motion(j, q[:, i])
            a[:, :3, 3] += a[:, :3, :3] @ b
            mats.append(a)
        pos = np.ascontiguousarray(np.stack(mats, axis=1), dtype=float)
        off = np.zeros((len(q), len(mats) + 1))
        result = np.zeros((len(q), 3))
        native().evaluate(
            self.ptrs,
            len(self.parts),
            len(self.half),
            len(q),
            pos.ctypes.data,
            self.fixed.ctypes.data,
            self.half.ctypes.data,
            -1,
            None,
            off.ctypes.data,
            0.003,
            result.ctypes.data,
        )
        return result[:, 0]
