"""Analytic seven-axis IK for inclined grasps close to a shelf corner."""

import numpy as np
from .repair import geometry, guard, OUT
from numpy import sin, cos, arctan2, pi, hypot, sqrt

CORNERS = (1, 12, 14, 25, 26, 35, 36, 50, 60, 95)


def wrap(x):
    return (x + pi) % (2 * pi) - pi


def ik(goal, elbow, branch=1, finger=0.0):
    # Remove the last tool offset. Its wrist centre has a constant 0.25 mm
    # local Y offset from the plane of the arm. Both yaw branches are admissible.
    R = goal[..., :3, :3]
    wrist = goal[..., :3, 3] - 0.0335 * R[..., 2]
    x, y, z = np.moveaxis(wrist, -1, 0)
    rho = hypot(x, y)
    yaw = (
        arctan2(y, x)
        - branch * np.arcsin(0.00025 / np.maximum(rho, 0.00025))
        + np.where(np.asarray(branch) > 0, 0, pi)
    )
    X = cos(yaw) * R[..., 0, 2] + sin(yaw) * R[..., 1, 2]
    Y = -sin(yaw) * R[..., 0, 2] + cos(yaw) * R[..., 1, 2]
    Z = R[..., 2, 2]
    S = arctan2(X, Z)
    f = arctan2(-Y, hypot(X, Z))
    u = cos(yaw) * R[..., 0, 0] + sin(yaw) * R[..., 1, 0]
    v = -sin(yaw) * R[..., 0, 0] + cos(yaw) * R[..., 1, 0]
    w = R[..., 2, 0]
    roll = arctan2(sin(f) * (sin(S) * u + cos(S) * w) + cos(f) * v, cos(S) * u - sin(S) * w)
    dx = cos(yaw) * x + sin(yaw) * y - 0.02 - 0.087 * sin(S) - 0.0005 * cos(S)
    dz = z - 1.2159 - 0.087 * cos(S) + 0.0005 * sin(S)
    a = 0.236 + 0.228 * cos(elbow) + 0.07274613392 * sin(elbow)
    b = 0.228 * sin(elbow) - 0.07274613392 * cos(elbow)
    rem = a * a + b * b - dx * dx
    vz = sqrt(np.maximum(0, rem))
    shoulder = wrap(arctan2(dx, vz) - arctan2(b, a))
    lift = dz - vz
    pitch = wrap(S - shoulder - elbow)
    q = np.stack(
        np.broadcast_arrays(lift, wrap(yaw), shoulder, elbow, pitch, f, roll, finger, finger), axis=-1
    )
    bounds = geometry().bounds
    ok = (
        (rem >= 0)
        & (rho > 0.00025)
        & np.all((q >= bounds[:, 0] - 1e-8) & (q <= bounds[:, 1] + 1e-8), axis=-1)
    )
    return q, ok


def grasp(angle, depth, height, side=1):
    a = np.radians(angle)
    G = np.broadcast_to(np.eye(4), np.broadcast(a, depth, height, side).shape + (4, 4)).copy()
    G[..., 0, 0] = 0
    G[..., 0, 1] = -np.asarray(side)
    G[..., 1, 0] = -sin(a) * side
    G[..., 2, 0] = -cos(a) * side
    G[..., 1, 1] = 0
    G[..., 1, 2] = cos(a)
    G[..., 2, 2] = -sin(a)
    G[..., 1, 3] = -0.1 + depth - 0.1539 * cos(a)
    G[..., 2, 3] = height + 0.1539 * sin(a)
    return G


def key(n):
    return f"object_{n:03}"


def sample(n, num=500000, seed=51):
    g = geometry()
    gd = guard()
    k = key(n)
    p = g.initial[k]
    b = g.books[k]
    rng = np.random.default_rng(seed)
    a = rng.uniform(-50, 65, num)
    dy = rng.uniform(-0.017, 0.038, num)
    z = b["height"] + rng.uniform(-0.065, 0.035, num)
    side = rng.choice([-1, 1], num)
    e = rng.uniform(-1.045, 3.14, num)
    branch = rng.choice([-1, 1], num)
    # Require at least a 10 x 12 mm rectangle inside both finger pads on the book.
    fit = np.zeros(num, dtype=bool)
    for u, v in [
        (0.009, 0.009),
        (0.009, 0.019),
        (0.018, 0.01),
        (0.02, 0.029),
        (0.033, 0.045),
        (0.009, 0.046),
        (0.037, 0.012),
    ]:
        y = u - dy
        h = b["height"] - v - z
        fit |= (abs(y * cos(np.radians(a)) - h * sin(np.radians(a))) < 0.045) & (
            abs(y * sin(np.radians(a)) + h * cos(np.radians(a))) < 0.029
        )
    info = np.stack([a, dy, z, side, e, branch], axis=1)
    q, ok = ik(p @ grasp(a, dy, z, side), e, branch, b["width"] * 0.5 - 0.0557)
    ids = np.flatnonzero(fit & ok)
    count = len(ids)
    ds = []
    for start in range(0, count, 3000):
        ds.append(gd.check(g.fk(q[ids[start : start + 3000]]), g.initial, cutoff=0.012)[:, 0])
    gaps = np.concatenate(ds) if ds else np.array([])
    ids = ids[gaps > 0.002]
    data = info[ids]
    print(
        n,
        count,
        len(ids),
        (
            "height",
            np.round(data[:, 2].min(), 3),
            np.round(data[:, 2].max(), 3),
            "angle",
            np.round(data[:, 0].min(), 1),
            np.round(data[:, 0].max(), 1),
        )
        if len(data)
        else "",
        flush=True,
    )
    np.save(OUT / (k + "_grasp.npy"), data)
    return data


if __name__ == "__main__":
    import multiprocessing as mp

    geometry()
    guard()
    with mp.get_context("fork").Pool(5) as pool:
        pool.map(sample, CORNERS)


def pull(n, data, d, turn=0.0, side=0.0, lift=0.02):
    # Keep the rear in its own slot as the spine moves toward open space.
    g = geometry()
    p = g.initial[key(n)]
    direct = -np.sign(p[:2, 3] @ p[:2, 0])
    a, dy, z, s, e, b = np.moveaxis(data[..., :6], -1, 0)
    u = np.clip(d / 0.24, 0, 1)
    v = np.minimum(1.0, d / 0.10)
    angle = np.radians(turn) * u * direct
    dx = side * direct * v + np.clip(d - 0.1, -0.1, 0.1) * sin(angle)
    off = np.broadcast_to(np.eye(4), np.broadcast(dx, angle, lift, d).shape + (4, 4)).copy()
    off[..., 0, 0] = off[..., 1, 1] = cos(angle)
    off[..., 0, 1] = -sin(angle)
    off[..., 1, 0] = sin(angle)
    off[..., 0, 3] = dx
    off[..., 1, 3] = -d
    off[..., 2, 3] = lift * np.minimum(d / (0.059 if n == 60 else 0.078), 1.0)
    world = p @ off
    G = world @ grasp(a, dy, z, s)
    return G, world


def select(n, data, stage="pull"):
    g = geometry()
    k = key(n)
    b = g.books[k]
    a, dy, z, s, e, branch = data[:, :6].T
    out = []
    for d in (
        [0.015, 0.035, 0.065, 0.095, 0.125, 0.16, 0.20, 0.24]
        if stage == "pull"
        else [0.012, 0.025, 0.05, 0.075, 0.095]
    ):
        if not len(data):
            break
        a, dy, z, s, e, branch, turn, side, lift, rate = data.T
        G, p = pull(n, data, d, turn if stage == "pull" else 0.0, side if stage == "pull" else 0.0, lift)
        q, ok = ik(G, e + d * rate, branch, b["width"] * 0.5 - 0.0557)
        idx = np.where(ok)[0]
        mask = np.zeros(len(data), bool)
        for j in range(0, len(idx), 3000):
            ids = idx[j : j + 3000]
            sep = guard().check(
                g.fk(q[ids]), g.initial, k, p[ids] if stage == "pull" else None, cutoff=0.003
            )
            mask[ids] = sep[:, 0] > 0.002
        data = data[mask]
        out.append(len(data))
    return data, out


def screen(n, seed=41, limit=30000):
    g = geometry()
    k = key(n)
    b = g.books[k]
    orig = np.load(OUT / (k + "_grasp.npy"))
    if not len(orig):
        return
    rng = np.random.default_rng(seed)
    data = orig[rng.choice(len(orig), limit)]
    # Bias toward low displacements for emerging through narrow gaps.
    turn = rng.choice([0.0, 0.0, 4.0, 8.0, 12.0, 15.0, 18.0, 20.0], limit)
    side = rng.choice([0.0, 0.001, 0.002, 0.004, 0.007], limit)
    lift = rng.uniform(0.008, min(0.047, 0.343 - b["height"]), limit)
    rate = rng.uniform(-4.5, 4.5, limit)
    params = np.column_stack([data, turn, side, lift, rate])
    pre, npre = select(n, params, "approach")
    post, npost = select(n, params)
    both, nboth = select(n, post, "approach")
    print(n, "in", npre, "out", npost, "both", nboth, flush=True)
    np.save(OUT / (k + "_both.npy"), both)
    np.save(OUT / (k + "_post.npy"), post)
