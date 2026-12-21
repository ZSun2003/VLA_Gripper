"""Conservative interval proof for linear joint samples and rigid-pose SLERP."""

import numpy as np
from scipy.spatial.transform import Rotation
from .fine_books import LINKS, CLEAR


def lever_matrix(ordered, ext):
    # Each revolute joint displaces every downstream point by at most
    # its angular travel times a bound on the distance from its axis.
    lever = np.zeros((len(LINKS), 7))
    for i, k in enumerate(LINKS[1:], start=1):
        assert ordered[i - 1]["child"] == k
        c, h = ext[k]
        arm = float(np.linalg.norm(np.abs(c) + h)) + 2e-6
        for j in range(i - 1, 0, -1):
            lever[i, j] = arm
            arm += np.linalg.norm(ordered[j]["origin"][:3, 3])
        lever[i, 0] = 1.0
    return lever


def certify(guard, fk, world, lever, name, q, poses, clearance=CLEAR, max_depth=12):
    if len(q) < 2 or len(q) != len(poses):
        raise ValueError("路径不完整")
    if np.max(abs(poses[:, 3, :] - [0.0, 0.0, 0.0, 1.0])) > 1e-7:
        raise ValueError("齐次变换无效")
    r = poses[:, :3, :3]
    if np.max(abs(r.transpose(0, 2, 1) @ r - np.eye(3))) > 1e-5 or np.min(np.linalg.det(r)) < 0.99999:
        raise ValueError("非法旋转")
    radius = np.linalg.norm(guard.half[guard.names.index(name)] * [1.0, 1.0, 2.0])
    points = guard.check(fk(q), world, name, poses, cutoff=0.04)
    i = int(np.argmin(points[:, 0]))
    stats = dict(
        sample_mm=round(float(points[i, 0]) * 1000, 5),
        sample_index=i,
        link=LINKS[int(points[i, 1])] if points[i, 1] >= 0 else None,
        book=guard.names[int(points[i, 2])] if points[i, 2] >= 0 else None,
        intervals=len(q) - 1,
        checks=0,
        subdivisions=0,
    )
    if points[i, 0] < clearance:
        return dict(stats, ok=False, unsafe_at=i)
    # Midpoint test with a separate displacement bound for each solid, then
    # bisect only the intervals whose separation has not yet been certified.
    ix = np.arange(len(q) - 1)
    s = np.zeros(len(ix))
    span = 1.0
    delta = np.diff(q, axis=0)
    trans = np.diff(poses[:, :3, 3], axis=0)
    omega = Rotation.from_matrix(r[:-1].transpose(0, 2, 1) @ r[1:]).as_rotvec()
    disp = np.column_stack(
        (
            abs(delta[:, :7]) @ lever.T,
            np.linalg.norm(trans, axis=1) + radius * np.linalg.norm(omega, axis=1),
        )
    )
    for depth in range(max_depth + 1):
        u = s + span * 0.5
        joint = q[ix] + u[:, None] * delta[ix]
        pose = poses[ix].copy()
        pose[:, :3, 3] = poses[ix, :3, 3] + u[:, None] * trans[ix]
        pose[:, :3, :3] = r[ix] @ Rotation.from_rotvec(omega[ix] * u[:, None]).as_matrix()
        bound = disp[ix] * span * 0.5 + 2.0e-7
        b = guard.check(fk(joint), world, name, pose, bound, cutoff=clearance)
        stats["checks"] += len(ix)
        unresolved = b[:, 0] < clearance
        if not np.any(unresolved):
            return dict(stats, ok=True, depth=depth, certified_mm=round(clearance * 1000, 5))
        if depth == max_depth:
            j = np.argmin(b[:, 0])
            return dict(
                stats,
                ok=False,
                unsafe_at=float(ix[j] + u[j]),
                link=LINKS[int(b[j, 1])],
                book=guard.names[int(b[j, 2])],
            )
        ix = ix[unresolved]
        s = s[unresolved]
        span *= 0.5
        stats["subdivisions"] += len(ix)
        ix = np.repeat(ix, 2)
        s = np.column_stack((s, s + span)).ravel()
    raise RuntimeError("碰撞检查异常")
