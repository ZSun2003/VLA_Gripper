"""Compose the certified empty-hand prefix with the unmodified, verified grasp."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .demo_rules import EDGE
from .tracks import HERE, Track, check, sha

SHIFT_SHA256 = "461abc6f23a234b32dfc3b7e20edd8ccadf190f87df8b392d0b67cd198fdd528"


def load_shift(prev):
    src, dst = EDGE.split("-")
    path = HERE / "demo_shift.npz"
    check(prev.key == src and sha(path) == SHIFT_SHA256, "微调轨迹校验失败")
    dest = Track(dst)
    with np.load(path, allow_pickle=False) as data:
        q, t = data["q"], data["t"]
    i = dest.aim
    check(
        np.array_equal(prev.q[prev.aim], q[0]) and np.array_equal(dest.q[i], q[-1]),
        "停靠姿态变更",
    )
    dest.t = np.r_[t[:-1], t[-1] + (dest.t[i:] - dest.stop)]
    dest.q = np.vstack((q[:-1], dest.q[i:]))
    dest.poses = np.concatenate(
        (np.tile(dest.poses[0], (len(q) - 1, 1, 1)), dest.poses[i:])
    )
    dest.stages = np.r_[np.full(len(q) - 1, -1, dtype=np.int8), dest.stages[i:]]
    dest.key, dest.aim, dest.stop, dest.end = (
        EDGE,
        len(q) - 1,
        float(t[-1]),
        float(dest.t[-1]),
    )
    dest.rotation = Slerp(dest.t, Rotation.from_matrix(dest.poses[:, :3, :3]))
    dest.info = dict(
        dest.info, frames=len(dest.t), source=src, prefix_hash=SHIFT_SHA256
    )
    return dest
