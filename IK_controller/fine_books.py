"""Book-only interlock. All collision meshes except the two finger links participate."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from IK_controller.Workspace_Scan import load_model

HERE = Path(__file__).resolve().parent
LINKS = ("base", "lift", "link1", "link2", "link3", "link4", "link5", "gripper")
SIZES = (0.016, 0.008, 0.004, 0.004, 0.004, 0.003, 0.003, 0.002)
PAD = 0.0005
CLEAR = 0.0006
P = C.c_void_p
D = C.c_double
I = C.c_int


@lru_cache(None)
def native():
    with TemporaryDirectory() as folder:
        lib = Path(folder) / "geometry.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "book_boxes.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        api = C.CDLL(str(lib))
    api.build_tree.argtypes = [P, I, D, P]
    api.build_tree.restype = P
    api.free_tree.argtypes = [P]
    api.free_tree.restype = None
    api.evaluate.argtypes = [P, I, I, I, P, P, P, I, P, P, D, P]
    api.evaluate.restype = None
    return api


class Shape:
    def __init__(self, points, size):
        self.api = native()
        xyz = np.ascontiguousarray(points, dtype="d").reshape(-1, 3, 3)
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("机械臂 STL 无效")
        n = I()
        self.ptr = self.api.build_tree(xyz.ctypes.data, len(xyz), size, C.byref(n))
        if not self.ptr:
            raise ValueError("机械臂碰撞盒拟合失败")
        self.count = n.value

    def __del__(self):
        if getattr(self, "ptr", None):
            self.api.free_tree(self.ptr)


@lru_cache(maxsize=1)
def fitted():
    _, _, _, points = load_model()
    return {k: Shape(points[k], s) for k, s in zip(LINKS, SIZES, strict=True)}


class BookGuard:
    def __init__(self, books):
        self.names = sorted(books)
        self.half = np.array(
            [
                [books[k]["width"] / 2, books[k]["depth"] / 2 + PAD, books[k]["height"] / 2]
                for k in self.names
            ],
            dtype="d",
        )
        self.shapes = fitted()
        self.counts = {k: v.count for k, v in self.shapes.items()}
        self.ptrs = (P * len(LINKS))(*(self.shapes[k].ptr for k in LINKS))

    def check(self, fk, world, target=None, book=None, travel=None, cutoff=0.01):
        poses = np.ascontiguousarray(np.stack([fk[k] for k in LINKS], axis=1), dtype="d")
        n = len(poses)
        fixed = np.ascontiguousarray([world[k] for k in self.names], dtype="d")
        t = self.names.index(target) if target is not None and book is not None else -1
        moving = np.ascontiguousarray(book if t >= 0 else np.zeros((n, 4, 4)), dtype="d").reshape(
            n, 4, 4
        )
        motion = (
            np.zeros((n, len(LINKS) + 1)) if travel is None else np.ascontiguousarray(travel, dtype="d")
        )
        if (
            poses.shape != (n, len(LINKS), 4, 4)
            or fixed.shape != (len(self.names), 4, 4)
            or motion.shape != (n, len(LINKS) + 1)
            or np.any(motion < 0)
            or not np.isfinite(cutoff)
            or not all(np.isfinite(a).all() for a in (poses, fixed, moving, motion, self.half))
        ):
            raise ValueError("无效的碰撞检查输入")
        result = np.empty((n, 3))
        native().evaluate(
            self.ptrs,
            len(LINKS),
            len(self.names),
            n,
            poses.ctypes.data,
            fixed.ctypes.data,
            self.half.ctypes.data,
            t,
            moving.ctypes.data,
            motion.ctypes.data,
            cutoff,
            result.ctypes.data,
        )
        return result
