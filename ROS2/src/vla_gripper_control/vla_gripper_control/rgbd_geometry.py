from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class Plane:
    normal: np.ndarray
    offset: float
    center: np.ndarray
    count: int
    rms: float


def project(point, intrinsics):
    point = np.asarray(point, dtype=float)
    if point[2] <= 0.0:
        raise ValueError("目标位于相机后方")
    return np.array([
        intrinsics.fx * point[0] / point[2] + intrinsics.cx,
        intrinsics.fy * point[1] / point[2] + intrinsics.cy,
    ])


def points_from_depth(depth, intrinsics, mask):
    depth = np.asarray(depth)
    mask = np.asarray(mask, dtype=bool)
    if depth.shape != mask.shape:
        raise ValueError("深度图和掩码尺寸不一致")
    rows, columns = np.nonzero(mask)
    values = depth[rows, columns].astype(float)
    valid = np.isfinite(values) & (values > 0.02) & (values < 10.0)
    rows, columns, values = rows[valid], columns[valid], values[valid]
    points = np.column_stack((
        (columns - intrinsics.cx) * values / intrinsics.fx,
        (rows - intrinsics.cy) * values / intrinsics.fy,
        values,
    ))
    return points


def fit_plane(points, threshold=0.003, iterations=200, seed=42):
    points = np.asarray(points, dtype=float)
    if len(points) < 30:
        raise ValueError(f"平面点云不足: {len(points)}")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm
        offset = -float(normal @ sample[0])
        distances = np.abs(points @ normal + offset)
        inliers = distances < threshold
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, inliers)
    if best is None or best[0] < 30:
        raise ValueError("无法从点云拟合稳定平面")
    inliers = points[best[1]]
    center = inliers.mean(axis=0)
    _, _, vectors = np.linalg.svd(inliers - center, full_matrices=False)
    normal = vectors[-1]
    normal /= np.linalg.norm(normal)
    if normal @ center > 0.0:
        normal = -normal
    offset = -float(normal @ center)
    distances = np.abs(inliers @ normal + offset)
    final = inliers[distances < threshold]
    if len(final) < 30:
        raise ValueError("平面内点不足")
    center = final.mean(axis=0)
    offset = -float(normal @ center)
    rms = float(np.sqrt(np.mean((final @ normal + offset) ** 2)))
    return Plane(normal, offset, center, len(final), rms)


def align_plane(plane, reference_normal):
    if plane.normal @ reference_normal < 0.0:
        plane.normal = -plane.normal
        plane.offset = -plane.offset
    return plane


def measure_book(depth, intrinsics, spine_mask, back_mask, front_mask, vertical_hint):
    spine = fit_plane(points_from_depth(depth, intrinsics, spine_mask))
    back = align_plane(fit_plane(points_from_depth(depth, intrinsics, back_mask)), spine.normal)
    front = align_plane(fit_plane(points_from_depth(depth, intrinsics, front_mask)), spine.normal)
    if back.normal @ spine.normal < 0.95 or front.normal @ spine.normal < 0.90:
        raise ValueError("书脊、书架前表面和后板平面不平行")
    away = -spine.normal
    length = float((back.center - spine.center) @ away)
    setback = float((spine.center - front.center) @ away)
    if not 0.05 <= length <= 0.8:
        raise ValueError(f"书长度测量异常: {length:.4f} m")
    vertical = np.asarray(vertical_hint, dtype=float)
    vertical = vertical - away * float(vertical @ away)
    norm = np.linalg.norm(vertical)
    if norm < 1e-6:
        raise ValueError("高度方向与书脊平面法线重合")
    vertical /= norm
    spine_points = points_from_depth(depth, intrinsics, spine_mask)
    inliers = spine_points[np.abs(spine_points @ spine.normal + spine.offset) < 0.003]
    heights = inliers @ vertical
    lower, upper = np.percentile(heights, [0.5, 99.5])
    height = float(upper - lower)
    if not 0.02 <= height <= 0.8:
        raise ValueError(f"书高度测量异常: {height:.4f} m")
    center = spine.center + 0.5 * length * away
    center += (0.5 * (lower + upper) - float(center @ vertical)) * vertical
    return {
        "position": center,
        "spine_position": spine.center,
        "length": length,
        "height": height,
        "setback": setback,
        "spine_points": spine.count,
        "back_points": back.count,
        "front_points": front.count,
        "plane_rms": max(spine.rms, back.rms, front.rms),
        "spine_normal": spine.normal,
    }
