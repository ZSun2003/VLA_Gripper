from pathlib import Path
import argparse
import itertools
import gzip
import json
import math
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = ROOT / "Gripper_models" / "vla_gripper_arm.urdf"
SCAN_JOINTS = ["lift_joint", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint"]
FINGER_CONTACT_Z_M = 0.0


def rpy_matrix(rpy):
    r, p, y = np.fromstring(rpy, sep=" ") if isinstance(rpy, str) else np.asarray(rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def parse_origin(element):
    xyz = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
    transform = np.eye(4)
    transform[:3, :3] = rpy_matrix(element.get("rpy", "0 0 0"))
    transform[:3, 3] = xyz
    return transform


def mesh_bounds(path):
    data = Path(path).read_bytes()
    points = []
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + count * 50 == len(data):
            vertices = np.empty((count * 3, 3), dtype=np.float32)
            for i in range(count):
                offset = 84 + i * 50 + 12
                for j in range(3):
                    vertices[i * 3 + j] = struct.unpack_from("<3f", data, offset + j * 12)
            points = vertices
    if len(points) == 0:
        for line in data.decode("ascii", errors="ignore").splitlines():
            fields = line.split()
            if len(fields) == 4 and fields[0] == "vertex":
                points.append([float(value) for value in fields[1:]])
        points = np.asarray(points, dtype=float)
    if len(points) == 0:
        raise RuntimeError(f"无法读取 STL: {path}")
    return points.min(axis=0), points.max(axis=0), points


def load_joint_chain(root=None):
    """Read only the URDF joint graph for FK and IK, without opening CAD files."""
    if root is None:
        root = ET.parse(URDF_PATH).getroot()
    joints = {}
    children = {}
    for element in root.findall("joint"):
        name = element.get("name")
        parent = element.find("parent").get("link")
        child = element.find("child").get("link")
        axis_element = element.find("axis")
        axis = np.fromstring(axis_element.get("xyz", "1 0 0"), sep=" ") if axis_element is not None else np.zeros(3)
        limit = element.find("limit")
        joints[name] = {
            "name": name,
            "kind": element.get("type"),
            "parent": parent,
            "child": child,
            "origin": parse_origin(element.find("origin")),
            "axis": axis,
            "lower": float(limit.get("lower")) if limit is not None else -np.inf,
            "upper": float(limit.get("upper")) if limit is not None else np.inf,
        }
        children.setdefault(parent, []).append(name)
    ordered = []
    queue = ["base"]
    while queue:
        parent = queue.pop(0)
        for name in children.get(parent, []):
            ordered.append(joints[name])
            queue.append(joints[name]["child"])
    return joints, ordered


def load_model():
    """Collision checks require all of the link meshes."""
    root = ET.parse(URDF_PATH).getroot()
    joints, ordered = load_joint_chain(root)
    link_paths = {}
    bounds = {}
    point_sets = {}
    for link in root.findall("link"):
        name = link.get("name")
        mesh = link.find("collision/geometry/mesh")
        if mesh is None:
            mesh = link.find("visual/geometry/mesh")
        if mesh is not None:
            link_paths[name] = (URDF_PATH.parent / mesh.get("filename")).resolve()
            lower, upper, points = mesh_bounds(link_paths[name])
            bounds[name] = (lower, upper)
            point_sets[name] = points
    return joints, ordered, bounds, point_sets


def grasp_offset(joints, bounds=None):
    center = np.zeros(3)
    positions = []
    for name in ("finger_left_joint", "finger_right_joint"):
        origin = joints[name]["origin"]
        positions.append(origin[:3, 3] + origin[:3, :3] @ center)
    return 0.5 * (positions[0] + positions[1])


def fit_boxes(bounds, point_sets):
    result = {}
    root = ET.parse(URDF_PATH).getroot()
    for name, (lower, upper) in bounds.items():
        if name in ("finger_left", "finger_right"):
            link = root.find(f"./link[@name='{name}']")
            result[name] = [
                {
                    "center": parse_origin(collision.find("origin"))[:3, 3],
                    "half": np.fromstring(collision.find("geometry/box").get("size"), sep=" ") / 2.0,
                }
                for collision in link.findall("collision")
            ]
            continue
        if name in ("gripper", "link3", "link4", "link5"):
            parts = 16
        else:
            parts = 1
        size = upper - lower
        axis = 2 if name in ("finger_left", "finger_right") else int(np.argmax(size))
        boxes = []
        points = point_sets[name]
        triangles = points.reshape((-1, 3, 3))
        triangle_lower = triangles[:, :, axis].min(axis=1)
        triangle_upper = triangles[:, :, axis].max(axis=1)
        for index in range(parts):
            slice_lower = lower[axis] + size[axis] * index / parts
            slice_upper = lower[axis] + size[axis] * (index + 1) / parts
            if parts == 1:
                part_lower, part_upper = lower.copy(), upper.copy()
            else:
                mask = (triangle_upper >= slice_lower) & (triangle_lower <= slice_upper)
                selected = triangles[mask].reshape((-1, 3))
                if len(selected) == 0:
                    continue
                part_lower, part_upper = selected.min(axis=0), selected.max(axis=0)
            boxes.append({"center": 0.5 * (part_lower + part_upper), "half": 0.5 * (part_upper - part_lower)})
        result[name] = boxes
    return result


def joint_motion(joint, values):
    count = len(values)
    axis = joint["axis"]
    if count == 1:
        transform = np.eye(4)
        if joint["kind"] in ("revolute", "continuous"):
            unit = axis / np.linalg.norm(axis)
            x, y, z = unit
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
            transform[:3, :3] = (
                np.eye(3) + np.sin(values[0]) * cross
                + (1 - np.cos(values[0])) * (cross @ cross)
            )
        elif joint["kind"] == "prismatic":
            transform[:3, 3] = values[0] * axis
        return transform[None, :, :]
    transform = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    if joint["kind"] in ("revolute", "continuous"):
        axis = axis / np.linalg.norm(axis)
        x, y, z = axis
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
        sine = np.sin(values)
        cosine = np.cos(values)
        rotation = np.eye(3)[None, :, :] + sine[:, None, None] * cross + (1 - cosine)[:, None, None] * (cross @ cross)
        transform[:, :3, :3] = rotation
    elif joint["kind"] == "prismatic":
        transform[:, :3, 3] = values[:, None] * axis
    return transform


def forward_kinematics(q, ordered):
    count = len(q)
    if count == 1:
        single = {"base": np.eye(4)}
        for index, joint in enumerate(ordered):
            values = q[:, index] if joint["name"] in SCAN_JOINTS else np.zeros(1)
            single[joint["child"]] = single[joint["parent"]] @ joint["origin"] @ joint_motion(joint, values)[0]
        return {name: value[None, :, :] for name, value in single.items()}
    transforms = {"base": np.broadcast_to(np.eye(4), (count, 4, 4)).copy()}
    for index, joint in enumerate(ordered):
        values = q[:, index] if joint["name"] in SCAN_JOINTS else np.zeros(count)
        origin = np.broadcast_to(joint["origin"], (count, 4, 4))
        transforms[joint["child"]] = transforms[joint["parent"]] @ origin @ joint_motion(joint, values)
    return transforms


def box_clearance(t0, t1, box0, box1):
    axes0 = [t0[:, :3, index] for index in range(3)]
    axes1 = [t1[:, :3, index] for index in range(3)]
    center0 = t0[:, :3, :3] @ box0["center"] + t0[:, :3, 3]
    center1 = t1[:, :3, :3] @ box1["center"] + t1[:, :3, 3]
    delta = center1 - center0
    half0 = box0["half"]
    half1 = box1["half"]
    axes = axes0 + axes1
    axes.extend(np.cross(a, b) for a in axes0 for b in axes1)
    clearance = np.full(len(t0), -np.inf)
    for axis in axes:
        norm = np.linalg.norm(axis, axis=1)
        valid = norm > 1e-12
        if not np.any(valid):
            continue
        unit = axis[valid] / norm[valid, None]
        distance = np.abs(np.sum(delta[valid] * unit, axis=1))
        radius0 = sum(half0[index] * np.abs(np.sum(axes0[index][valid] * unit, axis=1)) for index in range(3))
        radius1 = sum(half1[index] * np.abs(np.sum(axes1[index][valid] * unit, axis=1)) for index in range(3))
        gap = distance - radius0 - radius1
        clearance[valid] = np.maximum(clearance[valid], gap)
    return clearance


def box_world_bounds(transform, box):
    center = transform[:, :3, :3] @ box["center"] + transform[:, :3, 3]
    extent = np.einsum("nij,j->ni", np.abs(transform[:, :3, :3]), box["half"])
    return center - extent, center + extent


def collision_metrics(transforms, boxes, pairs):
    count = len(next(iter(transforms.values())))
    minimum = np.full(count, np.inf)
    bounds = {
        name: [box_world_bounds(transforms[name], box) for box in boxes[name]]
        for name in {name for pair in pairs for name in pair}
    }
    broad_bounds = {
        name: (
            np.min(np.stack([bound[0] for bound in boxes_bounds]), axis=0),
            np.max(np.stack([bound[1] for bound in boxes_bounds]), axis=0),
        )
        for name, boxes_bounds in bounds.items()
    }
    for name0, name1 in pairs:
        broad_lower0, broad_upper0 = broad_bounds[name0]
        broad_lower1, broad_upper1 = broad_bounds[name1]
        overlapping = np.all(
            (broad_lower0 <= broad_upper1 + 1e-12) & (broad_lower1 <= broad_upper0 + 1e-12), axis=1,
        )
        if not np.any(overlapping):
            continue
        for index0, box0 in enumerate(boxes[name0]):
            lower0, upper0 = bounds[name0][index0]
            for index1, box1 in enumerate(boxes[name1]):
                lower1, upper1 = bounds[name1][index1]
                overlapping = np.all(
                    (lower0 <= upper1 + 1e-12) & (lower1 <= upper0 + 1e-12), axis=1,
                )
                if not np.any(overlapping):
                    continue
                clearance = np.full(count, np.inf)
                clearance[overlapping] = box_clearance(
                    transforms[name0][overlapping], transforms[name1][overlapping], box0, box1,
                )
                clearance[np.isneginf(clearance)] = np.inf
                minimum = np.minimum(minimum, clearance)
    return minimum


def bounds_summary(points):
    if len(points) == 0:
        return {"count": 0, "min": None, "max": None}
    return {"count": int(len(points)), "min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()}


def voxelize(data, voxel_size):
    points = data["grasp"]
    lower = np.floor(points.min(axis=0) / voxel_size) * voxel_size
    indices = np.floor((points - lower) / voxel_size).astype(np.int32)
    shape = indices.max(axis=0) + 1
    linear = np.ravel_multi_index(indices.T, shape)
    unique, counts = np.unique(linear, return_counts=True)
    result = {"counts": counts}
    for name, mask_name in (
        ("horizontal_counts", "horizontal"),
        ("downward_counts", "downward"),
        ("effective_counts", "effective"),
        ("reliable_counts", "reliable"),
    ):
        selected, selected_counts = np.unique(linear[data[mask_name]], return_counts=True)
        mapped = np.zeros(len(unique), dtype=np.int64)
        positions = np.searchsorted(unique, selected)
        mapped[positions] = selected_counts
        result[name] = mapped
    clearance = np.full(len(unique), np.inf)
    np.minimum.at(clearance, np.searchsorted(unique, linear), data["clearance"])
    result["min_clearance"] = clearance
    centers = lower + (np.column_stack(np.unravel_index(unique, shape)) + 0.5) * voxel_size
    dense = {
        "origin": lower,
        "shape": shape,
        "voxel_size": np.asarray(voxel_size),
        "unique_indices": unique,
        "centers": centers,
    }
    for name, values in result.items():
        dense[name] = values
        array = np.zeros(shape, dtype=np.float64)
        array.flat[unique] = values
        dense[name + "_dense"] = array
    reliability = np.divide(
        result["effective_counts"], counts, out=np.zeros_like(counts, dtype=float), where=counts > 0
    )
    dense["reliability"] = reliability
    dense["reliability_dense"] = np.divide(
        dense["effective_counts_dense"],
        dense["counts_dense"],
        out=np.full(shape, np.nan),
        where=dense["counts_dense"] > 0,
    )
    return dense


def write_ply(path, points, values=None, max_points=200000):
    rng = np.random.default_rng(123)
    if len(points) > max_points:
        selected = rng.choice(len(points), max_points, replace=False)
        points = points[selected]
        values = values[selected] if values is not None else None
    if values is None:
        values = np.zeros(len(points))
    values = np.clip(values, 0.0, 1.0)
    red = (255 * values).astype(int)
    blue = (255 * (1 - values)).astype(int)
    green = (255 * (1 - np.abs(values - 0.5) * 2)).astype(int)
    with open(path, "w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, np.column_stack((red, green, blue))):
            handle.write(f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} {color[0]} {color[1]} {color[2]}\n")


def save_source(output, data, voxels, config, summary):
    np.savez_compressed(output / "workspace_source.npz", **data)
    np.savez_compressed(output / "workspace_voxels.npz", **voxels)
    np.savez_compressed(output / "workspace_samples.npz", **data)
    sample_table = np.column_stack((
        data["grasp"], data["wrist"], data["pregrasp"], data["approach"], data["q"],
        data["clearance"], data["horizontal"], data["downward"], data["effective"], data["reliable"],
    ))
    sample_header = "grasp_x,grasp_y,grasp_z,wrist_x,wrist_y,wrist_z,pregrasp_x,pregrasp_y,pregrasp_z,approach_x,approach_y,approach_z," + ",".join(SCAN_JOINTS) + ",clearance_m,horizontal,downward,effective,reliable"
    with gzip.open(output / "sample_data.csv.gz", "wt", encoding="utf-8") as handle:
        np.savetxt(handle, sample_table, delimiter=",", header=sample_header, comments="", fmt="%.8g")
    with open(output / "voxel_data.csv", "w", encoding="utf-8") as handle:
        handle.write("x,y,z,samples,horizontal,downward,effective,reliable,reliability,min_clearance_m\n")
        for index, center in enumerate(voxels["centers"]):
            handle.write(
                f"{center[0]:.6f},{center[1]:.6f},{center[2]:.6f},"
                f"{voxels['counts'][index]},{voxels['horizontal_counts'][index]},"
                f"{voxels['downward_counts'][index]},{voxels['effective_counts'][index]},"
                f"{voxels['reliable_counts'][index]},{voxels['reliability'][index]:.8f},"
                f"{voxels['min_clearance'][index]:.8f}\n"
            )
    with open(output / "scan_config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
    with open(output / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with open(output / "README_DATA.txt", "w", encoding="utf-8") as handle:
        handle.write("Coordinate frame: base. Units: m and rad.\n")
        handle.write("workspace_source.npz and workspace_samples.npz contain all samples.\n")
        handle.write("q columns: " + ",".join(SCAN_JOINTS) + "\n")
        handle.write("pregrasp = grasp - 0.12 * approach; pregrasp is recorded, not IK/validated.\n")
        handle.write("Self-collision uses STL-oriented bounding boxes, SAT, and excludes parent-child pairs.\n")
        handle.write("effective = self-collision-free + horizontal approach within 45 degrees.\n")
        handle.write("reliable = effective + >=5 mm proxy clearance + >=5% joint-limit margin.\n")
        handle.write("workspace_voxels.npz contains sparse and dense voxel arrays.\n")
        handle.write("sample_data.csv.gz contains every sample in CSV columns.\n")
        handle.write("voxel_data.csv contains one row per occupied voxel for local plotting.\n")
        handle.write("pointcloud_full_workspace.png shows every geometric sample, colored by lift displacement.\n")
        handle.write("workspace_boundary_3d.png shows occupied voxels adjacent to the exterior, excluding enclosed internal voids.\n")
        handle.write("workspace_boundary.npz contains all boundary points; workspace_boundary.ply contains a display sample.\n")


def generate_full_workspace_plots(output, data, voxels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import deque

    plot_dir = output / "figures"
    plot_dir.mkdir(exist_ok=True)
    points = data["grasp"]
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    span = upper - lower
    padding = span * 0.02

    def format_axes(axis):
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_zlabel("Z (m)")
        axis.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
        axis.set_ylim(lower[1] - padding[1], upper[1] + padding[1])
        axis.set_zlim(lower[2] - padding[2], upper[2] + padding[2])
        axis.set_box_aspect(span)
        axis.view_init(elev=24, azim=-55)

    fig = plt.figure(figsize=(12, 10))
    axis = fig.add_subplot(111, projection="3d")
    image = axis.scatter(
        *points.T, c=data["q"][:, 0], s=0.35, alpha=0.35,
        cmap="turbo", vmin=0.0, vmax=0.5, linewidths=0,
    )
    fig.colorbar(image, ax=axis, label="Lift displacement (m)", pad=0.08, shrink=0.75)
    format_axes(axis)
    axis.set_title(f"Full geometric workspace — all {len(points):,} samples, including lift")
    fig.tight_layout()
    fig.savefig(plot_dir / "pointcloud_full_workspace.png", dpi=220)
    plt.close(fig)

    occupied = voxels["counts_dense"] > 0
    padded = np.pad(occupied, 1, constant_values=False)
    exterior = np.zeros_like(padded)
    start = (0, 0, 0)
    exterior[start] = True
    queue = deque([start])
    while queue:
        x, y, z = queue.popleft()
        for neighbor in ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z),
                         (x, y + 1, z), (x, y, z - 1), (x, y, z + 1)):
            nx, ny, nz = neighbor
            if (0 <= nx < padded.shape[0] and 0 <= ny < padded.shape[1]
                    and 0 <= nz < padded.shape[2] and not padded[neighbor]
                    and not exterior[neighbor]):
                exterior[neighbor] = True
                queue.append(neighbor)
    exterior = exterior[1:-1, 1:-1, 1:-1]
    adjacent_to_exterior = np.zeros_like(occupied)
    for axis_index in range(3):
        for shift in (-1, 1):
            source = [slice(None)] * 3
            target = [slice(None)] * 3
            if shift == 1:
                source[axis_index] = slice(0, -1)
                target[axis_index] = slice(1, None)
            else:
                source[axis_index] = slice(1, None)
                target[axis_index] = slice(0, -1)
            adjacent_to_exterior[tuple(target)] |= exterior[tuple(source)]
    boundary = occupied & adjacent_to_exterior
    voxel_size = float(voxels["voxel_size"])
    boundary_points = (
        voxels["origin"]
        + (np.column_stack(np.nonzero(boundary)) + 0.5) * voxel_size
    ).astype(np.float32)
    np.savez_compressed(
        output / "workspace_boundary.npz",
        centers=boundary_points,
        voxel_size=np.asarray(voxel_size),
        coordinate_frame="base",
        definition="Occupied voxels adjacent to the 6-connected exterior; internal enclosed voids excluded.",
    )
    write_ply(output / "workspace_boundary.ply", boundary_points)

    fig = plt.figure(figsize=(12, 10))
    axis = fig.add_subplot(111, projection="3d")
    image = axis.scatter(
        *boundary_points.T, c=boundary_points[:, 2], s=2.0, alpha=0.65,
        cmap="viridis", linewidths=0,
    )
    fig.colorbar(image, ax=axis, label="Boundary Z (m)", pad=0.08, shrink=0.75)
    format_axes(axis)
    axis.set_title(f"Full workspace outer boundary — {voxel_size * 1000:.0f} mm voxels, including lift")
    fig.tight_layout()
    fig.savefig(plot_dir / "workspace_boundary_3d.png", dpi=220)
    plt.close(fig)
    print(f"FULL_WORKSPACE_PLOTS_COMPLETE samples={len(points)} boundary_voxels={len(boundary_points)}", flush=True)


def generate_plots(output, data, voxels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output / "figures"
    plot_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(123)

    def selected(mask, limit=30000):
        indices = np.flatnonzero(mask)
        if len(indices) > limit:
            indices = rng.choice(indices, limit, replace=False)
        return indices

    views = [("geometric", np.ones(len(data["grasp"]), dtype=bool)), ("effective", data["effective"])]
    for name, mask in views:
        indices = selected(mask)
        fig = plt.figure(figsize=(10, 8))
        axis = fig.add_subplot(111, projection="3d")
        axis.scatter(*data["grasp"][indices].T, s=1, alpha=0.25)
        axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)"); axis.set_zlabel("Z (m)")
        axis.set_title(f"Workspace: {name}")
        fig.tight_layout(); fig.savefig(plot_dir / f"pointcloud_{name}.png", dpi=200); plt.close(fig)

    indices = selected(data["effective"])
    fig = plt.figure(figsize=(10, 8))
    axis = fig.add_subplot(111, projection="3d")
    image = axis.scatter(*data["grasp"][indices].T, c=data["clearance"][indices], s=2, cmap="viridis")
    fig.colorbar(image, ax=axis, label="Minimum proxy clearance (m)")
    axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)"); axis.set_zlabel("Z (m)")
    axis.set_title("Effective workspace colored by clearance")
    fig.tight_layout(); fig.savefig(plot_dir / "pointcloud_clearance.png", dpi=200); plt.close(fig)

    indices = np.flatnonzero(voxels["counts"] > 0)
    if len(indices) > 30000:
        indices = rng.choice(indices, 30000, replace=False)
    fig = plt.figure(figsize=(10, 8))
    axis = fig.add_subplot(111, projection="3d")
    image = axis.scatter(*voxels["centers"][indices].T, c=voxels["reliability"][indices], s=4, cmap="plasma", vmin=0, vmax=1)
    fig.colorbar(image, ax=axis, label="Effective samples / all samples")
    axis.set_xlabel("X (m)"); axis.set_ylabel("Y (m)"); axis.set_zlabel("Z (m)")
    axis.set_title("Voxel reliability")
    fig.tight_layout(); fig.savefig(plot_dir / "voxel_reliability_3d.png", dpi=200); plt.close(fig)

    projections = (("XY", 2, 0, 1), ("XZ", 1, 0, 2), ("YZ", 0, 1, 2))
    for name, reduce_axis, x_axis, y_axis in projections:
        counts = voxels["counts_dense"].sum(axis=reduce_axis)
        effective = voxels["effective_counts_dense"].sum(axis=reduce_axis)
        reliable = voxels["reliable_counts_dense"].sum(axis=reduce_axis)
        rate = np.divide(effective, counts, out=np.full_like(counts, np.nan, dtype=float), where=counts > 0)
        reliable_rate = np.divide(reliable, counts, out=np.full_like(counts, np.nan, dtype=float), where=counts > 0)
        origin = voxels["origin"]
        shape = voxels["shape"]
        size = float(voxels["voxel_size"])
        extent = [origin[x_axis], origin[x_axis] + shape[x_axis] * size, origin[y_axis], origin[y_axis] + shape[y_axis] * size]
        for suffix, array, label in (("effective", rate, "Effective fraction"), ("reliable", reliable_rate, "Reliable fraction")):
            fig, axis = plt.subplots(figsize=(9, 7))
            image = axis.imshow(array.T, origin="lower", extent=extent, aspect="equal", vmin=0, vmax=1, cmap="viridis")
            fig.colorbar(image, ax=axis, label=label)
            axis.set_xlabel("XYZ"[x_axis] + " (m)"); axis.set_ylabel("XYZ"[y_axis] + " (m)")
            axis.set_title(f"{name} projection: {label}")
            fig.tight_layout(); fig.savefig(plot_dir / f"heatmap_{name.lower()}_{suffix}.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    for index, name in enumerate(SCAN_JOINTS):
        axis = axes.flat[index]
        axis.hist(data["q"][:, index], bins=80)
        axis.set_title(name); axis.set_ylabel("Samples")
    axes.flat[-1].axis("off")
    fig.tight_layout(); fig.savefig(plot_dir / "joint_sample_coverage.png", dpi=180); plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 6))
    finite = data["clearance"][np.isfinite(data["clearance"])]
    axis.hist(finite, bins=100)
    axis.axvline(0, color="red", linestyle="--", label="Collision boundary")
    axis.axvline(0.005, color="green", linestyle="--", label="5 mm reliability margin")
    axis.set_xlabel("Minimum non-parent proxy clearance (m)"); axis.set_ylabel("Samples"); axis.legend()
    fig.tight_layout(); fig.savefig(plot_dir / "clearance_histogram.png", dpi=200); plt.close(fig)

    write_ply(output / "workspace_geometric.ply", data["grasp"])
    write_ply(output / "workspace_effective.ply", data["grasp"][data["effective"]], np.ones(int(data["effective"].sum())))
    write_ply(output / "workspace_reliable.ply", data["grasp"][data["reliable"]], np.ones(int(data["reliable"].sum())))
    generate_full_workspace_plots(output, data, voxels)


def scan(args):
    joints, ordered, bounds, point_sets = load_model()
    lower = np.array([joints[name]["lower"] for name in SCAN_JOINTS])
    upper = np.array([joints[name]["upper"] for name in SCAN_JOINTS])
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise RuntimeError("所有扫描关节必须有有限限位")
    boxes = fit_boxes(bounds, point_sets)
    parent_pairs = {frozenset((joint["parent"], joint["child"])) for joint in joints.values()}
    pairs = [pair for pair in itertools.combinations(sorted(boxes), 2) if frozenset(pair) not in parent_pairs]
    offset = grasp_offset(joints, bounds)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    total = args.samples
    data = {
        "q": np.empty((total, len(SCAN_JOINTS)), dtype=np.float32),
        "grasp": np.empty((total, 3), dtype=np.float32),
        "wrist": np.empty((total, 3), dtype=np.float32),
        "pregrasp": np.empty((total, 3), dtype=np.float32),
        "approach": np.empty((total, 3), dtype=np.float32),
        "clearance": np.empty(total, dtype=np.float32),
        "horizontal": np.empty(total, dtype=bool),
        "downward": np.empty(total, dtype=bool),
        "effective": np.empty(total, dtype=bool),
        "reliable": np.empty(total, dtype=bool),
        "joint_names": np.asarray(SCAN_JOINTS),
    }
    started = time.time()
    for start in range(0, total, args.batch_size):
        end = min(start + args.batch_size, total)
        q = rng.uniform(lower, upper, size=(end - start, len(SCAN_JOINTS)))
        transforms = forward_kinematics(q, ordered)
        gripper = transforms["gripper"]
        grasp = gripper[:, :3, :3] @ offset + gripper[:, :3, 3]
        approach = gripper[:, :3, 2]
        approach /= np.linalg.norm(approach, axis=1)[:, None]
        clearance = collision_metrics(transforms, boxes, pairs)
        horizontal = np.abs(approach[:, 2]) <= math.sin(math.radians(45))
        downward = approach[:, 2] <= -math.cos(math.radians(45))
        effective = (clearance >= 0) & horizontal
        normalized_margin = np.minimum((q - lower) / (upper - lower), (upper - q) / (upper - lower))
        reliable = effective & (clearance >= args.clearance) & (normalized_margin.min(axis=1) >= args.joint_margin)
        data["q"][start:end] = q
        data["grasp"][start:end] = grasp
        data["wrist"][start:end] = gripper[:, :3, 3]
        data["pregrasp"][start:end] = grasp - args.pregrasp * approach
        data["approach"][start:end] = approach
        data["clearance"][start:end] = clearance
        data["horizontal"][start:end] = horizontal
        data["downward"][start:end] = downward
        data["effective"][start:end] = effective
        data["reliable"][start:end] = reliable
        elapsed = time.time() - started
        progress = {
            "completed": end,
            "total": total,
            "percent": 100.0 * end / total,
            "elapsed_seconds": elapsed,
            "samples_per_second": end / elapsed,
            "eta_seconds": elapsed * (total - end) / end,
        }
        with open(output / "progress.json", "w", encoding="utf-8") as handle:
            json.dump(progress, handle, indent=2)
        print(f"SCAN_PROGRESS {end}/{total} {progress['percent']:.2f}% {progress['samples_per_second']:.1f} samples/s", flush=True)

    voxels = voxelize(data, args.voxel_size)
    summary = {
        "samples": total,
        "self_collision_pairs": len(pairs),
        "horizontal_samples": int(data["horizontal"].sum()),
        "downward_samples": int(data["downward"].sum()),
        "effective_samples": int(data["effective"].sum()),
        "reliable_samples": int(data["reliable"].sum()),
        "geometric": bounds_summary(data["grasp"]),
        "effective_workspace": bounds_summary(data["grasp"][data["effective"]]),
        "reliable_workspace": bounds_summary(data["grasp"][data["reliable"]]),
        "elapsed_seconds": time.time() - started,
        "grasp_center_offset_in_gripper_m": offset.tolist(),
        "voxel_size_m": args.voxel_size,
    }
    config = vars(args).copy()
    config.update({
        "coordinate_frame": "base",
        "urdf": str(URDF_PATH),
        "collision_model": "subdivided_stl_obb_sat_non_parent_pairs; fingers=URDF_boxes; gripper/link3/link4/link5=16; others=1",
        "pregrasp_validated": False,
        "horizontal_tilt_limit_deg": 45.0,
        "downward_tilt_limit_deg": 45.0,
    })
    save_source(output, data, voxels, config, summary)
    generate_plots(output, data, voxels)
    progress = {"status": "complete", "completed": total, "total": total, "percent": 100.0, "elapsed_seconds": time.time() - started}
    with open(output / "progress.json", "w", encoding="utf-8") as handle:
        json.dump(progress, handle, indent=2)
    with open(output / "COMPLETE.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"SCAN_COMPLETE {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="VLA Gripper 精细工作区扫描")
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clearance", type=float, default=0.005)
    parser.add_argument("--joint-margin", type=float, default=0.05)
    parser.add_argument("--pregrasp", type=float, default=0.12)
    parser.add_argument("--output", default=str(ROOT / "runs/IK_controller/workspace_scan"))
    parser.add_argument("--replot", help="读取已有结果目录并重新生成全部图片")
    args = parser.parse_args()
    if args.replot:
        source = Path(args.replot).resolve()
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        data = dict(np.load(source / "workspace_source.npz"))
        voxels = dict(np.load(source / "workspace_voxels.npz", allow_pickle=True))
        generate_plots(output, data, voxels)
        print(f"REPLOT_COMPLETE {output}", flush=True)
    else:
        scan(args)


if __name__ == "__main__":
    main()
