from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import math
import os
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
MANIFEST_PATH = PROJECT_ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "IK_controller" / "feasibility_800"
_OBJECTS = None
_KINEMATICS = None
_COLLISION_MODELS = {}


def initialize():
    global _OBJECTS, _KINEMATICS
    from IK_controller.Manual_Ctrl import ARM_JOINTS, CartesianKinematics

    _OBJECTS = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["objects"]
    _KINEMATICS = CartesianKinematics()


def collision_for(bookshelf):
    from IK_controller.collision_model import CollisionModel

    if bookshelf not in _COLLISION_MODELS:
        _COLLISION_MODELS[bookshelf] = CollisionModel(MANIFEST_PATH, focus_bookshelf=bookshelf)
    return _COLLISION_MODELS[bookshelf]


def evaluate(item):
    from IK_controller.episode_geometry import book_episode_target
    from IK_controller.Manual_Ctrl import ARM_JOINTS
    from IK_controller.collect_expert_demos import rotation_exp

    try:
        target = book_episode_target(item)
    except ValueError as error:
        return {
            "target_id": item["name"],
            "feasible": False,
            "failed_stage": "geometry",
            "reason": str(error),
            "position": item["position"],
            "bookshelf": item["bookshelf"],
            "shelf": item["shelf"],
        }
    zero_tcp = _KINEMATICS.pose(np.zeros(len(ARM_JOINTS)))
    target["raise_base"] = np.array([zero_tcp[0, 3], zero_tcp[1, 3], target["contact_base"][2]])
    target["home_rotation"] = zero_tcp[:3, :3]
    raise_delta = _KINEMATICS.rotation_log(target["home_rotation"].T @ target["rotation"])
    target["raise_rotation"] = target["home_rotation"] @ rotation_exp(0.5 * raise_delta)
    keys = [
        ("raise", "raise_base"),
        ("align", "pregrasp_base"),
        ("move_to_aim", "aim_base"),
        ("insert", "contact_base"),
        ("extract", "extract_base"),
        ("prepare_presentation", "present_base"),
        ("rotate_to_user", "present_base"),
        ("lower_to_1500", "lower_base"),
        ("extend_to_user", "extend_base"),
    ]
    collision = collision_for(item["bookshelf"])
    q = np.zeros(len(ARM_JOINTS))
    clearances = {}
    for name, key in keys:
        if name == "raise":
            rotation = target["raise_rotation"]
        elif name in ("rotate_to_user", "lower_to_1500", "extend_to_user"):
            rotation = target["presentation_rotation"]
        elif name == "align":
            rotation = target["rotation"]
        else:
            rotation = target["contact_rotation"]
        try:
            candidate = _KINEMATICS.solve(
                q,
                target[key],
                rotation,
                restarts=8,
                random_scale=1.5,
                position_tolerance=0.002,
                orientation_tolerance=math.radians(3.0),
                seed=42,
            )
        except ValueError as error:
            return {
                "target_id": item["name"],
                "feasible": False,
                "failed_stage": name,
                "reason": f"IK: {error}",
                "position": item["position"],
                "bookshelf": item["bookshelf"],
                "shelf": item["shelf"],
            }
        finger = target["preclose_finger_position"] if name in ("align", "move_to_aim", "insert") else (
            target["close_finger_position"] if name in ("extract", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user") else 0.0
        )
        target_id = item["name"] if name in ("insert", "extract", "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user") else None
        self_clearance, environment_clearance = collision.path_components(
            np.append(q, finger), np.append(candidate, finger), target_id, samples=5
        )
        clearances[name] = {"self": self_clearance, "environment": environment_clearance}
        if self_clearance < -0.030 or environment_clearance < -0.003:
            return {
                "target_id": item["name"],
                "feasible": False,
                "failed_stage": name,
                "reason": "collision",
                "clearances": clearances,
                "position": item["position"],
                "bookshelf": item["bookshelf"],
                "shelf": item["shelf"],
            }
        q = candidate
    return {
        "target_id": item["name"],
        "feasible": True,
        "failed_stage": None,
        "reason": "default_direct_path_passed",
        "clearances": clearances,
        "position": item["position"],
        "bookshelf": item["bookshelf"],
        "shelf": item["shelf"],
    }


def render(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    output.mkdir(parents=True, exist_ok=True)
    font_path = PROJECT_ROOT / "Gripper_models/Environment_models" / "fonts" / "NotoSansCJK-Bold.ttc"
    font = FontProperties(fname=str(font_path)) if font_path.exists() else None
    positions = np.array([item["position"] for item in results])
    feasible = np.array([item["feasible"] for item in results])
    colors = np.where(feasible[:, None], np.array([[0.05, 0.75, 0.20]]), np.array([[0.90, 0.08, 0.08]]))
    with (output / "feasibility.ply").open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(results)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for position, color in zip(positions, colors):
            rgb = (color * 255).astype(int)
            handle.write(f"{position[0]} {position[1]} {position[2]} {rgb[0]} {rgb[1]} {rgb[2]}\n")
    fig = plt.figure(figsize=(12, 10), dpi=160)
    axis = fig.add_subplot(111, projection="3d")
    for value, label, color in ((True, "默认可行", "#13bf33"), (False, "默认不可行", "#e51a1a")):
        selected = positions[feasible == value]
        if len(selected):
            axis.scatter(selected[:, 0], selected[:, 1], selected[:, 2], c=color, s=38, label=label, depthshade=False)
    for item in results:
        if item["feasible"]:
            x, y, z = item["position"]
            axis.scatter([x], [y], [z], s=180, facecolors="none", edgecolors="black", linewidths=1.8)
            axis.text(x, y, z, item["target_id"], fontproperties=font, fontsize=12)
    axis.scatter([0], [0], [1.03], c="black", s=100, marker="^", label="机械臂基座")
    axis.set_xlabel("X / m", fontproperties=font)
    axis.set_ylabel("Y / m", fontproperties=font)
    axis.set_zlabel("Z / m", fontproperties=font)
    axis.set_title(f"默认抓取可行性三维点云（{len(results)} 本书）", fontproperties=font)
    axis.view_init(elev=28, azim=38)
    axis.legend(prop=font)
    axis.set_box_aspect((1.3, 1.3, 1.0))
    fig.tight_layout()
    fig.savefig(output / "feasibility_3d.png", bbox_inches="tight")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(10, 10), dpi=160)
    for value, label, color in ((True, "默认可行", "#13bf33"), (False, "默认不可行", "#e51a1a")):
        selected = positions[feasible == value]
        if len(selected):
            axis.scatter(selected[:, 0], selected[:, 1], c=color, s=38, label=label)
    for item in results:
        if item["feasible"]:
            x, y, _ = item["position"]
            axis.scatter([x], [y], s=180, facecolors="none", edgecolors="black", linewidths=1.8)
            axis.annotate(item["target_id"], (x, y), xytext=(8, 8), textcoords="offset points", fontproperties=font)
    axis.scatter([0], [0], c="black", s=100, marker="^", label="机械臂基座")
    axis.set_aspect("equal")
    axis.set_xlabel("X / m", fontproperties=font)
    axis.set_ylabel("Y / m", fontproperties=font)
    axis.set_title("默认抓取可行性俯视图", fontproperties=font)
    axis.legend(prop=font)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "feasibility_top.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="扫描全部书本的默认直接抓取可行性并生成三维点云")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    books = [item for item in manifest["objects"] if item["kind"] == "book" and item.get("graspable", True)]
    previous = {}
    results_path = args.output / "feasibility.json"
    if args.resume and results_path.exists():
        previous = {item["target_id"]: item for item in json.loads(results_path.read_text(encoding="utf-8"))["results"]}
    pending = [item for item in books if item["name"] not in previous]
    results = list(previous.values())
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as executor:
        for item, result in zip(pending, executor.map(evaluate, pending)):
            results.append(result)
            results.sort(key=lambda value: value["target_id"])
            summary = {
                "total": len(books),
                "feasible": sum(value["feasible"] for value in results),
                "infeasible": sum(not value["feasible"] for value in results),
                "method": "default direct IK + collision path, no CLIK fallback and no simulated grasp success claim",
                "results": results,
            }
            results_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"SCAN {len(results)}/{len(books)} {item['name']} feasible={result['feasible']} stage={result['failed_stage']}", flush=True)
    render(results, args.output)
    print(f"FEASIBILITY_COMPLETE={results_path} feasible={sum(value['feasible'] for value in results)}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()
