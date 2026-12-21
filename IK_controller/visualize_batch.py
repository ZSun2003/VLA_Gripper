import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "success": (38, 145, 75),
    "unreachable": (202, 55, 55),
    "control_failure": (225, 145, 35),
    "pending": (155, 160, 166),
    "timeout": (150, 90, 170),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def category(row):
    status = row.get("status", "pending")
    if status == "success":
        return "success"
    if status == "pending":
        return "pending"
    if status == "out_of_scope":
        return "unreachable"
    if status == "timeout":
        return "timeout"
    reason = str(row.get("failure_reason") or "").lower()
    markers = ("ik", "路径", "圆柱", "抓取范围", "预抓取点", "测厚距离不足", "无法将")
    if any(marker in reason for marker in markers):
        return "unreachable"
    return "control_failure"


def render_reachability(scene_id, scene, results, output, font_path, policy_profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    import numpy as np

    manifest = load_json(scene["scene_manifest"])
    by_target = {row["target_id"]: row for row in results if row.get("target_id")}
    labels = {
        "success": "全流程成功",
        "unreachable": "路径未找到 / 超出范围",
        "control_failure": "控制 / 传感器失败",
        "timeout": "超时",
        "pending": "待测试",
    }
    points = []
    for item in manifest["objects"]:
        if item["kind"] != "book":
            continue
        row = by_target.get(item["name"], {"status": "pending", "target_id": item["name"]})
        kind = category(row)
        center = np.asarray(item["position"], dtype=float) + np.array([0.0, 0.0, item["height"] / 2.0])
        points.append({
            "target_id": item["name"], "position_world_m": center.tolist(), "category": kind,
            "status": row.get("status", "pending"), "success": row.get("status") == "success",
            "failure_stage": row.get("failure_stage"), "failure_reason": row.get("failure_reason"),
            "episode_json": row.get("episode_json"),
        })
    font = FontProperties(fname=str(font_path))
    fig = plt.figure(figsize=(13, 10), dpi=150)
    axis = fig.add_subplot(111, projection="3d")
    for kind, label in labels.items():
        selected = [point for point in points if point["category"] == kind]
        if not selected:
            continue
        coordinates = np.asarray([point["position_world_m"] for point in selected])
        color = np.asarray(COLORS[kind]) / 255.0
        marker = "o" if kind == "success" else "x" if kind != "pending" else "."
        axis.scatter(coordinates[:, 0], coordinates[:, 1], coordinates[:, 2], c=[color], s=48, marker=marker, label=label, depthshade=False)
        if kind in ("success", "unreachable"):
            for point, x, y, z in zip(selected, coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]):
                axis.text(x, y, z, point["target_id"].replace("object_", ""), fontsize=6)
    theta = np.linspace(0.0, 2.0 * np.pi, 160)
    axis.plot(0.375 * np.cos(theta), 0.375 * np.sin(theta), np.full_like(theta, 1.03), color="gray", linewidth=1.0, label="机械臂圆柱（仅约束机械臂）")
    axis.scatter([0.0], [0.0], [1.03], c="black", marker="^", s=90, label="机械臂基座")
    axis.set_xlabel("X / m", fontproperties=font)
    axis.set_ylabel("Y / m", fontproperties=font)
    axis.set_zlabel("Z / m", fontproperties=font)
    axis.view_init(elev=27, azim=-52)
    axis.set_box_aspect((1.35, 1.35, 1.0))
    evaluated = sum(row["status"] in ("success", "control_failure", "process_failure", "timeout") for row in by_target.values())
    succeeded = sum(row["status"] == "success" for row in by_target.values())
    rate = succeeded / evaluated if evaluated else None
    rate_text = f"{rate:.1%}" if rate is not None else "暂无完成结果"
    axis.set_title(f"场景 {scene_id} 三维可达位置｜{policy_profile}｜成功 {succeeded}/{evaluated}（{rate_text}）", fontproperties=font)
    axis.legend(prop=font, loc="upper left")
    fig.tight_layout()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image_path = output / f"scene_{scene_id}_reachable_3d.png"
    fig.savefig(image_path, bbox_inches="tight")
    plt.close(fig)
    report = {
        "scene_id": str(scene_id), "policy_profile": policy_profile,
        "position_definition": "书本初始几何中心的世界坐标，不是夹爪末端位置",
        "success_rate": rate, "evaluated_count": evaluated, "success_count": succeeded,
        "success_rate_definition": "latest_result_per_book",
        "note": "只展示本次策略的实际结果；路径未找到不等于理论不可达，待测试不计入成功率",
        "image": str(image_path), "points": points,
    }
    (output / f"scene_{scene_id}_reachable_3d.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def render_scene(scene_id, scene, results, output, font_path):
    manifest_path = Path(scene["scene_manifest"])
    manifest = load_json(manifest_path)
    books = [item for item in manifest["objects"] if item["kind"] == "book"]
    by_target = {}
    for row in results:
        if row.get("target_id") and row.get("status") != "out_of_scope":
            by_target[row["target_id"]] = row
        else:
            by_target.setdefault(row.get("target_id"), row)
    font = ImageFont.truetype(str(font_path), 19)
    small = ImageFont.truetype(str(font_path), 14)
    title = ImageFont.truetype(str(font_path), 26)
    width, height = 3900, 2200
    image = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(image)
    draw.text((35, 20), f"场景 {scene_id}：全书枚举与不可达目标", fill=(20, 25, 30), font=title)
    legend = [("success", "全流程成功"), ("unreachable", "几何 / IK / 路径不可达"), ("control_failure", "传感器 / 接触 / 控制失败"), ("timeout", "超时"), ("pending", "尚未完成")]
    x = 35
    for key, label in legend:
        draw.rectangle((x, 66, x + 22, 88), fill=COLORS[key])
        draw.text((x + 30, 66), label, fill=(30, 35, 40), font=small)
        x += 370 if key != "control_failure" else 440
    groups = sorted({(item["bookshelf"], item["shelf"]) for item in books})
    panel_width, panel_height = 1260, 650
    counts = {key: 0 for key in COLORS}
    unreachable = []
    for group_index, group in enumerate(groups):
        row_books = [item for item in books if (item["bookshelf"], item["shelf"]) == group]
        left = 25 + (group_index % 3) * 1290
        top = 110 + (group_index // 3) * 680
        draw.rounded_rectangle((left, top, left + panel_width, top + panel_height), radius=10, fill=(255, 255, 255), outline=(190, 195, 200))
        draw.text((left + 15, top + 10), f"{group[0]} / {group[1]}（{len(row_books)} 本）", fill=(25, 30, 35), font=font)
        baseline = top + 580
        scale = 1550.0
        available = panel_width - 35
        spacing = available / max(len(row_books), 1)
        for index, item in enumerate(row_books):
            result = by_target.get(item["name"], {"status": "pending", "target_id": item["name"]})
            kind = category(result)
            counts[kind] += 1
            book_width = max(18.0, min(spacing - 6.0, item["width"] * scale))
            book_height = item["height"] * scale
            center = left + 18 + (index + 0.5) * spacing
            box = (center - book_width / 2, baseline - book_height, center + book_width / 2, baseline)
            draw.rectangle(box, fill=COLORS[kind], outline=(45, 45, 45), width=2)
            draw.text((center, baseline + 8), item["name"].replace("object_", ""), fill=(30, 35, 40), font=small, anchor="mt")
            if kind == "unreachable":
                draw.line((box[0], box[1], box[2], box[3]), fill=(255, 255, 255), width=3)
                draw.line((box[2], box[1], box[0], box[3]), fill=(255, 255, 255), width=3)
                unreachable.append({
                    "target_id": item["name"], "bookshelf": item["bookshelf"], "shelf": item["shelf"],
                    "row_index": item["row_index"], "position": item["position"], "width_m": item["width"],
                    "status": result.get("status"), "failure_stage": result.get("failure_stage"),
                    "failure_reason": result.get("failure_reason"),
                })
    footer = f"已出结果 {len(books) - counts['pending']}/{len(books)}；不可达 {counts['unreachable']}；其他失败 {counts['control_failure']}；超时 {counts['timeout']}；待测试 {counts['pending']}"
    draw.text((35, 2140), footer, fill=(25, 30, 35), font=font)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image.save(output / f"scene_{scene_id}_books.png")
    report = {
        "scene_id": str(scene_id), "scene_manifest": str(manifest_path),
        "scope": "逐本结果图；红色仅表示几何、IK或路径不可达，不等于物理成功率的反义词",
        "total_books": len(books), "counts": counts, "unreachable": unreachable,
        "image": str(output / f"scene_{scene_id}_books.png"),
    }
    (output / f"scene_{scene_id}_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def render_batch(root):
    root = Path(root)
    summary = load_json(root / "batch_summary.json")
    font_path = Path(summary["config"]["font"])
    (root / "visualization").mkdir(parents=True, exist_ok=True)
    reports = []
    for scene_id, scene in summary["scenes"].items():
        if scene.get("status") not in ("generated", "prescanned", "frozen"):
            continue
        results = [row for row in summary["results"] if row.get("scene_id") == str(scene_id)]
        report = render_scene(scene_id, scene, results, root / "visualization", font_path)
        report["reachable_3d"] = render_reachability(
            scene_id, scene, results, root / "visualization", font_path,
            summary["config"].get("policy_profile", "expert"),
        )
        reports.append(report)
    index = {
        "scope": ("冻结场景" if summary["config"].get("frozen_scene") else "随机场景") + "全部书本的逐目标状态；待测试不会被误记为不可达",
        "scenes": reports,
    }
    (root / "visualization" / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def main():
    parser = argparse.ArgumentParser(description="将批量逐本结果绘制为书架图，并标出不可达目标")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(render_batch(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
