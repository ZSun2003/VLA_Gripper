"""Reversible target eligibility for a physical book layout. Never edit the scene."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "data" / "book_sampling"
FAILURE_LIMIT = 3
MOTION_STAGES = {
    "raise", "align", "preclose", "move_to_aim", "insert", "close", "extract",
    "prepare_presentation", "rotate_to_user", "lower_to_1500", "extend_to_user",
}


def layout_id(manifest):
    """Ignore file locations and image paths, but include the surrounding obstacles."""
    keys = ("name", "kind", "book_id", "title", "bookshelf", "shelf", "position", "yaw",
            "width", "height", "depth", "dimensions", "graspable")
    layout = {key: manifest.get(key) for key in (
        "bookshelf_placements", "bookshelf_outer_length_m", "bookshelf_total_height_m",
        "bookshelf_depth_m", "compartment_clear_height_m", "cabinet_height_m", "backboard_thickness_m")}
    layout["objects"] = [{k: item.get(k) for k in keys}
                         for item in sorted(manifest["objects"], key=lambda x: x["name"])]
    return hashlib.sha256(json.dumps(layout, sort_keys=True, allow_nan=False).encode()).hexdigest()


def no_path(row):
    """Count exhausted motion searches, not process timeouts or perception failures."""
    if row.get("status") != "control_failure" or row.get("failure_stage") not in MOTION_STAGES:
        return False
    reason = (row.get("failure_reason") or "").removeprefix("ValueError: ").strip()
    if any(word in reason for word in ("相机", "测厚", "传感器", "RGB-D", "LiDAR", "雷达未", "雷达无",
                                       "关节跳变", "视觉全流程验收", "Error:", "未测到")):
        return False
    if reason == "align 候选搜索超过时间上限":
        return row["failure_stage"] == "align"
    return (("路径" in reason and any(x in reason for x in ("没有满足", "未找到", "没有到达", "没有同时满足",
                                                        "没有从居中", "没有找到", "无可达", "没有可达", "无可行")))
            or reason.startswith(("IK 未收敛", "碰撞约束 IK 未收敛", "多初值连续 IK 未收敛")))


class BookSampling:
    def __init__(self, manifest, directory=STATE_DIR):
        self.layout = layout_id(manifest)
        self.path = Path(directory) / (self.layout + ".json")
        self.books = {x["name"]: x for x in manifest["objects"]
                      if x["kind"] == "book" and x.get("graspable", True)}

    def _read(self):
        if not self.path.exists():
            return {}
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if state["layout_sha256"] != self.layout or state["version"] != 1:
            raise ValueError("采样记录与当前书架布局或格式不符")
        return state["books"]

    def snapshot(self, records=None):
        records = self._read() if records is None else records
        paused = sorted(name for name, row in records.items()
                        if name in self.books and len(row["failures"]) >= FAILURE_LIMIT)
        return dict(version=1, layout_sha256=self.layout, path_failure_limit=FAILURE_LIMIT,
                    books=records, temporary_decorations=paused,
                    sampleable_targets=[name for name in self.books if name not in paused])

    def update(self, attempts=(), *, restore=()):
        """One event per finished simulation. A successful retry clears its history."""
        unknown = set(restore) - self.books.keys()
        if unknown:
            raise ValueError(f"场景中没有这些可抓取目标 {sorted(unknown)}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            records = self._read()
            for name in restore:
                records.pop(name, None)
            for row in attempts:
                name = row["target_id"]
                if name not in self.books:
                    continue
                if row.get("success") and row["status"] == "success":
                    records.pop(name, None)
                elif no_path(row):
                    key = row.get("episode_json") or row.get("output_directory")
                    if not key:
                        continue
                    item = self.books[name]
                    info = records.setdefault(name, dict(title=item.get("title"), book_id=item.get("book_id"),
                                                        failures=[]))
                    if not any(event["source"] == key for event in info["failures"]):
                        info["failures"].append(dict(source=key, stage=row["failure_stage"],
                                                     reason=row["failure_reason"][:300]))
            state = self.snapshot(records)
            with tempfile.NamedTemporaryFile("w", dir=self.path.parent, encoding="utf-8", delete=False) as f:
                json.dump(state, f, indent=2, ensure_ascii=False, sort_keys=True)
                f.write("\n")
            os.replace(f.name, self.path)
            return state


def sampling_objects(manifest, directory=STATE_DIR):
    """A sampling-only view. Collision, rendering and sensors use the original objects."""
    paused = set(BookSampling(manifest, directory).snapshot()["temporary_decorations"])
    return [dict(item, graspable=False, temporary_decoration=True) if item["name"] in paused
            else dict(item) for item in manifest["objects"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="查看采样池，或恢复临时装饰书并清除其不可达历史")
    parser.add_argument("--manifest", type=Path, default=ROOT.parent / "Gripper_models/Environment_models/bookshelf_scene.json")
    parser.add_argument("--restore", nargs="+", metavar="OBJECT_ID")
    args = parser.parse_args()
    pool = BookSampling(json.loads(args.manifest.read_text(encoding="utf-8")))
    report = pool.update(restore=args.restore) if args.restore else pool.snapshot()
    print(json.dumps(report, indent=2, ensure_ascii=False))
