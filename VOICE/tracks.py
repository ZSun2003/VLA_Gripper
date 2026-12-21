"""Package successful measured joint trajectories. Nothing here solves IK."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE_BANK = HERE / "tracks"
BANK = HERE / "verified"
INDEX_SHA256 = "b1c73fc1c2027bc89c5265a0eaec0205a2dbf4f0c2663e05cbaac42b8312ee9a"
SCENE = "050ca1532a3709e003f4d9367f819009fe34200235b1bfee6e28cbc887009313"
URDF = "4a36e0ae97ec05b206a5e387b47b25d76e9a9402cdc80b32b7e6418cbe94c9df"
NAMES = [
    "lift_joint",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "gripper_joint",
    "finger_left_joint",
    "finger_right_joint",
]
STAGES = [
    "raise",
    "align",
    "preclose",
    "move_to_aim",
    "confirm_hold",
    "insert",
    "close",
    "lock_relative_pose",
    "extract",
    "prepare_presentation",
    "rotate_to_user",
    "lower_to_1500",
    "extend_to_user",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(value, why):
    if not value:
        raise ValueError(why)


def scene_files():
    from VLA.reader_inputs import manifest_default

    manifest = manifest_default()
    urdf = manifest.with_name("vla_gripper_bookshelf_scene.urdf")
    check(sha(manifest) == SCENE and sha(urdf) == URDF, "场景变更，禁止使用旧轨迹")
    return manifest, urdf


def build_record(src, target, book, output, shift_from=None):
    ep = json.loads(src.read_text())
    path = src.with_name("steps.jsonl")
    check(
        ep["success"] and ep["target_id"] == target and ep["policy"]["calls"] == 0, "只接受成功的纯 IK"
    )
    check(
        ep["completed_stages"] == STAGES
        and len(ep["success_checks"]) == 17
        and all(ep["success_checks"].values()),
        "任务未验收",
    )
    check(ep["all_joint_names"] == NAMES, "关节顺序不同")
    seen = []
    recorded = []
    with path.open() as stream:
        for i, s in enumerate(stream):
            row = json.loads(s)
            state = row["physical_state"]
            check(
                row["index"] == i and state["joint_names"] == NAMES and not row["terminal_failure"],
                "记录异常",
            )
            check(
                row["target_id"] in {target, shift_from} and (shift_from or row["target_id"] == target),
                "目标错误",
            )
            seen.append((row["stage"], row["target_id"]))
            recorded.append((row["timestamp"], state["positions"], state["book_pose_world"]))
    check(len(recorded) == ep["recorded_steps"], "记录不完整")
    hold = [i for i, (stage, n) in enumerate(seen) if stage == "confirm_hold" and n == target]
    insert = [i for i, (stage, n) in enumerate(seen) if stage == "insert" and n == target]
    check(hold and insert and hold[-1] < insert[0], "没有可用的插入前停止点")
    stop = recorded[hold[-1]][0]
    start = 0.0
    if shift_from:
        prior = [j for j, (stage, n) in enumerate(seen) if stage == "confirm_hold" and n == shift_from]
        check(len(prior) == 1 and ep["confirmation"]["approved_target"] == target, "缺少实测平移")
        recorded = recorded[prior[0] :]
        start = recorded[0][0]
        initial = np.asarray(ep["initial_book_pose"])
        recorded = [(t, q, initial if t <= stop else pose) for t, q, pose in recorded]
    else:
        recorded.insert(0, (0.0, np.zeros(9), ep["initial_book_pose"]))
    times, q, poses = map(np.asarray, zip(*recorded))
    check(
        np.isfinite(q).all() and np.isfinite(poses).all() and np.all(np.diff(times) >= 0),
        "非有限值或时序错误",
    )
    keep = np.r_[True, np.diff(times) > 1.0e-7]
    dups = np.flatnonzero(~keep)
    check(
        np.allclose(q[dups], q[dups - 1], atol=1.0e-6)
        and np.allclose(poses[dups], poses[dups - 1], atol=1.0e-6),
        "同一时刻存在多个姿态",
    )
    t = times[keep] - start
    q, poses = q[keep], poses[keep]
    aim = int(np.argmin(abs(t - (stop - start))))
    check(
        abs(t[aim] - (stop - start)) < 1.0e-6 and np.max(abs(poses[: aim + 1] - poses[0])) < 1.0e-5,
        "批准前目标已动",
    )
    check(np.max(abs(np.diff(q, axis=0))) < 0.12, "记录关节跳变")
    height = book["height"]
    center = poses[-1, :3, 3] + poses[-1, :3, 2] * height / 2
    check(np.linalg.norm(center - ep["final_book_center_world_m"]) < 1.0e-5, "末帧书心不符")
    check(
        abs(np.linalg.norm(center - [0.6, 0, 1.5]) - ep["final_book_center_error_m"]) < 1.0e-5,
        "末帧误差异常",
    )
    check(
        np.max(np.abs(poses[:, :3, :3] @ np.transpose(poses[:, :3, :3], (0, 2, 1)) - np.eye(3)))
        < 1.0e-4,
        "书本旋转异常",
    )
    stages = np.array([STAGES.index(a) if a in STAGES else -1 for a, n in seen], dtype=np.int8)
    if shift_from:
        stages = stages[prior[0] :]
    else:
        stages = np.r_[np.int8(0), stages]
    np.savez_compressed(output, t=t, q=q, poses=poses, stages=stages[keep], aim=aim)
    return dict(
        target=target,
        source=shift_from,
        frames=len(t),
        seconds=float(t[-1]),
        aim_s=float(t[aim]),
        error_mm=round(float(ep["final_book_center_error_m"]) * 1000, 4),
        hash=sha(output),
        steps_sha256=sha(path),
        episode_sha256=sha(src),
    )


def build(batches):
    m, _ = scene_files()
    books = {b["name"]: b for b in json.loads(m.read_text())["objects"] if b["kind"] == "book"}
    sources = json.loads((HERE / "sources.json").read_text())
    index = {}
    SOURCE_BANK.mkdir(exist_ok=True)
    for name, b in sources.items():
        src = batches / b["path"]
        check(
            sha(src) == b["episode_hash"] and b["title"] == books[name]["title"],
            f"记录和清单不符 {name}",
        )
        try:
            index[name] = build_record(src, name, books[name], SOURCE_BANK / f"{name}.npz")
        except Exception as e:
            print("FAILED", name, str(e), flush=True)
        if len(index) % 20 == 0:
            print("通过", len(index), flush=True)
    check(len(index) == len(sources) == 103, "缺少已验收的书本路径")
    for case, src, dest in [("right", "object_071", "object_072"), ("left", "object_083", "object_082")]:
        path = ROOT / f"runs/e2e/{case}/attempt_001/episode_000000/episode.json"
        key = src + "-" + dest
        index[key] = build_record(path, dest, books[dest], SOURCE_BANK / f"{key}.npz", src)
        with (
            np.load(SOURCE_BANK / f"{src}.npz") as original,
            np.load(SOURCE_BANK / f"{key}.npz") as shift,
        ):
            delta = float(abs(original["q"][int(original["aim"])] - shift["q"][0]).max())
            print(key, "接续偏差", delta)
            check(delta < 0.001, "横移起点不匹配")
    (SOURCE_BANK / "index.json").write_text(json.dumps(dict(scene=SCENE, tracks=index), indent=2))
    print("TRACKS_READY", len(index), flush=True)


def mesh_hashes():
    from xml.etree import ElementTree as ET

    _, urdf = scene_files()
    links = ET.parse(urdf).getroot().findall("link")
    return {
        l.get("name"): sha(urdf.parent / node.get("filename"))
        for l in links
        if (node := l.find("collision/geometry/mesh")) is not None
    }


def verified_index():
    payload = (BANK / "index.json").read_bytes()
    check(hashlib.sha256(payload).hexdigest() == INDEX_SHA256, "碰撞验收索引已变更")
    index = json.loads(payload)
    check(index["scene"] == SCENE and index["meshes"] == mesh_hashes(), "场景或臂身网格已变更")
    return index


class OriginalTrack:
    """Original IK inputs for offline rechecking only. Never used by the player."""

    def __init__(self, key):
        self._load(key, SOURCE_BANK, json.loads((SOURCE_BANK / "index.json").read_text()))

    def _load(self, key, folder, index):
        check(index["scene"] == SCENE and key in index["tracks"], "没有可回放的 IK 路径")
        self.key = key
        self.info = index["tracks"][key]
        self.name = self.info["target"]
        path = folder / (key + ".npz")
        check(sha(path) == self.info["hash"], "回放数据校验失败")
        with np.load(path, allow_pickle=False) as data:
            self.t, self.q, self.poses, self.stages = (data[n] for n in ("t", "q", "poses", "stages"))
            self.aim = int(data["aim"])
        self.rotation = Slerp(self.t, Rotation.from_matrix(self.poses[:, :3, :3]))
        self.stop = float(self.t[self.aim])
        self.end = float(self.t[-1])

    def sample(self, seconds):
        t = float(np.clip(seconds, 0, self.end))
        i = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2))
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        q = (1 - a) * self.q[i] + a * self.q[i + 1]
        T = np.eye(4)
        T[:3, :3] = self.rotation(t).as_matrix()
        T[:3, 3] = (1 - a) * self.poses[i, :3, 3] + a * self.poses[i + 1, :3, 3]
        s = self.stages[i]
        return q, T, STAGES[s] if s >= 0 else "adjust_target"


class Track(OriginalTrack):
    """Only accept a published track whose book sweep and mesh checks both passed."""

    def __init__(self, key):
        index = verified_index()
        cert = index["tracks"].get(key, {})
        check(
            cert.get("certified_mm", 0) >= 0.6 and cert.get("mesh_ok") is True,
            "书本路径未通过臂身间距检查，已暂停取书",
        )
        self._load(key, BANK, index)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=Path, default=ROOT / "IK_controller/data/scene_batches")
    build(p.parse_args().batches)
