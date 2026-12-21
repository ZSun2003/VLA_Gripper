"""Publish only candidates backed by the same bytes in both geometry audits."""

import re
import json
import shutil
import numpy as np
from .tracks import OriginalTrack, SOURCE_BANK, BANK, SCENE, HERE, sha, check, mesh_hashes
from .validate_paths import load_path, NEW, OUT
from .repair import geometry, guard
from IK_controller.fine_books import LINKS, CLEAR, SIZES
from IK_controller.Workspace_Scan import URDF_PATH
import xml.etree.ElementTree as ET


def publish():
    g = geometry()
    hashes = mesh_hashes()
    arm = ET.parse(URDF_PATH).getroot()
    for link in LINKS:
        path = arm.find(f"link[@name='{link}']/collision/geometry/mesh").get("filename")
        check(hashes[link] == sha(URDF_PATH.parent / path), "拟合网格与渲染场景不符")
    raw = json.loads((SOURCE_BANK / "index.json").read_text())["tracks"]
    audit = json.loads((OUT / "audit.json").read_text())
    mesh = json.loads((OUT / "mesh.json").read_text())
    slots = json.loads((OUT / "slots.json").read_text())
    check(set(audit) == set(raw) == set(mesh) and set(slots) == set(g.books), "缺少复测记录")
    baseline = {}
    for name, b in slots.items():
        if b["slot_mm"] < -0.001:
            baseline[name] = "初始书位与侧板重叠"
    index = {}
    BANK.mkdir(exist_ok=True)
    for key, r in sorted(audit.items()):
        inp = NEW / (key + ".npz")
        check(r["hash"] == sha(inp) == mesh[key]["hash"], "候选轨迹在测试后发生变化 " + key)
        if not r["ok"] or not mesh[key]["ok"]:
            check("-" not in key, "直接横移轨迹未通过")
            baseline[key] = "未找到通过臂身避碰、收臂和递书检查的完整路径"
            continue
        t = load_path(key, NEW)
        orig = OriginalTrack(key)
        check(
            t.name not in baseline
            and r["certified_mm"] >= CLEAR * 1000
            and r["confirmed"]
            and r["before"] < 1.0e-5
            and r["drift_mm"] <= 1
            and r["drift_deg"] <= 0.2
            and r["final_mm"] <= 15
            and r["max_rate"] <= 1.00001
            and r["limit"] <= 1.0e-6
            and r["radius_mm"] <= 375.02
            and r["book_env_mm"] >= -0.001
            and r["self_mm"] >= -30.001
            and r["arm_shelf_mm"] >= -40,
            "附加验收失败 " + key,
        )
        check(
            np.isfinite(t.q).all()
            and np.all(np.diff(t.t) > 0)
            and t.t[0] == 0
            and (t.stages[0] <= 4)
            and t.stages[-1] == 12
            and np.max(abs(t.poses[: t.aim + 1] - g.initial[t.name])) < 1.0e-5,
            "确认前轨迹错误",
        )
        if orig.info["source"]:
            prev = load_path(orig.info["source"], NEW)
            check(np.max(abs(t.q[0] - prev.q[prev.aim])) < 1.0e-6, "横移起点错误")
        else:
            check(np.max(abs(t.q[0])) < 1.0e-7, "初始关节不符")
        same = all(
            np.array_equal(getattr(t, a), getattr(orig, a)) for a in ["t", "q", "poses", "stages", "aim"]
        )
        result = BANK / (key + ".npz")
        shutil.copyfile(SOURCE_BANK / result.name if same else inp, result)
        index[key] = dict(
            target=t.name,
            source=orig.info["source"],
            frames=len(t.q),
            seconds=t.end,
            aim_s=t.stop,
            error_mm=r["final_mm"],
            hash=sha(result),
            candidate_sha=r["hash"],
            original_sha=orig.info["hash"],
            changed=not same,
            sample_mm=r["sample_mm"],
            certified_mm=r["certified_mm"],
            mesh_ok=mesh[key]["ok"],
        )
    check(set(g.books) == (set(index) & set(g.books)) | set(baseline), "存在未分类书本")
    data = dict(
        scene=SCENE,
        meshes=hashes,
        boxes=guard().counts,
        box_mm={k: s * 1000 for k, s in zip(LINKS, SIZES)},
        tracks=index,
        paused=baseline,
    )
    file = BANK / "index.json"
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    src = HERE / "tracks.py"
    src.write_text(re.sub(r'INDEX_SHA256 = "[^"]+"', f'INDEX_SHA256 = "{sha(file)}"', src.read_text()))
    print(len(index), len(baseline), sum(v["changed"] for v in index.values()), baseline)


if __name__ == "__main__":
    publish()
