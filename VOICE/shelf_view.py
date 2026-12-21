"""Capture the active book labels from a reader's eye level in an isolated Isaac session."""

import json
import numpy as np
from PIL import Image
from .scene import Scene
from .tracks import HERE, scene_files, sha, check


def render():
    manifest, _ = scene_files()
    books = {b["name"]: b for b in json.loads(manifest.read_text())["objects"]}
    output = HERE / "reports/real_titles/views"
    output.mkdir(exist_ok=True, parents=True)
    scene = Scene(gui=False, width=2560)
    try:
        from pxr import UsdGeom, UsdLux

        g = scene.Gf
        UsdLux.DomeLight.Get(scene.stage, "/World/Light").CreateIntensityAttr().Set(1250)
        camera = UsdGeom.Camera(scene.cam.prims[0])
        report = {"scene": sha(manifest), "views": {}}

        def capture(name, eye, center, focal, rack):
            m = g.Matrix4d().SetLookAt(g.Vec3d(*eye), g.Vec3d(*center), g.Vec3d(0, 0, 1)).GetInverse()
            scene.write("@view", np.array(m).T)
            camera.GetFocalLengthAttr().Set(focal)
            rgb = scene.capture(22)
            check(rgb.shape == (1440, 2560, 3), "相机分辨率错误")
            image = output / (name + ".png")
            Image.fromarray(rgb).save(image)
            cam = scene.matrix(scene.stage.GetPrimAtPath(scene.cam_path))
            spots = {}
            for key, b in books.items():
                if b.get("bookshelf") != rack:
                    continue
                anchors = []
                for h in (0, 0.5, 1):
                    spine = scene.world(key) @ np.array([0, -b["depth"] / 2, h * b["height"], 1])
                    x, y, z, _ = np.linalg.solve(cam, spine)
                    u, v = 0.5 - focal * x / (24 * z), 0.5 + focal * y / (13.5 * z)
                    check(z < 0 and 0 < u < 1 and 0 < v < 1, "书脊超出画面 " + key)
                    anchors.append([round(float(u), 6), round(float(v), 6)])
                spots[key] = anchors
            report["views"][name] = dict(
                eye=eye, look_at=center, focal_mm=focal, points=spots, hash=sha(image)
            )
            print("CAPTURE", name, len(spots), flush=True)

        # The same lens and pose show the working arm or the unobstructed spines.
        eye = [0.57, 0, 1.62]
        focus = [-0.4, 0, 1.66]
        capture("robot", eye, focus, 10.1, "bookshelf_west")
        UsdGeom.Imageable(scene.bodies["base"]).MakeInvisible()
        capture("front", eye, focus, 10.1, "bookshelf_west")
        capture("left", [0, 0.31, 1.62], [0, -0.4, 1.66], 7.35, "bookshelf_south")
        capture("right", [0, -0.31, 1.62], [0, 0.4, 1.66], 7.35, "bookshelf_north")
        (output / "cameras.json").write_text(json.dumps(report, indent=2))
    finally:
        scene.close()


if __name__ == "__main__":
    render()
