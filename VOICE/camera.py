"""Camera blocking and framing checks for the recorded shelf demonstration."""

from .scene import Scene
from .tracks import Track, HERE, scene_files
from PIL import Image, ImageDraw
import numpy as np
import json


def look(scene, eye, aim):
    g = scene.Gf
    camera = (
        g.Matrix4d()
        .SetLookAt(g.Vec3d(*map(float, eye)), g.Vec3d(*map(float, aim)), g.Vec3d(0, 0, 1))
        .GetInverse()
    )
    scene.write("@view", np.array(camera).T)


def light(scene):
    from pxr import UsdLux

    UsdLux.DomeLight.Get(scene.stage, "/World/Light").CreateIntensityAttr().Set(1250.0)
    for name, eye, intensity in [("Key", [1.6, -1.35, 2.7], 1320.0), ("Rim", [0.1, 1.8, 2.7], 750.0)]:
        l = UsdLux.DistantLight.Define(scene.stage, "/World/" + name)
        l.CreateIntensityAttr().Set(intensity)
        l.CreateAngleAttr().Set(14)
        l.CreateColorAttr().Set((1.0, 0.94, 0.84) if name == "Key" else (0.75, 0.88, 1.0))
        g = scene.Gf
        l.AddTransformOp().Set(
            g.Matrix4d().SetLookAt(g.Vec3d(*eye), g.Vec3d(0, 0, 1.25), g.Vec3d(0, 0, 1)).GetInverse()
        )


VIEWS = [
    ([2.44, -0.19, 2.06], [-0.05, 0.0, 1.34]),
    ([1.92, -0.5, 1.98], [-0.016, 0.11, 1.36]),
    ([1.38, -0.45, 1.76], [-0.055, 0.15, 1.29]),
    ([0.55, -0.23, 1.66], [-0.16, 0.34, 1.24]),
    ([0.20, -0.13, 1.49], [-0.216, 0.36, 1.22]),
    ([-0.455, -0.24, 1.53], [-0.21, 0.34, 1.225]),
    ([-0.358, -0.06, 1.35], [-0.235, 0.37, 1.213]),
    ([0.13, -0.09, 1.4], [-0.22, 0.38, 1.224]),
    ([1.02, -0.38, 1.65], [0.07, 0.13, 1.31]),
    ([1.55, -0.3, 1.9], [0.16, 0.04, 1.355]),
    ([1.26, 0.33, 1.70], [0.34, 0, 1.465]),
    ([1.15, -0.44, 1.65], [0.32, 0, 1.46]),
    ([1.48, 0.0, 1.6], [0.31, 0, 1.445]),
    ([-0.387, -0.166, 1.443], [-0.214, 0.377, 1.226]),
    ([-0.36, -0.162, 1.48], [-0.195, 0.365, 1.23]),
    ([-0.34, -0.12, 1.395], [-0.21, 0.347, 1.213]),
    ([-0.32, -0.20, 1.34], [-0.195, 0.32, 1.22]),
    ([-0.28, -0.23, 1.50], [-0.206, 0.33, 1.221]),
    ([1.24, -0.61, 1.78], [-0.038, 0.09, 1.39]),
    ([1.34, 0.52, 1.98], [0.03, -0.055, 1.37]),
    ([0.24, 0.54, 1.65], [0.53, 0.01, 1.505]),
    ([0.19, -0.52, 1.68], [0.48, -0.022, 1.5]),
    ([0.264, -0.45, 1.534], [0.48, -0.024, 1.487]),
    ([0.2, 0.45, 1.52], [0.48, 0.038, 1.498]),
    ([1.46, 0.537, 1.753], [0.26, -0.01, 1.475]),
    ([1.88, -0.62, 1.94], [-0.04, 0.085, 1.401]),
]


def probe():
    t = Track("object_038")
    scene = Scene(width=960)
    try:
        light(scene)
        book = next(
            i for i in json.loads(scene_files()[0].read_text())["objects"] if i["name"] == t.name
        )
        frames = [
            (0, 13),
            (35, 13),
            (t.stop, 13),
            (t.stop, 14),
            (t.stop, 15),
            (t.stop, 16),
            (t.stop, 17),
            (49, 13),
            (50, 14),
            (50, 17),
            (51, 3),
            (52, 18),
            (60, 18),
            (65, 19),
            (t.end, 20),
            (t.end, 21),
            (t.end, 22),
            (t.end, 23),
            (t.end, 24),
            (0, 25),
        ]
        sheet = Image.new("RGB", (4 * 464, 5 * 261))
        for i, (at, angle) in enumerate(frames):
            q, w, _ = t.sample(at)
            scene.pose(q, t.name, w)
            look(scene, *VIEWS[angle])
            frame = Image.fromarray(scene.capture(8)).resize((464, 261), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(frame)
            d.rectangle((0, 0, 89, 17), fill="black")
            d.text((3, 1), f"{angle} @ {at:.1f}", fill="white")
            sheet.paste(frame, ((i % 4) * 464, (i // 4) * 261))
            print("POSE", angle, at, scene.pointer(book), flush=True)
        sheet.save(HERE / "film_probe.jpg", quality=91)
    finally:
        scene.close()


if __name__ == "__main__":
    probe()
