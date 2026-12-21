"""Render the project's own frozen URDF in Isaac Sim. No dynamics, no path solver."""

from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .tracks import HERE, NAMES, Track, check, scene_files


def vector(string):
    return np.fromstring(string, sep=" ")


def origin(node):
    m = np.eye(4)
    if node is not None:
        m[:3, 3] = vector(node.get("xyz", "0 0 0"))
        m[:3, :3] = Rotation.from_euler("xyz", vector(node.get("rpy", "0 0 0"))).as_matrix()
    return m


class Scene:
    def __init__(self, gui=False, width=800):
        from isaacsim import SimulationApp

        self.gui = gui
        self.app = SimulationApp(
            {
                "headless": not gui,
                "width": width,
                "height": width * 9 // 16,
                "enable_crashreporter": False,
                "anti_aliasing": 2,
                "multi_gpu": False,
            }
        )
        import omni.kit.app
        import omni.usd
        import omni.timeline
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from pxr import Usd, UsdGeom, UsdPhysics, Gf, UsdLux
        from IK_controller.Manual_Ctrl import ARM_LINK_DENSITY_KG_M3

        self.Gf = Gf
        self.Geom = UsdGeom
        self.Usd = Usd
        self.timeline = omni.timeline.get_timeline_interface()
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
            "isaacsim.asset.importer.urdf", True
        )
        _, path = scene_files()
        self.tmp = tempfile.TemporaryDirectory(prefix="voice_stage_", dir=HERE)
        tree = ET.parse(path)
        for mesh in tree.findall(".//mesh"):
            filename = mesh.get("filename")
            if filename:
                asset = (path.parent / filename).resolve()
                check(asset.is_file(), "缺少场景资产 " + asset.name)
                mesh.set("filename", str(asset))
        for j in tree.findall("joint"):
            for mimic in j.findall("mimic"):
                j.remove(mimic)
        cache = Path(self.tmp.name)
        tmp = cache / "books.urdf"
        tree.write(tmp, encoding="utf-8", xml_declaration=True)
        cfg = URDFImporterConfig(
            urdf_path=str(tmp),
            usd_path=str(cache),
            merge_fixed_joints=False,
            merge_mesh=False,
            collision_from_visuals=False,
            collision_type="Convex Decomposition",
            allow_self_collision=True,
            fix_base=None,
            link_density=ARM_LINK_DENSITY_KG_M3,
        )
        usd = URDFImporter(cfg).import_urdf()
        omni.usd.get_context().open_stage(usd)
        for _ in range(10):
            self.app.update()
        self.stage = stage = omni.usd.get_context().get_stage()
        stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
        self.bodies = {}
        for p in stage.Traverse():
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                self.bodies[p.GetName()] = p
                UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr().Set(False)
            if p.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(p).CreateJointEnabledAttr().Set(False)
        joints = {j.get("name"): j for j in tree.findall("joint")}
        self.base = self.world("base")
        self.transforms = {}
        self.links = []
        for n in NAMES:
            j = joints[n]
            link = j.find("child").get("link")
            parent = j.find("parent").get("link")
            p = self.bodies[link]
            check(p.GetParent() == self.bodies[parent], f"模型层级改变 {link} {p.GetPath()}")
            self.links.append(
                (
                    link,
                    parent,
                    origin(j.find("origin")),
                    vector(j.find("axis").get("xyz")),
                    j.get("type"),
                )
            )
        self.origins = {k: self.world(k) for k in self.bodies if k.startswith("object_")}
        self.parents = {k: self.matrix(self.bodies[k].GetParent()) for k in self.origins}
        self.active = None
        self.pose(np.zeros(9))
        UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr().Set(960.0)
        from Gripper_models.Run_HPC_Sensors import look_at_usd

        eye = np.array([2.65, 0.0, 2.33])
        target = np.array([0.0, 0.0, 1.4])
        rtx = RtxCamera(
            "/World/ReaderView", tick_rate=60, positions=eye, orientations=look_at_usd(eye, target)
        )
        cam = UsdGeom.Camera(rtx.prims[0])
        cam.GetFocalLengthAttr().Set(19.0)
        cam.GetHorizontalApertureAttr().Set(24.0)
        cam.GetVerticalApertureAttr().Set(13.5)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 50))
        self.cam = rtx
        self.cam_path = rtx.prims[0].GetPath()
        self.sensor = CameraSensor(rtx, resolution=(width * 9 // 16, width), annotators=["rgb"])
        self.timeline.play()
        self.view(None)
        for _ in range(40):
            self.app.update()
        if gui:
            from omni.kit.viewport.utility import get_active_viewport

            get_active_viewport().camera_path = str(self.cam_path)
        print("STAGE_READY", len(self.origins), flush=True)

    def matrix(self, p):
        return np.asarray(
            self.Geom.Xformable(p).ComputeLocalToWorldTransform(self.Usd.TimeCode.Default())
        ).T.copy()

    def world(self, name):
        return self.matrix(self.bodies[name])

    def write(self, name, m):
        if name not in self.transforms:
            p = self.stage.GetPrimAtPath(self.cam_path) if name == "@view" else self.bodies[name]
            xf = self.Geom.Xformable(p)
            xf.ClearXformOpOrder()
            self.transforms[name] = xf.AddTransformOp(opSuffix="voice")
        self.transforms[name].Set(self.Gf.Matrix4d(*m.T.flatten().tolist()))

    def view(self, book, detail=False):
        eye = [2.72, 0, 2.38]
        aim = [-0.04, 0, 1.43]
        if book is not None:
            x, y, h = book["position"]
            h += book["height"] / 2
            sign = 1 if y >= 0 else -1
            if detail:
                if book["bookshelf"] == "bookshelf_west":
                    eye = [0.48, y * 0.35, h + 0.29]
                else:
                    eye = [x + 0.72, -sign * 0.38, h + 0.27]
                aim = [x * 0.88, y * 0.88, h]
            elif book["bookshelf"] != "bookshelf_west":
                eye = [2.38, -sign * 0.61, 2.49]
                aim = [0.0, sign * 0.10, 1.43]
        g = self.Gf
        camera = (
            g.Matrix4d().SetLookAt(g.Vec3d(*eye), g.Vec3d(*aim), g.Vec3d(0.0, 0.0, 1.0)).GetInverse()
        )
        self.write("@view", np.array(camera).T)

    def pointer(self, book):
        """Project the actual spine's top centre to normalized camera coordinates."""
        point = self.world(book["name"]) @ np.array([0.0, -book["depth"] / 2, book["height"], 1.0])
        eye = self.matrix(self.stage.GetPrimAtPath(self.cam_path))
        x, y, z, _ = np.linalg.solve(eye, point)
        if z >= -0.01:
            return None
        u, v = 0.5 - 19 * x / (24 * z), 0.5 + 19 * y / (13.5 * z)
        return [float(u), float(v)] if 0.02 < u < 0.98 and 0.03 < v < 0.97 else None

    def pose(self, q, book_name=None, book_pose=None):
        for (link, parent, origin_m, axis, kind), val in zip(self.links, q, strict=True):
            m = origin_m.copy()
            if kind == "revolute":
                m[:3, :3] = m[:3, :3] @ Rotation.from_rotvec(axis * val).as_matrix()
            else:
                m[:3, 3] += m[:3, :3] @ (axis * val)
            self.write(link, m)
        if self.active and self.active != book_name:
            old = self.active
            self.write(old, np.linalg.inv(self.parents[old]) @ self.origins[old])
        if book_name:
            self.write(book_name, np.linalg.inv(self.parents[book_name]) @ book_pose)
        self.active = book_name

    def capture(self, settle=0):
        for _ in range(settle):
            self.app.update()
        for _ in range(30):
            self.app.update()
            data, _ = self.sensor.get_data("rgb")
            if data is not None:
                return np.array(data.numpy() if hasattr(data, "numpy") else data, dtype=np.uint8)[
                    :, :, :3
                ].copy()
        raise RuntimeError("Isaac Sim 相机尚未返回画面")

    def close(self):
        self.timeline.stop()
        self.tmp.cleanup()
        self.app.close()


def smoke():
    import json
    from PIL import Image

    scene = Scene()
    items = {b["name"]: b for b in json.loads(scene_files()[0].read_text())["objects"]}
    try:
        out = HERE / "probe"
        out.mkdir(exist_ok=True)
        track = Track("object_071")
        for key, t in [("open", 0), ("aim", track.stop), ("hold", track.stop), ("end", track.end)]:
            q, pose, _ = track.sample(t)
            scene.pose(q, track.name, pose)
            scene.view(items[track.name], key == "hold")
            frame = scene.capture(10)
            Image.fromarray(frame).save(out / (key + ".jpg"), quality=90)
            print(
                key,
                frame.shape,
                frame.std(),
                np.max(abs(scene.world(track.name) - pose)),
                scene.world("gripper")[:3, 3],
                flush=True,
            )
        t0 = time.monotonic()
        for _ in range(25):
            scene.capture()
        print("frames/s", 25 / (time.monotonic() - t0), flush=True)
    finally:
        scene.close()


if __name__ == "__main__":
    smoke()
