from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import tempfile
import traceback
import xml.etree.ElementTree as ET

from IK_controller.Manual_Ctrl import ARM_LINK_DENSITY_KG_M3

# 打开包括机械臂、三个书架和全部物体的实验场景：
# source .venv/bin/activate
# python -m Gripper_models.View_Experiment

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "Gripper_models/Environment_models" / "vla_gripper_bookshelf_scene.urdf"


def main():
    parser = argparse.ArgumentParser(description="显示 VLA Gripper 完整实验场景")
    parser.add_argument("--frames", type=int, default=0, help="运行指定帧数后退出；0 表示持续显示")
    parser.add_argument("--screenshot", help="可选：启动后保存视口截图的路径")
    args = parser.parse_args(sys.argv[1:])

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})
    try:
        import omni.kit.app
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.rendering_manager import ViewportManager
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from pxr import Usd, UsdPhysics

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

        with tempfile.TemporaryDirectory(prefix=".view_experiment_", dir=ROOT) as cache_dir:
            cache = Path(cache_dir)
            tree = ET.parse(SCENE_PATH)
            for mesh in tree.getroot().findall(".//mesh"):
                mesh_name = mesh.get("filename")
                if mesh_name and not Path(mesh_name).is_absolute():
                    mesh.set("filename", str((SCENE_PATH.parent / mesh_name).resolve()))
            view_urdf = cache / "view_experiment.urdf"
            tree.write(view_urdf, encoding="utf-8", xml_declaration=True)

            config = URDFImporterConfig(
                urdf_path=str(view_urdf),
                usd_path=str(cache),
                merge_fixed_joints=False,
                merge_mesh=False,
                collision_from_visuals=False,
                collision_type="Convex Decomposition",
                allow_self_collision=True,
                fix_base=None,
                link_density=ARM_LINK_DENSITY_KG_M3,
            )
            output_path = URDFImporter(config).import_urdf()
            omni.usd.get_context().open_stage(output_path)
            for _ in range(10):
                app.update()

            stage = omni.usd.get_context().get_stage()
            stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
            expected_collisions = len(tree.getroot().findall(".//collision"))
            object_count = len(tree.getroot().findall("./joint[@type='floating']"))
            collisions = [
                prim
                for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
            if len(collisions) != expected_collisions:
                raise RuntimeError(f"碰撞体数量不符: USD={len(collisions)}, URDF={expected_collisions}")
            for name in ("base", "gripper", "bookshelf_west", "bookshelf_north", "bookshelf_south", "object_001"):
                matches = [prim for prim in stage.Traverse() if prim.GetName() == name and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
                if len(matches) != 1:
                    raise RuntimeError(f"{name}: 预期 1 个刚体，实际为 {len(matches)}")

            ViewportManager.set_camera_view(
                "/OmniverseKit_Persp",
                eye=[3.8, -2.8, 3.2],
                target=[0.0, 0.0, 1.05],
            )
            viewport = get_active_viewport()
            if viewport is None:
                raise RuntimeError("找不到活动视口")
            for _ in range(20):
                app.update()
            print(f"FULL_EXPERIMENT_SCENE_READY: 机械臂 + 3 个书架 + {object_count} 个物体", flush=True)
            print(f"COLLISION_GEOMETRIES={len(collisions)}；Self Collision=True；开口朝 +X", flush=True)
            print("按 Play 开始物理仿真；关闭窗口退出", flush=True)

            frame = 0
            while app.is_running():
                app.update()
                frame += 1
                if args.screenshot and frame == 60:
                    screenshot = Path(args.screenshot).resolve()
                    capture_viewport_to_file(viewport, screenshot)
                    print(f"EXPERIMENT_SCREENSHOT={screenshot}", flush=True)
                if args.frames > 0 and frame >= args.frames:
                    break
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
