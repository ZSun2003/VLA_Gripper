from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import tempfile
import traceback
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = ROOT / "Gripper_models" / "vla_gripper_arm.urdf"
SENSOR_CONFIG_PATH = ROOT / "Gripper_models/Environment_models" / "sensor_config.json"


def main():
    parser = argparse.ArgumentParser(description="显示 gripper 上 up 激光雷达与 down RGB-D 的扫描范围")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--screenshot")
    args = parser.parse_args(sys.argv[1:])
    sensor_config = json.loads(SENSOR_CONFIG_PATH.read_text(encoding="utf-8"))
    config = sensor_config["lidar"]
    sys.path.insert(0, str(ROOT / "IK_controller"))
    from IK_controller.rgbd_measure import create_down_rgbd
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})
    try:
        import omni.kit.app
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.rendering_manager import ViewportManager
        from isaacsim.util.debug_draw import _debug_draw
        from omni.kit.viewport.actions.actions import toggle_camera_visibility
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from pxr import Gf, Usd, UsdGeom

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        with tempfile.TemporaryDirectory(prefix=".view_lidars_", dir=ROOT) as cache_dir:
            cache = Path(cache_dir)
            tree = ET.parse(URDF_PATH)
            for mesh in tree.findall(".//mesh"):
                filename = mesh.get("filename")
                if filename and not Path(filename).is_absolute():
                    mesh.set("filename", str((URDF_PATH.parent / filename).resolve()))
            path = cache / "view_lidars.urdf"
            tree.write(path, encoding="utf-8", xml_declaration=True)
            importer = URDFImporterConfig(
                urdf_path=str(path), usd_path=str(cache),
                merge_fixed_joints=False, merge_mesh=False,
                collision_from_visuals=False, collision_type="Convex Decomposition",
                allow_self_collision=True, fix_base=None,
            )
            output_path = URDFImporter(importer).import_urdf()
            omni.usd.get_context().open_stage(output_path)
            for _ in range(10):
                app.update()
            stage = omni.usd.get_context().get_stage()
            stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
            mounts = {}
            for name, mount_name in (("up", "lidar_up_link"), ("down", "rgbd_down_link")):
                matches = [prim for prim in stage.Traverse() if prim.GetName() == mount_name]
                if len(matches) != 1:
                    raise RuntimeError(f"{name}: 传感器安装坐标系数量={len(matches)}")
                mounts[name] = matches[0]
            create_down_rgbd(stage, sensor_config, {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom})
            draw = _debug_draw.acquire_debug_draw_interface()
            far = 0.30
            hx = far * math.tan(math.radians(config["azimuth_fov_deg"]) / 2.0)
            hy = far * math.tan(math.radians(config["elevation_fov_deg"]) / 2.0)

            def draw_frusta():
                starts, ends, colors, sizes = [], [], [], []
                for name, mount in mounts.items():
                    world = np.array(
                        UsdGeom.Xformable(mount).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                        dtype=float,
                    ).T
                    origin = world[:3, 3]
                    if name == "down":
                        focal = sensor_config["down_rgbd"]["focal_length_mm"]
                        hx = far * sensor_config["horizontal_aperture_mm"] / (2.0 * focal)
                        hy = far * sensor_config["vertical_aperture_mm"] / (2.0 * focal)
                    corners = [world @ np.array([x * hx, y * hy, far, 1.0]) for x, y in (
                        (-1, -1), (1, -1), (1, 1), (-1, 1),
                    )]
                    color = (1.0, 0.65, 0.1, 1.0) if name == "up" else (0.1, 0.8, 1.0, 1.0)
                    for corner in corners:
                        starts.append(origin.tolist())
                        ends.append(corner[:3].tolist())
                        colors.append(color)
                        sizes.append(2.0)
                    for index, corner in enumerate(corners):
                        starts.append(corner[:3].tolist())
                        ends.append(corners[(index + 1) % 4][:3].tolist())
                        colors.append(color)
                        sizes.append(2.0)
                draw.clear_lines()
                draw.draw_lines(starts, ends, colors, sizes)

            gripper = next(prim for prim in stage.Traverse() if prim.GetName() == "gripper")
            position = np.array(UsdGeom.Xformable(gripper).ComputeLocalToWorldTransform(0).ExtractTranslation())
            ViewportManager.set_camera_view(
                "/OmniverseKit_Persp",
                eye=(position + np.array([0.65, -0.90, 0.40])).tolist(),
                target=(position + np.array([0.0, 0.0, 0.20])).tolist(),
            )
            viewport = get_active_viewport()
            if viewport is None:
                raise RuntimeError("找不到活动视口")
            toggle_camera_visibility(viewport, visible=False)
            for _ in range(20):
                draw_frusta()
                app.update()
            print(
                f"SENSOR_FRUSTA_READY=up_lidar={config['mounts_m']['up']}, "
                f"down_rgbd={sensor_config['down_rgbd']['mount_m']} "
                f"up_rays={config['azimuth_columns']}x{config['elevation_rows']}",
                flush=True,
            )
            for frame in range(1, args.frames + 1 if args.frames > 0 else sys.maxsize):
                if not app.is_running():
                    break
                draw_frusta()
                app.update()
                if args.screenshot and frame == 60:
                    screenshot = Path(args.screenshot).resolve()
                    capture_viewport_to_file(viewport, screenshot)
                    print(f"SENSOR_FRUSTA_SCREENSHOT={screenshot}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
