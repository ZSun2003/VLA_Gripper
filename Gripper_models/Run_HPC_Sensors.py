from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import subprocess
import tempfile
import traceback
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# HPC 启动命令：

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "Gripper_models/Environment_models" / "vla_gripper_bookshelf_scene.urdf"
MANIFEST_PATH = ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.json"
CONFIG_PATH = ROOT / "Gripper_models/Environment_models" / "sensor_config.json"
OUTPUT_DIR = ROOT / "Gripper_models/Environment_models" / "hpc_results"
RIGS = ("top_north", "top_east", "top_south", "top_west")
KINDS = ("rgb", "depth_left", "depth_right")
CHESSBOARD = (9, 6)
SQUARE_M = 0.025
BOARD_POSES = (
    (-0.1125, -0.075, 0.60, 0.0, 0.0, 0.0),
    (-0.1900, -0.130, 0.55, 0.25, -0.30, 0.03),
    (-0.0300, -0.020, 0.65, -0.28, 0.32, -0.05),
    (-0.1800, -0.020, 0.70, 0.32, 0.25, 0.06),
    (-0.0400, -0.150, 0.75, -0.30, -0.28, -0.04),
    (-0.1125, -0.075, 0.80, 0.25, 0.25, 0.08),
    (-0.1600, -0.120, 0.50, 0.18, -0.22, -0.02),
    (-0.0200, -0.010, 0.58, -0.22, 0.30, 0.04),
)


def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def pose_matrix(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def board_pose(values):
    x, y, z, roll, pitch, yaw = values
    return pose_matrix((x, y, z), rpy_matrix(roll, pitch, yaw))


def usd_world(prim, UsdGeom, Usd):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T


def gf_matrix(transform, Gf):
    return Gf.Matrix4d(*[float(value) for value in transform.T.reshape(-1)])


def quaternion_from_rotation(rotation):
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            w = (rotation[2, 1] - rotation[1, 2]) / scale
            x = 0.25 * scale
            y = (rotation[0, 1] + rotation[1, 0]) / scale
            z = (rotation[0, 2] + rotation[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            w = (rotation[0, 2] - rotation[2, 0]) / scale
            x = (rotation[0, 1] + rotation[1, 0]) / scale
            y = 0.25 * scale
            z = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            w = (rotation[1, 0] - rotation[0, 1]) / scale
            x = (rotation[0, 2] + rotation[2, 0]) / scale
            y = (rotation[1, 2] + rotation[2, 1]) / scale
            z = 0.25 * scale
    return np.array([w, x, y, z], dtype=float)


def look_at_usd(eye, target):
    forward = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    back = -forward
    up = np.cross(back, right)
    rotation = np.column_stack((right, up, back))
    return quaternion_from_rotation(rotation)


def object_points():
    points = np.zeros((CHESSBOARD[0] * CHESSBOARD[1], 3), dtype=np.float32)
    for y in range(CHESSBOARD[1]):
        for x in range(CHESSBOARD[0]):
            points[y * CHESSBOARD[0] + x] = ((x + 1) * SQUARE_M, (y + 1) * SQUARE_M, 0.0)
    return points


def rotation_error_degrees(first, second):
    cosine = (np.trace(first.T @ second) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def run(mode, frames):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    width = config["resolution_width"]
    height = config["resolution_height"]
    resolution = (height, width)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "enable_crashreporter": False})
    sys.excepthook = sys.__excepthook__
    try:
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        with tempfile.TemporaryDirectory(prefix=".hpc_sensors_", dir=ROOT) as cache_dir:
            cache = Path(cache_dir)
            tree = ET.parse(SCENE_PATH)
            for mesh in tree.getroot().findall(".//mesh"):
                filename = mesh.get("filename")
                if filename and not Path(filename).is_absolute():
                    mesh.set("filename", str((SCENE_PATH.parent / filename).resolve()))
            runtime_urdf = cache / "runtime.urdf"
            tree.write(runtime_urdf, encoding="utf-8", xml_declaration=True)
            importer_config = URDFImporterConfig(
                urdf_path=str(runtime_urdf),
                usd_path=str(cache),
                merge_fixed_joints=False,
                merge_mesh=False,
                collision_from_visuals=False,
                collision_type="Convex Decomposition",
                allow_self_collision=True,
                fix_base=None,
            )
            output_path = URDFImporter(importer_config).import_urdf()
            print(f"URDF_IMPORT_COMPLETE={output_path}", flush=True)
            omni.usd.get_context().open_stage(output_path)
            print("USD_STAGE_OPENED", flush=True)
            for _ in range(10):
                app.update()
            print("USD_STAGE_UPDATED", flush=True)
            stage = omni.usd.get_context().get_stage()
            print("PHYSICS_VARIANT_SELECT", flush=True)
            stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
            print("PHYSICS_VARIANT_SELECTED", flush=True)
            physics_scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
            if not physics_scenes:
                physics_scenes = [UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").GetPrim()]
            for prim in physics_scenes:
                scene = UsdPhysics.Scene(prim)
                scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
                scene.CreateGravityMagnitudeAttr().Set(0.0)
            print(f"ZERO_GRAVITY_SCENES={len(physics_scenes)}", flush=True)
            dome = UsdLux.DomeLight.Define(stage, "/World/ambient_light")
            dome.CreateIntensityAttr().Set(1000.0)
            sun = UsdLux.DistantLight.Define(stage, "/World/sun_light")
            sun.CreateIntensityAttr().Set(2000.0)
            UsdGeom.Xformable(sun).AddRotateXOp().Set(-45.0)
            print("LIGHTING_READY", flush=True)

            def unique_frame(rig, kind):
                name = f"rgbd_{rig}_{kind}_optical_frame"
                matches = [prim for prim in stage.Traverse() if prim.GetName() == name]
                if len(matches) != 1:
                    raise RuntimeError(f"{name}: expected one prim, got {len(matches)}")
                return matches[0]

            sensors = {}
            for rig in RIGS:
                for kind in KINDS:
                    frame = unique_frame(rig, kind)
                    path = frame.GetPath().AppendChild(f"{rig}_{kind}_2k_camera")
                    rtx = RtxCamera(str(path), tick_rate=config["frame_rate_hz"])
                    prim = rtx.prims[0]
                    UsdGeom.Xformable(prim).AddRotateXOp().Set(180.0)
                    camera = UsdGeom.Camera(prim)
                    focal_length = config["external_focal_length_mm"] if rig.startswith("top_") else config["focal_length_mm"]
                    camera.GetFocalLengthAttr().Set(focal_length)
                    camera.GetHorizontalApertureAttr().Set(config["horizontal_aperture_mm"])
                    camera.GetVerticalApertureAttr().Set(config["vertical_aperture_mm"])
                    camera.GetClippingRangeAttr().Set(Gf.Vec2f(*config["clipping_range_m"]))
                    sensors[(rig, kind)] = {
                        "rtx": rtx,
                        "frame": frame,
                    }
                    print(f"CAMERA_CREATED={rig}/{kind}", flush=True)
            active_sensors = {}

            def get_sensor(rig, kind):
                key = (rig, kind)
                if key not in active_sensors:
                    while mode != "record" and len(active_sensors) >= 2:
                        oldest_key = next(iter(active_sensors))
                        active_sensors.pop(oldest_key)._invalidate_sensor()
                    active_sensors[key] = CameraSensor(
                        sensors[key]["rtx"],
                        resolution=resolution,
                        annotators=["rgb", "distance_to_image_plane"],
                    )
                return active_sensors[key]

            print("TIMELINE_PLAY", flush=True)
            omni.timeline.get_timeline_interface().play()
            for index in range(30):
                app.update()
                if (index + 1) % 10 == 0:
                    print(f"SENSOR_WARMUP={index + 1}/30", flush=True)
            print("SENSORS_INITIALIZED", flush=True)

            def capture(rig, kind, annotator="rgb"):
                for _ in range(30):
                    app.update()
                    data, _ = get_sensor(rig, kind).get_data(annotator)
                    if data is not None:
                        if mode == "calibrate":
                            for _ in range(4):
                                app.update()
                                settled, _ = get_sensor(rig, kind).get_data(annotator)
                                if settled is not None:
                                    data = settled
                        return data.numpy()
                raise RuntimeError(f"No {annotator} data from {rig}/{kind}")

            if mode == "record":
                eye = np.array([3.0, -2.2, 3.0])
                target = np.array([0.0, 0.0, 1.15])
                overview_rtx = RtxCamera(
                    "/World/overview_camera",
                    tick_rate=config["frame_rate_hz"],
                    positions=eye,
                    orientations=look_at_usd(eye, target),
                )
                overview_prim = overview_rtx.prims[0]
                overview_camera = UsdGeom.Camera(overview_prim)
                overview_camera.GetFocalLengthAttr().Set(config["focal_length_mm"])
                overview_camera.GetHorizontalApertureAttr().Set(config["horizontal_aperture_mm"])
                overview_camera.GetVerticalApertureAttr().Set(config["vertical_aperture_mm"])
                overview = CameraSensor(overview_rtx, resolution=resolution, annotators=["rgb"])
                manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
                titled = [item for item in manifest["objects"] if item.get("title")]
                closeups = []
                for bookshelf in ("bookshelf_west", "bookshelf_north", "bookshelf_south"):
                    candidates = [item for item in titled if item["bookshelf"] == bookshelf and item["size_class"] == "large"]
                    if candidates:
                        item = min(candidates, key=lambda entry: (len(entry["title"]), -entry["width"], -entry["height"]))
                        yaw = item["yaw"]
                        normal = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
                        target = np.array(item["position"], dtype=float) + np.array(
                            [normal[0] * item["depth"] / 2.0, normal[1] * item["depth"] / 2.0, item["height"] / 2.0]
                        )
                        distance = max(0.28, item["height"] * 1.55)
                        eye = target + normal * distance
                        rtx = RtxCamera(
                            f"/World/title_camera_{item['name']}",
                            tick_rate=config["frame_rate_hz"],
                            positions=eye,
                            orientations=look_at_usd(eye, target),
                        )
                        camera = UsdGeom.Camera(rtx.prims[0])
                        camera.GetFocalLengthAttr().Set(18.0)
                        camera.GetHorizontalApertureAttr().Set(config["horizontal_aperture_mm"])
                        camera.GetVerticalApertureAttr().Set(config["vertical_aperture_mm"])
                        camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.02, 2.0))
                        sensor = CameraSensor(rtx, resolution=resolution, annotators=["rgb"])
                        closeups.append({"sensor": sensor, "item": item})
                        print(f"TITLE_CLOSEUP={item['name']}/{item['size_class']}/{item['book_id']}/{item['title']}", flush=True)
                if len(closeups) != 3:
                    raise RuntimeError(f"预期三个书架的大篇幅书名特写，实际 {len(closeups)}")
                for _ in range(30):
                    app.update()

                video_path = OUTPUT_DIR / "final_sensor_demo.mp4"
                video_columns = 4
                video_rows = math.ceil((len(RIGS) + 1 + len(closeups)) / video_columns)
                video_size = f"{640 * video_columns}x{360 * video_rows}"
                ffmpeg_log = (OUTPUT_DIR / "ffmpeg.log").open("wb")
                process = subprocess.Popen(
                    [
                        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", video_size, "-r", "10", "-i", "-",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                        "-pix_fmt", "yuv420p", str(video_path),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=ffmpeg_log,
                    stderr=ffmpeg_log,
                )

                def read_rgb(sensor, label):
                    for _ in range(30):
                        app.update()
                        data, _ = sensor.get_data("rgb")
                        if data is not None:
                            return data.numpy()
                    raise RuntimeError(f"No RGB data from {label}")

                def panel(rgb, depth, label):
                    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    rgb = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(rgb, (0, 0), (640, 32), (0, 0, 0), thickness=-1)
                    cv2.putText(rgb, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
                    if depth is not None:
                        depth = np.squeeze(depth)
                        finite = np.isfinite(depth) & (depth > 0)
                        normalized = np.zeros_like(depth, dtype=np.float32)
                        if np.any(finite):
                            normalized[finite] = np.clip(depth[finite] / 3.0, 0.0, 1.0)
                        depth_color = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                        depth_color = cv2.resize(depth_color, (192, 108), interpolation=cv2.INTER_AREA)
                        rgb[244:352, 440:632] = depth_color
                        cv2.rectangle(rgb, (439, 243), (633, 353), (255, 255, 255), 1)
                        cv2.putText(rgb, "DEPTH", (448, 264), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                    return rgb

                labels = {
                    "upper": "WRIST UPPER RGB-D",
                    "lower": "WRIST LOWER RGB-D",
                    "top_north": "TOP NORTH RGB-D",
                    "top_east": "TOP EAST RGB-D",
                    "top_south": "TOP SOUTH RGB-D",
                    "top_west": "TOP WEST RGB-D",
                }
                for index in range(frames):
                    overview_rgb = read_rgb(overview, "overview")
                    tiles = [panel(overview_rgb, None, "FULL EXPERIMENT SCENE")]
                    for rig in RIGS:
                        rgb = capture(rig, "rgb", "rgb")
                        depth = capture(rig, "rgb", "distance_to_image_plane")
                        tiles.append(panel(rgb, depth, labels[rig]))
                    for closeup in closeups:
                        item = closeup["item"]
                        rgb = read_rgb(closeup["sensor"], item["name"])
                        label = f"TITLE {item['name']} {item['size_class'].upper()} #{item['book_id']}"
                        tiles.append(panel(rgb, None, label))
                    while len(tiles) < video_columns * video_rows:
                        info = np.zeros((360, 640, 3), dtype=np.uint8)
                        cv2.putText(info, f"{len(RIGS)} STEREO RIGS", (150, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.putText(info, f"{len(RIGS) * len(KINDS)} OPTICAL CAMERAS", (105, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                        tiles.append(info)
                    grid = np.vstack(
                        [np.hstack(tiles[row * video_columns:(row + 1) * video_columns]) for row in range(video_rows)]
                    )
                    process.stdin.write(grid.tobytes())
                    if index == frames - 1:
                        cv2.imwrite(str(OUTPUT_DIR / "final_overview.png"), grid)
                    if index % 20 == 0:
                        print(f"VIDEO_FRAME {index + 1}/{frames}", flush=True)
                process.stdin.close()
                return_code = process.wait(timeout=120)
                ffmpeg_log.close()
                if return_code != 0:
                    raise RuntimeError(f"ffmpeg failed: {return_code}")
                print(f"VIDEO_COMPLETE={video_path}", flush=True)
                return

            print("CALIBRATION_PREPARE", flush=True)
            imported_root = UsdGeom.Imageable(stage.GetDefaultPrim())
            previous_visibility = imported_root.GetVisibilityAttr().Get() or "inherited"
            visibility = [(imported_root, previous_visibility)]
            imported_root.CreateVisibilityAttr().Set("invisible")
            print("IMPORTED_SCENE_HIDDEN", flush=True)
            board = UsdGeom.Xform.Define(stage, "/World/calibration_board")
            for row in range(CHESSBOARD[1] + 1):
                for column in range(CHESSBOARD[0] + 1):
                    cube = UsdGeom.Cube.Define(stage, f"/World/calibration_board/square_{row}_{column}")
                    cube.GetSizeAttr().Set(SQUARE_M)
                    cube.GetDisplayColorAttr().Set([Gf.Vec3f(0.96, 0.96, 0.96) if (row + column) % 2 == 0 else Gf.Vec3f(0.02, 0.02, 0.02)])
                    xform = UsdGeom.Xformable(cube)
                    xform.AddTranslateOp().Set(Gf.Vec3f((column + 0.5) * SQUARE_M, (row + 0.5) * SQUARE_M, 0.0))
                    xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 0.02))

            def set_board(transform):
                xform = UsdGeom.Xformable(board)
                xform.ClearXformOpOrder()
                xform.AddTransformOp().Set(gf_matrix(transform, Gf))
                for _ in range(10):
                    app.update()

            def camera_intrinsics(rig):
                focal_mm = config["external_focal_length_mm"] if rig.startswith("top_") else config["focal_length_mm"]
                focal_px = width * focal_mm / config["horizontal_aperture_mm"]
                matrix = np.array(
                    [[focal_px, 0.0, width / 2.0], [0.0, focal_px, height / 2.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                return focal_px, matrix

            results = {"resolution": [width, height], "rig_count": len(RIGS), "camera_count": len(RIGS) * len(KINDS), "cameras": [], "stereo": []}
            points = object_points()

            def capture_checkerboard(rig, kind, world_override=None):
                print(f"CHECKERBOARD_START={rig}/{kind}", flush=True)
                camera_world = usd_world(sensors[(rig, kind)]["frame"], UsdGeom, Usd)
                world = camera_world @ current_relative if world_override is None else world_override
                print("CHECKERBOARD_SET_POSE", flush=True)
                set_board(world)
                print("CHECKERBOARD_CAPTURE_RGB", flush=True)
                rgb = capture(rig, kind, "rgb")
                print(f"CHECKERBOARD_RGB_SHAPE={rgb.shape}", flush=True)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                found, corners = cv2.findChessboardCornersSB(
                    gray, CHESSBOARD, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
                )
                detector = "SB"
                if not found:
                    found, corners = cv2.findChessboardCorners(gray, CHESSBOARD)
                    detector = "CLASSIC"
                print(f"CHECKERBOARD_FOUND={found}; DETECTOR={detector}", flush=True)
                if not found:
                    cv2.imwrite(str(OUTPUT_DIR / f"failed_{rig}_{kind}.png"), gray)
                    raise RuntimeError(f"Chessboard not found: {rig}/{kind}")
                if detector == "CLASSIC":
                    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001))
                print("CHECKERBOARD_SUBPIX", flush=True)
                actual_relative = np.linalg.inv(camera_world) @ world
                nominal_rvec = cv2.Rodrigues(actual_relative[:3, :3])[0]
                _, actual_k = camera_intrinsics(rig)
                projected, _ = cv2.projectPoints(points, nominal_rvec, actual_relative[:3, 3], actual_k, None)
                grid = corners.reshape(CHESSBOARD[1], CHESSBOARD[0], 1, 2)
                candidates = []
                for layout in (grid, grid.transpose(1, 0, 2, 3)):
                    candidates.extend(
                        (
                            layout.reshape(-1, 1, 2).copy(),
                            layout[:, ::-1].reshape(-1, 1, 2).copy(),
                            layout[::-1, :].reshape(-1, 1, 2).copy(),
                            layout[::-1, ::-1].reshape(-1, 1, 2).copy(),
                        )
                    )
                corners = min(
                    candidates,
                    key=lambda candidate: float(np.mean(np.linalg.norm(candidate - projected, axis=2))),
                )
                order_error = float(np.mean(np.linalg.norm(corners - projected, axis=2)))
                print(f"CHECKERBOARD_ORDER_ERROR={order_error:.4f}", flush=True)
                success, rvec, tvec = cv2.solvePnP(
                    points,
                    corners,
                    actual_k,
                    None,
                    rvec=nominal_rvec.copy(),
                    tvec=actual_relative[:3, 3].reshape(3, 1).copy(),
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                print(f"CHECKERBOARD_SOLVED={success}", flush=True)
                if not success:
                    raise RuntimeError(f"solvePnP failed: {rig}/{kind}")
                estimated_rotation = cv2.Rodrigues(rvec)[0]
                translation_error = float(np.linalg.norm(tvec.reshape(3) - actual_relative[:3, 3]))
                rotation_error = rotation_error_degrees(estimated_rotation, actual_relative[:3, :3])
                return corners, translation_error, rotation_error

            for rig in RIGS:
                focal, actual_k = camera_intrinsics(rig)
                for kind in KINDS:
                    print(f"CALIBRATING={rig}/{kind}", flush=True)
                    image_points = []
                    world_points = []
                    translation_errors = []
                    rotation_errors = []
                    for current_relative in map(board_pose, BOARD_POSES):
                        corners, translation_error, rotation_error = capture_checkerboard(rig, kind)
                        image_points.append(corners)
                        world_points.append(points.copy())
                        translation_errors.append(translation_error)
                        rotation_errors.append(rotation_error)
                    distortion_flags = (
                        cv2.CALIB_ZERO_TANGENT_DIST
                        | cv2.CALIB_FIX_K1
                        | cv2.CALIB_FIX_K2
                        | cv2.CALIB_FIX_K3
                        | cv2.CALIB_FIX_K4
                        | cv2.CALIB_FIX_K5
                        | cv2.CALIB_FIX_K6
                    )
                    print("CALIBRATE_CAMERA_START", flush=True)
                    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
                        world_points, image_points, (width, height), None, None, flags=distortion_flags
                    )
                    print("CALIBRATE_CAMERA_DONE", flush=True)
                    focal_error = max(abs(matrix[0, 0] - actual_k[0, 0]), abs(matrix[1, 1] - actual_k[1, 1])) / actual_k[0, 0]
                    record = {
                        "rig": rig,
                        "kind": kind,
                        "views": len(image_points),
                        "intrinsic_rms_px": float(rms),
                        "estimated_fx": float(matrix[0, 0]),
                        "estimated_fy": float(matrix[1, 1]),
                        "estimated_cx": float(matrix[0, 2]),
                        "estimated_cy": float(matrix[1, 2]),
                        "nominal_focal_px": float(focal),
                        "focal_relative_error": float(focal_error),
                        "principal_point_error_px": float(max(abs(matrix[0, 2] - actual_k[0, 2]), abs(matrix[1, 2] - actual_k[1, 2]))),
                        "extrinsic_translation_error_max_m": max(translation_errors),
                        "extrinsic_rotation_error_max_deg": max(rotation_errors),
                    }
                    record["passed"] = bool(rms < 1.0 and focal_error < 0.02 and record["principal_point_error_px"] < 5.0 and max(translation_errors) < 0.005 and max(rotation_errors) < 1.0)
                    results["cameras"].append(record)
                    print(f"INTRINSIC {rig}/{kind}: rms={rms:.4f}, extrinsic_t={max(translation_errors):.6f} m, extrinsic_r={max(rotation_errors):.4f} deg, pass={record['passed']}", flush=True)

                left_images = []
                right_images = []
                stereo_points = []
                for current_relative in map(board_pose, BOARD_POSES):
                    shared_world = usd_world(sensors[(rig, "depth_left")]["frame"], UsdGeom, Usd) @ current_relative
                    left_corners, _, _ = capture_checkerboard(rig, "depth_left", shared_world)
                    right_corners, _, _ = capture_checkerboard(rig, "depth_right", shared_world)
                    left_images.append(left_corners)
                    right_images.append(right_corners)
                    stereo_points.append(points.copy())
                initial_rotation = np.eye(3, dtype=np.float64)
                initial_translation = np.array([[-config["stereo_baseline_m"]], [0.0], [0.0]], dtype=np.float64)
                print(f"STEREO_CALCULATE_START={rig}", flush=True)
                try:
                    stereo_rms, _, _, _, _, rotation, translation, _, _ = cv2.stereoCalibrate(
                        stereo_points, left_images, right_images, actual_k, None, actual_k, None,
                        (width, height), initial_rotation, initial_translation,
                        flags=cv2.CALIB_FIX_INTRINSIC,
                    )
                except cv2.error as error:
                    print(f"STEREO_CV_ERROR={rig}: {error}", flush=True)
                    raise
                print(f"STEREO_CALCULATE_DONE={rig}", flush=True)
                baseline = float(np.linalg.norm(translation))
                baseline_error = abs(baseline - config["stereo_baseline_m"])
                rotation_error = rotation_error_degrees(rotation, np.eye(3))
                stereo_record = {
                    "rig": rig,
                    "views": len(stereo_points),
                    "stereo_rms_px": float(stereo_rms),
                    "baseline_m": baseline,
                    "baseline_error_m": float(baseline_error),
                    "relative_rotation_error_deg": rotation_error,
                }
                stereo_record["passed"] = bool(stereo_rms < 1.0 and baseline_error < 0.002 and rotation_error < 1.0)
                results["stereo"].append(stereo_record)
                print(f"STEREO {rig}: rms={stereo_rms:.4f}, baseline={baseline:.6f} m, error={baseline_error:.6f} m, pass={stereo_record['passed']}", flush=True)

            results["all_passed"] = all(record["passed"] for record in results["cameras"] + results["stereo"])
            result_path = OUTPUT_DIR / "calibration_results.json"
            result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            for imageable, value in visibility:
                imageable.GetVisibilityAttr().Set(value)
            stage.RemovePrim("/World/calibration_board")
            print(f"CALIBRATION_COMPLETE={result_path}; ALL_PASSED={results['all_passed']}", flush=True)
            if not results["all_passed"]:
                raise RuntimeError("One or more calibration checks failed")
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description="HPC 2K RGB-D calibration and video recording")
    parser.add_argument("--mode", choices=("calibrate", "record"), required=True)
    parser.add_argument("--frames", type=int, default=80, help="Number of video frames; 80 frames is 8 seconds")
    args = parser.parse_args(sys.argv[1:])
    try:
        run(args.mode, args.frames)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
