from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
import math
import os
import random
import re
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

from IK_controller.book_instructions import target_instruction

# 重复生成同一个场景：
# source .venv/bin/activate
# python -m Gripper_models.Generate_Bookshelf_Scene --seed 42
# 更换 --seed 的整数即可生成新的随机尺寸、颜色和横向排布。

ROOT = Path(__file__).resolve().parents[1]
BOOKSHELF_PATH = ROOT / "Gripper_models/Environment_models" / "bookshelf.urdf"
ARM_PATH = ROOT / "Gripper_models" / "vla_gripper_arm.urdf"
DEFAULT_OUTPUT = ROOT / "Gripper_models/Environment_models" / "bookshelf_scene.urdf"
DEFAULT_FULL_SCENE_OUTPUT = ROOT / "Gripper_models/Environment_models" / "vla_gripper_bookshelf_scene.urdf"
BOOK_LIST_PATH = ROOT / "Gripper_models/Book_List.md"
SPINE_ASSET_DIR = ROOT / "Gripper_models/Environment_models" / "book_spines"
BOOK_TITLE_FRACTION = 1.0
SPINE_PIXELS_PER_METER = 6000
FONT_CANDIDATES = (
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
)
BOOK_LENGTH_M = 0.200
BOOK_WIDTH_MIN_M = 0.020
BOOK_WIDTH_MAX_M = 0.070
BOOK_HEIGHT_MIN_M = 0.200
BOOK_HEIGHT_MAX_M = 0.300
BOOK_MASS_KG = 0.500
BOOK_GAP_M = 0.020
SHELF_DEPTH_M = 0.200
SHELF_CENTER_Y_M = -0.015
BOOKSHELF_OUTER_LENGTH_M = 0.800
BOOKSHELF_DEPTH_M = 0.230
BOARD_THICKNESS_M = 0.030
INNER_HALF_WIDTH_M = (BOOKSHELF_OUTER_LENGTH_M - BOARD_THICKNESS_M) / 2.0
SIDE_MARGIN_M = 0.005
TARGET_MAX_REACH_RADIUS_M = 0.720
COLORS = {
    "red": (1.0, 0.0, 0.0, 1.0),
    "orange": (1.0, 0.5, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0, 1.0),
    "green": (0.0, 0.65, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0, 1.0),
    "blue": (0.0, 0.0, 1.0, 1.0),
    "purple": (0.5, 0.0, 0.5, 1.0),
    "white": (1.0, 1.0, 1.0, 1.0),
}
CABINET_HEIGHT_M = 1.100
COMPARTMENT_CLEAR_HEIGHT_M = 0.350
SHELVES = (
    {"name": "space_350_lower", "bottom": CABINET_HEIGHT_M, "clear_height": COMPARTMENT_CLEAR_HEIGHT_M},
    {"name": "space_350_middle", "bottom": CABINET_HEIGHT_M + COMPARTMENT_CLEAR_HEIGHT_M + BOARD_THICKNESS_M, "clear_height": COMPARTMENT_CLEAR_HEIGHT_M},
    {"name": "space_350_upper", "bottom": CABINET_HEIGHT_M + 2.0 * (COMPARTMENT_CLEAR_HEIGHT_M + BOARD_THICKNESS_M), "clear_height": COMPARTMENT_CLEAR_HEIGHT_M},
)
BOOKSHELF_TOTAL_HEIGHT_M = CABINET_HEIGHT_M + 3.0 * COMPARTMENT_CLEAR_HEIGHT_M + 3.0 * BOARD_THICKNESS_M
SQUARE_HALF_SIDE_M = BOOKSHELF_OUTER_LENGTH_M / 2.0
BOOKSHELF_CENTER_DISTANCE_M = SQUARE_HALF_SIDE_M + BOOKSHELF_DEPTH_M / 2.0
BOOKSHELF_PLACEMENTS = (
    {"name": "bookshelf_west", "position": (-BOOKSHELF_CENTER_DISTANCE_M, 0.0, 0.0), "yaw": math.pi / 2.0},
    {"name": "bookshelf_north", "position": (0.0, BOOKSHELF_CENTER_DISTANCE_M, 0.0), "yaw": 0.0},
    {"name": "bookshelf_south", "position": (0.0, -BOOKSHELF_CENTER_DISTANCE_M, 0.0), "yaw": math.pi},
)
TITLE_CAMERA_BY_BOOKSHELF = {
    "bookshelf_west": "top_east",
    "bookshelf_north": "top_south",
    "bookshelf_south": "top_north",
}
EXTERNAL_SENSORS = (
    {"name": "top_north", "position": (0.0, SQUARE_HALF_SIDE_M, BOOKSHELF_TOTAL_HEIGHT_M + 0.010), "target": (0.0, -SQUARE_HALF_SIDE_M, 1.670)},
    {"name": "top_east", "position": (SQUARE_HALF_SIDE_M, 0.0, BOOKSHELF_TOTAL_HEIGHT_M + 0.010), "target": (-SQUARE_HALF_SIDE_M, 0.0, 1.670)},
    {"name": "top_south", "position": (0.0, -SQUARE_HALF_SIDE_M, BOOKSHELF_TOTAL_HEIGHT_M + 0.010), "target": (0.0, SQUARE_HALF_SIDE_M, 1.670)},
    {"name": "top_west", "position": (-SQUARE_HALF_SIDE_M, 0.0, BOOKSHELF_TOTAL_HEIGHT_M + 0.010), "target": (SQUARE_HALF_SIDE_M, 0.0, 1.670)},
)


def float_text(value):
    return f"{value:.12g}"


def vector_text(values):
    return " ".join(float_text(value) for value in values)


def random_object(rng, shelf):
    thickness = rng.uniform(BOOK_WIDTH_MIN_M, BOOK_WIDTH_MAX_M)
    height = rng.uniform(BOOK_HEIGHT_MIN_M, BOOK_HEIGHT_MAX_M)
    return {
        "kind": "book",
        "shelf": shelf["name"],
        "color": rng.choice(tuple(COLORS)),
        "width": thickness,
        "depth": BOOK_LENGTH_M,
        "height": height,
        "mass": BOOK_MASS_KG,
        "dimensions": {"thickness": thickness, "length": BOOK_LENGTH_M, "height": height},
    }


def load_book_list(path=BOOK_LIST_PATH):
    entries = {"large": [], "small": []}
    pattern = re.compile(r"^-\s+(\d{3})｜《(.+)》\s*$")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        book_id = int(match.group(1))
        size_class = "large" if book_id <= 250 else "small"
        entries[size_class].append({"book_id": match.group(1), "title": match.group(2), "size_class": size_class})
    all_entries = entries["large"] + entries["small"]
    ids = [int(e["book_id"]) for e in all_entries]
    if not ids or ids != sorted(set(ids)) or ids[0] < 1 or ids[-1] > 500:
        raise ValueError(f"{path} 书号须唯一且按原编号递增，可保留空号")
    if len({e["title"] for e in all_entries}) != len(ids):
        raise ValueError(f"{path} 存在重复书名")
    return entries


# Stable label IDs, in object order. Only names outside the preferred catalogue
# were redrawn. This keeps all positional voice references on the same slots.
SEED42_LABELS = """
170 168 136 135 117 019 205 183 137 063 153 245 115 222 089 243
065 124 109 067 057 186 178 030 123 211 200 058 022 241 108 180
113 114 240 027 121 142 226 177 031 220 050 070 085 191 004 059
185 239 060 033 149 143 233 248 126 105 026 155 225 212 207 232
141 217 062 147 110 056 093 071 072 125 214 195 133 003 230 049
055 079 182 151 193 036 078 091 165 040 192 166 052 081 075 014
012 228 076 238 122 073 088 161 051 138 242
""".split()
MUST_INCLUDE = "049 050 051 052 057 058 059 063 070 071 075 076 108 109 110 113 114".split()


def assign_book_titles(objects, rng, book_list_path=BOOK_LIST_PATH, *, seed=None):
    books = [item for item in objects if item["kind"] == "book"]
    entries = load_book_list(book_list_path)
    for item in books:
        item.setdefault("size_class", "large")
    for size_class, available_entries in entries.items():
        selected_books = [item for item in books if item["size_class"] == size_class]
        if len(selected_books) > len(available_entries):
            raise ValueError(f"{size_class} 书本超过书目容量，无法保证书名不重复")
        by_id = {e["book_id"]: e for e in available_entries}
        standard = Path(book_list_path).resolve() == BOOK_LIST_PATH and size_class == "large"
        if standard and seed == 42 and len(selected_books) == len(SEED42_LABELS):
            selected_entries = [by_id[key] for key in SEED42_LABELS]
        else:
            required = MUST_INCLUDE if standard and len(selected_books) >= len(MUST_INCLUDE) else []
            selected_entries = [by_id[key] for key in required]
            pool = [e for e in available_entries if e["book_id"] not in required]
            selected_entries.extend(rng.sample(pool, len(selected_books) - len(required)))
            rng.shuffle(selected_entries)
        for item, entry in zip(selected_books, selected_entries):
            item.update(entry)
            item["spine_texture"] = f"book_spines/{item['name']}.png"
            item["spine_mesh"] = f"book_spines/{item['name']}.obj"
            item["title_camera"] = TITLE_CAMERA_BY_BOOKSHELF[item["bookshelf"]]
    return len(books)


def generate_objects(seed, book_list_path=BOOK_LIST_PATH):
    rng = random.Random(seed)
    objects = []
    for placement in BOOKSHELF_PLACEMENTS:
        for shelf in SHELVES:
            left = -INNER_HALF_WIDTH_M + SIDE_MARGIN_M
            right = INNER_HALF_WIDTH_M - SIDE_MARGIN_M
            x = left + rng.uniform(0.0, 0.030)
            failed_attempts = 0
            while failed_attempts < 30 and x < right:
                item = random_object(rng, shelf)
                if x + item["width"] > right:
                    failed_attempts += 1
                    continue
                local_position = (x + item["width"] / 2.0, SHELF_CENTER_Y_M, shelf["bottom"])
                lx, ly, lz = local_position
                yaw = placement["yaw"]
                px, py, pz = placement["position"]
                item["bookshelf"] = placement["name"]
                item["local_position"] = local_position
                item["position"] = (
                    px + math.cos(yaw) * lx - math.sin(yaw) * ly,
                    py + math.sin(yaw) * lx + math.cos(yaw) * ly,
                    pz + lz,
                )
                item["yaw"] = yaw
                item["name"] = f"object_{len(objects) + 1:03d}"
                objects.append(item)
                x += item["width"] + BOOK_GAP_M
                failed_attempts = 0
    for placement in BOOKSHELF_PLACEMENTS:
        for shelf in SHELVES:
            row = [item for item in objects if item["bookshelf"] == placement["name"] and item["shelf"] == shelf["name"]]
            for row_index, item in enumerate(row, 1):
                item["row_index"] = row_index
                item["row_count"] = len(row)
    assign_book_titles(objects, rng, book_list_path, seed=seed)
    for item in objects:
        radius = math.hypot(item["position"][0], item["position"][1])
        item["graspable"] = item["kind"] == "book" and radius <= TARGET_MAX_REACH_RADIUS_M
    return objects


def validate_bookshelf_layout():
    footprints = []
    for placement in BOOKSHELF_PLACEMENTS:
        yaw = placement["yaw"]
        px, py, _ = placement["position"]
        half_x = abs(math.cos(yaw)) * BOOKSHELF_OUTER_LENGTH_M / 2.0 + abs(math.sin(yaw)) * BOOKSHELF_DEPTH_M / 2.0
        half_y = abs(math.sin(yaw)) * BOOKSHELF_OUTER_LENGTH_M / 2.0 + abs(math.cos(yaw)) * BOOKSHELF_DEPTH_M / 2.0
        footprints.append((placement["name"], px - half_x, px + half_x, py - half_y, py + half_y))
    for index, first in enumerate(footprints):
        for second in footprints[index + 1:]:
            overlap_x = min(first[2], second[2]) - max(first[1], second[1])
            overlap_y = min(first[4], second[4]) - max(first[3], second[3])
            assert overlap_x <= 1e-9 or overlap_y <= 1e-9, f"书架拐角重叠: {first[0]} / {second[0]}"


def validate_objects(objects):
    for placement in BOOKSHELF_PLACEMENTS:
        for shelf in SHELVES:
            row = [item for item in objects if item["bookshelf"] == placement["name"] and item["shelf"] == shelf["name"]]
            assert row, f"{placement['name']} / {shelf['name']} 没有生成物体"
            previous_right = None
            for item in row:
                x, y, z = item["local_position"]
                width = item["width"]
                assert item["kind"] == "book"
                assert item["color"] in COLORS
                assert math.isclose(item["mass"], BOOK_MASS_KG, abs_tol=1e-12)
                assert math.isclose(y, SHELF_CENTER_Y_M, abs_tol=1e-12)
                assert math.isclose(z, shelf["bottom"], abs_tol=1e-12)
                assert y - item["depth"] / 2.0 >= SHELF_CENTER_Y_M - SHELF_DEPTH_M / 2.0 - 1e-9
                assert y + item["depth"] / 2.0 <= SHELF_CENTER_Y_M + SHELF_DEPTH_M / 2.0 + 1e-9
                assert x - width / 2.0 >= -INNER_HALF_WIDTH_M + SIDE_MARGIN_M - 1e-9
                assert x + width / 2.0 <= INNER_HALF_WIDTH_M - SIDE_MARGIN_M + 1e-9
                assert item["height"] <= shelf["clear_height"] + 1e-9
                assert math.isclose(item["yaw"], placement["yaw"], abs_tol=1e-12)
                if previous_right is not None:
                    gap = x - width / 2.0 - previous_right
                    assert math.isclose(gap, BOOK_GAP_M, abs_tol=1e-9), f"{item['name']} 间距不是 20 mm: {gap}"
                previous_right = x + width / 2.0
                assert math.isclose(item["dimensions"]["length"], BOOK_LENGTH_M)
                assert BOOK_WIDTH_MIN_M <= item["dimensions"]["thickness"] <= BOOK_WIDTH_MAX_M
                assert BOOK_HEIGHT_MIN_M <= item["height"] <= BOOK_HEIGHT_MAX_M
    books = [item for item in objects if item["kind"] == "book"]
    titled_books = [item for item in books if item["title"] is not None]
    assert len(titled_books) == round(len(books) * BOOK_TITLE_FRACTION)
    assert len({item["book_id"] for item in titled_books}) == len(titled_books)
    for item in books:
        assert item["size_class"] in ("large", "small")
        assert item["title"] and item["book_id"]
        assert item["title_camera"] == TITLE_CAMERA_BY_BOOKSHELF[item["bookshelf"]]
        expected_ids = range(1, 251) if item["size_class"] == "large" else range(251, 501)
        assert int(item["book_id"]) in expected_ids
        assert item["spine_texture"] and item["spine_mesh"]
        assert item["title"] in target_instruction(item)


def add_inertial(link, item):
    height = item["height"]
    mass = item["mass"]
    x = item["dimensions"]["thickness"]
    y = item["dimensions"]["length"]
    z = height
    ixx = mass * (y * y + z * z) / 12.0
    iyy = mass * (x * x + z * z) / 12.0
    izz = mass * (x * x + y * y) / 12.0
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=f"0 0 {float_text(height / 2.0)}", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=float_text(mass))
    ET.SubElement(
        inertial,
        "inertia",
        ixx=float_text(ixx),
        ixy="0",
        ixz="0",
        iyy=float_text(iyy),
        iyz="0",
        izz=float_text(izz),
    )


def add_geometry(element, item):
    geometry = ET.SubElement(element, "geometry")
    if item["kind"] == "book":
        dimensions = item["dimensions"]
        size = (dimensions["thickness"], dimensions["length"], dimensions["height"])
        ET.SubElement(geometry, "box", size=vector_text(size))
    else:
        ET.SubElement(
            geometry,
            "cylinder",
            radius=float_text(item["dimensions"]["radius"]),
            length=float_text(item["height"]),
        )


def find_font(font_path=None):
    candidates = (font_path,) if font_path is not None else FONT_CANDIDATES
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    raise FileNotFoundError("找不到支持中文的粗体字体；请用 --font 指定 NotoSansCJK-Bold.ttc 或 DroidSansFallbackFull.ttf")


def write_spine_assets(item, asset_dir=SPINE_ASSET_DIR, font_path=None):
    asset_dir.mkdir(parents=True, exist_ok=True)
    texture_path = asset_dir / f"{item['name']}.png"
    mesh_path = asset_dir / f"{item['name']}.obj"
    material_path = asset_dir / f"{item['name']}.mtl"
    spine_width = item["width"] * 0.88
    spine_height = item["height"] * 0.90
    width = max(64, int(round(spine_width * SPINE_PIXELS_PER_METER)))
    height = max(64, int(round(spine_height * SPINE_PIXELS_PER_METER)))
    background = tuple(int(round(channel * 255.0)) for channel in COLORS[item["color"]][:3])
    luminance = sum(channel * weight for channel, weight in zip(background, (0.2126, 0.7152, 0.0722)))
    foreground = (15, 15, 15) if luminance > 150 else (250, 250, 250)
    outline = (250, 250, 250) if luminance > 150 else (15, 15, 15)
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    title = item["title"]
    margin_x = max(2, int(width * 0.07))
    margin_y = max(2, int(height * 0.035))
    layouts = []
    for columns in range(1, min(4, len(title)) + 1):
        rows = math.ceil(len(title) / columns)
        cell_width = (width - 2 * margin_x) / columns
        cell_height = (height - 2 * margin_y) / rows
        font_size = max(8, int(min(cell_width, cell_height) * 0.88))
        layouts.append((font_size, columns, rows, cell_width, cell_height))
    font_size, columns, _, cell_width, cell_height = max(layouts, key=lambda layout: layout[0])
    font = ImageFont.truetype(str(find_font(font_path)), font_size)
    stroke_width = max(1, font_size // 28)
    for index, character in enumerate(title):
        column = index // math.ceil(len(title) / columns)
        row = index % math.ceil(len(title) / columns)
        x = width - margin_x - (column + 0.5) * cell_width
        y = margin_y + (row + 0.5) * cell_height
        bbox = draw.textbbox((0, 0), character, font=font, stroke_width=stroke_width)
        draw.text(
            (x - (bbox[0] + bbox[2]) / 2.0, y - (bbox[1] + bbox[3]) / 2.0),
            character,
            font=font,
            fill=foreground,
            stroke_width=stroke_width,
            stroke_fill=outline,
        )
    image.save(texture_path, optimize=True)
    item["spine_text_height_m"] = font_size / SPINE_PIXELS_PER_METER
    material_name = f"{item['name']}_spine"
    material_path.write_text(
        f"newmtl {material_name}\nKd 1.0 1.0 1.0\nKa 0.0 0.0 0.0\nKs 0.0 0.0 0.0\nd 1.0\nmap_Kd {texture_path.name}\n",
        encoding="utf-8",
    )
    half_width = spine_width / 2.0
    half_height = spine_height / 2.0
    mesh_path.write_text(
        f"mtllib {material_path.name}\no {item['name']}_spine\n"
        f"v {-half_width:.9f} 0 {-half_height:.9f}\n"
        f"v {half_width:.9f} 0 {-half_height:.9f}\n"
        f"v {half_width:.9f} 0 {half_height:.9f}\n"
        f"v {-half_width:.9f} 0 {half_height:.9f}\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 -1 0\n"
        f"usemtl {material_name}\nf 1/1/1 2/2/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )


def write_spine_radar_asset(item, asset_dir=SPINE_ASSET_DIR):
    asset_dir.mkdir(parents=True, exist_ok=True)
    width, height = item["width"] / 2.0, item["height"] / 2.0
    path = asset_dir / f"{item['name']}_radar.obj"
    path.write_text(
        f"o {item['name']}_spine_radar\n"
        f"v {-width:.9f} 0 {-height:.9f}\n"
        f"v {width:.9f} 0 {-height:.9f}\n"
        f"v {width:.9f} 0 {height:.9f}\n"
        f"v {-width:.9f} 0 {height:.9f}\n"
        "vn 0 -1 0\nf 1//1 2//1 3//1 4//1\n",
        encoding="utf-8",
    )
    item["spine_radar_mesh"] = f"book_spines/{path.name}"


def build_scene(objects, seed, asset_dir=SPINE_ASSET_DIR, font_path=None):
    bookshelf = ET.parse(BOOKSHELF_PATH).getroot()
    root = ET.Element("robot", name="bookshelf_scene")
    root.append(ET.Comment(f" seed={seed}；三个 0.800 m 书架固定并围成内部 0.800 m 正方形，开口朝 +X；书为独立 floating 刚体；单位: m。 "))
    root.append(ET.Comment(" 每本书质量固定为 0.5 kg；书脊厚度沿 X，长度沿 Y，高度沿 Z；相邻书净间距 0.020 m。 "))
    for material in bookshelf.findall("material"):
        root.append(copy.deepcopy(material))
    for name, rgba in COLORS.items():
        material = ET.SubElement(root, "material", name=f"object_{name}")
        ET.SubElement(material, "color", rgba=vector_text(rgba))
    for item in objects:
        if item["kind"] != "book" or item["title"] is None:
            continue
        write_spine_assets(item, asset_dir, font_path)
        material = ET.SubElement(root, "material", name=f"{item['name']}_spine")
        ET.SubElement(material, "color", rgba="1 1 1 1")
        ET.SubElement(material, "texture", filename=item["spine_texture"])
    root.append(copy.deepcopy(bookshelf.find("./link[@name='world']")))
    bookshelf_link = bookshelf.find("./link[@name='bookshelf']")
    for placement in BOOKSHELF_PLACEMENTS:
        name = placement["name"]
        link = copy.deepcopy(bookshelf_link)
        link.set("name", name)
        root.append(link)
        joint = ET.SubElement(root, "joint", name=f"world_to_{name}", type="fixed")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(
            joint,
            "origin",
            xyz=vector_text(placement["position"]),
            rpy=vector_text((0.0, 0.0, placement["yaw"])),
        )

    for item in objects:
        name = item["name"]
        link = ET.SubElement(root, "link", name=name)
        add_inertial(link, item)
        for tag in ("visual", "collision"):
            element = ET.SubElement(link, tag)
            ET.SubElement(element, "origin", xyz=f"0 0 {float_text(item['height'] / 2.0)}", rpy="0 0 0")
            add_geometry(element, item)
            if tag == "visual":
                ET.SubElement(element, "material", name=f"object_{item['color']}")
        if item["kind"] == "book" and item["title"] is not None:
            spine = ET.SubElement(link, "visual", name="spine_title")
            ET.SubElement(
                spine,
                "origin",
                xyz=vector_text((0.0, -item["depth"] / 2.0 - 0.0003, item["height"] / 2.0)),
                rpy="0 0 0",
            )
            geometry = ET.SubElement(spine, "geometry")
            ET.SubElement(geometry, "mesh", filename=item["spine_mesh"])
            ET.SubElement(spine, "material", name=f"{name}_spine")
        radar_spine = ET.SubElement(link, "visual", name=f"{name}_spine_radar")
        ET.SubElement(
            radar_spine,
            "origin",
            xyz=vector_text((0.0, -item["depth"] / 2.0 - 0.00006, item["height"] / 2.0)),
            rpy="0 0 0",
        )
        write_spine_radar_asset(item, asset_dir)
        geometry = ET.SubElement(radar_spine, "geometry")
        ET.SubElement(geometry, "mesh", filename=item["spine_radar_mesh"])
        joint = ET.SubElement(root, "joint", name=f"{name}_joint", type="floating")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "origin", xyz=vector_text(item["position"]), rpy=vector_text((0.0, 0.0, item["yaw"])))
    ET.indent(root, space="  ")
    return root


def look_at_rpy(position, target):
    forward = [target[index] - position[index] for index in range(3)]
    norm = math.sqrt(sum(value * value for value in forward))
    forward = [value / norm for value in forward]
    left = [-forward[1], forward[0], 0.0]
    left_norm = math.sqrt(left[0] * left[0] + left[1] * left[1])
    left = [value / left_norm for value in left]
    up = [
        forward[1] * left[2] - forward[2] * left[1],
        forward[2] * left[0] - forward[0] * left[2],
        forward[0] * left[1] - forward[1] * left[0],
    ]
    matrix = ((forward[0], left[0], up[0]), (forward[1], left[1], up[1]), (forward[2], left[2], up[2]))
    roll = math.atan2(matrix[2][1], matrix[2][2])
    pitch = math.atan2(-matrix[2][0], math.hypot(matrix[2][1], matrix[2][2]))
    yaw = math.atan2(matrix[1][0], matrix[0][0])
    return roll, pitch, yaw


def add_external_rgbd_sensors(root):
    optical_rpy = (-math.pi / 2.0, 0.0, -math.pi / 2.0)
    for sensor in EXTERNAL_SENSORS:
        name = sensor["name"]
        body = f"rgbd_{name}_link"
        mount_rpy = look_at_rpy(sensor["position"], sensor["target"])
        for suffix in ("link", "rgb_optical_frame", "depth_left_optical_frame", "depth_right_optical_frame"):
            ET.SubElement(root, "link", name=f"rgbd_{name}_{suffix}" if suffix != "link" else body)
        mount = ET.SubElement(root, "joint", name=f"rgbd_{name}_mount_joint", type="fixed")
        ET.SubElement(mount, "parent", link="world")
        ET.SubElement(mount, "child", link=body)
        ET.SubElement(mount, "origin", xyz=vector_text(sensor["position"]), rpy=vector_text(mount_rpy))
        for kind, y in (("rgb", 0.0), ("depth_left", 0.025), ("depth_right", -0.025)):
            optical = ET.SubElement(root, "joint", name=f"rgbd_{name}_{kind}_optical_joint", type="fixed")
            ET.SubElement(optical, "parent", link=body)
            ET.SubElement(optical, "child", link=f"rgbd_{name}_{kind}_optical_frame")
            ET.SubElement(optical, "origin", xyz=vector_text((0.0, y, 0.0)), rpy=vector_text(optical_rpy))


def build_sensor_scene(environment):
    root = ET.Element("robot", name="bookshelf_sensor_scene")
    for child in environment:
        if child.tag not in ("material", "link", "joint"):
            continue
        root.append(copy.deepcopy(child))
    add_external_rgbd_sensors(root)
    ET.indent(root, space="  ")
    return root


def build_full_scene(environment, output_dir=None):
    arm = ET.parse(ARM_PATH).getroot()
    mesh_root = Path(os.path.relpath(ARM_PATH.parent, output_dir or DEFAULT_FULL_SCENE_OUTPUT.parent))
    root = ET.Element("robot", name="vla_gripper_bookshelf_scene")
    root.append(ET.Comment(" 碰撞: 仅机械臂父子直连零件例外；其他机械臂零件、书架和物体均保留碰撞。 "))
    root.append(ET.Comment(" Isaac Sim 导入时设置 allow_self_collision=True、merge_fixed_joints=False。 "))
    root.append(ET.Comment(" 启动: source .venv/bin/activate && python -m Gripper_models.View_Experiment "))
    for child in arm:
        if child.tag not in ("material", "link", "joint"):
            continue
        element = copy.deepcopy(child)
        for mesh in element.findall(".//mesh"):
            filename = mesh.get("filename")
            if filename and not Path(filename).is_absolute():
                mesh.set("filename", str(mesh_root / filename))
        root.append(element)
    for child in environment:
        if child.tag not in ("material", "link", "joint"):
            continue
        if child.tag == "link" and child.get("name") == "world":
            continue
        root.append(copy.deepcopy(child))
    add_external_rgbd_sensors(root)
    root.append(ET.Comment(" 四套外部 RGB-D 双目统一为 2560x1440、15 Hz；手上 down 为 RGB-D，up 为平行后启用的高精度激光雷达。 "))
    ET.indent(root, space="  ")
    return root


def manifest_data(objects, seed, book_list_path=BOOK_LIST_PATH):
    books = [item for item in objects if item["kind"] == "book"]
    titled_books = [item for item in books if item["title"] is not None]
    return {
        "seed": seed,
        "units": "m",
        "bookshelf": str(BOOKSHELF_PATH.relative_to(ROOT)),
        "book_list": str(book_list_path),
        "book_title_fraction": BOOK_TITLE_FRACTION,
        "book_count": len(books),
        "titled_book_count": len(titled_books),
        "large_titled_book_count": sum(item["size_class"] == "large" for item in titled_books),
        "small_titled_book_count": sum(item["size_class"] == "small" for item in titled_books),
        "opening_direction": "+X",
        "inner_square_side": 2.0 * SQUARE_HALF_SIDE_M,
        "bookshelf_placements": BOOKSHELF_PLACEMENTS,
        "external_sensors": EXTERNAL_SENSORS,
        "sensor_config": "Gripper_models/Environment_models/sensor_config.json",
        "bookshelf_outer_length_m": BOOKSHELF_OUTER_LENGTH_M,
        "bookshelf_total_height_m": BOOKSHELF_TOTAL_HEIGHT_M,
        "cabinet_height_m": CABINET_HEIGHT_M,
        "compartment_clear_height_m": COMPARTMENT_CLEAR_HEIGHT_M,
        "bookshelf_depth_m": BOOKSHELF_DEPTH_M,
        "shelf_usable_depth_m": SHELF_DEPTH_M,
        "backboard_thickness_m": BOARD_THICKNESS_M,
        "book_length_m": BOOK_LENGTH_M,
        "book_mass_kg": BOOK_MASS_KG,
        "book_width_range_m": [BOOK_WIDTH_MIN_M, BOOK_WIDTH_MAX_M],
        "book_height_range_m": [BOOK_HEIGHT_MIN_M, BOOK_HEIGHT_MAX_M],
        "side_margin": SIDE_MARGIN_M,
        "book_gap_m": BOOK_GAP_M,
        "title_policy": "every book has a title and spine text; sampled without replacement within its size class",
        "target_policy": {
            "max_reach_radius_m": TARGET_MAX_REACH_RADIUS_M,
            "corner_books_excluded": False,
            "selection": "only books within the controllable radius and passing IK/collision checks",
        },
        "objects": [
            {
                "name": item["name"],
                "kind": item["kind"],
                "graspable": item["graspable"],
                "bookshelf": item["bookshelf"],
                "shelf": item["shelf"],
                "color": item["color"],
                "width": item["width"],
                "depth": item["depth"],
                "height": item["height"],
                "mass": item["mass"],
                "dimensions": item["dimensions"],
                "row_index": item["row_index"],
                "row_count": item["row_count"],
                "title": item["title"],
                "instruction": target_instruction(item),
                "book_id": item["book_id"],
                "size_class": item["size_class"],
                "spine_texture": item.get("spine_texture"),
                "spine_mesh": item.get("spine_mesh"),
                "spine_text_height_m": item.get("spine_text_height_m"),
                "title_camera": item.get("title_camera"),
                "local_position": item["local_position"],
                "position": item["position"],
                "yaw": item["yaw"],
            }
            for item in objects
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="随机生成书架和单排物体 URDF 场景")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--book-list", type=Path, default=BOOK_LIST_PATH, help="大篇幅 001—250、小篇幅 251—500 的书单")
    parser.add_argument("--font", type=Path, help="支持中文的字体路径；默认自动查找 Noto Sans CJK Bold")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出书架和物体 URDF 路径")
    parser.add_argument("--full-scene-output", type=Path, default=DEFAULT_FULL_SCENE_OUTPUT, help="输出完整场景 URDF 路径")
    parser.add_argument("--sensor-scene-output", type=Path, help="可选：输出不含机械臂的预扫描传感器场景")
    args = parser.parse_args()
    validate_bookshelf_layout()
    objects = generate_objects(args.seed, args.book_list.resolve())
    validate_objects(objects)
    output = args.output.resolve()
    root = build_scene(objects, args.seed, output.parent / "book_spines", args.font)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    manifest = output.with_suffix(".json")
    manifest.write_text(json.dumps(manifest_data(objects, args.seed, args.book_list.resolve()), indent=2, ensure_ascii=False), encoding="utf-8")
    full_output = args.full_scene_output.resolve()
    full_output.parent.mkdir(parents=True, exist_ok=True)
    if full_output.parent != output.parent:
        for item in objects:
            if item["kind"] == "book" and item["title"] is not None:
                write_spine_assets(item, full_output.parent / "book_spines", args.font)
    ET.ElementTree(build_full_scene(root, full_output.parent)).write(full_output, encoding="utf-8", xml_declaration=True)
    if args.sensor_scene_output is not None:
        sensor_output = args.sensor_scene_output.resolve()
        sensor_output.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(build_sensor_scene(root)).write(sensor_output, encoding="utf-8", xml_declaration=True)
    print(f"SCENE_GENERATED: {output}")
    print(f"SCENE_MANIFEST: {manifest}")
    print(f"FULL_SCENE_GENERATED: {full_output}")
    for placement in BOOKSHELF_PLACEMENTS:
        for shelf in SHELVES:
            row = [item for item in objects if item["bookshelf"] == placement["name"] and item["shelf"] == shelf["name"]]
            books = sum(item["kind"] == "book" for item in row)
            cylinders = sum(item["kind"] == "cylinder" for item in row)
            print(f"{placement['name']} / {shelf['name']}: objects={len(row)}, books={books}, cylinders={cylinders}")
    books = [item for item in objects if item["kind"] == "book"]
    titled_books = [item for item in books if item["title"] is not None]
    print(f"BOOKSHELF_LENGTH_MM={BOOKSHELF_OUTER_LENGTH_M * 1000:.0f}")
    print(f"BOOKSHELF_TOTAL_HEIGHT_MM={BOOKSHELF_TOTAL_HEIGHT_M * 1000:.0f}")
    print(f"COMPARTMENT_CLEAR_HEIGHT_MM={COMPARTMENT_CLEAR_HEIGHT_M * 1000:.0f}")
    print(f"BOOK_WIDTH_RANGE_MM={BOOK_WIDTH_MIN_M * 1000:.0f}-{BOOK_WIDTH_MAX_M * 1000:.0f}")
    print(f"BOOK_HEIGHT_RANGE_MM={BOOK_HEIGHT_MIN_M * 1000:.0f}-{BOOK_HEIGHT_MAX_M * 1000:.0f}")
    print(f"BOOK_MASS_KG={BOOK_MASS_KG:.3f}")
    print(f"BOOK_GAP_MM={BOOK_GAP_M * 1000:.0f}")
    print(f"TOTAL_OBJECTS={len(objects)}")
    print(f"TOTAL_BOOKS={len(books)}")
    print(f"TITLED_BOOKS={len(titled_books)} ({len(titled_books) / len(books):.1%})")
    print(f"LARGE_TITLED_BOOKS={sum(item['size_class'] == 'large' for item in titled_books)}")
    print(f"UNIQUE_TITLE_IDS={len({item['book_id'] for item in titled_books})}")


if __name__ == "__main__":
    main()
