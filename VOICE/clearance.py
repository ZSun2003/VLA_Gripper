"""Strict book-to-arm distance for the frozen shelf, in world coordinates."""

import xml.etree.ElementTree as ET
import json
from functools import lru_cache
import numpy as np
import coal
from .tracks import scene_files, OriginalTrack as Track, HERE, SOURCE_BANK as BANK, STAGES, NAMES, check
from IK_controller.Workspace_Scan import parse_origin, forward_kinematics, mesh_bounds
from IK_controller.collision_model import yaw_transform

OUT = HERE / "reports" / "clearance"
FINGERS = {"finger_left", "finger_right"}
LINKS = ("base", "lift", "link1", "link2", "link3", "link4", "link5", "gripper")
MARGIN = 0.002
T = coal.Transform3s


def ct(a):
    return T(a[:3, :3], a[:3, 3])


def centers(poses, box):
    out = poses.copy()
    out[:, :3, 3] += out[:, :3, 2] * box["height"] * 0.5
    return out


class Geometry:
    def __init__(self):
        manifest, path = scene_files()
        scene = json.loads(manifest.read_text())
        self.books = {b["name"]: b for b in scene["objects"] if b["kind"] == "book"}
        self.initial = {k: yaw_transform(b["yaw"], b["position"]) for k, b in self.books.items()}
        self.half = {
            k: np.array([b["width"], b["depth"] + 0.001, b["height"]]) * 0.5
            for k, b in self.books.items()
        }
        self.box = {k: coal.Box(*(h * 2)) for k, h in self.half.items()}
        self.names = list(self.books)
        self.static = np.stack([centers(self.initial[k][None], self.books[k])[0] for k in self.names])
        self.static_ext = np.stack(
            [abs(v[:3, :3]) @ self.half[k] for k, v in zip(self.names, self.static)]
        )
        self.fixed = [ct(v) for v in self.static]
        root = ET.parse(path).getroot()
        self.base = parse_origin(root.find("joint[@name='world_to_base']/origin"))
        self.ordered = []
        for k in NAMES:
            j = root.find(f"joint[@name='{k}']")
            self.ordered.append(
                dict(
                    name=k,
                    kind=j.get("type"),
                    axis=np.fromstring(j.find("axis").get("xyz"), sep=" "),
                    origin=parse_origin(j.find("origin")),
                    parent=j.find("parent").get("link"),
                    child=j.find("child").get("link"),
                    lower=float(j.find("limit").get("lower")),
                    upper=float(j.find("limit").get("upper")),
                )
            )
        self.bounds = np.array([[j["lower"], j["upper"]] for j in self.ordered])
        self.mesh = {}
        self.hull = {}
        self.ext = {}
        self.files = {}
        meshlinks = {
            l.get("name") for l in root.findall("link") if l.find("collision/geometry/mesh") is not None
        }
        check(meshlinks == set(LINKS), str(meshlinks))
        for link in LINKS:
            l = root.find(f"link[@name='{link}']")
            c = l.find("collision")
            node = c.find("geometry/mesh")
            check(
                len(l.findall("collision")) == 1
                and np.allclose(parse_origin(c.find("origin")), np.eye(4))
                and node.get("scale") == "1 1 1",
                "mesh changed",
            )
            file = (path.parent / node.get("filename")).resolve()
            self.files[link] = file
            x = coal.MeshLoader().load(str(file))
            x.buildConvexHull(True, "Qt")
            self.mesh[link] = x
            self.hull[link] = x.convex
            lo, hi, _ = mesh_bounds(file)
            self.ext[link] = ((lo.astype(float) + hi) * 0.5, (hi.astype(float) - lo) * 0.5)
        self.req = coal.DistanceRequest()
        self.req.enable_signed_distance = True
        self.req.gjk_tolerance = 1.0e-9
        self.req.epa_tolerance = 1.0e-8
        self.ident = T()

    def fk(self, q):
        f = forward_kinematics(np.atleast_2d(q), self.ordered[:7])
        return {k: self.base @ v for k, v in f.items()}

    def distance(self, link, pose, name, book, mesh=False):
        return coal.distance(
            (self.mesh if mesh else self.hull)[link],
            pose,
            self.box[name],
            book,
            self.req,
            coal.DistanceResult(),
        )

    def gaps(self, q, name, poses, threshold=0.01, static=True, precise=False, links=LINKS):
        f = self.fk(q)
        book = centers(poses, self.books[name])
        bc = book[:, :3, 3]
        be = abs(book[:, :3, :3]) @ self.half[name]
        gaps = {}
        for k in links:
            h = f[k]
            center, extent = self.ext[k]
            c = h[:, :3, :3] @ center + h[:, :3, 3]
            r = abs(h[:, :3, :3]) @ extent
            sep = (abs(c - bc) - be - r).max(axis=1)
            for i in np.flatnonzero(sep < threshold):
                sep[i] = self.distance(k, ct(h[i]), name, ct(book[i]), precise)
            gaps[(k, name)] = sep
            if not static:
                continue
            z = self.static[:, :3, 3]
            overlap = abs(c[:, None, 0] - z[:, 0]) - r[:, None, 0] - self.static_ext[:, 0] < threshold
            for j in (1, 2):
                overlap &= (
                    abs(c[:, None, j] - z[:, j]) - r[:, None, j] - self.static_ext[:, j] < threshold
                )
            overlap[:, self.names.index(name)] = False
            for i, b in zip(*np.where(overlap)):
                n = self.names[b]
                d = self.distance(k, ct(h[i]), n, self.fixed[b], precise)
                if d < threshold:
                    if (k, n) not in gaps:
                        gaps[(k, n)] = np.full(len(q), np.inf)
                    gaps[(k, n)][i] = d
        return gaps


@lru_cache(maxsize=1)
def geometry():
    return Geometry()


def probe(key):
    g = geometry()
    t = Track(key)
    gaps = g.gaps(t.q, t.name, t.poses, 0.004)
    issues = []
    for (k, n), d in gaps.items():
        bad = np.flatnonzero(d < 0.004)
        if not len(bad):
            continue
        runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
        for run in runs:
            i = run[np.argmin(d[run])]
            issues.append(
                dict(
                    link=k,
                    book=n,
                    min_mm=round(float(d[i]) * 1000, 3),
                    stage=STAGES[int(t.stages[i])],
                    at=round(float(t.t[i]), 3),
                    start=int(run[0]),
                    end=int(run[-1]),
                )
            )
    return issues


def scan():
    import multiprocessing as mp

    geometry()
    keys = sorted(json.loads((BANK / "index.json").read_text())["tracks"])
    with mp.get_context("fork").Pool(8) as pool:
        result = dict(zip(keys, pool.map(probe, keys, chunksize=1)))
    (OUT / "legacy.json").write_text(json.dumps(result, indent=2))
    import collections

    print(len(result), len([x for x in result.values() if x]))
    print(
        collections.Counter(
            (i["link"], i["stage"], i["book"] == k[-10:])
            for k, rows in result.items()
            for i in rows
            if i["min_mm"] <= 0
        )
    )
    print("038", result["object_038"])


if __name__ == "__main__":
    scan()
