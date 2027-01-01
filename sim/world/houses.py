"""The farmhouses, barns and huts of Urnerboden (its church: church.py), from swissBUILDINGS3D's roofs: walls of larch and plaster set back under the eaves,
windows with frames and shutters, plinths, chimneys; each roof of the color that it has in the aerial picture. What the data does not say (which
wall has the door, the shutters' color) is made up, the same each time."""
import re, zipfile

import numpy as np
import shapely
from shapely.geometry import Polygon

from layers import ORIGIN, RAW

EAVES, THICK = 0.55, 0.16  # How far walls stand back under the roof's edge, and the roof's thickness [m]


def buildings(reach):
    """Of each building the triangles of its roof, world axes but for the height above the sea."""
    for path in sorted(RAW.glob("swissbuildings3d_3_0_2025_*.citygml.zip")):
        archive = zipfile.ZipFile(path)
        text = archive.read(next(n for n in archive.namelist() if n.endswith(".gml"))).decode()
        for piece in text.split("<bldg:Building ")[1:]:
            roof = []
            for part in re.findall(r"<bldg:RoofSurface.*?</bldg:RoofSurface>", piece, re.S):
                for ring in re.findall(r"<gml:posList[^>]*>([^<]+)</gml:posList>", part):
                    p = np.array(ring.split(), float).reshape(-1, 3)[:-1] - (*ORIGIN, 0)
                    roof += [p[[0, i, i + 1]] for i in range(1, len(p) - 1)]
            if roof and np.abs(np.mean(roof, axis=(0, 1))[:2]).max() < reach:
                yield np.array(roof)


def upward(t):
    n = np.cross(t[1] - t[0], t[2] - t[0])
    return t if n[2] > 0 else t[::-1]


class Roof:
    """Height of a roof over a place."""

    def __init__(self, triangles):
        self.t = triangles
        a, b, c = self.t[:, 0], self.t[:, 1], self.t[:, 2]
        self.d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])

    def at(self, p):
        a, b, c = self.t[:, 0], self.t[:, 1], self.t[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((b[:, 1] - c[:, 1]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[1] - c[:, 1])) / self.d
            v = ((c[:, 1] - a[:, 1]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[1] - c[:, 1])) / self.d
        inside = (u > -1e-3) & (v > -1e-3) & (u + v < 1.001)
        return float((u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2])[inside].max()) if inside.any() else None


def window(mesh, foot, out, width, height, shutters):
    """A window whose sill's middle on the wall is `foot`, looking along `out`: a white frame with a cross bar, panes, a sill, and shutters."""
    side, up = np.array([-out[1], out[0], 0.0]), np.array([0, 0, 1.0])
    turn = np.c_[side, up, out]
    at = lambda u, v, w: foot + side * u + up * v + out * w
    white = (0.62, 0.60, 0.56)
    mesh.polygon([at(-width / 2, 0, 0.012), at(width / 2, 0, 0.012), at(width / 2, height, 0.012), at(-width / 2, height, 0.012)], "glass", number=0.5)
    for u in (-width / 2, width / 2):
        mesh.box(at(u, height / 2, 0.02), (0.045, height / 2 + 0.04, 0.045), "plain", turn, 1, tint=white, number=0.5)
    mesh.box(at(0, height / 2, 0.015), (0.025, height / 2, 0.025), "plain", turn, 1, tint=white, number=0.5)
    for v, h in ((0, 0.045), (height, 0.045), (height * 0.62, 0.018)):
        mesh.box(at(0, v, 0.02), (width / 2, h, 0.04), "plain", turn, 0, tint=white, number=0.5)
    mesh.box(at(0, -0.06, 0.07), (width / 2 + 0.08, 0.025, 0.09), "plain", turn, 0, tint=(0.4, 0.39, 0.37), number=0.8)
    if shutters is not None:
        for u in (-1, 1):
            mesh.box(at(u * (width * 0.75 + 0.06), height / 2, 0.035), (width / 4 - 0.01, height / 2 + 0.03, 0.022), "planks", turn, 1, tint=shutters, number=0.5)


def door(mesh, foot, out, width, height, tint):
    side, up = np.array([-out[1], out[0], 0.0]), np.array([0, 0, 1.0])
    turn = np.c_[side, up, out]
    mesh.box(foot + up * height / 2 + out * 0.03, (width / 2, height / 2, 0.035), "planks", turn, 1, tint=tint)
    for u in (-1, 1):
        mesh.box(foot + side * u * width / 2 + up * height / 2 + out * 0.03, (0.07, height / 2 + 0.07, 0.06), "planks", turn, 1, tint=(0.12, 0.08, 0.05))
    mesh.box(foot + up * height + out * 0.03, (width / 2 + 0.07, 0.07, 0.06), "planks", turn, 0, tint=(0.12, 0.08, 0.05))


SHUTTERS = [(0.035, 0.09, 0.045), (0.22, 0.028, 0.02), (0.10, 0.055, 0.03), (0.30, 0.29, 0.26), None]


def house(mesh, triangles, ground, base, color, holy, towers, salt):
    """One building: `ground` gives the terrain's height at a place, `color` the roof's albedo at one; `towers`: outlines
    of church towers."""
    dice = np.random.default_rng(salt)
    t = np.array([upward(a) for a in triangles]) - (0, 0, base)
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flat = np.linalg.norm(normals, axis=1) > 1e-6
    t, normals = t[flat], normals[flat]
    if not len(t):
        return
    outline = shapely.union_all([Polygon(a[:, :2]).buffer(0.02) for a in t])
    area = outline.area
    walls = outline.buffer(-EAVES, join_style="mitre").simplify(0.1)
    if walls.is_empty or walls.area < 0.45 * area:
        walls = outline.buffer(-0.2, join_style="mitre").simplify(0.08)
    if walls.is_empty or area < 4:
        return
    middle = t.mean((0, 1))
    tint = np.clip(color(middle[:2], outline), 0.03, 0.5)
    kind = "church" if holy else "house" if area > 75 and dice.random() < 0.62 else "barn"
    # Tiles where the picture is red; else as in the photographs of the village: grey slates of fibre cement, brown tiles, sheets of tin, shingles of larch
    skin = dice.choice(["slates", "tiles", "tin", "seam", "shingles"], p=[0.5, 0.35, 0.05, 0.05, 0.05] if kind != "barn" else [0.3, 0.1, 0.3, 0.1, 0.2])
    light = 0.8 * tint.mean()  # The picture's own green is the meadow's light
    if tint[0] > 1.35 * tint[1]:
        skin, tint = "tiles", 0.8 * tint
    else:
        tint = min(light, 0.17) * np.array({"tiles": (1.30, 0.90, 0.75), "shingles": (1.12, 1.0, 0.88)}.get(skin, [(1.0, 1.0, 1.0), (0.94, 1.0, 1.06), (1.1, 1.0, 0.9)][dice.integers(3)]))

    # The roof: its faces, the boards under it, and its edge
    edges = {}
    for a, n in zip(t, normals):
        n = n / np.linalg.norm(n)
        along = np.cross([0, 0, 1.0], n) if n[2] < 0.995 else np.array([1.0, 0, 0])
        mesh.polygon(a, skin, along=along, tint=tint, number=dice.random())
        mesh.polygon((a - (0, 0, THICK))[::-1], "planks", along=along, tint=(0.16, 0.11, 0.07))
        for i in range(3):
            p, q = a[i], a[(i + 1) % 3]
            key = tuple(sorted([tuple(np.round(p, 1)), tuple(np.round(q, 1))]))
            edges[key] = None if key in edges else (p, q)
    down = np.array([0, 0, THICK + 0.05])
    for pair in edges.values():
        if pair is not None:
            p, q = pair
            mesh.polygon([p - down, q - down, q, p], "planks", tint=(0.13, 0.085, 0.05) if skin not in ("tin", "seam") else tint * 0.9)

    # The walls, in strips whose tops follow the roof
    roof = Roof(t)
    timber = np.array([(0.105, 0.058, 0.032), (0.15, 0.09, 0.05), (0.075, 0.045, 0.028), (0.19, 0.155, 0.12)][dice.integers(4)])
    white = np.array([0.66, 0.64, 0.59]) * dice.uniform(0.85, 1.0)
    shutters = SHUTTERS[dice.integers(len(SHUTTERS))]
    plinth = {"church": 0.4, "house": 0.5 if dice.random() < 0.4 else 2.7, "barn": dice.uniform(0.3, 1.0)}[kind]
    longest = []
    parts = [walls] if walls.geom_type == "Polygon" else list(walls.geoms)
    for part in parts:
        ring = np.array(shapely.geometry.polygon.orient(part).exterior.coords)[:, :2]
        level = float(np.median([ground(p) for p in ring]))
        for p, q in zip(ring[:-1], ring[1:]):
            length = float(np.linalg.norm(q - p))
            if length < 0.05:
                continue
            way = (q - p) / length
            out = np.array([way[1], -way[0], 0.0])
            s = np.linspace(0, length, max(int(length / 0.3), 1) + 1)
            spots = p + np.outer(s, way)
            tops = np.array([(roof.at(x) if roof.at(x) is not None else level + 2.4) - 0.1 for x in spots])
            feet = np.array([ground(x) for x in spots]) - 0.4
            join = np.full(len(s), level + plinth)
            wall = "plaster" if kind == "church" else "planks"
            lower = "plaster" if kind != "barn" else "rubble"
            for low, high, name, color_, over in ((feet, np.minimum(join, tops), lower, white if kind != "barn" else (0.30, 0.29, 0.27), 0.05), (np.minimum(join, tops), tops, wall, white if kind == "church" else timber, 0.0)):
                if (high - low).max() < 0.02:
                    continue
                place = np.vstack([np.c_[spots + out[:2] * over, low], np.c_[spots + out[:2] * over, high]])
                n = len(s)
                if name == "planks":  # Boards stand upright
                    uv = np.vstack([np.c_[low, s], np.c_[high, s]])
                else:
                    uv = np.vstack([np.c_[s, low], np.c_[s, high]])
                mesh.add(place, out, uv, [x for i in range(n - 1) for x in ((i, i + 1, n + i + 1), (i, n + i + 1, n + i))], name, tint=color_, number=0.3)
            if over := lower != "rubble" and plinth > 0.45:
                mesh.box(np.append(p + way * length / 2, level + plinth) + out * 0.03, (length / 2 + 0.05, 0.04, 0.04), "planks", np.c_[np.append(way, 0), [0, 0, 1], out], 0, tint=timber * 0.8)
            longest.append((length, p, way, out, level, float(np.interp(length / 2, s, tops)), float(tops.min())))
    # Where a roof ends over another one, as a tower's over the nave, a wall goes down from it to that
    inside = outline.buffer(-0.4)
    for a in t:
        for i in range(3):
            p, q = a[i], a[(i + 1) % 3]
            key = tuple(sorted([tuple(np.round(p, 1)), tuple(np.round(q, 1))]))
            length = np.linalg.norm((q - p)[:2])
            of_tower = kind == "church" and any(tower.buffer(1.5).contains(shapely.geometry.Point((p + q)[:2] / 2)) for tower in towers)
            if of_tower or edges[key] is None or length < 0.3 or not inside.contains(shapely.geometry.Point((p + q)[:2] / 2)):
                continue
            way = (q - p) / length
            out = np.array([way[1], -way[0], 0.0])
            f = np.linspace(0, 1, max(int(length / 0.4), 1) + 1)
            edge = p + np.outer(f, q - p)
            below = [roof.at((e + out * 0.12)[:2]) for e in edge]
            below = np.array([ground(e[:2]) if z is None else z for z, e in zip(below, edge)]) - 0.2
            if (edge[:, 2] - below).max() < 0.5:
                continue
            top = np.c_[(edge - out * 0.3)[:, :2], np.maximum(edge[:, 2] - 0.1, below)]
            foot = np.c_[top[:, :2], below]
            n, s = len(f), f * length
            mesh.add(np.vstack([foot, top]), out, np.vstack([np.c_[below, s], np.c_[top[:, 2], s]]), [x for k in range(n - 1) for x in ((k, k + 1, n + k + 1), (k, n + k + 1, n + k))], "plaster" if kind == "church" else "planks", tint=white if kind == "church" else timber, number=0.3)
    for tower in towers if kind == "church" else ():  # The map has its walls
        if not outline.contains(tower.centroid):
            continue
        ring = np.array(shapely.geometry.polygon.orient(tower.buffer(-0.1, join_style="mitre")).exterior.coords)[:, :2]
        eaves = min((z for z in (roof.at(r) for r in ring) if z is not None), default=level + 12) - 0.1
        for p, q in zip(ring[:-1], ring[1:]):
            mesh.polygon([(*p, level - 1), (*q, level - 1), (*q, eaves), (*p, eaves)], "plaster", tint=white, number=0.3)
            way = (q - p) / max(np.linalg.norm(q - p), 1e-6)
            window(mesh, np.array([*((p + q) / 2), eaves - 2.6]), np.array([way[1], -way[0], 0.0]), 1.0, 1.7, None)
    longest.sort(key=lambda w: -w[0])
    if kind == "church":
        for length, p, way, out, level, top, low in longest:
            for u in np.arange(1.8, length - 1.4, 2.8) if length > 5 else []:
                window(mesh, np.append(p + way * u, level + 2.0), out, 0.8, min(1.9, low - level - 2.4), None)
        return
    if kind == "house":
        for length, p, way, out, level, top, low in longest:
            count = int((length - 0.6) / 2.3)
            for floor in range(3):
                foot = level + 0.95 + 2.6 * floor
                for i in range(count):
                    u = length * (i + 0.5) / count
                    over = roof.at(p + way * u)
                    if over is None or foot + 1.5 > over or (floor == 0 and i == count // 2 and length == longest[0][0]):
                        continue
                    if dice.random() < 0.85:
                        window(mesh, np.append(p + way * u, foot) + out * (0.05 if foot + 0.6 < level + plinth else 0.0), out, 0.85, 1.1, shutters)
        length, p, way, out, level, *_ = longest[0]
        count = max(int((length - 0.6) / 2.3), 1)
        door(mesh, np.append(p + way * length * (count // 2 + 0.5) / count, level + 0.05) + out * 0.05, out, 1.0, 2.05, (0.13, 0.075, 0.04))
        k = int(np.argmax(t[:, :, 2].max(1)))
        top = t[k].mean(0) * 0.35 + t[k][np.argmax(t[k][:, 2])] * 0.65
        mesh.box(top + (0, 0, 0.35), (0.32, 0.32, 0.75), "plaster", tint=(0.5, 0.48, 0.44))
        mesh.box(top + (0, 0, 1.15), (0.42, 0.42, 0.04), "tin", tint=(0.25, 0.24, 0.23))
        return
    length, p, way, out, level, top, low = longest[min(1, len(longest) - 1)]
    if length > 2.4 and low - level > 1.9:
        wide = min(2.4, length * 0.5) if area > 40 else 0.9
        door(mesh, np.append(p + way * length / 2, level + 0.05) + out * 0.05, out, wide, min(2.3, low - level - 0.25), timber * 1.25)
    if longest[0][0] > 5 and longest[0][6] - level > 2.4:
        length, p, way, out, level, top, low = longest[0]
        for u in (0.25, 0.75):
            window(mesh, np.append(p + way * length * u, level + 1.35), out, 0.6, 0.55, None)
