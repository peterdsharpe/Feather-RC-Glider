"""Everything that stands on the ground but plants: out/world-props.bin.gz (shapes.py has its form). The houses (houses.py), the road's posts, dry stone
walls and fences by swissTLM3D's lines, stacks of wood, and at the origin what a pilot brings along."""
import json

import numpy as np
import pyogrio
import shapely
from shapely.geometry import Point

import church, cows, houses
from colors import linear
from layers import ORIGIN, OUT, RAW, write
from shapes import Mesh, packed

REACH = 1500  # [m]
BASE = json.loads((OUT / "world.json").read_text())["origin"][2]
FINE, WIDE = np.load(RAW / "heights-0.npy"), np.load(RAW / "heights-1.npy")


def between(a, half, x, y):
    n = len(a)
    u, v = (x + half) * n / (2 * half) - 0.5, (y + half) * n / (2 * half) - 0.5
    i, j = min(max(int(u), 0), n - 2), min(max(int(v), 0), n - 2)
    f, g = u - i, v - j
    return float((a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g)


def ground(p):
    x, y = float(p[0]), float(p[1])
    return between(FINE, 512, x, y) if max(abs(x), abs(y)) < 460 else between(WIDE, 3072, x, y)


def lines(name):
    d = pyogrio.read_dataframe(RAW / "SWISSTLM3D_2026_LV95_LN02.gpkg", layer=name, bbox=(ORIGIN[0] - REACH, ORIGIN[1] - REACH, ORIGIN[0] + REACH, ORIGIN[1] + REACH))
    d["geometry"] = [shapely.affinity.translate(shapely.force_2d(g), -ORIGIN[0], -ORIGIN[1]) for g in d.geometry]
    return d


def along(line, step, start=0.0):
    """Places on a line every `step` metres, and its direction there."""
    for s in np.arange(start, line.length, step):
        p, q = line.interpolate(s), line.interpolate(min(s + 0.5, line.length))
        o = line.interpolate(max(s - 0.5, 0))
        d = np.array([q.x - o.x, q.y - o.y])
        yield np.array([p.x, p.y]), d / max(np.linalg.norm(d), 1e-9)


def turned(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fence_post(mesh, p, dice):
    """Of split larch, grey with age."""
    z, r, lean = ground(p), dice.uniform(0.035, 0.055), dice.normal(0, 0.035, 2)
    h = dice.uniform(0.95, 1.15)
    grey = dice.uniform(0.16, 0.30)
    mesh.tube([(*p, z - 0.2), (*(p + lean), z + h)], [r, r * 0.92], "planks", 6, tint=(grey, grey * 0.92, grey * 0.82))


def wall(mesh, line, dice):
    """A dry stone wall: stones as rough boxes in three courses."""
    for p, d in along(line, 0.55):
        angle = np.arctan2(d[1], d[0])
        for course in range(3):
            q = p + d * dice.uniform(-0.1, 0.1) + np.array([-d[1], d[0]]) * dice.normal(0, 0.05)
            size = np.array([dice.uniform(0.24, 0.36), dice.uniform(0.2, 0.3) - 0.04 * course, 0.13])
            grey = dice.uniform(0.12, 0.24)  # Lichen has darkened them
            mesh.box((*q, ground(p) + 0.08 + course * 0.23), size, "rock", turned(angle + dice.normal(0, 0.12)), tint=(grey, grey * 0.98, grey * 0.92))


def wood(mesh, place, angle, dice):
    """A stack of split wood under a sheet of tin, 3 m long."""
    turn = turned(angle)
    z = ground(place)
    at = lambda u, v, w: np.array([*place, z]) + turn @ np.array([u, v, w])
    for row in range(8):
        for i in range(20):
            r = dice.uniform(0.055, 0.085)
            u, w = -1.5 + i * 0.155 + dice.uniform(-0.02, 0.02) + 0.07 * (row % 2), 0.12 + row * 0.145
            tone = dice.uniform(0.7, 1.2)
            mesh.tube([at(u, -0.25 + dice.normal(0, 0.02), w), at(u, 0.25, w)], r, "planks", 5, tint=(0.30 * tone, 0.21 * tone, 0.13 * tone))
    mesh.box(at(0, 0, 1.32), (1.7, 0.42, 0.015), "tin", turn @ np.array([[1, 0, 0], [0, 1, 0.08], [0, -0.08, 1]]), tint=(0.3, 0.29, 0.28))


def ribbon():
    """Its place is made in the shader, by the wind; u along it, v across, both 0 to 1."""
    mesh, n = Mesh(), 48
    uv = np.array([(i / n, j) for i in range(n + 1) for j in (0, 1)], float)
    tri = [t for i in range(n) for t in ((2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2))]
    mesh.add(np.c_[uv, np.zeros(len(uv))], (0, 0, 1), uv, tri, "ribbon", tint=(0.70, 0.06, 0.02), number=0.5)
    return mesh


def camp(mesh):
    """At the pilot's feet: a folding chair, the glider's box, a bag, the landing spot's cones, and the ribbon's rod."""
    at = lambda x, y, z=0.0: np.array([x, y, ground((x, y)) + z])
    # The chair looks north-east, as the pilot stands
    turn, c = turned(-0.6), at(-2.3, -1.5)
    p = lambda u, v, w: c + turn @ np.array([u, v, w])
    steel = dict(skin="plain", sides=8, tint=(0.05, 0.05, 0.055), number=0.35)
    for u in (-0.27, 0.27):
        mesh.tube([p(u, -0.24, 0.0), p(u, 0.26, 0.44)], 0.011, **steel)
        mesh.tube([p(u, 0.26, 0.0), p(u, -0.22, 0.44), p(u, -0.36, 0.95)], 0.011, **steel)
        mesh.tube([p(u, 0.26, 0.44), p(u, 0.27, 0.66), p(u, -0.30, 0.70)], 0.013, **steel)
    for v in (-0.23, 0.25):
        mesh.tube([p(-0.27, v, 0.43), p(0.27, v, 0.43)], 0.010, **steel)
    n = 9
    s = np.linspace(0, 1, n)
    sheet = [(v, w) for v, w in zip(0.25 - 0.47 * s, 0.445 - 0.05 * np.sin(np.pi * s))] + [(v, w) for v, w in zip(-0.23 - 0.13 * s[1:] - 0.03 * np.sin(np.pi * s[1:]), 0.47 + 0.47 * s[1:])]
    for (v0, w0), (v1, w1) in zip(sheet[:-1], sheet[1:]):
        quad = [p(-0.26, v0, w0), p(0.26, v0, w0), p(0.26, v1, w1), p(-0.26, v1, w1)]
        for q in (quad, quad[::-1]):
            mesh.polygon(q, "cloth", along=turn[:, 0], tint=(0.03, 0.055, 0.12), number=0.5)
    # The glider's box: corrugated plastic with a lid ajar, as long as the wing's halves
    turn, c = turned(0.35), at(-1.7, 1.5, 0.12)
    mesh.box(c, (0.46, 0.13, 0.12), "plain", turn, tint=(0.42, 0.42, 0.40), number=0.45)
    mesh.box(c + (0, 0, 0.125), (0.47, 0.14, 0.008), "plain", turn, tint=(0.50, 0.50, 0.48), number=0.45)
    for u in (-0.3, 0.3):
        mesh.box(c + turn @ np.array([u, -0.134, 0.09]), (0.03, 0.006, 0.035), "plain", turn, tint=(0.03, 0.03, 0.03), number=0.4)
    mesh.tube([c + turn @ np.array(q) for q in ((-0.09, -0.135, 0.03), (-0.08, -0.17, 0.035), (0.08, -0.17, 0.035), (0.09, -0.135, 0.03))], 0.009, "plain", 6, tint=(0.03, 0.03, 0.03), number=0.5)
    # A rucksack leaning on it
    for q, r in (((-1.35, 1.12, 0.17), (0.17, 0.12, 0.2)), ((-1.33, 1.0, 0.13), (0.12, 0.06, 0.11))):
        a, h = np.meshgrid(np.linspace(0, 2 * np.pi, 17), np.linspace(-np.pi / 2, np.pi / 2, 9))
        squash = lambda v: np.sign(v) * np.abs(v) ** 0.6
        x = np.stack([squash(np.cos(h) * np.cos(a)) * r[0], squash(np.cos(h) * np.sin(a)) * r[1], squash(np.sin(h)) * r[2]], -1).reshape(-1, 3)
        tri = [v for i in range(8) for j in range(16) for v in ((i * 17 + j, i * 17 + j + 1, i * 17 + j + 18), (i * 17 + j, i * 17 + j + 18, i * 17 + j + 17))]
        mesh.add(x + at(*q), x / np.array(r) ** 2, np.c_[a.ravel() * 0.2, h.ravel() * 0.2], tri, "cloth", tint=(0.16, 0.035, 0.025), number=0.7)
    # Where to land: six cones about a mark, 25 m down the meadow
    for i in range(6):
        x, y = 16 + 2.0 * np.cos(i * np.pi / 3), 12 + 2.0 * np.sin(i * np.pi / 3)
        mesh.lathe(at(x, y), [(0.10, 0.0), (0.10, 0.012), (0.075, 0.03), (0.045, 0.16), (0.02, 0.235), (0.0, 0.24)], "plain", 20, tint=(0.62, 0.13, 0.02), number=0.5)
    mesh.lathe(at(16, 12), [(0.35, 0.05), (0.35, 0.065), (0.0, 0.07)], "plain", 28, tint=(0.7, 0.7, 0.68), number=0.6)
    # The ribbon's rod
    mesh.tube([at(3.0, 5.0, -0.1), at(3.0, 5.0, 1.9)], [0.006, 0.0035], "plain", 8, tint=(0.45, 0.42, 0.35), number=0.4)


if __name__ == "__main__":
    dice = np.random.default_rng(1)
    groups: dict[str, Mesh] = {}
    # Things are drawn by squares of 128 m
    square = lambda p: groups.setdefault(f"{int(np.floor(p[0] / 128)):+d}{int(np.floor(p[1] / 128)):+d}", Mesh())
    m = np.load(RAW / "mosaic-0.5.npz")
    picture, west, north = m["picture"], float(m["west"]) - ORIGIN[0], float(m["north"]) - ORIGIN[1]

    def roof_color(p, outline):
        """The median over a roof of the picture, less a clear noon's light on it (as colors.py found: some 0.75 of the picture's scale)."""
        x0, y0, x1, y1 = outline.bounds
        a = picture[int((north - y1) * 2):int((north - y0) * 2) + 1, int((x0 - west) * 2):int((x1 - west) * 2) + 1, ::-1].reshape(-1, 3)
        c = np.median(linear(a), axis=0)
        return np.array([0.66, 0.68, 0.72]) * c ** 1.15

    prints = lines("tlm_bauten_gebaeude_footprint")
    holy = shapely.union_all(prints[prints.objektart.str.contains("Sakral")].geometry.tolist())
    towers = prints[prints.objektart == "Sakraler Turm"].geometry.tolist()
    count, ours = 0, []
    for i, roof in enumerate(houses.buildings(REACH)):
        middle = roof.mean((0, 1))
        if min(np.hypot(*(middle[:2] - m)) for m in church.MADE) < 2:
            ours.append(roof)
            continue
        houses.house(square(middle), roof, ground, BASE, roof_color, holy.buffer(1).contains(Point(middle[:2])), towers, i)
        count += 1
    print(count, "buildings")
    church.make(square(church.MADE[0]), ours, BASE, ground, dice)

    roads = lines("tlm_strassen_strasse")
    klausen = shapely.line_merge(shapely.union_all(roads[roads.objektart == "4m Strasse"].geometry.tolist()))
    klausen = max(getattr(klausen, "geoms", [klausen]), key=lambda g: g.length)
    built = shapely.union_all(prints.geometry.tolist()).buffer(3)
    crossings = shapely.union_all([g for g, k in zip(roads.geometry, roads.objektart) if k != "4m Strasse"]).buffer(4)
    shapely.prepare(built), shapely.prepare(crossings)
    free = lambda p: not built.contains(Point(p)) and not crossings.contains(Point(p))
    print("the Klausen road:", round(klausen.length), "m")
    for side in (-1, 1):
        for p, d in along(klausen, 50, 10):
            q = p + side * 3.5 * np.array([-d[1], d[0]])
            if free(q):  # A Swiss road post: white, a black band that slopes toward the road, a reflector in it
                z, turn = ground(q), turned(np.arctan2(d[1], d[0]))
                part = square(q)
                part.box((*q, z + 0.42), (0.05, 0.06, 0.52), "plain", turn, 2, tint=(0.7, 0.7, 0.68), number=0.5)
                part.box((*q, z + 0.78), (0.052, 0.062, 0.12), "plain", turn, 2, tint=(0.02, 0.02, 0.02), number=0.5)
                part.box((*q, z + 0.79), (0.055, 0.022, 0.045), "plain", turn, 2, tint=(0.6, 0.6, 0.58), number=0.1)
        last = None
        for p, d in along(klausen, 3.5, 1):
            q = p + side * 6.0 * np.array([-d[1], d[0]])
            if not free(q):
                last = None
                continue
            fence_post(square(q), q, dice)
            if last is not None and np.hypot(*(q - last)) < 5:
                for up in (0.5, 0.9):
                    square(q).wire((*last, ground(last) + up), (*q, ground(q) + up), 0.002, (0.55, 0.55, 0.52), 0.02, 2)
            last = q
    for g in lines("tlm_bauten_verbauung").query("objektart == 'Trockenmauer'").geometry:
        for one in getattr(g, "geoms", [g]):
            wall(square(one.centroid.coords[0]), one, dice)
    for g, kind in zip(*(lambda d: (d.geometry, d.objektart))(lines("tlm_oev_uebrige_bahn"))):  # The cable car to the Fisetengrat, and the farmers' ropeways
        for one in getattr(g, "geoms", [g]):
            ends = np.array(one.coords)
            for a, b in zip(ends[:-1], ends[1:]):
                way = (b - a) / max(np.hypot(*(b - a)), 1e-6)
                for side in (-1.8, 1.8) if kind == "Luftseilbahn" else (0.0,):
                    p, q = a + side * np.array([-way[1], way[0]]), b + side * np.array([-way[1], way[0]])
                    length = float(np.hypot(*(b - a)))
                    square(a).wire((*p, ground(p) + 8), (*q, ground(q) + 8), 0.024 if kind == "Luftseilbahn" else 0.01, (0.10, 0.10, 0.10), 0.02 * length, max(int(length / 25), 1))
            print(kind, round(one.length), "m")
    # Wood by the three houses nearest to the pilot
    near = sorted((g for g in prints.geometry if g.area > 40), key=lambda g: g.distance(Point(0, 0)))[:3]
    for g in near:
        box = g.minimum_rotated_rectangle.exterior.coords
        a, b = np.array(box[0]), np.array(box[1])
        out = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        place = (a + b) / 2 + out * (0.7 if not g.contains(Point((a + b) / 2 + out)) else -0.7)
        wood(square(place), place, np.arctan2(*(b - a)[::-1]), dice)
    camp(groups.setdefault("camp", Mesh()))
    groups |= {"ribbon": ribbon()} | cows.groups()
    write("world-props.bin", packed(groups, cows.herds(np.load(RAW / "cover.npy"), ground, dice)))
