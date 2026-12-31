"""The church of Urnerboden (St. Erhard) with its tower, the parish house, the round chapel and the churchyard, which everybody looks at: by hand after photographs, on the measures
of swissBUILDINGS3D and swissTLM3D. Its axes: u along the nave to the choir (east-north-east), v to the left of it, z above the sea."""
import numpy as np
import shapely

from houses import door, upward, window

CORNER, ALONG = np.array([-494.67, -297.11]), np.array([0.8197, 0.5728])
TURN = np.array([[ALONG[0], -ALONG[1], 0], [ALONG[1], ALONG[0], 0], [0, 0, 1.0]])
MADE = [(-476.2, -291.1), (-498.7, -278.2), (-488.3, -268.3), (-483.8, -274.6)]  # Middles of the data's buildings that are made here: nave, tower and house; the walls; the chapel
WHITE, STONE = (0.72, 0.71, 0.68), (0.30, 0.30, 0.29)
RED, OLD_RED, BROWN = (0.165, 0.068, 0.041), (0.110, 0.056, 0.040), (0.088, 0.054, 0.042)
COPPER, SLATE, BAND, GOLD, IRON = (0.030, 0.045, 0.043), (0.026, 0.028, 0.032), (0.13, 0.018, 0.022), (0.55, 0.34, 0.07), (0.02, 0.02, 0.022)
TOWER, HALF, EAVES = np.array([18.92, -6.10]), 2.85, 1403.64


def make(mesh, buildings, base, ground, dice):
    """`buildings`: the data's triangles of what is made here; `ground` gives the terrain's height over `base`."""
    at = lambda u, v, z: np.append(CORNER + TURN[:2, :2] @ np.array([u, v]), z - base)
    low = lambda u, v: ground(at(u, v, base)) + base
    way = lambda u, v: TURN @ np.array([u, v, 0.0])
    box = lambda u, v, z, half, skin, along=0, **k: mesh.box(at(u, v, z), half, skin, TURN, along, **k)

    def wall(p, q, top, skin="plaster", tint=WHITE, foot=None):
        """An upright wall between two places, seen from the right of the way from p to q; `top` its height, or places (part of the way, height) along it."""
        p, q = np.array(p, float), np.array(q, float)
        tops = [(0, top), (1, top)] if np.isscalar(top) else top
        s = np.unique(np.r_[np.linspace(0, 1, max(int(np.linalg.norm(q - p)), 1) + 1), [t[0] for t in tops]])
        high = np.interp(s, *zip(*tops))
        n, length = len(s), np.linalg.norm(q - p)
        spots = [p + (q - p) * t for t in s]
        feet = np.array([low(*x) - 0.4 if foot is None else foot for x in spots])
        place = [at(*x, z) for x, z in zip(spots, feet)] + [at(*x, z) for x, z in zip(spots, high)]
        d = (q - p) / length
        mesh.add(place, way(d[1], -d[0]), np.r_[np.c_[s * length, feet], np.c_[s * length, high]], [x for i in range(n - 1) for x in ((i, i + 1, n + i + 1), (i, n + i + 1, n + i))], skin, tint=tint, number=0.3)

    def roof(triangles, skin, tint, thick=0.18):
        edges = {}
        for t in triangles:
            t = upward(t)
            n = np.cross(t[1] - t[0], t[2] - t[0])
            if np.linalg.norm(n) < 1e-6:
                continue
            along = np.cross([0, 0, 1.0], n)
            mesh.polygon(t, skin, along=along, tint=tint(t.mean(0), n / np.linalg.norm(n)) if callable(tint) else tint, number=0.5)
            mesh.polygon((t - (0, 0, thick))[::-1], "plain", tint=(0.35, 0.33, 0.30), number=0.8)
            for i in range(3):
                key = tuple(sorted(tuple(np.round(t[k % 3], 1)) for k in (i, i + 1)))
                edges[key] = None if key in edges else (t[i], t[(i + 1) % 3])
        for pair in edges.values():
            if pair is not None:
                p, q = pair
                mesh.polygon([p - (0, 0, thick), q - (0, 0, thick), q, p], "plain", tint=(0.075, 0.03, 0.022), number=0.7)

    def disc(foot, out, radius, inner=0.0, skin="plain", turn=(0.0, 1.0), sides=32, off=0.0, **k):
        """A flat ring on a wall, or the part of one between two of `turn` (of the whole turn, from the right, counterclockwise)."""
        side, up = np.array([-out[1], out[0], 0.0]), np.array([0, 0, 1.0])
        a = np.linspace(*turn, sides + 1) * 2 * np.pi
        ring = lambda r: foot + out * off + r * (np.outer(np.cos(a), side) + np.outer(np.sin(a), up))
        n = sides + 1
        mesh.add(np.r_[ring(inner), ring(radius)], out, np.r_[np.c_[a * inner, a * 0], np.c_[a * radius, a * 0 + radius]], [x for i in range(sides) for x in ((i, n + i, n + i + 1), (i, n + i + 1, i + 1))], skin, **k)

    def arched(foot, out, width, height):
        """A window with a round head: panes with bars in lead, and a surround of painted stone."""
        side, up, r = np.array([-out[1], out[0], 0.0]), np.array([0, 0, 1.0]), width / 2
        turn, top = np.c_[side, up, out], foot + up * height
        for grow, off, skin, tint in ((0.16, 0.012, "plain", (0.42, 0.43, 0.43)), (0.0, 0.022, "glass", (1, 1, 1))):
            w = r + grow
            if height > 0:
                mesh.polygon([foot - side * w - up * grow + out * off, foot + side * w - up * grow + out * off, top + side * w + out * off, top - side * w + out * off], skin, tint=tint, number=0.6)
            disc(top, out, w, 0.0, skin, (0.0, 0.5), 14, off, tint=tint, number=0.6)
        for u in np.linspace(-r, r, max(round(width / 0.32), 2) + 1)[1:-1]:
            tall = height + np.sqrt(max(r * r - u * u, 0)) - 0.02
            mesh.box(foot + side * u + up * tall / 2 + out * 0.03, (0.012, tall / 2, 0.012), "plain", turn, 1, tint=(0.05, 0.05, 0.05), number=0.5)
        for v in np.arange(0.38, height + r * 0.7, 0.38):
            w = r if v < height else np.sqrt(max(r * r - (v - height) ** 2, 0.01))
            mesh.box(foot + up * v + out * 0.03, (w - 0.01, 0.010, 0.010), "plain", turn, 0, tint=(0.05, 0.05, 0.05), number=0.5)
        mesh.box(foot - up * 0.19 + out * 0.06, (r + 0.24, 0.05, 0.09), "plain", turn, 0, tint=STONE, number=0.8)

    data = np.concatenate(buildings)
    middle = (data.mean(1)[:, :2] - CORNER) @ TURN[:2, :2]
    height = data.mean(1)[:, 2]
    lift = data - (0, 0, base)
    nave = (middle[:, 1] > -4.62) & (middle[:, 1] < 8.6) & (middle[:, 0] < 27.5) & (height > 1389.3) & (height < 1398.4)
    manse = (middle[:, 1] < -8.6) & (middle[:, 0] > 12) & (height > 1391) & (height < 1397.3) & ~((np.abs(middle - TOWER) < 2.9).all(1))

    # The nave: bright tiles toward the valley's sun, dark and mossy ones on the other side
    side = TURN[:2, 1]
    roof(lift[nave], "tiles", lambda p, n: OLD_RED if n[:2] @ side > 0.3 else RED)
    p0, p1 = -4.22, 7.22
    gable = [(0, 1392.3), (1.6 / 11.44, 1393.9), (3.68 / 11.44, 1395.85), (8.66 / 11.44, 1395.85), (1, 1393.1)]
    wall((2.08, p1), (2.08, p0), [(1 - s, z) for s, z in gable][::-1], foot=1386)
    wall((2.08, p0), (22.0, p0), 1392.35), wall((22.0, p1), (2.08, p1), 1393.2)
    wall((0, 6.76), (0, -3.37), 1389.95), wall((0, -3.37), (2.08, -3.37), [(0, 1389.95), (1, 1391.3)]), wall((2.08, 6.76), (0, 6.76), [(0, 1391.3), (1, 1389.95)])
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    apse = [(22.0 + 4.9 * np.cos(x), 1.5 + (5.72 if abs(np.sin(x)) == 1 else 4.9) * np.sin(x)) for x in a]
    for i, (p, q) in enumerate(zip(apse[:-1], apse[1:])):
        wall(p, q, 1392.6)
        if i in (1, 3, 4, 6):
            m, d = (np.array(p) + q) / 2, (np.array(q) - p) / np.linalg.norm(np.array(q) - p)
            arched(at(*m, 1388.1), way(d[1], -d[0]), 1.0, 1.9)
    for v in (-1.7, 1.7, 5.1):  # The front: three small windows under the lower roof, and the half round one over it
        arched(at(0, v, 1387.4), way(-1, 0), 0.95, 0.75)
    arched(at(2.08, 1.6, 1392.3), way(-1, 0), 2.6, 0.05)
    for u in (5.0, 8.4, 11.8):
        arched(at(u, p0, 1387.9), way(0, -1), 1.15, 2.2)
    for u in (4.6, 8.0, 11.4, 14.8, 18.2):
        arched(at(u, p1, 1387.9), way(0, 1), 1.15, 2.2)
    # The plinth of rubble, and the small gable at the front of the ridge
    for p, q in (((-0.06, 6.82), (-0.06, -3.43)), ((-0.06, -3.43), (2.1, -3.43)), ((2.0, p0 - 0.06), (15.9, p0 - 0.06)), ((22.0, p1 + 0.06), (2.0, p1 + 0.06))):
        wall(p, q, 1386.1 if p[0] < 1 else 1386.4, "rubble", (0.24, 0.235, 0.22))
    box(4.0, 1.95, 1398.35, (0.45, 0.38, 0.5), "plaster", tint=WHITE)
    roof([np.array([at(*p) for p in t]) for t in (((3.3, 1.95, 1399.35), (3.3, 1.35, 1398.7), (5.2, 1.35, 1398.7)), ((3.3, 1.95, 1399.35), (5.2, 1.35, 1398.7), (5.2, 1.95, 1399.35)),
          ((3.3, 1.95, 1399.35), (5.2, 2.55, 1398.7), (3.3, 2.55, 1398.7)), ((3.3, 1.95, 1399.35), (5.2, 1.95, 1399.35), (5.2, 2.55, 1398.7)))], "tiles", RED, 0.06)

    # The tower
    tu, tv = TOWER
    corners = [np.array([tu, tv]) + HALF * np.array(c) for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    band = EAVES - 2.0
    for k in range(4):
        p, q = corners[k], corners[(k + 1) % 4]
        d = (q - p) / np.linalg.norm(q - p)
        out, m = np.array([d[1], -d[0]]), (p + q) / 2
        wall(p, q, band, foot=1384.0)
        for i, z in enumerate(np.arange(1386.2, band - 0.3, 0.46)):  # Quoins, long and short in turn
            for end, sign in ((p, 1), (q, -1)):
                long = 0.40 if (i + (sign > 0)) % 2 else 0.26
                box(*(end + d * sign * (long - 0.03) + out * 0.005), z, (*(np.abs(d) * long + np.abs(out) * 0.03), 0.2), "plaster", tint=np.array(STONE) * dice.uniform(0.8, 1.15), number=dice.random())
        box(*(m + out * 0.06), band + 0.42, (*(np.abs(d) * (HALF + 0.12) + np.abs(out) * 0.08), 0.42), "planks", tint=BAND)
        mesh.polygon([at(*(p + (out - d) * 0.05), band + 0.8), at(*(q + (out + d) * 0.05), band + 0.8), at(*(q + (out + d) * 1.25), EAVES - 0.12), at(*(p + (out - d) * 1.25), EAVES - 0.12)], "plain", tint=(0.12, 0.27, 0.20), number=0.6)
        for s in np.linspace(-HALF, HALF, 5):  # Brackets under the eaves
            foot, tip = m + d * s + out * 0.1, m + d * s * 1.3 + out * 1.15
            mesh.tube([at(*foot, band + 0.35), at(*(foot * 0.55 + tip * 0.45), band + 0.75), at(*tip, EAVES - 0.2)], 0.09, "plain", 5, tint=BAND, number=0.7)
        o, dial = way(*out), at(*(m + out * 0.0), band - 2.0)
        for r, inner, off, tint in ((1.24, 0.0, 0.03, (0.50, 0.50, 0.46)), (1.18, 0.74, 0.045, (0.02, 0.055, 0.045)), (0.74, 0.70, 0.05, GOLD), (1.18, 1.14, 0.05, GOLD)):
            disc(dial, o, r, inner, off=off, tint=tint, number=0.4)
        side_, face = np.array([-o[1], o[0], 0.0]), np.c_[np.array([-o[1], o[0], 0.0]), [0, 0, 1.0], o]
        for h in range(12):
            x = h * np.pi / 6
            t = face @ np.array([[np.cos(x), np.sin(x), 0], [-np.sin(x), np.cos(x), 0], [0, 0, 1]])
            mesh.box(dial + t[:, 1] * 0.94 + o * 0.06, (0.05 if h % 3 else 0.085, 0.14, 0.01), "plain", t, 1, tint=GOLD, number=0.3)
        for x, long, wide in ((-np.pi * 0.29, 0.72, 0.06), (np.pi * 0.33, 1.05, 0.04)):
            t = face @ np.array([[np.cos(x), np.sin(x), 0], [-np.sin(x), np.cos(x), 0], [0, 0, 1]])
            mesh.box(dial + t[:, 1] * long * 0.4 + o * 0.085, (wide, long * 0.6, 0.012), "plain", t, 1, tint=GOLD, number=0.3)
        if k in (0, 2, 3):
            window(mesh, at(*m, 1393.6 if k != 0 else 1396.8), o, 0.55, 0.9, None)
    # Its roof: slates on the square foot that sweeps up into the eight sides of the spire, which is of copper gone dark green
    eight = lambda r, z: [at(tu + r * np.cos(x), tv + r * np.sin(x), z) for x in np.arange(8) * np.pi / 4]
    square = lambda r, z: [at(tu + r * c, tv + r * s, z) for c, s in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))]
    rings = [square(4.23, EAVES), square(3.15, EAVES + 0.62), [0.45 * p + 0.55 * q for p, q in zip(square(2.35, EAVES + 1.3), eight(2.75, EAVES + 1.3))]]
    rings += [eight(2.32 * (1 - s) ** 1.22 + 0.05, EAVES + 1.3 + 12.9 * s) for s in np.linspace(0, 1, 9)]
    for k, (a_, b_) in enumerate(zip(rings[:-1], rings[1:])):
        for i in range(8):
            j = (i + 1) % 8
            n = np.cross(a_[j] - a_[i], b_[i] - a_[i])
            mesh.polygon([a_[i], a_[j], b_[j], b_[i]], "slates" if k < 2 else "seam", along=np.cross([0, 0, 1.0], n), tint=SLATE if k < 2 else COPPER, number=0.4)
    for i in range(8):
        mesh.tube([r[i] for r in rings[2:]], np.linspace(0.055, 0.03, len(rings) - 2), "plain", 5, tint=np.array(COPPER) * 1.3, number=0.5)
    for i in (1, 3, 5, 7):
        mesh.tube([r[i] for r in rings[:3]], 0.07, "plain", 5, tint=SLATE, number=0.4)
    edge = square(4.23, EAVES - 0.14)
    for i in range(8):
        mesh.polygon([edge[i], edge[(i + 1) % 8], rings[0][(i + 1) % 8], rings[0][i]], "plain", tint=SLATE, number=0.5)
    under = square(4.23, EAVES - 0.14)
    mesh.polygon([under[k] for k in (7, 5, 3, 1)], "planks", tint=(0.10, 0.05, 0.03))
    top = EAVES + 14.2
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    mesh.lathe(at(tu, tv, top + 0.2), np.c_[0.30 * np.cos(a), 0.30 * np.sin(a)], "plain", 14, tint=GOLD, number=0.25)
    mesh.tube([at(tu, tv, top), at(tu, tv, top + 2.6)], [0.05, 0.025], "plain", 6, tint=IRON, number=0.5)
    for z, wide in ((1.9, 0.55), (1.45, 0.28)):
        mesh.tube([at(tu, tv - wide, top + z), at(tu, tv + wide, top + z)], 0.028, "plain", 6, tint=IRON, number=0.5)

    # The parish house, with a painting on the wall to the square
    roof(lift[manse], "tiles", BROWN)
    e0, e1, w0, w1, peak = 13.2, 26.3, -10.85, -24.3, -17.32
    rise = lambda v: 1392.45 + (1 - abs(v - peak) / 7.4) * 4.6
    for u, p, q in ((e0, w0, w1), (e1, w1, w0)):
        wall((u, p), (u, q), [(0, rise(p)), ((peak - p) / (q - p), rise(peak) - 0.1), (1, rise(q))], tint=(0.66, 0.68, 0.70))
    wall((e0, w1), (e1, w1), 1392.7, tint=(0.66, 0.68, 0.70)), wall((e1, w0), (e0, w0), 1392.7, tint=(0.66, 0.68, 0.70))
    level, west, wood = low(e0, -17), way(-1, 0), (0.10, 0.055, 0.028)
    for x in (503, 535, 565):
        window(mesh, at(e0, w0 - (x - 480) / 16, level + 5.0), west, 0.95, 0.85, None)
    for x, z in ((613, 5.0), (665, 5.0), (570, 7.3), (617, 7.3)):
        window(mesh, at(e0, w0 - (x - 480) / 16, level + z), west, 1.05, 0.85, wood)
    for x in (525, 557):  # Closed blinds
        box(e0, w0 - (x - 480) / 16, level + 3.1, (0.04, 0.75, 0.52), "plain", tint=(0.6, 0.61, 0.62), number=0.6)
    for x in (492, 551, 594, 623, 651):
        box(e0, w0 - (x - 480) / 16, level + 0.75, (0.03, 0.7, 0.36), "plain", tint=(0.32, 0.33, 0.34), number=0.6)
    for x in (505, 612):
        window(mesh, at(e0, w0 - (x - 480) / 16 + (0.3 if x < 600 else 0), level + 9.0 if x > 600 else level + 7.3), west, 0.5, 0.5, None)
    paint = lambda x, z, points, tint: mesh.polygon([at(e0 - 0.012, w0 - (x - 480) / 16 - p, level + 2.0 + z + q) for p, q in points], "plain", tint=tint, number=0.8)
    fresco = [(0.55, 0.52, 0.49), (0.52, 0.47, 0.43), (0.60, 0.59, 0.57), (0.53, 0.51, 0.50)]
    for x, tall, tint in ((624, 1.5, 0), (633, 1.75, 1), (642, 1.6, 3)):  # Three figures, an ox, and the ground that they stand on
        paint(x, 0.15, ((-0.30, 0), (0.30, 0), (0.17, tall * 0.8), (-0.17, tall * 0.8)), fresco[tint])
        disc(at(e0, w0 - (x - 480) / 16, level + 2.15 + tall * 0.9), west, 0.14, 0.0, sides=12, off=0.014, tint=(0.52, 0.45, 0.40), number=0.8)
    paint(656, 0.55, ((-0.55, 0.05), (0.55, 0), (0.62, 0.55), (0.35, 0.7), (-0.6, 0.62)), fresco[1])
    paint(649, 0.62, ((-0.32, 0.45), (0.05, 0.42), (0.02, 0.85), (-0.22, 0.9)), fresco[1])
    for d in (-0.45, -0.3, 0.3, 0.45):
        paint(656, 0.0, ((d - 0.05, 0.1), (d + 0.05, 0.1), (d + 0.06, 0.62), (d - 0.06, 0.62)), fresco[3])
    paint(640, 0.0, ((-1.5, 0), (1.6, -0.04), (1.5, 0.12), (-1.4, 0.15)), fresco[2])
    for v, out in ((w1, way(0, -1)), (w0, way(0, 1))):
        for u in np.arange(14.9, 25.5, 2.45) if v == w1 else (24.4,):
            for z in (2.2, 5.0):
                window(mesh, at(u, v, low(u, v) + z), out, 1.0, 1.15, wood)
    for v in np.arange(-22.6, -11.5, 2.75):
        for z in (2.2, 5.0):
            window(mesh, at(e1, v, low(e1, v) + z), way(1, 0), 1.0, 1.15, wood)
    box(19.5, peak, 1397.6, (0.4, 0.4, 0.8), "plaster", tint=(0.3, 0.28, 0.26)), box(19.5, peak, 1398.45, (0.5, 0.5, 0.05), "seam", tint=(0.1, 0.09, 0.09))
    # Between it and the tower: the old link, and the glazed entry before it with a roof of its own
    wall((15.2, w0 + 2.3), (15.2, w0), 1392.8), wall((22.7, w0), (22.7, w0 + 2.3), 1393.0), wall((22.7, w0 + 2.3), (15.2, w0 + 2.3), 1393.0)
    roof([np.array([at(*p) for p in t]) for t in (((12.9, -3.9, 1388.5), (12.9, -10.85, 1388.5), (16.2, -10.85, 1390.2)), ((12.9, -3.9, 1388.5), (16.2, -10.85, 1390.2), (16.2, -3.9, 1390.2)))], "slates", (0.10, 0.082, 0.072), 0.14)
    wall((13.5, -4.3), (13.5, w0), 1388.7)
    for v in np.arange(-5.1, -10.6, -1.0):
        window(mesh, at(13.5, v, low(13.5, v) + 1.0), west, 0.8, 1.25, None)
    door(mesh, at(13.46, -7.6, low(13.5, -7.6)), west, 1.1, 2.2, (0.10, 0.05, 0.03))

    # The chapel
    cu, cv = 21.7, 20.0
    ring = [(cu + 2.15 * np.cos(x), cv + 2.15 * np.sin(x)) for x in np.arange(11) * np.pi / 5]
    for i, (p, q) in enumerate(zip(ring[:-1], ring[1:])):
        wall(p, q, 1387.95)
        m, d = (np.array(p) + q) / 2, (np.array(q) - p) / np.linalg.norm(np.array(q) - p)
        if i % 3 == 1:
            arched(at(*m, low(*m) + 1.2), way(d[1], -d[0]), 0.5, 0.7)
        elif i == 6:
            door(mesh, at(*m, low(*m)), way(d[1], -d[0]), 0.85, 2.0, (0.10, 0.045, 0.025))
    profile = [(2.62, 1387.66), (1.95, 1388.15), (1.36, 1388.78), (0.98, 1389.5), (0.66, 1390.35), (0.34, 1391.7), (0.03, 1393.5)]
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        for i in range(10):
            x, y = i * np.pi / 5, (i + 1) * np.pi / 5
            f = [at(cu + r * np.cos(w), cv + r * np.sin(w), z) for r, w, z in ((r0, x, z0), (r0, y, z0), (r1, y, z1), (r1, x, z1))]
            mesh.polygon(f, "slates", along=np.cross([0, 0, 1.0], np.cross(f[1] - f[0], f[3] - f[0])), tint=(0.17, 0.035, 0.026), number=0.4)
            if z0 == profile[0][1]:
                mesh.polygon([f[0] - (0, 0, 0.1), f[1] - (0, 0, 0.1), f[1], f[0]], "plain", tint=(0.10, 0.03, 0.025), number=0.7)
                mesh.polygon([f[1] - (0, 0, 0.1), f[0] - (0, 0, 0.1), at(cu, cv, z0 - 0.1)], "plain", tint=(0.35, 0.33, 0.30), number=0.8)
    mesh.tube([at(cu, cv, 1393.4), at(cu, cv, 1394.3)], 0.02, "plain", 5, tint=IRON, number=0.5)
    mesh.lathe(at(cu, cv, 1393.75), 0.10 * np.c_[np.cos(a), np.sin(a)], "plain", 10, tint=GOLD, number=0.25)

    # The churchyard: its wall of rubble with a coping of slabs, and the graves in rows on both sides of a path
    for p, q, z0, z1 in (((2.3, 7.2), (2.3, 19.9), 1385.3, 1385.5), ((2.3, 20.2), (9.7, 20.6), 1385.5, 1385.8), ((9.7, 20.6), (19.5, 20.5), 1385.8, 1386.6), ((21.8, 7.3), (21.8, 17.9), 1387.5, 1387.3)):
        p, q = np.array(p), np.array(q)
        d = (q - p) / np.linalg.norm(q - p)
        out = np.array([-d[1], d[0]]) * 0.28
        wall(q + out, p + out, [(0, z1), (1, z0)], "rubble", (0.23, 0.225, 0.21)), wall(p - out, q - out, [(0, z0), (1, z1)], "rubble", (0.23, 0.225, 0.21))
        for s in np.arange(0.45, np.linalg.norm(q - p), 0.9):
            m = p + d * s
            box(*m, np.interp(s, (0, np.linalg.norm(q - p)), (z0, z1)) + 0.05, (*(np.abs(d) * 0.44 + np.abs(out) / 0.28 * 0.34), 0.06), "plaster", tint=np.array(STONE) * dice.uniform(0.75, 1.1), number=dice.random())
    for v in (9.2, 11.3, 13.4, 15.9, 18.0):
        for u in np.arange(4.4, 19.6, 1.35):
            if dice.random() < 0.12:
                continue
            u, z = u + dice.normal(0, 0.05), low(u, v)
            box(u, v - 0.75, z + 0.05, (0.34, 0.62, 0.09), "rock", tint=(0.20, 0.20, 0.19)), box(u, v - 0.75, z + 0.07, (0.28, 0.56, 0.10), "scree", tint=(0.045, 0.035, 0.025))
            for _ in range(dice.integers(4, 11)):  # Flowers
                tone = [(0.45, 0.03, 0.03), (0.55, 0.50, 0.42), (0.50, 0.30, 0.03), (0.30, 0.05, 0.20), (0.06, 0.12, 0.03), (0.05, 0.10, 0.03)][dice.integers(6)]
                mesh.lathe(at(u + dice.uniform(-0.2, 0.2), v - 0.75 + dice.uniform(-0.45, 0.45), z + 0.16), dice.uniform(0.35, 0.7) * np.array([(0.13, 0.0), (0.15, 0.08), (0.09, 0.18), (0.0, 0.21)]), "cloth", 7, tint=tone, number=0.5)
            grey = np.array([(0.10, 0.10, 0.105), (0.32, 0.31, 0.29), (0.20, 0.19, 0.18), (0.45, 0.44, 0.42)][dice.integers(4)]) * dice.uniform(0.8, 1.1)
            if dice.random() < 0.45:  # A cross of iron or wood on a stone
                tint, tall = (IRON, 1.15) if dice.random() < 0.6 else ((0.12, 0.07, 0.04), 1.05)
                box(u, v, z + 0.13, (0.2, 0.13, 0.17), "plaster", tint=grey), box(u, v, z + 0.3 + tall / 2, (0.032, 0.022, tall / 2), "planks" if tall < 1.1 else "plain", 2, tint=tint), box(u, v, z + 0.3 + tall * 0.68, (0.25, 0.022, 0.032), "planks" if tall < 1.1 else "plain", tint=tint)
            else:
                tall, wide = dice.uniform(0.6, 1.0), dice.uniform(0.24, 0.36)
                box(u, v, z + tall / 2, (wide, 0.07, tall / 2), "plaster", tint=grey, number=dice.random())
                if dice.random() < 0.6:  # Its head is round
                    mesh.tube([at(u, v - 0.07, z + tall), at(u, v + 0.07, z + tall)], wide, "plaster", 20, tint=grey, number=0.5)
