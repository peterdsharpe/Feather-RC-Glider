"""The pilot's hair, as locks of some thousand narrow cards that the shader (shaders/pilot_surface.wgsl) splits into strands, and his glasses. All in the axes of his head: x to
his right, y ahead, z up, from between his eyes' centers [m]."""
import numpy as np
from scipy.spatial import cKDTree

MIDDLE = np.array([0.0, -0.085, 0.030])  # Of his skull
WHORL = np.array([0.10, -0.52, 0.85]) / np.linalg.norm([0.10, -0.52, 0.85])  # Where his hair turns round on the crown: from there it lies all ways
BLACK = np.array([0.0108, 0.0080, 0.0068])

# His lenses' outline by his photos: its distance from the middle every 7.5 degrees, from toward the nose round over the brow [mm]; and where the middles are
OUTLINE = [23.3, 22.9, 22.6, 22.4, 22.3, 22.2, 22.2, 22.4, 22.8, 23.0, 22.8, 22.5, 22.3, 22.4, 22.6, 23.0, 23.2, 23.1, 23.1, 23.2, 23.4, 23.5, 23.5, 23.5, 23.7, 24.1, 24.5, 25.0, 25.5, 25.6, 25.5, 25.0, 24.4, 23.7, 23.1, 22.7, 22.6, 22.6, 22.9, 23.3, 23.8, 24.3, 24.6, 24.9, 25.1, 25.0, 24.5, 23.9]
LENS = np.array([0.0323, 0.0305, -0.0072])
SLANT = np.radians(8)  # Their lower edges are nearer to the cheeks


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Scalp:
    """By the direction from the skull's middle: how far the skin is, and how far it is grown with hair (0 to 1)."""

    def __init__(self, places, grown):
        d = places - MIDDLE
        self.far = np.linalg.norm(d, axis=1)
        self.tree, self.grown = cKDTree(d / self.far[:, None]), grown

    def at(self, u):
        d, i = self.tree.query(u, k=6)
        w = 1 / (d + 0.004) ** 2
        w /= w.sum(1, keepdims=True)
        return (self.far[i] * w).sum(1), (self.grown[i] * w).sum(1)


PARTING = -0.40  # Over his left eye


def flow(u):
    """Which way hair lies, along the skin: away from the whorl; on top and along the brow across to his right, from a parting over his left eye."""
    away = u - WHORL
    front = step(u[:, 1], -0.20, 0.45) * step(u[:, 2], 0.12, 0.50)
    brow = step(u[:, 1], 0.40, 0.75) * step(u[:, 2], 0.05, 0.28)
    right = step(u[:, 0], PARTING - 0.25, PARTING + 0.22)  # Over a broad strip: no bare line
    d = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-6)
    over, beside = front * right, front * (1 - right)
    d = d * (1 - 0.50 * over - 0.42 * brow * right)[:, None] + np.outer(0.95 * over + 0.45 * brow * right, (1, 0.0, 0)) + np.outer(0.75 * beside, (-0.75, -0.55, -0.2))
    low = step(-u[:, 2], -0.35, 0.15)
    d += np.outer((0.9 + 1.6 * step(u[:, 1], -0.05, 0.25)) * low, (0, -0.10, -1.0))
    swirl = np.cross(u, WHORL)  # About the whorl itself it goes round
    d += swirl * (2.0 * np.exp(-((np.linalg.norm(away, axis=1) / 0.24) ** 2)))[:, None]
    d -= u * (d * u).sum(1, keepdims=True)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)


def growth(u):
    """Length, and how far from the skin it lies [m]."""
    top = step(u[:, 2], 0.15, 0.70)
    nape = step(-u[:, 2], 0.02, 0.50)
    brow = step(u[:, 1], 0.50, 0.75) * step(u[:, 2], 0.05, 0.3)
    temple = step(u[:, 1], 0.05, 0.35) * step(-u[:, 2], -0.35, 0.0)
    long = 0.038 + 0.034 * top - 0.020 * nape - 0.006 * brow * top - 0.012 * temple
    high = 0.0135 + 0.0145 * top - 0.0110 * nape - 0.0070 * temple - 0.004 * brow
    return long, high - 0.0060 * step(np.abs(u[:, 0]), 0.45, 0.85) * step(u[:, 2], -0.35, 0.05)  # Close at the sides


def divided(u):
    """How near it is to where hair goes different ways from one place (0 to 1): the whorl and the parting."""
    parting = np.exp(-(((u[:, 0] - PARTING) / 0.13) ** 2)) * step(u[:, 1], -0.25, 0.1) * step(u[:, 2], 0.25, 0.55)
    return np.maximum(np.exp(-((np.linalg.norm(u - WHORL, axis=1) / 0.27) ** 2)), parting)


POINTS = 6  # Of a card's middle line
OVER = 70  # Locks that go over the whorl


def locks(rng, scalp, roots, loose=0.0):
    """How hair hangs together: for each lock, from its root, twelve directions from the skull's middle, and how high it lies, as a share of what is usual there."""
    u = (roots - MIDDLE) / np.linalg.norm(roots - MIDDLE, axis=1, keepdims=True)
    n = len(u)
    long = growth(u)[0] * rng.uniform(0.85, 1.25, n)
    whorl = np.exp(-((np.linalg.norm(u - WHORL, axis=1) / 0.22) ** 2))
    parting = np.exp(-(((u[:, 0] - PARTING) / 0.09) ** 2)) * step(u[:, 1], -0.2, 0.3) * step(u[:, 2], 0.3, 0.6)
    bend = rng.normal(0, 0.15 + 0.3 * loose, n) + rng.normal(0, 0.8, n) * whorl + rng.normal(0, 0.40, n) * parting
    wave, phase = rng.uniform(0.05, 0.30, n), rng.uniform(0, 2 * np.pi, n)
    # None goes far beyond where hair grows: over the brow in loose tips, over the ears and the nape hardly
    way, over = u, np.full(n, 1.0)
    for k in range(1, 12):
        way = way + flow(way) * (long / 11 / scalp.far.mean())[:, None]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        over = np.where((over == 1.0) & (scalp.at(way)[1] < 0.35), k / 11, over)
    beyond = 0.0035 + (0.006 + 0.010 * rng.random(n) ** 2) * step(u[:, 1], 0.35, 0.65) * step(u[:, 2], 0.15, 0.45)
    burn = step(u[:, 1], 0.05, 0.25) * step(-u[:, 2], 0.05, 0.25)
    long = np.maximum(np.minimum(long, long * over + beyond + 0.003 * burn), 0.006 + 0.006 * burn)
    path = [u]
    for k in range(11):
        s, w = k / 10, flow(u)
        a = bend * (0.5 + s) + wave * np.sin(phase + 5.0 * s)
        w = w * np.cos(a)[:, None] + np.cross(u, w) * np.sin(a)[:, None]
        u = u + w * (long / 11 / scalp.at(u)[0])[:, None]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        path.append(u)
    # From the whorl all others go away: so some begin beside it and go straight over it
    m = OVER
    a, side = rng.uniform(0, 2 * np.pi, m), np.cross(WHORL, (1.0, 0, 0))
    side /= np.linalg.norm(side)
    out = np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(WHORL, side)
    b = rng.normal(0, 0.5, m)[:, None]
    course = -out * np.cos(b) + np.cross(WHORL, out) * np.sin(b)
    over = WHORL + (rng.uniform(0.05, 0.26, m)[:, None] * out)[:, None] + course[:, None] * np.linspace(0, 0.44, 12)[None, :, None]
    over /= np.linalg.norm(over, axis=2, keepdims=True)
    return np.r_[np.stack(path, 1), over], np.r_[rng.uniform(0.62, 1.22, n), rng.uniform(0.75, 1.0, m)], np.r_[long, np.full(m, 0.045)]


def cards(rng, scalp, roots, held, width, layers=(0.25, 1.0), loose=0.0, crossing=0):
    """Strips that follow the hair: each one's middle line (count, POINTS, 3), its width [m], how it is tilted about that line [rad], a number of its own, and how
    near it is to the outside (0 to 1). `held`: the locks, to which they are drawn together toward their tips;
    the last `crossing` of them go over the whorl."""
    path, lift, long = held
    count = len(roots)
    u = (roots - MIDDLE) / np.linalg.norm(roots - MIDDLE, axis=1, keepdims=True)
    which = np.r_[cKDTree(path[:-OVER, 0]).query(u[: count - crossing])[1], len(path) - OVER + cKDTree(path[-OVER:, 0]).query(u[count - crossing :])[1]]
    off = u - path[which, 0]
    layer = rng.uniform(*layers, count) ** 0.75
    high = growth(u)[1] * layer * (0.45 + 0.55 * lift[which]) + 0.0005
    split = divided(u)
    reach, pull = rng.uniform(0.66, 1.0, count), rng.uniform(0.35, 0.85, count)
    line = []
    for k in range(POINTS):
        s = k / (POINTS - 1)
        t = s * reach * (path.shape[1] - 1)
        i = np.minimum(t.astype(int), path.shape[1] - 2)
        f = (t - i)[:, None]
        w = path[which, i] * (1 - f) + path[which, i + 1] * f + off * (1 - pull * s**1.3)[:, None] + rng.normal(0, 0.0035 * s + 0.008 * loose * s, (count, 3))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        rise = 1 - np.exp(-s / (0.22 - 0.08 * step(u[:, 1], 0.5, 0.8) - 0.13 * split))
        h = high * rise * (1 - 0.40 * s**2.2) * (1 + loose * 0.6 * s) - 0.0015 * (1 - rise)
        # Beyond where it grows it comes down on the skin
        line.append(MIDDLE + w * (scalp.at(w)[0] + np.maximum(h, 0.0004 + 0.0012 * layer * s))[:, None])
    width = width * (1 - 0.62 * step(-u[:, 2], -0.05, 0.25))  # Finer where it is short
    return np.stack(line, 1), np.minimum(width * rng.uniform(0.7, 1.3, count), np.maximum(0.25 * long[which], 0.0012)), rng.normal(0, 0.30, count), rng.uniform(0, 1, count), np.clip(layer, 0, 1)


def strips(line, width, tilt):
    """The cards' two sides, as sim/render/src/pilot.rs makes them: (count, POINTS, 2, 3)."""
    way = np.gradient(line, axis=1)
    way /= np.linalg.norm(way, axis=2, keepdims=True)
    up = line - MIDDLE
    up /= np.linalg.norm(up, axis=2, keepdims=True)
    across = np.cross(way, up)
    across /= np.maximum(np.linalg.norm(across, axis=2, keepdims=True), 1e-6)
    tilt = tilt[:, None, None]
    across = across * np.cos(tilt) + np.cross(across, way) * np.sin(tilt)
    half = width[:, None, None] / 2 * (1 - 0.75 * np.linspace(0, 1, line.shape[1])[None, :, None] ** 2)
    return np.stack([line - across * half, line + across * half], 2)


def scattered(rng, p, tri, grown, n, least=0.35):
    """Places spread over the triangles that hair grows on."""
    area = 0.5 * np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1)
    out = []
    while sum(map(len, out)) < n:
        t = rng.choice(len(tri), 4 * n, p=area / area.sum())
        a, b = rng.random((2, 4 * n))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        w = np.stack([1 - a - b, a, b], 1)
        g = (grown[tri[t]] * w).sum(1)
        out.append((p[tri[t]] * w[..., None]).sum(1)[g > least + 0.3 * rng.random(4 * n)])
    q = np.concatenate(out)
    # The ones farthest from one another of them
    order, keep, tree = rng.permutation(len(q)), [], cKDTree(q)
    near = np.sqrt(area[grown[tri].mean(1) > least].sum() / n) * 0.62
    gone = np.zeros(len(q), bool)
    for i in order:
        if not gone[i]:
            keep.append(i)
            gone[tree.query_ball_point(q[i], near)] = True
    return q[keep][:n]


def hair(parts, places, tri, grown, turns, at, count=10500):
    """`places`, `tri`: the skin that may have hair, without the ears, and how far it goes with the head; `at`: where the head's axes begin in the body's. Gives
    the cards as pilot.rs reads them, 42 bytes each: the middle line / 2 m (i16), then as u8 width / 2 cm, tilt (half a turn to either side), its own number, how
    near it is to the outside, how loose it is, and how far it goes with the head."""
    rng = np.random.default_rng(11)
    scalp = Scalp(places, grown)
    # Under all a dark hull, so that no skin shines through where the cards part
    u = (places - MIDDLE) / np.linalg.norm(places - MIDDLE, axis=1, keepdims=True)
    high = growth(u)[1] * 0.45 * (1 - 0.85 * divided(u)) * step(grown, 0.45, 1.0) - 0.0012 * (1 - step(grown, 0.3, 0.6))
    keep = (grown[tri].min(1) > 0.6) & ~((u[tri][:, :, 2].mean(1) < 0.02) & (u[tri][:, :, 1].mean(1) > 0.0))
    hull = places + u * high[:, None]
    parts.add("hair", hull + at, tri[keep], uv=(0.5, 0.0), tint=BLACK * 0.6, number=1.0, turns=turns[:, None], moved=flow(u) * 0.04, own=0.5)
    near, rows = cKDTree(places), []
    held = locks(rng, scalp, scattered(rng, places, tri, grown, 560))
    for n, width, layers, loose in ((count, 0.0032, (0.15, 1.0), 0.0), (count // 16, 0.0016, (0.9, 1.25), 1.0)):
        roots = scattered(rng, places, tri, grown, n, 0.30)
        burn = roots[(roots[:, 2] < 0.022) & (roots[:, 1] > -0.06) & (np.abs(roots[:, 0]) > 0.05)]
        roots = np.r_[roots, np.repeat(burn, 5, 0) + rng.normal(0, 0.0018, (5 * len(burn), 3)) * (0.4, 1, 1)]  # His sideburns are as thick
        d = WHORL + np.r_[rng.normal(0, 0.16, (n // 20, 3)), rng.normal(0, 0.13, (n // 24, 3))]  # More about the whorl
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        roots = np.r_[roots, MIDDLE + d * scalp.at(d)[0][:, None]]
        line, width, tilt, own, layer = cards(rng, scalp, roots, held, width, layers, loose, n // 24)
        m = len(roots)
        sides = strips(line, width, tilt) + at
        k = np.arange(m * POINTS * 2).reshape(m, POINTS, 2)
        quads = np.stack([k[:, :-1, 0], k[:, :-1, 1], k[:, 1:, 1], k[:, 1:, 0]], -1).reshape(-1, 4)
        goes = turns[near.query(roots)[1]]
        parts.add("hair", sides.reshape(-1, 3), np.concatenate([quads[:, :3], quads[:, [0, 2, 3]]]), tint=BLACK, turns=np.repeat(goes, 2 * POINTS)[:, None], own=0.0)
        row = np.zeros(m, dtype=[("line", "<i2", (POINTS, 3)), ("rest", "u1", 6)])
        row["line"] = np.round((line + at) / 2 * 32767)
        row["rest"] = np.round(np.clip(np.stack([width / 0.02, tilt / np.pi * 0.5 + 0.5, own, layer, np.full(m, loose), goes], 1), 0, 1) * 255)
        rows.append(row)
        print("hair:", m, "cards")
    rows = np.concatenate(rows)
    return rows[rng.permutation(len(rows))].tobytes()


def lens_places(x, z):
    """Where a place on his lenses is, which lean and bend a little: by how far it is to his right and up."""
    return np.stack([x, LENS[1] - np.abs(x / 0.055) ** 2 * 0.0035 + z * np.tan(SLANT), z], -1)


def rims():
    """His lenses' outlines, the left one first: (2, 96, 3)."""
    a, r = np.radians(np.arange(48) * 7.5 - 180), np.array(OUTLINE) / 1000
    fine = np.linspace(-np.pi, np.pi, 97)[:-1]
    r = np.interp(fine, np.r_[a, np.pi], np.r_[r, r[0]])
    return np.array([lens_places(s * (LENS[0] + r * np.cos(fine)), LENS[2] + r * np.sin(fine)) for s in (-1, 1)])


def glasses(parts, at, ears):
    """`ears`: for the left and the right one the places where the arm goes over its root and where it ends behind it; `at` as above."""
    gold, black = np.array([0.90, 0.60, 0.27]), np.array([0.012, 0.011, 0.011])
    for s, outline in zip((-1, 1), rims()):
        k = dict(turns=1.0)
        middle = lens_places(np.array([s * LENS[0]]), np.array([LENS[2]]))[0]
        out = (outline - middle) / np.linalg.norm(outline - middle, axis=1, keepdims=True)
        ahead = np.array([0, 1.0, 0])
        # The rim: gold round the lens, its front enamelled black
        for off, across, deep, tint, rough in ((0.0000, 0.00045, 0.0010, gold, 0.25), (0.00045, 0.00046, 0.0004, black, 0.35)):
            angle = np.arange(8) / 8 * 2 * np.pi
            rows = np.array([p + o * across * np.cos(t) + ahead * (deep * np.sin(t) + off * 1.6) for t in angle for p, o in zip(outline, out)]).reshape(8, 96, 3).transpose(1, 0, 2)
            rows = np.r_[rows, rows[:1]] + at
            parts.sheet("metal", rows, closed=True, tint=tint, number=rough, flip=s < 0, **k)
        # The lens, bent a little
        rings = np.linspace(0.02, 0.985, 6)
        rows = np.array([middle + (outline - middle) * q + ahead * 0.0022 * (1 - q * q) for q in rings])
        rows = np.concatenate([rows, rows[:, :1]], 1) + at
        parts.sheet("lens", rows, tint=(0.02, 0.02, 0.02), number=0.05, flip=s > 0, normal=None, **k)
        # The hinge, and the arm over the ear's root and down behind it
        over, behind = (np.array(e) for e in ears[0 if s < 0 else 1])
        begin = lens_places(np.array([s * 0.0553]), np.array([0.0015]))[0]
        corner = begin + (s * 0.0135, -0.0045, 0.0005)
        parts.tube("metal", np.array([begin, begin + (s * 0.007, 0.0005, 0.0006), corner]) + at, [0.0012, 0.0015, 0.0014], 8, tint=gold, number=0.22, **k)
        line = np.array([corner, corner * 0.5 + over * 0.5 + (s * 0.0012, 0, 0.0006), over, (over + behind) / 2 + (0, -0.001, 0.0045), behind])
        t = np.linspace(0, 1, 26)
        from scipy.interpolate import CubicSpline

        line = CubicSpline([0, 0.36, 0.72, 0.86, 1.0], line)(t)
        cut = 17  # Its end is of brown shell
        parts.tube("metal", line[: cut + 1] + at, 0.0009, 8, tint=gold, number=0.22, **k)
        parts.tube("plain", line[cut:] + at, 0.0013, 8, tint=(0.030, 0.014, 0.008), number=0.3, **k)
        # Its pad on the nose, on a wire
        pad = np.array([s * 0.0078, 0.0225, -0.0085])
        edge = outline[np.argmin(np.linalg.norm(outline - (s * 0.0105, LENS[1], -0.002), axis=1))]
        parts.tube("metal", np.array([edge, edge * 0.5 + pad * 0.5 + (0, -0.002, 0.002), pad]) + at, 0.0005, 6, tint=gold, number=0.25, **k)
        turn = np.array([[0.75 * 1, 0, 0.66 * s], [0, 1, 0], [-0.66 * s, 0, 0.75]])
        parts.box("plain", pad + at, (0.0009, 0.0026, 0.0052), turn, 0.9, tint=(0.34, 0.27, 0.21), number=0.35, **k)
    b = np.linspace(-1, 1, 15)
    bridge = np.stack([b * 0.0092, LENS[1] + 0.0008 + 0.0012 * (1 - b**2), 0.0022 + 0.0024 * (1 - np.abs(b) ** 2.6)], 1)
    parts.tube("metal", bridge + at, 0.0011, 8, tint=gold, number=0.22, turns=1.0)
