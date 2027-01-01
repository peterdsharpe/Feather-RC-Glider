"""The pilot's hair, as some thousand narrow cards that the shader (shaders/pilot.wgsl) splits into strands, and his glasses. All in the axes of his head: x to
his right, y ahead, z up, from between his eyes' centers [m]."""
import numpy as np
from scipy.spatial import cKDTree

MIDDLE = np.array([0.0, -0.085, 0.030])  # Of his skull
WHORL = np.array([0.10, -0.52, 0.85]) / np.linalg.norm([0.10, -0.52, 0.85])  # Where his hair turns round on the crown: from there it lies all ways
BLACK = np.array([0.013, 0.0105, 0.0095])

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
    front = step(u[:, 1], -0.20, 0.50) * step(u[:, 2], 0.30, 0.70)
    brow = step(u[:, 1], 0.35, 0.72) * step(u[:, 2], 0.22, 0.55)
    right = step(u[:, 0], PARTING - 0.12, PARTING + 0.10)
    d = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-6)
    over, beside = front * right, front * (1 - right)
    d = d * (1 - 0.55 * over - 0.75 * brow * right)[:, None] + np.outer(0.95 * over + 0.35 * brow * right, (1, 0.05, 0)) + np.outer(1.1 * beside, (-0.75, -0.55, -0.2))
    low = step(-u[:, 2], -0.35, 0.15)
    d += np.outer(0.9 * low, (0, -0.18, -1.0))
    swirl = np.cross(u, WHORL)  # About the whorl itself it goes round
    d += swirl * (0.8 * np.exp(-((np.linalg.norm(away, axis=1) / 0.30) ** 2)))[:, None]
    d -= u * (d * u).sum(1, keepdims=True)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)


def growth(u):
    """Length, and how far from the skin it lies [m]."""
    top = step(u[:, 2], 0.15, 0.75)
    nape = step(-u[:, 2], 0.05, 0.50)
    brow = step(u[:, 1], 0.50, 0.75) * step(u[:, 2], 0.2, 0.5)
    temple = step(u[:, 1], 0.05, 0.35) * step(-u[:, 2], -0.35, 0.0)
    long = 0.026 + 0.032 * top - 0.014 * nape - 0.016 * brow * top - 0.009 * temple
    high = 0.0095 + 0.0135 * top - 0.0070 * nape - 0.0055 * temple - 0.001 * brow
    return long, high


def cards(rng, scalp, roots, count, width, layers=(0.30, 1.0), stray=0.0, points=8, longer=1.0):
    """Strips that follow the hair: places (count, points, 2, 3), the way of the strands and the normal in the same form, and a number of its own for each."""
    d = roots - MIDDLE
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    long, high = growth(u)
    clump = np.floor(roots * 70) @ np.array([12.9898, 78.233, 37.719])
    clump = np.modf(np.abs(np.sin(clump)) * 43758.5)[0]
    long = long * rng.uniform(0.72, 1.12, count) * longer
    layer = rng.uniform(*layers, count) ** 0.7
    bend = 0.26 * (clump - 0.5) + rng.normal(0, 0.09 + 0.35 * stray, count)
    curl = rng.normal(0, 0.12 + 0.5 * stray, count)
    lift = high * layer + 0.0006
    line, ways = [], []
    for k in range(points):
        s = k / (points - 1)
        far, grown = scalp.at(u)
        rise = 1 - np.exp(-s / 0.22)
        h = lift * rise * (1 - 0.35 * s**2.2) * (1 + stray * 0.5 * s) - 0.0015 * (1 - rise)
        # Beyond where it grows it comes down on the skin
        line.append(MIDDLE + u * (far + np.maximum(h, 0.0004 + 0.0012 * layer * s))[:, None])
        w = flow(u)
        a = bend * (0.4 + s) + curl * s * s
        w = w * np.cos(a)[:, None] + np.cross(u, w) * np.sin(a)[:, None]
        ways.append(w)
        u = u + w * (long / (points - 1) / far)[:, None]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
    line = np.stack(line, 1)
    way = np.gradient(line, axis=1)
    way /= np.linalg.norm(way, axis=2, keepdims=True)
    up = line - MIDDLE
    up /= np.linalg.norm(up, axis=2, keepdims=True)
    across = np.cross(way, up)
    across /= np.maximum(np.linalg.norm(across, axis=2, keepdims=True), 1e-6)
    normal = np.cross(across, way)
    tilt = rng.normal(0, 0.22, count)[:, None, None]
    across = across * np.cos(tilt) + normal * np.sin(tilt)
    normal = np.cross(across, way)
    s = np.linspace(0, 1, points)[None, :, None]
    half = (width * rng.uniform(0.7, 1.25, count))[:, None, None] / 2 * (1 - 0.45 * s**2)
    sides = np.stack([line - across * half, line + across * half], 2)
    # They shine as one head of hair, not each for itself
    normal = 0.35 * normal + 0.65 * up
    rounded = np.stack([normal - across * 0.22, normal + across * 0.22], 2)
    return sides, np.repeat(way[:, :, None], 2, 2), rounded / np.linalg.norm(rounded, axis=3, keepdims=True), rng.uniform(0, 1, count), layer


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
    near = np.sqrt(area[grown[tri].mean(1) > least].sum() / n) * 0.72
    gone = np.zeros(len(q), bool)
    for i in order:
        if not gone[i]:
            keep.append(i)
            gone[tree.query_ball_point(q[i], near)] = True
    return q[keep][:n]


def hair(parts, places, tri, grown, at, count=3000):
    """`places`, `tri`: the skin that may have hair, without the ears; `at`: where the head's axes begin in the body's."""
    rng = np.random.default_rng(11)
    scalp = Scalp(places, grown)
    # Under all a dark hull, so that no skin shines through where the cards part
    u = (places - MIDDLE) / np.linalg.norm(places - MIDDLE, axis=1, keepdims=True)
    high = growth(u)[1] * 0.50 * step(grown, 0.45, 1.0) - 0.0012 * (1 - step(grown, 0.3, 0.6))
    keep = grown[tri].min(1) > 0.3
    hull = places + u * high[:, None]
    parts.add("hair", hull + at, tri[keep], uv=np.c_[0.5 + 0 * hull[:, 0], 0 * hull[:, 0]], tint=BLACK * 0.8, number=1.0, turns=1.0, moved=flow(u) * 0.04, own=0.5)
    indices = lambda m, k: np.concatenate([[(a, a + 1, a + 3), (a, a + 3, a + 2)] for c in range(m) for a in range(c * 2 * k, c * 2 * k + 2 * (k - 1), 2)])
    for n, width, layers, stray, pts in ((count, 0.0095, (0.25, 1.0), 0.0, 7), (count // 12, 0.005, (0.85, 1.12), 0.30, 7)):
        roots = scattered(rng, places, tri, grown, n)
        m = len(roots)
        sides, way, normal, own, layer = cards(rng, scalp, roots, m, width, layers, stray, pts)
        v = np.broadcast_to(np.linspace(0, 1, pts)[None, :, None], (m, pts, 2))
        x = np.broadcast_to(np.array([0.0, 1.0])[None, None], (m, pts, 2))
        light = np.broadcast_to((0.85 + 0.3 * own)[:, None, None], (m, pts, 2)).reshape(-1, 1)
        parts.add("hair", sides.reshape(-1, 3) + at, indices(m, pts), normal=normal.reshape(-1, 3), uv=np.stack([x, v], -1).reshape(-1, 2), tint=BLACK * light, number=0.0 if stray == 0 else 0.35, turns=1.0, moved=way.reshape(-1, 3) * 0.04, own=np.broadcast_to(own[:, None, None], (m, pts, 2)).reshape(-1, 1))
        print("hair:", m, "cards")
    return scalp


def glasses(parts, at, ears):
    """`ears`: where the temples lie on them, left and right; `at` as above."""
    gold, black = np.array([0.90, 0.60, 0.27]), np.array([0.012, 0.011, 0.011])
    a = np.radians(np.arange(48) * 7.5 - 180)
    r = np.array(OUTLINE) / 1000
    fine = np.linspace(-np.pi, np.pi, 97)[:-1]
    r = np.interp(fine, np.r_[a, np.pi], np.r_[r, r[0]])
    tilt = lambda x, z: np.stack([x, LENS[1] - np.abs(x / 0.055) ** 2 * 0.0035 + z * np.tan(SLANT) * 1.0, z], -1)
    for s in (-1, 1):
        x, z = s * (LENS[0] + r * np.cos(fine)), LENS[2] + r * np.sin(fine)
        outline = tilt(x, z)
        k = dict(turns=1.0)
        middle = tilt(np.array([s * LENS[0]]), np.array([LENS[2]]))[0]
        out = (outline - middle) / np.linalg.norm(outline - middle, axis=1, keepdims=True)
        ahead = np.array([0, 1.0, 0])
        # The rim: gold round the lens, its front enamelled black
        for off, across, deep, tint, rough in ((0.0000, 0.0006, 0.0011, gold, 0.25), (0.0006, 0.00062, 0.0004, black, 0.35)):
            angle = np.arange(8) / 8 * 2 * np.pi
            rows = np.array([p + o * across * np.cos(t) + ahead * (deep * np.sin(t) + off * 1.6) for t in angle for p, o in zip(outline, out)]).reshape(8, 96, 3).transpose(1, 0, 2)
            rows = np.r_[rows, rows[:1]] + at
            parts.sheet("metal", rows, closed=True, tint=tint, number=rough, flip=s < 0, **k)
        # The lens, bent a little
        rings = np.linspace(0.02, 0.985, 6)
        rows = np.array([middle + (outline - middle) * q + ahead * 0.0022 * (1 - q * q) for q in rings])
        rows = np.concatenate([rows, rows[:, :1]], 1) + at
        parts.sheet("lens", rows, tint=(0.02, 0.02, 0.02), number=0.05, flip=s > 0, normal=None, **k)
        # The hinge, and the arm to the ear and down behind it
        ear = np.array(ears[0 if s < 0 else 1])
        begin = tilt(np.array([s * 0.0553]), np.array([0.0015]))[0]
        corner = begin + (s * 0.0095, -0.004, 0.0005)
        parts.tube("metal", np.array([begin, begin + (s * 0.005, 0.0005, 0.0006), corner]) + at, [0.0012, 0.0015, 0.0014], 8, tint=gold, number=0.22, **k)
        line = np.array([corner, corner * 0.55 + ear * 0.45 + (s * 0.0035, 0, 0.0008), ear, ear + (-s * 0.001, -0.012, -0.007), ear + (-s * 0.002, -0.020, -0.024)])
        t = np.linspace(0, 1, 22)
        from scipy.interpolate import CubicSpline

        line = CubicSpline(np.linspace(0, 1, 5), line)(t)
        cut = 13  # Its end is of brown shell
        parts.tube("metal", line[: cut + 1] + at, 0.0009, 8, tint=gold, number=0.22, **k)
        parts.tube("plain", line[cut:] + at, 0.0014, 8, tint=(0.030, 0.014, 0.008), number=0.3, **k)
        # Its pad on the nose, on a wire
        pad = np.array([s * 0.0078, 0.0225, -0.0085])
        edge = outline[np.argmin(np.linalg.norm(outline - (s * 0.0105, LENS[1], -0.002), axis=1))]
        parts.tube("metal", np.array([edge, edge * 0.5 + pad * 0.5 + (0, -0.002, 0.002), pad]) + at, 0.0005, 6, tint=gold, number=0.25, **k)
        turn = np.array([[0.75 * 1, 0, 0.66 * s], [0, 1, 0], [-0.66 * s, 0, 0.75]])
        parts.box("plain", pad + at, (0.0009, 0.0026, 0.0052), turn, 0.9, tint=(0.55, 0.50, 0.44), number=0.15, **k)
    b = np.linspace(-1, 1, 15)
    bridge = np.stack([b * 0.0092, LENS[1] + 0.0008 + 0.0012 * (1 - b**2), 0.0022 + 0.0024 * (1 - np.abs(b) ** 2.6)], 1)
    parts.tube("metal", bridge + at, 0.0011, 8, tint=gold, number=0.22, turns=1.0)
