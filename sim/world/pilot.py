"""The pilot, standing with his transmitter: Peter Sharpe, for whom Feather was designed and who asked for his own likeness here. His head comes from
pilot_face.py (a face model fitted to his photos), hair and glasses from pilot_hair.py; his body from MakeHuman's base mesh, clothes and shoes (CC0), put into
his pose by the bones that come with them: a zipped hoodie with its hood down, made here from a shirt, over a T-shirt, chinos, sneakers, and two rings.

Writes out/pilot.bin, as sim/render/src/pilot.rs reads it. He faces north from the origin of his own axes: x to his right, y ahead, z up [m]."""
import io, json, zipfile

import numpy as np
from PIL import Image

from fetch import get
from layers import OUT, RAW, write
from shapes import finer, smooth

CORE = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
MORE = "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip"
TALL, SOLE = 1.78, 0.026  # Himself, and what is under his heels [m]


def core(name: str) -> str:
    path = RAW / name.split("/")[-1]
    if not path.exists():
        path.write_bytes(get(CORE + name))
    return path.read_text()


def more(name: str) -> bytes:
    path = RAW / "makehuman.zip"
    if not path.exists():
        path.write_bytes(get(MORE))
    return zipfile.ZipFile(path).read(name)


def shape(text: str):
    """An OBJ's places, places on its picture, and quads as (place, place on the picture) by group."""
    places, spots, faces, group = [], [], {}, ""
    for p in (line.split() for line in text.splitlines()):
        if p and p[0] == "v":
            places.append(p[1:4])
        elif p and p[0] == "vt":
            spots.append(p[1:3])
        elif p and p[0] == "g":
            group = p[1]
        elif p and p[0] == "f":
            f = [[int(k) - 1 for k in x.split("/")[:2]] for x in p[1:]]
            faces.setdefault(group, []).append(f if len(f) == 4 else [*f, f[2]])
    return np.array(places, float), np.array(spots, float), {g: np.array(f) for g, f in faces.items()}


def look_up(picture, uv):
    h, w = picture.shape[:2]
    return picture[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]


class Man:
    def __init__(self):
        self.places, self.uv, self.faces = shape(core("3dobjs/base.obj"))
        for part, name in ((0.5, "caucasian-male-young"), (0.5, "asian-male-young"), (0.6, "universal-male-young-averagemuscle-averageweight"), (0.4, "universal-male-young-averagemuscle-minweight")):
            for line in core(f"targets/macrodetails/{name}.target").splitlines():  # 30 years old, half Korean and half Scottish, slim
                if line and line[0] != "#":
                    k, *d = line.split()
                    self.places[int(k)] += part * np.array(d, float)
        tall = np.ptp(self.places[:13380, 1])
        self.scale = TALL / tall
        bones = json.loads(core("rigs/default.mhskel"))
        middle = lambda joint: self.places[bones["joints"][joint]].mean(0)
        self.parent = {b: v["parent"] for b, v in bones["bones"].items()}
        self.head = {b: self.turned(middle(v["head"])) for b, v in bones["bones"].items()}
        self.weights = json.loads(core("rigs/default_weights.mhw"))["weights"]
        self.turn = {}

    def turned(self, p):
        """To our axes, a sole's thickness over the ground; the base mesh has its neck a little before its middle."""
        p = np.atleast_2d(p)
        return np.squeeze(np.c_[-p[:, 0], p[:, 2] - 0.14, p[:, 1] - self.places[:13380, 1].min()] * self.scale + (0, 0, SOLE))

    def of(self, bone):
        """The turn of a bone, its own or the one that it hangs on."""
        while bone and bone not in self.turn:
            bone = self.parent[bone]
        return self.turn[bone] if bone else np.eye(3)

    def at(self, bone):
        up = self.parent[bone]
        return self.head[bone] if up is None else self.at(up) + self.of(up) @ (self.head[bone] - self.head[up])

    def aim(self, bone, end, way):
        """Turns a bone so that the way from its head to that of `end` becomes `way`."""
        up = self.of(self.parent[bone])
        a, b = up @ (self.head[end] - self.head[bone]), np.asarray(way, float)
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        c = np.cross(a, b)
        k = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
        self.turn[bone] = (np.eye(3) + k + k @ k / (1 + a @ b)) @ up

    def spin(self, bone, axis, angle):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        self.turn[bone] = (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k) @ self.of(bone if bone in self.turn else self.parent[bone])

    def posed(self):
        """All places of the base mesh, in our axes, bent by the bones."""
        p = self.turned(self.places)
        out, sum_ = np.zeros_like(p), np.zeros((len(p), 1))
        for bone, w in self.weights.items():
            w = np.array(w)
            i = w[:, 0].astype(int)
            np.add.at(out, i, w[:, 1:] * (self.at(bone) + (p[i] - self.head[bone]) @ self.of(bone).T)), np.add.at(sum_, i, w[:, 1:])
        return np.where(sum_ > 0, out / np.maximum(sum_, 1e-9), p)

    def wear(self, name, body):
        """A garment's places on the posed body, its own shape, and which places of the body it hides."""
        lines, scale, rows, hidden, part = more(name + ".mhclo").decode().splitlines(), np.ones(3), [], [], ""
        for p in (line.split() for line in lines):
            if not p or p[0].startswith("#"):
                continue
            if p[0] in ("x_scale", "y_scale", "z_scale"):
                k = "xyz".index(p[0][0])
                scale[k] = abs(self.places[int(p[1])] - self.places[int(p[2])])[k] / float(p[3])
            elif p[0] in ("verts", "delete_verts"):
                part = p[0]
            elif part == "verts" and p[0].lstrip("-").isdigit():
                rows.append([float(x) for x in p] if len(p) >= 9 else [float(p[0]), 0, 0, 1, 0, 0, 0, 0, 0])
            elif part == "delete_verts":
                k = 0
                while k < len(p):
                    if k + 2 < len(p) and p[k + 1] == "-":
                        hidden += range(int(p[k]), int(p[k + 2]) + 1)
                        k += 3
                    else:
                        hidden.append(int(p[k]))
                        k += 1
        r = np.array(rows)
        i, w, d = r[:, :3].astype(int), r[:, 3:6, None], r[:, 6:9] * scale
        # What stands off the skin turns with the body there: its own frame, at rest and posed
        rest = self.turned(self.places)
        def frame(p):
            a, b = p[i[:, 1]] - p[i[:, 0]], p[i[:, 2]] - p[i[:, 0]]
            n = np.cross(a, b)
            x = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
            z = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            return np.stack([x, np.cross(z, x), z], 2)
        off = np.c_[-d[:, 0], d[:, 2], d[:, 1]] * self.scale
        moved = np.where((r[:, 4:6] == 0).all(1)[:, None], off, np.einsum("nij,nkj,nk->ni", frame(body), frame(rest), off))
        return (body[i] * w).sum(1) + moved, *shape(more(name + ".obj").decode())[1:], np.array(hidden, int)




##### His pose, and what he wears

def rotation(x, angle):
    """About an axis."""
    a = np.asarray(x, float) / np.linalg.norm(x)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


HOLD, TILT = np.array([0.0, 0.335, 1.105]), 0.55  # The transmitter's middle, and how far its far edge is up [rad]


def on_transmitter(u, v, w):
    """From its own axes: to the right, away from him, out of its face."""
    return HOLD + rotation((1, 0, 0), TILT) @ np.array([u, v, w])


def pose(man):
    """His hands hold the transmitter at the height of his belt, thumbs on the sticks, the elbows let down; the feet apart, one a little ahead, toes out."""
    for side, s in (("L", -1), ("R", 1)):
        man.spin(f"clavicle.{side}", (0, 1, 0), s * 0.06)
        shoulder, elbow, wrist = (f"{b}.{side}" for b in ("upperarm01", "lowerarm01", "wrist"))
        a, target = man.at(shoulder), HOLD + (s * 0.128, -0.105, -0.01)
        l1, l2 = np.linalg.norm(man.head[elbow] - man.head[shoulder]), np.linalg.norm(man.head[wrist] - man.head[elbow])
        d = target - a
        far = np.linalg.norm(d)
        x = (far**2 + l1**2 - l2**2) / (2 * far)
        out = np.array([s * 0.45, -0.55, -1.0])
        out -= d * (out @ d) / far**2
        joint = a + d / far * x + out / np.linalg.norm(out) * np.sqrt(max(l1**2 - x**2, 0))
        man.aim(shoulder, elbow, joint - a)
        man.aim(elbow, wrist, target - joint)

        # The hand by its own axes: fingers, and the way from the last to the first of them
        def axes(f, a):
            f = f / np.linalg.norm(f)
            a = a - f * (a @ f)
            a = a / np.linalg.norm(a)
            return np.stack([f, a, np.cross(f, a)], 1)

        knuckle = lambda k: man.head[f"finger{k}-1.{side}"]
        rest = axes(knuckle(3) - man.head[wrist], knuckle(2) - knuckle(5))
        fingers, across = np.array([-s * 0.22, 0.95, 0.12]), np.array([s * 0.25, 0.0, 1.0])
        hand = axes(fingers, across) @ rest.T
        man.turn[wrist] = hand
        u, _, v = np.linalg.svd(man.turn[elbow] + hand)
        man.turn[f"lowerarm02.{side}"] = u @ v
        palm = np.array([-s, 0.0, 0.25])
        for k in (2, 3, 4, 5):
            for part, angle in ((1, 0.62), (2, 0.85), (3, 0.5)):
                man.spin(f"finger{k}-{part}.{side}", np.cross(fingers, palm), angle)
        man.aim(f"finger1-2.{side}", f"finger1-3.{side}", on_transmitter(s * 0.062, 0.0, 0.055) - man.at(f"finger1-2.{side}"))
        man.aim(f"finger1-3.{side}", f"finger1-2.{side}", man.at(f"finger1-3.{side}") - on_transmitter(s * 0.05, 0.022, 0.05))
        man.aim(f"upperleg01.{side}", f"lowerleg01.{side}", (s * 0.045, 0.03 + 0.03 * s, -0.98))
        man.aim(f"lowerleg01.{side}", f"foot.{side}", (s * 0.03, -0.03 + 0.03 * s, -0.98))
        man.turn[f"foot.{side}"] = np.eye(3)
        man.spin(f"foot.{side}", (0, 0, 1), -s * 0.17)


##### Cutting and sewing

def triangles(quads):
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def welded(quads, p, uv):
    """A vertex for each pair of a place and a place on the picture: places, both their numbers, and quads."""
    used, index = np.unique(quads.reshape(-1, 2), axis=0, return_inverse=True)
    return p[used[:, 0]], used[:, 0], uv[used[:, 1]], index.reshape(-1, 4)


def cut(tri, value, *fields):
    """What of triangles lies where a value at their corners is over 0, cut straight through those on the line; the fields are met halfway."""
    v = np.where(np.abs(value) < 2e-4, 2e-4, value)  # No slivers: where the line all but meets a corner, that is inside
    fields, out, new, made = [list(f) for f in fields], [], {}, len(v)

    def between(a, b):
        nonlocal made
        k = (min(a, b), max(a, b))
        if k not in new:
            t = v[a] / (v[a] - v[b])
            for f in fields:
                f.append(f[a] * (1 - t) + f[b] * t)
            new[k] = made
            made += 1
        return new[k]

    inside = v[tri] > 0
    out.append(tri[inside.all(1)])
    for t, s in zip(tri[inside.any(1) & ~inside.all(1)], inside[inside.any(1) & ~inside.all(1)]):
        k = int(np.argmax(s)) if s.sum() == 1 else int(np.argmin(s))  # The corner that is alone
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        ab, ac = between(a, b), between(a, c)
        out.append(np.array([[a, ab, ac]] if s.sum() == 1 else [[ab, b, c], [ab, c, ac]]))
    tri = np.concatenate(out)
    used, index = np.unique(tri, return_inverse=True)
    return index.reshape(-1, 3), *(np.array(f)[used] for f in fields)


def rim(tri, p):
    """The longest edge that only one triangle has, as a line of vertices in their order."""
    same = np.unique(np.round(p * 2e4).astype(int), axis=0, return_inverse=True)[1].ravel()
    first = {}
    for i, s in enumerate(same):
        first.setdefault(s, i)
    e = same[tri][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    keys = {(a, b) for a, b in e}
    follow = {a: b for a, b in e if (b, a) not in keys}
    lines = []
    while follow:
        a = next(iter(follow))
        line = [a]
        while line[-1] in follow:
            line.append(follow.pop(line[-1]))
        lines.append([first[s] for s in line])
    return lines


class Front:
    """Where a garment is along one direction, over the plane across it: to lay something on it."""

    def __init__(self, p, tri, way, step=0.002):
        self.way = way / np.linalg.norm(way)
        self.x = np.cross(self.way, (0, 0, 1.0))
        self.x /= np.linalg.norm(self.x)
        self.z = np.cross(self.x, self.way)
        q = np.c_[p @ self.x, p @ self.z]
        self.low, self.step = q.min(0) - 0.01, step
        n = ((np.ptp(q, axis=0) + 0.02) / step).astype(int) + 1
        self.depth = _raster((q - self.low) / step, p @ self.way, tri, n[0], n[1])

    def on(self, p, over=0.0):
        """Places moved along the way to lie `over` the garment, where there is some."""
        q = (np.c_[p @ self.x, p @ self.z] - self.low) / self.step - 0.5
        import scipy.ndimage as nd

        d = nd.map_coordinates(nd.gaussian_filter(np.where(self.depth > -1e8, self.depth, 0), 1) / np.maximum(nd.gaussian_filter((self.depth > -1e8).astype(float), 1), 1e-3), q.T, order=1, mode="nearest")
        return p + np.outer(d + over - p @ self.way, self.way)


def _raster(q, d, tri, w, h):
    import numba

    global _fill
    if "_fill" not in globals():
        @numba.njit(cache=True)
        def _fill(q, d, tri, w, h):
            z = np.full((w, h), -1e9)
            for t in tri:
                a, b, c = q[t[0]], q[t[1]], q[t[2]]
                area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if abs(area) < 1e-9:
                    continue
                for i in range(max(int(min(a[0], b[0], c[0]) - 0.5), 0), min(int(max(a[0], b[0], c[0]) + 1), w)):
                    for j in range(max(int(min(a[1], b[1], c[1]) - 0.5), 0), min(int(max(a[1], b[1], c[1]) + 1), h)):
                        x, y = i + 0.5, j + 0.5
                        u = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / area
                        v = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / area
                        if u >= -1e-3 and v >= -1e-3 and 1 - u - v >= -1e-3:
                            z[i, j] = max(z[i, j], u * d[t[0]] + v * d[t[1]] + (1 - u - v) * d[t[2]])
            return z
    return _fill(q, d, np.asarray(tri), w, h)


##### What the file has

KINDS = dict(hoodie=0, chino=1, cotton=2, plain=3, metal=4, hand=5, skin=6, eye=7, hair=8, lash=9, lens=10)  # As in shaders/pilot.wgsl


class Parts:
    """Vertices with all that the shader wants of them, and triangles by kind."""

    FIELDS = dict(place=3, normal=3, uv=2, tint=3, number=1, turns=1, moved=3, own=1)

    def __init__(self):
        self.all, self.triangles, self.count = [], [], 0

    def add(self, kind, place, tri, normal=None, uv=0.0, tint=(1, 1, 1), number=0.5, turns=0.0, moved=0.0, own=0.0):
        """`number`: one of the kind's own, mostly its roughness; `turns`: how far it goes with the head; `moved`: by a blink, or a strand's direction [m]; `own`: another one."""
        place, tri = np.asarray(place, float), np.asarray(tri, int).reshape(-1, 3)
        n = len(place)
        normal = smooth_triangles(place, tri) if normal is None else normal
        given = dict(place=place, normal=normal, uv=uv, tint=tint, number=number, turns=turns, moved=moved, own=own)
        self.all.append({k: np.broadcast_to(np.reshape(v, (n, -1)) if np.ndim(v) and len(np.atleast_1d(v)) == n and n > 4 else np.asarray(v, float), (n, w)).astype(float) for (k, v), w in zip(given.items(), self.FIELDS.values())} | dict(kind=np.full((n, 1), KINDS[kind])))
        self.triangles.append(tri + self.count)
        self.count += n

    def strip(self, kind, middle, normal, width, tint, **k):
        """A flat band along a line on a surface."""
        middle, normal = np.asarray(middle, float), np.asarray(normal, float)
        way = np.gradient(middle, axis=0)
        across = np.cross(way, normal)
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        half = (np.broadcast_to(width, len(middle)) / 2)[:, None]
        rows = np.stack([middle - across * half, middle - across * half * 0.8 + normal * 0.0012, middle + across * half * 0.8 + normal * 0.0012, middle + across * half], 1)
        self.sheet(kind, rows, tint=tint, **k)

    def sheet(self, kind, rows, closed=False, uv=None, flip=False, **k):
        """A grid of places, (rows, columns, 3)."""
        a, b = rows.shape[:2]
        i = np.arange(a * b).reshape(a, b)
        j = np.roll(i, -1, 1) if closed else i[:, 1:]
        i, j = (i, j) if closed else (i[:, :-1], j)
        q = np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)
        tri = triangles(q if not flip else q[:, ::-1])
        u = np.stack(np.meshgrid(np.linspace(0, 1, a), np.linspace(0, 1, b), indexing="ij"), -1).reshape(-1, 2) if uv is None else uv
        self.add(kind, rows.reshape(-1, 3), tri, uv=u, **k)

    def tube(self, kind, line, radius, sides=8, caps=True, **k):
        line, radius = np.asarray(line, float), np.broadcast_to(np.asarray(radius, float), len(line))
        way = np.gradient(line, axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        x = np.cross((0, 0, 1.0) if abs(way[0][2]) < 0.9 else (1.0, 0, 0), way[0])
        rows = []
        for p, d, r in zip(line, way, radius):
            x = x - d * (x @ d)
            x /= np.linalg.norm(x)
            a = np.arange(sides) / sides * 2 * np.pi
            rows.append(p + r * (np.outer(np.cos(a), x) + np.outer(np.sin(a), np.cross(d, x))))
        rows = np.array(rows)
        if caps:
            rows = np.concatenate([np.repeat(line[:1, None], sides, 1), rows, np.repeat(line[-1:, None], sides, 1)])
        self.sheet(kind, rows, closed=True, **k)

    def box(self, kind, center, half, turn, round_=0.15, **k):
        """A box with its edges rounded off."""
        u = np.array([-1, -1 + round_, 1 - round_, 1.0])
        for axis in range(3):
            for s in (-1, 1):
                a, b = np.meshgrid(u, u, indexing="ij")
                q = np.zeros((4, 4, 3))
                q[..., axis], q[..., (axis + 1) % 3], q[..., (axis + 2) % 3] = s, a, b
                inner = np.clip(q, -1 + round_, 1 - round_)
                least = min(half) / np.array(half)  # As round one way as the other
                inner = np.clip(q, -1 + round_ * least, 1 - round_ * least)
                d = (q - inner) / (round_ * least)
                d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
                p = (inner + d * round_ * least) * half
                self.add(kind, (p @ np.asarray(turn).T + center).reshape(-1, 3), triangles(np.array([[i * 4 + j, i * 4 + j + 4, i * 4 + j + 5, i * 4 + j + 1][:: int(s)] for i in range(3) for j in range(3)])), normal=(d @ np.asarray(turn).T).reshape(-1, 3), **k)

    def joined(self):
        return {k: np.concatenate([a[k] for a in self.all]) for k in [*self.FIELDS, "kind"]}, np.concatenate(self.triangles)


def smooth_triangles(p, tri):
    """Normals by angles' mean, the same for all vertices at one place."""
    same = np.unique(np.round(p * 2e4).astype(int), axis=0, return_inverse=True)[1].ravel()
    k = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    n = np.zeros((same.max() + 1, 3))
    for i in range(3):
        np.add.at(n, same[tri[:, i]], k)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15))[same]


##### His clothes

ORANGE, GRAY, WHITE, TAN = np.array([0.66, 0.066, 0.011]), np.array([0.026, 0.027, 0.030]), np.array([0.74, 0.74, 0.73]), np.array([0.44, 0.27, 0.145])
ZIP = 1.375  # Up to where the hoodie is closed [m]


def islands(faces, uv):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    q = faces[..., 1]
    e = np.r_[q[:, :2], q[:, 1:3], q[:, 2:]]
    c = connected_components(coo_matrix((np.ones(len(e)), e.T), (len(uv),) * 2), directed=False)[1][q[:, 0]]
    return [faces[c == k] for k in np.unique(c)]


def worn_as(p, tri, v, uv, pieces):
    """A picture's places for triangles that have none, from the pieces of another garment that lies there: new vertices, their triangles and places on the picture."""
    from scipy.spatial import cKDTree

    fields = []
    for f in pieces:
        t = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        fields.append((v[t[..., 0]], uv[t[..., 1]], cKDTree(v[t[..., 0]].mean(1))))
    middle = p[tri].mean(1)
    which = np.argmin([tree.query(middle)[0] for *_, tree in fields], axis=0)
    places, spots, out, count = [], [], [], 0
    for k, (corner, spot, tree) in enumerate(fields):
        t = tri[which == k]
        if not len(t):
            continue
        used, index = np.unique(t, return_inverse=True)
        near = tree.query(p[used], k=6)[1]
        best = None
        for j in range(6):
            a, b, c = (corner[near[:, j], i] for i in range(3))
            e1, e2, d = b - a, c - a, p[used] - a
            d11, d12, d22, h1, h2 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (d * e1).sum(1), (d * e2).sum(1)
            det = d11 * d22 - d12**2
            s, r = (d22 * h1 - d12 * h2) / det, (d11 * h2 - d12 * h1) / det
            w = np.stack([1 - s - r, s, r], 1)
            out_ = np.maximum(-w, 0).sum(1)
            w = np.clip(w, -0.6, 1.6)
            w /= w.sum(1, keepdims=True)
            u = (spot[near[:, j]] * w[..., None]).sum(1)
            best = (out_, u) if best is None else (np.minimum(best[0], out_), np.where((out_ < best[0] - 1e-6)[:, None], u, best[1]))
        places.append(p[used]), spots.append(best[1]), out.append(index.reshape(-1, 3) + count)
        count += len(used)
    places, out = np.concatenate(places), np.concatenate(out)
    return places, out, np.concatenate(spots)


def along_rim(line, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, line[:, k]) for k in range(3)], 1)


def eased(line, times=3):
    for _ in range(times):
        line = np.r_[line[:1], 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:], line[-1:]]
    return line


def draped(p, quads, rest, body, skin, still, steps=320):
    """Cloth that hangs on his body: places that quads join, pulled to the lengths it is cut to (`rest`: by how much more than it has here) by weight and by what is under it
    (position based dynamics; Mueller and others, 2007). `still`: what is sewn or gathered (0 to 1)."""
    import numba
    from scipy.spatial import cKDTree

    edges = np.unique(np.sort(np.concatenate([quads[:, k] for k in ([0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3])]), axis=1), axis=0)
    # Across two quads it resists being bent
    beside = {}
    for a, b in np.sort(np.concatenate([quads[:, k] for k in ([0, 1], [1, 2], [2, 3], [3, 0])]), axis=1).tolist():
        beside.setdefault(a, set()).add(b), beside.setdefault(b, set()).add(a)
    joined = {tuple(e) for e in edges.tolist()}
    far = []
    for v, ns in beside.items():
        ns = sorted(ns)
        for i, a in enumerate(ns):
            for b in ns[i + 1 :]:
                if (a, b) not in joined and np.dot(p[a] - p[v], p[b] - p[v]) < -0.7 * np.linalg.norm(p[a] - p[v]) * np.linalg.norm(p[b] - p[v]):
                    far.append((a, b))
    all_ = np.r_[edges, np.array(far)]
    long = np.linalg.norm(p[all_[:, 0]] - p[all_[:, 1]], axis=1) * (1 + 0.5 * (rest[all_[:, 0]] + rest[all_[:, 1]]))
    stiff = np.r_[np.full(len(edges), 0.9), np.full(len(far), 0.10)]
    order = np.random.default_rng(3).permutation(len(all_))
    all_, long, stiff = all_[order], long[order], stiff[order]
    free = 1 - still

    @numba.njit(cache=True)
    def pull(x, edges, long, stiff, free):
        for e in range(len(edges)):
            a, b = edges[e]
            w = free[a] + free[b]
            if w < 1e-6:
                continue
            d0, d1, d2 = x[b, 0] - x[a, 0], x[b, 1] - x[a, 1], x[b, 2] - x[a, 2]
            l = (d0 * d0 + d1 * d1 + d2 * d2) ** 0.5
            k = stiff[e] * (l - long[e]) / max(l, 1e-9) / w
            x[a, 0] += free[a] * k * d0; x[a, 1] += free[a] * k * d1; x[a, 2] += free[a] * k * d2
            x[b, 0] -= free[b] * k * d0; x[b, 1] -= free[b] * k * d1; x[b, 2] -= free[b] * k * d2

    tree, x = cKDTree(body), p + np.random.default_rng(4).normal(0, 0.0012, p.shape) * free[:, None]
    was = p.copy()
    for step_ in range(steps):
        v = (x - was) * 0.90
        was = x.copy()
        x = x + v + np.array([0, 0, -9.81]) * (1 / 120) ** 2 * 0.35 * free[:, None]
        for _ in range(6):
            pull(x, all_, long, stiff, free)
        if step_ % 2 == 0 or step_ > steps - 5:
            near, i = tree.query(x, k=4)
            w = 1 / (near + 1e-4) ** 2
            w /= w.sum(1, keepdims=True)
            m, at = (skin[i] * w[..., None]).sum(1), (body[i] * w[..., None]).sum(1)
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
            inside = 0.0045 - ((x - at) * m).sum(1)
            x = x + m * (np.clip(inside, 0, 0.02) * free)[:, None]
            off = x - p  # Nowhere farther than cloth of this cut can go
            size = np.linalg.norm(off, axis=1, keepdims=True)
            x = p + off * np.minimum(1, 0.030 / np.maximum(size, 1e-9))
    a, b = np.array(edges).T  # The finest creases, of one edge, are the method's and not the cloth's
    for _ in range(3):
        sums, count = np.zeros_like(x), np.zeros(len(x))
        np.add.at(sums, a, x[b]), np.add.at(sums, b, x[a]), np.add.at(count, a, 1), np.add.at(count, b, 1)
        x = x + 0.45 * free[:, None] * (sums / count[:, None] - x)
    print("cloth:", len(p), "places", f"{np.linalg.norm(x - p, axis=1).mean() * 1000:.1f} mm moved, edges {1000 * np.median(long):.1f} mm")
    return x


def hoodie(parts, man, body):
    shirt, spots, faces, _ = man.wear("clothes/male_casualsuit03/male_casualsuit03", body)
    pieces = [f for f in islands(np.concatenate(list(faces.values())), spots) if len(f) > 100 and not (shirt[f[..., 0], 2].min() < 0.5)]
    p, uv, faces, _ = man.wear("clothes/male_casualsuit02/male_casualsuit02", body)
    faces = np.concatenate(list(faces.values()))
    top = [f for f in islands(faces, uv) if p[f[..., 0], 2].max() > 1.2]
    trunk = np.repeat([np.ptp(p[f[..., 0], 2]) > 0.5 for f in top], [len(f) for f in top])  # Not the sleeves
    q, _, quads = finer(p, uv, np.concatenate(top), 2)
    trunk = np.unique(quads[np.repeat(trunk, 16)][..., 0])
    used, index = np.unique(quads[..., 0], return_inverse=True)
    trunk = np.isin(used, trunk).astype(float)
    q, quads = q[used], index.reshape(-1, 4)
    n = smooth(q, quads)
    q = q + n * (0.0035 + 0.010 * np.exp(-(((q[:, 2:] - 1.02) / 0.07) ** 2)) * (np.abs(q[:, :1]) < 0.24))  # Loose, and bunched over its hem
    # It hangs in folds, most where there is too much of it: about the elbows, over the hem, under the arms
    fat = np.full(len(q), 0.045) + 0.05 * np.exp(-(((q[:, 2] - 1.06) / 0.06) ** 2)) * trunk
    still = np.maximum(eased_step(q[:, 2], 1.34, 1.50), eased_step(-q[:, 2], -1.02, -0.99) * trunk)
    still = np.maximum(still, trunk * (q[:, 1] > 0.02) * eased_step(-np.abs(q[:, 0]), -0.055, -0.018))  # And its zipper keeps it straight
    for side in "LR":
        elbow, wrist, shoulder = (man.at(f"{b}.{side}") for b in ("lowerarm01", "wrist", "upperarm01"))
        fat += (1 - trunk) * 0.07 * np.exp(-((np.linalg.norm(q - elbow, axis=1) / 0.075) ** 2)) + 0.03 * np.exp(-((np.linalg.norm(q - shoulder + (0, 0, 0.07), axis=1) / 0.08) ** 2))
        way = (elbow - wrist) / np.linalg.norm(elbow - wrist)
        d = (q - wrist) @ way
        beside = np.linalg.norm(q - wrist - np.outer(d, way), axis=1) < 0.09
        fat += 0.06 * beside * np.exp(-(((d - 0.085) / 0.03) ** 2))  # Pushed up a little over the cuffs
        still = np.maximum(still, beside * (d < 0.2) * eased_step(-d, -0.075, -0.06))
    flesh = man.faces["body"][..., 0]
    q = draped(q, quads, fat, body[: flesh.max() + 1], smooth(body, flesh)[: flesh.max() + 1], still)
    tri = triangles(quads)
    # To be drawn it needs not as many places as its folds needed to form; but it is lit as if it had them
    import fast_simplification
    from scipy.spatial import cKDTree

    fine, facing = cKDTree(q), smooth(q, quads)
    q, tri = fast_simplification.simplify(q.astype(np.float32), tri.astype(np.int32), 0.55)
    q, trunk = q.astype(float), trunk[fine.query(q)[1]]
    # The sleeves end with the wrists, in cuffs; the body in a hem
    neck = man.at("neck01")
    reach = np.full(len(q), 1.0)
    for side in "LR":
        wrist, elbow = man.at(f"wrist.{side}"), man.at(f"lowerarm01.{side}")
        way = (elbow - wrist) / np.linalg.norm(elbow - wrist)
        d = (q - wrist) @ way
        near = (np.linalg.norm(q - wrist - np.outer(d, way), axis=1) < 0.09) & (d < 0.2)
        reach = np.where(near, d, reach)
        sleeve = near & (d < 0.10)
        axis = wrist + np.outer(d, way)
        q = np.where(sleeve[:, None], axis + (q - axis) * (1 - 0.16 * np.clip((0.085 - d) / 0.03, 0, 1))[:, None], q)
    hem = np.where(reach < 0.5, 1.0, q[:, 2] - 0.985)
    q[:, :2] *= 1 - 0.035 * np.clip(-hem / 0.02, 0, 1)[:, None]
    # Open at the top: a wedge down to where the zipper's slider is, and round the neck
    wide = 0.004 + 0.062 * np.clip((q[:, 2] - ZIP) / 0.12, 0, 1) ** 0.8
    wedge = np.where((q[:, 1] > neck[1]) & (q[:, 2] > ZIP - 0.03), np.abs(q[:, 0]) - wide, 0.1)
    ring = np.hypot(q[:, 0] / 0.082, (q[:, 1] - neck[1] - 0.012) / 0.088) - 1
    ring = np.where(q[:, 2] > 1.42, ring * 0.085, 0.1)
    opening = np.minimum(wedge, ring)
    tri, q, reach, hem, trunk = cut(tri, opening, q, reach, hem, trunk)
    border = np.minimum(reach - 0.052, hem)
    for value, tint, rough in ((border, ORANGE, 0.62), (-border, GRAY, 0.8)):
        t, place = cut(tri, value, q)
        place, t, spot = worn_as(place, t, shirt, spots, pieces)
        d, i = fine.query(place, k=4)
        up = (facing[i] / (d + 0.002)[..., None] ** 2).sum(1)
        parts.add("hoodie", place, t, normal=up / np.linalg.norm(up, axis=1, keepdims=True), uv=spot, tint=tint, number=rough, own=float(tint is GRAY))
    lines = rim(tri, q)
    line = max((l for l in lines if q[l, 2].min() > 1.3), key=len)
    line = q[line]
    start = int(np.argmin(line[:, 2] + 0.2 * np.abs(line[:, 0])))
    line = np.roll(line, -start, 0)
    line = np.r_[line, line[:1]]
    if line[len(line) // 4, 0] > 0:
        line = line[::-1]  # From the zipper up his left side, round the nape, and down the right
    line = eased(along_rim(line, 97), 2)
    zipper_and_hood(parts, q, tri, line, tri[(trunk[tri] > 0.99).all(1)])


def zipper_and_hood(parts, q, tri, line, trunk):
    front, back = (Front(q, trunk, np.array([0, s, 0])) for s in (1.0, -1.0))
    z = np.linspace(0.945, ZIP + 0.006, 60)
    flat = lambda x, z, over: front.on(np.c_[np.full(len(z), x), np.zeros(len(z)), z], over)
    toward = np.tile([0, 1.0, 0.1], (60, 1))
    parts.strip("plain", flat(0.0, z, 0.0025), toward, 0.024, GRAY, number=0.8)
    parts.strip("metal", flat(0.0, z, 0.0042), toward, 0.0052, (0.10, 0.10, 0.105), number=0.35, own=0.5)
    pull = flat(0.0, np.array([ZIP - 0.030, ZIP - 0.015, ZIP + 0.004]), 0.009)
    parts.tube("metal", pull, [0.0022, 0.0035, 0.004], 8, tint=(0.18, 0.18, 0.19), number=0.3)
    for s in (-1, 1):  # Pockets with zippers of their own
        a, b = np.array([s * 0.112, 0, 1.125]), np.array([s * 0.158, 0, 1.005])
        t = np.linspace(0, 1, 16)[:, None]
        l = front.on(a * (1 - t) + b * t, 0.0015)
        n = np.tile([s * 0.5, 0.85, 0.0], (16, 1))
        parts.strip("plain", l, n, 0.013, GRAY, number=0.8)
        parts.strip("metal", l + n * 0.0013, n, 0.004, (0.10, 0.10, 0.105), number=0.35, own=0.5)
    # The hood. Along the neckline its cut across: up from the seam, over its rim, and down outside; before the throat a low standing edge, on the back a pouch
    n = len(line)
    t = np.linspace(0, 1, n)
    from scipy.interpolate import PchipInterpolator

    low = np.array([(0.001, -0.010), (0.000, 0.008), (-0.001, 0.020), (0.0015, 0.028), (0.006, 0.0285), (0.0095, 0.021), (0.0100, 0.010), (0.0095, 0.0), (0.0085, -0.008), (0.006, -0.011), (0.003, -0.011)])
    high = np.array([(0.004, -0.030), (-0.002, 0.008), (-0.003, 0.026), (0.006, 0.036), (0.022, 0.032), (0.042, 0.016), (0.056, -0.014), (0.058, -0.070), (0.050, -0.135), (0.034, -0.172), (0.012, -0.160)])
    k = np.linspace(0, 1, len(low))
    fine = np.linspace(0, 1, 34)
    low, high = PchipInterpolator(k, low)(fine), PchipInterpolator(k, high)(fine)
    # Its seam lies highest at the nape, and dips over the shoulders
    round_ = np.clip((np.minimum(t, 1 - t) - 0.17) / 0.12, 0, 1)
    seam, line = line, line.copy()
    line[:, 2] += round_ * (1.532 + 0.010 * np.cos(2 * np.pi * (t - 0.5) * 1.6) - line[:, 2])
    parts.sheet("hoodie", np.stack([seam + (0, 0, -0.006), seam * 0.5 + line * 0.5, line], 1), uv=np.tile([0.97, 0.98], (3 * n, 1)), tint=ORANGE, number=0.55)
    middle = np.array([0, line[n // 2, 1] * 0.5 + line[:, 1].max() * 0.5 - 0.02, 0])
    out = line - middle
    out[:, 2] = 0
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    share = np.clip((np.minimum(t, 1 - t) - 0.13) / 0.27, 0, 1)
    share = share * share * (3 - 2 * share)
    begins = np.clip(np.minimum(t, 1 - t) / 0.05, 0, 1) ** 0.6
    rows = []
    for i in range(n):
        c = low * (1 - share[i]) * [1, begins[i]] + high * share[i]
        sag = np.sin(np.pi * np.clip((fine - 0.42) / 0.55, 0, 1))
        fold = share[i] * sag * (0.0035 * np.sin(31 * t[i] + 1.1 + 2 * fine) + 0.0045 * np.sin(26 * fine + 9 * (t[i] - 0.5) ** 2 * 8) * np.exp(-(((t[i] - 0.5) / 0.16) ** 2)) + 0.002 * np.sin(67 * t[i] - 9 * fine))
        p = line[i] + np.outer(c[:, 0] + fold, out[i]) + np.outer(c[:, 1], (0, 0, 1.0))
        hang = np.clip(-c[:, 1] / 0.18, 0, 1) * share[i]
        p[:, 0] *= 1 - 0.42 * hang  # Its tip runs together
        p[:, 1] = p[:, 1] * (1 - 0.6 * hang) + (line[n // 2, 1] - 0.9 * (c[:, 0] + fold)) * 0.6 * hang
        rows.append(p)
    rows = np.array(rows)
    for _ in range(2):
        rows[1:-1] = 0.25 * rows[:-2] + 0.5 * rows[1:-1] + 0.25 * rows[2:]
    # Nowhere into the back or the shoulders
    flat_ = rows.reshape(-1, 3)
    near = 0.006 - 0.022 * np.clip((np.tile(fine, n) - 0.86) / 0.10, 0, 1)  # Its lower edge tucked in
    on_back = back.on(flat_, 0.0) + np.outer(near, (0, -1.0, 0))
    down = (np.tile(fine, n) > 0.40) & (flat_[:, 1] < line[n // 2, 1] + 0.03)
    flat_[:, 1] = np.where(down, np.where(np.tile(fine, n) > 0.86, on_back[:, 1], np.minimum(flat_[:, 1], on_back[:, 1])), flat_[:, 1])
    above = Front(q, tri, np.array([1e-4, 0, 1.0]))
    lying = above.on(flat_, 0.002)
    side = (np.tile(fine, n) > 0.4) & ~down
    flat_[:, 2] = np.where(side, np.maximum(flat_[:, 2], np.minimum(lying[:, 2], flat_[:, 2] + 0.02)), flat_[:, 2])
    rows = flat_.reshape(rows.shape)
    band = (fine > 0.24) & (fine < 0.44)
    first, last = np.where(band)[0][[0, -1]]
    for a, b, tint, rough in ((0, first, ORANGE * 0.92, 0.6), (first, last, GRAY, 0.8), (last, len(fine) - 1, ORANGE, 0.62)):
        part = rows[:, a : b + 1]
        u = np.stack(np.meshgrid(t, fine[a : b + 1], indexing="ij"), -1).reshape(-1, 2) * [0.38, 0.10] + [0.57, 0.845]  # A sleeve's folds
        parts.sheet("hoodie", part, uv=u, tint=tint, number=rough, own=float(tint is GRAY))
    # Its cord's two ends
    for s, i in ((-1, 9), (1, n - 10)):
        a = rows[i, 12] + out[i] * 0.002
        z = np.linspace(0, 1, 14)
        x = a[0] + s * 0.004 * np.sin(3 * z)
        l = front.on(np.c_[x, np.zeros(14), a[2] - 0.022 - (0.139 if s > 0 else 0.119) * z], 0.0042)
        parts.tube("plain", l, 0.0023, 7, tint=GRAY * 1.3, number=0.85)
        parts.tube("metal", l[-3:] + (0, 0, -0.004), 0.0029, 7, tint=(0.12, 0.12, 0.125), number=0.35)


def under_it(parts, man, body, neck):
    """The T-shirt, where the hoodie leaves it to be seen, its collar knitted."""
    p, uv, faces, _ = man.wear("clothes/male_casualsuit06/male_casualsuit06", body)
    faces = np.concatenate(list(faces.values()))
    q, _, quads = finer(p, uv, faces[(p[faces[..., 0], 2] > 1.25).all(1) & (np.abs(p[faces[..., 0], 0]) < 0.17).all(1)])
    used, index = np.unique(quads[..., 0], return_inverse=True)
    q, quads = q[used], index.reshape(-1, 4)
    n = smooth(q, quads)
    whole = triangles(quads)
    line = q[max((l for l in rim(whole, q) if q[l, 2].min() > 1.42 and np.abs(q[l, 0]).max() < 0.13), key=len)]  # About the neck
    from scipy.spatial import cKDTree

    near = np.clip(1 - cKDTree(along_rim(np.r_[line, line[:1]], 200)).query(q)[0] / 0.030, 0, 1)[:, None]
    q = q - n * np.maximum(0.0045 * np.clip((1.50 - q[:, 2:]) / 0.03, 0, 1), 0.0060 * np.minimum(1, 2 * near))  # Under the hoodie, and under its collar
    q[:, 1] -= 0.009 * np.clip((1.47 - q[:, 2]) / 0.05, 0, 1) * (q[:, 1] > 0)
    seen = np.where(q[:, 2] < 1.49, 0.006 + 0.062 * np.clip((q[:, 2] - ZIP) / 0.12, 0, 1) ** 0.8 - np.abs(q[:, 0]), 0.1)  # In the hoodie's opening
    collar = 1 - np.hypot(q[:, 0] / 0.080, (q[:, 1] - 0.010) / 0.090)
    seen = np.where(q[:, 2] > 1.47, np.maximum(0.08 * collar, np.where(q[:, 2] < 1.49, seen, -1)), seen)
    seen = np.where((q[:, 1] < 0.03) & (q[:, 2] < 1.50) | (q[:, 1] < -0.03), -0.01, seen)
    tri, q = cut(whole, np.minimum(q[:, 2] - (ZIP - 0.02), np.minimum(0.105 - np.abs(q[:, 0]), seen)), q)
    parts.add("cotton", q, tri, uv=np.c_[q[:, 0] * 2 + 0.5, (q[:, 2] - 1.2) * 2], tint=WHITE, number=0.85)
    line = eased(along_rim(np.r_[line, line[:1]], 65), 4)[:-1]
    middle = line.mean(0)
    out = line - middle
    out[:, 2] = 0
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    # Close about the neck
    turn, far = np.arctan2(out[:, 1], out[:, 0]), np.linalg.norm((line - middle)[:, :2], axis=1)
    skin = np.array([max((np.linalg.norm(p[:2] - middle[:2]) for p in neck[np.abs(neck[:, 2] - z) < 0.010] if abs((np.arctan2(p[1] - middle[1], p[0] - middle[0]) - a + np.pi) % (2 * np.pi) - np.pi) < 0.12), default=0.0) for a, z in zip(turn, line[:, 2])])
    far = np.clip(skin + 0.0035, far - 0.012, far + 0.012)
    for _ in range(4):
        far = 0.25 * np.roll(far, 1) + 0.5 * far + 0.25 * np.roll(far, -1)
    seam, line = line, np.c_[middle[:2] + out[:, :2] * far[:, None], line[:, 2] + 0.003]
    up = np.array([0, 0, 1.0])
    wide = np.maximum(far, np.linalg.norm((seam - middle)[:, :2], axis=1))  # Over the cloth's edge, or over the neck where that is farther out
    ring = lambda r, z: np.c_[middle[:2] + out[:, :2] * r[:, None], z]
    low, high = np.minimum(seam[:, 2], line[:, 2]), line[:, 2]
    rows = np.stack([ring(wide + 0.0040, low - 0.012), ring(wide + 0.0040, low - 0.006), ring(wide + 0.0030, (low + high) / 2), ring(far + 0.0015, high + 0.003), ring(far - 0.0005, high + 0.002), ring(far - 0.0010, high - 0.001)], 1)
    rows = np.r_[rows, rows[:1]]
    way = np.stack([out * a + up * b for a, b in ((1, 0), (1, 0.3), (0.8, 0.6), (0.2, 1), (-0.8, 0.6), (-1, 0))], 1)
    way = np.r_[way, way[:1]].reshape(-1, 3)
    parts.sheet("cotton", rows, normal=way / np.linalg.norm(way, axis=1, keepdims=True), tint=WHITE, number=0.85, own=1.0)


def legs_and_shoes(parts, man, body):
    p, uv, faces, _ = man.wear("clothes/male_casualsuit03/male_casualsuit03", body)
    for f in islands(np.concatenate(list(faces.values())), uv):
        if p[f[..., 0], 2].min() < 0.5:
            q, spot, quads = finer(p, uv, f)
            place, _, at, index = welded(quads, q, spot)
            parts.add("chino", place, triangles(index), uv=at, tint=TAN, number=0.8)
    p, uv, faces, _ = man.wear("clothes/shoes06/shoes06", body)
    look = np.asarray(Image.open(io.BytesIO(more("clothes/shoes06/shoes06_diffuse.png"))).convert("RGB").resize((512, 512), Image.BOX)).astype(float) / 255
    for f in islands(np.concatenate(list(faces.values())), uv):
        if len(f) < 200 and p[f[..., 0], 2].max() > 0.2:  # Socks
            q, spot, quads = finer(p, uv, f)
            place, _, at, index = welded(quads, q, spot)
            parts.add("cotton", place, triangles(index), uv=at, tint=GRAY, number=0.9)
            continue
        q, spot, quads = finer(p, uv, f)
        place, _, at, index = welded(quads, q, spot)
        c = look_up(look, at)
        light = c.mean(1, keepdims=True)
        black = 0.010 + 0.045 * np.clip(light - 0.12, 0, 1) ** 1.3
        sole = np.clip((0.030 - place[:, 2:]) / 0.006, 0, 1)
        parts.add("plain", place, triangles(index), uv=at, tint=black * (1 - sole) + 0.50 * sole, number=0.62 + 0.2 * sole)


##### His hands, and what is in and on them

def hands(parts, man, body, skin):
    faces = man.faces["body"]
    share = np.zeros(len(body))
    for b, w in man.weights.items():
        if b.startswith(("wrist", "finger", "metacarpal", "lowerarm02")):
            w = np.array(w)
            share[w[:, 0].astype(int)] += w[:, 1]
    q, uv, quads = finer(body, man.uv, faces[(share[faces[..., 0]] > 0.3).all(1)])
    place, _, at, index = welded(quads, q, uv)
    parts.add("hand", place, triangles(index), uv=at, tint=skin * (0.93, 0.88, 0.86), number=0.5)
    # Rings on his ring fingers: gold on the left; on the right his school's, of steel, with its broad bezel
    for side in "LR":
        a, b = man.at(f"finger4-1.{side}"), man.at(f"finger4-2.{side}")
        way = (b - a) / np.linalg.norm(b - a)
        middle = a + (b - a) * 0.50
        near = place[np.abs((place - middle) @ way) < 0.004]
        near = near[np.linalg.norm(near - middle, axis=1) < 0.016]
        middle = middle + (lambda d: d - way * (d @ way))(0.5 * (near.max(0) + near.min(0)) - middle)
        radius = np.percentile(np.linalg.norm(np.cross(near - middle, way), axis=1), 80)
        u = b - man.at(f"finger4-3.{side}")  # Away from where the finger bends to: its back
        u = u - way * (u @ way)
        u /= np.linalg.norm(u)
        v = np.cross(way, u)
        angle = np.linspace(0, 2 * np.pi, 33)
        steel = side == "R"
        half, thick = (0.0026, 0.0016) if steel else (0.0021, 0.0014)
        profile = np.array([(-1, 0), (-1, 0.7), (-0.6, 1), (0.6, 1), (1, 0.7), (1, 0)])
        rows = np.array([[middle + way * (h * half * (1 + (0.9 * max(np.cos(x), 0) ** 3 if steel else 0))) + (np.cos(x) * u + np.sin(x) * v) * (radius - 0.0002 + r * thick) for h, r in profile] for x in angle])
        tint = (0.46, 0.46, 0.47) if steel else (0.95, 0.62, 0.22)
        around = np.cross(rows[1, 2] - rows[0, 2], rows[0, 3] - rows[0, 2]) @ (rows[0, 2] - middle)
        smooth = np.array([[way * a + (np.cos(x) * u + np.sin(x) * v) * np.sqrt(1 - a * a) for a in (-1, -0.8, -0.3, 0.3, 0.8, 1)] for x in angle]).reshape(-1, 3)
        parts.sheet("metal", rows, normal=smooth, tint=tint, number=0.3 if steel else 0.18, own=1.0, flip=around < 0)
        if steel:
            turn = np.stack([v, way, u], 1)
            if np.linalg.det(turn) < 0:
                turn[:, 0] *= -1
            parts.box("metal", middle + u * (radius + 0.0016), (0.0058, 0.0048, 0.0014), turn, 0.5, tint=(0.40, 0.40, 0.41), number=0.34, own=1.0, uv=(0.25, 0.25))
            parts.box("metal", middle + u * (radius + 0.0031), (0.0042, 0.0032, 0.0005), turn, 0.6, tint=(0.30, 0.30, 0.31), number=0.42, own=1.0, uv=(0.25, 0.25))


def transmitter(parts):
    at, turn = on_transmitter, rotation((1, 0, 0), TILT)
    parts.box("plain", at(0, 0, 0), (0.088, 0.082, 0.021), turn, 0.35, tint=(0.022, 0.022, 0.024), number=0.5)
    parts.box("plain", at(0, 0, 0.004), (0.080, 0.088, 0.014), turn, 0.35, tint=(0.05, 0.05, 0.053), number=0.45)
    parts.box("plain", at(0, -0.045, 0.0215), (0.036, 0.019, 0.0016), turn, 0.3, tint=(0.020, 0.030, 0.034), number=0.12)
    for s in (-1, 1):
        parts.tube("plain", [at(s * 0.05, 0.022, 0.016), at(s * 0.05, 0.022, 0.0225)], [0.0215, 0.020], 24, tint=(0.09, 0.09, 0.09), number=0.4)
        parts.tube("metal", [at(s * 0.05, 0.022, 0.02), at(s * 0.05, 0.023, 0.038), at(s * 0.05, 0.0235, 0.041), at(s * 0.05, 0.024, 0.047)], [0.0026, 0.0026, 0.0045, 0.0042], 10, tint=(0.5, 0.5, 0.5), number=0.3)
        parts.tube("metal", [at(s * 0.066, 0.064, 0.016), at(s * 0.066, 0.066, 0.030)], [0.0022, 0.0028], 8, tint=(0.5, 0.5, 0.5), number=0.3)
    parts.tube("plain", [at(0.03, 0.085, 0.01), at(0.03, 0.12, 0.05), at(0.03, 0.13, 0.17)], [0.006, 0.005, 0.0045], 10, tint=(0.02, 0.02, 0.02), number=0.55)


##### His head, and all of it in one file

def eased_step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lashes(parts, place, tri, spot, blink):
    """Of the model's strips two along each upper lid and one along each lower one, and not so long: his are short."""
    strips = np.round((spot[:, :, 1].mean(1) - 0.084) / 0.167).astype(int)
    from scipy.spatial import cKDTree

    skin = cKDTree(place[:9409])
    for k in (5, 4, 2):
        for side in (0, 1):
            m = (strips == k) & (np.floor((spot[:, :, 0].mean(1) - 6.0) * 2) == side)
            used, index = np.unique(np.c_[tri[m].ravel(), spot[m].reshape(-1, 2)], axis=0, return_inverse=True)
            i, t = used[:, 0].astype(int), (used[:, 1:] - used[:, 1:].min(0)) / np.ptp(used[:, 1:], axis=0)
            far = skin.query(place[i])[0]
            if far[t[:, 1] < 0.1].mean() > far[t[:, 1] > 0.9].mean():
                t[:, 1] = 1 - t[:, 1]
            # Toward the root on the same way along the lid
            root = t[:, 1] < 0.05
            order = np.argsort(t[root, 0])
            at = np.stack([np.interp(t[:, 0], t[root, 0][order], place[i][root][order, j]) for j in range(3)], 1)
            lower = k < 3
            p = at + (place[i] - at) * (0.5 if lower else 0.72)
            parts.add("lash", p, index.reshape(-1, 3), uv=t, tint=(0.008, 0.006, 0.005), number=float(lower), turns=1.0, moved=blink[i])


def head(parts, at, file="pilot-head.npz"):
    """The head that pilot_face.py has made, its eyes, lashes, hair and glasses; `at`: where the middle between his eyes is."""
    import pilot_hair

    h = np.load(OUT / file)
    place, tri, spots, part = h["v"], h["F"], h["T"], h["M"]
    names = [str(m) for m in h["mats"]]
    rest, uv = h["rest"], h["vt"]
    skin_color = h["skin"]
    # How far each place goes with the head: the neck twists between its root and the jaw
    turns = eased_step(rest[:, 1] + 0.45 * (rest[:, 2] - 2.0), -13.0, -6.2)
    grown, ears = h["grown"], h["ears"]
    face = part == names.index("M_Face")
    behind = (part == names.index("M_BackHead")) & (tri.max(1) < 11248)
    low = place[:, 2] + at[2] > 1.455  # The rest is under the T-shirt
    drawn = lambda f: f[low[f].all(1)]
    normal = smooth_triangles(place[:11248], tri[(face | behind)])
    normal = np.r_[normal, np.zeros((len(place) - 11248, 3))]
    # Where the neck goes into the collar it must be within it
    slim = eased_step(-(place[:, 2] + at[2]), -1.525, -1.48)[:, None]
    place = place + at
    place = place - normal * 0.006 * slim
    corners, where = np.c_[tri[face].ravel(), spots[face].ravel()], low[tri[face]].all(1)
    used, index = np.unique(corners, axis=0, return_inverse=True)
    i = used[:, 0]
    parts.add("skin", place[i], index.reshape(-1, 3)[where], normal=normal[i], uv=np.c_[uv[used[:, 1], 0], 1 - uv[used[:, 1], 1]], number=np.where(ears[i], 1.0, 0.0)[:, None], turns=turns[i, None], moved=h["blink"][i], own=1.0)
    t = drawn(tri[behind])
    used, index = np.unique(t, return_inverse=True)
    hairy = eased_step(grown[used], 0.25, 0.75)[:, None]
    # Beside the picture's edge its own color, farther off an even one
    rims = np.intersect1d(used, tri[face])
    at_rim = h["rim"][rims]
    from scipy.spatial import cKDTree

    d, near = cKDTree(h["v"][rims]).query(h["v"][used], k=16)
    w = 1 / (d + 0.003) ** 2
    beside = (at_rim[near] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
    fade = np.exp(-d[:, :1] / 0.03)
    even = beside * fade + skin_color * (0.90, 0.87, 0.86) * (1 - fade)
    parts.add("skin", place[used], index.reshape(-1, 3), normal=normal[used], tint=even * (1 - hairy) + np.array([0.030, 0.025, 0.022]) * hairy, number=0.0, turns=turns[used, None])
    for first, last, tint in ((11248, 13294, (0.05, 0.014, 0.011)), (13294, 14062, (0.25, 0.09, 0.07))):  # Behind the lips, and behind the lids
        used, index = np.unique(tri[(part == names.index("M_BackHead")) & (tri.min(1) >= first) & (tri.max(1) < last)], return_inverse=True)
        parts.add("skin", place[used], index.reshape(-1, 3), tint=tint, number=0.0, turns=1.0, moved=h["blink"][used])
    for k, name in enumerate(("M_ScleraLeft", "M_ScleraRight")):
        used, index = np.unique(tri[part == names.index(name)], return_inverse=True)
        p = place[used]
        out = (p - at - h["eyes"][k]) / h["r"][k]
        front = (out[index.reshape(-1, 3)][..., 1] > 0.1).any(1)
        parts.add("eye", p, index.reshape(-1, 3)[front], normal=out / np.linalg.norm(out, axis=1, keepdims=True), uv=out[:, [0, 2]] / 2.4 + 0.5, number=0.1, turns=1.0, own=float(k))
    lashes(parts, place, tri[part == names.index("M_EyeLashes")], uv[spots[part == names.index("M_EyeLashes")]], h["blink"])
    # Hair stands on the skin that has some, the ears left out
    t = tri[(face | behind)]
    t = t[~ears[t].any(1)]
    cards = pilot_hair.hair(parts, h["v"][:11248], t, grown, turns[:11248], at)
    temples = []
    v = h["v"][:11248]
    for s in (-1, 1):
        e, k = v[ears & (v[:, 0] * s > 0)], v[~ears & (v[:, 0] * s > 0)]
        top = e[:, 2].max()
        ends = []
        for y, z in ((e[e[:, 2] > top - 0.012][:, 1].max() - 0.002, top - 0.003), (e[np.abs(e[:, 2] - top + 0.020) < 0.004][:, 1].min() + 0.004, top - 0.020)):
            near = k[np.argsort(np.hypot(k[:, 1] - y, k[:, 2] - z) + (np.abs(k[:, 0]) < 0.04))[:8]]
            ends.append((s * (np.abs(near[:, 0]).mean() + 0.0045), y, z))
        temples.append(ends)
    pilot_hair.glasses(parts, at, temples)
    return h, cards


def open_to_light(place, normal, tri, middles=((0, 0, 0.9, 1.05), (0, -0.02, 1.64, 0.27)), ways=220, side=900):
    """The share of light from all around that reaches each place, by drawing the whole from many sides. `middles`: a sphere for each step of fineness."""
    i = np.arange(ways) + 0.5
    z = 1 - 2 * i / ways
    a = np.pi * (1 + 5**0.5) * i
    open_ = np.ones(len(place))
    for x0, y0, z0, r in middles:
        sum_, most = np.zeros(len(place)), np.zeros(len(place))
        near = np.linalg.norm(place - (x0, y0, z0), axis=1) < r
        for d in np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1):
            e1 = np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0))
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(d, e1)
            q = np.c_[(place - (x0, y0, z0)) @ e1, (place - (x0, y0, z0)) @ e2] / (2 * r) * side + side / 2
            depth = place @ d
            m = _raster(q, depth, tri, side, side)
            k = np.clip(q.astype(int), 0, side - 1)
            seen = depth > m[k[:, 0], k[:, 1]] - 3.5 * r / side
            w = np.clip(normal @ d, 0, 1)
            # What shines on from below is the meadow, darker than the sky
            w = w * (0.65 + 0.35 * d[2])
            sum_ += w * seen
            most += w
        open_ = np.where(near, sum_ / np.maximum(most, 1e-9), open_)
    return open_


def packed(a, tri, far, far_tri, h, at, neck):
    """32 bytes a vertex (sim/render/src/pilot.rs): place / 2 m and one number (4 i16), normal (4 i8), place on the picture (2 u16), tint's root and how open
    it is to the sky (4 u8), kind, how far it goes with the head, and its two numbers (4 u8), and its move with a blink or the way of its strands, / 5 cm (4 i16)."""
    import struct

    def rows(a):
        v = np.zeros(len(a["place"]), dtype=[("p", "<i2", 4), ("n", "i1", 4), ("t", "<u2", 2), ("c", "u1", 4), ("k", "u1", 4), ("m", "<i2", 4)])
        v["p"][:, :3] = np.round(a["place"] / 2 * 32767)
        v["p"][:, 3] = np.round(np.clip(a["breath"][:, 0], 0, 1) * 32767)
        v["n"][:, :3] = np.round(a["normal"] * 127)
        v["t"] = np.round(np.clip(a["uv"], 0, 1) * 65535)
        v["c"][:, :3] = np.round(np.sqrt(np.clip(a["tint"], 0, 1)) * 255)
        v["c"][:, 3] = np.round(np.clip(a["open"][:, 0], 0, 1) * 255)
        v["k"] = np.c_[a["kind"][:, 0], *(np.round(np.clip(a[k][:, 0], 0, 1) * 255) for k in ("turns", "number", "own"))]
        v["m"][:, :3] = np.round(np.clip(a["moved"] / 0.05, -1, 1) * 32767)
        return v

    kind = a["kind"][tri[:, 0], 0]
    groups = [np.isin(kind, [KINDS[k] for k in ks]) for ks in (("hoodie", "chino", "cotton", "plain", "metal"), ("skin", "hand", "eye"), ("hair",), ("lash",), ("lens",))]
    lists, table, first = [], [], 0
    near = len(a["place"])
    for g in [tri[k] for k in groups] + [far_tri + near]:
        table.append((first, 3 * len(g)))
        lists.append(g.astype("<u4").ravel())
        first += 3 * len(g)
    vertices = np.r_[rows(a), rows(far)]
    print("the pilot:", near, "vertices,", first // 3, "triangles:", [c // 3 for _, c in table])
    eyes = [(*(e + at), r) for e, r in zip(h["eyes"], h["r"])]
    return struct.pack("<3I", len(vertices), first, len(table)) + vertices.tobytes() + np.concatenate(lists).tobytes() + b"".join(struct.pack("<2I", *t) for t in table) + struct.pack("<12f", *neck, 0.0, *eyes[0], *eyes[1])


def coarse(a, tri, parts_of, share=0.09):
    """For afar: each part with fewer triangles, its picture's color in its vertices."""
    import fast_simplification
    from scipy.spatial import cKDTree

    out, triangles_, count = [], [], 0
    for k in np.unique(parts_of):
        t = tri[parts_of[tri[:, 0]] == k]
        kind = a["kind"][t[0, 0], 0]
        if kind in (KINDS["lash"], KINDS["lens"]) or (kind == KINDS["hair"] and a["own"][t[0, 0], 0] != 0.5) or kind == KINDS["metal"]:
            continue
        used, index = np.unique(t, return_inverse=True)
        p, t = a["place"][used], index.reshape(-1, 3)
        same, at, back = np.unique(np.round(p * 1e4).astype(int), axis=0, return_index=True, return_inverse=True)
        t = back.ravel()[t]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        if len(t) > 400:
            q, t = fast_simplification.simplify(p[at].astype(np.float32), t.astype(np.int32), 1 - max(share, 300 / len(t)))
        else:
            q = p[at]
        i = used[cKDTree(p).query(q)[1]]
        out.append({f: a[f][i] for f in a} | dict(place=q.astype(float)))
        triangles_.append(t + count)
        count += len(q)
    far = {f: np.concatenate([o[f] for o in out]) for f in a}
    return far, np.concatenate(triangles_)


def main():
    man = Man()
    pose(man)
    body = man.posed()
    body[:, 2] += SOLE - 0.004 - body[man.faces["body"][..., 0].ravel(), 2].min()
    parts = Parts()
    at = (man.at("eye.L") + man.at("eye.R")) / 2 * (0, 1, 1) + (0, 0.004, 0)
    h, cards = head(parts, at)
    hoodie(parts, man, body)
    under_it(parts, man, body, h["v"][:11248] + at)
    legs_and_shoes(parts, man, body)
    hands(parts, man, body, h["skin"])
    transmitter(parts)
    a, tri = parts.joined()
    which = np.repeat(np.arange(len(parts.all)), [len(x["place"]) for x in parts.all])
    solid = ~np.isin(a["kind"][tri[:, 0], 0], [KINDS["lens"], KINDS["lash"]])
    a["open"] = open_to_light(a["place"], a["normal"], tri[solid])[:, None]
    a["open"] = np.where(a["kind"] == KINDS["metal"], np.maximum(a["open"], 0.6), a["open"])  # What lies close on skin or cloth shines all the same
    a["open"] = np.where((a["kind"] == KINDS["hair"]) & (a["own"] == 0.5), np.maximum(a["open"], 0.55), a["open"])  # Nor is his hair black holes where its cards part
    chest = np.exp(-(((a["place"][:, 2] - 1.27) / 0.13) ** 2)) * np.clip((a["place"][:, 1] + 0.05) / 0.12, 0, 1) * (np.abs(a["place"][:, 0]) < 0.17) * (a["place"][:, 1] < 0.19)
    a["breath"] = np.where(np.isin(a["kind"][:, 0], [KINDS["skin"], KINDS["hair"], KINDS["eye"], KINDS["lash"], KINDS["lens"], KINDS["hand"]]), 0, chest)[:, None]
    far, far_tri = coarse(a, tri, which)
    # The cards of his hair are made where he is drawn
    strands = (a["kind"][tri[:, 0], 0] == KINDS["hair"]) & (a["own"][tri[:, 0], 0] != 0.5)
    used, index = np.unique(tri[~strands], return_inverse=True)
    a, tri = {k: v[used] for k, v in a.items()}, index.reshape(-1, 3)
    skin = far["kind"][:, 0] == KINDS["skin"]
    lit = np.load(OUT / "pilot-albedo.npy").astype(float)
    s = lit.shape[0]
    spot = np.clip((far["uv"] * s).astype(int), 0, s - 1)
    textured = skin & (far["own"][:, 0] > 0.5)
    far["tint"][textured] = lit[spot[textured, 1], spot[textured, 0]]
    far["tint"][far["kind"][:, 0] == KINDS["eye"]] = (0.10, 0.065, 0.05)  # Under his lids mostly the iris
    far["kind"][:] = KINDS["plain"]
    far["number"][:] = np.maximum(far["number"], 0.45)
    data = packed(a, tri, far, far_tri, h, at, man.at("neck02") + (0, 0.004, 0.012)) + np.uint32(len(cards) // 42).tobytes() + cards
    write("pilot.bin", data)


if __name__ == "__main__":
    main()
