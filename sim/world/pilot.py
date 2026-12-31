"""The pilot, standing with his transmitter: a man of about 38 from MakeHuman's base mesh, clothes, shoes, hair and skin (all CC0), put into his pose here by the bones that come with them;
hat, sunglasses and transmitter are ours. He faces north from the origin of his own axes; his head is a group of its own, to turn after the glider (sim/render/src/props.rs)."""
import io, json, zipfile

import numpy as np
from PIL import Image

from colors import linear
from fetch import get
from layers import RAW
from shapes import Mesh

CORE = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
MORE = "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip"
SCALE = 0.1025  # From MakeHuman's decimetres to a man of 1.80 m in his shoes
SOLE = 0.022
SHIRT, TROUSERS, FELT, RIBBON = np.array([0.105, 0.118, 0.112]), np.array([0.088, 0.074, 0.052]), np.array([0.235, 0.185, 0.120]), np.array([0.035, 0.024, 0.016])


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


def finer(p, uv, quads, times=1):
    """Catmull and Clark's smoothing, places on the picture halved straight."""
    for _ in range(times):
        q, t = quads[..., 0], quads[..., 1]
        n, m = len(p), len(q)
        ends = np.sort(np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2), axis=1)
        edges, of = np.unique(ends, axis=0, return_inverse=True)
        of = of.reshape(m, 4)
        middles = p[q].mean(1)
        count = np.bincount(of.ravel(), minlength=len(edges))[:, None]
        near = np.zeros((len(edges), 3))
        np.add.at(near, of.ravel(), np.repeat(middles, 4, axis=0))
        half = p[edges].mean(1)
        points = np.where(count == 2, 0.5 * half + 0.25 * near, half)
        faces_, sides, number, rim, rims = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 1)), np.zeros((n, 3)), np.zeros((n, 1))
        np.add.at(faces_, q.ravel(), np.repeat(middles, 4, axis=0)), np.add.at(number, q.ravel(), 1)
        np.add.at(sides, edges.ravel(), np.repeat(half, 2, axis=0))
        out = (count[:, 0] == 1).nonzero()[0]
        np.add.at(rim, edges[out].ravel(), np.repeat(half[out], 2, axis=0)), np.add.at(rims, edges[out].ravel(), 1)
        k = np.maximum(number, 1)
        inner = (faces_ / k + 2 * sides / np.maximum(number, 1) + (k - 3) * p) / k
        moved = np.where(rims > 0, 0.5 * p + 0.5 * rim / np.maximum(rims, 1), np.where(number > 0, inner, p))
        s, u = uv[t], len(uv)
        new = np.concatenate([uv, s.mean(1), ((s + np.roll(s, -1, 1)) / 2).reshape(-1, 2)])
        a, b, c = np.arange(4), (np.arange(4) + 3) % 4, u + m + np.arange(4 * m).reshape(m, 4)
        quads = np.stack([np.stack([q[:, a], t[:, a]], -1), np.stack([n + m + of[:, a], c[:, a]], -1), np.stack(np.broadcast_arrays(n + np.arange(m)[:, None], u + np.arange(m)[:, None] + 0 * of), -1),
                          np.stack([n + m + of[:, b], c[:, b]], -1)], 2).reshape(-1, 4, 2)
        p, uv = np.concatenate([moved, middles, points]), new
    return p, uv, quads


def look_up(picture, uv):
    h, w = picture.shape[:2]
    return picture[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]


def picture(name: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(more(name))).convert("RGBA").resize((1024, 1024), Image.BOX))


def put(mesh, p, uv, quads, tint, skin, number, bumps=None):
    """Smooth triangles; `tint` of the place, the normal and the place on the picture gives a color for each vertex."""
    used, index = np.unique(quads.reshape(-1, 2), axis=0, return_inverse=True)
    index = index.reshape(-1, 4)
    q = quads[..., 0]
    n = np.zeros_like(p)
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        w = np.cross(p[q[:, b]] - p[q[:, a]], p[q[:, c]] - p[q[:, a]])
        for k in (a, b, c):
            np.add.at(n, q[:, k], w)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    place, normal, spot = p[used[:, 0]], n[used[:, 0]], uv[used[:, 1]]
    if bumps is not None:  # The picture of normals, by the way the picture lies on the shape
        side = np.zeros_like(place)
        d, s = place[index], spot[index]
        e1, e2, a, b = d[:, 1] - d[:, 0], d[:, 2] - d[:, 0], s[:, 1] - s[:, 0], s[:, 2] - s[:, 0]
        along = (e1 * b[:, 1:] - e2 * a[:, 1:]) * np.sign(a[:, :1] * b[:, 1:] - b[:, :1] * a[:, 1:])
        np.add.at(side, index.ravel(), np.repeat(along, 4, axis=0))
        side -= normal * (side * normal).sum(1, keepdims=True)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        x, y, z = (look_up(bumps, spot)[:, :3] / 127.5 - 1).T[:, :, None]
        normal = side * x + np.cross(normal, side) * y + normal * np.maximum(z, 0.3)
    mesh.add(place, normal, np.c_[np.arctan2(place[:, 1], place[:, 0]) * 0.15, place[:, 2]], np.concatenate([index[:, [0, 1, 2]], index[:, [0, 2, 3]]]), skin, tint=tint(place, normal, spot), number=number)


class Man:
    def __init__(self):
        self.places, self.uv, self.faces = shape(core("3dobjs/base.obj"))
        for part, name in ((0.75, "caucasian-male-young"), (0.25, "caucasian-male-old"), (1, "universal-male-young-averagemuscle-averageweight")):
            for line in core(f"targets/macrodetails/{name}.target").splitlines():
                if line and line[0] != "#":
                    k, *d = line.split()
                    self.places[int(k)] += part * np.array(d, float)
        bones = json.loads(core("rigs/default.mhskel"))
        middle = lambda joint: self.places[bones["joints"][joint]].mean(0)
        self.parent = {b: v["parent"] for b, v in bones["bones"].items()}
        self.head = {b: self.turned(middle(v["head"])) for b, v in bones["bones"].items()}
        self.weights = json.loads(core("rigs/default_weights.mhw"))["weights"]
        self.turn = {}

    @staticmethod
    def turned(p):
        """To our axes, a sole's thickness over the ground; the base mesh stands with its soles 8.183 dm under its middle, and its neck a little before it."""
        p = np.atleast_2d(p)
        return np.squeeze(np.c_[-p[:, 0], p[:, 2] - 0.14, p[:, 1] + 8.183] * SCALE + (0, 0, SOLE))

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
        off = np.c_[-d[:, 0], d[:, 2], d[:, 1]] * SCALE
        moved = np.where((r[:, 4:6] == 0).all(1)[:, None], off, np.einsum("nij,nkj,nk->ni", frame(body), frame(rest), off))
        return (body[i] * w).sum(1) + moved, *shape(more(name + ".obj").decode())[1:], np.array(hidden, int)


def transmitter(body, at, turn):
    body.box(at(0, 0, 0), (0.088, 0.082, 0.021), "plain", turn, tint=(0.028, 0.028, 0.030), number=0.45)
    body.box(at(0, 0, 0.004), (0.080, 0.088, 0.014), "plain", turn, tint=(0.05, 0.05, 0.053), number=0.4)
    body.box(at(0, -0.045, 0.021), (0.036, 0.019, 0.002), "glass", turn, number=0.2)
    for s in (-1, 1):
        body.lathe(at(s * 0.05, 0.022, 0.016), [(0.021, 0), (0.02, 0.006), (0, 0.007)], "plain", 16, tint=(0.09, 0.09, 0.09), number=0.4)
        body.tube([at(s * 0.05, 0.022, 0.02), at(s * 0.05, 0.024, 0.045)], [0.0028, 0.004], "plain", 8, tint=(0.5, 0.5, 0.5), number=0.3)
    body.tube([at(0.03, 0.085, 0.01), at(0.03, 0.12, 0.05), at(0.03, 0.13, 0.17)], [0.006, 0.005, 0.0045], "plain", 8, tint=(0.02, 0.02, 0.02), number=0.5)


def glasses(head, eyes, ears):
    """Dark ones: two lenses bent about the face, a rim, a bridge, and bars to the ears."""
    middle, rim = eyes.mean(0), dict(tint=(0.012, 0.011, 0.010), number=0.25)
    front = middle[1] + 0.017
    on = lambda x, z: np.array([x, front - (x * x) / (2 * 0.075), middle[2] + z])
    a = np.linspace(0, 2 * np.pi, 33)
    for s in (-1, 1):
        outline = lambda r: [on(s * (0.0345 + r * 0.0275 * np.sign(np.cos(x)) * abs(np.cos(x)) ** 0.8), -0.002 + r * (0.0205 - 0.002 * np.cos(x)) * np.sign(np.sin(x)) * abs(np.sin(x)) ** 0.8) for x in a]
        rings = np.array([outline(r) for r in (0.02, 0.4, 0.75, 1.0)])
        tri = [v for i in range(3) for j in range(32) for v in ((i * 33 + j, i * 33 + 33 + j, i * 33 + 34 + j), (i * 33 + j, i * 33 + 34 + j, i * 33 + j + 1))]
        p = rings.reshape(-1, 3)
        head.add(p, np.c_[p[:, 0] / 0.075, np.ones(len(p)), (p[:, 2] - middle[2]) / 0.12], p[:, [0, 2]], tri, "plain", tint=(0.008, 0.008, 0.010), number=0.06)
        head.tube(rings[-1], 0.0016, "plain", 6, caps=False, **rim)
        ear = ears[(s > 0) * 1]
        head.tube([on(s * 0.0625, 0.010), (ear[0] * 0.93, on(0.0625, 0)[1] - 0.025, middle[2] + 0.010), (ear[0] * 0.97, ear[1], ear[2]), (ear[0] * 0.95, ear[1] - 0.022, ear[2] - 0.02)], [0.0026, 0.0022, 0.002, 0.0022], "plain", 6, **rim)
    head.tube([on(-0.0085, 0.006), on(0, 0.0095), on(0.0085, 0.006)], 0.0017, "plain", 6, **rim)


def hat(head, middle, wide, deep):
    """Of felt, with a brim against the sun: its crown pinched in front and creased along the top, about an ellipse round the head [m]."""
    n = 96
    a = np.linspace(0, 2 * np.pi, n + 1)
    c, s = np.cos(a), np.sin(a)
    front = lambda t: np.exp(-(((np.mod(a - np.pi / 2 + np.pi, 2 * np.pi) - np.pi) - t) / 0.42) ** 2)
    wave = 0.0025 * np.sin(3 * a + 0.7) + 0.0018 * np.sin(5 * a + 2.0)
    rows = []

    def brim(out, under):
        lift = 0.016 * c**2 - 0.013 * np.maximum(s, 0) ** 2 + 0.003 * np.maximum(-s, 0)  # Down before the eyes, up at the sides
        r = 0.068 * out
        return np.stack([(wide + r) * c, (deep + r) * s, (lift * 1.3 + wave) * out**1.5 - under], 1)

    for out in (0.0, 0.3, 0.6, 0.85, 0.97):  # Below from the head outward, round the edge, and back above
        rows.append(brim(out, 0.0035))
    for out in (1.0, 0.97, 0.85, 0.6, 0.3, 0.06):
        rows.append(brim(out, 0.0015 if out == 1.0 else 0.0))
    for part, up in ((1.0, 0.002), (1.012, 0.003), (1.005, 0.015), (0.998, 0.027), (0.986, 0.028), (0.975, 0.043), (0.955, 0.059), (0.93, 0.074), (0.895, 0.085), (0.83, 0.093), (0.70, 0.097), (0.52, 0.098), (0.34, 0.098), (0.17, 0.098), (0.0, 0.098)):
        x, y = part * wide * c, part * deep * s
        high = np.clip((up - 0.03) / 0.055, 0, 1)
        pinch = 0.017 * high * (front(0.62) + front(-0.62)) * part
        top = np.clip((0.97 - part) / 0.2, 0, 1)
        dent = top * 0.024 * np.exp(-((x / 0.030) ** 2)) * np.clip(1.1 - (y / deep) ** 2 * 0.6, 0, 1) + 0.010 * top * (y / deep < 0) * (y / deep) ** 2
        rows.append(np.stack([x - pinch * c, y - pinch * s, up * (1 + 0.05 * s) - dent + 0.4 * wave * high], 1))
    p = np.concatenate(rows)
    p[:, 2] -= 0.10 * p[:, 1]  # A little into the forehead
    m, k = n + 1, np.arange(len(rows) - 1)[:, None] * (n + 1) + np.arange(n)
    quads = np.stack([k, k + 1, k + m + 1, k + m], -1).reshape(-1, 4)
    p = p.reshape(len(rows), m, 3)
    p[:, -1] = p[:, 0]
    weld = np.arange(len(rows) * m).reshape(-1, m)
    weld[:, -1] = weld[:, 0]
    row = np.repeat(np.arange(len(rows)), m)
    q = weld.ravel()[quads]
    band = (row >= 12) & (row <= 14)
    uv = np.c_[band, np.zeros(len(row))].astype(float)
    put(head, p.reshape(-1, 3) + middle, uv, np.stack([q, quads], -1), lambda place, normal, spot: np.where(spot[:, :1] > 0.5, RIBBON, FELT) * (1.0 - 0.12 * np.clip(-normal[:, 2:], 0, 1)), "cloth", 0.4)


def groups():
    man = Man()
    # His arms: the hands before him at the height of his belt, palms toward one another, the elbows let down
    hold = np.array([0.0, 0.335, 1.115])
    for side, s in (("L", -1), ("R", 1)):
        man.spin(f"clavicle.{side}", (0, 1, 0), s * 0.06)
        shoulder, elbow, wrist = (f"{b}.{side}" for b in ("upperarm01", "lowerarm01", "wrist"))
        a, target = man.at(shoulder), hold + (s * 0.128, -0.105, -0.01)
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
        fore = man.turn[elbow]
        u, _, v = np.linalg.svd(fore + hand)
        man.turn[f"lowerarm02.{side}"] = u @ v
        palm = np.array([-s, 0.0, 0.25])
        for k in (2, 3, 4, 5):
            for part, angle in ((1, 0.62), (2, 0.85), (3, 0.5)):
                man.spin(f"finger{k}-{part}.{side}", np.cross(fingers, palm), angle)
        tilt = 0.55
        turn = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
        at = lambda u, v, w: hold + turn @ np.array([u, v, w])
        man.aim(f"finger1-2.{side}", f"finger1-3.{side}", at(s * 0.062, 0.0, 0.055) - man.at(f"finger1-2.{side}"))
        man.aim(f"finger1-3.{side}", f"finger1-2.{side}", man.at(f"finger1-3.{side}") - at(s * 0.05, 0.022, 0.05))
    for side, s in (("L", -1), ("R", 1)):  # Feet apart, toes out
        man.aim(f"upperleg01.{side}", f"lowerleg01.{side}", (s * 0.045, 0.03, -0.98))
        man.aim(f"lowerleg01.{side}", f"foot.{side}", (s * 0.03, -0.03, -0.98))
        man.turn[f"foot.{side}"] = np.eye(3)
        man.spin(f"foot.{side}", (0, 0, 1), -s * 0.15)
    p = man.posed()
    p[:, 2] += SOLE - p[man.faces["body"][..., 0].ravel(), 2].min()
    neck = man.at("neck01")
    print("his neck turns at", neck.round(3))

    body, head, ribbon = Mesh(), Mesh(), Mesh()
    folder = "clothes/male_casualsuit01/male_casualsuit01"
    suit, spots, faces, hidden = man.wear(folder, p)
    faces = np.concatenate(list(faces.values()))
    belt = man.at("upperleg01.L")[2] + 0.075
    cloth, shade, bumps = (picture(folder + k) for k in ("_diffuse.png", "_ao.png", "_normal.png"))

    def dyed(place, normal, spot):
        c = linear(look_up(cloth, spot)[:, :3])
        light = c.mean(1, keepdims=True)
        legs = place[:, 2:] < belt
        dye = np.where(legs, TROUSERS * light / np.median(light[legs]), SHIRT * light / np.median(light[~legs]))
        return dye * (0.45 + 0.55 * look_up(shade, spot)[:, :1] / 255.0)

    put(body, suit, spots, faces, dyed, "cloth", 0.5, bumps)
    shoes, spots, faces, _ = man.wear("clothes/shoes01/shoes01", p)
    leather = picture("clothes/shoes01/shoes01_diffuse.png")
    put(body, shoes, spots, np.concatenate(list(faces.values())), lambda place, normal, spot: 0.5 * linear(look_up(leather, spot)[:, :3]), "plain", 0.6)

    # His skin where it shows: hands, neck, and the head, whose finer mesh carries the picture's lips, stubble and brows
    paint = picture("skins/middleage_caucasian_male/middleage_lightskinned_male_diffuse.png")
    skin = man.faces["body"]
    away = np.zeros(len(p), bool)
    away[hidden] = True
    shown = ~away[skin[..., 0]].any(1)
    z, x = p[skin[..., 0], 2], np.abs(p[skin[..., 0], 0])
    arms = np.zeros(len(p))
    for b, w in man.weights.items():
        if b.startswith(("wrist", "finger", "metacarpal", "lowerarm02")):
            w = np.array(w)
            arms[w[:, 0].astype(int)] += w[:, 1]
    hands = (arms[skin[..., 0]] > 0.3).all(1)
    top = (z.min(1) > neck[2] - 0.03) & (x.max(1) < 0.2) & ~hands
    chest = shown & (z.min(1) > 1.25) & (z.max(1) < neck[2] + 0.02) & ~hands & (x.max(1) < 0.2)
    ruddy = lambda place, normal, spot: linear(look_up(paint, spot)[:, :3]) * (0.62, 0.59, 0.58)  # Some sun in it
    put(body, p, man.uv, np.concatenate([skin[hands & shown], skin[chest]]), ruddy, "skin", 0.5)
    q, uv, quads = finer(p - neck, man.uv, skin[top])
    put(head, q, uv, quads, ruddy, "skin", 0.45)
    eyes = []
    for side in "rl":
        ball = man.faces[f"helper-{side}-eye"]
        eyes.append((p[ball[..., 0]] - neck).max((0, 1)) * (0, 1, 0) + (p[ball[..., 0]] - neck).mean((0, 1)) * (1, 0, 1))
        put(head, p - neck, man.uv, ball, lambda place, normal, spot: np.full((len(place), 3), 0.25), "plain", 0.2)
    flat = q[np.unique(quads[..., 0])]
    ears = []
    for s in (-1, 1):
        level = flat[(np.abs(flat[:, 2] - eyes[0][2]) < 0.03) & (flat[:, 1] < eyes[0][1] - 0.06)]
        ear = level[np.argmax(level[:, 0] * s)]
        close = flat[(np.abs(flat[:, 0]) > abs(ear[0]) - 0.012) & (flat[:, 0] * s > 0) & (np.abs(flat[:, 1] - ear[1]) < 0.04) & (np.abs(flat[:, 2] - ear[2]) < 0.05)]
        ears.append(np.array([ear[0] - s * 0.008, close[:, 1].max() - 0.008, close[:, 2].max() - 0.012]))
    glasses(head, np.array(eyes), ears)
    # The hat sits on the skull's widest line over the ears; the hair is pressed flat beneath it
    line = eyes[0][2] + 0.045
    round_ = flat[np.abs(flat[:, 2] - line) < 0.008]
    middle = np.array([0, (round_[:, 1].max() + round_[:, 1].min()) / 2, line])
    wide, deep = np.abs(round_[:, 0]).max() + 0.009, np.ptp(round_[:, 1]) / 2 + 0.009
    hat(head, middle, wide, deep)
    hair, spots, faces, _ = man.wear("hair/short02/short02", p)
    hair, faces = hair - neck, np.concatenate(list(faces.values()))
    beyond = np.hypot(hair[:, 0] / wide, (hair[:, 1] - middle[1]) / deep) / 0.97
    under = np.clip((hair[:, 2] - (line - 0.03)) / 0.03, 0, 1)[:, None]
    flat_ = np.c_[hair[:, 0] / np.maximum(beyond, 1), middle[1] + (hair[:, 1] - middle[1]) / np.maximum(beyond, 1), hair[:, 2]]
    hair = hair * (1 - under) + flat_ * under
    strands = picture("hair/short02/short02_diffuse.png")
    thick = look_up(strands, spots[faces[..., 1]].reshape(-1, 2))[:, 3].reshape(-1, 4).mean(1) > 90
    thick &= hair[faces[..., 0], 2].min(1) < line
    put(head, hair, spots, faces[thick], lambda place, normal, spot: 0.35 * linear(look_up(strands, spot)[:, :3]) * (1.0, 0.9, 0.8), "cloth", 0.4)
    transmitter(body, at, turn)
    # The ribbon: its place is made in the shader, by the wind; u along it, v across, both 0 to 1
    n = 48
    uv = np.array([(i / n, j) for i in range(n + 1) for j in (0, 1)], float)
    tri = [t for i in range(n) for t in ((2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2))]
    ribbon.add(np.c_[uv, np.zeros(len(uv))], (0, 0, 1), uv, tri, "ribbon", tint=(0.70, 0.06, 0.02), number=0.5)
    print("the pilot:", body.count, "and", head.count, "vertices")
    return {"pilot": body, "head": head, "ribbon": ribbon}
