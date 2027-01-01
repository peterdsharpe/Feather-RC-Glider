"""Simple solids as triangles, and the file that sim/render/src/props.rs reads: out/world-props.bin.
  Its head: how many vertices, indices and groups (u32). A vertex (28 bytes): place, world axes [m] (3 f32, in steps of `STEP`, as u and v are), normal (3 i8) and one of SKINS (u8), u and v
  along the surface [m] (2 f32), tint, linear, over 1 (3 u8), and one number of the skin's own (u8). Then the indices (u32), and the groups: name (16
  bytes), first index and count (u32), least and most of its place (6 f32). Last the cows: how many (u32), and of each its pose, place, heading [rad from
  north] and tilt [rad] (6 f32); and for each group how many of its triangles belong to things as large as each of SIZES (8 u32): they come first."""
import struct

import fast_simplification
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

# As in shaders/props.wgsl. The first ones are the materials' layers that wear them
SKINS = dict(rock=3, scree=4, planks=9, grey=10, plaster=13, plain=32, tin=33, glass=34, cloth=35, ribbon=36, hide=37, wire=38, tiles=39, slates=40, shingles=41, seam=42, skin=43, rubble=44, paint=45)


class Mesh:
    def __init__(self):
        self.vertices, self.indices, self.count = [], [], 0

    def add(self, place, normal, uv, triangles, skin, tint=(1, 1, 1), number=0.0):
        place, normal, uv = np.atleast_2d(np.asarray(place, float)), np.atleast_2d(np.asarray(normal, float)), np.atleast_2d(np.asarray(uv, float))
        n = len(place)
        v = np.zeros(n, dtype=[("p", "<f4", 3), ("n", "i1", 3), ("s", "u1"), ("t", "<f4", 2), ("c", "u1", 3), ("x", "u1")])
        v["p"], v["t"], v["s"] = place, uv, SKINS[skin]
        normal = np.broadcast_to(normal, (n, 3))
        v["n"] = np.round(normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9) * 127)
        v["c"] = np.clip(np.round(np.sqrt(np.broadcast_to(np.asarray(tint, float), (n, 3))) * 255), 0, 255)  # Squared by the shader: finer in the dark
        v["x"] = np.clip(np.round(np.broadcast_to(number, n) * 255), 0, 255)
        self.vertices.append(v)
        self.indices.append(np.asarray(triangles, np.uint32).reshape(-1) + self.count)
        self.count += n

    def polygon(self, corners, skin, along=None, **k):
        """A flat convex face, its corners counterclockwise seen from outside; u runs along `along` or its first edge,
        and both begin at the world's origin, so that faces side by side go on into one another."""
        c = np.asarray(corners, float)
        normal = np.cross(c[1] - c[0], c[2] - c[0])
        if np.linalg.norm(normal) < 1e-10:
            return
        normal /= np.linalg.norm(normal)
        u = np.asarray(along, float) if along is not None else c[1] - c[0]
        u = u - normal * (u @ normal)
        u /= max(np.linalg.norm(u), 1e-9)
        uv = np.c_[c @ u, c @ np.cross(normal, u)]
        self.add(c, normal, uv, [(0, i, i + 1) for i in range(1, len(c) - 1)], skin, **k)

    def quad(self, corners, normals, skin, **k):
        """A face with a normal at each corner; the skin's u and v run along its sides."""
        c = np.asarray(corners, float)
        a, b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0])
        self.add(c, normals, [(0, 0), (a, 0), (a, b), (0, b)], [(0, 1, 2), (0, 2, 3)], skin, **k)

    def box(self, center, half, skin, turn=np.eye(3), along=0, **k):
        """A box, its axes the columns of `turn`; the grain (u) runs along its axis `along`."""
        turn, center = np.asarray(turn, float), np.asarray(center, float)
        for axis in range(3):
            for side in (-1, 1):
                a, b = (axis + 1) % 3, (axis + 2) % 3
                d, e = turn[:, a] * half[a], turn[:, b] * half[b]
                m = center + turn[:, axis] * half[axis] * side
                quad = [m - d - e, m + d - e, m + d + e, m - d + e]
                self.polygon(quad if side > 0 else quad[::-1], skin, along=turn[:, along] if axis != along else None, **k)

    def tube(self, points, radii, skin, sides=8, caps=True, **k):
        """A round bar through points, of a radius at each."""
        p, r = np.asarray(points, float), np.broadcast_to(np.asarray(radii, float), len(points))
        way = np.gradient(p, axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        ref = np.array([0, 0, 1.0]) if abs(way[0][2]) < 0.9 else np.array([1.0, 0, 0])
        a = np.arange(sides + 1) / sides * 2 * np.pi
        rings, normals, uv, run = [], [], [], 0.0
        for i in range(len(p)):
            x = np.cross(ref, way[i])
            x /= np.linalg.norm(x)
            y = np.cross(way[i], x)
            run += np.linalg.norm(p[i] - p[i - 1]) if i else 0
            out = np.outer(np.cos(a), x) + np.outer(np.sin(a), y)
            rings.append(p[i] + r[i] * out), normals.append(out), uv.append(np.c_[a * r[i], np.full(sides + 1, run)])
        m = sides + 1
        tri = [t for i in range(len(p) - 1) for j in range(sides) for t in ((i * m + j, i * m + j + 1, i * m + m + j + 1), (i * m + j, i * m + m + j + 1, i * m + m + j))]
        uv = np.vstack(uv)
        self.add(np.vstack(rings), np.vstack(normals), uv[:, ::-1] if skin == "planks" else uv, tri, skin, **k)  # The grain runs along u
        if caps:
            self.polygon(rings[-1][:-1], skin, **k), self.polygon(rings[0][:-1][::-1], skin, **k)

    def wire(self, p, q, radius, tint, sag=0.0, parts=1):
        """A wire from one place to another; the shader keeps it as wide as a pixel, and as faint as it then should be."""
        s = np.linspace(0, 1, parts + 1)[:, None]
        points = np.asarray(p, float) * (1 - s) + np.asarray(q, float) * s - np.array([0, 0, 1.0]) * 4 * sag * s * (1 - s)
        self.tube(points, radius, "wire", 4, caps=False, tint=tint, number=radius / 0.05)

    def lathe(self, center, profile, skin, sides=24, **k):
        """Turned about the vertical: `profile` of radius and height from the bottom up, outside to the right."""
        q = np.asarray(profile, float)
        d = np.gradient(q, axis=0)
        a = np.arange(sides + 1) / sides * 2 * np.pi
        c, s = np.cos(a), np.sin(a)
        n = np.c_[d[:, 1], -d[:, 0]]
        place = np.concatenate([np.c_[r * c, r * s, np.full_like(c, z)] + center for r, z in q])
        normal = np.concatenate([np.c_[x * c, x * s, np.full_like(c, z)] for x, z in n])
        uv = np.concatenate([np.c_[a * max(r, 0.01), np.full_like(a, z)] for r, z in q])
        m = sides + 1
        tri = [t for i in range(len(q) - 1) for j in range(sides) for t in ((i * m + j, i * m + j + 1, i * m + m + j + 1), (i * m + j, i * m + m + j + 1, i * m + m + j))]
        self.add(place, normal, uv, tri, skin, **k)


def finer(p, uv, quads, times=1):
    """Catmull and Clark's smoothing, places on the picture halved straight. The four faces that come of one follow one another."""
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


def smooth(p, q):
    """Normals of places that quads share."""
    n = np.zeros_like(p)
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        w = np.cross(p[q[:, b]] - p[q[:, a]], p[q[:, c]] - p[q[:, a]])
        for k in (a, b, c):
            np.add.at(n, q[:, k], w)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# Rounded solids that melt into one another, by the distance to them [m]
def melt(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def limb(p, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    t = np.clip((p - a) @ d / (d @ d), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def egg(p, c, r):
    r = np.array(r)
    q = (p - np.array(c)) / r
    k = np.linalg.norm(q, axis=-1)
    return k * (k - 1) / np.maximum(np.linalg.norm(q / r, axis=-1), 1e-6)


def solid(mesh, distance, low, high, skin, tint, number, cell=0.007, faces=3000):
    axes = [np.arange(a, b + cell, cell) for a, b in zip(low, high)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    d = distance(p)
    v, f, *_ = marching_cubes(d.astype(np.float32), 0.0, spacing=(cell,) * 3)
    v += np.array(low)
    if len(f) > faces:
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), 1 - faces / len(f))
    e = 0.004
    n = np.stack([distance(v + e * np.eye(3)[i]) - distance(v - e * np.eye(3)[i]) for i in range(3)], -1)
    # Marching cubes may wind either way: outward is where the distance grows
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if (np.cross(b - a, c - a) * n[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    uv = np.c_[np.arctan2(v[:, 1] - 0.02, v[:, 0]) * 0.15, v[:, 2]]
    mesh.add(v, n, uv, f, skin, tint=tint(v) if callable(tint) else tint, number=number)


SIZES = 0.05 * 2.0 ** np.arange(8)  # [m]


def by_size(places: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """A group's triangles, the largest things first, and how many of them belong to things of each of SIZES and more. A thing is what hangs
    together; its size is the second of its three, as a post is not to be seen once it is thinner than a pixel, however tall."""
    same = np.unique(np.round(places * 500).astype(np.int64), axis=0, return_inverse=True)[1].ravel()[triangles]
    n = same.max() + 1
    part = connected_components(coo_matrix((np.ones(2 * len(same)), (np.r_[same[:, 0], same[:, 1]], np.r_[same[:, 1], same[:, 2]])), (n, n)), directed=False)[1][same[:, 0]]
    low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for k in range(3):
        np.minimum.at(low, part, places[triangles[:, k]])
        np.maximum.at(high, part, places[triangles[:, k]])
    size = np.sort(high[part] - low[part], axis=1)[:, 1]
    return triangles[np.argsort(-size, kind="stable")], [int((size >= s).sum()) for s in SIZES]


STEP = 2.0**-12  # A quarter of a millimetre: no file need tell less [m]


def packed(groups: dict[str, Mesh], cows: np.ndarray) -> bytes:
    vertices, indices, table, sizes, base, first = [], [], [], [], 0, 0
    for name, m in groups.items():
        if not m.count:
            continue
        v, i = np.concatenate(m.vertices), np.concatenate(m.indices)
        for k in "pt":
            v[k] = np.round(v[k] / STEP) * STEP + 0.0  # (No -0)
        i, counts = by_size(v["p"], i.reshape(-1, 3))
        i = i.ravel() + base
        sizes += counts
        table.append(name.encode()[:16].ljust(16, b"\0") + struct.pack("<II6f", first, len(i), *v["p"].min(0), *v["p"].max(0)))
        vertices.append(v.tobytes()), indices.append(i.astype("<u4").tobytes())
        base += len(v)
        first += len(i)
    print(base, "vertices,", first // 3, "triangles,", len(table), "groups")
    return struct.pack("<III", base, first, len(table)) + b"".join(vertices) + b"".join(indices) + b"".join(table) + struct.pack("<I", len(cows)) + cows.astype("<f4").tobytes() + struct.pack(f"<{len(sizes)}I", *sizes)
