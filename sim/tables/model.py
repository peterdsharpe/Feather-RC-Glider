"""The airplane as the simulator draws it, from a design package's own CAD meshes:

    uv run --with fast-simplification python sim/tables/model.py [build/feather/analysis/page.json]

reads the parts as the page's 3D view has them (`make_package.cad_mesh`) and writes sim/tables/out/model-feather.bin: one list of vertices with
normals, texture coordinates and what moves each, near and far; and what it takes to move them (the hinges, the horns' pins, the propeller's
axis and its blades' pins), measured on the same meshes. The bytes are `Head`, `Part`, `Vertex` of sim/render/src/airplane_mesh.rs, and the
triangles' corners. It also draws the balsa's texture, sim/assets/model-balsa.webp. No part's name is needed but those in `BONES` and `main`."""
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "sim" / "assets"
OUT = Path(__file__).parent / "out"  # For sim/pack
CREASE = np.cos(np.radians(32))  # Faces that meet at more than this have an edge between them, as in explorer/viewer.js
SPAN_STEP = 0.030  # Longest piece of the wing along the span [m]: 12 tip deflections of 0.1 m bend it by under 0.05 mm
FILM = (24, 10)  # Pieces of the film: along the chord, and across each bay between ribs

# The materials of shaders/airplane.wgsl (`MATERIAL_*`), by a part's look and material on the page
MATERIALS = "balsa rod tube film glass foam foamed print black steel aluminium board cell rubber brass wire tape".split()
BY_LOOK = {"carbon": "rod", "foamed print": "foamed", "plastic": "black", "soft foam": "rubber", "line": "wire"}
# What moves a part (`BONE_*`): the first of these patterns in its name; else the wing's flexing if it is of the wing, else nothing
BONES = [("ruddervator_left|horn_left", 2), ("ruddervator_right|horn_right", 3), ("pushrod_(wire_\\w+_)?left", 4), ("pushrod_(wire_\\w+_)?right", 5),
         ("spinner_yoke|propeller_hub|blade_elastic", 6), ("propeller_blade_1", 7), ("propeller_blade_2", 8), ("hinge_tape_left", 2), ("hinge_tape_right", 3),
         ("fixed_left", 11), ("fixed_right", 12), ("vtail_(mount|strap)|pushrod_guide_[2-9]", 13)]
TURNS = "|".join(pattern for pattern, bone in BONES if bone in (6, 7, 8))  # With the propeller
BREAK = 0.10  # Where the boom breaks, if it does: right behind what holds it to the wing [m]
# Not to be seen from afar: what the pod or the D-box hides, or what is under 3 mm
HIDDEN = re.compile("motor_plate|motor_mount|avionics_mount|motor_bolts|brick|battery|insert|screw|elastic|root_block|root_fillet|gusset|web|dihedral_brace|riblet|splice|joint|cell_band|belly_glass|ruddervator_\\w+_skin|fixed_\\w+_skin|guide")

# What gives way to its ribbon where it is thinner than some pixels: the wing's rear edge
THIN = re.compile("te_")


def unpack(mesh):
    """The page's parts, each with its points [m] and triangles; those of the right half also mirrored, their normals outward."""
    data, out = base64.b64decode(mesh["bytes"]), []
    for p in mesh["parts"]:
        if p.get("state") == "folded":  # It is the open one, turned about its pin
            continue
        points, faces = read(data, p)
        out.append(dict(p, points=points, faces=faces))
        if p.get("mirror"):
            grain = p.get("grain") and [p["grain"][0], -p["grain"][1], p["grain"][2]]
            out.append(dict(p, name=p["name"] + "_left", grain=grain, points=points * [1, -1, 1], faces=faces[:, ::-1]))
    return out


def read(data, p):
    points = np.frombuffer(data, "<u2", 3 * p["n"][0], p["at"][0]).reshape(-1, 3) * p["step"] + p["low"]
    if "lean" in p:
        turn, at = p["lean"]
        points = (points - at) @ turn + at
    return points, np.frombuffer(data, "<u2" if p["n"][0] < 65536 else "<u4", p["n"][1], p["at"][1]).reshape(-1, 3).astype(int)


def lean(design, mesh, boom):
    """How the motor's shaft stands: (down [rad], right [rad], the point of the boom's axis about which it is turned), as `feather.geometry.motor_turn` has
    it. The parts that turn with the propeller are read as if it stood along the boom (`read`); the renderer leans them after they have turned."""
    down, right = (np.radians(float(design["params"].get(k) or 0.0)) for k in ("motor_down", "motor_right"))
    front = boom[boom[:, 0] < boom[:, 0].min() + 1e-3]
    at = np.array([design["params"]["x_nose"], 0.0, (front[:, 2].min() + front[:, 2].max()) / 2])
    (cd, sd), (cr, sr) = ((np.cos(a), np.sin(a)) for a in (down, right))
    for p in mesh["parts"]:
        if re.search(TURNS, p["name"]):
            p["lean"] = np.array([[cr * cd, sr, -cr * sd], [-sr * cd, cr, sr * sd], [sd, 0.0, cd]]), at
    return down, right, at


def subdivided(points, faces, step):
    """The same surface with no edge longer than `step` along y: long edges are halved, their triangles split in two to four, until none is."""
    while True:
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
        long = np.abs(np.diff(points[edges][..., 1], axis=2))[..., 0] > step
        if not long.any():
            return points, faces
        cut, index = np.unique(edges[long], axis=0, return_inverse=True)
        middle = np.full(long.shape, -1)
        middle[long] = index.reshape(-1) + len(points)
        points = np.vstack([points, points[cut].mean(axis=1)])
        out = []
        for corners, m, k in zip(faces, middle, long.sum(axis=1)):
            if k == 0:
                out.append(corners)
            elif k == 3:
                a, b, c = corners
                out += [(a, m[0], m[2]), (m[0], b, m[1]), (m[2], m[1], c), (m[0], m[1], m[2])]
            else:
                turn = int(np.argmax(m >= 0)) if k == 1 else (int(np.argmin(m)) + 1) % 3
                (a, b, c), q = np.roll(corners, -turn), np.roll(m, -turn)
                out += [(a, q[0], c), (q[0], b, c)] if k == 1 else [(q[0], b, q[1]), (a, q[0], q[1]), (a, q[1], c)]
        faces = np.array(out)


def split(points, faces):
    """(points, normals, faces) with a normal at each corner: of the faces round the point that meet its own at less than the crease angle,
    weighted by their angles there. A point that has several is there as often."""
    q = points[faces]
    normal = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    size = np.linalg.norm(normal, axis=1)
    faces, q, normal = faces[size > 1e-14], q[size > 1e-14], normal[size > 1e-14] / size[size > 1e-14, None]
    side = np.roll(q, -1, axis=1) - q
    side /= np.linalg.norm(side, axis=2, keepdims=True)
    angle = np.arccos(np.clip(-(side * np.roll(side, 1, axis=1)).sum(axis=2), -1, 1))
    corner = faces.reshape(-1)
    face = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(corner, kind="stable")
    start = np.append(np.flatnonzero(np.diff(corner[order], prepend=-1)), len(order))
    out = np.empty((len(corner), 3))
    for a, b in zip(start[:-1], start[1:]):
        at = order[a:b]
        n = normal[face[at]]
        near = (n @ n.T >= CREASE) * angle.reshape(-1)[at]
        out[at] = near @ n
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    key = np.column_stack([corner, np.round(out * 500)]).astype(int)
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return points[corner[first]], out[first], index.reshape(-1, 3)


def film(part, ribs, rows=FILM):
    """The film as it hangs: on the ribs as the CAD has it, and in the bays between them as film under equal tension both ways does, its height
    over the straight line from spar to trailing edge a solution of Laplace's equation (`feather.constructions.membrane_kept_fraction`, whose mean
    across a bay the aerodynamics take). Its texture coordinates: 0 to 1 from spar to trailing edge, and bays from the root."""
    from scipy.interpolate import LinearNDInterpolator

    p, side = part["points"], np.sign(part["points"][:, 1].mean())
    p = p * [1, side, 1]
    height = LinearNDInterpolator(p[:, :2], p[:, 2])
    slope = p[np.argmax(p[:, 1]), 2] / p[:, 1].max()
    stations = np.concatenate([np.linspace(a, b, rows[1], endpoint=False) for a, b in zip(ribs[:-1], ribs[1:])] + [ribs[-1:]])
    # Its front and back edge: the points of the triangles' sides that no other shares, but for those of its ends
    edges, times = np.unique(np.sort(part["faces"][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    rim = p[np.unique(edges[times == 1])]
    ends = [rim[rim[:, 1] < rim[:, 1].min() + 1e-4], rim[rim[:, 1] > rim[:, 1].max() - 5e-3]]
    middle = np.interp(rim[:, 1], [q[:, 1].mean() for q in ends], [(q[:, 0].min() + q[:, 0].max()) / 2 for q in ends])
    sides = []
    for mine, outer in ((rim[:, 0] < middle, np.argmin), (rim[:, 0] >= middle, np.argmax)):
        between = (rim[:, 1] > ends[0][0, 1] + 1e-4) & (rim[:, 1] < ends[1][:, 1].min() - 2e-3)
        side_of = rim[mine & between]
        side_of = np.vstack([ends[0][[outer(ends[0][:, 0])]], side_of[np.argsort(side_of[:, 1])]])[:, [1, 0]]
        end = side_of[-1] + (side_of[-1] - side_of[-2]) / (side_of[-1, 0] - side_of[-2, 0]) * (stations[-1] - side_of[-1, 0])  # Straight on to the tip
        sides.append(np.vstack([side_of, end]))
    front, back = sides
    s = np.linspace(0, 1, rows[0] + 1)
    x0, x1 = np.interp(stations, *front.T), np.interp(stations, *back.T)
    x = x0[:, None] + s * (x1 - x0)[:, None]
    y = np.broadcast_to(stations[:, None], x.shape)
    near = 1e-5 + 0.0005 * np.array([1, *np.zeros(rows[0] - 1), -1])  # Inside the outline, where there is a height to read
    z = height(np.column_stack([(x + near).ravel(), np.clip(y, p[:, 1].min() + 1e-4, p[:, 1].max() - 6e-4).ravel()])).reshape(x.shape)
    z = np.where(np.isnan(z), slope * y, z)
    line = z[:, :1] + s * (z[:, -1:] - z[:, :1])
    rise = z - line
    rib = np.arange(len(stations)) % rows[1] == 0
    dy, dx = np.gradient(stations)[:, None], ((x1 - x0) / rows[0])[:, None]
    a, b = 1 / dx[1:-1] ** 2, 1 / dy[1:-1] ** 2
    for _ in range(4000):
        inner = (a * (rise[1:-1, 2:] + rise[1:-1, :-2]) + b * (rise[2:, 1:-1] + rise[:-2, 1:-1])) / (2 * a + 2 * b)
        rise[1:-1, 1:-1] = np.where(rib[1:-1, None], rise[1:-1, 1:-1], inner)
    z = line + rise
    points = np.stack([x, y * side, z], axis=2)
    normal = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0) * side)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    n = rows[0] + 1
    i, j = (q.ravel() for q in np.meshgrid(np.arange(len(stations) - 1), np.arange(rows[0]), indexing="ij"))
    a = i * n + j
    uv = np.stack([np.broadcast_to(s, x.shape), np.broadcast_to((np.arange(len(stations)) / rows[1])[:, None], x.shape)], axis=2)
    return points.reshape(-1, 3), normal.reshape(-1, 3), np.vstack([np.stack([a, a + 1, a + n + 1], axis=1), np.stack([a, a + n + 1, a + n], axis=1)]), uv.reshape(-1, 2)


def ribbon(part, step=SPAN_STEP):
    """A strip along the span as a line that has a width, for where it is thinner than a pixel (shaders/airplane_ribbon.wgsl): (points, normals, faces,
    texture coordinates), each station twice, and for coordinates half its width, to the one side and to the other, and its thickness [m]."""
    q = part["points"][part["faces"]]
    low, high = part["points"][:, 1].min(), part["points"][:, 1].max()
    at = np.linspace(low + 2e-4, high - 2e-4, int(np.ceil((high - low) / step)) + 1)
    centers, chords, sizes = [], [], []
    for y in at:  # Where the strip's triangles cross each station
        hits = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = q[:, i], q[:, j]
            across = (a[:, 1] < y) != (b[:, 1] < y)
            hits.append((a + (b - a) * ((y - a[:, 1]) / np.where(across, b[:, 1] - a[:, 1], 1))[:, None])[across])
        hits = np.vstack(hits)
        far = hits[[hits[:, 0].argmin(), hits[:, 0].argmax()]]
        chord = (far[1] - far[0]) / np.linalg.norm(far[1] - far[0])
        up = np.array([-chord[2], 0, chord[0]])
        a, b = (hits - hits[0]) @ chord, (hits - hits[0]) @ up
        centers.append(hits[0] + (a.min() + a.max()) / 2 * chord + (b.min() + b.max()) / 2 * up)
        chords.append(chord)
        sizes.append([(a.max() - a.min()) / 2, b.max() - b.min()])
    centers, chords, sizes = np.array(centers), np.array(chords), np.array(sizes)
    along = np.gradient(centers, axis=0)
    centers[0] += along[0] * (low - centers[0, 1]) / along[0, 1]
    centers[-1] += along[-1] * (high - centers[-1, 1]) / along[-1, 1]
    normal = np.cross(chords, along)
    normal *= np.sign(normal[:, 2:]) / np.linalg.norm(normal, axis=1, keepdims=True)
    k = 2 * np.arange(len(at) - 1)[:, None]
    uv = np.repeat(sizes, 2, axis=0) * np.tile([[-1, 1], [1, 1]], (len(at), 1))
    return np.repeat(centers, 2, axis=0), np.repeat(normal, 2, axis=0), np.vstack([k + [0, 1, 3], k + [0, 3, 2]]), uv


def coordinates(part, points, material, leading_edge):
    """Texture coordinates [m]: along the grain or the fibers, and across them on the surface."""
    if material not in ("balsa", "rod", "tube", "steel", "wire"):
        return np.zeros((len(points), 2))
    center = points.mean(axis=0)
    axes = np.linalg.svd(points - center, full_matrices=False)[2]
    along = np.array(part.get("grain") or axes[0])
    if re.match("dbox|le_strip", part["name"]):  # A bent sheet: from the leading edge, along the skin
        across = np.hypot(points[:, 0] - np.interp(np.abs(points[:, 1]), *leading_edge[:, [1, 0]].T), points[:, 2] - np.interp(np.abs(points[:, 1]), *leading_edge[:, [1, 2]].T))
    elif material == "balsa":
        across = (points - center) @ np.cross(axes[2], along)
    else:
        side = np.cross(along, [0, 0, 1.0])
        a, b = (points - center) @ side, (points - center) @ np.cross(side, along)
        across = np.arctan2(a, b) * np.median(np.hypot(a, b))
    return np.column_stack([points @ along, across])


def pin(data, mesh, name):
    """Of a blade that folds, (its pin's place, the turn from open to folded [rad]) about the pin, which is along z: from where its surface's
    centroid and longest axis are, in both states."""
    states = {}
    for p in mesh["parts"]:
        if p["name"] == name:
            points, faces = read(data, p)
            q = points[faces]
            area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
            center = (area[:, None] * q.mean(axis=1)).sum(axis=0) / area.sum()
            d = (q - center)[:, :, :2].reshape(-1, 2)
            axis = np.linalg.eigh((d * np.repeat(area, 3)[:, None]).T @ d)[1][:, 1]
            states[p["state"]] = center, axis * np.sign(axis[0] if abs(axis[0]) > 0.5 and p["state"] == "folded" else axis[1] * center[1])
    (a, u), (b, v) = states["open"], states["folded"]
    turn = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)
    c, s = np.cos(turn), np.sin(turn)
    r = np.array([[c, -s], [s, c]])
    return np.append(np.linalg.solve(np.eye(2) - r, b[:2] - r @ a[:2]), a[2]), turn


def sweep(blade, axis, rings=24):
    """What the spinning blade covers, by radius from its root to its tip: (radius, angles [rad] of its edges, x at each; then 0, and the axis's y and z),
    for the blur (shaders/airplane_blur.wgsl). Angles are from the blade's own line, in the turn's direction."""
    p = blade["points"] - axis
    radius, angle = np.hypot(p[:, 1], p[:, 2]), np.arctan2(p[:, 2], p[:, 1])
    r = np.linspace(radius.min() + 1e-3, radius.max() - 2e-4, rings)
    out = []
    q, a = radius[blade["faces"]], angle[blade["faces"]]
    x = p[:, 0][blade["faces"]]
    for at in r:  # Where the blade's triangles cross each radius
        hits = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            t = (at - q[:, i]) / np.where(q[:, j] == q[:, i], 1, q[:, j] - q[:, i])
            ok = (t >= 0) & (t <= 1) & (q[:, j] != q[:, i])
            hits.append(np.column_stack([a[ok, i] + t[ok] * (a[ok, j] - a[ok, i]), x[ok, i] + t[ok] * (x[ok, j] - x[ok, i])]))
        hits = np.vstack(hits)
        low, high = hits[np.argmin(hits[:, 0])], hits[np.argmax(hits[:, 0])]
        out.append([at, low[0], high[0], low[1] + axis[0], high[1] + axis[0], 0, axis[1], axis[2]])
    return np.array(out, dtype="<f4")


def simplified(points, faces):
    from fast_simplification import simplify

    keep = max(40, int(0.10 * len(faces)))
    if len(faces) <= keep:
        return points, faces
    low = points.min(axis=0)
    whole, index = np.unique(np.round((points - low) / 5e-5), axis=0, return_inverse=True)  # Welded to 0.05 mm: a seam would not be simplified
    faces = index.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    p, f = simplify((whole * 0.05).astype("f4"), faces.astype("i4"), target_reduction=max(1 - keep / len(faces), 0), agg=8)
    return p.astype(float) / 1e3 + low, f.astype(int)


def octahedral(n):
    p = n[:, :2] / np.abs(n).sum(axis=1, keepdims=True)
    q = np.where(n[:, 2:] >= 0, p, (1 - np.abs(p[:, ::-1])) * np.where(p >= 0, 1, -1))
    return np.round(q * 32767).astype("<i2")


VERTEX = np.dtype([("place", "<f4", 3), ("normal", "<i2", 2), ("uv", "<f4", 2), ("part", "<u2"), ("bone", "u1"), ("weight", "u1")])


def balsa(size=1024, seed=5):
    """The wood's texture, 256 mm along the grain by 64 mm across, which repeats: red, how light it is about its middle; green, how much of a pore or
    vessel line it is; blue, the flecks of its rays. Balsa's vessels are 0.2 to 0.4 mm wide and show as fine brown dashes 3 to 30 mm long, about one
    in each square centimetre to three; its growth shows as broad, faint bands (from photographs of C-grain sheet; judged)."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(size) * size
    along, across = np.meshgrid(f / 0.256, f / 0.064, indexing="xy")  # Cycles in a metre, columns along the grain

    def noise(a, b, power):  # Streaks of about these lengths [m], of deviation 1
        w = np.hypot(along * a, across * b)
        q = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) / (1 + w**2) ** power).real
        return (q - q.mean()) / q.std()

    tone = 0.55 * noise(0.5, 0.016, 1.6) + 0.45 * noise(0.12, 0.0025, 1.3) + 0.30 * noise(0.03, 0.0005, 1.1) + 0.12 * noise(0.004, 0.0003, 1.0)
    pores, flecks = np.zeros((size, size)), np.zeros((size, size))
    for picture, count, lengths, widths in ((pores, 1500, (0.003, 0.028), (0.00010, 0.00022)), (flecks, 9000, (0.0004, 0.0016), (0.00010, 0.00030))):
        for _ in range(count):
            x, y = rng.uniform(0, size, 2)
            half, wide = rng.uniform(*lengths) / 0.256 * size / 2, rng.uniform(*widths) / 0.064 * size / 2 + 0.4
            i = np.arange(int(x - half) - 1, int(x + half) + 2)
            wander = y + 0.8 * np.sin((i - x) / half * 1.5 + rng.uniform(0, 6)) * rng.uniform(0, 1)
            for d in range(-2, 3):
                row = np.floor(wander).astype(int) + d
                value = np.clip(1 - np.abs(row - wander) / (wide + 0.5), 0, 1) * np.clip(1.05 - ((i - x) / half) ** 2, 0, 1) * rng.uniform(0.5, 1)
                np.maximum.at(picture, (row % size, i % size), value)
    from PIL import Image

    rgb = np.stack([np.clip(0.5 + tone / 6, 0, 1), np.clip(pores, 0, 1), np.clip(flecks, 0, 1)], axis=2)
    save("model-balsa.webp", lambda path: Image.fromarray(np.round(rgb * 255).astype("u1")).save(path, format="webp", quality=88))


def save(name, write):
    """Whole, then renamed into its place, as others read the folder meanwhile."""
    part = ASSETS / f".{name}"
    write(part)
    part.rename(ASSETS / name)
    print(name, (ASSETS / name).stat().st_size)


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "feather" / "analysis" / "page.json"
    page = json.loads(source.read_text())
    design = page["designs"][page["order"][0]]
    mesh = design["mesh"]
    data = base64.b64decode(mesh["bytes"])
    down, right, stands = lean(design, mesh, read(data, next(p for p in mesh["parts"] if p["name"] == "boom"))[0])
    parts = unpack(mesh)
    named = {p["name"]: p for p in parts}
    spar, rod = named["spar_cap_top_1"]["points"], named["le_rod"]["points"]
    ribs = np.array(sorted({round(float(np.median(p["points"][:, 1])), 5) for p in parts if re.fullmatch(r"rib_cap_\d\d_top", p["name"])}))
    ends = named["film_top"]["points"][:, 1]
    ribs[0] = ends.min()
    leading_edge = rod[np.argsort(rod[:, 1])]

    table, vertices, ranges, lists = [], [], [], {}
    count = 0
    for far in (False, True):
        for k, part in enumerate(parts):
            look, stuff = part["look"], part["material"]
            material = "brass" if stuff == "brass" else "tape" if stuff == "tape" else "tube" if part["name"] == "boom" else BY_LOOK.get(look, look)
            bone = next((b for pattern, b in BONES if re.search(pattern, part["name"])), 1 if part["place"] == "wing" else 0)
            if not far:
                thin = min(part.get("thin") or 9.0, 9.0) if look == "balsa" else 9.0
                thin = 0.4 if part["name"].startswith("dbox") else thin
                grain = part.get("grain") or np.linalg.svd(part["points"] - part["points"].mean(axis=0), full_matrices=False)[2][0]  # Else its length
                table.append([*grain, MATERIALS.index(material), (k * 0.6180339887) % 1, thin, bool(THIN.match(part["name"])), 0])
            elif HIDDEN.search(part["name"]):
                continue
            points, faces = part["points"], part["faces"]
            if look == "film" and material == "film":
                points, normals, faces, uv = film(part, ribs, (8, 3) if far else FILM)
            else:
                if far:
                    points, faces = simplified(points, faces)
                    if "ruddervator" in part["name"] or "vtail_fixed" in part["name"]:
                        material = "glass"
                if bone == 1:
                    points, faces = subdivided(points, faces, 3 * SPAN_STEP if far else SPAN_STEP)
                if material == "tape":  # Over the hinge: a row more, where it bends
                    points, faces = subdivided_at(points, faces, named["vtail_ruddervator_right"]["points"][:, 0].min())
                if part["name"] == "boom" or bone in (4, 5):
                    points, faces = subdivided_at(points, faces, BREAK)
                points, normals, faces = split(points, faces)
                uv = coordinates(part, points, material, leading_edge)
            v = np.zeros(len(points), VERTEX)
            v["place"], v["normal"], v["uv"], v["part"], v["bone"], v["weight"] = points, octahedral(normals), uv, k, bone, 255
            if material == "tape":  # The other half of it is on the fixed part
                v["weight"] = 255 * (points[:, 0] > named["vtail_ruddervator_right"]["points"][:, 0].min() + 2e-5)
            elif "wire_rear" in part["name"]:  # Its end is in the horn; its root goes with the rod
                a, b = points[:, 0].min(), points[:, 0].max()
                v["weight"] = np.round(255 * (points[:, 0] - a) / (b - a))
            elif bone in (4, 5):
                v["weight"] = 255 * (points[:, 0] > BREAK)
            elif part["name"] == "boom":
                v["bone"] = np.where(points[:, 0] > BREAK, 13, 0)
            kind = "film" if material == "film" else "blade" if bone in (7, 8) else "solid"
            vertices.append(v)
            lists.setdefault((far, kind), []).append(faces + count)
            count += len(v)
    ribbons = []
    for k, part in enumerate(parts):
        if re.match(r"te_strip", part["name"]):
            points, normals, faces, uv = ribbon(part)
            v = np.zeros(len(points), VERTEX)
            v["place"], v["normal"], v["uv"], v["part"], v["bone"], v["weight"] = points, octahedral(normals), uv, k, 1, 255
            vertices.append(v)
            ribbons.append(faces + count)
            count += len(v)
    corners, start = [], 0
    for key in [(far, kind) for far in (False, True) for kind in ("solid", "blade", "film")]:
        faces = np.vstack(lists[key]).astype("<u4")
        ranges += [start, faces.size]
        corners.append(faces.tobytes())
        start += faces.size
        print(key, len(faces), "triangles")
    faces = np.vstack(ribbons).astype("<u4")  # Last, and not in the ranges: their count is in the head
    corners.append(faces.tobytes())
    start += faces.size

    hub = named["propeller_hub"]["points"]
    axis = (hub.min(axis=0) + hub.max(axis=0)) / 2
    place, turn = pin(data, mesh, "propeller_blade_1")
    if named["propeller_blade_1"]["points"][:, 1].mean() < 0:
        sys.exit("blade 1 is the right one no longer: turn the signs of the fold in airplane.rs")
    hinge = named["vtail_ruddervator_right_outer_skin"]["points"]
    edge = hinge[hinge[:, 0] < hinge[:, 0].min() + 5e-5]
    a, b = edge[edge[:, 1] < edge[:, 1].mean()].mean(axis=0), edge[edge[:, 1] > edge[:, 1].mean()].mean(axis=0)
    wire = named["pushrod_wire_rear_right"]["points"]
    horn = wire[wire[:, 0] > wire[:, 0].max() - 6e-4].mean(axis=0)
    order = np.argsort(spar[:, 1])
    s0, s1 = spar[order[:4]].mean(axis=0), spar[order[-4:]].mean(axis=0)
    four = lambda v, w=0.0: [*v, w]
    head = np.array([*four(s0, ends.max()), *four(s1), *four(a, BREAK), *four(b, stands[0]), *four(horn, right), *four(axis, down), *four(place, turn)], "<f4").tobytes()
    blades = sweep(named["propeller_blade_1"], axis).tobytes()
    v = np.concatenate(vertices)
    for k in ("place", "uv"):  # No finer than can be seen: in steps of 15 micrometres and of 0.03 degrees
        v[k] = np.round(v[k] * 65536) / 65536 + 0.0
    v["normal"] = np.clip(np.round(v["normal"] / 16), -2047, 2047) * 16
    counts = np.array([len(table), len(v), start, faces.size, *ranges], "<u4").tobytes()
    print(f"{len(v)} vertices; spar {s0.round(4)} to {s1.round(4)}; hinge {a.round(4)} to {b.round(4)}; horn {horn.round(4)}; axis {axis.round(4)}; pin {place.round(4)}, folds {np.degrees(turn):.1f} deg")
    whole = counts + head + blades + np.array(table, "<f4").tobytes() + v.tobytes() + b"".join(corners)
    OUT.mkdir(exist_ok=True)
    (OUT / "model-feather.bin").write_bytes(whole)
    balsa()


def subdivided_at(points, faces, x):
    """The surface cut along a plane of one x: every triangle that crosses it, in three."""
    side = points[:, 0] > x
    middle, out, points = {}, [], list(points)
    for f in faces:
        s = side[f]
        if s.all() or not s.any():
            out.append(f)
            continue
        turn = next(k for k in range(3) if s[k] != s[k - 1] and s[k] != s[(k + 1) % 3])
        a, b, c = np.roll(f, -turn)
        new = []
        for q in (b, c):
            key = tuple(sorted((a, q)))
            if key not in middle:
                t = (x + 1e-5 - points[a][0]) / (points[q][0] - points[a][0])
                middle[key] = len(points)
                points.append(points[a] + t * (points[q] - points[a]))
            new.append(middle[key])
        out += [(a, new[0], new[1]), (new[0], b, c), (new[0], c, new[1])]
    return np.array(points), np.array(out)


if __name__ == "__main__":
    main()
