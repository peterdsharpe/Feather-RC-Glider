"""Every part as a toolmaker would look at it: one closed solid without slivers, no wall that a printer leaves out, and no part inside another (`designs/feather.json`, some minutes)."""

from pathlib import Path

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from OCP.BRepMesh import BRepMesh_IncrementalMesh  # noqa: E402
from OCP.BRepTools import BRepTools  # noqa: E402

from feather import design as d, drawings, hardware as hw  # noqa: E402
from feather.cad import assembly, package  # noqa: E402
from feather.cad.parts import SolidPart, StockPart  # noqa: E402

EDGE, FACE, LINE = 0.1, 0.05, 1e3 * hw.print_wall_min  # [mm, mm^2, mm]
GLUE = 0.1  # Two parts reach into each other by no more, in the mean over where they do [mm]: glue, a strip pressed into balsa, or a rib's square edge on a swept strip
# {start of a part's name: why}. Keep these short: a name here hides every later fault of that kind in the part
SEVERAL = dict(film_top="a film is drawn as a surface", motor_bolts="four bolts", plate_screws="two screws", shell_screws="two screws", propeller_pins="two pins", battery_velcro="two patches")
SMALL = dict(
    te_splice="its corners and ends are sanded to nothing", rib_cap="its aft end is sanded to a feather", le_strip="a groove for a rod of 0.5 mm", jig_nose_gauge="a nose of 0.5 mm radius",
    hatch_="tape of 0.05 mm", cell_tongue="tape of 0.05 mm", belly_glass="a ply, drawn 0.06 mm thick",
    dbox_top_0="a screw's round hole across its facets beside the tongue", jig_cradle="a joint across a wing's surface of many strips", jig_rest_te="a pocket that runs out at its top")
INSIDE = {("le_strip", "dbox"): "sanded to the sheets once it is glued", ("le_strip", "rib"): "as the sheets",
          ("dbox", "rib_cap"): "pressed into the sheet over the spar caps",
          ("rib_cap_00", "spar_cap"): "the strip turns from the leaning rib's edge flat onto the spar cap"}
TO_MEND = ()  # Starts of the names of parts that do not pass yet: take a name out once it does


def named(name, listed):
    return next((why for start, why in listed.items() if name.startswith(start)), None)


@pytest.fixture(scope="module")
def parts():
    return [p for p in drawings.package_parts(d.load_params(Path(__file__).parents[1] / "designs" / "feather.json"))[0] if not p.name.startswith(TO_MEND)]


@pytest.fixture(scope="module")
def shapes(parts):
    return {p.name: assembly.part_shape(p) for p in parts}


def test_each_part_is_one_closed_solid(parts, shapes):
    faults = []
    for p in parts:
        shape, several = shapes[p.name], named(p.name, SEVERAL)
        if not shape.isValid():
            faults.append((p.name, "not valid"))
        if several is not None:
            continue
        if len(shape.Solids()) != 1 or shape.Volume() <= 0:
            faults.append((p.name, [round(s.Volume(), 3) for s in shape.Solids()]))
        _, triangles = mesh(shape)
        sides = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        if np.any(np.unique(sides, axis=0, return_counts=True)[1] != 2):
            faults.append((p.name, "its mesh is open"))
        if isinstance(p, StockPart) and p.cut_by is None and abs(shape.Volume() * 1e-9 * p.density / p.mass() - 1) > 0.01:
            faults.append((p.name, "not as heavy as its stock"))
    assert not faults, faults


def test_no_slivers(parts, shapes):
    """An edge or a face too small to make is where two solids nearly met."""
    faults = []
    for p in parts:
        if named(p.name, SMALL) is not None or named(p.name, SEVERAL) is not None or (isinstance(p, StockPart) and len(p.section) == 1):  # (A round, drawn with 24 sides)
            continue
        stock = min(getattr(p, "thickness", None) or 9.0, *getattr(p, "section", (9.0,)))  # A sheet's own thickness is as short as it is
        edges = [e for e in shapes[p.name].Edges() if e.Length() < min(EDGE, 0.9 * stock)]
        faces = [f for f in shapes[p.name].Faces() if f.Area() < min(FACE, 0.9 * stock * EDGE)]
        if edges or faces:
            at = (edges or faces)[0].Center()
            faults.append((p.name, len(edges), len(faces), tuple(round(v, 2) for v in at.toTuple())))
    assert not faults, faults


def mesh(shape, tolerance=0.02):
    """(vertices, triangles) within `tolerance` [mm] of the shape, the vertices of neighbouring faces merged."""
    BRepTools.Clean_s(shape.wrapped)
    BRepMesh_IncrementalMesh(shape.wrapped, tolerance, False, 0.2)  # CadQuery's own takes the tolerance as a share of each edge's length: a third of a millimeter on the pod's shell
    points, triangles = shape.tessellate(1.0, 0.2)  # (As it is: no finer one is asked for)
    points = np.array([p.toTuple() for p in points])
    _, first, index = np.unique(points.round(5), axis=0, return_index=True, return_inverse=True)
    triangles = index.reshape(-1)[np.array(triangles)]
    whole = (triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 2] != triangles[:, 0])
    return points[first], triangles[whole]


def walls(shape, n=800):
    """The wall [mm] under each of `n` points spread over the surface: along the normal to the far side, where that looks the other way (not past an edge)."""
    points, triangles = mesh(shape)
    a, b, c = (points[triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1)
    a, b, c, normal, area = (q[area > 1e-9] for q in (a, b, c, normal, area))
    normal = normal / area[:, None]
    rng = np.random.default_rng(0)
    k = rng.choice(len(area), n, p=area / area.sum())
    u, v = rng.random((2, n, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    start = a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k])
    out = np.full(n, np.inf)
    for i, (o, ray, own) in enumerate(zip(start, -normal[k], k)):
        h = np.cross(ray, c - a)
        det = np.einsum("ij,ij->i", b - a, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.einsum("ij,ij->i", o - a, h) / det
            q = np.cross(o - a, b - a)
            t = q @ ray / det
            far = np.einsum("ij,ij->i", c - a, q) / det
        hit = (s >= 0) & (t >= 0) & (s + t <= 1) & (far > 1e-4) & (np.arange(len(a)) != own)
        if hit.any():
            j = np.flatnonzero(hit)[np.argmin(far[hit])]
            if normal[j] @ ray > np.cos(np.radians(20)):
                out[i] = far[j]
    return out


def test_printed_walls_are_a_line_thick(parts, shapes):
    faults = []
    for p in parts:
        if isinstance(p, SolidPart) and p.printed:
            thin = walls(shapes[p.name])
            share = (thin < 0.9 * LINE).mean()  # What is left where a hole leaves a side at a slant is less than a hundredth
            if share > 0.01:
                faults.append((p.name, round(float(thin.min()), 3), f"{100 * share:.1f}%"))
    assert not faults, faults


def test_no_part_is_inside_another(parts):
    """In the assembly, every pair of parts whose boxes meet: the right half's, and the left's at the root."""
    params, placed = d.load_params(Path(__file__).parents[1] / "designs" / "feather.json"), {}
    for p in parts:
        if not package.is_tooling(p) and p.group != "film":
            placed.update(assembly.placed(params, p))
    boxes = {n: np.array([[b.xmin, b.ymin, b.zmin], [b.xmax, b.ymax, b.zmax]]) for n, b in ((n, s.BoundingBox()) for n, s in placed.items())}
    names, faults = sorted(n for n in placed if not n.endswith("_mirror") or (boxes[n][1, 1] > -1.0 and not n.startswith("dbox"))), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.any(boxes[a][0] >= boxes[b][1]) or np.any(boxes[b][0] >= boxes[a][1]) or any((a.startswith(x) and b.startswith(y)) or (b.startswith(x) and a.startswith(y)) for x, y in INSIDE):
                continue
            common = placed[a].intersect(placed[b])
            depth = 2 * common.Volume() / max(common.Area(), 1.0)
            if depth > GLUE:
                faults.append((a, b, round(depth, 3), f"{common.Volume():.2f} mm^3"))
    assert not faults, faults
