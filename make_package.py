"""
The design package of one Feather: everything to judge it, build it and check it, in one folder.

    uv run --extra cad --extra explorer python make_package.py <design.json> <out_dir>

`<design>.performance.json` lies beside the design. Writes, to `out_dir` (made new each time; an older package there is
replaced once the new one is complete):

    index.html              the design on one page, which opens offline: open this first
    README.txt              what is in each folder
    bill-of-materials.csv   every part, with what to buy or cut it from
    drawings/               the drawing package: drawings.pdf, and each sheet as a PNG
    cut/                    the balsa mats for the Cricut: SVG, DXF, a picture and a legend of each
    print/                  the airplane's 3D-printed parts (STL, on the bed as printed)
    templates/              hand-cut parts full size (SVG, DXF), and board_plan.pdf, the building board's plan
    jig/                    the building jig's parts, printed/ and others
    hotwire/                each foam core's cuts (constructions with foam only)
    cad/                    assembly.step, parts/ (each flown part), and masses.txt (the CAD's masses against the model's)
    feather-sim/            the flight simulator of the tab Fly, if it has been built (sim/build.sh)
    analysis/               the numbers behind the page: the design's own two files, page.json (all that the page draws),
                            tables as CSV, and avl/ (AVL and XFLR5 files)

The CAD and drawings are `feather.cad.package`'s, the analyses `make_explorer.analyze_one`'s, and the page is
explorer/package.html in explorer/page.html's frame, with the scripts explorer/app.js, viewer.js and package.js. `--page-only` writes index.html again
from the analysis/page.json of a package already made, for work on the page itself.
"""

import copy
import argparse
import base64
import contextlib
import csv
import dataclasses
import functools
import hashlib
import json
import re
import shutil
import tempfile
import time
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np

import make_explorer as explorer

ROOT = Path(__file__).parent
PRINTED = "print"
PICTURE = "feather.jpg"  # The airplane's, on the Summary and on links to the page, if the folder has it (make_site.py)
SITE = "https://peterdsharpe.github.io/Feather-RC-Glider/"  # Where make_site.py's copy of a package is published
# What the 3D view says of a part, by its "group/name" in the CAD, the first that matches: the group it is shown and hidden with, and the assembly it
# belongs to ("wing", "boom", "pod" or "tail"), which a view goes to and which comes apart together (`_exploded`). A part that none matches is an error
SCREWS = "Screws, inserts and elastic"
IN_VIEW = [
    (r"film/", "Film", "wing"),
    (r"dbox/", "D-box sheets", "wing"),
    (r"(core|skin)/", "Foam and skins", "wing"),
    (r"(rib|riblet|rib_cap)/", "Ribs and riblets", "wing"),
    (r"(spar_cap|web|brace|le_strip|te_strip)/", "Spar, leading and trailing edge", "wing"),
    (r"(vtail_panel|vtail_skin|vtail_strap|hinge)/", "V-tail", "tail"),
    (r"(boom|linkage)/", "Boom and pushrods", "boom"),
    (r"printed/root_block", "Printed parts", "wing"),
    (r"printed/(wing_mount|pushrod_guide)", "Printed parts", "boom"),
    (r"printed/vtail_", "Printed parts", "tail"),
    (r"printed/pod_|fastening/(belly_glass|hatch_)", "Pod shell", "pod"),
    (r"printed/(motor|avionics|battery)_", "Printed parts", "pod"),
    (r"fastening/wing_screw", SCREWS, "wing"),
    (r"fastening/wing_insert", SCREWS, "boom"),
    (r"fastening/(battery_velcro|cell_tongue)", "Motor, battery and electronics", "pod"),
    (r"fastening/|bought/motor_bolts", SCREWS, "pod"),
    (r"(bought|propeller|wiring)/", "Motor, battery and electronics", "pod"),
]
# What a part looks like there (`LOOKS` of explorer/viewer.js), by its material
LOOKS = {
    "balsa": "balsa", "carbon": "carbon", "7075-T6 aluminium": "aluminium", "carbon_tissue": "carbon", "mylar": "film", "tape": "film", "glass": "glass",
    "LW-PLA": "foamed print", "LW-ASA": "foamed print", "PLA": "print", "PETG": "print", "motor": "aluminium", "steel": "steel", "music wire": "steel", "brass": "brass",
    "nylon": "plastic", "plastic": "plastic", "bought": "plastic", "electronics": "board", "LiPo": "cell", "rubber": "rubber", "elastic": "rubber", "soft foam": "soft foam",
    "hook and loop": "soft foam", "plug": "plastic", "wire": "wire", "rohacell": "foam", "EPS": "foam", "XPS": "foam",
}


def in_view(part) -> tuple:
    """(group, place, look) of a part in the 3D view."""
    found = next((q[1:] for q in IN_VIEW if re.match(q[0], f"{part.group}/{part.name}")), None)
    if found is None or part.material not in LOOKS:
        raise ValueError(f"The 3D view does not know {part.group}/{part.name}, of {part.material}: add it to IN_VIEW or LOOKS in {__name__}")
    # (The belly's glass is one clear ply: what shows is the shell under it)
    return *found, "film" if part.group == "film" else LOOKS["LW-PLA"] if part.name == "belly_glass" else LOOKS[part.material]


##### The 3D view: the CAD's own parts, as light meshes


def _kept(points, tolerance: float) -> list:
    """The indices of an open polyline's points less those within `tolerance` of the line through those kept (Douglas-Peucker)."""
    points = np.asarray(points, dtype=float)
    out, spans = {0, len(points) - 1}, [(0, len(points) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        chord, off = points[b] - points[a], points[a + 1 : b] - points[a]
        length = np.linalg.norm(chord)
        if length > 1e-9:
            off = off - np.outer(off @ chord, chord) / length**2
        distance = np.linalg.norm(off, axis=1)
        i = int(np.argmax(distance))
        if distance[i] > tolerance:
            out.add(a + 1 + i)
            spans += [(a, a + 1 + i), (a + 1 + i, b)]
    return sorted(out)


def _simplified(points, tolerance: float):
    """A closed polygon [mm] less the points within `tolerance` of the line through those kept."""
    points = np.asarray(points, dtype=float)
    far = int(np.argmax(np.linalg.norm(points - points[0], axis=1)))
    index = _kept(points[: far + 1], tolerance)[:-1] + [far + k for k in _kept(np.vstack([points[far:], points[:1]]), tolerance)[:-1]]
    return points[index] if len(index) >= 3 else points


def _tube(rings, closed: bool, caps: bool):
    """(points, triangles) between the `rings` of points (n, m, 3), each ring `closed` or an open row; `caps` close the ends, but
    for a loop, whose last ring is its first."""
    n, m = rings.shape[:2]
    i, j = (q.ravel() for q in np.meshgrid(np.arange(n - 1), np.arange(m if closed else m - 1), indexing="ij"))
    k = (j + 1) % m
    a, b, c, e = i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j
    points, faces = [rings.reshape(-1, 3)], [np.stack([a, b, c], axis=1), np.stack([a, c, e], axis=1)]
    first, last = rings[1].mean(axis=0) - rings[0].mean(axis=0), rings[-1].mean(axis=0) - rings[-2].mean(axis=0)
    if closed and np.cross(rings[0], np.roll(rings[0], -1, axis=0)).sum(axis=0) @ first < 0:  # Its faces outward
        faces = [q[:, ::-1] for q in faces]
    if caps:
        import cadquery as cq

        start = n * m
        for ring, outward in ((rings[0], -first), (rings[-1], last)):
            wire = cq.Wire.makePolygon([cq.Vector(*q) for q in ring[np.append(True, np.linalg.norm(np.diff(ring, axis=0), axis=1) > 1e-6)]], close=True)
            vertices, cap = cq.Face.makeFromWires(wire).tessellate(1.0)
            vertices, cap = np.array([v.toTuple() for v in vertices]), np.array(cap, dtype=int)
            normal = np.cross(vertices[cap[:, 1]] - vertices[cap[:, 0]], vertices[cap[:, 2]] - vertices[cap[:, 0]]).sum(axis=0)
            points.append(vertices)
            faces.append((cap if normal @ outward > 0 else cap[:, ::-1]) + start)
            start += len(vertices)
    return np.vstack(points), np.vstack(faces)


def _swept(part):
    """(points, triangles) [mm] of a `StockPart`, in its frame: its section along its path, mitred where the path bends."""
    path = np.asarray(part.path, dtype=float)
    keep = np.append(True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6)  # No point twice
    keep[-1] = True
    heights = np.full(len(path), part.section[-1]) if part.heights is None else np.asarray(part.heights, dtype=float)
    ups = np.tile([0.0, 0.0, 1.0], (len(path), 1)) if part.up is None else np.asarray(part.up, dtype=float)
    path, heights, ups = path[keep], heights[keep], ups[keep]
    some = _kept(np.hstack([path, heights[:, None], 5 * ups]), 0.02)
    path, heights, ups = path[some], heights[some], ups[some]
    steps = np.diff(path, axis=0)
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    loop = np.linalg.norm(path[-1] - path[0]) < 1e-6  # As a rubber band: its last piece meets its first
    before, after = np.vstack([steps[-1:] if loop else steps[:1], steps]), np.vstack([steps, steps[:1] if loop else steps[-1:]])
    cut = before + after  # The normals of the planes that the pieces meet in
    turned_back = np.linalg.norm(cut, axis=1) < 0.2
    cut[turned_back] = after[turned_back]
    if part.ends is not None:
        cut[[0, -1]] = part.ends
    rings, rings_up = [], np.zeros(3)
    for k, (p, up, h) in enumerate(zip(path, ups, heights)):
        d = before[k]
        if np.linalg.norm(np.cross(up, d)) < 1e-6:  # Any normal there, as `assembly.stock_shape`; the last one's, if it has one
            up = rings_up if k else np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        up = up - (up @ d) * d
        up /= np.linalg.norm(up)
        up = -up if k and up @ rings_up < 0 else up  # Half a turn leaves the section as it is, and the piece untwisted
        side = np.cross(up, d)
        if len(part.section) == 1:
            angle = np.linspace(0, 2 * np.pi, 20, endpoint=False)
            ring = part.section[0] / 2 * (np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * up)
        else:
            ring = np.array([a * part.section[0] / 2 * side + b * h / 2 * up for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        ring = ring - np.outer(ring @ cut[k] / (d @ cut[k]), d) if abs(d @ cut[k]) > 0.2 else ring
        rings.append(p + ring)
        # The section's height direction carried round the bend, for a path that turns onto it
        rings_up = up - (up @ after[k]) * after[k] if np.linalg.norm(np.cross(up, after[k])) > 1e-6 else -d
    if loop:
        rings[-1] = min((np.roll(rings[0], k, axis=0) for k in (0, len(rings[0]) // 2)), key=lambda ring: np.linalg.norm(ring - rings[-1]))
    return _tube(np.array(rings), closed=True, caps=not loop)


def _without_tabs(part):
    """A rib without its jig tabs, as it flies: cut along its `marks`."""
    outline = np.asarray(part.outline, dtype=float)
    for mark in part.marks:
        tab = (outline[:, 0] > mark[0, 0] - 1e-6) & (outline[:, 0] < mark[-1, 0] + 1e-6) & (outline[:, 1] < np.interp(outline[:, 0], *mark.T) - 1e-4)
        if tab.any() and not tab.all():
            start = int(np.argmax(tab & ~np.roll(tab, 1)))
            outline, tab = np.roll(outline, -start, axis=0), np.roll(tab, -start)
            outline = np.vstack([mark, outline[~tab]])  # The outline runs counterclockwise, so aft along the lower edge
    return dataclasses.replace(part, outline=outline)


def part_mesh(params: dict, part, tolerance: float = 0.02, angle: float = 0.22):
    """(points [mm, airplane's frame], triangles) of a part, the right half's if it has a mirrored twin: formed sheets from their
    sections and stock from its path, and the rest tessellated from the CAD's shape to `tolerance` [mm] and `angle` [rad]."""
    from feather.cad import assembly
    from feather.cad.parts import FlatPart, StockPart

    if isinstance(part, FlatPart) and part.formed is not None and part.group != "brace":  # (The brace: two filed faces, by its shape below)
        rows = np.array(part.formed, dtype=float)
        solid = part.group != "film"  # As `builtup.formed_shape`: closed sections of a sheet, or a film's surface
        across = sorted({k for row in (rows[0], rows[len(rows) // 2], rows[-1]) for k in _kept(row, tolerance)})
        if solid and np.allclose(rows[:, 0], rows[:, -1]):
            across = across[:-1]
        along = sorted({k for j in across[:: max(1, len(across) // 8)] for k in _kept(rows[:, j], tolerance)})
        points, faces = _tube(rows[np.ix_(along, across)], closed=solid, caps=solid)
    elif isinstance(part, StockPart):
        points, faces = _swept(part)
    else:
        if isinstance(part, FlatPart) and part.formed is None:
            part = _without_tabs(part) if part.group == "rib" else part
            part = dataclasses.replace(part, outline=_simplified(part.outline, tolerance), holes=[_simplified(q, tolerance) for q in part.holes])
        shape, points, faces = assembly.part_shape(part).copy(), [], []  # (A copy: without the finer mesh it may have)
        for solid in shape.Solids() or [shape]:  # One by one: a face that two of them share is in the shape once, and each needs its own to close
            vertices, triangles = solid.tessellate(tolerance, angle)
            faces.append(np.array(triangles, dtype=int) + sum(len(q) for q in points))
            points.append(np.array([v.toTuple() for v in vertices]))
        points, faces = np.vstack(points), np.vstack(faces)
    if part.frame == "wing_half":  # As `assembly.placed`: turned about the root's leading edge by the dihedral
        points = points @ _dihedral(params)
    return points, faces


def _dihedral(params: dict):
    c, s = np.cos(np.radians(params["wing_dihedral"])), np.sin(np.radians(params["wing_dihedral"]))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def _grain(params: dict, part) -> list | None:
    """The direction of a wooden part's grain in the airplane's frame: a unit vector, or None."""
    path = getattr(part, "path", None)
    if path is not None:
        grain = np.asarray(path[-1], dtype=float) - path[0]
    elif getattr(part, "formed", None) is not None:
        grain = np.asarray(part.formed[-1][0], dtype=float) - part.formed[0][0]
    elif getattr(part, "grain", None) is not None and part.placement is not None:
        grain = np.asarray(part.placement, dtype=float)[:3, :2] @ np.asarray(part.grain, dtype=float)
    else:
        return None
    grain = grain @ _dihedral(params) if part.frame == "wing_half" else grain
    return (grain / max(np.linalg.norm(grain), 1e-9)).round(4).tolist()


def _first(parts: list, k: int) -> int:
    """The index of the first of the parts named as part `k`: the same part in its first state (`cad_mesh`)."""
    return next(q for q, part in enumerate(parts) if part.name == parts[k].name)


def _exploded(parts: list, meshes: list, places: list, gap: float = 14.0) -> list:
    """How far each part moves in the exploded view [mm], in the airplane's frame: the pod's come apart along z, the outermost
    farthest, and its motor and propeller forward; the wing's lift off in layers; the tail's part across their panels."""
    boxes = [np.array([points.min(axis=0), points.max(axis=0)]) for points, _ in meshes]
    move = np.zeros((len(parts), 3))
    boom = next((k for k, p in enumerate(parts) if p.group == "boom"), None)
    axis_z = 0.0 if boom is None else float(boxes[boom][:, 2].mean())
    pod = [k for k, q in enumerate(places) if q == "pod"]
    ahead = [k for k in pod if parts[k].group == "propeller" or parts[k].name.startswith(("motor", "blade_elastic"))]
    front = min((boxes[k][0, 0] for k in pod if k not in ahead), default=0.0)
    first = {}  # A part in several states moves as in its first
    for k in sorted(ahead, key=lambda k: -boxes[k][:, 0].mean()):
        if first.setdefault(parts[k].name, _first(parts, k)) == k:
            move[k, 0] = min(front - gap - boxes[k][1, 0], 0.0)
            if not any(parts[q].name != parts[k].name and np.allclose(boxes[q][:, 0], boxes[k][:, 0], atol=0.5) and not move[q, 0] for q in ahead):  # Of a pair, the second
                front = boxes[k][0, 0] + move[k, 0]
    for k in ahead:
        move[k] = move[_first(parts, k)]
    for up in (1, -1):
        edge = 1 if up > 0 else 0
        placed = [] if boom is None else [(boxes[boom], 0.0)]
        for k in sorted((k for k in pod if k not in ahead and (boxes[k][:, 2].mean() >= axis_z) == (up > 0)), key=lambda k: up * boxes[k][edge, 2]):
            box = boxes[k]
            under = [up * (q[edge, 2] + dz) for q, dz in placed if q[0, 0] < box[1, 0] and q[1, 0] > box[0, 0]]
            dz = up * max(max(under, default=-np.inf) + gap - up * box[1 - edge, 2], 0.0)
            move[k, 2] = dz
            placed.append((box, dz))
        if up > 0:
            top = max(q[1, 2] + dz for q, dz in placed) if placed else 0.0
    layers = dict(film=(0, 95), dbox=(-45, 60), riblet=(-25, 30), rib_cap=(0, 16), skin=(0, 40), fastening=(0, 80), printed=(0, -25))  # (The screws, and the block they go through)
    for k, part in enumerate(parts):
        if places[k] == "wing":
            aft, off = layers.get(part.group, (0, 0))
            aft = -25 if part.group == "le_strip" else 25 if part.group == "te_strip" or part.name.startswith("te_") else aft
            below = "bottom" in part.name or "joint" in part.name
            move[k] = (aft, 0, max(top, 0) + 55 + (-0.75 * off if below else off))
    for side in (1, -1):
        mine = [k for k, q in enumerate(places) if q == "tail" and side * boxes[k][:, 1].mean() > 2]
        panels = [k for k in mine if parts[k].group == "vtail_panel"]
        if not panels:
            continue
        points = np.vstack([meshes[k][0] for k in panels])
        center = points.mean(axis=0)
        normal = np.linalg.svd(points - center, full_matrices=False)[2][2]
        for k in mine:
            c = meshes[k][0].mean(axis=0)
            far = 0 if k in panels else 28 if parts[k].group == "vtail_skin" else 48
            move[k] = far * np.sign((c - center) @ normal) * normal
            if "ruddervator" in parts[k].name or "horn" in parts[k].name:
                move[k, 0] += 30
            elif parts[k].group == "hinge":
                move[k, 0] += 15
    for k, q in enumerate(places):
        if q == "tail" and not np.any(move[k]) and parts[k].group == "printed":
            move[k] = (0, 0, -40)
    return move


def with_folded_blades(params: dict, parts: list) -> list:
    """`parts`, for the 3-D view alone, with a folding propeller's blades in both states: "open" as they are, and "folded" back along
    the pod (`feather.cad.pod.folded_blades`). Not for the bill or the masses: the airplane has them once."""
    from feather.cad import pod

    folded = pod.folded_blades(params) if params["folding_propeller"] else {}
    out = []
    for part in parts:
        if part.name in folded:
            part, back = copy.copy(part), copy.copy(part)
            part.state, back.state, back.shape = "open", "folded", folded[part.name]
            out += [part, back]
        else:
            out.append(part)
    return out


def _as_cut(part):
    """A part that something is cut from in its place (`cut_by`), as the solid it is then; any other as it is."""
    from feather.cad import assembly
    from feather.cad.parts import SolidPart

    if getattr(part, "cut_by", None) is None:
        return part
    return SolidPart(name=part.name, group=part.group, material=part.material, density=part.density, shape=assembly.part_shape(part), mirrored_twin=part.mirrored_twin, frame=part.frame)


def cad_mesh(params: dict, parts: list, rows: list = ()) -> dict:
    """The 3D view's data (`make_explorer.pack_mesh`) of the flown `parts`, each its own mesh with what the page says of it; `rows`:
    the bill of materials (`bom.bom_rows`), of which each part gets its row's number. `thin` is how thick a part inside the wing
    is [mm]: its edges show only from near enough. A part with a `state` (a propeller "open" or
    "folded") shows in that state only."""
    from feather.cad import bom

    meshes = [part_mesh(params, _as_cut(part)) for part in parts]
    shown = [in_view(part) for part in parts]
    places = [place for _, place, _ in shown]
    entries = []
    for k, (part, (points, faces), (group, place, look), move) in enumerate(zip(parts, meshes, shown, _exploded(parts, meshes, places))):
        kind, stock, size = bom.describe(parts[_first(parts, k)])
        row = next((k + 1 for k, r in enumerate(rows) if (r["group"], r["kind"], r["material"], r["stock"], r["size_mm"]) == (part.group, kind, part.material, stock, size)
                    and abs(r["mass_each_g"] - 1e3 * part.mass()) < 0.011), None)
        inside = place == "wing" and part.group not in ("film", "dbox", "skin", "core")
        entries.append(dict(
            name=part.name, group=group, place=place, look=look, points=points / 1e3, faces=faces, explode=move / 1e3,
            mirror=part.mirrored_twin, material=part.material, mass=1e3 * float(part.mass()), stock=stock, size=size, row=row,
            count=None if row is None else rows[row - 1]["quantity"], grain=_grain(params, part) if look in ("balsa", "bamboo", "carbon") else None,
            state=getattr(part, "state", None), thin=(getattr(part, "thickness", None) or min(getattr(part, "section", None) or [0]) or None) if inside else None))
    return explorer.pack_mesh(entries)


##### The CAD and the drawings


def make_cad(params: dict, perf: dict, source: str, out: Path, log=print, hands_off: dict | None = None) -> dict:
    """The CAD package (`feather.cad.package`) in the folders of this module's docstring; returns what the page says of
    it: 'sheets' [(file, title)], 'bom', 'totals', 'mesh'."""
    from feather import drawings
    from feather.cad import bom, package

    titles = []
    title_block = drawings.Page.title_block

    def recorded(page, n, total, meta, left=False):  # The sheets' titles, which the package does not return
        titles.append(page.title)
        title_block(page, n, total, meta, left=left)

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        raw = Path(tmp) / "package"
        drawings.Page.title_block = recorded
        try:
            package.build(params, perf, raw, source=source, log=log, hands_off=hands_off)
        finally:
            drawings.Page.title_block = title_block
        (out / "cad").mkdir(parents=True)
        (out / "analysis").mkdir()
        (out / "drawings").mkdir()
        for a, b in {"assembly.step": "cad", "parts": "cad", "masses.txt": "cad", "bom.csv": "bill-of-materials.csv", "printed": PRINTED,
                     "cut": ".", "templates": ".", "jig": ".", "hotwire": ".", "avl": "analysis"}.items():
            if (raw / a).exists():
                shutil.move(raw / a, out / b)
        sheets = sorted((raw / "drawings").glob("*.png"))
        shutil.move(next((raw / "drawings").glob("*.pdf")), out / "drawings" / "drawings.pdf")
        for k, sheet in enumerate(sheets):
            shutil.move(sheet, out / "drawings" / f"sheet_{k + 1:02d}.png")
        about = (raw / "README.txt").read_text().split("What is where:")[0].strip()
    parts, _ = drawings.package_parts(params)
    flown = [p for p in parts if not package.is_tooling(p)]
    rows = bom.bom_rows(parts)
    return dict(
        sheets=[(f"drawings/sheet_{k + 1:02d}.png", title) for k, title in enumerate(titles)],
        bom=rows, stock=bom.stock_to_buy(params, parts), spares=bom.spares(params, parts), totals=drawings.mass_totals(params, parts), mesh=cad_mesh(params, with_folded_blades(params, flown), rows), about=about,
    )


##### What the page says beyond the analyses


ALL_AT_ONCE = "More drag and more mass, all of these at once"
LOW_LIFT = 0.66 / 0.92  # Of NeuralFoil's maximum lift, on an E387 at Re 60,000: measured, over computed (`feather.handling`)
LOW_LIFT_ROW = f"Maximum lift of the wing’s airfoils, −{1 - LOW_LIFT:.0%}"


def what_if(params: dict, perf: dict, min_sink: dict) -> list:
    """What the least sink becomes [m/s] if a number that the design rests on is wrong: the finished airplane glides at its new
    speed of least sink. [(what, value, sink_rate, stall speed [m/s], stall speed in the design turn [m/s] or None)]."""
    from feather import design as d
    from feather import hardware as hw
    from feather.analysis import performance as pf

    start = {k: min_sink[k] for k in ("speed", "alpha", "gamma", "elevator")}

    def flown(mass=None):
        design = d.make_design(params)
        if mass is not None:  # Spread as the airplane's own, the CG kept
            design = dataclasses.replace(design, mass_props_TOGW=design.mass_props_TOGW * (mass / design.mass_props_TOGW.mass))
        stall = pf.stall(design)
        return pf.optimum(design, "min_sink", alpha_max=stall["alpha"], start=start)["sink_rate"], stall["speed"]

    out, kept_drag = [], (hw.exposed_drag_areas, hw.folding_propeller_drag_area, hw.pod_excrescence_drag_area)

    @contextlib.contextmanager
    def small_parts(times):
        """Meanwhile, what stands in the air beside wing, pod and tail has `times` the drag that `feather.hardware` estimates."""
        hw.exposed_drag_areas = {k: times * v for k, v in kept_drag[0].items()}
        hw.folding_propeller_drag_area, hw.pod_excrescence_drag_area = (times * v for v in kept_drag[1:])
        try:
            yield
        finally:
            hw.exposed_drag_areas, hw.folding_propeller_drag_area, hw.pod_excrescence_drag_area = kept_drag

    design = d.make_design(params)
    for drag, max_lift, what, value in ((1.2, 1.0, "Drag of the wing’s airfoils, +20%", "1.2 times what NeuralFoil gives (judged: its error here is not known)"),
                                        (1.0, 0.9, "Maximum lift of the wing’s airfoils, −10%", "0.9 times what NeuralFoil gives (judged, as above)"),
                                        (1.0, LOW_LIFT, LOW_LIFT_ROW, f"{LOW_LIFT:.2f} times what NeuralFoil gives, as was measured on an E387 at a Reynolds number of 60,000: a thicker section than this one")):
        with pf.airfoil_error(params, drag, max_lift):
            sink, stall = flown()
        turn = explorer._stall(design, perf, max_lift).get("turn_stall") if max_lift != 1 and "turn_twist" in perf else None
        out.append((what, value, sink, stall, turn and turn["speed"]))
    small = sum(kept_drag[0].values()) * d.is_2026_construction(params) + kept_drag[1] * bool(params["folding_propeller"]) + kept_drag[2]
    with small_parts(2.0):
        out.append(("Drag of the small parts, twice as much", f"The mounts, horns, pushrods, {'folded propeller, ' if params['folding_propeller'] else ''}and cooling air: {2e4 * small:.1f} cm² of drag area, instead of {1e4 * small:.1f}, "
                    "an estimate by hand", *flown(), None))
    mass = heavy = float(design.mass_props_TOGW.mass)
    for extra in (-3e-3, 5e-3, 10e-3):
        out.append((f"All-up mass {1e3 * extra:+.0f} g", f"{1e3 * (mass + extra):.0f} g", *flown(mass=mass + extra), None))
    kind = params["wing_construction"]
    if kind in ("A", "A'"):
        # As the weighed wing that `feather.hardware` tells of, over the glue and the joint that this design's mass has already
        parts = sum(float(m.mass) for name, m in design.mass_props.items() if name.startswith("wing_"))
        heavy = mass + (1 - hw.wing_glue_fraction[kind]) * parts - hw.wing_joint_mass[kind]
        out.append(("A wing twice as heavy as the sum of its parts", f"{1e3 * heavy:.0f} g all-up. One weighed E-36 free-flight wing of this size came out so (Model Aviation, “Covering Materials for FF”), though it is built for a powered vertical climb",
                    *flown(mass=heavy), None))
    heavy, kept = max(heavy, mass + 10e-3), hw.step_drag_coefficient
    if kind in ("A", "H"):
        try:
            for value, what in ((0.014, "low end of its range"), (0.15, "high end of its range")):
                hw.step_drag_coefficient = value
                out.append((f"Drag of the open bottom's step, {what}", f"{value:g} times the step's depth, instead of {kept:g}", *flown(), None))
        finally:
            hw.step_drag_coefficient = kept
    # Together, as nothing says that only one is wrong
    try:
        hw.step_drag_coefficient = 0.15
        with small_parts(2.0), pf.airfoil_error(params, 1.2):
            out.append((ALL_AT_ONCE, f"The airfoils’ drag +20%, the small parts’ twice, {'the step’s at the high end, ' if kind in ('A', 'H') else ''}and {1e3 * heavy:.0f} g", *flown(mass=heavy), None))
    finally:
        hw.step_drag_coefficient = kept
    return out


def low_lift(rows: list, perf: dict, min_sink: dict | None) -> dict | None:
    """Of `what_if`'s row with the maximum lift that far under NeuralFoil's: the `share` of it that is left, the speeds [m/s] at which the airplane then stalls straight (`stall`) and in the design turn
    (`turn_stall`, None if not computed), and those it flies at, `speed` and `turn_speed`."""
    row = next((r for r in rows if r[0] == LOW_LIFT_ROW), None)
    return row and dict(share=LOW_LIFT, stall=row[3], turn_stall=row[4], speed=min_sink["speed"], turn_speed=perf.get("turn_speed"))


NEWER_MARGIN = 0.08  # The least static margin along the trim curve of designs/feather.json, 0.9 to 2 times the speed of least sink, by AeroSandbox v5 at f5708674 (2027-01-01: `optimize.BODY_FORWARD`)


def balance_moved(design: Path, perf: dict) -> dict | None:
    """Of a design whose body was moved after it was optimized (<design>_solved.json beside it): how far `forward` [m] the CG went with it, what that costs in the glide (`sink` [m/s]) and in the
    turn (`turn_sink`), and the `margin` that a newer AeroSandbox leaves."""
    path = design.with_name(f"{design.stem}_solved.performance.json")
    if not path.exists():
        return None
    solved = json.loads(path.read_text())
    return dict(forward=solved["x_cg"] - perf["x_cg"], sink=perf["sink_rate"] - solved["sink_rate"], turn_sink=perf["turn_sink_rate"] - solved["turn_sink_rate"], margin=NEWER_MARGIN)


def soft_balsa(params: dict, perf: dict, min_sink: dict, share: float = 0.75) -> dict:
    """The wing's 'divergence_speed' [m/s], as `structures.wing_aeroelasticity` has it for the page, with balsa of `share` of the
    shear modulus that the model takes; and 'at_dive_speed', the share with which it is the dive speed itself. The wing diverges
    where the twist that its lift makes, over GJ, less the spar's bend in sweep, over EI, grows by itself: so 1 / V^2 is linear in
    1 / share, through this speed and the one as modeled."""
    from feather import design as d
    from feather import hardware as hw
    from feather.analysis import structures

    design, condition = d.make_design(params), dict(velocity=min_sink["speed"], alpha=min_sink["alpha"], elevator=min_sink["elevator"])
    softer, as_modeled = structures.divergence_speed(design, condition, balsa=share), 1 / structures.divergence_speed(design, condition) ** 2
    slope = (1 / softer**2 - as_modeled) / (1 / share - 1)
    return dict(share=share, modulus=hw.balsa_shear_modulus, divergence_speed=softer, at_dive_speed=1 / (1 + (1 / perf["dive_speed"] ** 2 - as_modeled) / slope))


def lift_ahead(params: dict, min_sink: dict, by: float = 0.03) -> dict:
    """The wing's 'divergence_speed' [m/s] as `soft_balsa` has it, with its lift `by` [chords] farther ahead of the spar: 3% (judged), as far as the page's own
    static margin moves from speed to speed. The arm it twists the wing by is only from the quarter chord to the spar."""
    from feather import design as d
    from feather.analysis import structures

    condition = dict(velocity=min_sink["speed"], alpha=min_sink["alpha"], elevator=min_sink["elevator"])
    return dict(by=by, arm=params["spar_x_over_c"] - 0.25, divergence_speed=structures.divergence_speed(d.make_design(params), condition, lift_ahead=by))


def pull_up(data: dict) -> dict | None:
    """What limits a pull-up: 'members', [dict(name, share, broken)], the parts that carry the lift past the wing's root, each with the share it uses of what it may at the
    ultimate load (with the factors and the margins asked of it), the most used first, and whether it is past its strength; 'limit_load' [g], the one the airplane is
    sized for or, if a part is over, what that part leaves of it; and 'speed' [m/s], up to which full up elevator stays within that (None: not computed)."""
    from feather.analysis import structures

    pk, margins = data["package"], ((data.get("construction") or {}).get("members") or {})
    joint, mount = pk.get("joint"), pk.get("mount")

    def share(*names):
        found = [g for n in names for m in (margins.get("margins") or {}, margins.get("margins_at_cap_ends") or {}) for g in np.ravel(m.get(n, [])) if g is not None]
        return max(((1 - g) / (1 + g) for g in found), default=None)  # (`constructions._margin`'s form)

    members = [(name, s, s > 1) for name, s in (("the spar’s web", share("web_shear_strength", "web_shear_buckling")), ("the spar’s caps", share("cap_compressive_strength", "cap_buckling_on_web"))) if s is not None]
    if joint:
        members += [(f"the root joint’s {what}", joint[f"{key}_asked"] / joint[f"{key}_margin"], joint[f"{key}_margin"] < 1) for what, key in (("plate", "plate"), ("glue", "bond"))]
    if mount:
        members.append(("the wing’s mount", 1 / mount["lift"]["margin"], mount["lift"]["margin"] < 1))
    if not members:
        return None
    members.sort(key=lambda q: -q[1])
    limit = pk["limits"]["n_limit"] / (members[0][1] if members[0][1] > OVER else 1)
    full = (data.get("structure") or {}).get("full_elevator")
    speed = structures.maneuvering_speed(full["speed"], full["load_factor"], limit) if full else np.nan
    return dict(members=[dict(name=n, share=float(s), broken=bool(b)) for n, s, b in members], limit_load=float(limit), speed=float(np.floor(10 * speed + 1e-9) / 10) if np.isfinite(speed) else None)  # As it is printed: a limit is never rounded up


OVER = 1.005  # Of a limit's share: past the optimizer's own tolerance


def unnamed(data: dict) -> list:
    """The optimizer's requirements and the wing's members in `data` that the page's scripts have no words for (`LIMIT` of package.js, `MEMBERS` of app.js): it would show their variables' names."""
    def names(script, table):
        return set(re.findall(r"(\w+): [\[`'(]", re.search(rf"const {table} = \{{(.*?)\n  \}};", (explorer.SOURCE / script).read_text(), re.S)[1]))

    limits, members = names("package.js", "LIMIT"), names("app.js", "MEMBERS")
    asked = [k.removeprefix("multiplier_") for k in data.get("performance") or {} if k.startswith("multiplier_")]
    has = ((data.get("construction") or {}).get("members") or {}).get("margins") or {}
    return sorted({k for k in asked if k not in limits and not (k.startswith("wing_") and k.removeprefix("wing_").removesuffix("_at_cap_ends") in members)} | (set(has) - members))


def film_limits(params: dict, perf: dict) -> dict | None:
    """The tension that shrinking leaves in the film [Pa]: 'assumed', and in 'limits' where each of the wing's limits that rest
    on it is reached, [(member, tension)], those under the assumed one as well as those over it (None: at none up to ten times
    that); 'rib_cap_wrinkling_limit' is that of the limit load, with no factor of safety. 'film' [m]: its thickness. And 'frame', to
    measure it on (`feather.drawings.sequence.film_frame`)."""
    from scipy.optimize import brentq

    from feather import constructions
    from feather import design as d
    from feather import hardware as hw
    from feather.analysis import structures
    from feather.drawings import sequence

    if params["wing_construction"] not in ("A", "A'", "H"):
        return None
    assumed, design = hw.mylar_shrink_stress, d.make_design(params)

    at_limit = {**perf, "aft_moment_ultimate": np.array(perf["aft_moment_ultimate"], dtype=float) / hw.ultimate_factor}

    def margin(member, stress):
        hw.mylar_shrink_stress = stress
        name = member.removesuffix("_limit")
        return float(np.min(structures.construction_margins(design, perf if name == member else at_limit)["margins"][name]))

    limits = []
    try:
        for member in ("rib_cap_wrinkling", "rib_cap_wrinkling_limit", "te_strip_buckling", "te_strip_tipping", "te_strip_strength", "covering_taut_1g"):
            steps = assumed * np.geomspace(0.01, 10, 61)
            signs = [margin(member, x) > 0 for x in steps]
            change = next((i for i in range(60) if signs[i] != signs[i + 1]), None)
            limits.append((member, None if change is None else brentq(lambda x: margin(member, x), steps[change], steps[change + 1], xtol=1e3)))
    finally:
        hw.mylar_shrink_stress = assumed
    return dict(assumed=assumed, film=constructions.settings_of(params).mylar, limits=limits, frame=sequence.film_frame(params))


def build_twist(params: dict, min_sink: dict) -> dict:
    """What the wing built with a twist it should not have costs at least sink (`min_sink`, of `performance.speed_polar`), the
    twist growing in proportion to the distance from the root: 'one_half' [deg at the tip] on one half only is held by
    'rudder' [deg] in a straight glide in 'sideslip' [deg], and 'both' [deg at the tip] on both sinks more by 'sink_more' [m/s],
    nose down (washout), and by 'sink_more_up', nose up, trimmed again at the new speed of least sink.

    One half's twist is half of it on both, and the other half against it from side to side: that is what a roll rate p does
    to the angle of attack, p y / V, so its rolling moment is the damping in roll's at p b / 2V of that half angle. AeroBuildup
    gives the derivatives, and the rudder's over +-2 deg. The bank that holds the sideslip, the wing's further twist in the
    air, and the yawing moment of the unequal halves are left out."""
    from feather import design as d
    from feather import geometry as geo
    from feather.analysis import performance as pf

    one_half, both, step = 0.5, 1.0, 2.0
    trim = pf.optimum(params, "min_sink", alpha_max=min_sink["alpha_max"], start=min_sink)["trim"]
    analysis = pf.analysis(params)
    aero = analysis(airplane=trim.airplane, op_point=trim.op_point).run_with_stability_derivatives()
    airplane = trim.airplane.with_control_deflections(deflections_deg={**trim.deflections_deg, "Rudder": step})
    airplane.xyz_ref = trim.airplane.xyz_ref
    turned = analysis(airplane=airplane, op_point=trim.op_point).run()
    # Per degree of sideslip and of rudder: no rolling moment but the twist's, no yawing moment
    moments = np.array([[float(aero[k]) * np.pi / 180, float(turned[c]) / step] for k, c in (("Clb", "Cl"), ("Cnb", "Cn"))])
    sideslip, rudder = np.linalg.solve(moments, [-float(aero["Clp"]) * np.radians(one_half / 2), 0.0])

    def more(tip):
        twisted = {**params, "wing_twists": (np.asarray(params["wing_twists"]) + tip * np.asarray(geo.wing_breaks(params))).tolist()}
        return pf.optimum(d.make_design(twisted), "min_sink", alpha_max=min_sink["alpha_max"], start=min_sink)["sink_rate"] - min_sink["sink_rate"]

    return dict(one_half=one_half, rudder=abs(rudder), sideslip=abs(sideslip), both=both, sink_more=more(-both), sink_more_up=more(both))


def more_current(perf: dict, power: dict, extra: float = 0.05) -> dict:
    """What `extra` [A] more from the battery all the time costs, as servos that hold a load draw it: 'minutes' of the time per
    charge (`mission.mission`'s cheapest climbs in `power`, make_explorer's) and 'height' [m] of the climb per charge at full
    throttle (as `feather.design`'s total_ascent)."""
    from feather import hardware as hw
    from feather.analysis import mission as m

    climb = power["cheapest"]
    kept, less = (m.mission(dict(climb, battery_current=climb["battery_current"] + more), perf["sink_rate"], capacity=perf["battery_capacity"],
                            avionics_current=hw.avionics_current + more)["flight_time"][0] for more in (0.0, extra))

    def ascent(more):
        idle = hw.avionics_current + more
        return perf["battery_capacity"] * hw.battery_usable_fraction / ((perf["climb_current"] + idle) / perf["climb_rate"] + idle / perf["sink_rate"])

    return dict(idle=hw.avionics_current, extra=extra, minutes=(kept - less) / 60, height=ascent(0.0) - ascent(extra))


# The tasks that the hours model (`feather.constructions.build`) leaves out of a built-up wing's hours, with the hands-on
# minutes of each: all judged
HOURS_LEFT_OUT = dict(
    servo_test=("Servos: measure stroke, idle current, and what they lift", 45),
    trial_cut=("Trial cut of the smallest pieces, a leading edge, and a rib’s tail", 45),
    trial_joint=("Trial root joint: cut, glue in two goes, and load it", 75),
    trial_rib_joint=("Trial rib joint: glue it, clamp it to a board, and load it", 45),
    trial_tail=("Trial rib tail: glue it, film it, and load it", 45),
    trial_film=("Trial frame of film: shrink it, and measure the strip’s bow", 20),
    braces=("The brace and its dummy: saw, file and fit", 60),
    te_splice=("A splice under a joint of the trailing-edge strip", 5),
    rib_joint=("A joint strip under the bottom spar cap, at each rib: cut, press in, glue", 0.75),
    proof_load=("Proof load of the root joint", 15),
    dope=("Sand and dope the D-box", 25),
    box_twist=("Measure each half's D-box in twist, under a weight", 20),
    rib=("A second root rib: the estimate above counts only one", None),  # Its own minutes in the model
)


def hours_left_out(construction: dict, bom: list) -> list:
    """[(what, count, minutes each)] of what the hours of a built-up wing (`make_explorer._construction`) leave out."""
    if construction["construction"] not in ("A", "A'"):
        return []
    hours = construction["hours"]
    rib = sum(hours["minutes"][task][0] * n for task, n in (("rib", 1), ("tab_removal", 1), ("rib_cap", 2)))
    ribs = sum(r["quantity"] for r in bom if r["group"] == "rib" and "_tail" in r["parts"]) - hours["counts"]["rib"]
    counts = dict(**{k: sum(r["quantity"] for r in bom if k in r["parts"]) for k in ("te_splice", "rib_joint")}, rib=max(round(ribs), 0))
    rows = [(what, int(counts.get(k, 1)), rib if minutes is None else minutes) for k, (what, minutes) in HOURS_LEFT_OUT.items()]
    return [row for row in rows if row[1]]


def slow_modes(data: dict) -> dict:
    """By air ('polar', 'polar_smooth'), what the slow motions do (`stability.over_speed`): 'grows', one entry of each that
    grows at the speeds the airplane is designed for, and of each that does so at slower ones, and 'at_min_sink'.

    A mode is 'neutral' if it takes more than `Settings.spiral_time_to_double_min` to double or halve. The slow pitching mode is
    the phugoid, a swoop, unless it has no damping ratio: then one of its two roots is real and positive, a 'divergence' in pitch.
    Its 'static_margin' is the least of those speeds', over +-1 deg of angle of attack, and its 'wander' [deg] the most
    (`stability.pitch_wander`), None if the nose does not find a balance again."""
    from feather import design as d

    perf, neutral = data["performance"], np.log(2) / d.Settings().spiral_time_to_double_min
    slowest = 0.995 * min(perf["speed"], *perf["envelope_speeds"])
    fastest = 1.08 * max(perf["envelope_speeds"])  # As the page's charts
    out = {}
    for air, q in (data.get("stability_over_speed") or {}).items():
        def kinds(q, i):  # {mode: growth [1/s]} at a speed
            spiral, slow, damping = (q[k][i] for k in ("spiral_eigenvalue", "phugoid_eigenvalue", "phugoid_damping"))
            pitch = "divergence" if slow is not None and slow > 0 and damping is None else "phugoid"
            return {k: v for k, v in (("spiral", spiral), (pitch, slow)) if v is not None}

        at = [kinds(q, i) for i in range(len(q["speed"]))]
        grows = []
        for below in (False, True):
            for mode in ("spiral", "phugoid", "divergence"):
                found = [i for i, V in enumerate(q["speed"]) if at[i].get(mode, 0) > neutral and (V < slowest) == below and V <= fastest]
                if found:
                    worst = max(found, key=lambda i: at[i][mode])
                    grows.append(dict(mode=mode, below=below, speeds=[q["speed"][i] for i in found], speed=q["speed"][worst], time_to_double=np.log(2) / at[worst][mode],
                                      static_margin=min(q["static_margin"][i] for i in found)))
                    if mode == "divergence":
                        wander = [(q.get("pitch_wander") or [None] * len(q["speed"]))[i] for i in found]
                        grows[-1]["wander"] = None if any(w is None or not np.isfinite(w) for w in wander) else max(wander)
        out[air] = dict(grows=grows)
        least = (data.get("stability_at_min_sink") or {}).get(air)
        if least:
            out[air]["at_min_sink"] = dict(speed=least["speed"][0], modes={
                mode: "neutral" if abs(v) <= neutral else "grows" if v > 0 else "dies out" for mode, v in kinds(least, 0).items()})
    return dict(neutral_time=d.Settings().spiral_time_to_double_min, air=out)


def sizes(paths: list, own: dict, log=print) -> list:
    """The sizes on offer: the designs at `paths` (.json, each with its .performance.json beside it), smallest first, `own` (this
    package's data) among them. The least sink of each is that of `performance.speed_polar`, so of its own page; the rest
    are the optimizer's."""
    from feather import design as d
    from feather.analysis import performance as pf

    rows = []
    for path in map(Path, paths):
        this = path.stem == own["name"]
        perf = own["performance"] if this else json.loads(path.with_name(f"{path.stem}.performance.json").read_text())
        if this:
            sink = own["polar"]["min_sink"]["sink_rate"]
        else:
            log(f"{path.stem}: its least sink, for the table of sizes")
            sink = pf.speed_polar(d.load_params(path))["min_sink"]["sink_rate"]
        dihedral = json.loads(path.read_text()).get("wing_dihedral", 0.0)
        rows.append(dict(name=path.stem, own=this, sink_rate=sink, tip_to_tip=perf["span"] * float(np.cos(np.radians(dihedral))), **{k: perf[k] for k in ("span", "turn_sink_rate", "mass", "total_ascent", "build_hours")}))
    if not any(r["own"] for r in rows):
        raise SystemExit(f"--sizes leaves out this package's own design, {own['name']}")
    return sorted(rows, key=lambda r: r["span"])


def limits(params: dict, settings: dict | None = None) -> dict:
    """The requirements' bounds (`feather.design.Settings`, `feather.hardware`) that the page draws and lists: with
    those that the design's optimization changed (`settings`, its <name>.settings.json, if it has one)."""
    from feather import design as d
    from feather import geometry as geo
    from feather import hardware as hw
    from feather import structure
    from feather.drawings import sequence

    s = d.Settings(**(settings or {}))
    return dict(
        LD_min=s.LD_min, static_margin_min=s.static_margin_min, speed_margin_min=s.speed_margin_min, climb_rate_min=s.climb_rate_min, total_ascent_min=s.total_ascent_min,
        dutch_roll_decay_min=s.dutch_roll_decay_min, turn_deflection_max=s.turn_deflection_max, spiral_time_to_double_min=s.spiral_time_to_double_min, vtail_aspect_ratio_2023=geo.vtail_aspect_ratio_2023, vtail_aspect_ratio_max=s.vtail_aspect_ratio_bounds[1],
        turn_bank_angle=s.turn_bank_angle, stall_progression_min=s.stall_progression_min, turn_sideslip_max=s.turn_sideslip_max, boom_twist_max=s.boom_twist_max,
        trim_deflection_max=s.trim_deflection_max, short_period_damping_min=s.short_period_damping_min,
        dutch_roll_damping_min=s.dutch_roll_damping_min, roll_control_min=s.roll_control_min, confidence_min=s.confidence_min,
        design_confidence_min=s.design_confidence_min, ruddervator_travel=hw.ruddervator_travel, n_ultimate=structure.N_ULTIMATE,
        n_limit=structure.N_LIMIT, cg_tolerance=sequence.CG_TOLERANCE, aeroelastic_margin=structure.AEROELASTIC_MARGIN, divergence_speed_ratio=structure.DIVERGENCE_SPEED_RATIO, step_drag_coefficient=hw.step_drag_coefficient,
        lw_pla_density=hw.lw_pla_density, lw_asa_softens=hw.lw_asa_softens, lw_pla_softens=hw.lw_pla_softens, rib_tail_depth_min=hw.rib_tail_depth_min, leading_edge_radius_min=hw.leading_edge_radius_min, cricut_piece_min=hw.cricut_piece_min, smooth_n_crit=explorer.SMOOTH_N_CRIT,
    )


def joint(params: dict) -> dict | None:
    """The root joint's plate and glue (`feather.cad.builtup`), for the wings that have them; both margins with the fitting factor, and what is asked of each."""
    from feather.cad import builtup

    if not hasattr(builtup, "_brace"):
        return None
    b = {k: float(v) for k, v in builtup._brace(params).items()}
    return dict(b, plate_strength=builtup.BRACE_STRENGTH, bond_strength=builtup.BRACE_BOND_STRENGTH, fitting_factor=builtup.FITTING_FACTOR,
                plate_asked=builtup.BRACE_MARGIN, bond_asked=builtup.BRACE_BOND_MARGIN)


def mount(params: dict, perf: dict) -> dict | None:
    """Of the wing's mount (`feather.cad.wing_mount.margins`): the row with the least margin, 'worst', and the one of the ultimate lift, 'lift'."""
    if params["wing_construction"] not in ("A", "A'"):
        return None
    from feather.cad import wing_mount

    rows = wing_mount.margins(params, perf["dive_speed"])
    return dict(worst=min(rows, key=lambda r: r["margin"]), lift=min((r for r in rows if r["case"] == "lift"), key=lambda r: r["margin"]))


def linkage(params: dict, perf: dict) -> dict:
    """What the pushrods and their servos carry (`feather.cad.tail.pushrod_loads`), and the least margin of the straps that hold the tail (`strap_margins`)."""
    from feather.cad import tail

    straps = tail.strap_margins(params, perf["dive_speed"])
    loads = {k: float(v) for k, v in tail.pushrod_loads(params, perf).items()}
    return loads | dict(
        test=tail.servo_test_load(params, perf),
        needed_stroke=float(sum(tail.rod_travel(params, 0.0))), strap_margin=min(float(v) for c in straps["cases"].values() for k, v in c.items() if k not in ("tension", "peel")),
        knock_force=float(straps["knock_force"]))


def other_wings(paths: list, note: str = "") -> dict:
    """The designs at `paths` (.json, each with its .performance.json beside it) that the page sets beside one another, in
    their order: one of this design's own construction and the other wings of its round. `note`: what to know of them."""
    rows = []
    for path in map(Path, paths):
        perf = json.loads(path.with_name(f"{path.stem}.performance.json").read_text())
        rows.append(dict(name=path.stem, construction=json.loads(path.read_text())["wing_construction"],
                         **{k: perf[k] for k in ("sink_rate", "turn_sink_rate", "mass", "build_hours")}))
    return dict(designs=rows, note=note)


##### The folder


SIMULATOR = Path(__file__).parent / "sim"
SIMULATOR_PAGE = ("controls", "instruments", "sound", "lessons", "flight", "sheets", "forces")  # Of sim/page, in the order they need one another
SCRIPT_BYTES = 6_000_000  # The most that one of its scripts carries: the page tells how far it is after each
FOLDERS = {
    "index.html": "the design on one page: open this first",
    "bill-of-materials.csv": "every part, with what to buy or cut it from",
    "drawings": "the drawing package: drawings.pdf, and each sheet as a picture",
    "cut": "balsa mats for the Cricut: SVG, DXF, a picture and a legend of each",
    PRINTED: "3D-printed parts of the airplane (STL, on the bed as printed)",
    "templates": "hand-cut parts full size (SVG, DXF); board_plan.pdf is the building board's plan",
    "jig": "the building jig's parts (printed/: STL)",
    "hotwire": "the foam cores' cuts (CSV)",
    "cad": "the airplane (assembly) and each flown part (parts), as STEP, and masses.txt (the CAD's masses against the model's)",
    "feather-sim": "the flight simulator of the page's tab Fly",
    "design-review.pdf": "the page's design tabs as one document: why the airplane is as it is, and the numbers to check it with",
    "analysis": "the numbers behind the page (JSON, CSV), the design's own two files, and avl (AVL and XFLR5)",
    "LICENSE.txt": "Creative Commons Attribution 4.0: build it, change it, and share it, and name Peter Sharpe. What the simulator loads keeps its own (the page's tab Fly)",
}


def _csv(path: Path, columns: dict) -> None:
    """Columns of equal length as CSV; missing values are empty."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(["" if v is None else v for v in row] for row in zip(*columns.values(), strict=True))


def write_tables(d: dict, out: Path) -> None:
    """The page's main curves and tables as CSV, the units in the columns' names."""
    from feather import hardware as hw

    for key, name in (("polar", "glide_ordinary_air"), ("polar_smooth", "glide_very_smooth_air")):
        q, st = d.get(key), (d.get("stability_over_speed") or {}).get(key)
        if q:
            _csv(out / f"{name}.csv", {
                "speed_m_s": q["speed"], "sink_rate_m_s": q["sink_rate"], "L_over_D": q["LD"], "CL": q["CL"], "alpha_deg": q["alpha"],
                "elevator_deg": q["elevator"], "neuralfoil_confidence": q["confidence"],
                **({k: v for k, v in st.items() if k != "speed" and not isinstance(v, dict)} if st else {}),
            })
        if q and st and "roots" in st:  # To check the modes with, in other codes
            _csv(out / f"modes_{name.removeprefix('glide_')}.csv", {
                "speed_m_s": st["speed"], "alpha_deg": q["alpha"], "elevator_deg": q["elevator"], "path_angle_deg": q["gamma"],
                **{f"{mode}{'_without_air' if 'without' in key else ''}_{j + 1}_{part}": [v[j][i] for v in values]
                   for key in ("roots", "roots_without_air") for mode, values in st[key].items() for j in range(len(values[0])) for i, part in enumerate(("real_1_s", "imaginary_rad_s"))},
                **{f"{k}_per_rad" if len(k) == 3 and k[-1] in "abpqr" else k: v for k, v in st["derivatives"].items()},
            })
    if (d.get("structure") or {}).get("full_elevator"):
        e = d["structure"]["full_elevator"]
        _csv(out / "full_elevator.csv", {"speed_m_s": e["speed"], "load_factor_g": e["load_factor"]})
    if d.get("circling"):
        c = d["circling"]["midday"]
        thrown = [None if e is None else abs(e) + abs(r) for e, r in zip(c["elevator"], c["rudder"])]  # Of the ruddervator that has both
        _csv(out / "turn.csv", {"bank_deg": c["bank_angle"], "speed_m_s": c["speed"], "sink_rate_m_s": c["sink_rate"], "radius_m": c["radius"],
                                "elevator_deg": c["elevator"], "rudder_deg": c["rudder"], "sideslip_deg": c["sideslip"], "ruddervator_deg": thrown,
                                f"within_the_ruddervators_{hw.ruddervator_travel:g}_deg": [None if t is None else "yes" if t <= hw.ruddervator_travel else "NO" for t in thrown]})
    if d.get("mass"):
        m = d["mass"]["parts"]
        _csv(out / "mass.csv", {"part": [q["name"] for q in m], "mass_g": [1e3 * q["mass"] for q in m],
                                **{f"{a}_mm": [1e3 * q[a] for q in m] for a in "xyz"}})
    if d.get("construction"):
        h, k = d["construction"]["hours"], d["construction"]["members"]
        left = (d.get("package") or {}).get("hours_left_out") or []
        _csv(out / "hours.csv", {"task": [*h["breakdown"], *(what for what, _, _ in left)],
                                 "hours": [*h["breakdown"].values(), *(n * minutes / 60 for _, n, minutes in left)],
                                 "count": [*(h["counts"][t] for t in h["breakdown"]), *(n for _, n, _ in left)],
                                 "minutes_each": [*(h["minutes"][t][0] for t in h["breakdown"]), *(minutes for _, _, minutes in left)],
                                 "in_the_design_s_hours": ["yes"] * len(h["breakdown"]) + ["no"] * len(left)})
        # The optimizer's margins (`constructions._margin`), but caps_fit: the room for the web, of 5% of the chord
        _csv(out / "wing_margins.csv", {"y_m": k["y"], **{name if name == "caps_fit" else f"{name}: (1-u)/(1+u), u the share of the limit used": v if isinstance(v, list) else [v] * len(k["y"]) for name, v in k["margins"].items()}})


def introduction(d: dict) -> str:
    """What it is, in one line: under the page's name, and where a search or a shared link shows it."""
    return f"A {2 * d['geometry']['wing'][-1]['le'][1]:.2f} m, {1e3 * d['mass']['total']:.0f} g electric RC glider, designed for the lowest sink rate"


def _head(title: str, about: str) -> str:
    """The page's title, its icon, and what a shared link shows (addresses in full, as those readers want them)."""
    icon = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><path d='M1 13l15-5 15 5v4l-15-2-15 2zM15 4h2v22h-2zM10 25h12v3H10z' fill='#0b66a8'/></svg>"
    tags = {"og:type": "website", "og:url": SITE, "og:title": title, "og:description": about, "og:image": SITE + PICTURE, "og:image:alt": "The airplane, drawn from its CAD", "twitter:card": "summary_large_image"}
    return "\n".join([f"<title>{escape(title)}</title>", f'<meta name="description" content="{escape(about)}">', '<meta name="author" content="Peter Sharpe">',
                      *(f'<meta property="{k}" content="{escape(v)}">' for k, v in tags.items()), f'<link rel="icon" href="data:image/svg+xml,{quote(icon)}">'])


def simulator(out: Path) -> dict | None:
    """The flight simulator (sim/README.md) as out/feather-sim: the module and each of its files as a script that carries it as text, since a
    page opened from a folder may not fetch. Gives what the page has to know of them; None where the simulator has not been built."""
    module = SIMULATOR / "dist"
    folder = out / "feather-sim"
    if not (module / "app.js").exists():
        if folder.exists():
            raise SystemExit(f"{out} has the flight simulator, and this checkout has not built it, so its page would lose the tab: sim/README.md, or copy sim/assets and sim/dist from where it is built")
        return None
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    page = "".join((SIMULATOR / "page" / f"{name}.js").read_text() for name in SIMULATOR_PAGE)
    # A module of its own to each start, so that a flight that ended leaves no memory behind
    (folder / "page.js").write_text(f"window.featherModule = () => {{\n{(module / 'app.js').read_text()}\nreturn wasm_bindgen;\n}};\n{page}")
    assets = SIMULATOR / "assets"
    names = [str(p.relative_to(assets)) for p in sorted(assets.rglob("*")) if p.is_file() and not p.name.startswith(".")] if assets.is_dir() else []
    parts, whole = [["page", (folder / "page.js").stat().st_size, 1]], hashlib.sha256((folder / "page.js").read_bytes())
    for name, path in [("app.wasm", module / "app_bg.wasm"), *((n, assets / n) for n in names)]:
        data = path.read_bytes()
        whole.update(data)
        pieces = [data[k : k + SCRIPT_BYTES] for k in range(0, len(data), SCRIPT_BYTES)] or [b""]
        for k, piece in enumerate(pieces):
            script = folder / (f"{name}.{k}.js" if len(pieces) > 1 else f"{name}.js")
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text(f"FEATHER_SIM.put({json.dumps(name)},{k},\"{base64.b64encode(piece).decode()}\")")
        parts.append([name, len(data), len(pieces)])
    about = dict(parts=parts, bytes=sum(p[1] for p in parts), version=whole.hexdigest()[:12])
    still, credits = SIMULATOR / "page" / "still.jpg", SIMULATOR / "CREDITS.md"
    if still.exists():
        shutil.copy(still, folder / still.name)
        about["still"] = still.name
    if credits.exists():  # Its paragraphs, whose first words are bold
        about["credits"] = [re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(line)) for line in credits.read_text().splitlines() if line and not line.startswith("#")]
    return about


def write_page(out: Path) -> Path:
    """index.html, from analysis/page.json and the files of the package."""
    import plotly
    from PIL import Image

    data = json.loads((out / "analysis" / "page.json").read_text())
    files = {folder: sorted(str(p.relative_to(out)) for p in (out / folder).rglob("*") if p.is_file())
             for folder in FOLDERS if (out / folder).is_dir()}
    d = data["designs"][data["order"][0]]
    d["package"]["files"] = files
    if d.get("stability_over_speed"):
        d["package"]["slow_modes"] = slow_modes(d)
    d["package"]["folders"] = {k: v for k, v in FOLDERS.items() if (out / k).exists() or k == "index.html"}
    d["package"]["bytes"] = {k: sum((out / f).stat().st_size for f in names) for k, names in files.items()}
    d["package"]["large"] = {f: n for names in files.values() for f in names if (n := (out / f).stat().st_size) > 1e6}
    d["package"]["simulator"] = simulator(out)
    d["package"]["pull_up"] = pull_up(d)
    if names := unnamed(d):
        raise SystemExit(f"The page has no words for {', '.join(names)}: add them to LIMIT in explorer/package.js or MEMBERS in explorer/app.js")
    line = introduction(d)
    d["package"]["picture"] = dict(zip(("src", "width", "height"), (PICTURE, *Image.open(out / PICTURE).size))) if (out / PICTURE).exists() else None
    html = (explorer.SOURCE / "page.html").read_text()
    for mark, text in {
        "<!--BODY-->": (explorer.SOURCE / "package.html").read_text(),
        "<!--HEAD-->": _head("Feather", line),
        "<!--TITLE-->": "Feather",
        "<!--LEAD-->": f'<p class="lead">{line}</p>',
        "/*PLOTLY*/": (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(),
        "/*THREE*/": (explorer.SOURCE / "vendor" / "three.min.js").read_text(),
        "/*VIEWER*/": (explorer.SOURCE / "viewer.js").read_text(),
        "/*DATA*/": "window.FEATHER = " + json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/") + ";",
        "/*APP*/": (explorer.SOURCE / "app.js").read_text(),
        "/*PACKAGE*/": (explorer.SOURCE / "package.js").read_text() + "</script>\n<script>" + "</script>\n<script>".join(q.read_text() for q in sorted((explorer.SOURCE / "review").glob("*.js"))) + "</script>\n<script>" + (SIMULATOR / "page" / "fly.js").read_text(),
        "/*FLY*/": (SIMULATOR / "page" / "page.css").read_text(),
    }.items():
        html = html.replace(mark, text)
    (out / "index.html").write_text(html)
    return out / "index.html"


def make(design: Path, out: Path, others: dict = None, size_paths: list = (), log=functools.partial(print, flush=True)) -> Path:
    """The whole package of the design at `design`, in `out`; `others`: `other_wings`; `size_paths`: of `sizes`."""
    import plotly  # noqa: F401  (The page's charts, at the end: missing, it fails here, before the long part)

    from feather import design as d
    from feather import repairs
    from feather import drawings
    from feather import review
    from feather.drawings import sequence

    if out.exists() and any(out.iterdir()) and not (out / "analysis" / "page.json").exists():
        raise SystemExit(f"{out} exists and is not a design package: give a new folder")
    t0 = time.time()
    params = d.load_params(design)
    perf_path = design.with_name(f"{design.stem}.performance.json")
    perf = json.loads(perf_path.read_text())
    settings_path = design.with_name(f"{design.stem}.settings.json")
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    hands_off_path = design.with_name(f"{design.stem}.hands_off.json")  # The simulator's (hands_off_summary.py)
    hands_off = json.loads(hands_off_path.read_text()) if hands_off_path.exists() else None
    new = out.with_name(out.name + ".partial")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)

    cad = make_cad(params, perf, str(design), new, log=log, hands_off=hands_off)
    log(f"CAD and drawings: {time.time() - t0:.0f} s")
    shutil.copy(design, new / "analysis" / "design.json")
    shutil.copy(perf_path, new / "analysis" / "design.performance.json")
    log(explorer.analyze_one(design, new / "analysis"))
    page = new / "analysis" / f"{design.stem}.json"
    data = json.loads(page.read_text())
    min_sink = (data.get("polar") or {}).get("min_sink")
    about, never, errors = cad.pop("about"), sequence.flight_limits(params, perf), what_if(params, perf, min_sink) if min_sink else []
    data["mesh"] = cad.pop("mesh")
    data["package"] = explorer.jsonable(dict(
        cad, sequence=sequence.build_sequence(params, perf, {title: k + 1 for k, (_, title) in reversed(list(enumerate(cad["sheets"])))}, hands_off), limits=limits(params, settings), joint=joint(params), mount=mount(params, perf), linkage=linkage(params, perf), full_throttle_heat=sequence.full_throttle_heat(params, perf), repairs=repairs.page(params, perf),
        rib_joint=sequence.rib_joint(params, perf) if params["wing_construction"] in ("A", "A'") else None, hands_off=hands_off, first_trim=sequence.first_trim(params, perf, hands_off) if hands_off else None, never={k: never[k] for k in ("divergence", "gentle", "measured")} | dict(speed=never["never"]),
        gust=dict(speed=load["gust_velocity"], load_factor=load["n_gust"], airspeed=load["speed"]) if (load := (data.get("structure") or {}).get("load_factor")) else None,
        handling=repairs.loads(params, perf) if params["wing_construction"] in ("A", "A'") else None,
        what_if=errors, low_lift=low_lift(errors, perf, min_sink), film_limits=film_limits(params, perf),
        soft_balsa=soft_balsa(params, perf, min_sink) if min_sink and params["wing_construction"] in ("A", "A'") else None,
        balance_moved=balance_moved(design, perf), lift_ahead=lift_ahead(params, min_sink) if min_sink and params["wing_construction"] in ("A", "A'") else None, commit=drawings.git_commit(),
        built=time.strftime("%Y-%m-%d"), others=others, sizes=sizes(size_paths, data, log=log) if size_paths else [],
        build_twist=build_twist(params, min_sink) if min_sink else None,
        more_current=more_current(perf, data["power"]) if data.get("power") else None,
        hours_left_out=hours_left_out(data["construction"], cad["bom"]) if data.get("construction") else [],
    ))
    data["review"] = explorer.jsonable(review.collect(params, perf, data))
    page = new / "analysis" / "page.json"
    page.write_text(json.dumps(dict(order=[data["name"]], designs={data["name"]: data}, built=time.strftime("%Y-%m-%d %H:%M")),
                               allow_nan=False, separators=(",", ":")))
    (new / "analysis" / f"{design.stem}.json").unlink()  # All of it is in page.json
    write_tables(data, new / "analysis")
    shutil.copy(Path(__file__).with_name("LICENSE-CC-BY-4.0.txt"), new / "LICENSE.txt")
    write_page(new)
    (new / "README.txt").write_text(about + "\n\nWhat is in this folder:\n" + "".join(
        f"  {k + ('/' if (new / k).is_dir() else ''):24s}{v}\n" for k, v in FOLDERS.items() if (new / k).exists()))
    if out.exists():
        shutil.rmtree(out)
    new.rename(out)
    failed = [k for k, v in data["errors"].items() if v]
    log(f"{out / 'index.html'}: {(time.time() - t0) / 60:.1f} min" + (f"; FAILED analyses: {', '.join(failed)}" if failed else ""))
    return out / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("design", type=Path, help="the design's .json, its .performance.json beside it")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--page-only", action="store_true", help="only write out_dir/index.html again, from its analysis/page.json")
    parser.add_argument("--others", type=Path, nargs="+", default=[], metavar="DESIGN",
                        help="designs to set beside one another: one of this construction, then the other wings of its round")
    parser.add_argument("--others-note", default="", help="what the page says of them")
    parser.add_argument("--sizes", type=Path, nargs="+", default=[], metavar="DESIGN",
                        help="the sizes on offer, this design among them, for a table on Summary")
    args = parser.parse_args()
    others = other_wings(args.others, args.others_note) if args.others else None
    if args.page_only:
        if others or args.sizes:
            page = args.out_dir / "analysis" / "page.json"
            data = json.loads(page.read_text())
            own = data["designs"][data["order"][0]]
            if others:
                own["package"]["others"] = others
            if args.sizes:
                own["package"]["sizes"] = explorer.jsonable(sizes(args.sizes, own))
            page.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
        print(write_page(args.out_dir))
    else:
        make(args.design, args.out_dir, others, args.sizes)
