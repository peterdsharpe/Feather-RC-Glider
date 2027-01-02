"""
The drawing package's detail sheets, large enough to work from: the wing's mount, the root joint, the tail adapter and the
linkage, and a section through the building jig. Each view is of the CAD's own solids (`_draw`: their visible edges, by
OpenCASCADE's hidden-line removal, over a fill), with the dimensions a builder sets by hand.
"""

import textwrap

import cadquery as cq
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb

from feather import design
from feather import geometry as geo
from feather import hardware as hw
from feather import mass
from feather.cad import assembly, builtup, jig, pod, tail, wing_mount
from feather.drawings import sequence

MM = 1e3
FILL = dict(printed="#e8c0a0", boom="#c8c8c8", carbon="#707070", balsa="#e8c98f", wire="#b03030", fastening="#c8a878")
# Views in the airplane's frame: the direction to the viewer and the sheet's x direction
VIEWS = dict(side=((0, -1, 0), (1, 0, 0)), top=((0, 0, 1), (1, 0, 0)), front=((-1, 0, 0), (0, -1, 0)))


def _project(points, view):
    """3-D points on a view's plane: side (x, z), seen from the left; top (x, y), y up the sheet; front (-y, z), seen
    from ahead, so the airplane's right is on the left."""
    p = np.asarray(points, dtype=float)
    to_viewer, right = (np.array(v, dtype=float) for v in VIEWS[view])
    return np.stack([p @ right, p @ np.cross(to_viewer, right)], axis=-1)


def visible_edges(shape, view) -> list:
    """The visible edges of `shape` in `view`, as (N, 2) polylines on its plane [mm]."""
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

    to_viewer, right = VIEWS[view]
    hlr = HLRBRep_Algo()
    hlr.Add(shape.wrapped)
    hlr.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*to_viewer), gp_Dir(*right))))
    hlr.Update()
    hlr.Hide()
    shapes = HLRBRep_HLRToShape(hlr)
    out = []
    for c in (shapes.VCompound(), shapes.OutLineVCompound()):
        if c is None or c.IsNull():
            continue
        BRepLib.BuildCurves3d_s(c)
        for e in cq.Shape.cast(c).Edges():
            out.append(np.array([[v.x, v.y] for v in e.positions(np.linspace(0, 1, 2 if e.geomType() == "LINE" else 40))]))
    return out


def _draw(page, shapes, view, origin, s, zorder=3):
    """Draws [(shape, fill)] in `view`, its (0, 0) at `origin` [in], at `s` [in/mm]; returns the map to the sheet."""
    origin = np.asarray(origin, dtype=float)
    Q = lambda p: origin + s * np.asarray(p, dtype=float)  # noqa: E731
    for shape, fill in shapes:
        verts, tris = shape.tessellate(0.05)
        flat = _project([v.toTuple() for v in verts], view)
        page.ax.add_collection(PolyCollection([Q(flat[list(t)]) for t in tris], facecolors=fill, edgecolors=fill, linewidths=0.2,
                                              zorder=zorder))
    whole = cq.Compound.makeCompound([shape for shape, _ in shapes])
    page.ax.add_collection(LineCollection([Q(e) for e in visible_edges(whole, view)], colors="k", linewidths=0.5, zorder=zorder + 1))
    return Q


def _draw_faceted(page, shapes, view, origin, s, zorder=3):
    """As `_draw`, for shapes of many small faces: the triangles that face the viewer, shaded and drawn from the farthest to the nearest, with lines
    only along outlines and creases of over 25 deg."""
    origin, to_viewer = np.asarray(origin, dtype=float), np.array(VIEWS[view][0], dtype=float)
    Q = lambda p: origin + s * np.asarray(p, dtype=float)  # noqa: E731
    items = []  # (depth, points, face color, edge color, line width)
    for lift, (shape, fill) in enumerate(shapes):  # What lies on another shape comes after it
        verts, tris = shape.tessellate(0.05, 0.3)
        rounded, same = np.unique(np.round([v.toTuple() for v in verts], 3), axis=0, return_inverse=True)
        tris = same.ravel()[np.array(tris)]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
        corners = rounded[tris]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        keep = np.linalg.norm(normal, axis=1) > 1e-9
        tris, corners, normal = tris[keep], corners[keep], normal[keep] / np.linalg.norm(normal[keep], axis=1)[:, None]
        facing = normal @ to_viewer
        edges = {}
        for k, tri in enumerate(tris):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edges.setdefault((min(tri[a], tri[b]), max(tri[a], tri[b])), []).append(k)
        color = np.array(to_rgb(fill))
        pieces = [(c, f) for c, f in zip(corners, facing) if f > 1e-6]
        while pieces:  # Halved until short, so that their middles tell which is nearer
            c, f = pieces.pop()
            sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
            k = int(np.argmax(sides))
            if sides[k] > 3.0:
                middle = (c[k] + c[(k + 1) % 3]) / 2
                pieces += [(np.array([c[k], middle, c[(k + 2) % 3]]), f), (np.array([middle, c[(k + 1) % 3], c[(k + 2) % 3]]), f)]
            else:
                shade = tuple(color * (0.72 + 0.28 * f))
                items.append((float(c.mean(0) @ to_viewer) + 0.6 * lift, Q(_project(c, view)), shade, shade, 0.2))
        for (a, b), ks in edges.items():
            f = facing[ks]
            if f.max() > 1e-6 and (len(ks) < 2 or f.min() <= 1e-6 or normal[ks[0]] @ normal[ks[1]] < np.cos(np.radians(25))):
                ends = np.linspace(rounded[a], rounded[b], 1 + int(np.ceil(np.linalg.norm(rounded[a] - rounded[b]) / 1.5)))
                items += [(float((p + q) @ to_viewer / 2) + 0.6 * lift + 0.35, Q(_project([p, q], view)), "none", "k", 0.5) for p, q in zip(ends, ends[1:])]
    items.sort(key=lambda item: item[0])
    _, points, faces, lines, widths = zip(*items)
    page.ax.add_collection(PolyCollection(points, facecolors=faces, edgecolors=lines, linewidths=widths, capstyle="round", zorder=zorder))
    return Q


def _slab(shape, x0, x1):
    """What of a shape lies between x0 and x1 [mm]."""
    # Solid by solid: of a rod drawn as a compound of straight pieces that touch, the whole's intersection can come out null
    box, near = cq.Solid.makeBox(x1 - x0, 400, 400, cq.Vector(x0, -200, -200)), [(s, s.BoundingBox()) for s in shape.Solids()]
    pieces = [q for s, b in near if b.xmin < x1 and b.xmax > x0 for q in s.intersect(box).Solids()]
    return pieces[0] if len(pieces) == 1 else cq.Compound.makeCompound(pieces)


def _note(page, xy, text, width):
    lines = [ln for t in text for ln in textwrap.wrap(t, width, subsequent_indent="  ")]
    page.text(xy, "\n".join(lines))


def sheet_pod_sections(params, perf, ctx):
    """The pod across: the shell's halves, the tray, the cell on its shelf under the hatch, the plugs in their scoop, and the rods' slots; how it opens; and what it stands."""
    from feather import drawings as dr

    if pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: pod across", dr.TABLOID, "2:1")
    page.heading("The pod across, 2:1, seen from ahead: what the shell holds, and how it opens",
                 "The cell is changed from above, with no tool: the hatch swings over on a hinge of tape, two patches of hook and loop hold the cell on its shelf, and a tab of tape shuts the hatch.\n"
                 "For a repair the shell's top comes off by its one screw; then the shelf, cut free at its four corners, and the brick. Both halves of the shell tuck into the tail cone behind.")
    fills = dict(motor_mount="#d0b0a0", avionics_mount=FILL["printed"], battery_shelf="#c9a46a", pod_shell_bottom="#9fc5e8", pod_shell_top="#b6d7a8", pod_tail_cone="#d9d2e9", pod_hatch="#f9cb9c",
                 boom="#505050", brick="#ffd0d0", battery="#d0d0ff", battery_velcro="#2c9c5a", battery_plug="#808080", hatch_hinge="#b03030", hatch_tab="#b03030", belly_glass="#40a070")
    shapes = {p.name: assembly.part_shape(p) for p in ctx["parts"] if p.name in (*fills, "antenna") or p.name.startswith("pushrod_") and p.group == "linkage"}
    fills.update({k: FILL["wire"] for k in shapes if k == "antenna" or k.startswith("pushrod_")})
    bay, q = pod.battery_bay(params), pod.plug_shape(params).val().BoundingBox()
    x_brick, x_cell, x_plug = pod.tray_range(params)[0] + 1.0, bay["x0"] + 46.0, (q.xmin + q.xmax) / 2
    x_tail, x_tab = sum(pod.tail_cone_range(params)[2:]) / 2, pod.tab_x(params)  # In the rods' holes, and through the hatch's tab
    y_line, z_line = tail.pushrod_paths(params)[1][0][1:]
    xb, zb = pod.boom_radius(params, x_brick), geo.boom_z(params) * MM
    s = 2 / dr.IN
    top = page.top - 1.0
    z_hi, z_lo = float(geo.pod_size(params)["z_top"]) * MM, float(geo.pod_size(params)["z_bottom"]) * MM
    cuts = [("Through the brick and the cell", x_brick, 0.0), ("Through the plugs and the tab", x_tab if q.xmin < x_tab < q.xmax else x_plug, 0.0), ("Through the rods' holes", x_tail, 0.0), ("Open, through the velcro", x_cell, 1.0)]
    for k, (title, x, apart) in enumerate(cuts):
        o = np.array([dr.EDGE + 1.75 + 3.7 * k, top - s * (z_hi + 14)])
        drawn = []
        for name, shape in shapes.items():
            if apart and name == "hatch_hinge":
                continue
            piece = _slab(shape, x - 0.02, x + 0.02)
            if not piece.Solids():
                continue
            piece = pod.open_hatch(params, piece) if apart and name in ("pod_hatch", "hatch_tab") else piece.translate(cq.Vector(0, 0, 9.0 * apart)) if name == "battery" else piece
            drawn.append((piece, fills[name]))
        Q = _draw(page, drawn, "front", o, s)
        page.text(Q([-19, z_hi + 14]) + [0, 0.1], f"{title}, x {x:.1f}", weight="bold")
        if k == 0:
            half = pod.hw.brick_size[1] * MM / 2
            page.dimension(Q([-half, z_lo - 3]), Q([half, z_lo - 3]), -0.1, f"brick {2 * half:.1f}", text_side=1)
            w = float(pod.shell_curves(params, x)[1])
            page.dimension(Q([-w, z_lo - 3]), Q([w, z_lo - 3]), -0.45, f"shell {2 * w:.1f}", text_side=1)
            page.leader(Q([-8, z_lo + 0.1]), Q([-8, z_lo]) + [0.35, -0.95], "glass on the belly's outside, one ply")
        if k == 1:
            half = pod.velcro["width"] / 2 + pod.pocket["room"] + pod.pocket["wall"]
            page.dimension(Q([-half, z_lo - 3]), Q([half, z_lo - 3]), -0.1, f"scoop {2 * half:.1f}", text_side=1)
        if k == 2:
            page.dimension(Q([-y_line, z_lo - 3]), Q([y_line, z_lo - 3]), -0.1, f"rods {2 * y_line:.1f} apart", text_side=1)
    # What the colors are, by swatches
    y = page.bottom + 2.75
    page.text((dr.EDGE, y + 0.3), "Colors", weight="bold")
    for name, text in (("pod_shell_top", "shell, top half: one screw, from above; the hatch's opening in it"), ("pod_shell_bottom", "shell, bottom half: one screw, from below; whole, with the lip"), ("pod_tail_cone", "shell, tail cone: glued on the boom"), ("pod_hatch", "hatch"),
                       ("hatch_tab", "clear tape: the hatch's hinge (left) and its tab (right)"), ("avionics_mount", "avionics mount: the brick's tray, on the boom"), ("battery_shelf", "the cell's shelf, its two pockets, the plugs' scoop behind"), ("brick", "brick"), ("battery", "battery"),
                       ("battery_velcro", "hook and loop"), ("battery_plug", "the two plugs, joined"), ("belly_glass", "glass on the belly, one ply"), ("boom", "boom, a thin tube")):
        page.ax.add_patch(mpatches.Rectangle((dr.EDGE, y - 0.02), 0.22, 0.13, fc=fills[name], ec="k", lw=dr.THIN))
        page.text((dr.EDGE + 0.32, y), text)
        y -= 0.21
    _note(page, (dr.EDGE + 5.4, page.bottom + 3.05), [
        f"- Hatch: x {bay['hatch'][0]:.1f} to {bay['hatch'][1]:.1f}, all above z {bay['sill']:.1f}; round its opening a lip {pod.shell_wall:g} thick, {pod.shell_lip:g} up inside it, {pod.shell_lip_gap:g} of room",
        f"- Hinge: tape {pod.hinge_tape['length']:g} x {pod.hinge_tape['width']:g}; tab {pod.hatch_tab['width']:g} wide at x {x_tab:.1f}, behind the folded blades, on a film that stays on the shell",
        f"- Cell: its front at x {bay['x0']:.1f} always; room for {bay['x1'] - bay['x0']:.0f}; velcro {' and '.join(f'{b - a:.1f}' for a, b in pod.velcro_patches(params))} x {pod.velcro['width']:g}, {geo.pod_velcro * MM:g} high engaged (judged: measure), in pockets ahead of the brick and behind it",
        f"- Parting: level, z {pod.parting_z(params):.1f}; lip on the bottom half ahead of the tray and behind it, as the hatch's",
        f"- Tail cone from x {pod.tail_cone_range(params)[0]:.1f}: both halves reach {pod.tongue:g} into it, {pod.tongue_gap:g} of room; two holes {pod.exit_width:g} wide over the pushrods, z {z_line:.1f}",
        f"- Screws: nylon M2 x {pod.shell_screw['length']:g}, countersunk: top at x {pod.shell_screw_place(params, 1)[0]:.1f}, bottom at x {pod.shell_screw_place(params, -1)[0]:.1f}",
        f"- Antenna: {pod.antenna['length']:g} straight inside the shell's left wall, through two eyes on the shelf, from x {pod.antenna_path(params)[1, 0]:.1f}, z {pod.antenna_path(params)[1, 2]:.1f}",
        f"- Brick: {pod.brick_tape:g} of foam tape under it, {geo.pod_shelf_gap * MM:g} of air over it; boom {2 * xb:.1f} dia there, its axis at z {zb:.1f}; the motor's {(geo.motor_z(params) - geo.boom_z(params)) * MM:g} over it"], 74)
    x_t, y_t = dr.EDGE + 10.6, page.bottom + 3.05
    hit = wing_mount.nose_strike
    page.text((x_t, y_t), f"What it stands (stopped from {hit['speed']:g} m/s in {hit['stop'] * MM:g} mm, judged; mean loads)", weight="bold")
    rows = [f"{'case':20s} {'part':60s} {'load':>5s} {'holds':>5s} {'margin':>6s}"]
    rows += [f"{r['case']:20s} {r['part']:60s} {r['load']:5.1f} {r['strength']:5.1f} {np.floor(10 * r['margin']) / 10:6.1f}" for r in pod.margins(params)]
    page.text((x_t, y_t - 0.18), "\n".join(rows), size=dr.FONT - 1.5, va="top")
    return [page]


MOUNTS = (  # The wing mounts that were weighed (2026-12-30, on the 1.43 m wing A; less the fin that each had for a grip): what, grams, drag area [cm^2], seconds to take the wing off, what a crash breaks first
    ("two nylon screws through a block at the spar (chosen)", "2.7 g", "0.5", "20", "a tip caught: the M2 screw"),
    ("one M3 screw, a 2 mm pin in front", "2.6 g", "0.5", "15", "as above, the pin; but nose-up loads 4 times the pull on the one screw"),
    ("band, from hooks at the spar", "2.3 g", "1.4", "10", "nothing: it gives; but the wing shifts on its seat, and no fixed incidence"),
)


def sheet_wing_mount(params, perf, ctx):
    from feather import drawings as dr

    if pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: wing mount", dr.TABLOID, "2:1; plan 1:1")
    page.heading("Wing mount: a pylon that takes the wing at its spar by two nylon screws, slides on the boom until it is glued, and is where a hand holds it",
                 "Printed, LW-ASA. x aft from the root's leading edge, z up.\n"
                 + "\n".join(textwrap.wrap(sequence.balance_text(params) + ".", 200)))
    by = {p.name: p for p in ctx["parts"]}
    mount = by["wing_mount"].shape.val()
    m = wing_mount.layout(params)
    zb = geo.boom_z(params) * MM
    fills = dict(root_block="#9db8d6", dihedral_brace="#e2e6ea", wing_screw_front="#f4f4f4", wing_screw_rear="#f4f4f4", wing_insert_front="#d8b13a", wing_insert_rear="#d8b13a")
    inner = {k: assembly.part_shape(by[k]) for k in fills}
    boom = _slab(pod.boom(params), 0.0, m["x_tail"] + 4)

    def cut(shape, y0=0.0):  # What lies beyond the plane of symmetry, seen from the left
        return shape.intersect(cq.Solid.makeBox(400, 100, 200, cq.Vector(-100, y0, -100)))

    # The cut in the plane of symmetry
    s2 = 2 / dr.IN
    o = np.array([dr.EDGE + 1.15, page.top - 2.4])
    root = dr.wing.section(params, 0.0)
    keep = root[0] < m["x_tail"] + 4
    Q = lambda p: o + s2 * np.asarray(p, dtype=float)  # noqa: E731
    page.polygon(Q(np.concatenate([np.stack([root[0], root[2]], 1)[keep], np.stack([root[0], root[1]], 1)[keep][::-1]])), lw=dr.THIN * 1.5, fill="#f4e8cc", zorder=2)
    _draw(page, [(cut(boom), FILL["boom"]), (cut(mount), FILL["printed"]), *[(cut(inner[k]), fills[k]) for k in fills]], "side", o, s2)
    page.text((dr.EDGE, Q([0, 17])[1]), "Cut in the plane of symmetry, 2:1, with the wing's root section and its block (blue), brace (light grey) and inserts (brass)", weight="bold")
    x0, x1, z0, z1 = m["hold"]
    z_low = zb - m["r_out"]
    page.polygon(Q([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]), lw=dr.THIN * 2, fill="none", zorder=8)
    page.ax.patches[-1].set_linestyle((0, (4, 2)))
    page.leader(Q([x0 + 5, z0 + 2]), Q([m["x_front"] + 2, z_low - 5]), "HOLD HERE: thumb and finger on the flat sides (dashed)")
    for k in ("front", "rear"):
        n = wing_mount.screws[k]
        page.leader(Q([m[f"x_{k}"], m["z_head"][k]]), Q([m[f"x_{k}"] - 8, 16]), f"M{n['d']:g} x {m['length'][k]:g} nylon, head flush")
    zd = z_low - 9
    for k, (x, text) in enumerate(((m["x_front"], "front screw"), (m["x_rear"], "rear screw"), (m["x_spar"], "spar"), (m["x_tail"], "pylon's tail"))):
        page.dimension(Q([0, zd]), Q([x, zd]), -0.12 - 0.22 * k, f"{text} {x:.1f}", text_side=1)
        page.line([Q([x, m["z_seat"]["rear"]]), Q([x, zd - 2])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.dimension(Q([-3, zb]), Q([-3, 0]), 0.2, f"boom axis {-zb:.1f}")
    # Plan
    s1 = 1 / dr.IN
    o2 = np.array([dr.EDGE + 10.2, page.bottom + 1.42])
    P = _draw(page, [(boom, FILL["boom"]), (mount, FILL["printed"])], "top", o2, s1)
    P2 = _draw(page, [(inner["root_block"], fills["root_block"])], "top", o2 - [0, 0.9], s1)
    page.text(P([0, 11]), "The pylon from above, 1:1", weight="bold")
    page.text(P2([0, 11]), "The block from above, 1:1", weight="bold")
    # Sections across, from ahead: a row under the dimensions, its titles in one line above it, as large as fits
    sections = []
    for name, x in (("Front screw", m["x_front"]), ("Between, the block open", (m["x_front"] + m["x_rear"]) / 2), ("Rear screw", m["x_rear"]), ("Where it is held", x1 - 8)):
        slices = [(_slab(q, x, x + 1.0), c) for q, c in [(boom, FILL["boom"]), (mount, FILL["printed"]), *[(inner[n], fills[n]) for n in fills]]
                  if q.BoundingBox().xmin < x + 1 and q.BoundingBox().xmax > x]
        sections.append((name, x, slices))
    boxes = [q.BoundingBox() for _, _, slices in sections for q, _ in slices if q.Solids()]
    y3 = Q([0, zd])[1] - 0.12 - 0.22 * 3 - 0.4
    n3, s3 = dr._enlarge((1, max(q.zmax for q in boxes) - min(q.zmin for q in boxes)), (9.0, min(y3 - 0.12 - dr.EDGE, 42 * s2)))
    for k, (name, x, slices) in enumerate(sections):
        _draw(page, slices, "front", np.array([dr.EDGE + 1.1 + 2.3 * k, y3 - 0.12 - s3 * max(q.zmax for q in boxes)]), s3)
        page.text((dr.EDGE + 1.1 + 2.3 * k, y3), f"{name}, x {x:.0f}, {n3:g}:1", weight="bold", ha="center")
    # What it holds
    x_t, y_t = max(dr.EDGE + 9.75, Q([m["x_tail"] + 4, 0])[0] + 0.15), page.top - 1.05  # Behind the boom's end
    page.text((x_t, y_t), "What it is sized for, and what each part holds (ultimate loads, times 1.15 for a fitting)", weight="bold")
    rows = [f"{'case':26s} {'part':34s} {'load':>7s} {'holds':>8s} {'margin':>6s}"]
    rows += [f"{r['case']:26s} {r['part'].replace(' [N mm]', ''):34s} {r['load']:5.0f} N{'mm' if 'mm]' in r['part'] else '  '} {r['strength']:5.0f} {np.floor(100 * r['margin']) / 100:6.2f}{'  UNDER 1: TOO WEAK' if r['margin'] < 1 else ''}" for r in wing_mount.margins(params, perf.get("dive_speed", 10.0)) if r["margin"] < 20]
    page.text((x_t, y_t - 0.18), "\n".join(rows), size=dr.FONT - 1.5, va="top")
    q = wing_mount.loads(params, perf.get("dive_speed", 10.0))
    y_t -= 0.35 + len(rows) * 0.125
    page.text((x_t, y_t), f"Mounts compared on an earlier wing, of 1.43 m (estimates). This one now: {float(mass.wing_mount(params).mass) * 1e3:.1f} g, {float(design.exposed_drag_areas(params)['wing_mount']) * 1e4:.1f} cm^2", weight="bold")
    y_t -= 0.18
    for what, grams, drag, seconds, first in MOUNTS:
        lines = textwrap.wrap(f"- {what}: {grams}; drag area {drag} cm^2; wing off in {seconds} s. Breaks first: {first}", 92)
        page.text((x_t, y_t), "\n".join(lines), size=dr.FONT - 1.5, va="top")
        y_t -= 0.125 * len(lines) + 0.03
    _note(page, (x_t, y_t - 0.12), [
        f"- Loads: a tip pushed up or down with all that the spar holds, {q['roll']:.2f} N m; a tip pushed fore or aft with {wing_mount.handling_force:g} N, or caught at {wing_mount.tip_strike['speed']:g} m/s and stopped in "
        f"{wing_mount.tip_strike['stop'] * MM:.0f} mm, {q['yaw']:.2f} N m; the tail at its stall at the dive speed, {q['pitch']:.2f} N m; the nose stopped from {wing_mount.nose_strike['speed']:g} m/s in {wing_mount.nose_strike['stop'] * MM:.0f} mm, {q['nose']:.0f} N (judged)",
        "- " + sequence.hold_text(params),
        f"- The hold: flat sides {2 * wing_mount.hold['half']:.1f} apart, {z1 - z0:.1f} high; {'webs' if len(m['z_web']) > 1 else 'a web'} between them at z {' and '.join(f'{z:.1f}' for z in m['z_web'])} take{'' if len(m['z_web']) > 1 else 's'} a pinch of {wing_mount.pinch_force:g} N. A light push on a wing's tip turns the airplane in the fingers: steady it with the other hand",
        f"- The wing on the boom: its root's chord {params['wing_twists'][0]:.1f} deg nose up, {-zb:.1f} over the boom's axis at the spar; its trailing edge's lower side then {wing_mount.tail_height(params)[1]:.1f} over the boom (a ruler there checks it)",
        f"- The seat is {2 * wing_mount.block_half[1]:.0f} wide under the spar, where the wing's roll presses on it", "- Nothing of the mount touches film, trailing edge or a rib's tail",
        f"- Two straight holes, {pod.linkage_hole:g} dia, {2 * wing_mount.passage_y:g} apart at z {m['z_line']:.1f}, pass the tail's pushrods",
        f"- Bore: {pod.clearance:g} radial clearance on the boom; it slides {wing_mount.slide_range(params)[0]:.0f} forward, {wing_mount.slide_range(params)[1]:.0f} aft. Glue the sleeve last, in a ring {wing_mount.glue_ring:g} long at each end and nowhere between: it can come off again",
        "- The block: glued to the brace first, then into the right half; the holes through the sheets are drilled from its own, the halves joined"], 98)
    return [page]


def sheet_root_joint(params, perf, ctx):
    from feather import drawings as dr

    b = builtup._brace(params)
    y0, y1, _ = builtup.web_span(params)
    root = builtup.station(params, 0.0)
    g = np.radians(params["wing_dihedral"])
    part = next(p for p in builtup.parts(params) if p.name == "dihedral_brace")
    uv = (np.c_[np.asarray(part.outline), np.full(len(part.outline), part.thickness / 2), np.ones(len(part.outline))] @ part.placement.T)[:, 1:3]  # In the airplane's y and z, halfway through it, where the caps are drawn
    y_s = b["y0"]  # Where the plane of symmetry meets the half at the spar's height: both halves are drawn from there
    reach = min(b["arm"] + 12.0, 32.0)
    ahead, behind = 9.2 + max(0.0, -b["slope"] * reach), 11.0 + max(0.0, b["slope"] * reach - 9.0)
    tall = ahead + behind + np.ptp(uv[:, 1]) + (reach - b["arm"]) * np.sin(g) + 3  # Of both views [mm]
    n = next((k for k in (5, 4, 3, 2) if tall * k / dr.IN < 5.4), 1)
    s = n / dr.IN
    page = dr.Page("Detail: root joint", dr.TABLOID, f"{n}:1")
    page.heading(f"Root joint at {n}:1: the dihedral brace, on edge between the spar caps, in the web's place, leaning as they do",
                 f"{b['thickness']:g} mm {part.material} plate, {2 * b['arm']:.1f} long. Its edges, square, are glued to the caps' inner faces with slow epoxy, its front face to the wing mount's block.")
    # Plan: y to the right, x aft down the sheet, unfolded along each half
    o = np.array([page.size[0] / 2, page.top - 1.05 - s * ahead])
    x_0 = root.x_spar + b["slope"] * y_s
    P = lambda y, x: o + s * np.array([y, -(x - x_0)])  # noqa: E731
    w = root.cap_width
    ys = np.linspace(0, reach, 13)
    xs = np.array([builtup.station(params, y_s + y).x_spar for y in ys])
    for side in (1, -1):
        band = [P(side * y, x - w / 2) for y, x in zip(ys, xs)] + [P(side * y, x + w / 2) for y, x in zip(ys[::-1], xs[::-1])]
        page.polygon(band, lw=dr.THIN * 1.5, fill="#9a9a9a", zorder=3)
        yw = np.r_[y0 - y_s, ys[ys > y0 - y_s]]
        xw = np.interp(yw, ys, xs)
        t = root.t_web
        page.polygon([P(side * y, x - t / 2) for y, x in zip(yw, xw)] + [P(side * y, x + t / 2) for y, x in zip(yw[::-1], xw[::-1])],
                     lw=dr.THIN, fill=FILL["balsa"], zorder=5)
    if params["wing_construction"] in dr.RIBBED:
        body = builtup._build(params)["extra"]["ribs"][0]["pieces"]
        for piece, pts in body.items():
            if piece == "nose":  # The wing mount's block is in its place
                continue
            a, c = max(pts[:, 0].min(), root.x_spar - 8), min(pts[:, 0].max(), root.x_spar + 11)
            for side in (1, -1):
                page.polygon([P(0, a), P(side * root.t_rib, a), P(side * root.t_rib, c), P(0, c)], lw=dr.THIN, fill=FILL["balsa"], zorder=2)
        gusset = next(p for p in builtup.parts(params) if p.name == "root_gusset")
        ends = np.array([[gusset.outline[:, 0].min(), 0.0], [gusset.outline[:, 0].max(), 0.0]])
        a, c = ((gusset.placement @ np.array([u, v, 0.0, 1.0]))[:2] for u, v in ends)
        off = gusset.placement[:2, 2] * gusset.thickness
        for side in (1, -1):
            page.polygon([P(side * (q[1] - y_s), q[0]) for q in (a, c, c + off, a + off)], lw=dr.THIN * 1.5, fill="#d9a050", zorder=5)
        page.leader(P((a[1] + c[1]) / 2 - y_s, (a[0] + c[0]) / 2 + 0.6), P(0.7 * b["arm"], b["x"] + b["thickness"] / 2) - [0, 1.2], f"root gusset: {gusset.thickness:.2g} balsa on edge, {np.ptp(ends[:, 0]):.0f} long")
    x_b, t_b = b["x"] - b["forward"] * b["y0"], b["thickness"]
    w_b, m = wing_mount.block_half, wing_mount.layout(params)
    x_solid = m["x_rear"] - wing_mount.block_ahead
    page.polygon([P(-w_b[1], max(x_solid, root.x_spar - 8.5)), P(w_b[1], max(x_solid, root.x_spar - 8.5)), P(w_b[1], x_b - t_b / 2), P(-w_b[1], x_b - t_b / 2)], lw=dr.OUTLINE, fill="#9db8d6", zorder=4)
    page.text(P(w_b[1] / 2, root.x_spar - 7.2), "block", ha="center", zorder=9)
    page.polygon([P(-b["arm"], x_b - t_b / 2), P(b["arm"], x_b - t_b / 2), P(b["arm"], x_b + t_b / 2), P(-b["arm"], x_b + t_b / 2)],
                 lw=dr.OUTLINE, fill="#e2e6ea", zorder=6)
    page.text([P(-reach, 0)[0], page.top - 0.85], "Plan, top cap and sheet off, both halves laid flat (leading edge up)", weight="bold")
    page.line([P(0, root.x_spar - 8.5), P(0, root.x_spar + 11)], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.dimension(P(0, x_b + t_b / 2), P(b["arm"], x_b + t_b / 2), -0.75, f"arm {b['arm']:.1f}", text_side=1)
    page.leader(P(y0 - y_s + 0.5, np.interp(y0 - y_s + 0.5, ys, xs)), P(b["arm"], root.x_spar - w / 2) + [0.35, 0.42], f"the web starts here, y {y0:.1f} on the plan")
    if params["wing_construction"] in dr.RIBBED or abs(b["slope"]) > 0.02:  # How the left half comes on: along its caps
        u = np.array([1.0, b["slope"]])
        tail_, tip = np.array([-reach, xs[-1] - 7.0]), np.array([-reach + 12.0, xs[-1] - 7.0 - 12.0 * b["slope"]])
        page.arrowhead(P(*tail_), P(*tip))
        page.line([P(*tail_), P(*tip)], color=dr.DIM, lw=dr.OUTLINE, zorder=9)
        page.text(P(-reach, tip[1]) + [0, 0.12 + dr.LINE], f"the left half slides on so\n({np.degrees(np.arctan(u[1])):.1f} deg aft)", size=dr.FONT - 0.5)  # Short of the block, beside a short brace too
    page.dimension(P(reach + 1, xs[-1] - w / 2), P(reach + 1, xs[-1] + w / 2), 0.15, f"cap {w:.1f}")
    for x in (x_b - t_b / 2, x_b + t_b / 2):  # Its thickness, beyond the caps' ends
        page.line([P(-b["arm"] - 0.5, x), P(-reach, x)], color=dr.DIM, lw=dr.THIN, zorder=8)
    page.dimension(P(-reach, x_b + t_b / 2), P(-reach, x_b - t_b / 2), 0.2, f"{t_b:g} thick")
    page.line([P(-reach, x_0), P(3, x_0)], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    if abs(x_b - x_0) > 0.05:  # On a swept spar
        page.dimension(P(-b["arm"] - 4, x_b), P(-b["arm"] - 4, x_0), 0.45, f"{x_b - x_0:.2f}")
    # Elevation: the brace in the airplane's frame, and the caps' inner faces
    z_top = uv[:, 1].max() + (reach - b["arm"]) * np.sin(g) + 1
    o2 = np.array([o[0], P(0, x_0 + behind)[1] - 0.75 - s * z_top])
    E = lambda p: o2 + s * np.asarray(p, dtype=float)  # noqa: E731
    for side in (1, -1):
        for upper in (True, False):
            sts = [builtup.station(params, y_s + y) for y in ys]
            z_in = np.array([float(st.stack_inner(upper, st.xs + x_b - st.x_spar)) for st in sts])
            z_out = z_in + (1 if upper else -1) * root.stack
            quad = [[side * (y * np.cos(g) - z * np.sin(g)), y * np.sin(g) + z * np.cos(g)] for y, z in
                    [*zip(y_s + ys, z_in), *zip(y_s + ys[::-1], z_out[::-1])]]
            page.polygon([E(q) for q in quad], lw=dr.THIN, fill="#9a9a9a", zorder=3)
    page.polygon(E(uv), lw=dr.OUTLINE, fill="#e2e6ea", zorder=4)
    page.text(E([-reach, z_top]) + [0, 0.15], "Brace from behind, as it stands in the airplane, between the caps (its outline is square to its own plane)", weight="bold")
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    page.dimension(E([lo[0], lo[1]]), E([hi[0], lo[1]]), -0.45, f"{hi[0] - lo[0]:.1f}", text_side=1)
    mid = uv[np.abs(uv[:, 0]) < 0.05][:, 1]
    page.text(E([0.0, mid.max() + root.stack]) + [0, 0.55], f"{b['height']:.2f} deep at the middle, square to its edges", ha="center", size=dr.FONT - 1, zorder=9)
    out = uv @ [np.cos(g), np.sin(g)]  # Along the right half
    end = uv[out > out.max() - 0.01]
    page.dimension(E(end[np.argmin(end[:, 1])]), E(end[np.argmax(end[:, 1])]), -0.35, f"{np.linalg.norm(end[np.argmax(end[:, 1])] - end[np.argmin(end[:, 1])]):.2f}")
    _note(page, (dr.EDGE, page.bottom + 1.0), [
        part.label[0].upper() + part.label[1:] + ".",
        f"It is {b['height']:.2f} deep at the middle, square to its edges (straight up it measures more, as the arms rise), its edges square to its faces: as deep as passes between the caps all the way in. Leaning {abs(np.degrees(np.arctan(b['lean']))):.1f} deg it stands midway between them, with {builtup.brace_gap(params):.1f} mm of glue at each edge, "
        f"less behind and more in front; a bevel would gain 0.2 mm of depth, and take filing two slopes on each of two plates.",
        f"Each half's caps are swept {np.degrees(np.arctan((xs[-1] - xs[0]) / reach)):.1f} deg and rise {params['wing_dihedral']:.2f} deg; the plate "
        f"is straight, {x_b - x_0:.2f} behind the caps' middle at the plane of symmetry, and crosses it halfway along each arm. Abrade it, wipe it, and at once lay one ply of {hw.light_glass} over each long edge in slow epoxy: aluminium skins over within minutes, and bare on carbon, damp, it corrodes. It goes into the right half on the "
        "jig; the left half slides on along its caps when the halves are joined. Proof-load the joint before covering (notes).", sequence.trial_joint_note(params) + "."], 190)
    return [page] + ([_root_ribs(params)] if params["wing_construction"] in dr.RIBBED else [])


def _root_ribs(params):
    """The two root ribs' beveled edges: a section across them as they stand in the airplane, and how the guide bevels them."""
    from feather import drawings as dr

    st, g, c = builtup.station(params, 0.0), np.radians(params["wing_dihedral"]), builtup.root_strip(params)
    t, rise, width, t_rc = st.t_rib, st.t_rib * np.tan(g), hw.rib_cap_width * MM, st.t_rc
    page = dr.Page("Detail: root ribs", dr.TABLOID, "as noted")
    page.heading(f"Root ribs: their edges beveled {params['wing_dihedral']:.1f} deg, so that strips and film lie flat on them",
                 "The two ribs stand upright, back to back, in the plane of symmetry; each half's surface leans against them by the dihedral.")
    x = st.x_cap_aft + 0.4 * (st.x_te - st.x_cap_aft)
    low, top = float(st.z_lower(0.0, x)) + t_rc, float(st.z_upper(0.0, x)) - t_rc
    low, top = low / np.cos(g), top / np.cos(g)  # Up the plane of symmetry
    reach = 3.6
    lo, hi = np.array([-reach, low - 0.9]), np.array([reach, top + reach * np.tan(g) + 0.5])
    n = 20
    s = n / dr.IN
    o = np.array([page.size[0] / 2, page.top - 0.95]) - s * np.array([0.0, hi[1]])
    P = lambda y, z: o + s * np.array([y, z])  # noqa: E731
    page.text((dr.EDGE, page.top - 0.7), f"Across both ribs {x:.0f} mm behind the leading edge, from behind, {dr._scale_text(n, True)}", weight="bold")
    along, up = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)])  # Of the right half's surface, and out of it
    for side in (1, -1):
        M = lambda q: P(side * q[0], q[1])  # noqa: B023, E731
        for cut in (((0, top), (0, top + rise), (t, top + rise)), ((0, low), (t, low), (t, low + rise))):
            page.line([M(q) for q in cut], lw=dr.THIN, ls=(0, (3, 2)), zorder=6)
        page.polygon([M(q) for q in ((0, low), (t, low + rise), (t, top + rise), (0, top))], lw=dr.OUTLINE, fill=FILL["balsa"], zorder=3)
        for z, out in ((top, up), (low, -up)):
            m = np.array([t / 2, z + rise / 2])
            page.polygon([M(m + a * width / 2 * along + b * t_rc * out) for a, b in ((-1, 0), (1, 0), (1, 1), (-1, 1))], lw=dr.THIN, fill="#333333", zorder=5)
        film = np.array([0.0, top]) + t_rc * up / np.cos(g) * 1.15
        page.line([M(film), M(film + along * (reach - 0.3) / np.cos(g))], color=dr.COLORS["film"], lw=2 * dr.OUTLINE, zorder=4)
    page.line([P(0, lo[1]), P(0, hi[1])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    at = P(t, 0)[0] + 0.35  # The labels, beside the ribs, under the film
    page.leader(P(3.0, top + 3.0 * np.tan(g) + t_rc), [at, P(0, top)[1] + 0.05], "film, glued on bevel and strip")
    page.leader(P(t / 2 + 0.45 * width, top + rise * 0.72 + t_rc / 2), [at, P(0, top)[1] - 0.25], f"top strip, {width:g} x {t_rc:.2f}, flat on the bevel")
    page.leader(P(t / 2 + 0.45 * width, low + rise * 0.72 - t_rc / 2), [at, P(0, low)[1] - 0.1], "bottom strip, the same, which lies in the jig's seats")
    page.leader(P(-0.25 * t, top + rise), [dr.EDGE, P(0, top)[1] - 0.25], "dashed: as cut, square")
    page.dimension(P(-t, lo[1] + 0.3), P(0, lo[1] + 0.3), -0.12, f"{t:.2f}")
    # The guide
    y_b = o[1] + s * lo[1] - 0.75
    w, deep, h = jig.BEVEL_GUIDE
    n2, s2 = dr._enlarge(np.array([45.0, h + 3]), (page.width - 1.0, 1.9))
    o2 = np.array([dr.EDGE + 0.4 + 16 * s2, y_b - 0.35 - s2 * h])
    G = lambda y, z: o2 + s2 * np.array([y, z])  # noqa: E731
    page.text((dr.EDGE, y_b), f"The bevel guide on the table, seen along the rib, {dr._scale_text(n2, True)}", weight="bold")
    page.line([G(-16, 0), G(deep + 4, 0)], lw=dr.OUTLINE * 1.5)
    tan = np.tan(g)
    page.polygon([G(-15, 0), G(-3, 0), G(-3, t), G(-15, t)], lw=dr.THIN, fill="#eeeeee", zorder=3)
    page.polygon([G(-14, t), G(t * tan, t), G(2 * t * tan, 2 * t), G(-14, 2 * t)], lw=dr.OUTLINE, fill=FILL["balsa"], zorder=4)
    page.polygon([G(0, 0), G(deep, 0), G(deep, h), G(h * tan, h)], lw=dr.OUTLINE, fill="#9db8d6", zorder=3)
    page.leader(G(t * tan, 1.5 * t), G(deep + 3, 1.5 * t), "the root rib, its edge sanded to the guide")
    page.leader(G(-9, 0.5 * t), G(-16, h * 0.5), "a scrap of its sheet")
    page.leader(G(0.8 * h * tan, 0.8 * h), G(deep + 3, h - 2), "240 paper on the leaning face")
    _note(page, (dr.EDGE, o2[1] - 0.45), [
        f"Why: cut square, the rib would meet strips and film at one corner only, {rise:.2f} mm under them at the other. With both edges beveled the same way, {rise:.2f} mm over the sheet's {t:.2f}, the surface, its two strips and the film "
        "lie flat on it, and the bottom strip flat in the jig's seats.",
        "How: the top edge with the face that was up on the mat down, the bottom edge with it up. Ink the edge first: when the ink has just gone the bevel reaches from corner to corner.",
        f"The strips lie in the wing's surface, so that they bend a little edgewise as well: {c['bow']:.1f} mm sideways over their length, {c['radius'] / MM:.1f} m of radius at the tightest, {c['stress'] / 1e6:.0f} MPa at their edges "
        f"(the carbon takes {hw.carbon_compressive_strength / 1e6:.0f}). {c['force'] / hw.g * 1e3:.0f} g at the middle holds them so until the CA has set. The bevel is {t / np.cos(g):.2f} wide, the strip {width:g}.",
        f"The other ribs stand square to the span. There the surface leans by the taper alone, 0.1 mm over a rib's sheet at most, near the nose; the D-box sheets' root edges stay square too, {2 * st.t_skin * np.tan(g):.2f} mm apart on their lower side: glue fills both."], 190)
    return page


def sheet_rib_joint(params, perf, ctx):
    """How the rib caps carry the tails' moment past the spar (A, A'): a section at the first inner rib, and every rib's lengths."""
    from feather import drawings as dr

    if params["wing_construction"] not in ("A", "A'"):
        return []
    ribs, _sv = builtup._build(params)["extra"]["ribs"], builtup.C.settings_of(params)
    lengths = {p.name: p.length() for p in ctx["parts"] if p.group == "rib_cap"}
    r = ribs[1]
    st, (_, strip) = r["station"], r["body"]["joint"]
    t_c, t_s = st.t_rc, st.t_skin
    page = dr.Page("Detail: rib joint", dr.TABLOID, "as noted")
    page.heading("The rib caps past the spar: how a rib's tail is held", f"Carbon strip {hw.rib_cap_width * MM:g} x {t_c:.2f} mm on every rib, on edges cut lower for it. Each is one length, over or under the spar cap. The bottom one is glued to the tail first; its front end stays free until the spar cap slides in over it.")
    layers = dr.section_layers(params, r["y"])
    colors = {**dr.COLORS, "rib_cap": "#b03030", "spar_cap": "#666666"}

    def view(title, x0, x1, room, at, y_title):
        """The section from x' x0 to x1 [mm], within `room` [in], its left edge at `at`; returns the map to the sheet."""
        q = st.to_half(np.array([[x, f(0.0, x)] for x in np.linspace(x0, x1, 40) for f in (st.z_upper, st.z_lower)]))
        lo, hi = q.min(axis=0), q.max(axis=0)
        n, s = dr._enlarge(hi - lo, room)
        o = np.array([at, y_title - 0.75]) - s * np.array([lo[0], hi[1]])
        Q = lambda p: o + s * st.to_half(np.asarray(p, float))  # noqa: E731
        page.text((at, y_title), f"{title}, {dr._scale_text(n, True)}", weight="bold")
        window = mpatches.Rectangle(o + s * (lo - [0, 5]), *(s * (hi - lo + [0, 10])), transform=page.ax.transData)
        for group, _, poly in layers:
            if group in colors:
                page.polygon(o + s * np.asarray(poly), fill=colors[group], lw=dr.THIN * 0.7, zorder=dict(rib=3, film=6, rib_cap=5).get(group, 4))
                page.ax.patches[-1].set_clip_path(window)
        return Q, o[1] + s * lo[1]

    behind = builtup.JOINT_RAMP + 5
    Q, y_low = view(f"Rib {r['index']}, nose and spar", 0.0, st.x_cap_aft + behind, (page.width - 0.6, 2.6), dr.EDGE + 0.3, page.top - 0.65)
    x_seat = st.le_square()[1]
    up, low = (lambda x: Q([x, st.z_upper(0.0, x)])), (lambda x: Q([x, st.z_lower(0.0, x)]))
    page.dimension(low(strip[0][0, 0]), low(st.x_cap_front), -0.4, f"in the nose's edges, top and bottom, {st.x_cap_front - strip[0][0, 0]:.1f}", text_side=1)
    page.leader(Q([x_seat + builtup.JOINT_NOSE, st.z_upper(t_s, x_seat + builtup.JOINT_NOSE)]), Q([x_seat, st.z_upper(0.0, x_seat)]) + [0.0, 1.25], f"both strips start {builtup.JOINT_NOSE:g} behind the LE strip")
    Q, y_low = view("The same, at the spar", st.x_cap_front - builtup.JOINT_STEP - 3, st.x_cap_aft + behind, (page.width - 4.2, 2.6), dr.EDGE + 0.3, y_low - 0.75)
    x_f, x_a = st.x_cap_front, st.x_cap_aft
    page.dimension(up(x_f - builtup.JOINT_STEP), up(x_f), 0.3, f"rises {t_c:.2f} over {builtup.JOINT_STEP:g}", text_side=1)
    page.dimension(up(x_a), up(x_a + builtup.JOINT_RAMP), 0.3, f"rises {t_s - t_c:.2f} over {builtup.JOINT_RAMP:g}", text_side=1)
    page.leader(Q([(x_f + x_a) / 2, st.z_lower(t_s - t_c / 2, (x_f + x_a) / 2)]), low((x_f + x_a) / 2) + [-0.4, -0.85], f"pressed {t_c:.2f} into the sheet's inside, top and bottom")
    page.leader(Q([x_a + builtup.JOINT_RAMP + 2.5, st.z_upper(t_c / 2, x_a + builtup.JOINT_RAMP + 2.5)]), up(x_a + builtup.JOINT_RAMP + 2.5) + [0.7, 0.25], "top rib cap")
    x_b = x_a + builtup.JOINT_RAMP + 2.5
    page.leader(Q([x_b, st.z_lower(t_c / 2, x_b)]), low(x_b) + [0.7, -0.35], "bottom rib cap")
    # Every rib's lengths, and what the joint bears
    header = ["rib", "y", "top cap", "bottom cap", "of it ahead of the tail"]
    rows = [[q["index"], f"{q['y']:.1f}", *(f"{lengths[name]:.1f}" for name in (f"rib_cap_{q['index']:02d}_top", f"rib_cap_{q['index']:02d}_bottom")),
             f"{q['body']['x_rib_caps'] - q['body']['joint'][1][0][0, 0]:.1f}"] for q in ribs]
    y_t = y_low - 0.75
    bottom = dr._table(page, (dr.EDGE, y_t), header, rows, title="Carbon on the ribs, lengths along the strip [mm]")
    if perf and "aft_moment_ultimate" in perf:
        moments = sequence.rib_moments(params, perf)
        shares, most = sequence.rib_joint_shares(params, perf), sequence.rib_joint(params, perf)
        dr._table(page, (dr.EDGE + dr._table_width(header, rows) + 0.6, y_t), ["rib", "N mm", *shares], [[q["index"], f"{moments[k] * MM:.0f}", *(f"{v[k]:.2f}" for v in shares.values())] for k, q in enumerate(ribs)],
                  title="Moment at the spar, ultimate, and the share of each strength")
        said = [f"The most used is the {most['strength']}, at {most['share']:.2f} of its strength: {most['used']:.0%} of what it may use, as a judged strength is to keep a factor of {most['asked']:g} besides."]
    _note(page, (dr.EDGE, bottom - 0.12), [
        f"Kink: where a strip bends, off the balsa's edge at {hw.balsa_cross_grain_strength / 1e6:.1f} MPa across the grain (judged). Nose: the rib's balsa, {hw.balsa_shear_strength / 1e6:.2f} MPa in shear, {hw.balsa_bending_strength / 1e6:.0f} in bending (Wood Handbook, scaled by density). "
        f"Sheet: the strips on the D-box's sheet, whose grain they cross, at {hw.balsa_rolling_shear_strength / 1e6:.2f} MPa (rolling shear, a fifth of that along the grain). Shear: the tail on the web and the spar caps' edges, or by its gussets.",
        f"The sheet outside stays on the section, or proud of it by the strip's {t_c:.2f} mm at the most, where strip and spar cap cross. Spar caps, web and sheets are not cut.", *([*said, sequence.trial_rib_note(params, perf)] if perf and "aft_moment_ultimate" in perf else [])], 196)
    return [page]


def _strip_edges(part) -> dict:
    """Of a mitred length of strip, cut straight: its middle, front and aft edges' lengths [mm], and each end's angle off square [deg]."""
    slants, length = [], part.length()
    for d, up, n in zip(np.diff(part.path, axis=0)[[0, -1]], part.up[[0, -1]], part.ends):
        side = np.cross(up, d)
        slants.append(float(np.dot(side, n) / np.dot(d, n)) * -np.sign(side[0]))  # Forward
    front = length + part.section[0] / 2 * (slants[0] - slants[1])
    return dict(middle=length, front=front, aft=2 * length - front, ends=[abs(float(np.degrees(np.arctan(s)))) for s in slants])


def sheet_edge_strips(params, perf, ctx):
    """The trailing-edge strip's lengths, their mitres and splices, and the leading-edge strip's cracks."""
    from feather import drawings as dr

    if params["wing_construction"] not in dr.RIBBED:
        return []
    parts = {p.name: p for p in ctx["parts"]}
    strips = [p for name, p in parts.items() if name.startswith("te_strip_")]
    splices = builtup.te_splices(params)
    le = parts.get("le_strip")
    hs, ribs = params["span"] / 2 * MM, builtup.rib_stations(params)
    page = dr.Page("Detail: edge strips", dr.TABLOID, "")
    runs, cracks = builtup.te_runs(params), builtup.turns(le) if le is not None else []
    page.heading(f"The trailing-edge strip, in {f'{len(strips)} lengths' if len(strips) > 1 else 'one length'}" + (", and the leading-edge strip" if le is not None else ""),
                 (f"Cut {'each length' if len(strips) > 1 else 'the trailing-edge strip'} straight, to the table. "
                  + ("Mitre them where they meet, and glue a splice under each joint, in the rest's pocket there. " if splices else "It runs on through every rib. ")
                  + ("" if le is None else "Crack the balsa strip half through at each mark. " if cracks else "The balsa strip bends to the leading edge by hand: no cut. ")
                  + "The left half's are the mirror image."))
    # The half's plan: the strips' lengths, numbered
    te = np.vstack([strips[0].path, *(p.path[1:] for p in strips[1:])])
    lines = [te] + ([le.path] if le is not None else [])
    lo, hi = min(q[:, 0].min() for q in lines), max(q[:, 0].max() for q in lines)
    n, s = dr._choose((hs, hi - lo), (page.width - 1.5, 2.3))
    page.scale = f"plan 1:{n:g}; joint 5:1, 10:1"
    P = dr._plan_view(page, params, (dr.EDGE + 0.6, page.top - 1.0 + s * lo), s)
    page.text((dr.EDGE + 0.3, page.top - 0.7), f"Right half in plan, 1:{n:g}, leading edge up", weight="bold")
    for y in ribs:
        page.line(P(np.array([np.interp(y, q[:, 1], q[:, 0]) for q in (lines[-1], te)]), np.array([y, y])), color=dr.DIM, lw=dr.THIN)
    page.line(P(te[:, 0], te[:, 1]), lw=1.8, color="#222222")
    for k, p in enumerate(strips):
        y = (p.path[0, 1] + p.path[-1, 1]) / 2
        page.text(P(np.interp(y, p.path[:, 1], p.path[:, 0]), y) + [0, -0.17], f"T{k + 1}", ha="center", size=dr.FONT)
    for q in te[[q["rib"] for q in splices]]:
        page.ax.plot(*P(q[0], q[1]), "o", ms=4, mfc="w", mec="k", zorder=6)
    if le is not None:
        page.line(P(le.path[:, 0], le.path[:, 1]), lw=1.8, color=dr.COLORS["le_strip"])
        for k, _, _ in cracks:
            page.ax.plot(*P(*le.path[k, :2]), "v", ms=4, mfc="w", mec="k", zorder=6)
    key = [*(["o  a joint of the trailing edge, spliced"] if splices else []), *(["v  a crack in the leading-edge strip"] if cracks else [])]
    page.text(P(hi, 0) + [0, -0.3], ";  ".join(key))
    y_top = float(P(hi, 0)[1]) - 0.75
    # The sharpest joint, from below and across
    if splices:
        worst = max(splices, key=lambda q: abs(q["turn"]))
        i, splice = worst["rib"], parts[f"te_splice_{worst['rib']:02d}"]
        s5, w, at = 5 / dr.IN, strips[0].section[0], te[i]
        o = np.array([dr.EDGE + 3.9, y_top - 1.15])
        a, b = splice.path[[0, -1], :2]
        along = (b - a) / np.linalg.norm(b - a)
        J = lambda x, y: o + s5 * np.array([np.dot([x - at[0], y - at[1]], along), np.dot([x - at[0], y - at[1]], [along[1], -along[0]])])  # noqa: E731  # From below: along the splice, aft up
        page.text((dr.EDGE + 0.3, y_top), f"Joint at rib {i}, turn {abs(worst['turn']):.1f} deg, from below, 5:1 (aft up)", weight="bold")
        for part, far in ((next(p for p, run in zip(strips, runs) if run["last"] == i), 0), (next(p for p, run in zip(strips, runs) if run["first"] == i), 1)):
            shape = assembly.part_shape(part)
            xy = np.unique(np.round([v.toTuple()[:2] for v in shape.Vertices()], 6), axis=0)
            near = xy[np.argsort(np.linalg.norm(xy - at[:2], axis=1))[:4]]
            d = (part.path[1] - part.path[0] if far else part.path[-2] - part.path[-1])[:2]
            d = d / np.linalg.norm(d)
            corners = [near[np.argmin(near[:, 0])], near[np.argmax(near[:, 0])]]
            page.polygon([J(*corners[0]), J(*corners[1]), J(*(corners[1] + 17 * d)), J(*(corners[0] + 17 * d))], fill="#a8a8a8", lw=dr.THIN * 1.5, zorder=3)
        t_rib, x_end = jig.rib_sheet(params), builtup.station(params, ribs[i]).to_half(np.array([builtup.station(params, ribs[i]).x_te, 0.0]))[0]
        page.polygon([J(x_end - 6, ribs[i] - t_rib / 2), J(x_end - 6, ribs[i] + t_rib / 2), J(x_end, ribs[i] + t_rib / 2), J(x_end, ribs[i] - t_rib / 2)], fill=FILL["balsa"], lw=dr.THIN, zorder=2)
        across = np.array([along[1], -along[0]]) * w / 2
        page.polygon([J(*(a - across)), J(*(b - across)), J(*(b + across)), J(*(a + across))], fill="#555555", lw=dr.OUTLINE, zorder=5)
        page.dimension(J(*(a + across)), J(*(b + across)), 0.35, f"splice {2 * worst['arm']:.0f}, its middle on the joint", text_side=1)
        page.text(J(x_end - 6, ribs[i] + t_rib / 2 + 0.4), "rib's tail", size=dr.FONT - 0.5)
        # Across, 10:1
        s10, st = 10 / dr.IN, builtup.station(params, ribs[i])
        x_te = float(st.to_half(np.array([st.c, 0.0]))[0])
        y_up = page.top - 0.7
        o2 = np.array([dr.EDGE + 14.2, y_up - 2.0]) - s10 * np.array([x_te, float(st.to_half(st.te_strip()[0])[1])])
        S = lambda q: o2 + s10 * np.asarray(q, dtype=float)  # noqa: E731
        page.text((dr.EDGE + 9.0, y_up), f"Section at rib {i}, 10:1: the last {12} mm of the chord", weight="bold")
        window = mpatches.Rectangle((S([x_te - 12, 0])[0], y_up - 4.0), s10 * 14, 3.85, transform=page.ax.transData)  # Below its title
        for group, _, poly in dr.section_layers(params, ribs[i]):
            if group in ("rib", "rib_cap", "te_strip", "film"):
                page.polygon(S(poly), fill=dr.COLORS[group], lw=dr.THIN, zorder=4 if group != "rib" else 3)
                page.ax.patches[-1].set_clip_path(window)
        m, e, u = st.te_strip()
        middle = splice.path[1][[0, 2]]
        e, u = st.normal_to_3d(e)[[0, 2]], st.normal_to_3d(u)[[0, 2]]
        h = splice.section[1]
        page.polygon([S(middle + e * p * w / 2 + u * q * h / 2) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], fill="#b03030", lw=dr.THIN, zorder=4)
        page.leader(S(middle), S(middle - [6.0, 3.0]), "splice, epoxied under the strip")
        page.leader(S(st.to_half(m)), S(middle + np.array([-1.0, 4.0])), "trailing-edge strip")
        y_top = o[1] - s5 * 9.0 - 0.3
    header = ["length", "from rib", "to", "middle", "front edge", "aft edge", "inner end", "outer end"]
    rows = []
    for k, (p, run) in enumerate(zip(strips, runs)):
        q = _strip_edges(p)
        rows.append([f"T{k + 1}", run["first"], run["last"], f"{q['middle']:.1f}", f"{q['front']:.1f}", f"{q['aft']:.1f}", *(f"{a:.1f}" for a in q["ends"])])
    pages = [page]
    table = [(header, rows, "Trailing-edge lengths [mm]; ends: degrees off square")]
    if splices:
        table.append((["joint at rib", "turn deg", "splice", "MPa in it", "margin", "MPa in glue", "margin"],
                      [[q["rib"], f"{q['turn']:+.1f}", f"{2 * q['arm']:.0f}", f"{q['stress'] / 1e6:.0f}", f"{q['margin']:.1f}", f"{q['bond_stress'] / 1e6:.1f}", f"{q['bond_margin']:.2f}"] for q in splices],
                      "Splices (turn: + aft, going outboard)"))
    if cracks:
        table.append((["crack", "from the root", "turn deg"], [[k + 1, f"{u:.1f}", f"{a:+.1f}"] for k, (_, u, a) in enumerate(cracks)],
                      f"Leading-edge strip, {le.length():.1f} long: cracks"))
    room = max(1, int((y_top - page.bottom - 0.6) / dr.LINE))
    for first in range(0, max(len(t[1]) for t in table), 10**9 if len(rows) <= room else 60):  # Many bays: tables on sheets of their own
        if len(rows) > room:
            page = dr.Page("Detail: edge strips (continued)", dr.TABLOID, "none")
            page.heading("Edge strips: the lengths and the joints")
            pages.append(page)
            y_top = page.top - 0.6
        x = dr.EDGE
        for head, body, title in table:
            part = body[first:first + (60 if len(rows) > room else len(body))]
            if part:
                dr._table(page, (x, y_top), head, part, title=title)
            x += max(dr._table_width(head, body), len(title) * dr.CHAR) + 0.5
    notes = ["Splices: " + builtup.splice_note(params) + "."] if splices else []
    if through := [(k + 1, run) for k, run in enumerate(runs) if run["last"] > run["first"] + 1]:
        notes.insert(0, "Uncut: " + "; ".join(f"T{k} springs into place through {sequence.ribs_named(range(run['first'] + 1, run['last']))}, at {run['sideways']:.0%} of the moment that would buckle it sideways "
                                              f"before the film is on, and turns no rib's tail by more than {max(run['twist'] * jig.TWIST[0], 0.01):.2f} deg" for k, run in through) + ".")
    _note(pages[0], (dr.EDGE, pages[0].bottom + 0.35), notes, 150)
    return pages


def sheet_propeller(params, perf, ctx):
    """The folding propeller: the bought blades, open and folded, on the print that is spinner, yoke and hub; the print from ahead and cut through its plates, and what it bears."""
    from feather import drawings as dr

    if not params["folding_propeller"] or pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: propeller", dr.TABLOID, "1:1; spinner 3:1")
    buy, (D, pitch) = pod.blades_to_buy(params), pod.in_inches(params)
    shapes = {p.name: pod.along_shaft(params, assembly.part_shape(p)) for p in ctx["parts"] if p.group in ("propeller", "bought", "printed", "fastening") and p.frame == "airplane"}
    yoke, grams = shapes["spinner_yoke"], {p.name: p.mass() * 1e3 for p in ctx["parts"] if p.group == "propeller"}
    other = f", or {buy[1]['name']}" if buy else ""
    page.heading("The folding propeller: bought blades on a spinner, yoke and hub in one print",
                 f"{buy[0]['name'] + ' folding blades' if buy else f'Folding blades {D:.3g} x {pitch:.3g} in'}, a pair{other}, with 4 mm roots, on {pod.blade_pin:g} mm steel pins. "
                 f"Print the spinner nose down, solid, in PETG or ASA ({grams['spinner_yoke']:.1f} g).\nIt is glued on the motor's shaft, with no screws.")
    _, z_m, x_nose = pod.motor_axis(params)
    s, x_pin, hinge = 1 / dr.IN, pod.pin_x(params), pod.blade_hinge(params)
    fills = dict(propeller_blade_1="#c8c8c8", propeller_blade_2="#c8c8c8", spinner_yoke=FILL["printed"], motor="#d0d0ff", pod_shell_top="#b6d7a8", blade_elastic_top="#b03030")
    r = pod.blades.sizes(params)["propeller_diameter"] * MM / 2
    o = np.array([dr.EDGE + 1.2 - s * (x_nose - 30), page.top - 1.55 - s * r])
    Q = _draw(page, [(shapes[k] if k != "pod_shell_top" else _slab(shapes[k], x_nose, x_nose + 72), f) for k, f in fills.items()], "top", o, s)
    page.text((dr.EDGE + 0.3, page.top - 0.95), "From above, square to the shaft, 1:1: open under power;\ndashed: folded back in the glide", weight="bold")
    for blade in (pod.along_shaft(params, q) for q in pod.folded_blades(params).values()):
        page.ax.add_collection(LineCollection([Q(e) for e in visible_edges(blade, "top")], colors="k", linewidths=dr.THIN * 1.5, linestyles=[(0, (4, 2))], zorder=9))
    page.dimension(Q([x_pin - 23, -r]), Q([x_pin - 23, r]), 0.15, f"{2 * r:.1f}")
    page.dimension(Q([x_pin - 17.5, -hinge]), Q([x_pin - 17.5, hinge]), 0.1, f"pins {2 * hinge:.0f}")
    fold = pod.fold_angle(params)
    page.text(Q([x_pin + 8, hinge + 14]), f"folded, {fold:.0f} deg off the shaft: its rear edge on the shell", size=dr.FONT - 0.5)
    ### The print, 3:1: from ahead, and from above with all over the upper plate's middle cut off
    s3, width, t = 3 / dr.IN, pod.yoke_half(), pod.yoke_cheek["thickness"]
    half = pod.spinner_diameter / 2
    o1 = np.array([dr.EDGE + 7.75, page.top - 3.35 - s3 * z_m])
    F = _draw(page, [(yoke, FILL["printed"])], "front", o1, s3)
    page.text((dr.EDGE + 5.75, page.top - 0.95), "The print from ahead, 3:1", weight="bold")
    page.dimension(F([-half, z_m - half]), F([half, z_m - half]), -0.25, f"{2 * half:g} dia", text_side=1)
    hole = pod.spinner_holes["at"][2]
    page.leader(F([1.0, z_m + hole[0]]), F([-12.5, z_m + half + 2.2]), f"6 x {pod.spinner_holes['diameter']:g} dia: cooling air; by this one and the one\nopposite a driver reaches the plate's screws")
    page.leader(F([0, z_m]), F([7, z_m - half - 5.5]), f"{pod.prop_hub_vent:g} dia: lets the glue's air out")
    x_tip = yoke.BoundingBox().xmin
    below = yoke.intersect(cq.Solid.makeBox(60, 60, 30, cq.Vector(x_nose - 40, -30, z_m + width - t / 2 - 30)))
    cut = yoke.intersect(cq.Solid.makeBox(60, 60, 0.05, cq.Vector(x_nose - 40, -30, z_m + width - t / 2 - 0.05)))
    o2 = np.array([dr.EDGE + 10.9 - s3 * x_tip, page.top - 3.35])
    T = _draw(page, [(below, FILL["printed"]), (cut, "#c08850")], "top", o2, s3)
    page.text((dr.EDGE + 10.6, page.top - 0.95), "Cut through a plate (dark), from above, 3:1", weight="bold")
    page.dimension(T([x_tip, -hinge]), T([x_pin, -hinge]), -0.55, f"{x_pin - x_tip:.1f}", text_side=1)
    page.leader(T([x_pin, hinge]), T([x_pin + 6, hinge + 2.5]), f"pin {pod.blade_pin:g} dia, {2 * width:.1f} long")
    page.leader(T([x_nose - pod.motor_can_length - pod.yoke_bell_gap[1], 4]), T([x_pin + 6, 6]), "flat ahead of the motor's bell")
    page.leader(T([x_pin - 3.5, -hinge + 1.0]), T([x_pin + 6, -hinge + 3]), "stops the open blade")
    page.text(T([x_pin + 7, -3]), f"two plates {t:g} thick, {2 * (width - t):.1f} apart;\ncone {pod.spinner_wall:g}", size=dr.FONT - 0.5)
    ### What it bears
    y = page.top - 5.75
    if perf and "dive_speed" in perf:
        q = pod.propeller_margins(params, perf["dive_speed"])
        y = dr._table(page, (dr.EDGE + 5.75, y), ["part", "stress MPa", "strength MPa", "margin"], [[row["part"], f"{row['stress'] / 1e6:.1f}", f"{row['strength'] / 1e6:.0f}", f"{row['margin']:.1f}"] for row in q["rows"]],
                      title=f"Each blade pulls {q['pull']:.0f} N at {round(q['rpm'], -2):,.0f} rpm: full throttle, a fresh cell, at the dive speed (in the climb {q['climb_pull']:.0f} N)", words=(0,)) - 0.15
        strike = [f"- If the ground stops a blade, the glue lets go at some {q['strike']['glue']:.0f} g at its tip, a cheek cracks at {q['strike']['cheek']:.0f} (judged). The spinner then turns on its shaft, or is a new print"]
    else:
        strike = []
    _note(page, (dr.EDGE + 5.75, y), [
        *strike,
        "- The two plates carry the pull from blade to blade, round the motor's bell. The layers lie across the shaft, along that pull",
        f"- Blades: curved faces forward, free to swing. Drawn with the outline of a like blade, {float(pod.blades.sizes(params)['propeller_chord']) * MM:.0f} at the widest: no seller gives the outline, the mass ({grams['propeller_blade_1']:.2f} g each assumed), or the length from hole to tip ({r - hinge:.1f} assumed)",
        f"- One loop of elastic thread (red) in the groove behind the pins, and round the front of both roots just outside the cheeks, folds them from any angle with about {float(pod.elastic_moment(params, 0)):.1f} N mm, open, to {float(pod.elastic_moment(params, 80)):.1f}. The motor has no brake, and the air of a glide does not lift a hanging blade",
        *([f"- For the {buy[1]['name']} blades: the same print with its cheeks turned {abs(buy[1]['turn'] - buy[0]['turn']):g} deg, which sets them as much flatter (spinner_flatter.stl)"] if buy else []),
        *([f"- The shaft leans {pod.motor_lean(params):g} deg from the boom, down in front: stopped upright, the blade on top lies {pod.fold_angle(params, 90.0):.0f} deg off it, the one under the belly {pod.fold_angle(params, -90.0):.0f}, both on the shell. "
           + f"The spinner's rim turns {geo.spinner_gap * MM:g} ahead of the shell's front all round"] if pod.motor_lean(params) else []),
        "- Stay out of its plane whenever the cell is in"], 118)
    return [page]


def sheet_tail_linkage(params, perf, ctx):
    from feather import drawings as dr

    a, zb = tail.adapter(params), geo.boom_z(params) * MM
    mount = tail.vtail_mount(params).val()
    laid = {k: v[0] for k, v in tail.straps(params).items()}
    bb = mount.BoundingBox()
    wide = laid["inner"].BoundingBox()
    n2 = next((k for k in (2, 1.5) if (bb.xlen + 12 + wide.ylen) * k / dr.IN < 6.9 and (wide.ylen + wide.zlen) * k / dr.IN < 5.6), 1)
    page = dr.Page("Detail: tail adapter and linkage", dr.TABLOID, f"{n2:g}:1; horn 4:1")
    page.heading("Tail adapter, straps and linkage: " + sequence.linkage_text(params),
                 "The print sets the panels' angles; the glass straps carry their load round the boom.\nEach rod pushes and pulls its ruddervator: there are no springs.")
    glass = "#7fc4dc"
    x0, x1 = bb.xmin, bb.xmax
    s = n2 / dr.IN
    shapes = [(_slab(pod.boom(params), x0 - 12, x1), FILL["boom"]), (mount, FILL["printed"]), *((v, glass) for v in laid.values())]
    top = max(bb.zmax, wide.zmax)
    o = np.array([dr.EDGE + 0.9 - s * (x0 - 12), page.top - 1.0 - s * top])
    Q = _draw_faceted(page, shapes, "side", o, s)
    page.text((dr.EDGE + 0.5, page.top - 0.72), f"Side view, {n2:g}:1", weight="bold")
    page.dimension(Q([x0, bb.zmin]), Q([x1, bb.zmin]), -0.2, f"{x1 - x0:.1f}", text_side=1)
    x_e = tail.print_front(params)
    page.leader(Q([x_e, zb + a["bore_radius"]]), Q([x0 - 12, zb + 0.55 * (top - zb)]), "E: the guides are\nmeasured from here")
    xs = tail.strap_stations(params)
    page.dimension(Q([xs[0], bb.zmin]), Q([xs[1], bb.zmin]), -0.5, f"straps {xs[1] - xs[0]:.1f}", text_side=1)
    o = np.array([dr.EDGE + 0.9 - s * (x0 - 12), Q([0, bb.zmin])[1] - 1.05 - s * wide.ymax])
    Q = _draw_faceted(page, shapes, "top", o, s)
    page.text(Q([x0 - 12, wide.ymax]) + [-0.4, 0.12], f"Top view, {n2:g}:1", weight="bold")
    # From ahead, with the straps' ends
    ox = dr.EDGE + 1.7 + s * (bb.xlen + 12) + s * wide.ymax
    o = np.array([ox, page.top - 1.0 - s * top])
    Q = _draw_faceted(page, [(mount, FILL["printed"]), *((v, glass) for v in laid.values())], "front", o, s)
    page.text(Q([-wide.ymax, top]) + [0, 0.2], f"From ahead, {n2:g}:1", weight="bold")
    v = np.radians(params["vtail_dihedral"])
    r = min(wide.ymax * 1.05 / np.cos(v), (top - zb) / np.sin(v))  # Short of the title
    for side in (1, -1):
        page.line([Q([0, zb]), Q([side * r * np.cos(v), zb + r * np.sin(v)])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.line([Q([0, zb]), Q([wide.ymax * 1.05, zb])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.text(Q([wide.ymax * 1.05, zb]) + [0.05, 0], f"{params['vtail_dihedral']:.2f}° up", va="center", size=dr.FONT - 0.5, zorder=9)
    size = tail.strap_sizes(params)
    rows = [["bore / sleeve / wall", f"{2 * a['bore_radius']:.2f} / {2 * a['outer_radius']:.2f} / {a['wall']:.2f}"], ["socket for the sheet", f"{tail.panel_thickness(params) + tail.slot_clearance:.2f}"],
            ["socket depth (the tab's)", f"{a['tab_tip'] - a['tab_root']:.1f}"], ["socket length", f"{a['tab_length'] + tail.gap:.1f}"],
            ["dihedral / incidence", f"{params['vtail_dihedral']:.2f} / {params['vtail_incidence']:+.2f} deg"],
            *[[f"{k} strap, one ply 25 g/m^2", f"{np.ceil(w):.0f} x {b:.0f}"] for k, (w, b) in size.items()], ["straps' lap on each panel", f"{tail.strap_lap:g}"]]
    y_table = Q([0, bb.zmin])[1] - 0.35
    dr._table(page, (ox - s * wide.ymax, y_table), ["adapter and straps", "mm"], rows)
    if "dive_speed" in perf:
        m = tail.strap_margins(params, perf["dive_speed"])
        names = dict(flight="flight, dive speed x 1.5", knock="knock that breaks the panel", tail_first="tail first at 2 m/s")
        rows = [[names[k], f"{c['tension']:.2f}", *(f"{c[p]:.1f}" for p in ("strap", "wrinkle", "lap", "boom", "peel"))] for k, c in m["cases"].items()]
        y_below = dr._table(page, (ox - s * wide.ymax, y_table - dr.LINE * 10.2), ["strength / load", "N/mm", "pulled", "pressed", "lap", "at boom", "peel, no strap"], rows)
        peel = min(c["peel"] for c in m["cases"].values())
        _note(page, (ox - s * wide.ymax, y_below - 0.05), ["Strength over load: below 1 fails." + (f" With no strap the panels peel out of the sockets ({peel:.1f}): this is why the straps are there." if peel < 1 else ""),
                                                                      f"On the boom, one ring of glue, {tail.glue_ring:g} long, at the adapter's front, dry thread behind it: it holds {m['sleeve']:.1f} times the most that both panels twist it by, and lets go when warmed."], 62)
    # Horn: a section across the hinge, 4:1, in the panel's frame (x aft of the hinge, z into the V)
    s4 = 4 / dr.IN
    t, h = tail.panel_thickness(params), float(tail.hinge_x(params))
    o4 = np.array([page.size[0] - dr.EDGE - s4 * 25 - 0.2, page.top - 2.7])
    L = lambda p: o4 + s4 * np.asarray(p, dtype=float)  # noqa: E731
    bevel, z_h, g = tail.bevel_width(params), tail.hinge_z(params), tail.hinge_gap / 2
    fixed = np.array([[-13, -t / 2], [-g, -t / 2], [-g, t / 2], [-13, t / 2]])
    moving = np.array([[g, -t / 2], [22, -t / 2], [22, t / 2], [g + bevel, t / 2]])
    t_tape = max(tail.hinge_tape["thickness"], 0.15)  # Drawn thick enough to see
    w2 = tail.hinge_tape["width"] / 2
    tape = np.array([[-w2, z_h - t_tape], [w2, z_h - t_tape], [w2, z_h], [-w2, z_h]])
    horn, z_hole = tail.horn_outline(params), tail.horn_hole_z(params)
    np.array([0.0, z_hole])

    def turned(p, deg):
        c_, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return (np.asarray(p) - [0, z_h]) @ np.array([[c_, s_], [-s_, c_]]) + [0, z_h]

    for deg in (tail.travel(params), -tail.travel(params)):
        for poly in (moving, horn):
            page.ax.add_patch(mpatches.Polygon(L(turned(poly, deg)), closed=True, fc="none", ec=dr.DIM, lw=dr.THIN, ls=(0, (3, 2)), zorder=2))
    page.polygon(L(fixed), lw=dr.THIN * 1.5, fill=FILL["balsa"], zorder=3)
    page.polygon(L(moving), lw=dr.THIN * 1.5, fill="#f4e4c0", zorder=3)
    page.polygon(L(horn), lw=dr.THIN * 1.5, fill=FILL["printed"], zorder=3)
    to_panel = np.linalg.inv(tail.panel_matrix(params))
    rod = {p.name: (to_panel @ np.c_[p.path, np.ones(len(p.path))].T).T[:, [0, 2]] - [h, 0] for p in tail.pushrod_parts(params) if p.name in ("pushrod_right", "pushrod_wire_rear_right")}
    for name, lw in (("pushrod_right", s4 * tail.rod_diameter * 72), ("pushrod_wire_rear_right", s4 * tail.wire_diameter * 72)):
        q = rod[name]
        x_cut = -16.0
        if q[:, 0].min() < x_cut:
            k = int(np.argmax(q[:, 0] > x_cut))
            q = np.vstack([[x_cut, np.interp(x_cut, q[k - 1:k + 1, 0], q[k - 1:k + 1, 1])], q[k:]])
        page.line([L(p) for p in q], color="#303030" if name == "pushrod_right" else "#b03030", lw=lw, zorder=6)
    page.polygon(L(tape), lw=dr.THIN, fill="#4a90d9", zorder=6)
    page.leader(L([-2.4, z_h - t_tape / 2]), L([-13, z_h - 2.6]), "hinge tape: this face only")
    page.text(L([-16, z_hole + 8]), "Hinge and horn, section, 4:1 (inside of the V up)", weight="bold")
    page.leader(L(rod["pushrod_right"][-1] - [1, 0]), L([-14, z_hole + 4.4]), f"{tail.rod_diameter:g} carbon rod")
    page.leader(L([-1.0, z_hole + 0.1]), L([3, z_hole + 4.0]), f"{tail.wire_diameter:g} music wire, a Z through the horn's hole")
    page.dimension(L([15, z_h]), L([15, z_hole]), -0.25, f"{tail.horn_hole_arm(params):.3g} arm")
    for sign in (1, -1):
        page.angle(L([0, z_h]), s4 * 23.5, 0, sign * tail.travel(params), f"{tail.travel(params):.3g}°")
    # A guide, from ahead and from the side, 4:1; the front wire from above, 4:1
    guides, y_g = tail.pushrod_guides(params), L([0, z_h])[1] - 2.35
    _, rod_y, rod_up = tail.rod_passage(params)
    guide = tail.pushrod_guide(params, *guides[0]).val()
    gb = guide.BoundingBox()
    x_g = page.size[0] - dr.EDGE - 6.6
    G = _draw(page, [(guide, FILL["printed"])], "front", np.array([x_g + s4 * 4, y_g - s4 * gb.zmax]), s4)
    page.text((x_g, y_g + 0.12), "Guide, from ahead, 4:1", weight="bold")
    page.dimension(G([-rod_y, gb.zmin]), G([rod_y, gb.zmin]), -0.12, f"{2 * rod_y:g}", text_side=1)
    page.leader(G([rod_y, guides[0][2]]), G([rod_y + 3.5, guides[0][2] + 0.5]), f"bores {tail.guide_bore:g} dia, {tail.guide_length:g} long")
    page.text(G([-4, gb.zmin]) + [0, -0.55], f"{rod_up:.1f} above the boom's axis;\nthe last one {tail.last_guide_shift[1]:g} more, its bores {2 * (rod_y + tail.last_guide_shift[0]):g} apart", size=dr.FONT - 0.5)
    wire = next(p for p in tail.pushrod_parts(params) if p.name == "pushrod_wire_front_right").path
    x_w = x_g + 2.5
    W = lambda p: np.array([x_w, y_g - 0.65]) + s4 * (np.asarray(p)[..., :2] - [wire[0, 0], wire[0, 1]])  # noqa: E731
    page.text((x_w - 0.1, y_g + 0.12), "Front wire, from above, 4:1", weight="bold")
    page.line([W(p) for p in wire], color="#b03030", lw=s4 * tail.wire_diameter * 72, zorder=5)
    q0, q1 = wire[-2] + [0, rod_y - wire[-1, 1], 0], wire[-1] + [3, rod_y - wire[-1, 1], 0]
    page.line([W(q0), W(q1)], color="#303030", lw=s4 * tail.rod_diameter * 72, zorder=5)
    x_v = wire[2, 0]
    page.dimension(W([x_v + 3, rod_y]), W([x_v + 3, rod_y + tail.adjuster[2]]), -0.15, f"{tail.adjuster[2]:g}")
    page.dimension(W([wire[4, 0], wire[4, 1]]), W([wire[5, 0], wire[4, 1]]), -0.2, f"bound, {tail.rod_lap:g}", text_side=1)
    page.text((x_w - 0.1, y_g - 1.4), "Its hook at the servo is bent on the bench: the arm's\nplace is not published. The V sets the rod's length", size=dr.FONT - 0.5)
    # The rods' run, side view of the airplane, to scale
    line = tail.pushrod_paths(params)[1]
    n, sr = dr._choose((np.ptp(line[:, 0]) + 40, 60), (page.width - 1.0, 1.5))
    yr = page.bottom + 1.3
    o5 = np.array([dr.EDGE + 0.4 - sr * (line[0][0] - 20), yr])
    R = lambda p: o5 + sr * (np.asarray(p, dtype=float) - [0, zb])  # noqa: E731
    x_b = np.array([line[0][0] - 20, params["x_tail"] * MM])
    rad = np.array([pod.boom_radius(params, x) for x in x_b])
    page.polygon([R([x_b[0], zb - rad[0]]), R([x_b[1], zb - rad[1]]), R([x_b[1], zb + rad[1]]), R([x_b[0], zb + rad[0]])], lw=dr.THIN, fill=FILL["boom"])
    for x, _, z in guides:
        w = tail.guide_length / 2
        page.polygon([R([x - w, zb + 2]), R([x + w, zb + 2]), R([x + w, z + 1.1]), R([x - w, z + 1.1])], lw=dr.THIN, fill=FILL["printed"], zorder=5)
    page.line([R(q) for q in line[:, [0, 2]]], color="#303030", lw=1.0, zorder=6)
    page.line([R([x_e, zb - 4]), R([x_e, zb + 14])], color=dr.DIM, lw=dr.THIN, zorder=7)
    page.text(R([x_e, zb + 15]), "E", ha="center", weight="bold")
    page.text((dr.EDGE + 0.4, yr + 0.72), f"The right rod's run, side view, 1:{n:g}; the left's is its mirror image. Measure the guides' places from the tail print's foremost edge, E", weight="bold")
    ahead = {f"guide {k + 1}": f"\n{v:.1f} ahead" for k, v in enumerate(tail.guide_distances(params))}
    marks = [(line[0, 0], "servo", "left"), *[(x, f"wing mount, {k}", "center") for x, k in zip(tail.rod_passage(params)[0][::2], ("front", "rear"))], *[(x, f"guide {k + 1}", "center") for k, x in enumerate(guides[:, 0])], (line[-1, 0], "horn", "right")]
    ends = [-np.inf, -np.inf]  # Of each row of labels: a label that would touch its neighbour goes a row lower
    marks = sorted(marks)
    for k, (x, name, ha) in enumerate(marks):
        wide_ = max(map(len, (name, f"x {x:.1f}", ahead.get(name, "")))) * dr.CHAR
        if ha == "center" and k + 1 < len(marks) and R([marks[k + 1][0], 0])[0] < R([x, 0])[0] + wide_ / 2 + 0.05:  # Clear of the next one's line, which passes it
            ha = "right"
        left = R([x, 0])[0] - dict(left=0, center=0.5, right=1)[ha] * wide_
        row = int(left < ends[0] + 0.1)
        ends[row] = left + wide_
        q = R([x, zb - 15]) - [0, 3.4 * dr.LINE * row]
        page.line([R([x, zb - 4]), q + [0, sr]], color=dr.DIM, lw=dr.THIN, zorder=5)
        page.text(q - [0, 0.12], f"{name}\nx {x:.1f}{ahead.get(name, '')}", ha=ha, size=dr.FONT - 0.5)
    low = R([x_b[0], zb - 15])[1] - 0.12 - 3.4 * dr.LINE * (1 + np.isfinite(ends[1]))  # Of the lowest row of labels
    notes = [f"- Throws: {sequence.throw_text(params, perf)}"]
    length, width, thick = tail.horn_foot
    notes += [f"- Horns: a foot of {length:g} x {width:g} x {thick:g}, its corners {tail.horn_corner:g} round, in slow epoxy on the abraded skin. Pull each with {sequence.PULL_TEST['rod']} g along its rod, both ways, and {sequence.PULL_TEST['side']} g to either side"]
    if "dive_speed" in perf:
        q = tail.pushrod_loads(params, perf)
        notes += [f"- A rod carries {q['glide']:.2f} N in the glide, {q['full']:.2f} at full throw at {q['fast_speed']:.1f} m/s, {q['dive']:.2f} at the glides' most trim at the dive speed, {q['dive_full']:.2f} at full throw there (thin-airfoil theory, "
                  f"an upper bound), and {q['friction']:.2f} of friction, bent as it is. The servos' test, {tail.servo_test_load(params, perf):.0f} g, is 1.5 times {max(q['full'], q['dive']):.2f} N and the friction, the most within the flying limits; full throw at the dive speed, which they rule out, would ask {1.5 * (q['dive_full'] + q['friction']) / hw.g * 1e3:.0f} g. Between guides it buckles at {q['buckling']:.2f} N",
                  f"- Free play {q['play']:.2f} deg of the ruddervator, if each hole is {tail.hole_play:g} mm wider than its wire (judged). At the dive speed the rod gives {q['give']:.1f} deg"]
    _note(page, (dr.EDGE, min(page.bottom + 0.3, low)), notes, 118)
    return [page]


def _layup(page, params, layers, y, top, origin):
    """Across the D-box in the jig at y [mm], 3:1, the corner of its shelf at `origin` [in]: the glass curing on its `top` sheet, or its bottom one, before that is glued on."""
    from feather import drawings as dr

    st, s, cradle = builtup.station(params, y), 3 / dr.IN, jig._cradle_section(params, y)
    x0, x1, low = cradle[:, 0].min(), float(st.to_half(np.array([st.x_cap_aft, 0.0]))[0]), float(np.min(st.to_half(st.outer_lower[st.outer_lower[:, 0] < st.xs])[:, 1]) - 3)
    Q = lambda p: np.array(origin) + s * (np.asarray(p, dtype=float) - cradle[-1])  # noqa: E731
    page.polygon(Q(np.column_stack([cradle[:, 0], np.maximum(cradle[:, 1], low)])), fill=FILL["printed"], lw=dr.THIN * 1.5, zorder=2)
    half = np.mean([st.cap_frame(k)[0][1] for k in (True, False)])
    for group, material, poly in layers:  # The sheets, and under the top one the frame, as far as the spar caps; the nose is not rounded yet, and has no rod
        poly = np.asarray(poly, dtype=float)
        upper = poly[np.argmax(poly[:, 0]), 1] > st.to_half(np.array([st.xs, half]))[1]
        if group == "dbox" and (top or not upper) or top and (group, material) in (("rib", "balsa"), ("spar_cap", "carbon"), ("web", "balsa"), ("le_strip", "balsa")):
            page.polygon(Q(builtup._clip_band(poly[:, ::-1], -1e3, x1 + 1)[:, ::-1]), fill=dr.COLORS[group], lw=dr.THIN, zorder=3)
    line = st.to_half(builtup._between(st.inset(0.0)[0 if top else 1], *st.dbox_section(top)[0][[0, -1], 0]))
    way = np.gradient(line, axis=0)
    out = np.column_stack([-way[:, 1], way[:, 0]]) / np.linalg.norm(way, axis=1)[:, None] * (1 if top else -1)
    page.line(Q(line + 0.15 * out), color="#1f7a4d", lw=2.2, zorder=6)
    film = line + 0.5 * out
    page.line(Q(np.vstack([[cradle[:, 0].min() + 4, film[0, 1]], film]) if top else film), color=dr.COLORS["film"], lw=1.0, zorder=6)
    under = film + 0.25 * out if top else st.to_half(builtup._between(st.inset(st.t_skin)[1], *st.dbox_section(False)[0][[0, -1], 0])) + [0.0, 0.2]
    page.polygon(Q([*under, *(under + [0.0, 6.0])[::-1]]), fill="#fff3c4", lw=dr.THIN, zorder=5)
    ends = np.linspace(0, len(under) - 1, 4).astype(int)
    for a, b in zip(ends, ends[1:]):
        t, (run, rise) = np.linspace(0, np.pi, 24), under[b] - under[a]
        middle, r = (under[a] + under[b]) / 2 + [0.0, 6.6], run / 2 - 0.3
        page.polygon(Q(middle + np.column_stack([r * np.cos(t), rise / run * r * np.cos(t) + 6 * np.sin(t) ** 0.6])), fill="#d9c7a3", lw=dr.THIN, zorder=5)
    at, far = under[int(0.75 * len(under))], [x1 + 8, under[:, 1].max() + 13]
    glass = line[int(0.8 * len(line))] + 0.15 * out[int(0.8 * len(line))]
    words = [(at + [0.0, 9.0], "sandbags, evenly"), (at + [3.0, 3.0], "soft foam, 10 mm, pressed"), *([(film[int(0.9 * len(film))], "release film, 0.05 mm")] if top else []),
             *([] if top else [(line[-1] + [-4.0, 0.25], "the sheet, formed and dry")]), (glass, "the glass (drawn thicker)"),
             (line[-1] + [-2.0, -0.25], "the sheet, formed and dry, on the frame, release film between") if top else (film[-10], "release film, in the cradle's taped trough"),
             ([x0 + 8, cradle[-1, 1] - 0.5], "shelf: the cloth's edge lies on it")]
    for k, (p, text) in enumerate(words):
        page.leader(Q(p), Q([far[0], far[1] - 4.2 * k]), text)
    return Q(cradle[-1] + [0.0, 12.0])


def _glass_sheet(params, layers, y) -> list:
    """The D-box's glass: how each ply cures on its sheet, in the jig, the ply as it is cut, and what each step weighs."""
    from feather import drawings as dr

    budget, parts = builtup.glass_budget(params), {p.name: p for p in builtup.parts(params) if p.group == "dbox_ply"}
    page = dr.Page("Tooling: glass on the D-box", dr.TABLOID, "as noted")
    page.heading("Glass on the D-box's sheets, in the jig", f"Each sheet is glassed once it is formed and dry, and before it is glued on: weighed then, one that is too heavy costs a sheet. Sections at rib 1, y {y:.1f}, 3:1; the cloth 1:3.")
    y0 = page.top - 3.12
    for q in budget:
        title = _layup(page, params, layers, y, q["face"] == "top", [dr.EDGE + 0.3, y0])
        page.text(title, f"The {q['face']} sheet.\n{q['area'] * builtup.GLASS_PRESSURE / hw.g:.1f} kg of sandbags\non each half", weight="bold")
        y0 -= 2.8
    up = 2.0 * (len(budget) == 1)  # (Left of the title block)
    s, at = 1 / 3 / dr.IN, np.array([dr.EDGE + 0.3, 1.85 + up])
    for q in budget[:1]:
        part = parts[f"dbox_ply_{q['face']}"]
        low = part.outline.min(axis=0)
        T = lambda p: at + s * (np.asarray(p, dtype=float) - low)  # noqa: E731
        patch = page.ax.add_patch(mpatches.Polygon(T(part.outline), closed=True, fc="#e4f0e8", ec="k", lw=dr.THIN * 1.5, zorder=3))
        w, h = np.ptp(part.outline, axis=0)
        for c in np.arange(-h, w + h, 8.0):
            for sign in (1, -1):
                page.ax.add_patch(line := mpatches.Polygon([T(low + [c, 0]), T(low + [c + sign * h, h])], closed=False, ec="#8fbc8f", lw=0.3, fill=False, zorder=3))
                line.set_clip_path(patch)
        page.line(T(part.marks[0]), color="k", lw=dr.THIN, zorder=4)
        page.dimension(T(low), T(low + [w, 0]), -0.15, f"{w:.0f}", text_side=1)
        page.text(at + [0, s * h + 0.1], f"The cloth of the {q['face']} sheet, right half, seen from inside the wing, threads at 45 deg to the spar, full size in templates/. Inner line: the sheet's edge. Cloth outside it, {builtup.GLASS_MARGIN:.0f} mm, is trimmed off; the outer end, at rib {q['end']:02d}, is cut to length.", weight="bold")
    rows = [[q["face"], f"{q['cloth']:.2f}", f"{q['resin']:.1f}", f"{q['wet']:.2f}", f"{q['gain']:.2f}", f"{q['most']:.2f}"] for q in budget]
    dr._table(page, (dr.EDGE + 0.3, 1.25 + up), ["sheet, a half", "cloth, cut", "epoxy to mix", "cloth and epoxy, blotted", "the sheet gains, trimmed", "at most"], rows, title="What to weigh [g]")
    return [page]


def sheet_jig_section(params, perf, ctx):
    """A section through the building jig at the first rib outboard of the root, with everything it holds, full size."""
    from feather import drawings as dr

    if params["wing_construction"] not in dr.RIBBED:
        return []
    page = dr.Page("Tooling: section through the jig", dr.TABLOID, "")
    y = float(jig.rib_stations(params)[1])
    zb = jig.board_z(params)
    built_up = params["wing_construction"] in ("A", "A'")
    layers = [lay for lay in dr.section_layers(params, y) if lay[0] not in ("film",)]
    tails = [p for p in ctx["parts"] if p.name == "rib_01_tail"]
    pieces = [("rib", dr.rib_xz(p, p.outline)) for p in tails]
    cradle = jig._cradle_section(params, y)
    x0, x1 = cradle[:, 0].min(), layers and max(np.asarray(p)[:, 0].max() for _, _, p in layers) + 8
    n, s = dr._enlarge((x1 - x0, 40), (page.width - 0.6, 3.6))
    page.scale = dr._scale_text(n, s * dr.IN >= 1)
    page.heading(f"Section through the building jig at rib 1, y {y:.1f}, {page.scale}",
                 "Everything in it stands on one flat board and lifts straight up." + (" The D-box is closed here, between its cradle and sandbags." if built_up else ""))
    o = np.array([dr.EDGE + 0.3 - s * x0, page.top - 3.4 - s * zb])
    Q = lambda p: o + s * np.asarray(p, dtype=float)  # noqa: E731
    page.polygon(Q([[x0, zb - 4], [x1, zb - 4], [x1, zb], [x0, zb]]), fill="#dddddd", lw=dr.THIN, zorder=1)
    page.text(Q([x0 + 2, zb - 2.8]), "board, with the plan on it", size=dr.FONT - 0.5, zorder=9)
    page.polygon(Q(cradle), fill=FILL["printed"] if built_up else "#c8e6c9", lw=dr.THIN * 1.5, zorder=2)
    rest = jig._rest(params)
    k = int(np.argmin(np.abs(rest.y - y)))
    page.polygon(Q(rest.sections[k]), fill="#f3dfd0", lw=dr.THIN, zorder=1)  # Beside the rib's pocket, whose floor is cut
    floor = rest.slots[1].BoundingBox().zmin  # The second pocket
    a, b_ = rest.sections[k][:, 0].min(), rest.sections[k][:, 0].max()
    page.polygon(Q([[a, zb], [b_, zb], [b_, floor], [a, floor]]), fill=FILL["printed"], lw=dr.THIN * 1.5, zorder=2)
    seats, joined = jig.seats(params)[1], float(jig._ledge(params)[2][1])
    page.polygon(Q([[cradle[:, 0].max() if built_up else seats[0][0], zb], [seats[0][0], zb], [seats[0][0], joined], [cradle[:, 0].max() if built_up else seats[0][0], joined]]), fill=FILL["printed"], lw=dr.THIN * 1.5, zorder=2)
    for x in seats:  # The floors, and beyond the rib the cheeks
        low, held = jig._floor(params, 1, *x), jig._cheeks(params, 1, *x)
        page.polygon(Q([(x[0], zb), (x[1], zb), *low[::-1]]), fill=FILL["printed"], lw=dr.THIN * 1.5, zorder=2)
        high = low[(low[:, 0] > held[0] - 0.01) & (low[:, 0] < held[1] + 0.01)]
        page.polygon(Q([*high, *(high + [0.0, held[2]])[::-1]]), fill="#f3dfd0", lw=dr.THIN, zorder=1)
    for _, pts in pieces:
        page.polygon(Q(pts), fill=FILL["balsa"], lw=dr.THIN, zorder=3)
    dr._draw_layers(page, layers, Q)
    # Callouts below the board: numbered, left to right
    st = builtup.station(params, y)
    spots = [("cradle of the D-box: printed, 3 walls, 15% infill" if built_up else "cradle of the nose: the lower offcut of its foam block", [cradle[:, 0].min() + 0.35 * np.ptp(cradle[:, 0]), zb + 3])]
    if built_up:
        spots.insert(0, ("shelf at the leading edge's height, a notch in it at each riblet: tape the sheets' front edges to it", [cradle[:, 0].min() + 6, cradle[-1, 1]]))
    for x, name in zip(seats, (f"front seat of each rib, on the {'cradle' if built_up else 'rail'}: a floor under its bottom cap, and a cheek either side", "rear seat, on the trailing-edge strip's rest")):
        spots.append((name, [sum(x) / 2, zb + 4]))
    spots.append(("spar caps and web", [st.x_spar, float(st.to_half(np.array([st.xs, st.cap_frame(True)[0][1]]))[1])]))
    spots.append(("trailing-edge strip on its rest, which has a pocket under each rib for the splice or the rib's end", [float(rest.x_center(y)), zb + 6]))
    dr._balloons(page, [(Q(p), t) for t, p in spots], page.top - 0.75, dr.EDGE + 0.2, Q([0, zb - 4])[1] - 0.35)
    # The root, from behind: the fence, the leaning rib
    s2 = 2 / dr.IN
    o2 = np.array([dr.EDGE + 9.6, page.bottom + 0.55])
    R = lambda p: o2 + s2 * (np.asarray(p, dtype=float) - [0, zb])  # noqa: E731
    fence = jig._root_fence(params).BoundingBox()
    c, t = np.tan(np.radians(params["wing_dihedral"])), jig.rib_sheet(params)
    y_f = jig.rib_y_at(params, 0, zb) - t / 2
    h = fence.zmax - zb
    page.polygon(R([[y_f - jig.FENCE_DEPTH, zb], [y_f, zb], [y_f + h * c, zb + h], [y_f - jig.FENCE_DEPTH, zb + h]]), fill=FILL["printed"], lw=dr.THIN * 1.5)
    top, low = zb + h - jig.FENCE_OVER, float(jig._under(params, 0, *jig.seats(params)[0][0])[:, 1].min())
    page.polygon(R([[y_f + (low - zb) * c, low], [y_f + t + (low - zb) * c, low], [y_f + t + (top - zb) * c, top], [y_f + (top - zb) * c, top]]), fill=FILL["balsa"], lw=dr.THIN * 1.5)
    rh, out = low - zb + jig._cheeks(params, 0, *jig.seats(params)[0][0])[2], t + jig.FIT / 2
    page.polygon(R([[y_f, zb], [y_f + out + jig.CHEEK[0], zb], [y_f + out + jig.CHEEK[0] + rh * c, zb + rh], [y_f + out + rh * c, zb + rh], [y_f + out + (low - zb) * c, low], [y_f + (low - zb) * c, low]]), fill=FILL["printed"], lw=dr.THIN * 1.5)
    page.line([R([y_f - jig.FENCE_DEPTH - 3, zb]), R([y_f + 20, zb])], lw=dr.OUTLINE)
    page.text(R([y_f - jig.FENCE_DEPTH, zb + h]) + [0, 0.12], f"At the root, from behind, 2:1: the root rib leans {params['wing_dihedral']:.2f} deg outboard", weight="bold")
    page.text(R([y_f - jig.FENCE_DEPTH + 2, zb + h / 2]), "root fence:\nremove first", size=dr.FONT - 0.5, zorder=9)
    middle = (low + top) / 2 - zb
    page.leader(R([y_f + t / 2 + middle * c, zb + middle]), R([y_f + 18, zb + h * 0.9]), "root rib (its tail)")
    page.text(R([y_f + 18, zb + rh / 2]), "its front seat, open\ntoward the fence", size=dr.FONT - 0.5)
    return [page] + (_glass_sheet(params, layers, y) if built_up and builtup.glass_budget(params) else [])
