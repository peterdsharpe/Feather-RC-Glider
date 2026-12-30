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

from feather import geometry as geo
from feather import hardware as hw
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


def _slab(shape, x0, x1):
    """What of a shape lies between x0 and x1 [mm]."""
    return shape.intersect(cq.Solid.makeBox(x1 - x0, 400, 400, cq.Vector(x0, -200, -200)))


def _note(page, xy, text, width):
    lines = [ln for t in text for ln in textwrap.wrap(t, width, subsequent_indent="  ")]
    page.text(xy, "\n".join(lines))


def sheet_pod_sections(params, perf, ctx):
    """The pod across: the shell's halves, the tray, the battery's slot and hatch with its pad, and the lines' notch; and how the
    shell goes on."""
    from feather import drawings as dr

    if pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: pod across", dr.TABLOID, "2:1")
    page.heading("The pod across, 2:1, seen from ahead: what the shell holds, and how it opens",
                 "The bottom half of the shell is glued on; the top half sits over its lip and is only taped, so that the brick, the leads and the lines stay within reach.\n"
                 "The battery leaves through the hatch below. The foam pad in the hatch holds it up against its roof; tape right across the pod's belly holds the hatch.")
    fills = dict(motor_mount="#d0b0a0", avionics_mount=FILL["printed"], pod_shell_bottom="#9fc5e8", pod_shell_top="#b6d7a8", pod_hatch="#f9cb9c",
                 boom=FILL["boom"], brick="#ffd0d0", battery="#d0d0ff", battery_pad="#e0b0e0")
    shapes = {p.name: assembly.part_shape(p) for p in ctx["parts"] if p.name in fills or p.name.startswith("pull_line")}
    fills.update({k: FILL["wire"] for k in shapes if k.startswith("pull_line")})
    lay, pad = pod.avionics_layout(params), pod.battery_pad(params)
    x_brick = float(np.clip(lay["battery"][1] - 5, lay["brick"][0] + 3, lay["brick"][1] - 3))
    x_cell = lay["battery"][0] + 5
    y_line, z_line = pod.linkage_hole, pod.pull_line_paths(params)[1][0][2]
    xb, zb = pod.boom_radius(params, x_cell), geo.boom_z * MM
    s = 2 / dr.IN
    top = page.top - 1.0
    z_hi, z_lo = lay["brick"][3] + 4, lay["battery"][2] - 6
    cuts = [("Through the cell's front", x_cell, 0.0), ("Through the brick", x_brick, 0.0), ("At the lines' notch", pod.shell_end(params) - 2.5, 0.0), ("Opened", x_brick, 1.0)]
    labels = {}
    for k, (title, x, apart) in enumerate(cuts):
        o = np.array([dr.EDGE + 1.75 + 3.95 * k, top - s * (z_hi + 14)])
        drawn = []
        for name, shape in shapes.items():
            piece = _slab(shape, x - 0.02, x + 0.02)
            if not piece.Solids():
                continue
            dz = apart * {"pod_shell_top": 13.0, "pod_hatch": -17.0, "battery_pad": -17.0, "battery": -9.0}.get(name, 0.0)
            drawn.append((piece.translate(cq.Vector(0, 0, dz)), fills[name]))
            labels.setdefault(title, {})[name] = dz
        Q = _draw(page, drawn, "front", o, s)
        page.text(Q([-19, z_hi + 14]) + [0, 0.1], f"{title}, x {x:.1f}", weight="bold")
        if k == 1:
            half = pod.hw.brick_size[1] * MM / 2
            page.dimension(Q([-half, z_lo - 3]), Q([half, z_lo - 3]), -0.1, f"brick {2 * half:.1f}", text_side=1)
            w = geo.pod_xsecs(params)[1].width * MM / 2
            page.dimension(Q([-w, z_lo - 3]), Q([w, z_lo - 3]), -0.45, f"shell {2 * w:.1f}", text_side=1)
        if k == 0:
            y1 = pod.battery_slot(params)[2]
            page.dimension(Q([-y1, z_lo - 3]), Q([y1, z_lo - 3]), -0.1, f"slot {2 * y1:.1f}", text_side=1)
        if k == 2:
            page.dimension(Q([-y_line, z_lo + 8]), Q([y_line, z_lo + 8]), -0.1, f"lines {2 * y_line:.1f} apart", text_side=1)
    # What the colors are, by swatches
    y = page.bottom + 1.8
    page.text((dr.EDGE, y + 0.3), "Colors", weight="bold")
    for name, text in (("pod_shell_top", "shell, top half: taped, comes straight up"), ("pod_shell_bottom", "shell, bottom half: glued from below, with the lip"), ("pod_hatch", "battery hatch: taped"),
                       ("avionics_mount", "avionics mount: tray above, slot below, on the boom"), ("brick", "brick"), ("battery", "battery"), ("battery_pad", "soft foam pad, glued in the hatch"),
                       ("boom", "boom")):
        page.ax.add_patch(mpatches.Rectangle((dr.EDGE, y - 0.02), 0.22, 0.13, fc=fills[name], ec="k", lw=dr.THIN))
        page.text((dr.EDGE + 0.32, y), text)
        y -= 0.21
    (x_a, _), (x_b, _) = pod.parting_line(params)[1:3]
    _note(page, (dr.EDGE + 5.2, page.bottom + 2.1), [
        f"- Parting: through the middle of each cross-section, where it is widest, so each half draws straight off. From x {x_a:.1f} to {x_b:.1f} it is level, at z {pod.parting_line(params)[1][1]:.1f}",
        f"- Lip on the bottom half, x {x_a + 0.5:.1f} to {x_b - 0.5:.1f}: {pod.shell_wall:g} thick, {pod.shell_lip:g} up inside the top half, {pod.shell_lip_gap:g} of room",
        f"- The top half's notch, {2 * y_line + pod.linkage_hole:.1f} wide, from the boom up past the lines at z {z_line:.1f}: they stay tied while it comes off",
        "- Order: boom in the motor mount; avionics mount and wing mount on from the tail; brick; bottom half; lines tied; top half; tape",
        f"- Brick: {pod.brick_tape:g} of transfer tape under it, {geo.pod_brick_room * MM - pod.brick_tape:.1f} clear over it at the least, under the shell's top",
        f"- Pad: {pod.pad_width:g} x {pad['x1'] - pad['x0']:.0f}, cut {pad['thickness']:.1f} thick for a gap of {pad['z1'] - pad['z0']:.1f} under the cell; boom {2 * xb:.1f} dia there, its axis at z {zb:.1f}"], 105)
    return [page]


MOUNTS = (  # The wing mounts that were weighed (2026-12-30, on the 1.43 m wing A): what, grams, drag area [cm^2], seconds to take the wing off, what a crash breaks first
    ("two nylon screws through a block at the spar (this one)", "2.9 g with its grip (0.3 g)", "0.7", "20", "a tip caught: the M2 screw"),
    ("one M3 screw, a 2 mm pin in front", "2.8 g with it", "0.7", "15", "as above, the pin; but nose-up loads 4 times the pull on the one screw"),
    ("band, from hooks at the spar", "2.5 g", "1.6", "10", "nothing: it gives; but the wing shifts on its seat, and no fixed incidence"),
    ("band round leading and trailing edge (before)", "2.3 g", "4.2", "20", "the trailing edge, on mounting: 115 g on it for each N in the band"),
)


def sheet_wing_mount(params, perf, ctx):
    from feather import drawings as dr

    if pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: wing mount", dr.TABLOID, "2:1; plan 1:1")
    page.heading("Wing mount: a pylon that takes the wing at its spar by two nylon screws, slides on the boom until it is glued, and is the grip",
                 "Printed, LW-PLA. x aft from the root's leading edge, z up.\n"
                 + "\n".join(textwrap.wrap(sequence.balance_text(params) + ".", 200)))
    by = {p.name: p for p in ctx["parts"]}
    mount = by["wing_mount"].shape.val()
    m = wing_mount.layout(params)
    zb = geo.boom_z * MM
    fills = dict(root_block="#9db8d6", dihedral_brace="#707070", wing_screw_front="#f4f4f4", wing_screw_rear="#f4f4f4", wing_insert_front="#d8b13a", wing_insert_rear="#d8b13a")
    inner = {k: assembly.part_shape(by[k]) for k in fills}
    boom = _slab(pod.boom(params), 0.0, m["x_tail"] + 4)

    def cut(shape, y0=0.0):  # What lies beyond the plane of symmetry, seen from the left
        return shape.intersect(cq.Solid.makeBox(400, 100, 200, cq.Vector(-100, y0, -100)))

    # The cut in the plane of symmetry
    s2 = 2 / dr.IN
    o = np.array([dr.EDGE + 1.15, page.top - 2.75])
    root = dr.wing.section(params, 0.0)
    keep = root[0] < m["x_tail"] + 4
    Q = lambda p: o + s2 * np.asarray(p, dtype=float)  # noqa: E731
    page.polygon(Q(np.concatenate([np.stack([root[0], root[2]], 1)[keep], np.stack([root[0], root[1]], 1)[keep][::-1]])), lw=dr.THIN * 1.5, fill="#f4e8cc", zorder=2)
    _draw(page, [(cut(boom), FILL["boom"]), (cut(mount), FILL["printed"]), *[(cut(inner[k]), fills[k]) for k in fills]], "side", o, s2)
    page.text((dr.EDGE, Q([0, 17])[1]), "Cut in the plane of symmetry, 2:1, with the wing's root section and its block (blue), brace (dark) and inserts (brass)", weight="bold")
    x0, x1, z0 = m["grip"]
    page.leader(Q([(x0 + x1) / 2 + 4, z0 + 5]), Q([2, z0 + 8]), "HOLD HERE: thumb and finger on the grip")
    for k in ("front", "rear"):
        n = wing_mount.screws[k]
        page.leader(Q([m[f"x_{k}"], m["z_head"][k]]), Q([m[f"x_{k}"] - 8, 16]), f"M{n['d']:g} x {m['length'][k]:g} nylon, head flush")
    zd = z0 - 3
    for k, (x, text) in enumerate(((m["x_front"], "front screw"), (m["x_rear"], "rear screw"), (m["x_spar"], "spar"), (m["x_tail"], "pylon's tail"))):
        page.dimension(Q([0, zd]), Q([x, zd]), -0.12 - 0.22 * k, f"{text} {x:.1f}", text_side=1)
        page.line([Q([x, m["z_seat"]["rear"]]), Q([x, zd - 2])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.dimension(Q([-3, zb]), Q([-3, 0]), 0.2, f"boom axis {-zb:.1f}")
    page.dimension(Q([x0 - 3, z0]), Q([x0 - 3, zb - m["r_out"]]), 0.1, f"{wing_mount.grip['depth']:g}")
    # Plan
    s1 = 1 / dr.IN
    o2 = np.array([dr.EDGE + 10.2, page.bottom + 1.95])
    P = _draw(page, [(boom, FILL["boom"]), (mount, FILL["printed"])], "top", o2, s1)
    P2 = _draw(page, [(inner["root_block"], fills["root_block"])], "top", o2 - [0, 0.9], s1)
    page.text(P([0, 11]), "The pylon from above, 1:1", weight="bold")
    page.text(P2([0, 11]), "The block from above, 1:1", weight="bold")
    # Sections across, from ahead
    y3 = page.bottom + 2.1
    for k, (name, x) in enumerate((("Front screw", m["x_front"]), ("Between", (m["x_front"] + m["x_rear"]) / 2), ("Rear screw", m["x_rear"]), ("Grip", x1 - 8))):
        o3 = np.array([dr.EDGE + 1.1 + 2.15 * k, y3])
        slices = [(_slab(q, x, x + 1.0), c) for q, c in [(boom, FILL["boom"]), (mount, FILL["printed"]), *[(inner[n], fills[n]) for n in fills]]
                  if q.BoundingBox().xmin < x + 1 and q.BoundingBox().xmax > x]
        S = _draw(page, slices, "front", o3, s2)
        page.text(S([-11, -27]), f"{name}, x {x:.0f}, 2:1", weight="bold")
    # What it holds
    x_t, y_t = dr.EDGE + 9.75, page.top - 1.05
    page.text((x_t, y_t), "What it is sized for, and what each part holds (ultimate loads, times 1.15 for a fitting)", weight="bold")
    rows = [f"{'case':26s} {'part':34s} {'load':>7s} {'holds':>8s} {'margin':>6s}"]
    rows += [f"{r['case']:26s} {r['part'].replace(' [N mm]', ''):34s} {r['load']:5.0f} N{'mm' if 'mm]' in r['part'] else '  '} {r['strength']:5.0f} {r['margin']:6.1f}" for r in wing_mount.margins(params, perf.get("dive_speed", 10.0)) if r["margin"] < 20]
    page.text((x_t, y_t - 0.18), "\n".join(rows), size=dr.FONT - 1.5, va="top")
    q = wing_mount.loads(params, perf.get("dive_speed", 10.0))
    y_t -= 0.35 + len(rows) * 0.125
    page.text((x_t, y_t), "Mounts compared (estimates)", weight="bold")
    y_t -= 0.18
    for what, grams, drag, seconds, first in MOUNTS:
        lines = textwrap.wrap(f"- {what}: {grams}; drag area {drag} cm^2; wing off in {seconds} s. Breaks first: {first}", 92)
        page.text((x_t, y_t), "\n".join(lines), size=dr.FONT - 1.5, va="top")
        y_t -= 0.125 * len(lines) + 0.03
    _note(page, (x_t, y_t - 0.12), [
        f"- Loads: a tip pushed up or down with all that the spar holds, {q['roll']:.2f} N m; a tip pushed fore or aft with {wing_mount.handling_force:g} N, or caught at {wing_mount.tip_strike['speed']:g} m/s and stopped in "
        f"{wing_mount.tip_strike['stop'] * MM:.0f} mm, {q['yaw']:.2f} N m; the tail at its stall at the dive speed, {q['pitch']:.2f} N m; the nose stopped from {wing_mount.nose_strike['speed']:g} m/s in {wing_mount.nose_strike['stop'] * MM:.0f} mm, {q['nose']:.0f} N (judged)",
        "- " + sequence.hold_text(params),
        f"- The seat is {2 * wing_mount.block_half[1]:.0f} wide under the spar, where the wing's roll presses on it", "- Nothing of the mount touches film, trailing edge or a rib's tail",
        f"- Two straight holes, {pod.linkage_hole:g} dia, {2 * wing_mount.passage_y:g} apart at z {m['z_line']:.1f}, pass the pull lines (or pushrods)",
        f"- Bore: {pod.clearance:g} radial clearance on the boom; it slides {wing_mount.slide_range(params)[0]:.0f} forward, {wing_mount.slide_range(params)[1]:.0f} aft. Glue the sleeve last",
        "- The block: glued to the brace first, then into the right half; the holes through the sheets are drilled from its own, the halves joined"], 84)
    return [page]


def sheet_root_joint(params, perf, ctx):
    from feather import drawings as dr

    b = builtup._brace(params)
    y0, y1, _ = builtup.web_span(params)
    root = builtup.station(params, 0.0)
    g = np.radians(params["wing_dihedral"])
    part = next(p for p in builtup.parts(params) if p.name == "dihedral_brace")
    wedge = abs(root.cap_frame(True)[1][1] / root.cap_frame(True)[1][0] - root.cap_frame(False)[1][1] / root.cap_frame(False)[1][0]) / 2  # Between a cap and the brace's edge
    uv = (np.c_[np.asarray(part.outline), np.zeros(len(part.outline)), np.ones(len(part.outline))] @ part.placement.T)[:, 1:3]  # In the airplane's y and z
    y_s = b["y0"]  # Where the plane of symmetry meets the half at the spar's height: both halves are drawn from there
    reach = min(b["arm"] + 12.0, 32.0)
    ahead, behind = 9.2 + max(0.0, -b["slope"] * reach), 11.0 + max(0.0, b["slope"] * reach - 9.0)
    tall = ahead + behind + np.ptp(uv[:, 1]) + (reach - b["arm"]) * np.sin(g) + 3  # Of both views [mm]
    n = next((k for k in (5, 4, 3, 2) if tall * k / dr.IN < 5.4), 1)
    s = n / dr.IN
    page = dr.Page("Detail: root joint", dr.TABLOID, f"{n}:1")
    page.heading(f"Root joint at {n}:1: the dihedral brace, on edge between the spar caps, in the web's place, leaning as they do",
                 f"{b['thickness']:g} mm carbon plate, {2 * b['arm']:.1f} long. Its edges, square, are glued to the caps' inner faces with slow epoxy, its front face to the wing mount's block.")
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
    page.text(P(0, root.x_spar - 7.2), "block", ha="center", zorder=9)
    page.polygon([P(-b["arm"], x_b - t_b / 2), P(b["arm"], x_b - t_b / 2), P(b["arm"], x_b + t_b / 2), P(-b["arm"], x_b + t_b / 2)],
                 lw=dr.OUTLINE, fill="#444444", zorder=6)
    page.text([P(-reach, 0)[0], page.top - 0.85], "Plan, top cap and sheet off, both halves laid flat (leading edge up)", weight="bold")
    page.line([P(0, root.x_spar - 8.5), P(0, root.x_spar + 11)], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.dimension(P(0, x_b + t_b / 2), P(b["arm"], x_b + t_b / 2), -0.75, f"arm {b['arm']:.1f}", text_side=1)
    page.text(P(b["arm"], x_b + t_b / 2) + [0.08, -0.78], f"the web starts here, y {y0:.1f} on the plan")
    if params["wing_construction"] in dr.RIBBED or abs(b["slope"]) > 0.02:  # How the left half comes on: along its caps
        u = np.array([1.0, b["slope"]])
        tail_, tip = np.array([-reach, xs[-1] - 7.0]), np.array([-reach + 12.0, xs[-1] - 7.0 - 12.0 * b["slope"]])
        page.arrowhead(P(*tail_), P(*tip))
        page.line([P(*tail_), P(*tip)], color=dr.DIM, lw=dr.OUTLINE, zorder=9)
        page.text(P(-reach, tip[1]) + [0, 0.12], f"the left half slides on so ({np.degrees(np.arctan(u[1])):.1f} deg aft)", size=dr.FONT - 0.5)
    page.dimension(P(reach + 1, xs[-1] - w / 2), P(reach + 1, xs[-1] + w / 2), 0.15, f"cap {w:.1f}")
    for x in (x_b - t_b / 2, x_b + t_b / 2):  # Its thickness, beyond the caps' ends
        page.line([P(-b["arm"] - 0.5, x), P(-reach, x)], color=dr.DIM, lw=dr.THIN, zorder=8)
    page.dimension(P(-reach, x_b + t_b / 2), P(-reach, x_b - t_b / 2), 0.2, f"{t_b:g} thick")
    page.line([P(-reach, x_0), P(3, x_0)], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    if abs(x_b - x_0) > 0.05:  # On a swept spar
        page.dimension(P(-b["arm"] - 4, x_b), P(-b["arm"] - 4, x_0), 0.3, f"{x_b - x_0:.2f}")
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
    page.polygon(E(uv), lw=dr.OUTLINE, fill="#666666", zorder=4)
    page.text(E([-reach, z_top]) + [0, 0.15], "Brace from behind, as it stands in the airplane, between the caps (its outline is square to its own plane)", weight="bold")
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    page.dimension(E([lo[0], lo[1]]), E([hi[0], lo[1]]), -0.45, f"{hi[0] - lo[0]:.1f}", text_side=1)
    mid = uv[np.abs(uv[:, 0]) < 0.05][:, 1]
    page.text(E([0.0, mid.max() + root.stack]) + [0, 0.2], f"{np.ptp(mid):.2f} deep at the middle", ha="center", size=dr.FONT - 1, zorder=9)
    out = uv @ [np.cos(g), np.sin(g)]  # Along the right half
    end = uv[out > out.max() - 0.01]
    page.dimension(E(end[np.argmin(end[:, 1])]), E(end[np.argmax(end[:, 1])]), -0.35, f"{np.linalg.norm(end[np.argmax(end[:, 1])] - end[np.argmin(end[:, 1])]):.2f}")
    _note(page, (dr.EDGE, page.bottom + 1.0), [
        part.label[0].upper() + part.label[1:] + ".",
        f"It is {b['height']:.2f} deep at the middle, its edges square to its faces: as deep as passes between the caps all the way in. Leaning {abs(np.degrees(np.arctan(b['lean']))):.1f} deg it leaves {builtup.BRACE_GLUE:g} mm of glue at one corner of each edge and "
        f"{builtup.BRACE_GLUE + b['thickness'] * wedge:.2f} at the other; a bevel would gain 0.2 mm of depth, and take filing two slopes on each of two plates.",
        f"Each half's caps are swept {np.degrees(np.arctan((xs[-1] - xs[0]) / reach)):.1f} deg and rise {params['wing_dihedral']:.2f} deg; the plate "
        f"is straight, {x_b - x_0:.2f} behind the caps' middle at the plane of symmetry, and crosses it halfway along each arm. Abrade its edges and the caps. It goes into the right half on the "
        "jig; the left half slides on along its caps when the halves are joined. Proof-load the joint before covering (notes)."], 120)
    return [page]


def sheet_rib_joint(params, perf, ctx):
    """How the rib caps carry the tails' moment past the spar (A, A'): a section at the first inner rib, and every rib's lengths."""
    from feather import drawings as dr
    from feather.analysis import structures

    if params["wing_construction"] not in ("A", "A'"):
        return []
    ribs, sv = builtup._build(params)["extra"]["ribs"], builtup.C.settings_of(params)
    lengths = {p.name: p.length() for p in ctx["parts"] if p.group == "rib_cap"}
    r = ribs[1]
    st, (top, strip) = r["station"], r["body"]["joint"]
    t_c, t_s = st.t_rc, st.t_skin
    x_lap = strip[0][-1, 0] - r["body"]["x_rib_caps"]
    page = dr.Page("Detail: rib joint", dr.TABLOID, "as noted")
    page.heading("The rib caps past the spar: how a rib's tail is held", f"Carbon strip {hw.rib_cap_width * MM:g} x {t_c:.2f} mm on every rib, on edges cut lower for it. The top cap is one length; the bottom one goes on last, onto a joint strip that is under the spar cap from the start.")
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

    behind = max(builtup.JOINT_RAMP, x_lap) + 5
    Q, y_low = view(f"Rib {r['index']}, nose and spar", 0.0, st.x_cap_aft + behind, (page.width - 0.6, 2.6), dr.EDGE + 0.3, page.top - 0.65)
    x_seat = st.le_square()[1]
    up, low = (lambda x: Q([x, st.z_upper(0.0, x)])), (lambda x: Q([x, st.z_lower(0.0, x)]))
    page.dimension(low(strip[0][0, 0]), low(st.x_cap_front), -0.4, f"in the nose's edges, top and bottom, {st.x_cap_front - strip[0][0, 0]:.1f}", text_side=1)
    page.leader(Q([x_seat + builtup.JOINT_NOSE, st.z_upper(t_s, x_seat + builtup.JOINT_NOSE)]), Q([x_seat, st.z_upper(0.0, x_seat)]) + [0.0, 1.25], f"both strips start {builtup.JOINT_NOSE:g} behind the LE strip")
    Q, y_low = view("The same, at the spar", st.x_cap_front - builtup.JOINT_STEP - 3, st.x_cap_aft + behind, (page.width - 4.2, 2.6), dr.EDGE + 0.3, y_low - 0.75)
    x_f, x_a = st.x_cap_front, st.x_cap_aft
    page.dimension(up(x_f - builtup.JOINT_STEP), up(x_f), 0.3, f"rises {t_c:.2f} over {builtup.JOINT_STEP:g}", text_side=1)
    page.dimension(up(x_a), up(x_a + builtup.JOINT_RAMP), 0.3, f"rises {t_s - t_c:.2f} over {builtup.JOINT_RAMP:g}", text_side=1)
    page.dimension(low(x_a), low(x_a + x_lap), -0.35, f"lap {x_lap:.1f}, slow epoxy", text_side=1)
    page.leader(Q(strip[0][np.searchsorted(strip[0][:, 0], x_f - 5)]), low(x_f - 5) + [-0.3, -0.5], "joint strip")
    page.leader(Q([(x_f + x_a) / 2, st.z_lower(t_s - t_c / 2, (x_f + x_a) / 2)]), low((x_f + x_a) / 2) + [-0.4, -0.85], f"pressed {t_c:.2f} into the sheet's inside, top and bottom")
    page.leader(Q([x_a + builtup.JOINT_RAMP + 2.5, st.z_upper(t_c / 2, x_a + builtup.JOINT_RAMP + 2.5)]), up(x_a + builtup.JOINT_RAMP + 2.5) + [0.7, 0.25], "top rib cap")
    page.leader(Q([x_a + x_lap + 3, st.z_lower(t_c / 2, x_a + x_lap + 3)]), low(x_a + x_lap + 3) + [0.7, -0.35], "bottom rib cap")
    # Every rib's lengths, and what the joint bears
    header = ["rib", "y", "top cap", "bottom cap", "joint strip", "aft of the sheet", "lap"]
    rows = [[q["index"], f"{q['y']:.1f}", *(f"{lengths[name]:.1f}" for name in (f"rib_cap_{q['index']:02d}_top", f"rib_cap_{q['index']:02d}_bottom", f"rib_joint_{q['index']:02d}")),
             f"{q['body']['joint'][1][0][-1, 0] - q['station'].x_cap_aft:.1f}", f"{q['body']['joint'][1][0][-1, 0] - q['body']['x_rib_caps']:.1f}"] for q in ribs]
    y_t = y_low - 0.75
    bottom = dr._table(page, (dr.EDGE, y_t), header, rows, title="Carbon on the ribs, lengths along the strip [mm]")
    if perf and "aft_moment_ultimate" in perf:
        moments = sequence.rib_moments(params, perf)
        shares = structures.rib_joints(params, moments, 3 * moments / np.array([(q["station"].c - q["station"].xs) * 1e-3 for q in ribs]))
        dr._table(page, (dr.EDGE + dr._table_width(header, rows) + 0.6, y_t), ["rib", "N mm", *shares], [[q["index"], f"{moments[k] * MM:.0f}", *(f"{v[k]:.2f}" for v in shares.values())] for k, q in enumerate(ribs)],
                  title="Moment at the spar, ultimate, and the share of each strength")
    _note(page, (dr.EDGE, bottom - 0.25), [
        f"Lap: epoxy on carbon at {builtup.BRACE_BOND_STRENGTH / 1e6:.0f} MPa (judged). Kink: where a strip bends, off the balsa's edge at {hw.balsa_cross_grain_strength / 1e6:.1f} MPa across the grain (judged). Nose: the rib's balsa, {hw.balsa_shear_strength / 1e6:.2f} MPa in shear, {hw.balsa_bending_strength / 1e6:.0f} in bending (Wood Handbook, scaled by density). "
        f"Sheet: the strips on the D-box's sheet, whose grain they cross, at {hw.balsa_rolling_shear_strength / 1e6:.2f} MPa (rolling shear, a fifth of that along the grain). Shear: the tail on the web and the spar caps' edges, or by its gussets.",
        f"The sheet outside stays on the section, or proud of it by the strip's {t_c:.2f} mm at the most, where strip and spar cap cross. Spar caps, web and sheets are not cut. Epoxy fills the wedge at the lap."], 165)
    return [page]


def _strip_edges(part) -> dict:
    """Of a mitred length of strip: its middle, front and aft edges' lengths [mm], and each end's angle off square [deg]."""
    d = part.path[1] - part.path[0]
    length = float(np.linalg.norm(d))
    d = d / length
    side = np.cross(part.up[0], d)
    side = side * -np.sign(side[0])  # Forward
    slants = [float(np.dot(side, n) / np.dot(d, n)) for n in part.ends]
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
    page.heading("The trailing-edge strip, one straight length a bay" + (", and the leading-edge strip" if le is not None else ""),
                 "Carbon strip does not bend edgewise: cut each length to the table, mitre it, and splice each joint from below once the jig's tabs are off. The left half's are the mirror image."
                 + (" The balsa strip is cracked half through at each turn." if le is not None else ""))
    # The half's plan: the strips' lengths, numbered
    te = np.array([strips[0].path[0], *(p.path[1] for p in strips)])
    lines = [te] + ([le.path] if le is not None else [])
    lo, hi = min(q[:, 0].min() for q in lines), max(q[:, 0].max() for q in lines)
    n, s = dr._choose((hs, hi - lo), (page.width - 1.5, 2.3))
    page.scale = f"plan 1:{n:g}; joint 5:1, 10:1"
    P = dr._plan_view(page, params, (dr.EDGE + 0.6, page.top - 1.0 + s * lo), s)
    page.text((dr.EDGE + 0.3, page.top - 0.7), f"Right half in plan, 1:{n:g}, leading edge up", weight="bold")
    for y in ribs:
        page.line(P(np.array([np.interp(y, q[:, 1], q[:, 0]) for q in (lines[-1], te)]), np.array([y, y])), color=dr.DIM, lw=dr.THIN)
    page.line(P(te[:, 0], te[:, 1]), lw=1.8, color="#222222")
    for k, (a, b) in enumerate(zip(te[:-1], te[1:])):
        page.text(P((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) + [0, -0.17], f"T{k + 1}", ha="center", size=dr.FONT)
    for q in te[1:-1]:
        page.ax.plot(*P(q[0], q[1]), "o", ms=4, mfc="w", mec="k", zorder=6)
    if le is not None:
        page.line(P(le.path[:, 0], le.path[:, 1]), lw=1.8, color=dr.COLORS["le_strip"])
        for k, u, turn in builtup.turns(le.path):
            page.ax.plot(*P(*le.path[k, :2]), "v", ms=4, mfc="w", mec="k", zorder=6)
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
        for part, far in ((strips[i - 1], 0), (strips[i], 1)):
            shape = assembly.part_shape(part)
            xy = np.unique(np.round([v.toTuple()[:2] for v in shape.Vertices()], 6), axis=0)
            near = xy[np.argsort(np.linalg.norm(xy - at[:2], axis=1))[:4]]
            d = (part.path[1] - part.path[0])[:2] * (1 if far else -1)
            d = d / np.linalg.norm(d)
            corners = [near[np.argmin(near[:, 0])], near[np.argmax(near[:, 0])]]
            page.polygon([J(*corners[0]), J(*corners[1]), J(*(corners[1] + 17 * d)), J(*(corners[0] + 17 * d))], fill="#a8a8a8", lw=dr.THIN * 1.5, zorder=3)
        t_rib, x_end = jig.rib_sheet(params), builtup.station(params, ribs[i]).to_half(np.array([builtup.station(params, ribs[i]).x_te, 0.0]))[0]
        page.polygon([J(x_end - 6, ribs[i] - t_rib / 2), J(x_end - 6, ribs[i] + t_rib / 2), J(x_end, ribs[i] + t_rib / 2), J(x_end, ribs[i] - t_rib / 2)], fill=FILL["balsa"], lw=dr.THIN, zorder=2)
        across = np.array([along[1], -along[0]]) * w / 2
        page.polygon([J(*(a - across)), J(*(b - across)), J(*(b + across)), J(*(a + across))], fill="#555555", lw=dr.OUTLINE, zorder=5)
        page.dimension(J(*(a + across)), J(*(b + across)), 0.35, f"splice {2 * worst['arm']:.0f}, its middle on the joint", text_side=1)
        page.text(J(x_end - 6, ribs[i] + 0.8), "rib's tail", size=dr.FONT - 0.5)
        # Across, 10:1
        s10, st = 10 / dr.IN, builtup.station(params, ribs[i])
        x_te = float(st.to_half(np.array([st.c, 0.0]))[0])
        y_up = page.top - 0.7
        o2 = np.array([dr.EDGE + 14.2, y_up - 2.0]) - s10 * np.array([x_te, float(st.to_half(st.te_strip()[0])[1])])
        S = lambda q: o2 + s10 * np.asarray(q, dtype=float)  # noqa: E731
        page.text((dr.EDGE + 9.0, y_up), f"Section at rib {i}, 10:1: the last {12} mm of the chord", weight="bold")
        window = mpatches.Rectangle(S([x_te - 12, -50]), s10 * 14, s10 * 100, transform=page.ax.transData)
        for group, _, poly in dr.section_layers(params, ribs[i]):
            if group in ("rib", "rib_cap", "te_strip", "film"):
                page.polygon(S(poly), fill=dr.COLORS[group], lw=dr.THIN, zorder=4 if group != "rib" else 3)
                page.ax.patches[-1].set_clip_path(window)
        m, e, u = st.te_strip()
        middle = splice.path[1][[0, 2]]
        e, u = st.normal_to_3d(e)[[0, 2]], st.normal_to_3d(u)[[0, 2]]
        h = splice.section[1]
        page.polygon([S(middle + e * p * w / 2 + u * q * h / 2) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], fill="#b03030", lw=dr.THIN, zorder=6)
        page.leader(S(middle - u * h / 2), S(middle - [6.0, 3.0]), "splice, epoxied under the strip")
        page.leader(S(st.to_half(m)), S(middle + np.array([-1.0, 4.0])), "TE strip")
        y_top = o[1] - s5 * 9.0 - 0.3
    header = ["length", "from rib", "to", "middle", "front edge", "aft edge", "inner end", "outer end"]
    rows = []
    for k, p in enumerate(strips):
        q = _strip_edges(p)
        rows.append([f"T{k + 1}", k, k + 1, f"{q['middle']:.1f}", f"{q['front']:.1f}", f"{q['aft']:.1f}", *(f"{a:.1f}" for a in q["ends"])])
    pages = [page]
    table = [(header, rows, "Trailing-edge lengths [mm]; ends: degrees off square")]
    if splices:
        table.append((["joint at rib", "turn deg", "splice", "MPa in it", "margin", "MPa in glue", "margin"],
                      [[q["rib"], f"{q['turn']:+.1f}", f"{2 * q['arm']:.0f}", f"{q['stress'] / 1e6:.0f}", f"{q['margin']:.1f}", f"{q['bond_stress'] / 1e6:.1f}", f"{q['bond_margin']:.2f}"] for q in splices],
                      "Splices (turn: + aft, going outboard)"))
    if le is not None and builtup.turns(le.path):
        table.append((["crack", "from the root", "turn deg"], [[k + 1, f"{u:.1f}", f"{a:+.1f}"] for k, (_, u, a) in enumerate(builtup.turns(le.path))],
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
    if splices:
        _note(pages[0], (dr.EDGE, pages[0].bottom + 0.35), ["Splices: " + builtup.splice_note(params) + "."], 150)
    return pages


def sheet_propeller(params, perf, ctx):
    """The folding propeller: the printed hub, the bought blades and spinner, open and folded."""
    from feather import drawings as dr

    if not params["folding_propeller"] or pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: propeller", dr.TABLOID, "1:1; hub 5:1")
    page.heading("The folding propeller: bought blades and spinner on a printed hub",
                 "Buy HyperFlight's blades HF55X33 (5.5 x 3.3 in, a pair) and spinner SG-SPINNER (25.5 mm, for 1.5 mm pins and 4.1 mm roots). Print the hub (its STL):\n"
                 "the spinner is made to screw to a motor's face, which this motor, with its bare shaft, does not have.")
    shapes = {p.name: assembly.part_shape(p) for p in ctx["parts"]}
    _, z_m, x_nose = pod.motor_axis(params)
    s = 1 / dr.IN
    fills = dict(propeller_blade_1="#c8c8c8", propeller_blade_2="#c8c8c8", spinner_yoke="#e8c0a0", propeller_hub="#b03030", motor="#d0d0ff", pod_shell_top="#b6d7a8")
    o = np.array([dr.EDGE + 1.2 - s * (x_nose - 30), page.top - 4.2])
    Q = _draw(page, [(shapes[k], f) for k, f in fills.items()], "top", o, s)
    page.text((dr.EDGE + 0.3, page.top - 0.95), "From above, 1:1: open under power; dashed: folded back in the glide", weight="bold")
    hub = shapes["propeller_hub"].BoundingBox()
    x_pin = x_nose + geo.propeller_x * MM
    # Folded: each blade turns back about its pin until it lies on the shell at its widest
    widest = [(q.xyz_c[0] * MM, q.width * MM / 2) for q in geo.pod_xsecs(params)[:3]]
    fold = max(0.0, max(np.arctan2(w - pod.blade_hinge + pod.blade_thickness, x - x_pin) for x, w in widest if x > x_pin + 5))
    long = pod.folding_blade_diameter / 2 - pod.blade_hinge
    for side in (1, -1):
        tip = np.array([x_pin + long * np.cos(fold), side * (pod.blade_hinge + long * np.sin(fold))])
        root = np.array([x_pin, side * pod.blade_hinge])
        across = np.array([-np.sin(fold), side * np.cos(fold)]) * pod.blade_thickness / 2
        page.ax.add_patch(mpatches.Polygon([Q(p) for p in (root - across, tip - across, tip + across, root + across)], closed=True, fc="none", ec="k", lw=dr.THIN * 1.5, ls=(0, (4, 2)), zorder=9))
        page.ax.plot(*Q(root), "o", ms=3, color="k", zorder=9)
    r = pod.folding_blade_diameter / 2
    page.dimension(Q([x_pin - 14, -r]), Q([x_pin - 14, r]), 0.15, f"{2 * r:.1f}")
    page.dimension(Q([x_pin - 6.5, -pod.blade_hinge]), Q([x_pin - 6.5, pod.blade_hinge]), 0.1, f"pins {2 * pod.blade_hinge:.0f}")
    page.text(Q([x_pin + long + 4, pod.blade_hinge + long * np.sin(fold) + 3]), f"folded, {np.degrees(fold):.1f} deg off the axis, on the shell", size=dr.FONT - 0.5)
    # The hub, 5:1: from ahead and from the side
    s5, d = 5 / dr.IN, pod.prop_hub_diameter
    o1 = np.array([dr.EDGE + 9.6, page.top - 2.6])
    H = lambda p: o1 + s5 * np.asarray(p, dtype=float)  # noqa: E731
    page.text((dr.EDGE + 8.3, page.top - 0.95), "The hub, 5:1: its face, and through its screws", weight="bold")
    page.ax.add_patch(mpatches.Circle(H([0, 0]), s5 * d / 2, fc=FILL["printed"], ec="k", lw=dr.OUTLINE, zorder=3))
    holes = [(0.0, pod.motor_shaft_diameter + 2 * pod.prop_hub_fit)] + [(e * pod.prop_hub_screws / 2, pod.prop_hub_pilot) for e in (1, -1)]
    for y, dia in holes:
        page.ax.add_patch(mpatches.Circle(H([y, 0]), s5 * dia / 2, fc="w", ec="k", lw=dr.THIN * 1.5, zorder=4))
    page.dimension(H([-d / 2, -d / 2]), H([d / 2, -d / 2]), -0.15, f"{d:g} dia", text_side=1)
    page.dimension(H([-pod.prop_hub_screws / 2, d / 2]), H([pod.prop_hub_screws / 2, d / 2]), 0.15, f"{pod.prop_hub_screws:g}: check on the spinner", text_side=1)
    o1 = np.array([dr.EDGE + 12.6, page.top - 2.6])
    long_h = hub.xlen
    page.polygon([H([0, -d / 2]), H([long_h, -d / 2]), H([long_h, d / 2]), H([0, d / 2])], fill=FILL["printed"], lw=dr.OUTLINE, zorder=3)
    for y, dia in holes:
        page.polygon([H([0, y - dia / 2]), H([long_h, y - dia / 2]), H([long_h, y + dia / 2]), H([0, y + dia / 2])], fill="w", lw=dr.THIN, zorder=4)
        page.leader(H([long_h - 0.2, y]), H([long_h + 4, y]), f"{dia:g} dia" + (", glued on the shaft" if y == 0 else ", for an M2 screw"))
    page.dimension(H([0, -d / 2]), H([long_h, -d / 2]), -0.15, f"{long_h:.1f}", text_side=1)
    _note(page, (dr.EDGE + 8.3, page.top - 4.4), [
        "- " + pod.hub_note(params)[0].upper() + pod.hub_note(params)[1:],
        f"- The hub stands on the shaft between the bell and the spinner; the shaft, {hw.motor_length * MM - pod.motor_can_length:.0f} long ahead of the bell (judged), ends inside the spinner",
        "- Two M2 screws through the spinner cut their thread in the hub. Choose their length on the bench: 2 to 2.5 in the hub, never as far as the bell",
        "- The screws' spacing is judged. If the spinner's differs, drill the hub through the spinner's own holes",
        "- Blades: their curved faces forward, on 1.5 mm pins, free to fall back by themselves. In the glide the air folds them against the shell; under power they swing out",
        "- The spinner and blades are drawn as plain shapes: HyperFlight gives sizes and masses, no drawing",
        "- Balance it on the shaft before the first run, and stay out of its plane"], 88)
    return [page]


def sheet_tail_linkage(params, perf, ctx):
    from feather import drawings as dr

    a = tail.adapter(params)
    mount = tail.vtail_mount(params).val()
    bb = mount.BoundingBox()
    n2 = next((k for k in (2, 1.5) if (bb.xlen + 12 + bb.ylen) * k / dr.IN < 6.7 and (bb.ylen + bb.zlen) * k / dr.IN < 5.0), 1)
    page = dr.Page("Detail: tail adapter and linkage", dr.TABLOID, f"{n2:g}:1; linkage 4:1")
    page.heading("Tail adapter and linkage: " + sequence.linkage_text(params),
                 "Each line runs from its servo over the boom to its horn, and pulls the ruddervator into the V; the spring pulls it back out.")
    x0, x1 = a["x_front"] - tail.gap / 2, a["x_back"]
    zb = geo.boom_z * MM
    s = n2 / dr.IN
    length = x1 - x0
    shapes = [(_slab(pod.boom(params), x0 - 12, x1), FILL["boom"]), (mount, FILL["printed"])]
    o = np.array([dr.EDGE + 0.9 - s * (x0 - 12), page.top - 0.95 - s * bb.zmax])
    Q = _draw(page, shapes, "side", o, s)
    page.text((dr.EDGE + 0.5, page.top - 0.72), f"Adapter, side view, {n2:g}:1", weight="bold")
    page.dimension(Q([x0, bb.zmin]), Q([x1, bb.zmin]), -0.2, f"{length:.1f}", text_side=1)
    page.dimension(Q([params["x_tail"] * MM, bb.zmin]), Q([x1, bb.zmin]), -0.55, f"{x1 - params['x_tail'] * MM:.1f} wall behind the boom", text_side=1)
    o = np.array([dr.EDGE + 0.9 - s * (x0 - 12), Q([0, bb.zmin])[1] - 1.25 - s * bb.ymax])
    Q = _draw(page, shapes, "top", o, s)
    page.text(Q([x0 - 12, bb.ymax]) + [-0.4, 0.12], f"Top view, {n2:g}:1", weight="bold")
    page.dimension(Q([x0 - 12.5, -a["outer_radius"]]), Q([x0 - 12.5, a["outer_radius"]]), 0.12, f"{2 * a['outer_radius']:.1f}")
    # From ahead, with the panels' roots
    ox = dr.EDGE + 1.9 + s * (length + 12) + s * bb.ymax
    o = np.array([ox, page.top - 0.95 - s * bb.zmax])
    Q = _draw(page, [(mount, FILL["printed"])], "front", o, s)
    page.text(Q([-bb.ymax, bb.zmax]) + [0, 0.27], f"From ahead, {n2:g}:1", weight="bold")
    v = np.radians(params["vtail_dihedral"])
    r = min(1.05 * bb.ymax / np.cos(v), (bb.zmax + 0.15 / s - zb) / np.sin(v))  # Short of the title
    for side in (1, -1):
        page.line([Q([0, zb]), Q([side * r * np.cos(v), zb + r * np.sin(v)])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.line([Q([0, zb]), Q([bb.ymax * 1.1, zb])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.text(Q([bb.ymax * 1.1, zb]) + [0.05, 0], f"{params['vtail_dihedral']:.2f}° up", va="center", size=dr.FONT - 0.5, zorder=9)
    rows = [["bore / outer diameter", f"{2 * a['bore_radius']:.2f} / {2 * a['outer_radius']:.2f}"], ["socket for the sheet", f"{tail.panel_thickness(params) + tail.slot_clearance:.2f}"],
            ["socket depth (the tab's)", f"{a['tab_tip'] - a['tab_root']:.1f}"], ["socket length", f"{a['tab_length'] + tail.gap:.1f}"],
            ["panel dihedral / incidence", f"{params['vtail_dihedral']:.2f} / {params['vtail_incidence']:+.2f} deg"],
            ["guide: two holes", f"{tail.guide_hole_diameter:g} dia, {tail.guide_length:g} long"]]
    dr._table(page, (ox - s * bb.ymax, Q([0, bb.zmin])[1] - 0.45), ["adapter", "mm"], rows)
    # Linkage: a section across the hinge at the horn, 4:1, in the panel's frame (x aft of the hinge, z into the V)
    s4 = 4 / dr.IN
    t, h = tail.panel_thickness(params), float(tail.hinge_x(params))
    x_h = tail.horn_station(params)[0] - h
    ox4 = max(ox + s * bb.ymax + 1.0 + s4 * 14, page.size[0] - dr.EDGE - s4 * 25 - 0.2)
    o4 = np.array([ox4, page.top - 2.3])
    L = lambda p: o4 + s4 * np.asarray(p, dtype=float)  # noqa: E731
    bevel, z_h = tail.bevel_width(params), tail.hinge_z(params)
    g = tail.hinge_gap / 2
    fixed = np.array([[-13, -t / 2], [-g, -t / 2], [-g, t / 2], [-13, t / 2]])
    moving = np.array([[g, -t / 2], [22, -t / 2], [22, t / 2], [g + bevel, t / 2]])
    t_tape = max(tail.hinge_tape["thickness"], 0.15)  # Drawn thick enough to see
    tape = np.array([[-tail.hinge_tape["width"] / 2, z_h - t_tape], [tail.hinge_tape["width"] / 2, z_h - t_tape], [tail.hinge_tape["width"] / 2, z_h], [-tail.hinge_tape["width"] / 2, z_h]])
    fl, _, ft = tail.horn_foot
    horn = np.array([[x_h, t / 2], [x_h + fl, t / 2], [x_h + fl, t / 2 + ft], [x_h + 3, t / 2 + tail.horn_height], [x_h, t / 2 + tail.horn_height]])
    z_hole = tail.horn_hole_z(params)
    hole = np.array([x_h + 1.5, z_hole])

    def turned(p, deg):
        c_, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return (np.asarray(p) - [0, z_h]) @ np.array([[c_, s_], [-s_, c_]]) + [0, z_h]

    for deg in (tail.travel, -tail.travel):
        for poly in (moving, horn):
            page.ax.add_patch(mpatches.Polygon(L(turned(poly, deg)), closed=True, fc="none", ec=dr.DIM, lw=dr.THIN, ls=(0, (3, 2)), zorder=2))
    page.polygon(L(fixed), lw=dr.THIN * 1.5, fill=FILL["balsa"], zorder=3)
    page.polygon(L(moving), lw=dr.THIN * 1.5, fill="#f4e4c0", zorder=3)
    page.polygon(L(horn), lw=dr.THIN * 1.5, fill=FILL["printed"], zorder=3)
    page.ax.add_patch(mpatches.Circle(L(hole), s4 * tail.horn_hole_diameter / 2, fc="w", ec="k", lw=dr.THIN, zorder=5))
    page.line([L(hole), L([-13, z_hole - 1.2])], color="#b03030", lw=1.0, zorder=6)
    page.arrowhead(L([-9, z_hole - 0.93]), L([-13, z_hole - 1.2]))
    page.polygon(L(tape), lw=dr.THIN, fill="#4a90d9", zorder=6)
    page.leader(L([-2.4, z_h - t_tape / 2]), L([-13, z_h - 2.6]), "hinge tape: this face only")
    z_s = -t / 2 - tail.hinge_tape["thickness"] - tail.spring_wire / 2 - 0.4  # Drawn clear of the tape
    page.line([L([-tail.spring_legs[0], z_s]), L([tail.spring_legs[0], z_s])], color="#3050a0", lw=1.4, zorder=6)
    page.text(L([-13, tail.horn_height + t / 2 + 6]), "Hinge and horn, section, 4:1 (inside of the V up)", weight="bold")
    page.text(L([-13, z_hole + 0.6]), "pull line, to the servo", size=dr.FONT - 0.5)
    y_spring = tail.spring_path(params)[:, 1]
    page.text(L([-13, z_s - 4.2]), f"return spring: {tail.spring_thou} thou music wire, legs {tail.spring_legs[0]:g},\n{tail.spring_legs[1]:g} along the hinge, on the outer face,\n"
              + (f"bent to {tail.return_spring(params, perf)['free']:.0f} deg out of the V when free,\n" if "dive_speed" in perf else "") + f"Y {y_spring.min():.1f} to {y_spring.max():.1f} from the boom's axis", size=dr.FONT - 0.5)
    page.dimension(L([16, z_h]), L([16, z_hole]), -0.25, f"{tail.horn_hole_arm:g} arm")
    page.angle(L([0, z_h]), s4 * 23.5, 0, tail.travel, f"{tail.travel:g}°")
    page.angle(L([0, z_h]), s4 * 23.5, 0, -tail.travel, f"{tail.travel:g}°")
    # The lines' run, side view of the airplane, to scale
    lines = pod.pull_line_paths(params)[1]
    span = lines[-1][0] - lines[0][0]
    n, sr = dr._choose((span + 40, 60), (page.width - 1.0, 1.5))
    yr = page.bottom + 1.05
    o5 = np.array([dr.EDGE + 0.4 - sr * (lines[0][0] - 20), yr])
    R = lambda p: o5 + sr * np.asarray(p, dtype=float)  # noqa: E731
    x_b = np.array([lines[0][0] - 20, params["x_tail"] * MM])
    rad = np.array([pod.boom_radius(params, x) for x in x_b])
    page.polygon([R([x_b[0], zb - rad[0]]), R([x_b[1], zb - rad[1]]), R([x_b[1], zb + rad[1]]), R([x_b[0], zb + rad[0]])], lw=dr.THIN, fill=FILL["boom"])
    page.line([R(q) for q in lines[:, [0, 2]]], color="#b03030", lw=0.8, zorder=6)
    page.text((dr.EDGE + 0.4, yr + 0.95), f"The right line's run, side view, 1:{n:g}; the left's is its mirror image", weight="bold")
    names = ["servo, at the brick", "into the wing's pylon", "out of it", "guide", None, "horn"]
    for q, name in zip(lines, names):
        if name:
            page.line([R([q[0], q[2]]), R([q[0], zb - 14])], color=dr.DIM, lw=dr.THIN, zorder=5)
            page.text(R([q[0], zb - 15]) + [0, -0.12], f"{name}\nx {q[0]:.1f}", ha="right" if name in ("guide",) else "left" if name != "horn" else "left", size=dr.FONT - 0.5)
    trim = perf.get("elevator")
    _note(page, (dr.EDGE, yr - 0.95 + 0.0), [f"Throws: {sequence.throw_text(params, perf)}."
          + (f" The glide's trim: {abs(trim):.1f} deg {'out of' if trim >= 0 else 'into'} the V." if trim is not None else "")], 120)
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
    rails = jig._rails(params)
    layers = [lay for lay in dr.section_layers(params, y) if lay[0] not in ("film",)]
    tails = [p for p in ctx["parts"] if p.name == "rib_01_tail"]
    pieces = [("rib", dr.rib_xz(p, p.outline)) for p in tails]
    cradle = jig._cradle_section(params, y, rails)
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
    for rail in rails:
        a, b_ = (float(np.interp(y, rail.y, rail.x_extent()[:, k])) for k in (0, 1))
        page.polygon(Q([[a, zb], [b_, zb], [b_, rail.top(y)], [a, rail.top(y)]]), fill=FILL["printed"], lw=dr.THIN * 1.5, zorder=2)
    rests = jig._rests(params, rails)
    for rest in rests:
        k = int(np.argmin(np.abs(rest.y - y)))
        page.polygon(Q(rest.sections[k]), fill=FILL["printed"], lw=dr.THIN * 1.5, zorder=2)
    for _, pts in pieces:
        page.polygon(Q(pts), fill=FILL["balsa"], lw=dr.THIN, zorder=3)
    dr._draw_layers(page, layers, Q)
    # Callouts below the board: numbered, left to right
    st = builtup.station(params, y)
    spots = [("cradle of the D-box: printed, 3 walls, 15% infill" if built_up else "cradle of the nose: the lower offcut of its foam block", [cradle[:, 0].min() + 0.35 * np.ptp(cradle[:, 0]), zb + 3])]
    if built_up:
        spots.insert(0, ("shelf at the leading edge's height: tape the sheets' front edges to it", [cradle[:, 0].min() + 6, cradle[-1, 1]]))
    for rail, name in zip(rails, ("front rail: a pocket for each rib's front tab", "rear rail: for the rear tabs")):
        spots.append((name, [float(rail.x_center(y)), zb + 1.5]))
    spots.append(("spar caps and web", [st.x_spar, float(st.to_half(np.array([st.xs, st.cap_frame(True)[0][1]]))[1])]))
    if rests and rests[0].y[-1] >= y:
        spots.append(("TE strip on its rest", [float(rests[0].x_center(y)), zb + 6]))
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
    top = zb + h - jig.FENCE_OVER
    page.polygon(R([[y_f, zb], [y_f + t, zb], [y_f + t + (top - zb) * c, top], [y_f + (top - zb) * c, top]]), fill=FILL["balsa"], lw=dr.THIN * 1.5)
    rh = float(rails[1].top(0.0)) - zb
    page.polygon(R([[y_f + t + 0.05, zb], [y_f + 16, zb], [y_f + 16, zb + rh], [y_f + t + 0.05 + rh * c, zb + rh]]), fill=FILL["printed"], lw=dr.THIN * 1.5)
    page.line([R([y_f - jig.FENCE_DEPTH - 3, zb]), R([y_f + 20, zb])], lw=dr.OUTLINE)
    page.text(R([y_f - jig.FENCE_DEPTH, zb + h]) + [0, 0.12], f"At the root, from behind, 2:1: the root rib leans {params['wing_dihedral']:.2f} deg outboard", weight="bold")
    page.text(R([y_f - jig.FENCE_DEPTH + 2, zb + h / 2]), "root fence:\nremove first", size=dr.FONT - 0.5, zorder=9)
    page.text(R([y_f + 18, zb + h * 0.7]), "root rib\n(its tail)", size=dr.FONT - 0.5)
    page.text(R([y_f + 18, zb + rh / 2]), "rail: its root pocket is\nopen toward the fence", size=dr.FONT - 0.5)
    return [page]
