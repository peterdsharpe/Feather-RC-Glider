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
from feather.cad import assembly, builtup, jig, pod, tail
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
    """The pod across: the shell's halves, the tray, the battery's slot, straps and hatch, and the lines' notch; and how the
    shell goes on."""
    from feather import drawings as dr

    if pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: pod across", dr.TABLOID, "2:1")
    page.heading("The pod across, 2:1, seen from ahead: what the shell holds, and how it opens",
                 "The bottom half of the shell is glued on; the top half sits over its lip and is only taped, so that the brick, the leads and the lines stay within reach.\n"
                 "The battery leaves through the hatch below, once its two rubber straps are off their stubs.")
    fills = dict(motor_mount="#d0b0a0", avionics_mount=FILL["printed"], pod_shell_bottom="#9fc5e8", pod_shell_top="#b6d7a8", pod_hatch="#f9cb9c",
                 boom=FILL["boom"], brick="#ffd0d0", battery="#d0d0ff", battery_strap_front="#806040", battery_strap_rear="#806040")
    shapes = {p.name: assembly.part_shape(p) for p in ctx["parts"] if p.name in fills or p.name.startswith("pull_line")}
    fills.update({k: FILL["wire"] for k in shapes if k.startswith("pull_line")})
    lay, strap = pod.avionics_layout(params), pod.strap_stations(params)[1]
    x_brick = float(np.clip(strap + 5, lay["brick"][0] + 3, lay["brick"][1] - 3))
    x_taper = pod.parting_line(params)[2][0]
    y_line, z_line = pod.linkage_hole, pod.pull_line_paths(params)[1][0][2]
    xb, zb = pod.boom_radius(params, strap), geo.boom_z * MM
    s = 2 / dr.IN
    top = page.top - 1.0
    z_hi, z_lo = lay["brick"][3] + 4, lay["battery"][2] - 6
    cuts = [("Through the rear strap", strap, 0.0), ("Through the brick", x_brick, 0.0), ("At the lines' notch", pod.shell_end(params) - 2.5, 0.0), ("Opened", x_brick, 1.0)]
    labels = {}
    for k, (title, x, apart) in enumerate(cuts):
        o = np.array([dr.EDGE + 1.75 + 3.95 * k, top - s * (z_hi + 14)])
        drawn = []
        for name, shape in shapes.items():
            if apart and name.startswith("battery_strap"):
                continue
            piece = _slab(shape, x - 0.02, x + 0.02)
            if not piece.Solids():
                continue
            dz = apart * {"pod_shell_top": 13.0, "pod_hatch": -15.0, "battery": -9.0}.get(name, 0.0)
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
                       ("avionics_mount", "avionics mount: tray above, slot below, on the boom"), ("brick", "brick"), ("battery", "battery"), ("battery_strap_rear", "rubber strap, under the cell and round its stubs"),
                       ("boom", "boom")):
        page.ax.add_patch(mpatches.Rectangle((dr.EDGE, y - 0.02), 0.22, 0.13, fc=fills[name], ec="k", lw=dr.THIN))
        page.text((dr.EDGE + 0.32, y), text)
        y -= 0.21
    (x_a, _), (x_b, _) = pod.parting_line(params)[1:3]
    _note(page, (dr.EDGE + 5.2, page.bottom + 2.1), [
        f"- Parting: through the middle of each cross-section, where it is widest, so each half draws straight off. From x {x_a:.1f} to {x_b:.1f} it is level, at z {pod.parting_line(params)[1][1]:.1f}",
        f"- Lip on the bottom half, x {x_a + 0.5:.1f} to {x_b - 0.5:.1f}: {pod.shell_wall:g} thick, {pod.shell_lip:g} up inside the top half, {pod.shell_lip_gap:g} of room",
        f"- The top half's notch, {2 * y_line + pod.linkage_hole:.1f} wide, from the boom up past the lines at z {z_line:.1f}: they stay tied while it comes off",
        f"- Order: boom in the motor mount; avionics mount and wing mount on from the tail; brick; bottom half; lines tied; top half; tape",
        f"- Straps at x {pod.strap_stations(params)[0]:.1f} and {strap:.1f}, on stubs {pod.strap_stub[1]:g} long, {pod.strap_stub[0]:g} dia; boom {2 * xb:.1f} dia there, its axis at z {zb:.1f}"], 105)
    return [page]


def sheet_wing_mount(params, perf, ctx):
    from feather import drawings as dr

    if pod.has_spar_tube(params):
        return []
    page = dr.Page("Detail: wing mount", dr.TABLOID, "1:1; frames 2:1")
    page.heading("Wing mount: a saddle that carries the wing at the spar and under the root ribs, and slides on the boom until it is glued",
                 "Printed, LW-PLA. x aft from the root's leading edge, z up.\n"
                 + "\n".join(textwrap.wrap(sequence.balance_text(params) + ".", 200)))
    mount = pod.wing_mount(params).val()
    s_ = pod.saddle_layout(params)
    c = params["wing_chords"][0] * MM
    zb = geo.boom_z * MM
    boom = _slab(pod.boom(params), -15, c + 15)
    pegs = [assembly.stock_shape(p) for p in ctx["parts"] if p.name.startswith("wing_peg")]
    s = 1 / dr.IN
    # Side view, with the wing's root section
    o = np.array([dr.EDGE + 1.6 - s * 0, page.top - 2.0])
    root = dr.wing.section(params, 0.0)
    Q = _draw(page, [(boom, FILL["boom"]), (mount, FILL["printed"]), *[(p, FILL["fastening"]) for p in pegs]], "side", o, s)
    page.polygon(Q(np.concatenate([np.stack([root[0], root[2]], 1), np.stack([root[0], root[1]], 1)[::-1]])), lw=dr.THIN * 1.5, fill="#f4e8cc", zorder=6)
    page.text(Q([-15, 26]), "Side view, 1:1, with the wing's root section", weight="bold")
    z_low = s_["z_peg"] - 5
    for x, z in ((0.0, 0.0), (s_["x_front"], s_["z_peg"]), (s_["x_spar"], zb), (sequence.balance(params)["x"], zb), (s_["x_rear"], s_["z_peg"])):
        page.line([Q([x, z]), Q([x, z_low - 3])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    for k, (x, text) in enumerate(((s_["x_front"], "front peg"), (s_["x_spar"], "spar"), (sequence.balance(params)["x"], "target CG"),
                                   (s_["x_rear"], "rear peg"))):
        page.dimension(Q([0, z_low]), Q([x, z_low]), -0.2 - 0.24 * k, f"{text} {x:.1f}", text_side=1)
    page.dimension(Q([-12, s_["z_peg"]]), Q([-12, 0]), 0.15, f"{-s_['z_peg']:.1f}")
    page.dimension(Q([-12, zb]), Q([-12, 0]), 0.5, f"boom axis {-zb:.1f}")
    # Top view of the mount alone
    o2 = np.array([o[0], Q([0, z_low])[1] - 2.25])
    Q2 = _draw(page, [(mount, FILL["printed"]), *[(p, FILL["fastening"]) for p in pegs]], "top", o2, s)
    page.text(Q2([-15, 19]), "Top view, 1:1 (left wing below); the spar bulkhead lies under both bottom caps, swept with them", weight="bold")
    page.dimension(Q2([-3, -s_["half"]]), Q2([-3, s_["half"]]), 0.12, f"{2 * s_['half']:.1f}")
    # The frames, as slices, from ahead
    s2 = 2 / dr.IN
    y3 = page.bottom + 1.45
    slope = abs(s_["slope"]) * s_["half"]
    frames = [("Front frame", s_["x_front"] - 3.1, s_["x_front"] + 3.1), ("Spar bulkhead", s_["x_spar"] - 3.2, s_["x_spar"] + 3.2 + slope),
              ("Between", 0.5 * (s_["x_spar"] + c), 0.5 * (s_["x_spar"] + c) + 2), ("Rear collar", s_["x_rear"] - 3.1, s_["x_rear"] + 3.1)]
    for k, (name, a, b) in enumerate(frames):
        o3 = np.array([dr.EDGE + 1.3 + 2.85 * k, y3])
        slices = [(_slab(mount, a, b), FILL["printed"])]
        Q3 = _draw(page, slices, "front", o3, s2)
        page.text(Q3([-14, 15.5]), f"{name}, x {a:.0f}-{b:.0f}, 2:1", weight="bold")
    lips = params["wing_construction"] in ("A", "H")
    _note(page, (dr.EDGE + 11.6, y3 + 1.2), [
        "- Seat under both root ribs, " + (f"lips {pod.seat_lip:g} beside them" if lips else "flat"),
        "- Bulkhead under both bottom spar caps" + (", a stop behind them" if lips else ""),
        f"- Pegs: {pod.peg_diameter:g} mm bamboo, {2 * (s_['half'] + pod.peg_overhang):.0f} long, glued in the lugs",
        f"- Bore: {pod.clearance:g} radial clearance on the boom; it slides {pod.slide_range(params)[0]:.0f} forward, {pod.slide_range(params)[1]:.0f} aft",
        f"- Two {pod.linkage_hole:g} holes over the boom pass the pull lines", "- Glue the three collars last"], 50)
    return [page]


def sheet_root_joint(params, perf, ctx):
    from feather import drawings as dr

    b = builtup._brace(params)
    y0, y1, _ = builtup.web_span(params)
    root = builtup.station(params, 0.0)
    g = np.radians(params["wing_dihedral"])
    part = next(p for p in builtup.parts(params) if p.name == "dihedral_brace")
    uv = np.asarray(part.outline)
    y_s = b["y0"]  # Where the plane of symmetry meets the half at the spar's height: both halves are drawn from there
    reach = min(b["arm"] + 12.0, 32.0)
    ahead, behind = 9.2 + max(0.0, -b["slope"] * reach), 11.0 + max(0.0, b["slope"] * reach - 9.0)
    tall = ahead + behind + np.ptp(uv[:, 1]) + (reach - b["arm"]) * np.sin(g) + 3  # Of both views [mm]
    n = next((k for k in (5, 4, 3, 2) if tall * k / dr.IN < 5.4), 1)
    s = n / dr.IN
    page = dr.Page("Detail: root joint", dr.TABLOID, f"{n}:1")
    page.heading(f"Root joint at {n}:1: the dihedral brace, on edge between the spar caps, in the web's place",
                 f"{b['thickness']:g} mm carbon plate, {2 * b['arm']:.1f} long. Its edges are glued to the caps' inner faces with slow epoxy.")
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
            a, c = max(pts[:, 0].min(), root.x_spar - 8), min(pts[:, 0].max(), root.x_spar + 11)
            for side in (1, -1):
                page.polygon([P(0, a), P(side * root.t_rib, a), P(side * root.t_rib, c), P(0, c)], lw=dr.THIN, fill=FILL["balsa"], zorder=2)
    x_b, t_b = b["x"], b["thickness"]
    page.polygon([P(-b["arm"], x_b - t_b / 2), P(b["arm"], x_b - t_b / 2), P(b["arm"], x_b + t_b / 2), P(-b["arm"], x_b + t_b / 2)],
                 lw=dr.OUTLINE, fill="#444444", zorder=6)
    page.text([P(-reach, 0)[0], page.top - 0.85], "Plan, top cap and sheet off, both halves laid flat (leading edge up)", weight="bold")
    page.line([P(0, root.x_spar - 8.5), P(0, root.x_spar + 11)], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.dimension(P(0, x_b + t_b / 2), P(b["arm"], x_b + t_b / 2), -0.75, f"arm {b['arm']:.1f}; the web starts here, y {y0:.1f} on the plan", text_side=1)
    if params["wing_construction"] in dr.RIBBED or abs(b["slope"]) > 0.02:  # How the left half comes on: along its caps
        u = np.array([1.0, b["slope"]])
        tail_, tip = np.array([-reach, xs[-1] - 7.0]), np.array([-reach + 12.0, xs[-1] - 7.0 - 12.0 * b["slope"]])
        page.arrowhead(P(*tail_), P(*tip))
        page.line([P(*tail_), P(*tip)], color=dr.DIM, lw=dr.OUTLINE, zorder=9)
        page.text(P(-reach, tip[1]) + [0, 0.12], f"the left half slides on this way, along its caps ({np.degrees(np.arctan(u[1])):.1f} deg aft)", size=dr.FONT - 0.5)
    page.dimension(P(reach + 1, xs[-1] - w / 2), P(reach + 1, xs[-1] + w / 2), 0.15, f"cap {w:.1f}")
    page.dimension(P(-b["arm"] - 1, x_b + t_b / 2), P(-b["arm"] - 1, x_b - t_b / 2), 0.3, f"{t_b:g}")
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
            z_in = np.array([float(st.stack_inner(upper, st.xs + b["x"] - st.x_spar)) for st in sts])
            z_out = z_in + (1 if upper else -1) * root.stack
            quad = [[side * (y * np.cos(g) - z * np.sin(g)), y * np.sin(g) + z * np.cos(g)] for y, z in
                    [*zip(y_s + ys, z_in), *zip(y_s + ys[::-1], z_out[::-1])]]
            page.polygon([E(q) for q in quad], lw=dr.THIN, fill="#9a9a9a", zorder=3)
    page.polygon(E(uv), lw=dr.OUTLINE, fill="#666666", zorder=4)
    page.text(E([-reach, z_top]) + [0, 0.15], "Brace from behind, as it stands in the airplane, between the caps (its outline before its edges are filed to their slope)", weight="bold")
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    page.dimension(E([lo[0], lo[1]]), E([hi[0], lo[1]]), -0.45, f"{hi[0] - lo[0]:.1f}", text_side=1)
    mid = uv[np.abs(uv[:, 0]) < 0.05][:, 1]
    page.text(E([0.0, mid.max() + root.stack]) + [0, 0.2], f"{np.ptp(mid):.2f} deep at the middle", ha="center", size=dr.FONT - 1, zorder=9)
    out = uv @ [np.cos(g), np.sin(g)]  # Along the right half
    end = uv[out > out.max() - 0.01]
    page.dimension(E(end[np.argmin(end[:, 1])]), E(end[np.argmax(end[:, 1])]), -0.35, f"{np.linalg.norm(end[np.argmax(end[:, 1])] - end[np.argmin(end[:, 1])]):.2f}")
    _, tops, bots = builtup._brace_edges(params, b["x"], b["thickness"], b["y1"])
    filed = (tops - bots)[[0, -1]]
    _note(page, (dr.EDGE, page.bottom + 1.0), [
        part.label[0].upper() + part.label[1:] + ".",
        f"Filed, it is {filed[0][0]:.2f} deep at its front face and {filed[0][1]:.2f} at its aft face at the middle, {filed[1][0]:.2f} and {filed[1][1]:.2f} at its ends: as "
        "deep as passes between the caps all the way in, so that it stops home on their taper. The root ribs are cut back to let it by.",
        f"Each half's caps are swept {np.degrees(np.arctan((xs[-1] - xs[0]) / reach)):.1f} deg and rise {params['wing_dihedral']:.2f} deg; the plate "
        f"is straight, {x_b - x_0:.2f} behind the caps' middle at the plane of symmetry, and crosses it halfway along each arm. Abrade its edges and the caps. It goes into the right half on the "
        "jig; the left half slides on along its caps when the halves are joined. Proof-load the joint before covering (notes)."], 120)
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
    page.text(Q([-bb.ymax, bb.zmax]) + [0, 0.23], f"From ahead, {n2:g}:1", weight="bold")
    v = np.radians(params["vtail_dihedral"])
    r = 1.05 * bb.ymax / np.cos(v)
    for side in (1, -1):
        page.line([Q([0, zb]), Q([side * r * np.cos(v), zb + r * np.sin(v)])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.line([Q([0, zb]), Q([bb.ymax * 1.1, zb])], color=dr.DIM, lw=dr.THIN, ls=(0, (6, 2, 1, 2)), zorder=8)
    page.text(Q([bb.ymax * 0.55, zb]) + [0, 0.05], f"{params['vtail_dihedral']:.2f}° up", size=dr.FONT - 0.5, zorder=9)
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
    page.text(L([-13, z_s - 4.2]), f"return spring: 9 thou music wire, legs {tail.spring_legs[0]:g},\n{tail.spring_legs[1]:g} along the hinge, on the outer face", size=dr.FONT - 0.5)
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
    names = ["servo, at the brick", "wing mount's last passage", "guide", None, "horn"]
    for q, name in zip(lines, names):
        if name:
            page.line([R([q[0], q[2]]), R([q[0], zb - 14])], color=dr.DIM, lw=dr.THIN, zorder=5)
            page.text(R([q[0], zb - 15]) + [0, -0.12], f"{name}\nx {q[0]:.1f}", ha="right" if name in ("guide",) else "left" if name != "horn" else "left", size=dr.FONT - 0.5)
    trim = perf.get("elevator")
    _note(page, (dr.EDGE, yr - 0.95 + 0.0), [f"Throws: {sequence._throw()}, from the fixed panel's plane."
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
    fence = jig._dihedral_gauge(params).BoundingBox()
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
