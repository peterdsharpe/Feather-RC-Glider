"""
CAD of Feather's V-tail: the two panels, their printed horns, the printed mount and glass straps that hold them
on the boom, and the pushrods that move them.

Units: CadQuery works in millimeters, so every shape here is in mm, in geometry axes (see
`feather.geometry`: x aft, y right, z up, origin at the wing root leading edge) unless a function says
it is in the panel's own, flat frame. Parameters come in meters and degrees, as everywhere else.

Each panel is cut from the design's sheet (`params["vtail_sheet_thickness"]`, and its skins) to the planform of
`feather.geometry.make_vtail`: its chords at `geometry.vtail_stations`, on one straight, unswept hinge line with
`vtail_hinge_fraction` of each chord ahead of it. It is placed as the model places it (`geometry.vtail_point`):
the sheet's mid-plane turned about the hinge line, which crosses the boom's axis at x_tail, by `vtail_incidence`
and then by `vtail_dihedral`. The panel is cut in two along the hinge line, into the fixed part, with a root tab
that is glued into the tail adapter, and the ruddervator, its root toed in to clear the other one (`moving_ends`), hinged by tape over the 0.2 mm gap between them on the outer
face alone (tape on both faces would have to stretch: the surface turns about one of them), its leading edge beveled
back from that face so that it swings +/- 25 deg about it. A horn printed in PLA, glued on the ruddervator inside the V, its
hole over the hinge, is pushed and pulled by a carbon rod from its servo in the brick (`pushrod_paths`): both ways, so there is
no return spring, and the servo carries only the air's moment (`pushrod_loads`). Each rod is one straight length outside the
boom, level over it through the wing mount's passages (`rod_passage`) and printed guides (`pushrod_guides`), and bends of itself over the last guide up to its horn, which holds it
against one side of the guides, without play. Its ends are of music wire, bent through the horn's and the servo's holes; a V in
the front one, squeezed or opened with pliers, sets the length.

The mount is the tail adapter of `geometry.vtail_adapter`: a printed LW-ASA sleeve over the rear end of the boom,
with a socket for each panel's root tab, as deep as the tab and as long as the fixed
part's root chord. It is one form of a few smooth faces (`mount_sections`), closed in front by a ramp round the boom so that
nothing catches grass, and flat behind, just ahead of the ruddervators, whose roots fill most of its wake. The print is only the jig that sets the panels' angles. The load goes past it in two plies of glass (`strap_paths`): one from each panel's outer face under the
boom to the other's, one from inner face to inner face over it (`strap_margins`).

`parts(params)` returns every part of the tail as `feather.cad.parts` types, in the airplane's frame: the panels' core
and skins as FlatParts placed on both sides (the left one's outline turned over, so that no placement reflects), the
hinge tapes, the horns, the adapter, its straps, and the pushrods with their guides and wire ends.

`templates` writes a 1:1 cutting template of the right panel (DXF and SVG); the left panel is its mirror
image, so cut it from the same template turned over.

Dimensions measured on the 2023 STLs (CAD/STLs in the git history before 2026-12-27, in mm):
    VTail Mount: sleeve bore 5.1 mm, wall about 1.2 mm; linkage guide tube with a 2.5 mm bore on top.
    VTail panel horn: 7 mm above the panel, 1.2 mm thick, its hole 5.5 mm from the hinge.
"""

import sys
from pathlib import Path

import aerosandbox.numpy as np
import cadquery as cq
import numpy as onp

from feather import geometry as geo
from feather import hardware as hw
from feather import structure
from feather.cad.parts import FlatPart, SolidPart, StockPart

MM = 1e3  # Millimeters per meter

### Panel, in mm. Balsa comes in sheets of stock thickness, so the thickness does not scale with the panel;
# nor do the hardware-driven sizes (horn, clearances).
hinge_gap = 0.2  # Between the fixed part and the ruddervator, bridged by the tape (judged)
bevel = hw.vtail_bevel  # Of the ruddervator's leading edge, from the sheet's normal, back from the taped face [deg]
travel = hw.ruddervator_travel  # Of each ruddervator, either way [deg]
gap = hw.ruddervator_gap * MM  # Clearance around moving parts, total
horn_thickness = 1.2  # Spanwise: it breaks between its printed layers before its foot comes off the skin
horn_hole_arm = 8.0  # Of the pushrod, from the hinge axis, normal to the panel: `travel` either way takes 6.8 mm of a servo's stroke
horn_top = 3.2  # Width of the fin round the hole
horn_foot = (10.0, 9.0, 0.6)  # Chordwise, spanwise and thick, its corners round (`horn_corner`): as wide as that, a knock breaks the fin before the foot tears the skin off the core (`feather.analysis.horn`)
horn_corner = 3.5  # Radius: what is left straight in front is wider than the fin

### Pushrods, in mm
rod_diameter = 0.7  # Pultruded carbon
rod_density, rod_modulus = 1600.0, 130e9  # [kg/m^3], [Pa] (standard-modulus carbon, as the wing's caps)
wire_diameter = 0.5  # Music wire, of each rod's two ends
wire_density, wire_modulus = 7850.0, 200e9  # [kg/m^3], [Pa]
horn_hole_diameter = wire_diameter  # Printed undersize, drilled to the wire
rod_friction = 0.25  # Of a carbon rod on printed PLA (judged)
hole_play = 0.02  # Of the wire in the horn's and the servo's holes, each, once drilled to the wire (judged)
rod_lap = 12.0  # Of each wire end along its rod, bound with thread and CA (judged: 1 MPa in the glue at 13 N)
rod_overhang = 8.0  # Of the bare wire from the rod's end to the horn's hole (judged)
guide_spacing = 95.0  # The most between guides: what keeps a rod from buckling (`pushrod_loads`)
guide_bore = 1.0  # Slides on the rod, which leans on one side of it
last_guide_shift = (1.0, 2.0)  # Of the last guide's bores from the others', out and up: the rod's bend then goes over two guides, and stays off the boom and the other rod (judged)
guide_wall, guide_length = 0.6, 2.5  # Round the bores, and along the boom (judged)
guide_foot = 1.5  # Half width of a guide's web at the boom's axis, short of the boom's sides (judged)
servo_stroke = 7.0  # The least of the brick's linear servos, end to end (judged from Spektrum's like ones, 7 to 9 mm: MEASURE it, Buzzard publishes none)
adjuster = (4.0, 8.0, 3.0)  # The V in the front wire: where it starts and ends behind the brick, and how far it stands out
adjuster_range = 1.0  # What squeezing or opening the V gives, either way (judged)
trim_step = 0.035  # Of the rod, a click of the transmitter's trim: 0.5% of the stroke (judged)

### Mount, in mm (its wall, bore and sockets from `geometry.vtail_adapter`)
slot_clearance = hw.vtail_socket_clearance * MM  # Of each socket on the sheet's thickness, total
glue_ring = 10.0  # Of the epoxy round the boom, along it, at the front of the sleeve alone: warmed, or cut round, it lets go; behind it dry thread takes up the play (judged; `strap_margins`)
adapter_ramp = 8.0  # Of the fairing ahead of the sockets, down to the boom (judged)
strap_bend = 4.0  # The least radius that the strap between the panels is bent to, lying in the V (judged)

### Straps, in mm: one ply each of the wing's glass cloth, its threads along and across the strap (`hardware.glass_ply`)
strap_lap = hw.vtail_strap_lap * MM  # On each panel past its socket
strap_edge = 1.0  # Short of the panel's leading edge
strap_drawn = 0.12  # Its thickness in the CAD, for the eye: the ply is four times thinner
strap_strength = 0.67 * 440e6  # In tension, threads along it: woven glass at 50% fibre by volume [PC, from memory: check], at 2/3 for a hand layup's 35%, as `hardware.vtail_skins`
bond_strength = 3e6  # Of epoxy on sanded carbon or glass, pulled or sheared [Pa] (judged, low)

### Hinge, in mm (judged: the 2023 drawing names it, gives no sizes)
hinge_tape = dict(width=hw.vtail_hinge_tape_width * MM, thickness=0.05, density=1200.0)  # Clear tape (polypropylene film and its adhesive)


### The panels' edges, in mm
te_taper, te_thickness = hw.vtail_rear_taper * MM, hw.vtail_rear_thickness * MM  # A skinned core's rear is sanded from both faces, over so far, to so thin, before the skins go on (judged)


blank_margin = 5.0  # Of a skinned panel's blank over its outline, but at the trailing edge, where the taper ends on the outline [mm] (judged)
LAYUP_PRESSURE = 5e3  # On the panels' skins while they cure [Pa] (judged: 50 g on each cm^2)


def blank(params: dict):
    """(length, width) [mm] of the blank that a skinned panel is cut from, `blank_margin` over its outline, but at the trailing edge; None without skins."""
    if hw.vtail_skins.get(params.get("vtail_skin")) is None:
        return None
    points = onp.vstack([onp.asarray(v, dtype=float) for v in outlines(params).values()])
    return tuple(float(v) for v in onp.sort(onp.ptp(points, axis=0) + [blank_margin, 2 * blank_margin])[::-1])


def taper_line(params: dict) -> tuple:
    """How far behind the hinge line [mm] the core's taper starts, at the ruddervator's root and at the tip: `te_taper` ahead of the trailing edge."""
    ys, x_le, chord = planform(params)
    return tuple(float(onp.interp(y, ys, x_le + chord)) - float(hinge_x(params)) - te_taper for y in (root_stations(params)[2], ys[-1]))


def printed_mass(part: cq.Workplane, density: float) -> float:
    """The mass [kg] of a part [mm] at a solid density [kg/m^3]: for a print, at 100 % infill."""
    return part.val().Volume() * 1e-9 * density


def panel_thickness(params: dict, y=0.0) -> float:
    """Of each V-tail panel [mm]: the sheet's, with its skins, `y` [mm] out along the panel: all that it loses on the way to the tip is sanded off its inner face, so that the hinge stays straight."""
    return float(geo.vtail_sheet_thickness(params, y / (params["vtail_panel_span"] * MM))) * MM


def adapter(params: dict) -> dict:
    """`geometry.vtail_adapter`, its lengths in mm."""
    return {k: float(v) * (1 if k == "mass" else MM) for k, v in geo.vtail_adapter(params).items()}


def planform(params: dict):
    """
    The planform of one panel in its own flat frame [mm]: X aft from the root leading edge, Y along the span from
    the boom axis. Returns (y, x_le, chord) at the stations of `geometry.vtail_stations`.
    """
    chord = geo.vtail_chords(params) * MM
    y = np.asarray(geo.vtail_stations(params), dtype=float) * params["vtail_panel_span"] * MM
    h = params["vtail_hinge_fraction"]
    return y, h * chord[0] - h * chord, chord


def hinge_x(params: dict, y=0.0):
    """X of the hinge line [mm] in the panel's flat frame: straight and unswept, at `vtail_hinge_fraction` of every
    chord."""
    _, _, chord = planform(params)
    return params["vtail_hinge_fraction"] * chord[0] + 0 * np.asarray(y)


def bore_radius(params: dict) -> float:
    """Of the mount's bore over the rear end of the boom [mm]."""
    return adapter(params)["bore_radius"]


def root_stations(params: dict):
    """
    Where each panel starts, along its span from the boom axis [mm]: (y_tab, y_fixed, y_moving).

    The root tab runs from y_tab, the sleeve's surface, to y_fixed, in its socket; the fixed part of the panel
    starts at y_fixed; the ruddervator's trailing edge starts at y_moving (`moving_ends`), far enough out that,
    deflected `travel` degrees into the V, it clears the plane of symmetry (and so the other ruddervator) by `gap`
    with the chord it has there.
    """
    a = adapter(params)
    return a["tab_root"], a["tab_tip"], moving_ends(params)[1]


def moving_ends(params: dict) -> tuple:
    """Where the ruddervator's root starts along the panel's span [mm], at the hinge and at the trailing edge (`geometry.vtail_moving_ends`): one straight cut between them."""
    return tuple(float(v) * MM for v in geo.vtail_moving_ends(params))


def moving_cut(params: dict, x) -> float:
    """y [mm] of the ruddervator's root cut at `x` in the panel's flat frame."""
    ys, x_le, chord = planform(params)
    y0, y1 = moving_ends(params)
    x0 = float(hinge_x(params)) + hinge_gap / 2
    return y0 + (y1 - y0) * (x - x0) / (float(onp.interp(y1, ys, x_le + chord)) - x0)


def tab_x(params: dict) -> tuple:
    """The chordwise extent of the root tab [mm], in the panel's flat frame: the fixed part's root, from its leading
    edge at y_fixed to the hinge."""
    ys, x_le, _ = planform(params)
    _, y_fixed, _ = root_stations(params)
    return float(np.interp(y_fixed, ys, x_le)), float(hinge_x(params)) - hinge_gap / 2


def hinge_z(params: dict) -> float:
    """Z of the hinge axis [mm] in the panel's flat frame: the outer face, where the tape is."""
    return -panel_thickness(params) / 2


def bevel_width(params: dict) -> float:
    """How far back the ruddervator's bevel reaches on its inner face [mm] from its leading edge on the taped one."""
    return panel_thickness(params) * float(np.tand(bevel))


def horn_hole_z(params: dict) -> float:
    """Z of the hole for the pushrod [mm] in the panel's flat frame: `horn_hole_arm` from the hinge axis."""
    return hinge_z(params) + horn_hole_arm


def horn_station(params: dict) -> tuple:
    """Where the horn's foot starts on the ruddervator [mm], in the panel's flat frame: (x, y) of its center; behind the
    bevel, and as near the boom as the ruddervator's root cut and the fin, past the sockets, allow."""
    x = float(hinge_x(params)) + max(gap, hinge_gap / 2 + bevel_width(params) + 0.1)
    return x, max(moving_cut(params, x + horn_foot[0]) + (gap + horn_foot[1]) / 2, root_stations(params)[1] + gap + horn_thickness / 2)


def horn_plan(params: dict) -> onp.ndarray:
    """The outline of the horn's foot [mm], in the panel's flat frame: (N, 2), closed."""
    (x, y), (length, width, _), r = horn_station(params), horn_foot, horn_corner
    a = onp.radians(onp.linspace(0, 90, 7))
    turn = [onp.stack([onp.cos(a + k * onp.pi / 2), onp.sin(a + k * onp.pi / 2)], 1) * r for k in range(4)]
    middles = [(length - r, width / 2 - r), (r, width / 2 - r), (r, r - width / 2), (length - r, r - width / 2)]
    points = onp.vstack([arc + m for arc, m in zip(turn, middles)]) + [x, y]
    return onp.vstack([points, points[:1]])


def horn_base(params: dict) -> float:
    """Z of the ruddervator's inner face under the horn [mm], in the panel's flat frame."""
    return hinge_z(params) + panel_thickness(params, horn_station(params)[1])


def horn_outline(params: dict) -> onp.ndarray:
    """The horn's fin, from the side [mm]: (x aft of the hinge, z in the panel's flat frame). It leans forward, so that its
    hole is over the hinge and moves alike either way."""
    x0, z = horn_station(params)[0] - float(hinge_x(params)), horn_base(params)
    top = horn_hole_z(params) + 1.6
    return onp.array([(x0, z), (x0 + horn_foot[0], z), (x0 + horn_foot[0], z + horn_foot[2]),
                      (horn_top / 2, top), (-horn_top / 2, top), (-horn_top / 2, top - horn_top), (x0, z + 2 * horn_foot[2])])


def outlines(params: dict) -> dict:
    """
    The cut outlines of the right panel in its flat frame [mm], as closed polygons {name: [(x, y), ...]}:
    the fixed part with its root tab, and the ruddervator. Each runs along the hinge, half the gap from it.

    The ruddervator's root is toed in (`moving_ends`): it runs on past the fixed part's, behind the adapter, as far as the other ruddervator lets it.
    """
    ys, x_le, chord = planform(params)
    y_tab, y_fixed, y_moving = root_stations(params)
    x_tab = tab_x(params)
    h = float(hinge_x(params))
    out = lambda y, x: [(float(np.interp(y, ys, x)), y)] + list(zip(x[ys > y], ys[ys > y]))  # noqa: E731
    x_te = x_le + chord
    # The root tab is the fixed part's root, carried in to the sleeve's surface
    fixed = [(x_tab[0], y_tab), (h - hinge_gap / 2, y_tab)]
    fixed += [(h - hinge_gap / 2, ys[-1])] + out(y_fixed, x_le)[::-1]
    ruddervator = [(h + hinge_gap / 2, moving_ends(params)[0]), (h + hinge_gap / 2, ys[-1])] + out(y_moving, x_te)[::-1]
    return {"fixed": fixed, "ruddervator": ruddervator}


def formed_sections(params: dict, piece: str, layer: str) -> list:
    """
    The closed sections [mm, the right panel's flat frame], (N, 3) each, root to tip, of a panel's `piece` ("fixed", "ruddervator") as it flies, of its `layer`: "core",
    "outer" or "inner" (the skins, on -Z and +Z; without skins the core is the whole panel). The outer face is flat; a core that thins toward the tip (`panel_thickness`) does so on the
    inner one. The front edge is a half circle, or the half ellipse `vtail_nose_length` long, sanded before the skins go on, but the tab's, which stays square in its socket; the
    ruddervator's front is beveled (`bevel`), its root section is the toed-in cut; its rear is sanded off evenly from both faces over the last `te_taper` to `te_thickness`, and the skins close over that.
    """
    ys, x_le, chord = planform(params)
    y_tab, y_fixed, y_moving = root_stations(params)
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    t_skin = skin["thickness"] * MM if skin else 0.0
    h, out, long = float(hinge_x(params)), [], params.get("vtail_nose_length")
    a = onp.radians(onp.linspace(-90, 90, 19))
    unit = onp.stack([1 - onp.cos(a), onp.sin(a)], 1)  # A half circle; and a square, its points at the same angles
    square = 1 - onp.cos(a) / onp.maximum(onp.abs(onp.cos(a)), onp.abs(onp.sin(a))), onp.sin(a) / onp.maximum(onp.abs(onp.cos(a)), onp.abs(onp.sin(a)))
    b = onp.radians(onp.linspace(30 if long else 78, 90, 7))  # Of the nose, as far forward as the skins go: a round one is sanded after them
    half = lambda y: geo.vtail_sheet_thickness(params, onp.asarray(y) / ys[-1]) * MM / 2  # noqa: E731
    if piece == "fixed":
        stations = [(y_tab, False), (y_fixed, False), (y_fixed + 1.0, True)] + [(y, True) for y in ys[ys > y_fixed + 1.5]]
    else:
        stations = [(None, None)] + [(y, None) for y in ys[ys > y_moving]]
    for y, nose in stations:
        if piece == "fixed":
            H = float(half(y))
            r, n = H - t_skin, long * MM if long else H
            x0, x1 = float(onp.interp(max(y, y_fixed), ys, x_le)), h - hinge_gap / 2
            if layer == "core":
                p = onp.vstack([[x0, 0] + (unit * [n, r] if nose else onp.stack(square, 1) * [H, r]), [[x1, r], [x1, -r]]])
            else:
                front = onp.stack([x0 + n * (1 - onp.cos(b)), onp.sin(b)], 1) if nose else onp.stack([onp.linspace(x0, x0 + n, len(b)), onp.ones(len(b))], 1)
                p = onp.vstack([front * [1, r], [[x1, r], [x1, H]], front[::-1] * [1, H]])
            y = onp.full(len(p), y)
        else:
            x0 = h + hinge_gap / 2
            x1 = float(onp.interp(y_moving if y is None else y, ys, x_le + chord))
            x2, slope = x1 - te_taper, onp.tan(onp.radians(bevel))
            at = lambda x: moving_cut(params, x) if y is None else y  # noqa: B023, E731
            H2 = float(half(at(x2)))
            r2, H0 = H2 - t_skin, float(half(at(x0 + bevel_width(params))))
            r0 = H0 - t_skin
            z_te = te_thickness / 2 if skin else r2  # A bare sheet's edge is only rounded off by hand
            back = lambda z: x0 + (z + H0) * slope  # The bevel  # noqa: B023, E731
            if layer == "core":
                p = onp.array([[back(-r0), -r0], [x2, -r2], [x1, -z_te], [x1, z_te], [x2, r2], [back(r0), r0]])
            else:
                lip = back(r0) if layer == "inner" else back(-r0)  # Of the skin's edge at the bevel, on the core and on its own face
                p = onp.array([[lip, r0], [x2, r2], [x1, z_te], [x1, z_te + t_skin], [x2, H2], [back(H0) if layer == "inner" else x0, H0]])
            y = at(p[:, 0]) * onp.ones(len(p))
        if layer == "outer":
            p = p * [1.0, -1.0]
        out.append(onp.c_[p[:, 0], y, p[:, 1] + half(y) - half(0.0)])  # The outer face at the hinge's height all along
    return out


def _deflect(part: cq.Workplane, params: dict, deflection: float) -> cq.Workplane:
    """Rotates a shape of the ruddervator [mm, flat frame] about the hinge axis (`hinge_z`), trailing edge toward +Z [deg]."""
    if deflection == 0:
        return part
    axis = [(float(hinge_x(params, y)), y, hinge_z(params)) for y in (0.0, 1.0)]
    return part.rotate(axis[0], axis[1], -deflection)


def vtail_panel_flat(params: dict, deflection: float = 0.0) -> cq.Workplane:
    """
    One (right) V-tail panel in its flat frame [mm]: X aft from the root leading edge, Y along the span from
    the boom axis, Z normal to the sheet, toward the inside of the V, with the mid-plane at Z = 0. A compound
    of two solids: the fixed part with its root tab, and the ruddervator, its leading edge beveled,
    deflected `deflection` [deg] toward +Z. The left panel is its mirror image in Y. As thick all over as at the root, its edges square: for the clearances.
    """
    t = panel_thickness(params)
    ys, _, _ = planform(params)
    plates = {k: cq.Workplane("XY").polyline(v).close().extrude(t / 2, both=True) for k, v in outlines(params).items()}

    ### Bevel: a wedge off the ruddervator's leading edge, from nothing at the taped (outer) face
    x, z = float(hinge_x(params)) + hinge_gap / 2, hinge_z(params)
    wedge = cq.Workplane("XZ", origin=(0, ys[-1] + 1, 0)).polyline(
        [(x - 1, z), (x, z), (x + bevel_width(params), z + t), (x + bevel_width(params), z + t + 1), (x - 1, z + t + 1)])
    ruddervator = plates["ruddervator"].cut(wedge.close().extrude(ys[-1] - moving_ends(params)[0] + 2))
    ruddervator = _deflect(ruddervator, params, deflection)
    return cq.Workplane("XY").add(cq.Compound.makeCompound([plates["fixed"].val(), ruddervator.val()]))


def vtail_horn_flat(params: dict, deflection: float = 0.0) -> cq.Workplane:
    """
    The horn of the right ruddervator, in the panel's flat frame [mm]: a foot glued on the +Z face and a fin
    with the hole for the pushrod, `horn_hole_arm` from the hinge axis and over it. Deflected with the ruddervator; at
    zero deflection it stands on its foot, as printed. The left horn is its mirror image.
    """
    x0, y = horn_station(params)
    length, width, thickness = horn_foot
    foot = cq.Workplane("XY").box(length, width, thickness, centered=(False, True, False)).edges("|Z").fillet(horn_corner).translate((x0, y, horn_base(params)))
    h = float(hinge_x(params))
    fin = cq.Workplane("XZ", origin=(h, y + horn_thickness / 2, 0)).polyline(horn_outline(params).tolist()).close().extrude(horn_thickness)
    hole = (
        cq.Workplane("XZ", origin=(h, y + horn_thickness / 2 + 1, 0))
        .center(0, horn_hole_z(params))
        .circle(horn_hole_diameter / 2)
        .extrude(horn_thickness + 2)
    )
    return _deflect(foot.union(fin).cut(hole), params, deflection)


def panel_to_geometry(part: cq.Workplane, params: dict, side: int = 1) -> cq.Workplane:
    """
    Moves a shape from the right panel's flat frame to geometry axes [mm], as `geometry.vtail_point` places
    the panel: incidence about the hinge line (leading edge up for positive), then dihedral, then the hinge to
    x_tail on the boom's axis. With side=-1, mirrors it to the left.
    """
    part = (
        part.translate((-float(hinge_x(params)), 0, 0))
        .rotate((0, 0, 0), (0, 1, 0), params["vtail_incidence"])
        .rotate((0, 0, 0), (1, 0, 0), params["vtail_dihedral"])
        .translate((params["x_tail"] * MM, 0, geo.boom_z(params) * MM))
    )
    return part.mirror("XZ") if side < 0 else part


def panel_matrix(params: dict, side: int = 1) -> onp.ndarray:
    """
    The 4 x 4 [mm] that `panel_to_geometry` applies: from the right panel's flat frame to geometry axes, mirrored
    to the left for side=-1 (a determinant of -1).
    """
    def rotation(axis, deg):
        c, s_ = onp.cos(onp.radians(deg)), onp.sin(onp.radians(deg))
        i, j = [k for k in range(3) if k != axis]
        r = onp.eye(4)
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s_, s_, c
        return r if axis != 1 else r.T  # About y, z turns toward x

    def shift(x, y, z):
        m = onp.eye(4)
        m[:3, 3] = x, y, z
        return m

    m = (shift(params["x_tail"] * MM, 0, geo.boom_z(params) * MM) @ rotation(0, params["vtail_dihedral"])
         @ rotation(1, params["vtail_incidence"]) @ shift(-float(hinge_x(params)), 0, 0))
    return onp.diag([1.0, -1.0, 1.0, 1.0]) @ m if side < 0 else m


def _flat_placement(params: dict, side: int, w: float) -> tuple:
    """
    (mirror, placement): how a FlatPart cut from the right panel's outline goes on panel `side`, its back face at
    `w` [mm] off the mid-plane: on the right, as is; on the left, its outline turned over (v -> -v, `mirror` -1)
    and placed by a rotation, so that the placement is never a reflection.
    """
    shift = onp.eye(4)
    shift[2, 3] = w
    flip = onp.diag([1.0, -1.0, 1.0, 1.0]) if side < 0 else onp.eye(4)
    return (-1 if side < 0 else 1), panel_matrix(params, side) @ flip @ shift


def _ccw(points, mirror: int = 1) -> onp.ndarray:
    """(N, 2) points with v times `mirror`, counterclockwise, the closing point dropped."""
    pts = onp.array(points, dtype=float) * [1.0, mirror]
    if onp.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    x, y = pts.T
    return pts if onp.dot(x, onp.roll(y, -1)) - onp.dot(y, onp.roll(x, -1)) > 0 else pts[::-1]


def _centroid(outline) -> float:
    """y [mm] of the centroid of a closed polygon's area."""
    x, y = onp.array(outline, dtype=float).T
    cross = x * onp.roll(y, -1) - onp.roll(x, -1) * y
    return float(onp.sum((y + onp.roll(y, -1)) * cross) / 3 / onp.sum(cross))


def bevel_marks(params: dict) -> list:
    """Polylines [mm, flat frame] of the ruddervator's bevel: its leading edge (the hinge, half the gap aft) on the taped
    outer face, and the line on the inner face to which it is sanded (`bevel_width`, as `vtail_panel_flat` cuts it)."""
    ys, _, _ = planform(params)
    x_le = float(hinge_x(params)) + hinge_gap / 2
    return [onp.array([(x, moving_cut(params, x)), (x, ys[-1])]) for x in (x_le, x_le + bevel_width(params))]


def air_moment(params: dict, speed, deflection):
    """
    The air's moment about the hinge [N mm] on a ruddervator deflected `deflection` [deg] out of the V, at `speed` [m/s],
    positive back into the V: thin-airfoil theory's (Glauert's plain flap), which is `hinge_moment_coefficient` c_f^2 a
    unit of span. It is an upper bound: at these Reynolds numbers NeuralFoil's pressures on a flapped NACA 0003 give 60 to 90%
    of it. The panel's own angle to the flow is left out: in a trimmed glide it is opposite to the deflection, and relieves it.
    """
    y, (y0, y1) = planform(params)[0], moving_ends(params)
    along = onp.r_[onp.linspace(y0, y1, 21)[:-1], onp.linspace(y1, y[-1], 101)]
    c_f = (1 - params["vtail_hinge_fraction"]) * onp.interp(along, y, planform(params)[2]) * onp.clip((along - y0) / max(y1 - y0, 1e-6), 0, 1)
    q = 0.5 * structure.RHO * onp.asarray(speed) ** 2
    return q * hinge_moment_coefficient(params["vtail_hinge_fraction"]) * onp.radians(deflection) * onp.trapezoid(c_f**2, along) * 1e-6


def hinge_moment_coefficient(hinge: float) -> float:
    """-dCh/d(deflection) [1/rad], on the flap's chord squared, of a flap hinged at x/c = `hinge`: thin-airfoil theory."""
    t_h = onp.arccos(1 - 2 * hinge)
    n = 20000
    t = t_h + (onp.arange(n) + 0.5) / n * (onp.pi - t_h)  # The flap, x/c = (1 - cos t) / 2
    load = 4 * ((1 - t_h / onp.pi) / onp.tan(t / 2) + onp.log(onp.sin((t + t_h) / 2) / onp.sin((t - t_h) / 2)) / onp.pi)
    arm = (1 - onp.cos(t)) / 2 - hinge
    return float(onp.sum(load * arm * onp.sin(t) / 2) * (onp.pi - t_h) / n / (1 - hinge) ** 2)


def rod_passage(params: dict) -> tuple:
    """The wing mount's passages for the rods [mm]: the x where they hold a rod, from the front end to the rear one, y to either side of the
    boom's axis, and their height over it: each rod's line from the servo to the last guide."""
    from feather.cad import pod, wing_mount  # Here, as they import this module

    if pod.has_spar_tube(params):  # The saddle's three ribs
        c = params["wing_chords"][0] * MM
        x0, x1 = wing_mount.saddle_x[0] * c, wing_mount.saddle_x[1] * c + wing_mount.collar_length
        height = pod.boom_radius(params, x0) + pod.clearance + pod.wall + pod.linkage_hole / 2 + 0.1
        return (x0, float(geo.spar_ends(params)[0][0]) * MM, x1), pod.linkage_hole, height
    m = wing_mount.layout(params)  # Through the pylon's solid nose, the post of its rear screw and its solid tail
    return (float(m["x_nose"]), float(m["x_rear"]), float(m["x_tail"])), wing_mount.passage_y, float(m["z_line"]) - geo.boom_z(params) * MM


def passage_end(params: dict) -> float:
    """x [mm] where the wing mount last guides the pushrods: the rear end of its passages."""
    return rod_passage(params)[0][-1]


def servo_x(params: dict) -> float:
    """x [mm] where the servos take the rods: the brick's rear face (judged: MEASURE them)."""
    from feather.cad import pod

    return float(pod.avionics_layout(params)["brick"][1])


def horn_hole(params: dict, side: int = 1, deflection: float = 0.0) -> onp.ndarray:
    """The middle of a horn's hole [mm] in geometry axes, its ruddervator deflected `deflection` [deg] into the V."""
    d = onp.radians(deflection)
    x, z = -horn_hole_arm * onp.sin(d), hinge_z(params) + horn_hole_arm * onp.cos(d)  # It is over the hinge at 0
    return (panel_matrix(params, side) @ onp.array([float(hinge_x(params)) + x, horn_station(params)[1], z, 1.0]))[:3]


def pushrod_guides(params: dict) -> onp.ndarray:
    """(x, y, z) [mm] of the right bore of each printed guide on the boom, front to rear: one midway between the pod's end and the wing
    mount, or as far as a rod may reach, if the servo is over `guide_spacing` ahead of the mount; the rest evenly spaced between the mount and the horn, so that no
    length of rod, the last one up to the horn neither, is over that; all in line but the last (`last_guide_shift`)."""
    from feather.cad import pod

    held, y, height = rod_passage(params)
    x0, z, hole = held[-1], geo.boom_z(params) * MM + height, horn_hole(params)
    ahead = [(min((pod.shell_end(params) + held[0]) / 2, servo_x(params) + guide_spacing), y, z)] if held[0] - servo_x(params) > guide_spacing else []
    out, up = last_guide_shift
    rise = onp.hypot(hole[1] - y - out, hole[2] - z - up)
    n = int(onp.ceil((hole[0] - x0) / (guide_spacing**2 - rise**2) ** 0.5))
    return onp.array(ahead + [(x0 + (hole[0] - x0) * k / n, y + out * (k == n - 1), z + up * (k == n - 1)) for k in range(1, n)])


def rod_slide(params: dict, deflection: float) -> float:
    """How far aft a rod has slid [mm] with its ruddervator `deflection` [deg] into the V, from where it is at 0: what keeps the
    length from the last guide to the horn's hole."""
    g = pushrod_guides(params)[-1]
    return float(onp.linalg.norm(horn_hole(params, 1, deflection) - g) - onp.linalg.norm(horn_hole(params) - g))


def rod_travel(params: dict, trim: float) -> tuple:
    """(pull, push): how far a servo draws its rod forward to full throw into the V, and pushes it aft to full throw out [mm], from
    where the ruddervator stands `trim` [deg] out of the V."""
    return rod_slide(params, -trim) - rod_slide(params, travel), rod_slide(params, -travel) - rod_slide(params, -trim)


def _rod_beam(params: dict, side: int = 1, deflection: float = 0.0):
    """A rod as a beam over its supports [mm]: their x, from the servo to the horn, and the natural cubic spline of its (y, z)
    over x through them, which is how an elastic beam lies."""
    from scipy.interpolate import CubicSpline

    held, y, height = rod_passage(params)
    line = [(x, y, geo.boom_z(params) * MM + height) for x in (servo_x(params), *held)]
    at = onp.array(sorted([*line, *map(tuple, pushrod_guides(params))]))
    at = onp.vstack([at * [1, side, 1], horn_hole(params, side, deflection)])
    return at[:, 0], CubicSpline(at[:, 0], at[:, 1:], bc_type="natural")


def _rod_bow(params: dict) -> dict:
    """The bend that the climb to the horn puts in a rod: `lengths` [mm] between its supports, and `bow` [mm], the most by which it
    leaves the straight line between each two; `EI` [N mm^2]; `moment` [N mm], its greatest; `lean` [N], its push on the last guide, and `leans`, on all
    that hold it."""
    x, beam = _rod_beam(params)
    EI = rod_modulus * 1e-6 * onp.pi * rod_diameter**4 / 64
    lengths = onp.hypot(onp.diff(x), onp.linalg.norm(onp.diff(beam(x), axis=0), axis=1))
    u = onp.linspace(0, 1, 21)[:, None]
    bow = [float(onp.max(onp.linalg.norm(beam(a + (b - a) * u[:, 0]) - (beam(a) + (beam(b) - beam(a)) * u), axis=1))) for a, b in zip(x, x[1:])]
    third = 6 * beam.c[0]  # Of each span: its shear over EI
    return dict(lengths=lengths, bow=onp.array(bow), EI=EI, moment=EI * float(onp.max(onp.linalg.norm(beam(x, 2), axis=1))), lean=EI * float(onp.linalg.norm(third[-1] - third[-2])),
                leans=EI * float(onp.sum(onp.linalg.norm(onp.diff(onp.vstack([0 * third[:1], third, 0 * third[:1]]), axis=0), axis=1))))


def pushrod_paths(params: dict, deflection: float = 0.0) -> dict:
    """
    Each rod's axis [mm] in geometry axes, {side: (N, 3)}: from the brick's rear face, level over the boom through the wing mount's
    passages and the guides, then up to the hole in its horn, as an elastic rod lies on them (`_rod_beam`). The first
    point is at the brick, where the servo stands with the ruddervator at 0, moved by `rod_slide` at another `deflection` [deg
    into the V].     """
    start, (_, y, height) = servo_x(params) + rod_slide(params, deflection), rod_passage(params)
    out = {}
    for side in (1, -1):
        x, beam = _rod_beam(params, side, deflection)
        along = onp.unique(onp.concatenate([onp.linspace(a, b, 7) for a, b in zip(x[1:], x[2:])]))
        out[side] = onp.vstack([[(start, side * y, geo.boom_z(params) * MM + height)], onp.c_[along, beam(along)]])
    return out


def pushrod_loads(params: dict, perf: dict) -> dict:
    """
    What the servos and rods carry [N], from the design's `perf` (its speeds and elevator deflections), the air by thin-airfoil
    theory (`air_moment`, an upper bound), by the rod's way per degree: `glide`, at the glide's trim; `full`, full throw at
    the fastest speed the design is trimmed for; `dive`, the most elevator of any of its trimmed glides at the dive speed; `dive_full`,
    full throw there. `buckling`: what buckles the longest length between guides, a pinned strut (Euler). `play` [deg], of the ruddervator:
    the wire in its two holes (in the guides there is none: the bent rod leans on them with `lean` [N], whichever way it is
    pushed). `give` [deg], what the rod yields at `dive`: its bowed spans, its length, the V and the boom's end apart. `step` [deg], a click
    of the transmitter's trim; `range` [deg], what the V gives either way. `friction` [N], of the bent rod on all that hold it (`rod_friction`), which the servo has to overcome besides the air.
    `stroke` [mm], of the servo, from full throw to full throw.
    `trim`, `glide_speed`, `fast_speed`, `dive_speed`.
    """
    trims = onp.concatenate([onp.ravel(perf[k]) for k in ("elevator", "envelope_elevators", "polar_elevators", "robust_elevators") if k in perf])
    trim, most = float(perf["elevator"]), float(onp.max(onp.abs(trims)))
    slow, fast, dive = float(perf.get("speed", onp.min(perf["envelope_speeds"]))), float(onp.max(perf["envelope_speeds"])), float(perf["dive_speed"])

    def lever(deg):  # Of the rod about the hinge [mm]
        return (rod_slide(params, -deg - 0.5) - rod_slide(params, -deg + 0.5)) / onp.radians(1.0)

    def force(speed, deg):
        return abs(float(air_moment(params, speed, deg))) / min(lever(deg), lever(-deg))

    bend = _rod_bow(params)
    buckling = onp.pi**2 * bend["EI"] / onp.max(bend["lengths"]) ** 2
    out = dict(glide=force(slow, trim), full=force(fast, travel), dive=force(dive, most), dive_full=force(dive, travel), buckling=float(buckling))
    # A strut bowed by b shortens by pi^2 b^2 / 4 L, and its bow grows as 1 / (1 - P / Pe)
    P, L = out["dive"], bend["lengths"]
    grows = onp.sum(onp.pi**2 * bend["bow"] ** 2 / (4 * L) * ((1 - P / (onp.pi**2 * bend["EI"] / L**2)) ** -2 - 1))
    x = pushrod_paths(params)[1]
    stretch = P * float(x[-1, 0] - x[0, 0]) / (rod_modulus * 1e-6 * onp.pi * rod_diameter**2 / 4)
    out_, wide = adjuster[2], adjuster[1] - adjuster[0]
    leg = onp.hypot(out_, wide / 2)
    v = P * 2 * out_**2 * leg / 3 / (wire_modulus * 1e-6 * onp.pi * wire_diameter**4 / 64)  # Its two legs bend
    deg = onp.degrees(1 / lever(trim))
    pull, push = rod_travel(params, trim)
    return out | dict(play=2 * hole_play * deg, give=float(grows + stretch + v) * deg, step=trim_step * deg, range=adjuster_range * deg,
                      lean=float(bend["lean"]), friction=rod_friction * float(bend["leans"]), stress=bend["moment"] / (onp.pi * rod_diameter**3 / 32) * 1e6,
                      stroke=pull + push, trim=trim, most=most, glide_speed=slow, fast_speed=fast, dive_speed=dive)


def servo_test_load(params: dict, perf: dict) -> float:
    """What each servo must lift in its test [g, up to the next 10]: 1.5 times the most that the air asks of it within the flying limits and the rod's
    friction (`pushrod_loads`). The one number for it: the build sequence, the page and its assumptions."""
    loads = pushrod_loads(params, perf)
    return float(10 * onp.ceil(1.5 * (max(loads["full"], loads["dive"]) + loads["friction"]) / hw.g * 100))


def guide_distances(params: dict) -> onp.ndarray:
    """How far ahead of the tail adapter's foremost edge (`print_front`) each guide's middle is [mm], front to rear: the adapter is glued before them, the wing's mount after."""
    return print_front(params) - pushrod_guides(params)[:, 0]


def print_front(params: dict) -> float:
    """x of the tail adapter's foremost edge [mm], where its ramp meets the boom: the one that a rule can be laid against."""
    return _adapter_layout(params)["x_front"] - adapter_ramp


def loose_guides(params: dict, slid: float = 0.0) -> list:
    """The numbers of the guides (from 1) that the wing's mount would touch on its way along the boom before it is glued (`wing_mount.slide_range`), or, `slid` [mm] farther aft, for its glue:
    they are glued after it."""
    from feather.cad import wing_mount

    (x0, _, x1), (fore, aft) = rod_passage(params)[0], wing_mount.slide_range(params)
    x0, x1 = x0 - fore - guide_length / 2 - 0.5, x1 + aft + slid + guide_length / 2 + 0.5
    return [k + 1 for k, x in enumerate(pushrod_guides(params)[:, 0]) if x0 < x < x1]


def pushrod_guide(params: dict, x: float, y: float, z: float) -> cq.Workplane:
    """One guide for both rods [mm], glued on the boom at `x`, its bores at +-`y` and `z`: two bores on a web, its foot round the boom, its front edges rounded."""
    from feather.cad import pod

    zb, r, high = geo.boom_z(params) * MM, guide_bore / 2 + guide_wall, z - geo.boom_z(params) * MM
    x0 = x - guide_length / 2
    plane = cq.Workplane("YZ", origin=(x0, 0, zb))
    body = plane.pushPoints([(y, high), (-y, high)]).circle(r).extrude(guide_length)
    body = body.union(plane.center(0, high).rect(2 * y, 2 * r).extrude(guide_length))
    body = body.union(plane.polyline([(-y, high), (y, high), (guide_foot, 0), (-guide_foot, 0)]).close().extrude(guide_length))
    body = body.faces("<X").edges().fillet(0.4)
    body = body.cut(pod._boom_bore(params, x0, x0 + guide_length))
    # Its foot ends where it is still over a line thick beside the boom, and not in two knife edges farther round
    up, around = onp.linspace(0, high, 400), pod.boom_radius(params, x0) + pod.clearance
    beside = guide_foot + (y - guide_foot) * up / high - onp.sqrt(onp.clip(around**2 - up**2, 0, None))
    body = body.intersect(cq.Workplane("XY").box(20, 20, 20, centered=(True, True, False)).translate((x, 0, zb + float(up[onp.argmax(beside > 0.55)]))))
    return body.cut(plane.pushPoints([(y, high), (-y, high)]).circle(guide_bore / 2).extrude(guide_length))


def pushrod_parts(params: dict) -> list:
    """The two rods, their wire ends and the guides, as `feather.cad.parts` types: the rods with the ruddervators at 0."""
    out = []
    for side, path in pushrod_paths(params).items():
        name = "right" if side > 0 else "left"
        s = onp.r_[0, onp.cumsum(onp.linalg.norm(onp.diff(path, axis=0), axis=1))]

        def at(d):  # Of the rod's axis, `d` along it
            return onp.array([onp.interp(d, s, q) for q in path.T])

        def along(a, b):
            return onp.vstack([at(a), path[(s > a + 0.2) & (s < b - 0.2)], at(b)])

        a, b = adjuster[1] + 2.0, s[-1] - rod_overhang
        out.append(StockPart(name=f"pushrod_{name}", group="linkage", material="carbon", stock=f"pultruded carbon rod {rod_diameter:g} mm", section=(rod_diameter,),
                             density=rod_density, path=along(a, b), mirrored_twin=False, frame="airplane", label=f"from the brick to the {name} ruddervator's horn"))
        beside = onp.array([0, -side * ((rod_diameter + wire_diameter) / 2 + 0.02), 0])  # Inside: clear of the shell
        x0, x1, reach = adjuster
        front = [at(0), at(x0), at((x0 + x1) / 2) + [0, side * reach, 0], at(x1), at(a) + beside, at(a + rod_lap) + beside]
        m = panel_matrix(params, side)[:3, :3]
        across, aft = m @ [0, 1.0, 0] * (horn_thickness / 2 + 0.4), m @ [1.0, 0, 0]
        above = onp.cross(at(s[-1]) - at(b), across)
        above = above / onp.linalg.norm(above) * abs(beside[1])
        above = above if above[2] < 0 else -above  # Under the rod, on the side away from the V's mouth
        hole = path[-1]
        rear = [at(b - rod_lap) + above, at(b) + above, hole - across, hole + across, hole + across + 3 * aft]
        for end, pts in (("front", front), ("rear", rear)):
            out.append(StockPart(name=f"pushrod_wire_{end}_{name}", group="linkage", material="music wire", stock=f"music wire {wire_diameter:g} mm", section=(wire_diameter,),
                                 density=wire_density, path=onp.array(pts), mirrored_twin=False, frame="airplane",
                                 label="bent through the servo's hole, with the V that sets the length" if end == "front" else "Z-bent through the horn's hole"))
    for k, (x, y, z) in enumerate(pushrod_guides(params)):
        shape = pushrod_guide(params, x, y, z)
        bed = onp.eye(4)
        bed[:3, :3] = [[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]  # Standing on its rear face: x -> -z
        bed[:3, 3] = [-z, 0, x + guide_length / 2]
        out.append(SolidPart(name=f"pushrod_guide_{k + 1}", group="printed", material="PLA", density=_pla_density(), shape=shape, mirrored_twin=False,
                             frame="airplane", printed=True, print_placement=bed, label=f"Pushrod guide {k + 1} from the front, x {x:.0f}"))
    return out


def parts(params: dict) -> list:
    """
    Every part of the tail, in the airplane's frame (geometry axes, mm), as `feather.cad.parts` types, both sides:
    the panels' core (balsa or Rohacell, params["vtail_core"]) as FlatParts, the fixed part and the ruddervator
    apart, and the skins on both faces (params["vtail_skin"], if any); the hinge tape on the outer face; the printed
    horns (on their feet, as printed), the tail adapter and its glass straps; the pushrods, their wire ends and their
    guides. The ruddervators' bevels are
    marks on their cores (sanded after cutting); as they fly, their edges sanded, their `formed` sections have them (`formed_sections`); the solids of `vtail_panel`, for the clearances, have the bevel and square edges.
    """
    t = panel_thickness(params)
    core_name = params.get("vtail_core") or "balsa"
    core = hw.vtail_cores[core_name]
    skin = hw.vtail_skins.get(params.get("vtail_skin"))
    t_skin = skin["thickness"] * MM if skin else 0.0
    t_core = t - 2 * t_skin
    sheets = [(core_name, t_core, core["density"], -t_core / 2, (0.0, 1.0) if core_name == "balsa" else None, "")]
    if skin:
        rho = skin["areal_density"] / skin["thickness"]
        diag = (2**-0.5, 2**-0.5)  # Its fibres at +-45 deg to the hinge
        sheets += [(params["vtail_skin"], t_skin, rho, -t / 2, diag, "_outer_skin"),
                   (params["vtail_skin"], t_skin, rho, t / 2 - t_skin, diag, "_inner_skin")]
    ys, _, _ = planform(params)
    h = float(hinge_x(params))
    tape = hinge_tape
    def tape_outline(y0):
        return [(h - tape["width"] / 2, y0), (h + tape["width"] / 2, y0), (h + tape["width"] / 2, ys[-1]),
                (h - tape["width"] / 2, ys[-1])]

    out = []
    for side in (1, -1):
        name = "right" if side > 0 else "left"
        for material, thickness, density, w, grain, suffix in sheets:
            mirror, placement = _flat_placement(params, side, w)
            for piece, outline in outlines(params).items():
                marks = bevel_marks(params) if piece == "ruddervator" and not suffix else []
                out.append(FlatPart(
                    name=f"vtail_{piece}_{name}{suffix}", group="vtail_skin" if suffix else "vtail_panel",
                    material=material, thickness=thickness, density=density, outline=_ccw(outline, mirror),
                    grain=None if grain is None else (grain[0], grain[1] * mirror), mirrored_twin=False, frame="airplane",
                    placement=placement,
                    marks=[m * [1.0, mirror] for m in marks],
                    label=f"V-tail {piece}, {name}" + (f", {suffix[1:].replace('_', ' ')}" if suffix else "")
                    + (f"; bevel its leading edge {bevel:g} deg, back from the outer face" if marks else ""),
                    mean_thickness=None if suffix else thickness - panel_thickness(params) + panel_thickness(params, _centroid(outline)),
                    formed=[p @ panel_matrix(params, side)[:3, :3].T + panel_matrix(params, side)[:3, 3]
                            for p in formed_sections(params, piece, suffix[1:].split("_")[0] or "core")],
                ))
        mirror, placement = _flat_placement(params, side, -t / 2 - tape["thickness"])
        out.append(FlatPart(
            name=f"vtail_hinge_tape_{name}", group="hinge", material="tape", thickness=tape["thickness"],
            density=tape["density"], outline=_ccw(tape_outline(root_stations(params)[1] + 1.0), mirror), grain=None, mirrored_twin=False,
            frame="airplane", placement=placement, label="Hinge tape, on the outer face only (judged: clear tape)",
        ))
        m = panel_matrix(params, side)
        horn = vtail_horn(params, side)
        bed = onp.eye(4)
        bed[2, 3] = -horn_base(params)  # The horn's foot on the panel's face
        flip = onp.diag([1.0, -1.0, 1.0, 1.0]) if side < 0 else onp.eye(4)
        out.append(SolidPart(
            name=f"vtail_horn_{name}", group="printed", material="PLA", density=_pla_density(), shape=horn,
            mirrored_twin=False, frame="airplane", printed=True,
            print_placement=bed @ flip @ onp.linalg.inv(m), label=f"Horn, {name} ruddervator",
        ))
    mount = vtail_mount(params)
    bed = onp.eye(4)
    bed[:3, :3] = [[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]  # Standing on its flat rear end: x -> -z
    from feather.cad.pod import _transformed  # Here, as pod imports this module

    bb = _transformed(mount, bed).BoundingBox()
    bed[:3, 3] = [-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin]
    out.append(SolidPart(
        name="vtail_mount", group="printed", material="LW-ASA", density=hw.lw_asa_density, shape=mount,
        mirrored_twin=False, frame="airplane", printed=True, print_placement=bed, label="Tail adapter",
    ))
    for name, (shape, area) in straps(params).items():
        out.append(SolidPart(name=f"vtail_strap_{name}", group="vtail_strap", material="glass", density=hw.glass_ply["areal_density"] / hw.glass_ply["thickness"],
                             shape=shape, mirrored_twin=False, frame="airplane", mass_override=area * 1e-6 * hw.glass_ply["areal_density"],
                             label="one ply, drawn thicker than it is"))
    return out + pushrod_parts(params)


def _pla_density():
    from feather.cad.pod import pla_density  # Here, as pod imports this module

    return pla_density


def vtail_panel(params: dict, side: int = 1, deflection: float = 0.0) -> cq.Workplane:
    """One V-tail panel in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_panel_flat(params, deflection), params, side)


def vtail_horn(params: dict, side: int = 1, deflection: float = 0.0) -> cq.Workplane:
    """One ruddervator's horn in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_horn_flat(params, deflection), params, side)


def _across(params: dict, x: float, s, face: float) -> onp.ndarray:
    """(y, z) [mm] from the boom's axis, in the plane across the boom at `x`, of the right panel's points `s` along its span and `face`
    off its mid-plane: there the panel is a line at its dihedral, moved off the axis by its incidence."""
    i, d = onp.radians(params["vtail_incidence"]), onp.radians(params["vtail_dihedral"])
    n = face / onp.cos(i) - (x - params["x_tail"] * MM) * onp.tan(i)
    s = onp.atleast_1d(onp.asarray(s, dtype=float))
    return onp.stack([s * onp.cos(d) - n * onp.sin(d), s * onp.sin(d) + n * onp.cos(d)], axis=1)


def _adapter_layout(params: dict) -> dict:
    """The adapter's stations and faces [mm]: x_front and x_back of its sockets, the half thickness of a slot and of a socket, and the
    socket's tip along the panel."""
    a = adapter(params)
    half = (panel_thickness(params) + slot_clearance) / 2
    return dict(a, x_front=a["x_front"] - gap / 2, slot=half, socket=half + a["wall"], tip=a["tab_tip"])


def _meet(p, u, height) -> onp.ndarray:
    """Where the line through `p` along `u` reaches z = `height`, in the plane across the boom."""
    return p + u * (height - p[1]) / u[1]


def mount_sections(params: dict, x, wall: float = 0.0) -> dict:
    """
    The adapter's outline across the boom at `x` [mm], in (y, z) from its axis, its right half: `below`, from the tip of the socket's outer face, straight to where it meets
    the sleeve's underside, then the control points of the cubic that rounds it off under the boom; `above`, the control points of the cubic from the tip of the
    socket's inner face to the bottom of the V: tangent to the panel, and bent to no less than `strap_bend`, or resting on the sleeve where that stands higher. With `wall`, that of its inside, so much smaller.
    Between its two ends the outline's points run straight: that makes each of its faces one ruled surface. The straps lie on it (`strap_paths`).
    """
    q, (i, d) = _adapter_layout(params), onp.radians([params["vtail_incidence"], params["vtail_dihedral"]])
    r, face = q["outer_radius"] - wall, q["socket"] - wall

    def ends(x):
        along = onp.array([onp.cos(d), onp.sin(d)])
        ### Below: the line from the tip to the sleeve, or to the socket's own corner, if that stands out farther
        tip, corner = _across(params, x, [q["tip"] - wall, q["tab_root"]], -face)
        reach = onp.hypot(*tip)
        t = onp.arctan2(tip[1], tip[0]) - onp.arccos(r / reach)
        touch = r * onp.array([onp.cos(t), onp.sin(t)])
        if onp.cross(onp.r_[touch - tip, 0], onp.r_[corner - tip, 0])[2] > 0:
            touch = corner
        u = (touch - tip) / onp.linalg.norm(touch - tip)
        bottom = onp.array([0.0, -r])
        m = _meet(touch, u, -r)
        below = onp.array([touch, touch + 0.64 * (m - touch), bottom + 0.64 * (m - bottom), bottom])
        ### Above: an arc tangent to both panels, as low as the bend allows
        edge = _across(params, x, q["tip"], q["socket"])[0]
        apex = q["socket"] / onp.cos(i) - (x - params["x_tail"] * MM) * onp.tan(i)
        low = max(apex / onp.cos(d) + strap_bend * (1 / onp.cos(d) - 1), q["outer_radius"] + 0.05)
        m, v = _meet(edge, -along, low), onp.array([0.0, low])
        if onp.linalg.norm(m - edge) < m[0] or m[0] < 0:  # No room for the tangent: the circle through the tip
            h = edge[1] - low
            m, reach = onp.array([edge[0] - (edge[0] ** 2 + h**2) / (2 * edge[0]), low]), (0.64, 0.64)
        else:
            reach = (0.8, 0.95)
        if wall:  # Both tangents, a wall lower
            u = (m - edge) / onp.linalg.norm(m - edge)
            edge, v = edge + wall * onp.array([-u[1], u[0]]) + wall * u, v - [0, wall]
            m = _meet(edge, u, v[1])
        above = onp.array([edge, edge + reach[0] * (m - edge), v + reach[1] * (m - v), v])
        return tip, below, above

    f = (x - q["x_front"]) / (q["x_back"] - q["x_front"])
    return {k: (1 - f) * a + f * b for k, a, b in zip(("tip", "below", "above"), ends(q["x_front"]), ends(q["x_back"]))}


def _bezier(points, t) -> onp.ndarray:
    """A cubic's points at `t`, by its four control points."""
    t = onp.atleast_1d(t)[:, None]
    return sum(c * t**k * (1 - t) ** (3 - k) * p for k, (c, p) in enumerate(zip((1, 3, 3, 1), points)))


def _outline_wire(params: dict, x: float, section: dict) -> cq.Wire:
    """The closed outline at `x` [mm] of a section as `mount_sections` gives it, both halves: eight edges, from the right socket's mouth on, clockwise from behind."""
    at = lambda p, side: cq.Vector(x, side * p[0], geo.boom_z(params) * MM + p[1])  # noqa: E731
    curve = lambda c, side: cq.Edge.makeBezier([at(p, side) for p in c])  # noqa: E731
    line = lambda a, b, side: cq.Edge.makeLine(at(a, side), at(b, side))  # noqa: E731
    tip, below, above = section["tip"], section["below"], section["above"]
    mouth = section.get("mouth")  # A curve there, on the boom
    right = [curve(mouth, 1) if mouth is not None else line(above[0], tip, 1), curve(section["side"], 1) if "side" in section else line(tip, below[0], 1), curve(below, 1)]
    left = [curve(below[::-1], -1), curve(section["side"][::-1], -1) if "side" in section else line(below[0], tip, -1), curve(mouth[::-1], -1) if mouth is not None else line(tip, above[0], -1)]
    return cq.Wire.assembleEdges([*right, *left, curve(above, -1), curve(above[::-1], 1)])


def _ring_section(params: dict, r: float) -> dict:
    """A circle round the boom, divided as the outline of `mount_sections` at the sockets' front is: what the ramp closes to."""
    d = onp.radians(params["vtail_dihedral"])

    def arc(t0, t1):
        k = 4 / 3 * onp.tan((t1 - t0) / 4)
        (a, da), (b, db) = ((r * onp.array([onp.cos(t), onp.sin(t)]), r * k * onp.array([-onp.sin(t), onp.cos(t)])) for t in (t0, t1))
        return onp.array([a, a + da, b - db, b])

    return dict(above=arc(d + 0.25, onp.pi / 2), mouth=arc(d + 0.25, d - 0.25), side=arc(d - 0.25, -onp.pi / 4), below=arc(-onp.pi / 4, -onp.pi / 2), tip=None)


def vtail_mount(params: dict) -> cq.Workplane:
    """
    The tail adapter in geometry axes [mm] (`geometry.vtail_adapter`): a sleeve over the rear end of the boom, open behind, where the boom's end stands out of it up to
    the hinge line, with a socket for each panel's root tab (at the panel's dihedral and incidence), open behind too. One skin round them all, a wall thick
    (`mount_sections`): under the boom from socket to socket, and between them an arc on which the strap lies without a sharp corner; in front it closes to the boom.
    Its rear face is flat: it stands on it on the printer, and a boat-tail would weigh more than its drag is worth (`feather.review.tail`).
    """
    q = _adapter_layout(params)
    x0, x1, w, tip = q["x_front"], q["x_back"], q["wall"], q["tip"]
    zb, x_tab, ramp = geo.boom_z(params) * MM, tab_x(params), x0 - adapter_ramp

    def loft(*wires):
        return cq.Workplane().add(cq.Solid.makeLoft(list(wires), ruled=True))

    def slab(s0, s1, n, a, b):
        """Between two stations along the right panel's span, `n` off its mid-plane either way, from x = a to b."""
        wires = [cq.Wire.makePolygon([cq.Vector(x, y, zb + z) for y, z in onp.vstack([_across(params, x, [s0, s1], -n), _across(params, x, [s1, s0], n)])], close=True) for x in (a, b)]
        return loft(*wires)

    def body(wall, a, b, r, x_ring):
        """The outline's solid from x = a to b, and ahead of it the ramp, down to a circle of radius r at `x_ring`. In pieces along x, which changes no surface: a mesh of one long
        twisted face cuts its corners, by a third of a wall."""
        wires = [_outline_wire(params, x, mount_sections(params, x, wall)) for x in onp.linspace(a, b, 9)]
        return loft(_outline_wire(params, x_ring, _ring_section(params, r)), wires[0]), loft(*wires)

    def cylinder(r, a, b):
        return cq.Workplane("YZ", origin=(a, 0, zb)).circle(r).extrude(b - a)

    nose, main = body(0.0, x0, x1, q["outer_radius"], ramp)
    hollow_nose, _ = body(1.6 * w, x0, x1, q["bore_radius"] - 0.1, ramp + w)  # A wall square to the ramp, which slopes by some 50 deg
    _, hollow = body(w, x0, x1 - w, q["bore_radius"], ramp)
    ### The hollow less what stands in it: the sleeve, and the sockets with their front walls
    inside = cylinder(q["outer_radius"], x0, x1)
    for side in (1, -1):
        socket = slab(q["tab_root"] - w, tip + 1, q["socket"], x0, x1)
        inside = inside.union(socket if side > 0 else socket.mirror("XZ"))
    mount = nose.cut(hollow_nose).union(main.cut(hollow.cut(inside)))
    ### The slots, in the panel's flat frame, and the boom's bore
    slot = cq.Workplane("XY").box(x_tab[1] - x_tab[0] + gap, 40, 2 * q["slot"], centered=(False, False, True)).translate((x_tab[0] - gap / 2, q["tab_root"], 0))
    for side in (1, -1):
        mount = mount.cut(panel_to_geometry(slot, params, side))
    return mount.cut(cylinder(q["bore_radius"], ramp - 1, x1 + 1)).clean()


def strap_stations(params: dict) -> tuple:
    """x [mm] of the straps' front and rear edges: behind the panels' leading edge, and ahead of the hinge's tape."""
    return _adapter_layout(params)["x_front"] + gap / 2 + adapter(params)["wall"] + strap_edge, params["x_tail"] * MM - hinge_tape["width"] / 2 - 0.5


def strap_paths(params: dict, x: float) -> dict:
    """
    The straps' runs across the boom at `x`, {"outer", "inner"}: (N, 2) of (y, z) [mm] from the boom's axis, from the right panel to the
    left: over `strap_lap` of its face, the socket's cheek, then round under the sleeve, or along the arc between the panels.
    """
    q, t, section = _adapter_layout(params), panel_thickness(params) / 2, mount_sections(params, x)
    lap = [q["tip"] + strap_lap, q["tip"] + 0.8]
    u = onp.linspace(0, 1, 13)
    under, arc = (onp.vstack([half, half[-2::-1] * [-1, 1]]) for half in (onp.vstack([section["tip"], _bezier(section["below"], u)]), _bezier(section["above"], u)))
    out = {}
    for name, face, middle in (("outer", -t, under), ("inner", t, arc)):
        ends = _across(params, x, lap, face)
        out[name] = onp.vstack([ends, middle, ends[::-1] * [-1, 1]])
    return out


def straps(params: dict) -> dict:
    """The two straps {name: (shape, area)} [mm, mm^2], each drawn `strap_drawn` thick on what it lies on."""
    thick, x = strap_drawn, onp.linspace(*strap_stations(params), 7)
    u, out = onp.linspace(0, 1, 41), {}
    for name in ("outer", "inner"):
        rings, lengths = [], []
        for v in x:
            p = strap_paths(params, v)[name]
            a = onp.r_[0, onp.cumsum(onp.linalg.norm(onp.diff(p, axis=0), axis=1))]
            p = onp.stack([onp.interp(u * a[-1], a, c) for c in p.T], axis=1)
            along = onp.gradient(p, axis=0)
            away = onp.stack([along[:, 1], -along[:, 0]], axis=1) / onp.linalg.norm(along, axis=1)[:, None] * (-1 if name == "outer" else 1)
            rings.append([cq.Vector(v, y, geo.boom_z(params) * MM + z) for y, z in onp.vstack([p + 0.03 * away, (p + (thick + 0.03) * away)[::-1]])])
            lengths.append(a[-1])
        out[name] = (cq.Solid.makeLoft([cq.Wire.makePolygon(r, close=True) for r in rings], ruled=True), float(onp.trapezoid(lengths, x)))
    return out


def strap_sizes(params: dict) -> dict:
    """{name: (length, width)} [mm] to cut each strap to: its longest run, and the length along the boom."""
    x = strap_stations(params)
    return {name: (max(float(onp.sum(onp.linalg.norm(onp.diff(strap_paths(params, v)[name], axis=0), axis=1))) for v in x), x[1] - x[0]) for name in ("outer", "inner")}


def strap_margins(params: dict, dive_speed: float) -> dict:
    """
    The tail's root by its load cases, each part's strength over its load. The panel's bending moment at the mouth of its socket is a couple in the two
    straps, the sheet's thickness apart: one pulls with `tension` [N/mm of its width] and the other pushes. Cases, {name: moment [N m]}:
    `flight`, a panel at its stall at the dive speed, times 1.5 (`structure.vtail_adapter_margins`); `knock`, the push on a panel's tip that breaks
    the panel itself, at its skins outside the straps (`knock_force` [N]); `tail_first`, the panel's own inertia when the tail meets the ground
    first at 2 m/s (judged: a hard arrival) and the boom gives. The straps' parts, for each case: `strap`, the ply in tension; `wrinkle`, the pressed
    one on the panel's foam, sharing with the panel's own skin; `lap`, the ply's glue on the panel over `strap_lap`, as shear in its core; `boom`, what
    the bend round the sleeve pulls off or presses on the boom. `peel`: what the bare cheek would have, without straps, at 1.5 N/mm (judged). `sleeve`:
    the ring of glue round the boom (`glue_ring`), both panels turning the same way at the `flight` load, as the rudder does.
    """
    q, x = _adapter_layout(params), strap_stations(params)
    width, t = x[1] - x[0], panel_thickness(params)
    cloth, core = hw.glass_ply, hw.vtail_cores[params.get("vtail_core") or "balsa"]
    pressure = 0.5 * structure.RHO * dive_speed**2
    area, center = float(geo.vtail_panel_area(params)), float(structure.vtail_area_centroid(params))
    lift = hw.ultimate_factor * pressure * hw.vtail_lift_coefficient_max * area
    mouth, tip = q["tip"] / MM, params["vtail_panel_span"]
    flight = lift * (center - mouth)
    used = max(float(onp.max(v)) for v in structure.vtail_sheet_loads(params, pressure).values())
    knock_force = flight / used / (tip - mouth - strap_lap / MM)  # Of the panel's strength, just outside the strap
    ### Tail first: the boom, a cantilever from the wing mount, stops the tail's share of the airplane's inertia
    outer, inner = (float(v) for v in geo.boom_diameters(params, 0.6))
    L = params["x_tail"] - params["wing_chords"][0]
    stiffness = 3 * hw.boom_youngs_modulus * onp.pi / 64 * (outer**4 - inner**4) / L**3
    mass = 6e-3  # [kg] of the airplane that the tail feels: 65 g over 1 + (0.65 m / 0.2 m)^2, about (judged)
    force = 2.0 * (stiffness * mass) ** 0.5
    tail_first = params["vtail_areal_density"] * area * force / mass * (center - mouth)
    skin = hw.vtail_skins.get(params.get("vtail_skin")) or dict(youngs_modulus=0.0, thickness=0.0)
    share = cloth["youngs_modulus"] * cloth["thickness"]
    share = share / (share + skin["youngs_modulus"] * skin["thickness"])
    wrinkling = 0.5 * (cloth["youngs_modulus"] * core["youngs_modulus_across"] * core["shear_modulus"]) ** (1 / 3)
    out = dict(knock_force=knock_force, tail_force=force, width=width, moments=dict(flight=flight, knock=knock_force * (tip - mouth), tail_first=tail_first), cases={})
    for name, moment in out["moments"].items():
        pull = moment / (width / MM) / (t / MM)  # [N/m]
        out["cases"][name] = dict(tension=pull / MM, strap=strap_strength * cloth["thickness"] / pull, wrinkle=wrinkling * cloth["thickness"] / (share * pull),
                                  lap=core["compressive_strength"] * (strap_lap / MM) / pull, boom=bond_strength * q["outer_radius"] / MM / pull,
                                  peel=1.5e3 / (moment / ((q["tab_length"]) / MM) / ((t + q["wall"]) / MM)))
    torque = 2 * lift * center
    out["sleeve"] = bond_strength * 2 * onp.pi * (q["bore_radius"] / MM) ** 2 * (glue_ring / MM) / torque
    return out


def vtail_parts(params: dict) -> dict:
    """The printed parts of the tail: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    from feather.cad.pod import pla_density  # Here, as pod imports this module

    return {
        "vtail_mount": (vtail_mount(params), hw.lw_asa_density),
        "vtail_horn_right": (vtail_horn(params, 1), pla_density),
        "vtail_horn_left": (vtail_horn(params, -1), pla_density),
        **{f"pushrod_guide_{k + 1}": (pushrod_guide(params, *at), pla_density) for k, at in enumerate(pushrod_guides(params))},
    }


def vtail_panels(params: dict) -> dict:
    """The balsa panels: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    return {
        "vtail_panel_right": (vtail_panel(params, 1), hw.vtail_sheet_density),
        "vtail_panel_left": (vtail_panel(params, -1), hw.vtail_sheet_density),
    }


def templates(params: dict, out_dir: Path = Path("build/cad/templates")) -> list:
    """
    Writes the right panel's 1:1 cutting template [mm] to `out_dir` as vtail_panel.dxf and vtail_panel.svg,
    and returns their paths. Layer "cut": the outlines of the fixed part with its root tab and of the
    ruddervator; layer "socket": the socket's mouth across the root tab; layer "horn": the horn's foot.
    """
    from cadquery.occ_impl.exporters.dxf import DxfDocument

    out_dir.mkdir(parents=True, exist_ok=True)
    _, y_fixed, _ = root_stations(params)
    x_tab = tab_x(params)
    cuts = list(outlines(params).values())
    marks = {
        "socket": [(x_tab[0], y_fixed), (x_tab[1], y_fixed)],
        "horn": [tuple(map(float, p)) for p in horn_plan(params)],
    }
    note = f"Feather V-tail panel, right (left: turn over), 1:1 [mm]: {geo.vtail_sheet_text(params)}"

    doc = DxfDocument(setup=True)
    for layer, color in (("cut", 7), ("socket", 1), ("horn", 1), ("note", 7)):
        doc.add_layer(layer, color=color)
    for points in cuts:
        doc.add_shape(cq.Workplane("XY").polyline(points).close(), "cut")
    for layer, points in marks.items():
        doc.add_shape(cq.Workplane("XY").polyline(points), layer)
    doc.msp.add_text(note, height=2.5, dxfattribs={"layer": "note"}).set_placement((0, -6))
    dxf = out_dir / "vtail_panel.dxf"
    doc.document.saveas(dxf)

    ### The same, as an SVG at 1:1 (Y up, as in the DXF), for a quick look or to print
    xs, ys = zip(*(p for points in cuts for p in points))
    x0, y0, x1, y1 = min(xs) - 5, min(ys) - 10, max(xs) + 5, max(ys) + 5
    def path(pts, closed):
        return "M " + " L ".join(f"{x:.3f},{-y:.3f}" for x, y in pts) + (" Z" if closed else "")

    svg = out_dir / "vtail_panel.svg"
    svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{x1 - x0:.1f}mm" height="{y1 - y0:.1f}mm" '
        f'viewBox="{x0:.3f} {-y1:.3f} {x1 - x0:.3f} {y1 - y0:.3f}">\n'
        + "".join(f'<path d="{path(p, True)}" fill="none" stroke="black" stroke-width="0.2"/>\n' for p in cuts)
        + "".join(f'<path d="{path(p, False)}" fill="none" stroke="red" stroke-width="0.2"/>\n' for p in marks.values())
        + f'<text x="0" y="6" font-size="2.5" font-family="sans-serif">{note}</text>\n</svg>\n'
    )
    return [dxf, svg]


def main(path: str = "designs/design_2023.json", out_dir: Path = Path("build/cad/parts")):
    from feather import design

    params = design.load_params(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(vtail_horn_flat(params), str(out_dir / "vtail_horn_right.stl"))
    cq.exporters.export(vtail_horn_flat(params).mirror("XZ"), str(out_dir / "vtail_horn_left.stl"))
    cq.exporters.export(vtail_mount(params), str(out_dir / "vtail_mount.stl"))
    templates(params, out_dir.parent / "templates")
    total = 0
    for name, (part, density) in {**vtail_parts(params), **vtail_panels(params)}.items():
        m = printed_mass(part, density)
        total += m
        print(f"{name:20s} {part.val().Volume() / 1e3:6.2f} cm^3  {m * 1e3:5.2f} g")
    model = hw.vtail_areal_density * geo.make_vtail(params).area()
    print(
        f"{'total':20s} {'':11s} {total * 1e3:5.2f} g",
        f"(model, for balsa panels with their fittings: {model * 1e3:.2f} g)",
    )


if __name__ == "__main__":
    main(*sys.argv[1:2])
