"""
CAD of Feather's V-tail: the two balsa panels, their printed horns, and the printed mount that holds them
on the boom.

Units: CadQuery works in millimeters, so every shape here is in mm, in geometry axes (see
`feather.geometry`: x aft, y right, z up, origin at the wing root leading edge) unless a function says
it is in the panel's own, flat frame. Parameters come in meters and degrees, as everywhere else.

Each panel is cut from the design's sheet (`params["vtail_sheet_thickness"]`, and its skins) to the planform of
`feather.geometry.make_vtail`: its chords at `geometry.vtail_stations`, on one straight, unswept hinge line with
`vtail_hinge_fraction` of each chord ahead of it. It is placed as the model places it (`geometry.vtail_point`):
the sheet's mid-plane turned about the hinge line, which crosses the boom's axis at x_tail, by `vtail_incidence`
and then by `vtail_dihedral`. The panel is cut in two along the hinge line, into the fixed part, with a root tab
that is glued into the tail adapter, and the ruddervator, hinged by tape over the 0.2 mm gap between them on the outer
face alone (tape on both faces would have to stretch: the surface turns about one of them), its leading edge beveled
back from that face so that it swings +/- 25 deg about it. A horn printed in PLA, glued on the
ruddervator inside the V, takes the Spectra pull line; a torsion spring of music wire, Z-bent and CA-glued across the
hinge, pulls the surface back, as in 2023 (docs/history/feather-2023.png), against the air too (`return_spring`).

The mount is the tail adapter of `geometry.vtail_adapter`: a printed LW-PLA sleeve over the rear end of the boom,
which stops at the hinge line, with a socket for each panel's root tab, as deep as the tab and as long as the fixed
part's root chord, and a guide for the two pull lines at its front. It does the job of the 2023 "VTail Mount" (its
STL is in the git history, CAD/STLs, before 2026-12-27).

`parts(params)` returns every part of the tail as `feather.cad.parts` types, in the airplane's frame: the panels' core
and skins as FlatParts placed on both sides (the left one's outline turned over, so that no placement reflects), the
hinge tapes, the torsion springs, the horns and the adapter.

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
bevel = 30.0  # Of the ruddervator's leading edge, from the sheet's normal, back from the taped face [deg] (judged: 5 past the travel)
travel = hw.ruddervator_travel  # Of each ruddervator, either way [deg]
gap = hw.ruddervator_gap * MM  # Clearance around moving parts, total
horn_thickness = 1.2  # Spanwise
horn_height = 7.0  # Above the panel's inner face
horn_hole_diameter = 1.0  # For the Spectra line
horn_hole_arm = 5.5  # Of the line, from the hinge axis, normal to the panel
horn_foot = (9.0, 5.0, 0.6)  # Chordwise, spanwise and thick: the face glued to the balsa

### Mount, in mm (its wall, bore and sockets from `geometry.vtail_adapter`)
slot_clearance = hw.vtail_socket_clearance * MM  # Of each socket on the sheet's thickness, total
guide_hole_diameter = 1.0
guide_length = 4.0

### Hinge and spring, in mm (judged: the 2023 drawing names them, gives no sizes)
hinge_tape = dict(width=6.0, thickness=0.05, density=1200.0)  # Clear tape (polypropylene film and its adhesive)
# Music wire, Z-bent, CA-glued across the hinge on the outer face, as in 2023, but 12 thou where that had 9: the thinnest
# that `return_spring` finds strong enough for a run this short (9 thou, 15 mm long, let the surface float up in a dive)
spring_thou = 12
spring_wire = spring_thou * 0.0254
spring_legs = (10.0, 28.0)  # Each leg's length, chordwise into either part; the torsion length along the hinge (judged)
spring_shear_modulus = 82.7e9  # Of music wire under 0.8 mm [Pa] (Shigley, Table 10-5, from memory: check)
spring_strength = 0.45 * 2211e6 / spring_wire**0.145  # Its yield in torsion [Pa] (Shigley, Tables 10-4 and 10-6, from memory: check)
spring_factor = 1.5  # Of its moment on the air's, which would let the ruddervator float into the V (`hw.ultimate_factor`'s)
spring_density = 7850.0  # Steel [kg/m^3]


blank_margin = 5.0  # Of a skinned panel's blank over its outline [mm] (judged)
LAYUP_PRESSURE = 5e3  # On the panels' skins while they cure [Pa] (judged: 50 g on each cm^2)


def blank(params: dict):
    """(length, width) [mm] of the blank that a skinned panel is cut from, `blank_margin` over its outline all round; None without skins."""
    if hw.vtail_skins.get(params.get("vtail_skin")) is None:
        return None
    points = onp.vstack([onp.asarray(v, dtype=float) for v in outlines(params).values()])
    return tuple(float(v) for v in onp.sort(onp.ptp(points, axis=0) + 2 * blank_margin)[::-1])


def printed_mass(part: cq.Workplane, density: float) -> float:
    """The mass [kg] of a part [mm] at a solid density [kg/m^3]: for a print, at 100 % infill."""
    return part.val().Volume() * 1e-9 * density


def panel_thickness(params: dict) -> float:
    """Of each V-tail panel [mm]: the sheet's, with its skins."""
    return float(geo.vtail_sheet_thickness(params)) * MM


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
    starts at y_fixed; the ruddervator starts at y_moving (`geometry.vtail_moving_root`), far enough out that,
    deflected `travel` degrees into the V, it clears the plane of symmetry (and so the other ruddervator) by `gap`
    with the chord it has there.
    """
    a = adapter(params)
    return a["tab_root"], a["tab_tip"], float(geo.vtail_moving_root(params)) * MM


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
    """Z of the hole for the pull line [mm] in the panel's flat frame: `horn_hole_arm` from the hinge axis."""
    return hinge_z(params) + horn_hole_arm


def horn_station(params: dict) -> tuple:
    """Where the horn's foot starts on the ruddervator [mm], in the panel's flat frame: (x, y) of its center; behind the
    bevel."""
    _, _, y_moving = root_stations(params)
    y = y_moving + gap + horn_foot[1] / 2
    return float(hinge_x(params, y)) + max(gap, hinge_gap / 2 + bevel_width(params) + 0.1), y


def outlines(params: dict) -> dict:
    """
    The cut outlines of the right panel in its flat frame [mm], as closed polygons {name: [(x, y), ...]}:
    the fixed part with its root tab, and the ruddervator. Each runs along the hinge, half the gap from it.

    Between the socket's mouth (y_fixed) and the ruddervator's root (y_moving), the fixed part runs to the trailing
    edge too, `hinge_gap` short of the ruddervator's root edge, which swings in its own plane: the model's panel
    (`geometry.make_vtail`) is fixed and whole there.
    """
    ys, x_le, chord = planform(params)
    y_tab, y_fixed, y_moving = root_stations(params)
    x_tab = tab_x(params)
    h = float(hinge_x(params))
    out = lambda y, x: [(float(np.interp(y, ys, x)), y)] + list(zip(x[ys > y], ys[ys > y]))  # noqa: E731
    x_te = x_le + chord
    # The root tab is the fixed part's root, carried in to the sleeve's surface
    fixed = [(x_tab[0], y_tab), (h - hinge_gap / 2, y_tab)]
    y_aft = y_moving - hinge_gap  # Outboard edge of the fixed part aft of the hinge
    if y_aft - y_fixed > 0.5:
        root = [(float(np.interp(y_fixed, ys, x_te)), y_fixed)] + [(x, y) for x, y in zip(x_te, ys) if y_fixed < y < y_aft]
        fixed += [(h - hinge_gap / 2, y_fixed)] + root + [(float(np.interp(y_aft, ys, x_te)), y_aft), (h - hinge_gap / 2, y_aft)]
    fixed += [(h - hinge_gap / 2, ys[-1])] + out(y_fixed, x_le)[::-1]
    ruddervator = [(h + hinge_gap / 2, y_moving), (h + hinge_gap / 2, ys[-1])] + out(y_moving, x_te)[::-1]
    return {"fixed": fixed, "ruddervator": ruddervator}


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
    deflected `deflection` [deg] toward +Z. The left panel is its mirror image in Y.
    """
    t = panel_thickness(params)
    ys, _, _ = planform(params)
    _, _, y_moving = root_stations(params)
    plates = {k: cq.Workplane("XY").polyline(v).close().extrude(t / 2, both=True) for k, v in outlines(params).items()}

    ### Bevel: a wedge off the ruddervator's leading edge, from nothing at the taped (outer) face
    x, z = float(hinge_x(params)) + hinge_gap / 2, hinge_z(params)
    wedge = cq.Workplane("XZ", origin=(0, ys[-1] + 1, 0)).polyline(
        [(x - 1, z), (x, z), (x + bevel_width(params), z + t), (x + bevel_width(params), z + t + 1), (x - 1, z + t + 1)])
    ruddervator = plates["ruddervator"].cut(wedge.close().extrude(ys[-1] - y_moving + 2))
    ruddervator = _deflect(ruddervator, params, deflection)
    return cq.Workplane("XY").add(cq.Compound.makeCompound([plates["fixed"].val(), ruddervator.val()]))


def vtail_horn_flat(params: dict, deflection: float = 0.0) -> cq.Workplane:
    """
    The horn of the right ruddervator, in the panel's flat frame [mm]: a foot glued on the +Z face and a fin
    with the hole for the pull line, `horn_hole_arm` from the hinge axis. Deflected with the ruddervator; at
    zero deflection it stands on its foot, as printed. The left horn is its mirror image.
    """
    t = panel_thickness(params)
    x0, y = horn_station(params)
    length, width, thickness = horn_foot
    foot = cq.Workplane("XY").box(length, width, thickness, centered=(False, True, False)).translate((x0, y, t / 2))
    fin = (
        cq.Workplane("XZ", origin=(0, y + horn_thickness / 2, 0))
        .polyline(
            [
                (x0, t / 2 + thickness / 2),
                (x0 + length, t / 2 + thickness / 2),
                (x0 + 3.0, t / 2 + horn_height),
                (x0, t / 2 + horn_height),
            ]
        )
        .close()
        .extrude(horn_thickness)
    )
    hole = (
        cq.Workplane("XZ", origin=(0, y + horn_thickness / 2 + 1, 0))
        .center(x0 + 1.5, horn_hole_z(params))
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
        .translate((params["x_tail"] * MM, 0, geo.boom_z * MM))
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

    m = (shift(params["x_tail"] * MM, 0, geo.boom_z * MM) @ rotation(0, params["vtail_dihedral"])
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


def bevel_marks(params: dict) -> list:
    """Polylines [mm, flat frame] of the ruddervator's bevel: its leading edge (the hinge, half the gap aft) on the taped
    outer face, and the line on the inner face to which it is sanded (`bevel_width`, as `vtail_panel_flat` cuts it)."""
    ys, _, _ = planform(params)
    _, _, y_moving = root_stations(params)
    x_le = float(hinge_x(params)) + hinge_gap / 2
    return [onp.array([(x, y_moving), (x, ys[-1])]) for x in (x_le, x_le + bevel_width(params))]


def spring_path(params: dict) -> onp.ndarray:
    """The torsion spring's Z [mm, flat frame, on the outer face]: forward into the fixed part, along the hinge,
    aft into the ruddervator, outboard of the horn."""
    _, y_horn = horn_station(params)
    h, (leg, run) = float(hinge_x(params)), spring_legs
    y0 = y_horn + horn_foot[1] / 2 + 3.0
    z = -panel_thickness(params) / 2 - hinge_tape["thickness"] - spring_wire / 2  # Over the outer face's tape
    return onp.array([(h - leg, y0, z), (h, y0, z), (h, y0 + run, z), (h + leg, y0 + run, z)])


def air_moment(params: dict, speed, deflection):
    """
    The air's moment about the hinge [N mm] on a ruddervator deflected `deflection` [deg] out of the V, at `speed` [m/s],
    positive back into the V: thin-airfoil theory's (Glauert's plain flap), which is `hinge_moment_coefficient` c_f^2 a
    unit of span. It is an upper bound: at these Reynolds numbers NeuralFoil's pressures on a flapped NACA 0003 give 60 to 90%
    of it. The panel's own angle to the flow is left out: in a trimmed glide it is opposite to the deflection, and relieves it.
    """
    y, y_moving = planform(params)[0], root_stations(params)[2]
    along = onp.linspace(y_moving, y[-1], 101)
    c_f = (1 - params["vtail_hinge_fraction"]) * onp.interp(along, y, planform(params)[2])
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


def line_travel(params: dict, tied: float) -> tuple:
    """(in, out): how much line a servo takes up to full throw into the V, and pays out to full throw out [mm], from where it
    is tied, `tied` [deg] out of the V: the way along the chord of the horn's hole, which stands above the hinge and behind it."""
    behind = horn_station(params)[0] + 1.5 - float(hinge_x(params))

    def x(deg):  # Of the hole, `deg` out of the V
        return behind * onp.cos(onp.radians(deg)) + horn_hole_arm * onp.sin(onp.radians(deg))

    return float(x(tied) - x(-travel)), float(x(travel) - x(tied))


def return_spring(params: dict, perf: dict) -> dict:
    """
    The return springs' setting and what it holds, from the design's `perf` (its speeds and elevator deflections).

    The line only pulls, into the V: the spring alone holds the ruddervator out against the air. It must do so with
    `spring_factor` at the glide's trim (the most elevator of any of its trimmed glides) up to the dive speed, and at full
    throw out of the V up to the fastest speed the design is trimmed for. The spring is a torsion bar as long as its run:
    its moment falls evenly to none at the angle to which it is bent, `free` [deg] out of the V, the least that does it, to
    5 deg. Returns also `rate` [N mm/deg], `moment` {deflection out of the V [deg]: [N mm]} at full throw in, neutral, trim and
    full throw out; `trim` [deg]; `dive` and `fast`, those speeds [m/s]; `air_trim` and `air_full`, the air's moments there
    [N mm]; `margin_trim` and `margin_full` (the spring's over the air's); `held_full` [m/s], the speed up to which it holds full throw with its factor;
    `stress` [Pa], its most, at full throw in; `pull_neutral` and `pull` [N], the line's at the horn in still air at neutral,
    and at full throw into the V at `fast`, where the servo works against spring and air both.
    """
    rate = spring_shear_modulus * onp.pi * (spring_wire * 1e-3) ** 4 / 32 / (spring_legs[1] * 1e-3) * 1e3 * onp.pi / 180
    trims = onp.concatenate([onp.ravel(perf[k]) for k in ("elevator", "envelope_elevators", "polar_elevators", "robust_elevators") if k in perf])
    trim, dive, fast = max(float(onp.max(trims)), 0.0), float(perf["dive_speed"]), float(onp.max(perf["envelope_speeds"]))
    air_trim, air_full = float(air_moment(params, dive, trim)), float(air_moment(params, fast, travel))
    free = 5 * onp.ceil(max(trim + spring_factor * air_trim / rate, travel + spring_factor * air_full / rate) / 5)
    moment = {v: rate * (free - v) for v in (-travel, 0.0, trim, travel)}
    lever = horn_hole_arm * onp.cos(onp.radians(travel))
    return dict(rate=rate, free=float(free), moment=moment, trim=trim, dive=dive, fast=fast, air_trim=air_trim, air_full=air_full,
                margin_trim=moment[trim] / air_trim if air_trim else onp.inf, margin_full=moment[travel] / air_full,
                held_full=fast * onp.sqrt(moment[travel] / (spring_factor * air_full)),
                stress=16 * moment[-travel] * 1e-3 / (onp.pi * (spring_wire * 1e-3) ** 3),
                pull_neutral=moment[0.0] / horn_hole_arm, pull=(moment[-travel] + air_full) / lever)


def parts(params: dict) -> list:
    """
    Every part of the tail, in the airplane's frame (geometry axes, mm), as `feather.cad.parts` types, both sides:
    the panels' core (balsa or Rohacell, params["vtail_core"]) as FlatParts, the fixed part and the ruddervator
    apart, and the skins on both faces (params["vtail_skin"], if any); the hinge tape on the outer face; the printed
    horns (on their feet, as printed) and the tail adapter; the torsion springs. The ruddervators' bevels are
    marks on their cores (sanded after cutting); the solids of `vtail_panel` have them cut.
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
    _, _, y_moving = root_stations(params)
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
                ))
        mirror, placement = _flat_placement(params, side, -t / 2 - tape["thickness"])
        out.append(FlatPart(
            name=f"vtail_hinge_tape_{name}", group="hinge", material="tape", thickness=tape["thickness"],
            density=tape["density"], outline=_ccw(tape_outline(y_moving), mirror), grain=None, mirrored_twin=False,
            frame="airplane", placement=placement, label="Hinge tape, on the outer face only (judged: clear tape)",
        ))
        m = panel_matrix(params, side)
        path = (m @ onp.c_[spring_path(params), onp.ones(4)].T).T[:, :3]
        normal = m[:3, :3] @ [0, 0, 1.0]
        out.append(StockPart(
            name=f"vtail_spring_{name}", group="hinge", material="music wire", stock=f"music wire {spring_thou} thou ({spring_wire:.2f} mm)",
            section=(spring_wire,), density=spring_density, path=path, up=onp.tile(normal, (4, 1)),
            mirrored_twin=False, frame="airplane", label="Torsion spring, Z-bent, CA-glued across the hinge",
        ))
        horn = vtail_horn(params, side)
        bed = onp.eye(4)
        bed[2, 3] = -t / 2  # The horn's foot on the panel's face, z = t/2 in the flat frame
        flip = onp.diag([1.0, -1.0, 1.0, 1.0]) if side < 0 else onp.eye(4)
        out.append(SolidPart(
            name=f"vtail_horn_{name}", group="printed", material="PLA", density=_pla_density(), shape=horn,
            mirrored_twin=False, frame="airplane", printed=True,
            print_placement=bed @ flip @ onp.linalg.inv(m), label=f"Horn, {name} ruddervator",
        ))
    mount = vtail_mount(params)
    bed = onp.eye(4)
    bed[:3, :3] = [[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]  # Standing on its closed rear end: x -> -z
    from feather.cad.pod import _transformed  # Here, as pod imports this module

    bb = _transformed(mount, bed).BoundingBox()
    bed[:3, 3] = [-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin]
    out.append(SolidPart(
        name="vtail_mount", group="printed", material="LW-PLA", density=hw.lw_pla_density, shape=mount,
        mirrored_twin=False, frame="airplane", printed=True, print_placement=bed, label="Tail adapter",
    ))
    return out


def _pla_density():
    from feather.cad.pod import pla_density  # Here, as pod imports this module

    return pla_density


def vtail_panel(params: dict, side: int = 1, deflection: float = 0.0) -> cq.Workplane:
    """One V-tail panel in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_panel_flat(params, deflection), params, side)


def vtail_horn(params: dict, side: int = 1, deflection: float = 0.0) -> cq.Workplane:
    """One ruddervator's horn in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_horn_flat(params, deflection), params, side)


def vtail_mount(params: dict) -> cq.Workplane:
    """
    The tail adapter in geometry axes [mm] (`geometry.vtail_adapter`): a sleeve over the rear end of the boom, its
    bore stopping at the boom's end, x_tail, and closed behind it, with a socket for each panel's root tab (at the
    panel's dihedral and incidence) and a guide with one hole per pull line on top of its front end.
    """
    a = adapter(params)
    t = panel_thickness(params)
    r_bore, r_out, w = a["bore_radius"], a["outer_radius"], a["wall"]
    y_tab, y_fixed, _ = root_stations(params)
    x_tab = tab_x(params)
    x_tail = params["x_tail"] * MM
    z_boom = geo.boom_z * MM

    ### Sockets, in the panel's flat frame, then placed like the panels: from inside the sleeve out to the tab's tip
    slot_thickness = t + slot_clearance
    x0, x1 = x_tab[0] - gap / 2, x_tab[1] + gap / 2  # The slot, with room for the tab
    socket = (
        cq.Workplane("XY")
        .box(x1 - x0 + 2 * w, y_fixed + 2, slot_thickness + 2 * w, centered=(False, False, True))
        .translate((x0 - w, -2, 0))
    )
    slot = cq.Workplane("XY").box(x1 - x0, y_fixed - y_tab + 1, slot_thickness, centered=(False, False, True)).translate(
        (x0, y_tab, 0)
    )

    x_front, x_back = a["x_front"] - gap / 2, a["x_back"]
    sleeve = cq.Workplane("YZ", origin=(x_front, 0, z_boom)).circle(r_out).extrude(x_back - x_front)
    guide = (
        cq.Workplane("YZ", origin=(x_front, 0, z_boom + r_out + 0.3))
        .rect(2 * (guide_hole_diameter + w) + 1.0, 2 * (guide_hole_diameter / 2 + w))
        .extrude(guide_length)
    )
    mount = sleeve.union(guide)
    for side in (1, -1):
        mount = mount.union(panel_to_geometry(socket, params, side))
    for side in (1, -1):
        mount = mount.cut(panel_to_geometry(slot, params, side))
    bore = cq.Workplane("YZ", origin=(x_front - 5, 0, z_boom)).circle(r_bore).extrude(x_tail - x_front + 5)
    guide_holes = (
        cq.Workplane("YZ", origin=(x_front - 1, 0, z_boom + r_out + 0.3))
        .pushPoints([(s * (guide_hole_diameter / 2 + 0.5), 0) for s in (1, -1)])
        .circle(guide_hole_diameter / 2)
        .extrude(guide_length + 2)
    )
    return mount.cut(bore).cut(guide_holes)


def vtail_parts(params: dict) -> dict:
    """The printed parts of the tail: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    from feather.cad.pod import pla_density  # Here, as pod imports this module

    return {
        "vtail_mount": (vtail_mount(params), hw.lw_pla_density),
        "vtail_horn_right": (vtail_horn(params, 1), pla_density),
        "vtail_horn_left": (vtail_horn(params, -1), pla_density),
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
    (x_horn, y_horn), (length, width, _) = horn_station(params), horn_foot
    cuts = list(outlines(params).values())
    marks = {
        "socket": [(x_tab[0], y_fixed), (x_tab[1], y_fixed)],
        "horn": [(x_horn, y_horn - width / 2), (x_horn + length, y_horn - width / 2),
                 (x_horn + length, y_horn + width / 2), (x_horn, y_horn + width / 2), (x_horn, y_horn - width / 2)],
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
