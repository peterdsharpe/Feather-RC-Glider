"""
CAD of Feather's pod and boom: the printed motor mount, avionics mount, wing mount and shell on the front of the
boom; the boom; the bought motor, its bolts, the propeller, the brick and the battery; and the pull lines to the
ruddervators. `parts(params)` returns them all as `feather.cad.parts` types, in the airplane's frame.

The shell is the model's (`geometry.pod_xsecs`, whose sections hold what the pod carries), `hardware.pod_shell_thickness`
thick, and everything else of the pod lies inside it: the motor mount's plate is the shell's nose section less its
wall, and the mount is cut to the shell's inside.

Units: shapes are in mm, in geometry axes (see `feather.geometry`: x aft, y right, z up, origin at the wing
root leading edge); parameters are in meters and degrees. The parts sit where the mass model puts what they
carry: the motor at `geometry.motor_x`, the brick (receiver, ESC and servos) on top of the boom at
`geometry.brick_x` and the battery below it at `geometry.battery_x`, all relative to `x_nose`, and the wing
on a saddle with the boom axis `geometry.boom_z` below the root chord line.

Dimensions measured on the 2023 STLs (CAD/STLs in the git history before 2026-12-27, in mm):
    Motor Mount: a 0.8 mm plate with 4 holes of 2.2 mm on a 6.3 mm square (a 9.0 mm circle) and a 3.5 mm
        center hole for the shaft's circlip; the motor axis 8.95 mm above the boom axis, so that the screws
        clear the boom; a 7.2 mm boom bore. In 2023 the same part carried the brick and battery on 1.2 mm
        plates tangent to the boom, 41 mm long: shorter than the 88 mm of `geometry.pod_length`.
    Wing Mount: two airfoil-shaped side walls 1.2 mm thick, 19.5 mm apart, 120 mm long, with the spar
        joiner between them.
"""

import sys
from pathlib import Path

import aerosandbox.numpy as np
import cadquery as cq
import numpy as onp

from feather import geometry as geo
from feather import hardware as hw
from feather.cad import tail
from feather.cad.parts import SolidPart, StockPart
from feather.cad.tail import MM, printed_mass

pla_density = 1.24e3  # Solid PLA, for parts that must be stiff [kg/m^3] (NatureWorks Ingeo 4043D data sheet)

wall = hw.pod_slot_wall * MM  # Of sleeves, sockets and trays [mm]: the model's (`geometry.pod_xsecs` holds them)
clearance = geo.pod_fit_clearance * MM  # Radial, of bores over the boom and the spar [mm]
shell_wall = hw.pod_shell_thickness * MM  # Of the pod's printed shell [mm]

### Motor mount [mm]
motor_axis_above_boom = 8.95  # Measured on the 2023 Motor Mount
motor_bolt_square = 6.3  # Side of the square of the 4 bolt holes (9.0 mm circle), measured
motor_bolt_hole = 2.2  # Measured
motor_shaft_hole = 3.5  # Measured
circlip_relief = 2.0  # Behind the plate, for the shaft's end and its circlip (judged)
# The bolts: M2 countersunk (DIN 965: head 3.8 mm across, 1.2 mm high), sunk flush in the plate's back face, so that
# the lower two clear the boom's front end, which starts at that face: with a socket head they would not on a boom
# scaled up (boom_scale 1.32: the boom's top 1.4 mm below the lower bolts' axes). Judged: the 2023 drawing gives no
# size; the 2.2 mm holes take M2.
motor_bolt_head = (3.8, 1.2)  # Across, and high
motor_bolt_length = 3.0  # Under the head, into the motor's base (judged)
motor_plate = hw.motor_plate_thickness * MM  # (judged there)
motor_socket_length = geo.battery_slot_front * MM - motor_plate  # Of the boom socket behind the plate, to the slot

### Avionics mount [mm]
tray = geo.pod_tray * MM  # Floor under the brick, and roof over the battery
lip = geo.pod_lip * MM  # Height of the rims that locate the brick
battery_slide = geo.battery_slide * MM  # Either way, to set the CG
battery_window = 3.0  # Lips left either side of the window in the bottom of the battery slot

### Wing mount [mm]
saddle_width = 20.0  # Across the side walls; 19.5 mm in 2023
saddle_wall = 1.2
saddle_x = (0.08, 0.75)  # Front and rear, over the root chord
peg_diameter = 3.0  # Rubber-band pegs
peg_overhang = 5.0  # Beyond each side wall
spar_socket_length = 15.0  # Along each spar, from the plane of symmetry
collar_length = 6.0  # Of each collar on the boom, at the ribs
linkage_hole = 1.5  # Diameter of the passages for the pull lines through the ribs
# The saddle of the constructions without a spar tube (`_saddle`)
keel_wall = 0.8  # Of the keel under the root ribs, two extrusion lines (judged)
seat = 1.0  # Thickness of the keel's seat under the root ribs, below them (judged)
seat_lip = 0.8  # Of its lips beside them, wide and high (judged)
frame_thickness = 2.0  # Of the front and rear frames (judged)
saddle_slide = 10.0  # Of the saddle on the boom, either way, before it is glued, to set the CG (judged; `slide_range`)
peg_hole = peg_diameter + 0.1  # The pegs are 3 mm bamboo skewers, glued in (judged)
bamboo_density = 700.0  # [kg/m^3] (judged)
# Contest rubber strip, 1/16 in: the wing's band [mm, kg/m^3] (judged)
rubber = dict(width=1.6, thickness=1.1, density=930.0, stretch=2.0)

### The battery bay [mm]
brick_tape = 0.1  # Double-sided transfer tape under the brick (judged: foam tape, 1 mm, would press it into the shell)
pad_foam = dict(density=30.0, squeeze=1.3)  # Soft polyethylene foam [kg/m^3], cut so many times as thick as its gap (judged)
pad_width = 12.0  # (judged: inside the hatch's edges)
hatch_gap = 0.2  # Round the hatch in its opening (judged)
shell_lip = 1.5  # Of the bottom half's lip above the parting, inside the top half, and of its foot below (judged)
shell_lip_gap = 0.1  # Between the lip and the top half (judged)
lead_diameter = 1.2  # Of each of the motor's three leads, 28 AWG in silicone (judged: Happymodel gives no wire size; measure them)
lead_hole = round(lead_diameter * (1 + 2 / 3**0.5) + 0.4, 1)  # In the motor's plate, for the three in a bundle, and 0.4 to spare (judged)

### Bought parts [mm]: sizes from `feather.hardware` where it has them; the rest judged, to draw them
motor_can_length = 11.0  # Of the EX1103's can; the shaft makes up the rest of `hardware.motor_length` (judged)
motor_shaft_diameter = 1.5  # The EX1103's bare shaft (Happymodel's data)
# The folding propeller [hardware: HF]: HyperFlight's 5.5 x 3.3 in blades (HF55X33, 1.8 g a pair, 1.5 mm pins) in
# the Sugar Glider's printed 25.5 mm spinner yoke (2.4 g), on a hub that grips the shaft (0.5 g with its screws)
folding_blade_diameter = 5.5 * 25.4
folding_blade_mass = 1.8e-3 / 2  # Each [kg]
spinner_diameter = 25.5
spinner_mass = 2.4e-3  # [kg]
prop_hub_mass = hw.folding_propeller_mass - 2 * folding_blade_mass - spinner_mass  # [kg]: 0.5 g
spinner_length = 8.0  # (judged)
# The hub is printed, as none is sold: it is glued on the motor's shaft between its bell and the spinner, which two M2 screws
# hold to it (HyperFlight's page: "Mounts using two M2 bolts onto the front of the motor").
prop_hub_diameter = 9.0  # (judged: 1.2 mm of wall round the screws)
prop_hub_screws = 5.0  # Between its two screws' axes (judged: the usual two-hole mount of 1.5 mm shaft motors; check on the spinner)
prop_hub_pilot = 1.6  # Of their holes, for M2 to cut its thread (judged)
prop_hub_fit = 0.05  # Of glue round the shaft (judged; drill it out by hand)
blade_hinge = 13.0  # Of each blade's pin from the axis: 26 mm across the pins [HF]
blade_chords = (12.0, 7.0)  # Root and tip, of each blade drawn flat (judged: HyperFlight gives no planform)
blade_thickness = 1.2  # (judged)
# The pull lines: Spectra braid, one per ruddervator, pulled by the brick's linear servos against the torsion spring
# (docs/history/feather-2023.png). The brick carries its servos: no separate servo parts.
pull_line_diameter = 0.2  # 20 lb Spectra braid (judged)
pull_line_density = 970.0  # UHMWPE [kg/m^3]
# The model's wires and connectors, inside `hardware.pod_mass` with the mounts (its comment: 5.0 g less the 2023
# design's 4.15 g of prints)
pod_wires_mass = 0.85e-3


def boom_radius(params: dict, x) -> float:
    """The boom's outer radius [mm] at x [mm]: it tapers linearly from x_nose to x_tail."""
    x_nose, x_tail = params["x_nose"] * MM, params["x_tail"] * MM
    f = (x - x_nose) / (x_tail - x_nose)
    return MM / 2 * geo.boom_diameters(params, f)[0]


def _rod(x0, x1, y, z, r):
    """A cylinder along x, from x0 to x1 [mm], of radius r, on the axis (y, z)."""
    return cq.Workplane("YZ", origin=(x0, y, z)).circle(r).extrude(x1 - x0)


def _box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def _boom_bore(params, x0, x1):
    """The hole for the boom between x0 and x1 [mm], at its largest diameter there, plus clearance."""
    return _rod(x0 - 1, x1 + 1, 0, geo.boom_z * MM, boom_radius(params, x0) + clearance)


def motor_axis(params: dict):
    """The motor's axis: its (y, z) [mm], and x [mm] of the mount's front face (x_nose)."""
    return 0.0, geo.boom_z * MM + motor_axis_above_boom, params["x_nose"] * MM


def shell_section(params: dict, i: int, inset: float = 0.0, n: int = 72) -> list:
    """
    The points [mm] of the pod shell's `i`-th cross-section (`geometry.pod_xsecs`), as AeroSandbox draws it
    (`FuselageXSec.get_3D_coordinates`), with its width and height less `2 inset` [mm]: inset 0 is the shell's
    outer surface, `shell_wall` its inner one.
    """
    xsec = geo.pod_xsecs(params)[i]
    xsec = type(xsec)(
        xyz_c=np.array(xsec.xyz_c, dtype=float),
        width=float(xsec.width) - 2 * inset / MM,
        height=float(xsec.height) - 2 * inset / MM,
        shape=xsec.shape,
    )
    x, y, z = xsec.get_3D_coordinates(np.linspace(0, 2 * np.pi, n + 1)[:-1])
    return [cq.Vector(MM * float(xi), MM * float(yi), MM * float(zi)) for xi, yi, zi in zip(x, y, z)]


def _loft(sections: list) -> cq.Solid:
    """A ruled loft through closed, periodic splines through each list of points: as AeroSandbox lofts a fuselage,
    straight between its cross-sections."""
    wires = [cq.Wire.assembleEdges([cq.Edge.makeSpline(points, periodic=True)]) for points in sections]
    return cq.Solid.makeLoft(wires, ruled=True)


def shell_inside(params: dict) -> cq.Solid:
    """Everything inside the pod's shell [mm]: what the shell holds must lie in it."""
    return _loft([shell_section(params, i, shell_wall) for i in range(len(geo.pod_xsecs(params)))])


def pod_shell(params: dict) -> cq.Workplane:
    """
    The pod's shell [mm], in LW-PLA, `hardware.pod_shell_thickness` thick: the model's outer surface
    (`geometry.pod_xsecs`) less the same sections, each `shell_wall` smaller across both ways. Open in front, where
    the motor mount's plate closes it (glued at its rim), and behind, where it ends on the boom: its wall runs on down to
    the boom's bore there, and feathers out on it over its last millimeter (judged: glued there). The pull lines leave it
    through a notch in its taper. It prints in two halves (`shell_halves`).
    """
    xsecs = geo.pod_xsecs(params)
    n = len(xsecs)
    outer = _loft([shell_section(params, i) for i in range(n)])
    x_taper = float(xsecs[-1].xyz_c[0]) * MM
    r_bore, r_end = boom_radius(params, x_taper - 2.0) + clearance, float(xsecs[-1].width) * MM / 2 - shell_wall
    inner = [shell_section(params, i, shell_wall) for i in range(n - 1)]
    inner.append([cq.Vector(x_taper, r_end * np.cos(t), geo.boom_z * MM + r_end * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 73)[:-1]])
    shell = cq.Workplane().add(outer).cut(cq.Workplane().add(_loft(inner)))
    shell = shell.cut(_rod(x_taper - 40, x_taper + 1, 0, geo.boom_z * MM, r_bore))
    # The pull lines' exit: a notch down to the parting, so that the top half lifts off with the lines tied
    lines = pull_line_paths(params)
    _, y, z = lines[1][0]
    y, z, x_box = y + linkage_hole / 2, z + linkage_hole / 2, float(xsecs[-2].xyz_c[0]) * MM
    shell = shell.cut(_box(x_box, x_taper + 1, -y, y, geo.boom_z * MM, z))
    return shell.cut(_hatch_box(params))


def parting_line(params: dict) -> list:
    """
    The (x, z) [mm] of the line, seen from the side, along which the shell's halves part: through the middle of each of
    its cross-sections, where each is widest, so that each half goes on and comes off straight up or down, past
    everything the shell holds.
    """
    return [(float(q.xyz_c[0]) * MM, float(q.xyz_c[2]) * MM) for q in geo.pod_xsecs(params)]


def _below_parting(params: dict, raised: float = 0.0) -> cq.Workplane:
    """Everything below the parting, `raised` [mm] above it."""
    line = [(x, z + raised) for x, z in parting_line(params)]
    line = [(line[0][0] - 5, line[0][1]), *line, (line[-1][0] + 5, line[-1][1])]
    return cq.Workplane("XZ", origin=(0, 100, 0)).polyline([*line, (line[-1][0], -200), (line[0][0], -200)]).close().extrude(200)


def shell_halves(params: dict) -> dict:
    """
    The shell's two halves as printed [mm], {"pod_shell_bottom", "pod_shell_top"}, parted along `parting_line`. The bottom
    one is glued on from below, with the battery's hatch in it. The top one comes off, for the brick, the motor's leads
    and the lines at the servos: it sits over a lip that stands `shell_lip` above the parting inside it, along the box from
    the slot's front to the taper (`shell_lip_gap` of room), and is held by tape round the pod.
    """
    whole, below = pod_shell(params), _below_parting(params)
    (x0, _), (x1, _) = parting_line(params)[1:3]

    def ring(inset):
        return cq.Workplane().add(_loft([shell_section(params, i, inset) for i in (1, 2)]))

    band = _below_parting(params, shell_lip).cut(_below_parting(params, -shell_lip))
    lip_ = ring(shell_wall + shell_lip_gap).cut(ring(2 * shell_wall + shell_lip_gap)).intersect(band)
    foot = ring(shell_wall - 0.01).cut(ring(shell_wall + shell_lip_gap + 0.01)).intersect(band).intersect(below)  # Joins it to the wall
    lip_ = lip_.union(foot).intersect(_box(x0 + 0.5, x1 - 0.5, -100, 100, -200, 200))
    return {"pod_shell_bottom": whole.intersect(below).union(lip_), "pod_shell_top": whole.cut(below)}


def _hatch_box(params: dict, gap: float = 0.0) -> cq.Workplane:
    """The battery bay's opening [mm]: below the slot, between its walls and along the cell and its travel; `gap` smaller
    all round."""
    x0, x1, y1, z0, z1 = battery_slot(params)
    return _box(x0 + gap, x1 - gap, -y1 + gap, y1 - gap, z0 - 50, (z0 + z1) / 2)


def pod_hatch(params: dict) -> cq.Workplane:
    """The hatch [mm]: the piece of the shell that closes the battery bay's opening, taped on at its front and rear edges."""
    whole = _loft([shell_section(params, i) for i in range(len(geo.pod_xsecs(params)))])
    return cq.Workplane().add(whole).cut(cq.Workplane().add(shell_inside(params))).intersect(_hatch_box(params, hatch_gap))


def motor_mount(params: dict) -> cq.Workplane:
    """
    The motor mount [mm], in PLA: a plate for the EX1103's four bolts, front face at x_nose, cut to the inside
    of the pod shell's nose (`geometry.pod_xsecs`), which holds the motor's face and, `motor_axis_above_boom`
    below it, a socket for the front end of the boom; a keel between the two, in the plane of symmetry, relieved
    behind the shaft's hole for the shaft's end and its circlip. All of it lies inside the shell.
    """
    _, z_motor, x_nose = motor_axis(params)
    z_boom = geo.boom_z * MM
    r_bore = boom_radius(params, x_nose) + clearance
    r_socket = r_bore + wall
    r_motor = hw.motor_diameter * MM / 2
    nose = [cq.Vector(x_nose, p.y, p.z) for p in shell_section(params, 0, shell_wall)]
    plate = cq.Workplane().add(
        cq.Solid.extrudeLinear(cq.Face.makeFromWires(cq.Wire.assembleEdges([cq.Edge.makeSpline(nose, periodic=True)])),
                               cq.Vector(motor_plate, 0, 0))
    )
    x_end = x_nose + motor_plate + motor_socket_length
    socket = _rod(x_nose, x_end, 0, z_boom, r_socket)
    keel = (
        cq.Workplane("XZ", origin=(0, wall / 2, 0))
        .polyline([(x_nose + motor_plate - 0.01, z_boom), (x_nose + motor_plate - 0.01, z_motor + r_motor - 1.0), (x_end, z_boom)])
        .close()
        .extrude(wall)
    )
    bolts = (
        cq.Workplane("YZ", origin=(x_nose - 1, 0, z_motor))
        .rect(motor_bolt_square, motor_bolt_square, forConstruction=True)
        .vertices()
        .circle(motor_bolt_hole / 2)
        .extrude(motor_plate + 2)
    )
    # The shaft's hole, and behind it a relief in the keel for the shaft's end and its circlip
    shaft = _rod(x_nose - 1, x_nose + motor_plate + circlip_relief, 0, z_motor, motor_shaft_hole / 2)
    bolts = bolts.union(motor_bolts(params, countersink_only=True))
    # The motor's leads pass the plate beside the boom's socket, below the motor
    bolts = bolts.union(_rod(x_nose - 1, x_nose + motor_plate + 1, r_socket + lead_hole / 2, z_boom + lead_hole, lead_hole / 2))
    socket_bore = _rod(x_nose + motor_plate, x_end + 1, 0, z_boom, r_bore)
    mount = plate.union(socket).union(keel).intersect(cq.Workplane().add(shell_inside(params)))
    return mount.cut(bolts).cut(shaft).cut(socket_bore)


def motor_bolt_axes(params: dict) -> list:
    """The (y, z) [mm] of the motor's four bolts, on a square of `motor_bolt_square` about the motor's axis."""
    _, z_motor, _ = motor_axis(params)
    h = motor_bolt_square / 2
    return [(sy * h, z_motor + sz * h) for sy in (1, -1) for sz in (1, -1)]


def motor_bolts(params: dict, countersink_only: bool = False) -> cq.Workplane:
    """
    The motor's four M2 countersunk bolts [mm] (`motor_bolt_head`), their heads flush with the plate's back face,
    their shanks forward into the motor's base; or, with `countersink_only`, only their heads' cones, to cut from
    the plate.
    """
    _, _, x_nose = motor_axis(params)
    d, k = motor_bolt_head
    x_back = x_nose + motor_plate
    out = None
    for y, z in motor_bolt_axes(params):
        cone = cq.Solid.makeCone(motor_bolt_hole / 2 if countersink_only else 1.0, d / 2, k,
                                 cq.Vector(x_back - k, y, z), cq.Vector(1, 0, 0))
        bolt = cq.Workplane().add(cone)
        if countersink_only:
            bolt = bolt.union(_rod(x_back - 0.01, x_back + 0.01, y, z, d / 2))
        else:
            bolt = bolt.union(_rod(x_back - k - motor_bolt_length, x_back - k + 0.01, y, z, 1.0))
        out = bolt if out is None else out.union(bolt)
    return out


def avionics_layout(params: dict) -> dict:
    """
    Where the brick and battery go [mm]: {"brick": (x0, x1, z0, z1), "battery": (x0, x1, z0, z1)}, the
    battery (the design's cell, `hardware.battery`) at the middle of its travel, with the same heights as in
    `feather.mass`.
    """
    x_nose = params["x_nose"] * MM
    z_boom = geo.boom_z * MM
    r = boom_radius(params, x_nose)
    z_tray = z_boom + r + tray
    L, _, H = (s * MM for s in hw.brick_size)
    l, _, h = (float(s) * MM for s in hw.battery(params)["size"])
    xb, xp = x_nose + geo.brick_x * MM, x_nose + float(geo.battery_x(params)) * MM
    z1 = z_boom - r - tray - clearance
    return {
        "brick": (xb - L / 2, xb + L / 2, z_tray + brick_tape, z_tray + brick_tape + H),
        "battery": (xp - l / 2, xp + l / 2, z1 - h, z1),
    }


def battery_slot(params: dict) -> tuple:
    """The battery's slot [mm]: x0, x1 (the cell and its travel), its inner half width, and the z of its bottom and top."""
    x0, x1, z0, z1 = avionics_layout(params)["battery"]
    return (x0 - battery_slide, x1 + battery_slide, float(hw.battery(params)["size"][1]) * MM / 2 + 2 * clearance,
            z0 - 2 * clearance, z1)


def battery_pad(params: dict) -> dict:
    """The foam pad glued in the hatch, which holds the cell up against its roof wherever it slides [mm]: x0 and x1, z0 (the
    hatch's inside at the pad's edges) and z1 (the cell's underside), and thickness, as cut."""
    x0, x1, _, _, _ = battery_slot(params)
    z1 = avionics_layout(params)["battery"][2]
    inside = onp.array([p.toTuple()[1:] for p in shell_section(params, 1, shell_wall, 720)])
    low = inside[inside[:, 1] < z1]
    z0 = float(onp.interp(pad_width / 2, *low[onp.argsort(low[:, 0])].T))
    return dict(x0=x0 + 1.0, x1=x1 - 1.0, z0=z0, z1=z1, thickness=pad_foam["squeeze"] * (z1 - z0))


def avionics_mount(params: dict) -> cq.Workplane:
    """
    The avionics mount [mm], in LW-PLA: a sleeve on the boom carrying a tray for the brick on top and, below, a slot,
    open at the bottom, in which the battery slides `battery_slide` either way to trim the CG. The cell goes in from
    below, through the shell's hatch (`pod_hatch`), whose foam pad (`battery_pad`) holds it up against the slot's roof. (On the wings with a spar tube, of before 2026-12-27, the slot has a floor.)
    """
    lay = avionics_layout(params)
    bx0, bx1, bz0, _ = lay["brick"]
    bz0 -= brick_tape
    px0, px1, _, pz1 = lay["battery"]
    W = hw.brick_size[1] * MM
    w, h = (float(s) * MM for s in hw.battery(params)["size"][1:])
    z_boom = geo.boom_z * MM
    px0, px1 = px0 - battery_slide, px1 + battery_slide
    x0, x1 = min(bx0, px0), max(bx1, px1)
    r_bore = boom_radius(params, x0) + clearance

    sleeve = _rod(x0, x1, 0, z_boom, r_bore + wall)
    brick_tray = _box(bx0 - wall, bx1 + wall, -W / 2 - wall, W / 2 + wall, bz0 - tray - 0.5, bz0)
    brick_tray = brick_tray.union(  # Rims along both sides and across the front
        _box(bx0 - wall, bx1 + wall, -W / 2 - wall, W / 2 + wall, bz0 - 0.01, bz0 + lip).cut(
            _box(bx0, bx1 + 2 * wall, -W / 2, W / 2, bz0 - 1, bz0 + lip + 1)
        )
    )
    yi, zi0, zi1 = w / 2 + 2 * clearance, pz1 - h - 2 * clearance, pz1
    slot = _box(px0, px1, -yi - wall, yi + wall, zi0 - wall, zi1 + tray + 0.5)
    slot = slot.cut(_box(px0 - 1, px1 + 1, -yi, yi, zi0, zi1))
    if has_spar_tube(params):
        slot = slot.cut(_box(px0 + 4, px1 - 4, -yi + battery_window, yi - battery_window, zi0 - wall - 1, zi0 + 0.1))
    else:
        slot = slot.cut(_box(px0 - 1, px1 + 1, -yi, yi, zi0 - wall - 1, zi0 + 0.1))
        slot = slot.intersect(cq.Workplane().add(shell_inside(params)))
    return sleeve.union(brick_tray).union(slot).cut(_boom_bore(params, x0, x1))


def _wing_lower_cutter(params: dict, side: int) -> cq.Workplane:
    """
    Everything above the lower surface of one half of the wing, from the root to its next cross-section
    [mm]: a ruled loft, as AeroSandbox lofts the wing, of the cross-sections' lower surfaces, each closed
    far above, in the planes in which AeroSandbox draws them (normal to the half's span).
    """
    wing = geo.make_wing(params)
    wires = []
    for i in (0, 1):
        xsec = wing.xsecs[i]
        lower = xsec.airfoil.to_airfoil().lower_coordinates()  # The station's airfoil (`geometry.wing_airfoil_at`)
        lower = lower[np.argsort(lower[:, 0])]
        xg, _, zg = wing._compute_frame_of_WingXSec(i)
        c = float(xsec.chord) * MM
        local = [(-5.0, lower[0, 1] * c)] + [(x * c, z * c) for x, z in lower]
        local += [(c + 5, lower[-1, 1] * c), (c + 5, 60.0), (-5.0, 60.0)]
        origin = np.array(xsec.xyz_le, dtype=float) * MM
        pts = [cq.Vector(*(origin + u * np.array(xg) + w * np.array(zg))) for u, w in local]
        wires.append(cq.Wire.makePolygon(pts, close=True))
    cutter = cq.Workplane().add(cq.Solid.makeLoft(wires, ruled=True))
    return cutter.mirror("XZ") if side < 0 else cutter


def wing_mount(params: dict) -> cq.Workplane:
    """
    The wing mount [mm], in LW-PLA: a saddle on the boom whose top takes the lower surface of both wing
    halves at their dihedral, made of two side walls and three ribs (front, at the spar, rear), each rib
    with a collar on the boom;
    for a wing with a spar tube (the cast and hot-wired wings of before 2026-12-27), sockets for the root ends of
    both tubes (`geometry.spar_ends`), whose foam must be relieved around them, as they stand above the wing's
    lower surface; a rubber-band peg at the front and rear, through the ribs below the boom, to hold the wing
    down; and passages over the boom for the two pull lines.

    The constructions of `feather.constructions` (A, A', H, B', B) have no tube: `_saddle`.
    """
    if not has_spar_tube(params):
        return _saddle(params)
    c = params["wing_chords"][0] * MM
    x0, x1 = saddle_x[0] * c, saddle_x[1] * c
    z_boom = geo.boom_z * MM
    r_out = boom_radius(params, x0) + clearance + wall
    z_peg = z_boom - r_out - peg_diameter / 2
    z_bottom = z_peg - peg_diameter / 2
    root, end = geo.spar_ends(params)
    root = [float(v) * MM for v in root]
    end = [float(v) * MM for v in end]
    x_spar = root[0]
    s = saddle_width / 2
    t = saddle_wall

    ribs, collars = None, None
    for xr in (x0, x_spar - t / 2, x1 - t):
        rib = _box(xr, xr + t, -s, s, z_bottom, 30)
        collar = _rod(xr + t / 2 - collar_length / 2, xr + t / 2 + collar_length / 2, 0, z_boom, r_out)
        ribs = rib if ribs is None else ribs.union(rib)
        collars = collar if collars is None else collars.union(collar)
    ### Side walls, from the boom's axis up to the wing, on which the wing rests
    walls = _box(x0, x1, -s, s, z_boom, 30).cut(_box(x0 - 1, x1 + 1, -s + t, s - t, z_boom - 1, 31))
    saddle = collars.union(walls).union(ribs)
    for side in (1, -1):
        saddle = saddle.cut(_wing_lower_cutter(params, side))
    ### A web along the spar rib, from the boom up to the spar's axis, to carry the joiner. The spar runs on
    # the airfoil's mean line, above the wing's lower surface, so the web stands into the foam, as the
    # sockets do.
    saddle = saddle.union(_box(x_spar - t / 2, x_spar + t / 2, -s, s, z_boom, root[2]))

    ### Spar joiner: a tube along each half of the spar, from the plane of symmetry
    r_spar = params["spar_diameters"][0] * MM / 2 + clearance
    sockets, bores = None, None
    for side in (1, -1):
        d = cq.Vector(end[0] - root[0], side * (end[1] - root[1]), end[2] - root[2]).normalized()
        start = cq.Vector(*root) - d * 0.5
        tube = cq.Workplane(cq.Plane(origin=start, xDir=(0, 0, 1) if abs(d.z) < 0.9 else (1, 0, 0), normal=d))
        socket = tube.circle(r_spar + wall).extrude(spar_socket_length + 0.5)
        bore = tube.circle(r_spar).extrude(spar_socket_length + 1)
        sockets = socket if sockets is None else sockets.union(socket)
        bores = bore if bores is None else bores.union(bore)
    saddle = saddle.union(sockets)
    return _finish_wing_mount(params, saddle, bores, x0, x1, z_peg, r_out)


def shell_end(params: dict) -> float:
    """x [mm] where the pod's shell ends on the boom."""
    return float(geo.pod_xsecs(params)[-1].xyz_c[0]) * MM


def saddle_layout(params: dict) -> dict:
    """The saddle's stations [mm]: x_front and x_rear (its frames' middles, the pegs under them), x_spar (at the root),
    slope (dx/dy of the spar line), cap (its width), z_peg, and half (its half width)."""
    from feather.cad import builtup

    c, hs = params["wing_chords"][0] * MM, params["span"] / 2 * MM
    root = builtup.station(params, 0.0)
    x_front = max(saddle_x[0] * c, shell_end(params) + 1.0 + collar_length / 2)
    r_out = boom_radius(params, x_front) + clearance + wall
    slope = float(builtup.station(params, hs).x_spar - root.x_spar) / hs
    return dict(x_front=x_front, x_rear=c + 1.0 + collar_length / 2, cap=root.cap_width,
                x_spar=root.x_spar + slope * builtup._brace(params)["y0"],  # Where the dihedral puts the plane of symmetry
                slope=slope / onp.cos(onp.radians(params["wing_dihedral"])),
                z_peg=geo.boom_z * MM - r_out - peg_hole / 2 - 0.5, half=saddle_width / 2, r_out=r_out)


def slide_range(params: dict) -> tuple:
    """How far [mm] the saddle can slide on the boom, forward and aft of its designed place, before it is glued: forward to
    1 mm behind the shell's end."""
    ahead = saddle_layout(params)["x_front"] - collar_length / 2 - shell_end(params) - 1.0
    return float(min(saddle_slide, max(ahead, 0.0))), saddle_slide


def _saddle(params: dict) -> cq.Workplane:
    """
    The wing mount of a wing without a spar tube [mm], in LW-PLA. It carries the wing where the wing has structure:
    a keel in the plane of symmetry, from the boom up to a seat along the two root ribs, from the front frame to the
    trailing edge; a bulkhead across the boom under both halves' bottom spar caps, swept as they are; and a front frame
    under the D-box (or the glassed nose). On an open-bottomed wing (A, H), low lips beside the root ribs and behind
    the caps locate it. The collars slide on the boom until the airplane is balanced (`slide_range`), then are glued.
    A bamboo peg through a lug under the front collar and one under the rear collar, behind the trailing edge, take the
    rubber band that holds the wing down.
    """
    s = saddle_layout(params)
    z_boom, half, r_out = geo.boom_z * MM, s["half"], s["r_out"]
    x_f, x_r, x_te = s["x_front"], s["x_rear"], params["wing_chords"][0] * MM
    wing = [_wing_lower_cutter(params, side) for side in (1, -1)]  # All above the lower surface, each half's

    def up_to_wing(part, dz=0.0):
        for w in wing:
            part = part.cut(w.translate((0, 0, dz)))
        return part

    def gusset(x0, x1, slope):
        """A wall across, x0 to x1 at the root and swept by `slope`, from the collar out to the half width at the wing."""
        plan = None
        for side in (1, -1):
            wedge = (cq.Workplane("XY", origin=(0, 0, z_boom))
                     .polyline([(x0, 0), (x0 + slope * half, side * half), (x1 + slope * half, side * half), (x1, 0)]).close().extrude(40))
            plan = wedge if plan is None else plan.union(wedge)
        z_out = 3.0 - half * 0.2  # Under its outer end, this far above the boom's axis + r_out
        front = (cq.Workplane("YZ", origin=(min(x0, x1) - 1, 0, 0))
                 .polyline([(-r_out, z_boom), (r_out, z_boom), (half, z_boom + r_out + max(z_out, 0.5)), (half, 40), (-half, 40),
                            (-half, z_boom + r_out + max(z_out, 0.5))]).close().extrude(x1 - x0 + abs(slope) * half + 2))
        return plan.intersect(front)

    ### Along the root ribs: prisms across y of the root section's lower surface
    root = geo.make_wing(params).xsecs[0]
    lower = onp.asarray(root.airfoil.to_airfoil().lower_coordinates(), dtype=float)
    lower = lower[onp.argsort(lower[:, 0])] * float(root.chord) * MM
    t = onp.radians(float(root.twist_deg))
    turned = onp.array(root.xyz_le, dtype=float)[[0, 2]] * MM + onp.stack(
        [lower[:, 0] * onp.cos(t) + lower[:, 1] * onp.sin(t), lower[:, 1] * onp.cos(t) - lower[:, 0] * onp.sin(t)], axis=1)

    def along(x0, x1, y0, y1, dz0, dz1):
        """Between the root's lower surface moved by dz1 and by dz0 (None: the boom's axis), from x0 to x1, y0 to y1."""
        x = onp.unique(onp.r_[x0, x1, turned[(turned[:, 0] > x0) & (turned[:, 0] < x1), 0]])
        z = onp.interp(x, *turned.T)  # On past the trailing edge at its height
        base = [(x1, z_boom), (x0, z_boom)] if dz0 is None else list(zip(x[::-1], z[::-1] + dz0))
        return cq.Workplane("XZ", origin=(0, y1, 0)).polyline([*zip(x, z + dz1), *base]).close().extrude(y1 - y0)

    t_rib = _rib_pair_half_width(params)
    seat_half = t_rib + seat_lip
    saddle = along(x_f, x_r, -keel_wall / 2, keel_wall / 2, None, -seat / 2).union(along(x_f, x_te, -seat_half, seat_half, -seat, 0.0))
    saddle = saddle.union(up_to_wing(gusset(x_f - frame_thickness / 2, x_f + frame_thickness / 2, 0.0)))
    x_c = s["x_spar"]
    saddle = saddle.union(up_to_wing(gusset(x_c - s["cap"] / 2, x_c + s["cap"] / 2, s["slope"])))
    if params["wing_construction"] in ("A", "H"):
        x_l = x_c + s["cap"] / 2 + 0.3  # Behind the caps
        stop = up_to_wing(gusset(x_l - 0.5, x_l + 1.2, s["slope"]), seat_lip)
        room = up_to_wing(gusset(x_l - 1.0, x_l, s["slope"]).union(_box(x_l - 5, x_l + 9, -seat_half, seat_half, z_boom, 41)))
        room = gusset(x_l - 1.0, x_l, s["slope"]).union(_box(x_l - 5, x_l + 9, -seat_half, seat_half, z_boom, 41)).cut(room)
        saddle = saddle.union(stop.cut(room))
        for y0 in (-seat_half, t_rib):
            saddle = saddle.union(along(x_l + 0.5, x_te - 4.5, y0, y0 + seat_lip, -seat / 2, seat_lip))
    z_peg = s["z_peg"]
    for x in (x_f, x_c, x_r):
        saddle = saddle.union(_rod(x - collar_length / 2, x + collar_length / 2, 0, z_boom, r_out))
    for x in (x_f, x_r):  # The pegs' lugs
        lug = _box(x - collar_length / 2, x + collar_length / 2, -3.0, 3.0, z_peg - peg_hole / 2 - 1.2, z_boom)
        saddle = saddle.union(lug).cut(cq.Workplane("XZ", origin=(x, 10, z_peg)).circle(peg_hole / 2).extrude(20))
    for y in (linkage_hole, -linkage_hole):  # The pull lines, over the boom
        saddle = saddle.cut(_rod(x_f - collar_length, x_r + collar_length, y, z_boom + r_out + linkage_hole / 2 + 0.1, linkage_hole / 2))
    return saddle.cut(_boom_bore(params, x_f - collar_length / 2, x_r + collar_length))


def _rib_pair_half_width(params: dict) -> float:
    """Half the width [mm] of the two root ribs side by side with their caps, and 0.1 mm of room."""
    from feather import constructions

    t = constructions.settings_of(params).rib_sheet * MM
    return max(t, t / 2 + hw.rib_cap_width * MM / 2) + 0.1


def has_spar_tube(params: dict) -> bool:
    """Whether the wing's spar is a carbon tube (`geometry.spar_ends`), as on the designs before 2026-12-27, rather
    than the caps and web of `feather.constructions`."""
    from feather import constructions

    return params.get("wing_construction") not in constructions.CONSTRUCTIONS


def _finish_wing_mount(params, saddle, bores, x0, x1, z_peg, r_out):
    """The saddle with its pegs, the passages for the pull lines, the boom's bore and the spar's (`bores`, or None)."""
    z_boom = geo.boom_z * MM
    s, t = saddle_width / 2, saddle_wall
    pegs = None
    for xp in (x0 + t / 2, x1 - t / 2):  # Through the front and rear ribs
        peg = (
            cq.Workplane("XZ", origin=(0, s + peg_overhang, 0))
            .center(xp, z_peg)
            .circle(peg_diameter / 2)
            .extrude(saddle_width + 2 * peg_overhang)
        )
        pegs = peg if pegs is None else pegs.union(peg)
    saddle = saddle.union(pegs)
    ### Passages for the two pull lines, over the boom, from the servos to the V-tail
    z_line = z_boom + r_out + linkage_hole / 2 + 0.1
    lines = _rod(x0 - collar_length, x1 + collar_length, linkage_hole, z_line, linkage_hole / 2)
    lines = lines.union(_rod(x0 - collar_length, x1 + collar_length, -linkage_hole, z_line, linkage_hole / 2))
    saddle = saddle if bores is None else saddle.cut(bores)
    return saddle.cut(lines).cut(_boom_bore(params, x0 - collar_length, x1 + collar_length))


def pod_parts(params: dict) -> dict:
    """The printed parts of the pod: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    return {
        "motor_mount": (motor_mount(params), pla_density),
        "avionics_mount": (avionics_mount(params), hw.lw_pla_density),
        "wing_mount": (wing_mount(params), hw.lw_pla_density),
        **{k: (v, hw.lw_pla_density) for k, v in shell_halves(params).items()},
        "pod_hatch": (pod_hatch(params), hw.lw_pla_density),
    }


def rubber_paths(params: dict) -> dict:
    """
    The rubber bands' closed paths as stretched [mm], {name: (N, 3)}: the wing's, a loop from one end of the front peg
    over the wing to the other end of the rear peg, under it, and back crosswise (its strands cross over the root).
    """
    out = {}
    if not has_spar_tube(params):
        s = saddle_layout(params)
        c, r, y = params["wing_chords"][0] * MM, peg_diameter / 2 + rubber["thickness"], s["half"] + peg_overhang - 2
        g = onp.tan(onp.radians(params["wing_dihedral"]))
        top = float(onp.max(geo.wing_airfoil_at(params, 0.0).upper_coordinates()[:, 1])) * c + y * g + 1
        z = s["z_peg"] - peg_hole / 2 - 1.2 - rubber["thickness"]  # Under the lugs

        def over(sy):  # From the front peg's end at side sy, round each peg, to the rear peg's at the other side
            return [(s["x_front"], sy * y, z), (s["x_front"] - r, sy * y, s["z_peg"]), (-2.0, sy * y, y * g - 1), (0.35 * c, sy * y * 0.3, top), (c + 1.5, -sy * y, y * g + 1),
                    (s["x_rear"] + r, -sy * y, s["z_peg"]), (s["x_rear"], -sy * y, z)]

        out["wing_band"] = onp.array([*over(1), *over(-1)[::-1], over(1)[0]])
    return out


def _tube(start, end, r_out, r_in=0.0) -> cq.Shape:
    """A straight tube [mm] from `start` to `end` (points in mm)."""
    start, end = cq.Vector(*start), cq.Vector(*end)
    d = end - start
    solid = cq.Solid.makeCylinder(r_out, d.Length, start, d.normalized())
    if r_in > 0:
        solid = solid.cut(cq.Solid.makeCylinder(r_in, d.Length, start, d.normalized()))
    return solid


def boom_front(params: dict) -> float:
    """Where the boom starts [mm]: at the motor mount plate's back face (the model's boom starts at x_nose)."""
    return params["x_nose"] * MM + motor_plate


def boom_stock(params: dict) -> str:
    """The tube to buy for the boom, and what is wrong with it, if the one sold does not fit the design."""
    length = params["x_tail"] * MM - boom_front(params)
    sold = hw.boom_length_max * MM
    out = f"Skyshark Zero Air tapered carbon tube, as bought ({sold:.0f} mm)"
    if abs(params["boom_scale"] - 1) >= 5e-3:
        out = f"Tapered carbon tube {params['boom_scale']:.2f} times the Skyshark Zero Air across, NOT ONE WE KNOW ON SALE"
    return out + (f", {length - sold:.0f} mm TOO SHORT" if length > sold + 0.05 else "")


def boom(params: dict) -> cq.Shape:
    """The tapered carbon boom [mm] (`geometry.boom_diameters`), from the motor mount's plate to x_tail."""
    x0, x1 = boom_front(params), params["x_tail"] * MM
    p, d = cq.Vector(x0, 0, geo.boom_z * MM), cq.Vector(1, 0, 0)
    f = (x0 - params["x_nose"] * MM) / (x1 - params["x_nose"] * MM)
    (outer_front, inner_front), (outer_rear, inner_rear) = (geo.boom_diameters(params, a) for a in (f, 1.0))
    outer = cq.Solid.makeCone(outer_front * MM / 2, outer_rear * MM / 2, x1 - x0, p, d)
    inner = cq.Solid.makeCone(inner_front * MM / 2, inner_rear * MM / 2, x1 - x0, p, d)
    return outer.cut(inner)


def bought_shapes(params: dict) -> dict:
    """The motor (its bolts' holes in its base), the propeller's disk, the brick and the battery [mm], where they sit."""
    _, z_motor, x_nose = motor_axis(params)
    r_can = hw.motor_diameter * MM / 2
    motor = _tube((x_nose - motor_can_length, 0, z_motor), (x_nose, 0, z_motor), r_can).fuse(
        _tube((x_nose - hw.motor_length * MM, 0, z_motor), (x_nose, 0, z_motor), motor_shaft_diameter / 2)
    )
    motor = motor.cut(motor_bolts(params).val())
    x_prop = x_nose + geo.propeller_x * MM
    propeller = _tube((x_prop - 0.25, 0, z_motor), (x_prop + 0.25, 0, z_motor), hw.propeller_diameter * MM / 2)
    lay = avionics_layout(params)

    def box(x0, x1, z0, z1, width):
        return cq.Solid.makeBox(x1 - x0, width, z1 - z0, cq.Vector(x0, -width / 2, z0))

    return {
        "motor": motor,
        "propeller_disk": propeller,
        "brick": box(*lay["brick"], hw.brick_size[1] * MM),
        "battery": box(*lay["battery"], float(hw.battery(params)["size"][1]) * MM),
    }


def propeller(params: dict) -> dict:
    """
    The propeller's parts [mm], open (under power), the blades in the plane through the motor's axis and y:
    {name: (shape, mass [kg])}. A folding one (params["folding_propeller"]): two blades, the spinner yoke and the
    hub on the shaft; else the rigid GWS EP-5030, as one part.
    """
    _, z_motor, x_nose = motor_axis(params)
    x_prop = x_nose + geo.propeller_x * MM
    x_bell = x_nose - motor_can_length

    def blade(r0, r1, side):
        c0, c1 = blade_chords
        pts = [(r0, -c0 / 2), (r1, -c1 / 2), (r1, c1 / 2), (r0, c0 / 2)]
        face = cq.Workplane("XY").polyline([(x_prop + v, side * u) for u, v in pts]).close().extrude(blade_thickness)
        return face.translate((0, 0, z_motor - blade_thickness / 2)).val()

    if not params["folding_propeller"]:
        r = hw.propeller_diameter * MM / 2
        hub = _tube((x_prop - 3, 0, z_motor), (x_bell, 0, z_motor), 3.0)
        shape = cq.Compound.makeCompound([hub, blade(2.5, r, 1), blade(2.5, r, -1)])
        return {"propeller": (shape, hw.propeller_mass + hw.propeller_band_mass)}
    r_spinner, r_tip = spinner_diameter / 2, folding_blade_diameter / 2
    x_spinner = x_prop - spinner_length / 2
    blades = [blade(r_spinner - 2.0, r_tip, side) for side in (1, -1)]  # Their roots pinned in the yoke's slots
    yoke = _tube((x_spinner, 0, z_motor), (x_spinner + spinner_length, 0, z_motor), r_spinner, motor_shaft_diameter / 2)
    hub = _tube((x_spinner + spinner_length, 0, z_motor), (x_bell, 0, z_motor), prop_hub_diameter / 2, motor_shaft_diameter / 2 + prop_hub_fit)
    for side in (1, -1):
        y = side * prop_hub_screws / 2
        hub = hub.cut(_tube((x_spinner + spinner_length - 1, y, z_motor), (x_bell + 1, y, z_motor), prop_hub_pilot / 2))
    return {
        "spinner_yoke": (yoke.cut(blades[0]).cut(blades[1]), spinner_mass),
        "propeller_hub": (hub, prop_hub_mass),
        "propeller_blade_1": (blades[0], folding_blade_mass),
        "propeller_blade_2": (blades[1], folding_blade_mass),
    }


def hub_note(params: dict) -> str:
    """The glue of the propeller's hub on the motor's shaft, at the motor's greatest torque: its current at `esc_current_max`."""
    length = propeller(params)["propeller_hub"][0].BoundingBox().xlen
    torque = 60 / (2 * onp.pi * hw.motor_kv) * hw.esc_current_max  # [N m]
    shear = torque / (onp.pi * motor_shaft_diameter * length * 1e-6 * motor_shaft_diameter / 2 * 1e-3)
    return (f"{length:.1f} mm long; at the ESC's {hw.esc_current_max:g} A the motor turns it with {torque * 1e3:.1f} N mm: {shear / 1e6:.1f} MPa in the glue on "
            "the shaft, against some 5 (judged, a glue line in printed PLA)")


def pull_line_paths(params: dict) -> dict:
    """
    The two pull lines' paths [mm] in geometry axes, {side: (N, 3) array}: from the brick's rear face, aft over the
    boom through the passages in the wing mount (a saddle's are in its front frame and its spar bulkhead; from there the lines
    run in the open over its rear collar), through the tail adapter's guide, to the hole in the
    ruddervator's horn (the right line to the right horn). Where they leave the brick is judged: at the passages'
    height, 1.5 mm either side of the plane of symmetry.
    """
    c = params["wing_chords"][0] * MM
    x0, x1 = saddle_x[0] * c, saddle_x[1] * c + collar_length
    if not has_spar_tube(params):
        s = saddle_layout(params)
        x0, x1 = s["x_front"], s["x_spar"] + s["cap"] / 2 + 1.5  # The bulkhead's rear face, with its stop
    z_line = geo.boom_z * MM + boom_radius(params, x0) + clearance + wall + linkage_hole / 2 + 0.1
    bx1 = avionics_layout(params)["brick"][1]
    a = tail.adapter(params)
    x_guide = a["x_front"] - tail.gap / 2
    z_guide = geo.boom_z * MM + a["outer_radius"] + 0.3
    y_guide = tail.guide_hole_diameter / 2 + 0.5
    out = {}
    for side in (1, -1):
        x_h, y_h = tail.horn_station(params)
        hole = tail.panel_matrix(params, side) @ onp.array([x_h + 1.5, y_h, tail.horn_hole_z(params), 1.0])
        out[side] = onp.array([
            (bx1, side * linkage_hole, z_line),
            (x1, side * linkage_hole, z_line),
            (x_guide - 1.0, side * y_guide, z_guide),
            (x_guide + tail.guide_length, side * y_guide, z_guide),
            tuple(hole[:3]),
        ])
    return out


def _bed(shape, rotation=onp.eye(3)) -> onp.ndarray:
    """A 4 x 4 [mm] that turns `shape` by `rotation` and sets it on the bed: its lowest point on z = 0, centered."""
    m = onp.eye(4)
    m[:3, :3] = rotation
    box = _transformed(shape, m).BoundingBox()
    m[:3, 3] = [-(box.xmin + box.xmax) / 2, -(box.ymin + box.ymax) / 2, -box.zmin]
    return m


def _transformed(shape, m: onp.ndarray) -> cq.Shape:
    """`shape` moved by the 4 x 4 `m` [mm]: a rotation and a translation, or with a reflection (det < 0, done as a
    mirror in y = 0 first)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf

    shape = shape.val() if hasattr(shape, "val") else shape
    m = onp.asarray(m, dtype=float)
    if onp.linalg.det(m[:3, :3]) < 0:
        shape, m = shape.mirror("XZ"), m @ onp.diag([1.0, -1.0, 1.0, 1.0])
    t = gp_Trsf()
    t.SetValues(*(float(v) for v in m[:3].ravel()))
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, t, True).Shape())


def _turned_to_fit(shape) -> onp.ndarray:
    """`_bed` of an upright part, turned about z until it fits the printer's bed: a long one lies across its diagonal."""
    from feather.cad import jig

    m = jig.bed_placement(shape.val() if hasattr(shape, "val") else shape)
    return _bed(shape, m[:3, :3])


X_UP = onp.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])  # Turns x into z: a part printed standing on its front face


def parts(params: dict) -> list:
    """
    Every part of the pod and boom, in the airplane's frame (geometry axes, mm), as `feather.cad.parts` types:
    the printed motor mount, avionics mount, wing mount and shell (each with its pose on the printer's bed), the
    boom, the motor and its bolts, the propeller, the brick (with its receiver, ESC and two linear servos), the
    battery and the hatch's pad under it, the pegs and rubber band of the wing, the wires (one length for all of them, with the
    mass `hardware.pod_mass` allows them), and the two pull lines.
    """
    printed = pod_parts(params)
    poses = {  # How each prints (judged): the motor mount and the shell standing on their front faces, the others
        # upright, as drawn
        "motor_mount": X_UP, "pod_shell_bottom": X_UP, "pod_shell_top": X_UP, "avionics_mount": onp.eye(3), "wing_mount": onp.eye(3), "pod_hatch": X_UP,
    }
    out = [
        SolidPart(name=k, group="printed", material="PLA" if density == pla_density else "LW-PLA", density=density,
                  shape=shape, mirrored_twin=False, frame="airplane", printed=True,
                  print_placement=_turned_to_fit(shape) if k == "wing_mount" and not has_spar_tube(params) else _bed(shape, poses[k]), label=k.replace("_", " "))
        for k, (shape, density) in printed.items()
    ]
    bought = bought_shapes(params)
    cell = hw.battery(params)
    L = (params["x_tail"] * MM - boom_front(params))
    out += [
        SolidPart(name="boom", group="boom", material="carbon", density=hw.boom_density, shape=boom(params),
                  mirrored_twin=False, frame="airplane",
                  label=f"{boom_stock(params)}, cut to {L:.1f} mm"),
        SolidPart(name="motor", group="bought", material="motor", density=0, shape=bought["motor"],
                  mirrored_twin=False, frame="airplane", mass_override=hw.motor_mass, label="Happymodel EX1103 6000 kV"),
        SolidPart(name="motor_bolts", group="bought", material="steel", density=0, shape=motor_bolts(params),
                  quantity=1, mirrored_twin=False, frame="airplane", mass_override=hw.motor_bolts_mass,
                  label=f"4 x M2 x {motor_bolt_length:g} countersunk"),
        SolidPart(name="brick", group="bought", material="electronics", density=0, shape=bought["brick"],
                  mirrored_twin=False, frame="airplane", mass_override=hw.brick_mass,
                  label="Crossover-RX MXL-RX62E: receiver, 5 A ESC, two linear servos"),
        SolidPart(name="battery", group="bought", material="LiPo", density=0, shape=bought["battery"],
                  mirrored_twin=False, frame="airplane", mass_override=float(cell["mass"]),
                  label=f"1S LiPo {float(cell['capacity']) / 3.6:.0f} mAh, "
                        + " x ".join(f"{float(v) * MM:.1f}" for v in cell["size"]) + " mm"),
    ]
    blade = "HyperFlight HF55X33, 5.5 x 3.3 in, of a pair"
    labels = dict(propeller="GWS EP-5030", spinner_yoke="HyperFlight SG-SPINNER, 25.5 mm, folding", propeller_blade_1=blade, propeller_blade_2=blade,
                  propeller_hub="solid PLA, with the spinner's two M2 screws")
    for k, (shape, mass) in propeller(params).items():
        printed_ = k == "propeller_hub"
        out.append(SolidPart(name=k, group="propeller", material="PLA" if printed_ else "bought", density=pla_density if printed_ else 0, shape=shape,
                             mirrored_twin=False, frame="airplane", mass_override=mass, printed=printed_,
                             print_placement=_bed(shape, X_UP) if printed_ else None, label=labels[k]))
    out += [
        StockPart(name=f"pull_line_{'right' if side > 0 else 'left'}", group="linkage", material="Spectra",
                  stock=f"Spectra braid {pull_line_diameter:g} mm", section=(pull_line_diameter,),
                  density=pull_line_density, path=path, mirrored_twin=False, frame="airplane",
                  label="to the " + ("right" if side > 0 else "left") + " ruddervator's horn")
        for side, path in pull_line_paths(params).items()
    ]
    if has_spar_tube(params):
        return out
    s = saddle_layout(params)
    reach = s["half"] + peg_overhang
    out += [
        StockPart(name=f"wing_peg_{name}", group="fastening", material="bamboo", stock="bamboo skewer 3 mm", section=(peg_diameter,),
                  density=bamboo_density, path=onp.array([(s[f"x_{name}"], -reach, s["z_peg"]), (s[f"x_{name}"], reach, s["z_peg"])]),
                  mirrored_twin=False, frame="airplane", label=f"{name} peg of the wing's rubber band")
        for name in ("front", "rear")
    ]
    for name, path in rubber_paths(params).items():
        around = float(onp.sum(onp.linalg.norm(onp.diff(path, axis=0), axis=1))) / rubber["stretch"]
        thin = rubber["stretch"] ** -0.5  # As stretched
        out.append(StockPart(
            name=name, group="fastening", material="rubber", stock=f"contest rubber 1/16 in, tied in a loop {around:.0f} mm round, slack",
            section=(rubber["width"] * thin, rubber["thickness"] * thin), density=rubber["density"], path=path,
            up=onp.tile([0.0, 0.0, 1.0], (len(path), 1)), mirrored_twin=False, frame="airplane",
            label=f"drawn as stretched {rubber['stretch']:g} times"))
    pad = battery_pad(params)
    out.append(StockPart(
        name="battery_pad", group="fastening", material="soft foam", stock=f"PE foam, cut {pad['thickness']:.0f} mm, pressed to",
        section=(pad_width, pad["z1"] - pad["z0"]), density=pad_foam["density"] * pad_foam["squeeze"],
        path=onp.array([(x, 0.0, (pad["z0"] + pad["z1"]) / 2) for x in (pad["x0"], pad["x1"])]), up=onp.tile([0.0, 0.0, 1.0], (2, 1)),
        mirrored_twin=False, frame="airplane", label="holds the cell up against its roof"))
    ### The wires: the battery's lead and plug and the motor's three leads, drawn as one straight length ahead of the brick
    x_nose = params["x_nose"] * MM
    x_b, z_b = avionics_layout(params)["brick"][0], avionics_layout(params)["brick"][2] + 3.0
    path = onp.array([(x_nose + motor_plate + 1.0, 5.0, z_b), (x_b - wall - 0.5, 5.0, z_b)])
    length, d = float(path[1, 0] - path[0, 0]), 1.5
    out.append(StockPart(name="wires", group="wiring", material="wire", stock="wires and connectors: the cell's lead and UMX plug, the motor's 3 leads",
                         section=(d,), density=pod_wires_mass / (onp.pi * d**2 / 4 * length * 1e-9), path=path, mirrored_twin=False,
                         frame="airplane", label="drawn as one length; the mass is the model's allowance"))
    return out


def main(path: str = "designs/design_2023.json", out_dir: Path = Path("build/cad/parts")):
    from feather import design

    params = design.load_params(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, (part, density) in pod_parts(params).items():
        cq.exporters.export(part, str(out_dir / f"{name}.stl"))
        m = printed_mass(part, density)
        total += m
        print(f"{name:16s} {part.val().Volume() / 1e3:6.2f} cm^3 at {density / 1e3:.2f} g/cm^3: {m * 1e3:5.2f} g")
    print(f"{'total':16s} {total * 1e3:5.2f} g  (model: hardware.pod_mass = {hw.pod_mass * 1e3:.2f} g)")


if __name__ == "__main__":
    main(*sys.argv[1:2])
