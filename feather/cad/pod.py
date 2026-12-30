"""
CAD of Feather's pod and boom: the motor's plate, the printed motor mount, avionics mount, wing mount and shell on the front of the
boom; the boom; the bought motor, its bolts, the propeller, the brick and the battery; and the pull lines to the
ruddervators. `parts(params)` returns them all as `feather.cad.parts` types, in the airplane's frame;
`folded_blades(params)` the propeller's blades as they lie in the glide.

The shell is the model's (`geometry.pod_xsecs`, whose sections hold what the pod carries), `hardware.pod_shell_thickness`
thick, a smooth loft; everything else of the pod lies inside it.

What carries what. The motor's thrust, and the ground's push in a nose-in, go through its plate into the mount's ring, webs and socket
and on into the boom, whose axis is the motor's. The cell pushes forward on its stop, the slot's end wall and that same mount; two rubber
bands hold it up. The shell and the hatch carry air loads only, and the belly's landing on a ply of glass.

Units: shapes are in mm, in geometry axes (see `feather.geometry`: x aft, y right, z up, origin at the wing
root leading edge); parameters are in meters and degrees. The parts sit where the mass model puts what they
carry: the motor at `geometry.motor_x`, the brick (receiver, ESC and servos) on top of the boom at
`geometry.brick_x` and the battery below it at `geometry.battery_x`, all relative to `x_nose`, and the wing
on a saddle with the boom axis `geometry.boom_z` below the root chord line.

Dimensions measured on the 2023 STLs (CAD/STLs in the git history before 2026-12-27, in mm):
    Motor Mount: a 0.8 mm plate with 4 holes of 2.2 mm on a 6.3 mm square (a 9.0 mm circle) and a 3.5 mm
        center hole for the shaft's circlip; a 7.2 mm boom bore. The motor's axis was 8.95 mm above the boom's there.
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
petg_density = 1.27e3  # Solid PETG, beside the motor: it softens near 80 C, PLA near 60 [kg/m^3] (Prusament PETG data sheet)

wall = hw.pod_slot_wall * MM  # Of sleeves, sockets and trays [mm]: the model's (`geometry.pod_xsecs` holds them)
clearance = geo.pod_fit_clearance * MM  # Radial, of bores over the boom and the spar [mm]
shell_wall = hw.pod_shell_thickness * MM  # Of the pod's printed shell [mm]

### Motor mount [mm]
motor_bolt_square = 6.3  # Side of the square of the 4 bolt holes (9.0 mm circle), measured
motor_bolt_hole = 2.2  # Measured
motor_shaft_hole = 3.5  # Measured: for the shaft's end and its circlip
# The bolts: M2 pan heads (ISO 7045: head 4.0 mm across, 1.6 mm high) on the plate's back. The 2.2 mm holes take M2 (judged).
motor_bolt_head = (4.0, 1.6)  # Across, and high
motor_bolt_length = 4.0  # Under the head: 2.5 mm into the motor's base; a longer one can touch the windings (judged: measure the holes)
motor_plate = hw.motor_plate_thickness * MM  # (judged there)
motor_head_room = 2.0  # Between the plate and the boom's front end, for the bolts' heads and the shaft's end
plate_fit = 0.15  # Between the plate's rim and the shell (judged)
plate_screw_y = 9.0  # Of the plate's two nylon M2 x 6 screws, from ahead, beside the motor (judged): the motor comes off with its plate
plate_screw = dict(head=(3.8, 1.5), length=6.0, density=1150.0)  # Nylon 6/6
plate_boss = 1.9  # Radius of the mount's bosses for them
plate_window = (7.3, 10.0)  # Inner and outer radius of the plate's windows, for the cooling air and the leads (judged)
mount_ring = (1.0, 1.5)  # Of the mount's ring inside the shell's front: its width and length (judged)
mount_web = 0.8  # Thickness of its four webs

### Avionics mount [mm]
tray = geo.pod_tray * MM  # Floor under the brick, and roof over the battery
lip = geo.pod_lip * MM  # Height of the rims that locate the brick
battery_slide = geo.battery_slide * MM  # Either way, to set the CG
sleeve_collar = 7.0  # Length of its four collars on the boom, at the ends of the slot and of the tray (judged)
battery_window = 3.0  # Lips left either side of the window in the bottom of the battery slot
band_hook = (4.0, 1.6)  # Of the hooks on the slot's walls for the cell's bands: along x, and out from the wall (judged)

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
brick_tape = geo.pod_brick_tape * MM
# The cell hangs in two loops of contest rubber, each from a hook on one of the slot's walls, under the cell, to the other's
cell_band = dict(width=1.6, thickness=1.1, density=930.0, stretch=1.6)  # As the wing's (judged stretch: some 1 N in each strand)
hatch_reach = 3.0  # Of the hatch beyond the slot's walls, for a finger at the bands' hooks (judged)
hatch_gap = 0.2  # Round the hatch in its opening (judged)
belly_ply = dict(glass=0.025, resin=0.025)  # On the hatch, which lands: one ply of 25 g/m^2 glass and as much epoxy [kg/m^2] (judged)
shell_lip = 1.5  # Of the bottom half's lip above the parting, inside the top half, and of its foot below (judged)
shell_lip_gap = 0.1  # Between the lip and the top half (judged)
antenna = dict(diameter=0.5, length=31.0, hole=1.4)  # The receiver's, its bare quarter wave at 2.4 GHz, and its hole (judged: Buzzard gives none)

### Bought parts [mm]: sizes from `feather.hardware` where it has them; the rest judged, to draw them
motor_can_length = 11.0  # Of the EX1103's can; the shaft makes up the rest of `hardware.motor_length` (judged)
motor_shaft_diameter = 1.5  # The EX1103's bare shaft (Happymodel's data)
# The folding propeller [hardware: HF]: HyperFlight's 5.5 x 3.3 in blades (HF55X33, 1.8 g a pair, 1.5 mm pins, 4.1 mm roots) in
# the Sugar Glider's printed 25.5 mm spinner (SG-SPINNER, 2.4 g, 26 mm across its pins), a hollow cone round the motor, on a hub that
# grips the shaft (0.5 g with its screws). Sizes not in the shop's tables are read off its photographs (read 2026-12-30): good to some 10%.
folding_blade_diameter = 5.5 * 25.4
folding_blade_pitch = 3.3 * 25.4
folding_blade_mass = 1.8e-3 / 2  # Each [kg]
spinner_diameter = geo.spinner_diameter * MM
spinner_mass = 2.4e-3  # [kg]
spinner_wall = 1.0  # (judged)
spinner_holes = dict(number=6, diameter=3.4, radius=5.6)  # In its nose, where the cooling air enters (photographs)
spinner_lug = dict(radius=2.7, thickness=1.5, play=0.1)  # The two cheeks either side of each blade's root (photographs)
prop_hub_mass = hw.folding_propeller_mass - 2 * folding_blade_mass - spinner_mass  # [kg]: 0.5 g
# The hub is printed, as none is sold: it is glued on the motor's shaft between its bell and the spinner's web, which two M2 screws
# hold to it (HyperFlight's page: "Mounts using two M2 bolts onto the front of the motor").
prop_hub_diameter = 9.0  # (judged: 1.2 mm of wall round the screws)
prop_hub_length = 2.8  # (judged: what the spinner's depth leaves ahead of the bell)
prop_hub_screws = 5.0  # Between its two screws' axes (judged: the usual two-hole mount of 1.5 mm shaft motors; check on the spinner)
prop_hub_pilot = 1.6  # Of their holes, for M2 to cut its thread (judged)
prop_hub_fit = 0.05  # Of glue round the shaft (judged; drill it out by hand)
blade_hinge = 13.0  # Of each blade's pin from the axis: 26 mm across the pins [HF]
blade_pin = 1.5  # Its diameter [HF]
blade_pin_x = 3.2  # Of the pins ahead of the spinner's rim (photographs)
blade_root = (4.1, 2.2)  # Width of its root along the pin [HF], and the root's radius round it (photographs)
# Each blade at radii [mm]: its leading and trailing edges from the line through the pin, along its chord, and its thickness. The outline
# is the photograph's: a narrow shank, the widest chord at a third of the radius, a straight trailing edge and a tip that rounds back to it
blade_sections = np.array([
    (15.6, 1.9, -1.9, 3.4), (17.5, 2.5, -3.9, 2.9), (20.0, 3.8, -7.0, 2.3), (22.5, 4.6, -8.1, 1.9), (25.5, 4.9, -8.4, 1.7), (31.0, 4.6, -8.1, 1.5),
    (40.0, 3.0, -7.9, 1.25), (49.0, 1.6, -8.1, 1.05), (57.0, 0.3, -8.3, 0.9), (63.0, -1.6, -8.7, 0.75), (67.0, -4.2, -9.1, 0.6), (69.3, -7.0, -9.4, 0.45)])
blade_camber = 0.05  # Of its chord, hollow aft (judged)
blade_fold_clearance = 0.3  # Of the folded blades from the shell, at the least, where they are drawn (judged: in flight they touch it)
blade_elastic = dict(diameter=0.6, density=1100.0)  # Of the thread that pulls the blades back (`blade_elastic_paths`)
# The pull lines: Spectra braid, one per ruddervator, pulled by the brick's linear servos against the torsion spring
# (docs/history/feather-2023.png). The brick carries its servos: no separate servo parts.
pull_line_diameter = 0.2  # 20 lb Spectra braid (judged)
pull_line_density = 970.0  # UHMWPE [kg/m^3]
# The model's wires and connectors, inside `hardware.pod_mass` with the mounts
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
    """The motor's axis: its (y, z) [mm], and x [mm] of its plate's front face (x_nose)."""
    return 0.0, geo.motor_z * MM, params["x_nose"] * MM


def shell_curves(params: dict, x) -> tuple:
    """The shell's outer surface at x [mm] (`geometry.pod_xsecs`, between its sections by monotone cubics): the z of its middle, its
    half width and half height [mm] and its exponent."""
    from scipy.interpolate import PchipInterpolator

    at = onp.array([[float(v) for v in (q.xyz_c[0] * MM, q.xyz_c[2] * MM, q.width * MM / 2, q.height * MM / 2, q.shape)] for q in geo.pod_xsecs(params)])
    return tuple(PchipInterpolator(at[:, 0], at[:, 1:])(onp.clip(x, at[0, 0], at[-1, 0])).T)


def shell_section(params: dict, x: float, inset: float = 0.0, n: int = 48) -> list:
    """The points [mm] of the pod shell's cross-section at x [mm], evenly round it, `inset` [mm] inside its outer surface: inset 0 is
    that surface, `shell_wall` its inner one."""
    z, a, b, e = shell_curves(params, x)
    t = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
    r = (onp.abs(onp.cos(t) / (a - inset)) ** e + onp.abs(onp.sin(t) / (b - inset)) ** e) ** (-1 / e)
    return [cq.Vector(float(x), float(v), float(w)) for v, w in zip(r * onp.cos(t), z + r * onp.sin(t))]


def _loft(sections: list) -> cq.Solid:
    """A smooth loft through closed, periodic splines through each list of points."""
    wires = [cq.Wire.assembleEdges([cq.Edge.makeSpline(points, periodic=True)]) for points in sections]
    return cq.Solid.makeLoft(wires, ruled=False)


def shell_loft(params: dict, inset: float = 0.0, x0: float = None, x1: float = None) -> cq.Workplane:
    """Everything `inset` [mm] inside the shell's outer surface, all along it or from x0 to x1 [mm]."""
    xs = onp.array([float(q.xyz_c[0]) * MM for q in geo.pod_xsecs(params)])
    x0, x1 = xs[0] if x0 is None else x0, xs[-1] if x1 is None else x1
    return cq.Workplane().add(_loft([shell_section(params, x, inset) for x in onp.r_[x0, xs[(xs > x0 + 0.5) & (xs < x1 - 0.5)], x1]]))


def shell_wall_between(params: dict, outer: float, inner: float, x0: float = None, x1: float = None) -> cq.Workplane:
    """The wall [mm] from `outer` to `inner` inside the shell's outer surface, open at both ends: the two lofts' sides, closed by flat rings."""
    lofts = [shell_loft(params, inset, x0, x1).val() for inset in (outer, inner)]
    sides = [[f for f in loft.Faces() if f.geomType() != "PLANE"] for loft in lofts]
    ends = [sorted((f for f in loft.Faces() if f.geomType() == "PLANE"), key=lambda f: f.Center().x) for loft in lofts]
    rings = [cq.Face.makeFromWires(big.outerWire(), [small.outerWire()]) for big, small in zip(*ends)]
    solid = cq.Solid.makeSolid(cq.Shell.makeShell([*sides[0], *sides[1], *rings]))
    return cq.Workplane().add(solid.fix())


def shell_inside(params: dict) -> cq.Solid:
    """Everything inside the pod's shell [mm]: what the shell holds must lie in it."""
    return shell_loft(params, shell_wall).val()


def pod_shell(params: dict) -> cq.Workplane:
    """
    The pod's shell [mm], in LW-PLA, `hardware.pod_shell_thickness` thick: the model's outer surface (`geometry.pod_xsecs`) less the
    same, one wall inside it. Open in front, where the motor's plate and the mount's ring fill it, `geometry.spinner_gap` behind the
    spinner's rim and just inside it; behind, it ends on the boom with its whole wall. The pull lines leave it, and the cooling air,
    through a notch along the top of its tail (`exit_notch`); the antenna through a hole at the parting. It prints in two halves
    (`shell_halves`).
    """
    shell = shell_wall_between(params, 0.0, shell_wall)
    return shell.cut(exit_notch(params)).cut(_antenna_hole(params)).cut(_hatch_box(params))


def exit_notch(params: dict) -> cq.Workplane:
    """The notch [mm] in the top of the shell's tail: from where the lines come through it to its end, and down to the parting, so that
    the top half lifts off with the lines tied."""
    _, y, z = pull_line_paths(params)[1][0]
    y, z = y + linkage_hole / 2, z + linkage_hole / 2
    xs = onp.linspace(params["x_nose"] * MM, shell_end(params), 400)
    zc, _, b, _ = shell_curves(params, xs)
    x0 = float(xs[onp.nonzero(zc + b - shell_wall > z)[0][-1]])
    return _box(x0, shell_end(params) + 1, -y, y, geo.boom_z * MM, z + 1)


def parting_z(params: dict) -> float:
    """
    z [mm] of the level plane through the boom's axis along which the shell's halves part. The sections are widest within 2.5 mm of it, and
    their sides so upright there that they are no wider than 0.01 mm more: each half goes on and comes off straight up or down, past
    everything the shell holds.
    """
    return geo.boom_z * MM


def _below_parting(params: dict, raised: float = 0.0) -> cq.Workplane:
    """Everything below the parting, `raised` [mm] above it."""
    return _box(params["x_nose"] * MM - 5, shell_end(params) + 5, -100, 100, -200, parting_z(params) + raised)


def lip_range(params: dict) -> tuple:
    """x0 and x1 [mm] of the lip between the shell's halves: along the brick and the cell."""
    x0, x1, _, _, _ = battery_slot(params)
    return x0 + 0.5, x1 - 0.5


def shell_halves(params: dict) -> dict:
    """
    The shell's two halves as printed [mm], {"pod_shell_bottom", "pod_shell_top"}, parted along `parting_z`. The bottom
    one goes on from below, with the battery's hatch in it. The top one comes off, for the brick, the motor's leads
    and the lines at the servos: it sits over a lip that stands `shell_lip` above the parting inside it, along the box
    (`lip_range`; `shell_lip_gap` of room). Tape round the pod holds both: neither is glued.
    """
    whole, below = pod_shell(params), _below_parting(params)
    x0, x1 = lip_range(params)

    band = _below_parting(params, shell_lip).cut(_below_parting(params, -shell_lip))
    lip_ = shell_wall_between(params, shell_wall + shell_lip_gap, 2 * shell_wall + shell_lip_gap, x0, x1).intersect(band)
    foot = shell_wall_between(params, shell_wall - 0.15, shell_wall + shell_lip_gap + 0.1, x0, x1).intersect(band).intersect(below)  # Joins it to the wall
    return {"pod_shell_bottom": whole.intersect(below).union(lip_.union(foot).cut(_antenna_hole(params))), "pod_shell_top": whole.cut(below)}


def _hatch_box(params: dict, gap: float = 0.0) -> cq.Workplane:
    """The battery bay's opening [mm]: below the slot, along the cell and its travel, and `hatch_reach` wider than the slot's walls;
    `gap` smaller all round."""
    x0, x1, y1, z0, z1 = battery_slot(params)
    y1 = y1 + wall + hatch_reach
    return _box(x0 + gap, x1 - gap, -y1 + gap, y1 - gap, z0 - 50, z0 + 3.0)


def pod_hatch(params: dict) -> cq.Workplane:
    """The hatch [mm]: the piece of the shell that closes the battery bay's opening, taped on. It carries nothing but the ground."""
    return shell_wall_between(params, 0.0, shell_wall).intersect(_hatch_box(params, hatch_gap))


def belly_glass(params: dict) -> cq.Workplane:
    """The ply of glass on the hatch's outside [mm], 0.04 mm thick, on which the airplane lands."""
    return shell_wall_between(params, -0.04, 0.0).intersect(_hatch_box(params, hatch_gap))


def motor_plate_part(params: dict) -> cq.Workplane:
    """
    The motor's plate [mm], in PETG: a disc in the shell's front, its front face at x_nose, for the EX1103's four bolts from behind; two
    nylon screws from ahead, beside the motor, hold it to the mount, so that the motor comes off with it. Windows round the motor let the
    cooling air and the leads through.
    """
    _, z, x = motor_axis(params)
    r = geo.pod_front_radius * MM - shell_wall - plate_fit
    plate = _rod(x, x + motor_plate, 0, z, r)
    windows = _rod(x - 1, x + motor_plate + 1, 0, z, plate_window[1]).cut(_rod(x - 2, x + motor_plate + 2, 0, z, plate_window[0]))
    for y0, z0 in ((plate_boss + 1.0, 1.0), (1.0, plate_boss + 1.0)):  # Spokes across: wide to the screws, and up and down
        y1, z1 = (30, z0) if z0 < y0 else (y0, 30)
        windows = windows.cut(_box(x - 3, x + 9, -y1, y1, z - (plate_boss + 1.0 if z1 < 30 else z1), z + (plate_boss + 1.0 if z1 < 30 else z1)))
    plate = plate.cut(windows).cut(_rod(x - 1, x + motor_plate + 1, 0, z, motor_shaft_hole / 2))
    for y, zb in motor_bolt_axes(params):
        plate = plate.cut(_rod(x - 1, x + motor_plate + 1, y, zb, motor_bolt_hole / 2))
    for side in (1, -1):
        plate = plate.cut(_rod(x - 1, x + motor_plate + 1, side * plate_screw_y, z, motor_bolt_hole / 2))
    return plate


def motor_mount(params: dict) -> cq.Workplane:
    """
    The motor mount [mm], in PETG, behind the motor's plate: a ring inside the shell's front, on which the plate and the shell's halves
    sit, two bosses for the plate's screws, and four webs from them back to a socket on the boom's front end. The boom goes in it with a
    wrap of thread and one drop of CA, so that a twist breaks it out again.
    """
    _, z, x_nose = motor_axis(params)
    x0, x1 = x_nose + motor_plate, x_nose + geo.battery_slot_front * MM - wall
    r_bore = boom_radius(params, x_nose) + clearance
    r_socket, r_out = r_bore + wall, geo.pod_front_radius * MM - shell_wall
    mount = _rod(x0, x0 + mount_ring[1], 0, z, r_out + 1).cut(_rod(x0 - 1, x0 + 5, 0, z, r_out - mount_ring[0]))
    mount = mount.union(_rod(boom_front(params), x1, 0, z, r_socket))
    web = [(x0, 0), (x0, r_out + 1), (x0 + mount_ring[1], r_out + 1), (x1, r_socket - 0.1), (x1, 0)]
    for turn in range(4):
        w = cq.Workplane("XY", origin=(0, 0, -mount_web / 2)).polyline(web).close().extrude(mount_web)
        mount = mount.union(w.rotate((0, 0, 0), (1, 0, 0), 90 * turn).translate((0, 0, z)))
    for side in (1, -1):
        mount = mount.union(_rod(x0, x0 + plate_screw["length"], side * plate_screw_y, z, plate_boss))
    mount = mount.intersect(cq.Workplane().add(shell_inside(params)))
    for side in (1, -1):
        mount = mount.cut(_rod(x0 - 1, x0 + plate_screw["length"], side * plate_screw_y, z, 0.8))  # M2 cuts its thread
    mount = mount.cut(_rod(x0 - 1, boom_front(params), 0, z, motor_shaft_hole / 2 + 0.2))
    return mount.cut(_rod(boom_front(params), x1 + 1, 0, z, r_bore))


def motor_bolt_axes(params: dict) -> list:
    """The (y, z) [mm] of the motor's four bolts, on a square of `motor_bolt_square` about the motor's axis."""
    _, z_motor, _ = motor_axis(params)
    h = motor_bolt_square / 2
    return [(sy * h, z_motor + sz * h) for sy in (1, -1) for sz in (1, -1)]


def motor_bolts(params: dict) -> cq.Workplane:
    """The motor's four M2 pan-head bolts [mm] (`motor_bolt_head`), from behind its plate into its base."""
    _, _, x_nose = motor_axis(params)
    d, k = motor_bolt_head
    x_back, out = x_nose + motor_plate, None
    for y, z in motor_bolt_axes(params):
        bolt = _rod(x_back, x_back + k, y, z, d / 2).union(_rod(x_back - motor_bolt_length, x_back + 0.01, y, z, 1.0))
        out = bolt if out is None else out.union(bolt)
    return out


def plate_screws(params: dict) -> cq.Workplane:
    """The two nylon M2 screws [mm] that hold the motor's plate to its mount, from ahead."""
    _, z, x = motor_axis(params)
    (d, k), out = plate_screw["head"], None
    for side in (1, -1):
        screw = _rod(x - k, x, side * plate_screw_y, z, d / 2).union(_rod(x - 0.01, x + plate_screw["length"], side * plate_screw_y, z, 0.8))
        out = screw if out is None else out.union(screw)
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


def cell_band_stations(params: dict) -> list:
    """The x [mm] of the two rubber bands under the cell: on it wherever it stands in its travel."""
    x0, x1, z0, z1 = avionics_layout(params)["battery"]
    half = band_hook[0] / 2 + 1.6  # Of a band's two strands and what is between them
    apart = max((x1 - x0) / 2 - battery_slide - half, half)
    return [(x0 + x1) / 2 - apart, (x0 + x1) / 2 + apart]


def cell_band_paths(params: dict) -> dict:
    """The paths [mm] of the two loops of rubber that hold the cell up, as stretched: round one hook, under the cell, round the other."""
    _, _, yi, _, zi1 = battery_slot(params)
    z_cell = avionics_layout(params)["battery"][2]
    thin = cell_band["stretch"] ** -0.5
    half, out = cell_band["thickness"] * thin / 2, {}
    y, z, z_hook = yi + wall + half + 0.05, z_cell - half - 0.02, zi1 + tray + 0.5 + half + 0.05
    for name, x in zip(("front", "rear"), cell_band_stations(params)):
        dx = band_hook[0] / 2 + cell_band["width"] * thin / 2 + 0.05  # Its two strands, either side of the hooks
        side = [(-y, z_hook), (-y, z + 0.9), (0.9 - y, z), (y - 0.9, z), (y, z + 0.9), (y, z_hook)]  # Round the walls' lower edges
        out[f"cell_band_{name}"] = onp.array([(x - dx, *q) for q in side] + [(x + dx, *q) for q in side[::-1]] + [(x - dx, *side[0])])
    return out


def battery_stop(params: dict) -> onp.ndarray:
    """The path [mm] of the balsa block between the slot's front wall and the cell, which carries the cell in a nose-in: cut to the length
    that balances the airplane, here to the middle of the cell's travel."""
    x0, _, _, _, _ = battery_slot(params)
    x1, _, z0, z1 = avionics_layout(params)["battery"]
    return onp.array([(x0, 0.0, (z0 + z1) / 2), (x1, 0.0, (z0 + z1) / 2)])


def antenna_path(params: dict) -> onp.ndarray:
    """The antenna's path [mm]: from behind the brick out through the shell's left side at the parting, and aft at 45 deg, away from the
    carbon boom."""
    _, x, z0, _ = avionics_layout(params)["brick"]
    x_out, z = x + 8.0, parting_z(params) + antenna["hole"] / 2
    a = float(shell_curves(params, x_out)[1])
    d = antenna["length"] / 2**0.5
    return onp.array([(x + 0.5, -8.0, z), (x_out, -a + 0.5, z), (x_out + d, -a + 0.5 - d, z)])


def _antenna_hole(params: dict) -> cq.Workplane:
    """The antenna's notch in the top half's lower edge [mm]."""
    x, y, z = antenna_path(params)[1]
    h = antenna["hole"]
    return _box(x - h, x + h, y - 1.5, y + 2.0, z - h / 2, z + h / 2)


def avionics_mount(params: dict) -> cq.Workplane:
    """
    The avionics mount [mm], in LW-PLA: four collars on the boom carrying a tray for the brick on top and, below, a slot,
    open at the bottom, in which the battery slides `battery_slide` either way to trim the CG. The cell goes in from
    below, through the shell's hatch (`pod_hatch`). Two rubber bands hold it up, from hooks on the slot's walls through notches in them
    (`cell_band_paths`); a block ahead of it (`battery_stop`) stands against the slot's front wall, and that against the motor's mount.
    (On the wings with a spar tube, of before 2026-12-27, the slot has a floor.)
    """
    lay = avionics_layout(params)
    bx0, bx1, bz0, _ = lay["brick"]
    bz0 -= brick_tape
    px0, px1, yi, zi0, zi1 = battery_slot(params)
    W = hw.brick_size[1] * MM
    z_boom = geo.boom_z * MM
    x0, x1 = min(bx0, px0 - wall), max(bx1, px1)
    r_bore = boom_radius(params, x0) + clearance

    sleeve = None
    for x in (x0, bx0 - wall, bx1 + wall - sleeve_collar, x1 - sleeve_collar):
        collar = _rod(x, x + sleeve_collar, 0, z_boom, r_bore + wall)
        sleeve = collar if sleeve is None else sleeve.union(collar)
    brick_tray = _box(bx0 - wall, bx1 + wall, -W / 2 - wall, W / 2 + wall, bz0 - tray - 0.5, bz0)
    brick_tray = brick_tray.union(  # Rims along both sides and across the front
        _box(bx0 - wall, bx1 + wall, -W / 2 - wall, W / 2 + wall, bz0 - 0.01, bz0 + lip).cut(
            _box(bx0, bx1 + 2 * wall, -W / 2, W / 2, bz0 - 1, bz0 + lip + 1)
        )
    )
    slot = _box(px0 - wall, px1, -yi - wall, yi + wall, zi0 - wall, zi1 + tray + 0.5)
    slot = slot.cut(_box(px0, px1 + 1, -yi, yi, zi0, zi1))
    if has_spar_tube(params):
        slot = slot.cut(_box(px0 + 4, px1 - 4, -yi + battery_window, yi - battery_window, zi0 - wall - 1, zi0 + 0.1))
    else:
        slot = slot.cut(_box(px0, px1 + 1, -yi, yi, zi0 - wall - 1, zi0 + 0.1))
        along, out = band_hook
        for x in cell_band_stations(params):
            hooks = _box(x - along / 2, x + along / 2, -yi - wall - out, yi + wall + out, zi1 - 1.0, zi1 + tray + 0.5)
            slot = slot.union(hooks.cut(_box(x - along, x + along, -yi, yi, zi1 - 5, zi1)))
            slot = slot.cut(_box(x - along / 2 - 1.5, x + along / 2 + 1.5, -yi - wall - 1, yi + wall + 1, zi0 - wall - 1, zi0 + 2 * clearance + 0.6))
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
        "motor_plate": (motor_plate_part(params), petg_density),
        "motor_mount": (motor_mount(params), petg_density),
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
    """Where the boom starts [mm]: behind the motor's plate and its bolts' heads (the model's boom starts at x_nose)."""
    return params["x_nose"] * MM + motor_plate + motor_head_room


def boom_stock(params: dict) -> str:
    """The tube to buy for the boom, and what is wrong with it, if the one sold does not fit the design."""
    length = params["x_tail"] * MM - boom_front(params)
    sold = hw.boom_length_max * MM
    out = f"Skyshark Zero Air tapered carbon tube, as bought ({sold:.0f} mm)"
    if abs(params["boom_scale"] - 1) >= 5e-3:
        out = f"Tapered carbon tube {params['boom_scale']:.2f} times the Skyshark Zero Air across, NOT ONE WE KNOW ON SALE"
    return out + (f", {length - sold:.0f} mm TOO SHORT" if length > sold + 0.05 else "")


def boom(params: dict) -> cq.Shape:
    """The tapered carbon boom [mm] (`geometry.boom_diameters`), from the motor mount's socket to x_tail."""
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
    x_prop, d_prop = (pin_x(params), folding_blade_diameter) if params["folding_propeller"] else (x_nose + geo.propeller_x * MM, hw.propeller_diameter * MM)
    propeller = _tube((x_prop - 0.25, 0, z_motor), (x_prop + 0.25, 0, z_motor), d_prop / 2)
    lay = avionics_layout(params)

    def box(x0, x1, z0, z1, width):
        return cq.Solid.makeBox(x1 - x0, width, z1 - z0, cq.Vector(x0, -width / 2, z0))

    return {
        "motor": motor,
        "propeller_disk": propeller,
        "brick": box(*lay["brick"], hw.brick_size[1] * MM),
        "battery": box(*lay["battery"], float(hw.battery(params)["size"][1]) * MM),
    }


def _blade(params: dict) -> cq.Shape:
    """
    The right-hand folding blade [mm], open, along +y from its pin: its root round the pin, and sections (`blade_sections`) set at the
    pitch's angle, atan(pitch / (2 pi r)), to the propeller's plane. Seen from behind the propeller turns clockwise: this blade's leading edge is
    down and forward, its hollow face aft.
    """
    _, z_m, _ = motor_axis(params)
    x_pin = pin_x(params)
    wires = []
    for k, (r, le, te, thick) in enumerate(blade_sections):
        beta = onp.arctan(folding_blade_pitch / (2 * onp.pi * r))
        airfoil = min(k / 3, 1.0)  # From an oval at the shank to a thin cambered section
        f = (1 - onp.cos(onp.linspace(0, onp.pi, 15))) / 2  # From the leading edge to the trailing one
        oval = onp.sqrt(4 * f * (1 - f))
        thin = 2.6 * onp.sqrt(f) - 1.6 * f - 1.0 * f**4 + 0.12 * f  # A round nose, thickest at a third, a trailing edge of 0.12 of it
        thin = thin / thin.max()
        t = thick / 2 * ((1 - airfoil) * oval + airfoil * thin)
        t[-1] = max(t[-1], 0.06 * thick)
        camber = airfoil * blade_camber * (le - te) * 4 * f * (1 - f)
        chordwise = le + f * (te - le)  # Along the chord, positive towards the leading edge

        def at(c, n):  # n: normal to the chord, forward
            return cq.Vector(x_pin - c * onp.sin(beta) - n * onp.cos(beta), r, z_m - c * onp.cos(beta) + n * onp.sin(beta))

        front, back = [at(c, n) for c, n in zip(chordwise, camber + t)], [at(c, n) for c, n in zip(chordwise, camber - t)]
        back[0] = front[0]
        wires.append(cq.Wire.assembleEdges([cq.Edge.makeSpline(front), cq.Edge.makeLine(front[-1], back[-1]), cq.Edge.makeSpline(back[::-1])]))
    width, r_root = blade_root
    eye = cq.Solid.makeCylinder(r_root, width, cq.Vector(x_pin, blade_hinge, z_m - width / 2), cq.Vector(0, 0, 1))
    shank = cq.Solid.makeBox(2 * 1.7, blade_sections[0, 0] + 1.2 - blade_hinge, width, cq.Vector(x_pin - 1.7, blade_hinge, z_m - width / 2))
    pin = cq.Solid.makeCylinder(blade_pin / 2, width + 2, cq.Vector(x_pin, blade_hinge, z_m - width / 2 - 1), cq.Vector(0, 0, 1))
    return cq.Workplane().add(cq.Solid.makeLoft(wires, ruled=False)).union(cq.Workplane().add(eye.fuse(shank))).cut(cq.Workplane().add(pin)).val()


def pin_x(params: dict) -> float:
    """x [mm] of the blades' pins."""
    return params["x_nose"] * MM - geo.spinner_gap * MM - blade_pin_x


def fold_angle(params: dict, stopped: float = 0.0, blade: cq.Shape = None) -> float:
    """
    The angle [deg] between the axis and each folded blade, where it lies on the shell (`blade_fold_clearance` off it), if the
    propeller stops with its blades `stopped` [deg] from level.
    """
    _, z_m, _ = motor_axis(params)
    verts, _ = (_blade(params) if blade is None else blade).tessellate(0.1)
    q = onp.array([v.toTuple() for v in verts]) - [pin_x(params), blade_hinge, z_m]
    turn = onp.radians(stopped)

    def clear(angle):
        s, c = onp.sin(onp.radians(90 - angle)), onp.cos(onp.radians(90 - angle))
        x, y, z = q[:, 0] * c + q[:, 1] * s + pin_x(params), q[:, 1] * c - q[:, 0] * s + blade_hinge, q[:, 2]
        zc, a, b, e = shell_curves(params, x)
        for t in (turn, turn + onp.pi):
            v, w = y * onp.cos(t) - z * onp.sin(t), y * onp.sin(t) + z * onp.cos(t) + z_m - zc
            on = x > params["x_nose"] * MM - 0.5
            if (onp.abs(v / (a + blade_fold_clearance)) ** e + onp.abs(w / (b + blade_fold_clearance)) ** e)[on].min() < 1:
                return False
        return True

    low, high = 0.0, 45.0
    while high - low > 0.05:
        middle = (low + high) / 2
        low, high = (low, middle) if clear(middle) else (middle, high)
    return high


def folded_blades(params: dict, stopped: float = 0.0) -> dict:
    """The two blades [mm] as they lie in the glide, {name: shape} under their names in `parts` (which has them open): back along the
    shell (`fold_angle`), with the propeller stopped `stopped` [deg] from level."""
    _, z_m, _ = motor_axis(params)
    blade, axis = _blade(params), (cq.Vector(0, 0, z_m), cq.Vector(1, 0, z_m))
    pin = cq.Vector(pin_x(params), blade_hinge, 0)
    back = blade.rotate(pin, pin + cq.Vector(0, 0, 1), -(90 - fold_angle(params, stopped, blade)))
    return {f"propeller_blade_{k + 1}": back.rotate(*axis, stopped + 180 * k) for k in (0, 1)}


def _spinner(params: dict) -> cq.Workplane:
    """The spinner [mm]: a hollow cone round the motor, holes in its nose for the cooling air, a web that screws to the hub, and two
    cheeks either side of a slot for each blade's root."""
    _, z_m, x_nose = motor_axis(params)
    L, R = geo.spinner_length * MM, spinner_diameter / 2
    x_rim, x_web = x_nose - geo.spinner_gap * MM, x_nose - motor_can_length - prop_hub_length

    def cone(radius, length):
        f = onp.linspace(0, 1, 9)
        pts = [cq.Vector(x_rim - length * (1 - v), float(radius * geo.spinner_profile(v)), 0) for v in f]
        edges = [cq.Edge.makeLine(cq.Vector(pts[0].x, 0, 0), pts[0]), cq.Edge.makeSpline(pts), cq.Edge.makeLine(pts[-1], cq.Vector(x_rim, 0, 0)),
                 cq.Edge.makeLine(cq.Vector(x_rim, 0, 0), cq.Vector(pts[0].x, 0, 0))]
        return cq.Workplane().add(cq.Solid.revolve(cq.Wire.assembleEdges(edges), [], 360, cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))).translate((0, 0, z_m))

    whole, hollow = cone(R, L), cone(R - spinner_wall, L - spinner_wall)
    body = whole.cut(hollow.cut(_rod(x_web - 1.2, x_web, 0, z_m, R)))
    width, lug = blade_root[0] / 2 + spinner_lug["play"], spinner_lug["radius"]
    x_pin = pin_x(params)
    cheeks = None
    for side in (1, -1):
        for up in (1, -1):
            z0 = z_m + (width if up > 0 else -width - spinner_lug["thickness"])
            cheek = (cq.Workplane("XY", origin=(0, 0, z0)).center(x_pin, side * blade_hinge).circle(lug).extrude(spinner_lug["thickness"]))
            cheek = cheek.union(_box(x_pin - lug, x_pin + lug, min(side * 8, side * blade_hinge), max(side * 8, side * blade_hinge), z0, z0 + spinner_lug["thickness"]))
            cheeks = cheek if cheeks is None else cheeks.union(cheek)
    body = body.union(cheeks.cut(_rod(x_rim - L, x_rim + 5, 0, z_m, R - spinner_wall - 0.2)))
    for side in (1, -1):  # The slots for the roots, which swing in them
        y0, y1 = sorted((side * (blade_hinge - blade_root[1] - 1.0), side * 30))
        body = body.cut(_box(x_pin - blade_root[1] - 0.4, x_rim + 1, y0, y1, z_m - width, z_m + width))
        body = body.cut(cq.Workplane("XY", origin=(0, 0, z_m - 10)).center(x_pin, side * blade_hinge).circle(blade_pin / 2).extrude(20))
    for k in range(spinner_holes["number"]):
        t = onp.radians(30 + 360 * k / spinner_holes["number"])
        y, z = spinner_holes["radius"] * onp.cos(t), spinner_holes["radius"] * onp.sin(t)
        body = body.cut(_rod(x_rim - L - 1, x_web - 1.2, y, z_m + z, spinner_holes["diameter"] / 2))
        body = body.cut(_rod(x_web - 1.3, x_web + 1, 1.25 * y, z_m + 1.25 * z, spinner_holes["diameter"] / 2 - 0.6))  # On through the web
    for y, d in ((0, motor_shaft_diameter + 0.2), (prop_hub_screws / 2, 2.2), (-prop_hub_screws / 2, 2.2)):
        body = body.cut(_rod(x_web - 1.3, x_web + 0.1, y, z_m, d / 2))
    return body


def blade_elastic_paths(params: dict) -> dict:
    """
    The elastic thread [mm] that folds the blades: a loop round both roots and the spinner between them, drawn where it lies on the
    spinner, above and below. The motor has no brake, and air alone does not do it: at 2.3 m/s it pushes a hanging blade back with some
    0.06 N mm about its pin, and the blade's own weight holds it down with 0.2.
    """
    _, z_m, _ = motor_axis(params)
    x, r = pin_x(params), spinner_diameter / 2 + blade_elastic["diameter"] / 2 + 0.05
    clear = onp.degrees(onp.arcsin((blade_root[0] / 2 + spinner_lug["play"] + spinner_lug["thickness"] + 0.5) / r))
    t = onp.radians(onp.linspace(clear, 180 - clear, 25))
    return {f"blade_elastic_{name}": onp.stack([0 * t + x, r * onp.cos(t), z_m + side * r * onp.sin(t)], axis=1) for name, side in (("top", 1), ("bottom", -1))}


def propeller(params: dict) -> dict:
    """
    The propeller's parts [mm], open (under power), the blades in the plane through the motor's axis and y:
    {name: (shape, mass [kg])}. A folding one (params["folding_propeller"]): two blades, the spinner and the
    hub on the shaft (`folded_blades` has them as in the glide); else the rigid GWS EP-5030, as one part.
    """
    _, z_motor, x_nose = motor_axis(params)
    x_bell = x_nose - motor_can_length
    if not params["folding_propeller"]:
        x_prop, r = x_nose + geo.propeller_x * MM, hw.propeller_diameter * MM / 2
        hub = _tube((x_prop - 3, 0, z_motor), (x_bell, 0, z_motor), 3.0)
        face = cq.Workplane("XY").polyline([(x_prop - 6, 2.5), (x_prop - 3.5, r), (x_prop + 3.5, r), (x_prop + 6, 2.5)]).close().extrude(1.2)
        face = face.translate((0, 0, z_motor - 0.6)).val()
        return {"propeller": (cq.Compound.makeCompound([hub, face, face.mirror("XZ")]), hw.propeller_mass + hw.propeller_band_mass)}
    x_web = x_bell - prop_hub_length
    hub = _tube((x_web, 0, z_motor), (x_bell, 0, z_motor), prop_hub_diameter / 2, motor_shaft_diameter / 2 + prop_hub_fit)
    for side in (1, -1):
        y = side * prop_hub_screws / 2
        hub = hub.cut(_tube((x_web - 1, y, z_motor), (x_bell + 1, y, z_motor), prop_hub_pilot / 2))
    blade = _blade(params)
    return {
        "spinner_yoke": (_spinner(params).val(), spinner_mass),
        "propeller_hub": (hub, prop_hub_mass),
        "propeller_blade_1": (blade, folding_blade_mass),
        "propeller_blade_2": (blade.rotate(cq.Vector(0, 0, z_motor), cq.Vector(1, 0, z_motor), 180), folding_blade_mass),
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


def _across(path, along) -> onp.ndarray:
    """For each point of a path, the direction across it and `along`: the height of a strip that lies flat round a corner."""
    path = onp.asarray(path, dtype=float)
    d = onp.diff(path, axis=0)
    up = onp.cross(onp.r_[d, d[-1:]], onp.asarray(along))
    n = onp.linalg.norm(up, axis=1, keepdims=True)
    return onp.where(n > 1e-9, up / onp.maximum(n, 1e-9), [0.0, 0.0, 1.0])


def _turned_to_fit(shape) -> onp.ndarray:
    """`_bed` of an upright part, turned about z until it fits the printer's bed: a long one lies across its diagonal."""
    from feather.cad import jig

    m = jig.bed_placement(shape.val() if hasattr(shape, "val") else shape)
    return _bed(shape, m[:3, :3])


X_UP = onp.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])  # Turns x into z: a part printed standing on its front face


def parts(params: dict) -> list:
    """
    Every part of the pod and boom, in the airplane's frame (geometry axes, mm), as `feather.cad.parts` types:
    the printed motor's plate and mount, avionics mount, wing mount and shell (each with its pose on the printer's bed), the
    boom, the motor and its bolts, the propeller, the brick (with its receiver, ESC and two linear servos), the
    battery with its bands and its stop, the pegs and rubber band of the wing, the wires (one length for all of them, with the
    mass `hardware.pod_mass` allows them), and the two pull lines.
    """
    printed = pod_parts(params)
    poses = {  # How each prints (judged): the motor mount and the shell standing on their front faces, the others
        # upright, as drawn
        "motor_plate": X_UP, "motor_mount": X_UP, "pod_shell_bottom": X_UP, "pod_shell_top": X_UP, "avionics_mount": onp.eye(3), "wing_mount": onp.eye(3), "pod_hatch": X_UP,
    }
    out = [
        SolidPart(name=k, group="printed", material="PETG" if density == petg_density else "LW-PLA", density=density,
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
                  label=f"4 x M2 x {motor_bolt_length:g} pan head, no longer: the windings are behind the holes"),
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
    for name, path in cell_band_paths(params).items():
        around = float(onp.sum(onp.linalg.norm(onp.diff(path, axis=0), axis=1))) / cell_band["stretch"]
        thin = cell_band["stretch"] ** -0.5
        out.append(StockPart(name=name, group="fastening", material="rubber", stock=f"contest rubber 1/16 in, tied in a loop {around:.0f} mm round, slack",
                             section=(cell_band["width"] * thin, cell_band["thickness"] * thin), density=cell_band["density"], path=path, mirrored_twin=False,
                             up=_across(path, (1.0, 0.0, 0.0)), frame="airplane", label="holds the cell up, from hook to hook"))
    stop = battery_stop(params)
    _, w, h = (float(v) * MM for v in cell["size"])
    out.append(StockPart(name="battery_stop", group="fastening", material="balsa", stock=f"balsa block {w - 1:.0f} x {h - 0.5:.0f} mm, end grain fore and aft", section=(w - 1, h - 0.5),
                         density=150.0, path=stop, up=onp.tile([0.0, 0.0, 1.0], (2, 1)), mirrored_twin=False, frame="airplane",
                         label="between the slot's front wall and the cell; cut to length when the airplane balances"))
    glass = belly_glass(params)
    area = glass.val().Volume() / 0.04
    out.append(SolidPart(name="belly_glass", group="fastening", material="glass", density=0, shape=glass, mirrored_twin=False, frame="airplane",
                         mass_override=sum(belly_ply.values()) * area * 1e-6, label=f"one ply of 25 g/m^2 glass in epoxy on the hatch's outside, {area / 100:.0f} cm^2"))
    out.append(SolidPart(name="plate_screws", group="fastening", material="nylon", density=plate_screw["density"], shape=plate_screws(params), mirrored_twin=False,
                         frame="airplane", label=f"2 x M2 x {plate_screw['length']:g} nylon, pan head: the motor's plate to its mount"))
    if params["folding_propeller"]:
        out += [StockPart(name=k, group="fastening", material="elastic", stock=f"elastic thread {blade_elastic['diameter']:g} mm, one loop round both blades' roots", section=(blade_elastic["diameter"],),
                          density=blade_elastic["density"], path=path, mirrored_twin=False, frame="airplane", label="folds the blades") for k, path in blade_elastic_paths(params).items()]
    ### The wires: the battery's lead and plug and the motor's three leads, drawn as one straight length behind the brick, where the plug lies;
    # and the receiver's antenna, whose mass is the brick's
    x_b, x_s = avionics_layout(params)["brick"][1], battery_slot(params)[1]
    path = onp.array([(x_b + 1.5, 6.5, geo.boom_z * MM), (x_s - 2.0, 6.5, geo.boom_z * MM)])
    length, d = float(path[1, 0] - path[0, 0]), 1.5
    out.append(StockPart(name="wires", group="wiring", material="wire", stock="wires and connectors: the cell's lead and UMX plug, the motor's 3 leads",
                         section=(d,), density=pod_wires_mass / (onp.pi * d**2 / 4 * length * 1e-9), path=path, mirrored_twin=False,
                         frame="airplane", label="drawn as one length; the mass is the model's allowance"))
    out.append(StockPart(name="antenna", group="wiring", material="wire", stock="the receiver's own antenna", section=(antenna["diameter"],), density=1e-3,
                         path=antenna_path(params), mirrored_twin=False, frame="airplane", label="out of the pod, at 45 deg to the carbon boom; its mass is in the brick's"))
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
