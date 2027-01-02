"""
CAD of Feather's pod and boom: the motor's plate, the printed motor mount, avionics mount, wing mount and shell on the front of the
boom (the wing's is `feather.cad.wing_mount`'s); the boom; the bought motor, its bolts, the propeller, the brick and the battery. The pushrods to the
ruddervators are `feather.cad.tail`'s. `parts(params)` returns them all as `feather.cad.parts` types, in the airplane's frame;
`folded_blades(params)` the propeller's blades as they lie in the glide.

The shell is the model's (`geometry.pod_xsecs`, whose sections hold what the pod carries), `hardware.pod_shell_thickness`
thick, a smooth loft; everything else of the pod lies inside it.

What carries what. The motor's thrust, and the ground's push in a nose-in, go through its plate into the mount's ring, webs and socket
and on into the boom. The motor's shaft meets the boom's axis at the plate's face and leans down from it (`geometry.motor_turn`): plate, motor,
spinner and propeller are drawn along the boom's axis and turned about that point last (`_leaning`). The cell pushes forward on that same mount, and lies on its shelf over the brick, on hook and loop. The shell and the hatch carry air loads only, and the belly's landing on a ply of glass.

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

import functools
import sys
from pathlib import Path

import aerosandbox.numpy as np
import cadquery as cq
import numpy as onp

from feather import blades
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import tail
from feather.cad.parts import SolidPart, StockPart
from feather.cad.tail import MM, printed_mass

pla_density = 1.24e3  # Solid PLA, for parts that must be stiff [kg/m^3] (NatureWorks Ingeo 4043D data sheet)
petg_strength = (45e6, 25e6)  # [Pa] Along the layers (Prusament's data sheet: 47 MPa) and across them (judged), at 20 C. ASA has about as much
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
plate_fit = 0.25  # Between the plate's rim and the shell, which does not climb with the leaning shaft (judged)
plate_screw_y = 9.0  # Of the plate's two nylon M2 x 6 screws, from ahead, beside the motor (judged): the motor comes off with its plate
plate_screw = dict(head=(3.8, 1.5), length=6.0, density=1150.0)  # Nylon 6/6
plate_boss, mount_post = 2.0, 1.8  # Radius of the mount's ears for them, and of its posts for the shell's screws
plate_window = (7.3, 9.8)  # Inner and outer radius of the plate's windows, for the cooling air and the leads (judged)
mount_ring = (1.2, 1.2)  # Of the mount's ring inside the shell's front: its width and length: three lines (judged)
mount_ear = 5.4  # Length of its ears: the screws' 4.5, and an end
mount_web = 0.8  # Thickness of its web and of its two struts
mount_flange = 2.5  # Half width of the web's rear edge, against which the cell stands (judged)
mount_pocket = 7.0  # Radius of the room behind the plate for the bolts' heads and the shaft's end, at its bottom: they reach 6.5

### The motor's shims: wedges between its plate and the mount, to lean the shaft a little more, whichever way each is turned
shims = (1.0, 2.0)  # [deg]
shim_least = 0.6  # Where it is thinnest [mm] (judged: three layers)
shim_ring = 1.4  # Width of its ring
shim_gap = 3.0  # In its ring, for the motor's leads, 1.2 across, one after another [mm] (judged): they are soldered to the brick by then

### Avionics mount [mm]
tray = geo.pod_tray * MM  # Floor under the brick
brick_end = 0.45  # Of the tray past the brick at either end: the shelf's cross walls stand there, clear of it (judged)
sleeve_collar = 7.0  # Length of its floor at either end, and of the collar on the boom under it (judged)
sleeve_rib = (1.6, 11.0, 5.0)  # Under each of those floors: its thickness, how far out it runs from the boom's axis, and how deep it is there, under the floor (judged)
mount_socket = 9.0  # Length of the motor mount's socket on the boom

linkage_hole = 1.5  # Diameter of the pushrods' passages [mm] (`feather.cad.wing_mount`)

### The battery bay [mm]
brick_tape = geo.pod_brick_tape * MM
shelf = geo.pod_shelf * MM  # Of the cell's shelf over the brick
velcro = dict(patches=((0.3, 8.6), (43.8, 51.7)), width=11.0, density=300.0, shear=29.0, pull=4.9)  # Two patches of adhesive hook and loop: from where to where behind the cell's front, ahead of the brick and behind it, under either kind of cell (judged); what they
# hold [N/cm^2] along them and straight off them: 3M's figures for its thin kind (SJ3506 on SJ3507), which is good for 25 closures; the woven nylon kind, for thousands, is taken to hold as much (judged)
pocket = dict(wall=0.6, room=0.2)  # Of the shelf's pockets round them: their walls, and the room beside a patch
plug_name = "BT2.0"  # 9 A by BETAFPV, whose 300 mAh cells have it, and others'; PH2.0, 4.5 A, is the other kind
plug = dict(size=(15.0, 6.0, 4.2), mass=0.34e-3, cycles=30)  # A pair of BT2.0 plugs, 10.5 and 8.3 long, joined (how deep: judged); the mass of the brick's half, as the cell's is weighed with the cell (BETAFPV's page of BT2.0 connectors); and the matings that the
# brick's own plug is rated for, a Molex PicoBlade (Molex, part 532610471)
well = dict(deep=4.9, bend=4.0, notch=(5.2, 2.6))  # Of the scoop behind the brick in which the plugs lie, over the rods and the servos' arms: its floor under the shelf; the room ahead of the plugs, where the brick's lead
# bends into them; and the notch in its right wall there, by which that lead comes in: how long, and how deep
cell_lead = 1.5  # Of a lead's two wires, drawn as one
hatch_ahead, hatch_behind = 1.8, 6.0  # Of the hatch ahead of the cell's front, and behind its room, for two fingers at the plugs (judged)
hatch_gap = 0.2  # Round the hatch in its opening, but along its sides, where it stands on the shell's edge (judged)
hinge_tape = dict(width=12.0, length=42.0, thickness=0.05, density=1200.0)  # Clear tape along the left side of the hatch, where it is straight (judged)
hatch_tab = dict(width=12.0, down=8.0, over=9.0, film=16.0)  # Of the tape that shuts it on the right: along x, down the shell, over the hatch, and the smooth film under it that stays on the shell (judged)
belly_ply = dict(glass=0.025, resin=0.025)  # On the belly, which lands: one ply of 25 g/m^2 glass and as much epoxy [kg/m^2] (judged)
belly_drawn = 0.06  # The ply as it is drawn: half as thick again as it is, as the 3D view's points are rounded
belly_height = 2.5  # Of that ply's edges over the pod's lowest line (judged)
parting = 7.0  # Of the shell's two halves, over the boom's axis: low enough that the top one still reaches into the tail cone (judged)
shell_lip = 1.5  # Of the lips inside the shell, at the halves' parting and round the hatch's opening, past the edge and behind it (judged)
shell_lip_gap = 0.15  # Between a lip and what goes over it (judged)
### The shell's tail cone and screws [mm]
tongue, tongue_gap = 2.0, 0.25  # Of the halves' rear ends in the cone: length, and room all round (judged: for `half_tilts`)
half_drawn, half_tilts = 3.0, {1: 4.5, -1: 2.5}  # How far [mm] a half is drawn forward to come out of the cone, and how far its front is first swung out [deg], past the spinner: the top one and the bottom one
exit_width = 2.2  # Of the rods' holes in the cone: also the cooling air's way out, 0.5 cm^2 in all (judged; `hardware.pod_excrescence_drag_area` has 0.3 of stream)
shell_screw = dict(d=2.0, head=(3.8, 1.2), length=6.0, density=1140.0)  # Nylon M2 x 6, countersunk (DIN 963): one each for the shell's top and its bottom
shell_pad = 1.0  # Thickness of the shell round each (judged)
antenna = dict(diameter=0.5, length=31.0, inside=1.7, up=9.6, eye=(0.8, 1.0, 2.2), hole=1.4)  # The receiver's, its bare quarter wave at 2.4 GHz (judged: Buzzard gives none); how far inside the shell's left surface it runs, and how high over the boom's axis; the
# eyes that hold it: their thickness, and their hole's and their rim's diameters; and the hole to drill in the shell, should it have to come out (`feather.drawings.sequence`)

### Bought parts [mm]: sizes from `feather.hardware` where it has them; the rest judged, to draw them
motor_can_length = 11.0  # Of the EX1103's can; the shaft makes up the rest of `hardware.motor_length` (judged)
motor_shaft_diameter = 1.5  # The EX1103's bare shaft (Happymodel's data)
# The folding propeller: two bought blades (`BLADES`) on steel pins, in one print that is spinner, yoke and hub, glued on the motor's shaft. Each blade's root swings between two cheeks, the
# outer ends of two plates that run ahead of the motor's bell from one blade to the other: they carry the blades' pull across, which the thin cone alone could not (`propeller_margins`).
# It prints nose down, all of it growing from the bed: the layers lie across the shaft, so the blades pull along them
spinner_diameter = geo.spinner_diameter * MM
spinner_wall = 0.8  # Two lines of a 0.4 mm nozzle
spinner_holes = dict(diameter=3.4, at=((6.9, 50), (6.9, 130), (plate_screw_y, 90), (6.9, 230), (6.9, 310), (plate_screw_y, 270)))  # In its nose, above and below the plates, where the cooling air enters: [mm] from the shaft, and [deg] round it.
# Through the two farther ones a 3 mm driver reaches the screws of the motor's plate, so the motor comes off with the spinner on
yoke_cheek = dict(thickness=1.2, radius=2.7, play=0.1)  # Three lines; round each pin; and beside the blade's root
yoke_bell_gap = (0.55, 1.0, 0.3)  # Round the motor's bell; ahead of it, to the plates; and to the hub (judged)
yoke_corner = 1.1  # Cut off the plates' inner corner at 45 deg, where the pull is hardest on them: still 0.3 from the bell's own
yoke_floor = 1.2  # Of the wall between the plates, along the bell
yoke_rib = (3.0, 1.6)  # Of the ribs ahead of the cheeks: where they leave the cone, behind its tip, and how far they stand out of it at the bell's front
yoke_stop = 0.35  # Ahead of each open blade's shank, which a block between the cheeks stops if it swings forward
yoke_turns = (0.0, -3.0)  # [deg] Of the cheeks about their blade, which adds to the blades' pitch: one print for each of `BLADES`
prop_hub_radius = 2.5
prop_hub_fit = 0.05  # Of glue round the shaft (judged; drill it out by hand)
prop_hub_vent = 1.0  # Across the hole from the shaft's end out through the nose: the air leaves by it as the hub goes on, and a wire pushes the shaft out again
hub_glue = 5e6  # [Pa] Of slow epoxy in shear between the abraded shaft and the print (judged)
pin_strength = 1000e6  # [Pa] Of spring steel wire, at the least
yoke_notch = 1.5  # Of the stress at the corner by the bell, over the formula's: by finite elements of the whole print, a blade's pull of 30.9 N makes 22.7 MPa along the layers and 14.6 across them there, over 1 mm^3
yoke_twist = 120.0  # [N mm] Of a blade stopped at its tip, prying its cheeks apart, at 45 MPa over 1 mm^3 in them, by the same
blade_pin = 1.5  # Across, of steel: in both blades' holes, of 1.5 and 1.6 mm
blade_pin_x = -hw.folding_pin_x * MM - geo.spinner_gap * MM  # Of the pins ahead of the spinner's rim (judged: farther forward the folded blades' rear edges touch the rim, farther back their pull bends the print more)
blade_shank = 1.7  # Half of a root's thickness along the shaft, outside its eye (judged)
blade_root = (4.0, 2.2)  # Width of its root along the pin, as sold, and the root's radius round it (judged from photographs)
# What to buy, the first choice first: [shop, address, as read 2027-01-01]. Graupner's and SUPER's are the same moulding. Of neither are the mass and the length from the hole to the tip published
BLADES = (
    dict(name="Graupner (or SUPER) CAM 4.7 x 2.4 in", diameter=4.7, pitch=2.4, hole=1.6, turn=yoke_turns[0], shops=(
        ("HT model, Slovakia", "https://www.htmodel.sk/en/vrtulove-listy-cam-folding-prop-4-7x2-4/"),
        ("Lindinger, Austria", "https://www.lindinger.at/en/AIRPLANES/ELECTRIC-POWERPLANTS/Propellers/Folding-Propellers/SUPER-Folding-propeller-blades-4.7x2.4-inch-carbon-black-Replacement-blades-for-RC-folding-propellers-2-pcs-12-6-cm/9766660"),
        ("Icare, Canada", "https://icare-icarus.3dcartstores.com/CAM-Folding-Prop-47-x-24-with-Spinner-2-mm-shaft_p_1160.html"))),
    dict(name="Haoye 4.5 x 3 in", diameter=4.5, pitch=3.0, hole=1.5, turn=yoke_turns[1], shops=(("Aloft Hobbies, USA", "https://alofthobbies.com/products/4-5x3-folding-propeller"),)))
# A blade at radii [mm]: its leading and trailing edges from the line through the pin, along its chord, and its thickness. The outline is that of HyperFlight's 5.5 x 3.3 in blade by its photograph: a narrow shank,
# the widest chord at a third of the radius, a straight trailing edge and a tip that rounds back to it. `blade_sections` fits it to a design's propeller
blade_outline = np.array([
    (15.6, 1.9, -1.9, 3.4), (17.5, 2.5, -3.9, 2.9), (20.0, 3.8, -7.0, 2.3), (22.5, 4.6, -8.1, 1.9), (25.5, 4.9, -8.4, 1.7), (31.0, 4.6, -8.1, 1.5),
    (40.0, 3.0, -7.9, 1.25), (49.0, 1.6, -8.1, 1.05), (57.0, 0.3, -8.3, 0.9), (63.0, -1.6, -8.7, 0.75), (67.0, -4.2, -9.1, 0.6), (69.3, -7.0, -9.4, 0.45)])
blade_camber = 0.05  # Of its chord, hollow aft (judged)
blade_fold_clearance = 0.3  # Of the folded blades from the shell, at the least, where they are drawn (judged: in flight they touch it)
blade_elastic = dict(diameter=0.6, density=1100.0, aft=1.8, pull=0.3)  # Of the thread that pulls the blades back: where its groove is behind the pins, and each strand's pull [N] (judged; `blade_elastic_paths`)
pod_wires_mass = hw.pod_wires_mass


def _once(build):
    """`build(params, ...)`, kept for the last few designs: the shell's booleans take some 10 s each. Callers never change what they get."""
    kept = {}

    @functools.wraps(build)
    def once(params, *args):
        key = repr(sorted((k, onp.asarray(v).tolist()) for k, v in params.items() if v is not None))
        if key not in kept:
            while len(kept) > 3:
                kept.pop(next(iter(kept)))
            kept[key] = {}
        mine = kept[key]
        if args not in mine:
            mine[args] = build(params, *args)
        return mine[args]

    return once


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
    return _rod(x0 - 1, x1 + 1, 0, geo.boom_z(params) * MM, boom_radius(params, x0) + clearance)


def motor_axis(params: dict):
    """The motor's axis: its (y, z) [mm], and x [mm] of its plate's front face (x_nose), about which it leans (`_leaning`)."""
    return 0.0, geo.motor_z(params) * MM, params["x_nose"] * MM


def shaft_points(params: dict, points) -> onp.ndarray:
    """`points` (N, 3) [mm] drawn with the shaft along the boom's axis, where they are with the motor's lean."""
    at = onp.array([params["x_nose"] * MM, 0.0, geo.motor_z(params) * MM])
    return at + (onp.asarray(points, dtype=float) - at) @ onp.asarray(geo.motor_turn(params)).T


def along_shaft(params: dict, shape: cq.Shape) -> cq.Shape:
    """A shape [mm] where it is with the motor's lean, turned back so that the shaft is along the boom's axis: to draw it square to the shaft."""
    return _leaning(params, shape, onp.asarray(geo.motor_turn(params)).T)


def _leaning(params: dict, shape, turn=None):
    """`shape` (a Shape or a Workplane) [mm], drawn with the shaft along the boom's axis, where it is with the motor's lean (`turn`, if not that)."""
    turn = onp.asarray(geo.motor_turn(params)) if turn is None else turn
    if onp.allclose(turn, onp.eye(3)):
        return shape
    m = onp.eye(4)
    at = onp.array([params["x_nose"] * MM, 0.0, geo.motor_z(params) * MM])
    m[:3, :3], m[:3, 3] = turn, at - turn @ at
    moved = _transformed(shape, m)
    return cq.Workplane().add(moved) if isinstance(shape, cq.Workplane) else moved


def motor_lean(params: dict) -> float:
    """The angle [deg] between the motor's shaft and the boom."""
    return float(onp.degrees(onp.arccos(min(geo.motor_turn(params)[0, 0], 1.0))))


def shell_curves(params: dict, x) -> tuple:
    """The shell's outer surface at x [mm] (`geometry.pod_xsecs`, between its sections by monotone cubics): the z of its middle, its
    half width and half height [mm] and its exponent."""
    from scipy.interpolate import PchipInterpolator

    at = onp.array([[float(v) for v in (q.xyz_c[0] * MM, q.xyz_c[2] * MM, q.width * MM / 2, q.height * MM / 2, q.shape)] for q in geo.pod_xsecs(params)])
    return tuple(PchipInterpolator(at[:, 0], at[:, 1:])(onp.clip(x, at[0, 0], at[-1, 0])).T)


def _section_turns(params: dict, x) -> onp.ndarray:
    """The rotations (N, 3, 3) of the shell's cross-sections at x [mm] about the shaft's height: its front stands square to the motor's shaft (`geometry.pod_turn_share`)."""
    share = geo.pod_turn_share(onp.atleast_1d(x) / MM - params["x_nose"])
    at = onp.linspace(0, 1, 41)
    table = onp.array([geo.motor_turn(params, s) for s in at])  # Between two of them a point is within 1e-4 mm of its place
    return onp.stack([[onp.interp(share, at, table[:, i, k]) for k in range(3)] for i in range(3)]).transpose(2, 0, 1)


def shell_section(params: dict, x: float, inset: float = 0.0, n: int = 48) -> list:
    """The points [mm] of the pod shell's cross-section at x [mm], evenly round it, `inset` [mm] inside its outer surface: inset 0 is
    that surface, `shell_wall` its inner one."""
    t = onp.linspace(0, 2 * onp.pi, n, endpoint=False) - 0.9  # The loft's seam, low on the right side, where nothing cuts the shell

    def surface(x, t, less=0.0):
        z, a, b, e = (float(v) for v in shell_curves(params, x))
        r = (onp.abs(onp.cos(t) / a) ** e + onp.abs(onp.sin(t) / b) ** e) ** (-1 / e) - less
        flat = onp.stack([0 * t, r * onp.cos(t), z - geo.motor_z(params) * MM + r * onp.sin(t)], axis=1)
        return onp.array([x, 0.0, geo.motor_z(params) * MM]) + flat @ _section_turns(params, x)[0].T

    less = 0.0
    if inset:  # Square to the wall, which slopes: more across the boom than it is thick
        h = 1e-3
        normal = onp.cross(surface(x, t + h) - surface(x, t - h), surface(x + 0.1, t) - surface(x - 0.1, t))
        inward = surface(x, t, 1.0) - surface(x, t)
        less = inset / onp.abs(onp.einsum("ij,ij->i", inward, normal / onp.linalg.norm(normal, axis=1)[:, None]))
    return [cq.Vector(*(float(v) for v in p)) for p in surface(x, t, less)]


def shell_depth(params: dict, points, outset: float = 0.0) -> tuple:
    """For each of `points` (N, 3) [mm], the x of the shell's cross-section that it lies in, and under 1 where it is inside the outer surface, or `outset` [mm] outside it."""
    p = onp.asarray(points, dtype=float) - [0.0, 0.0, geo.motor_z(params) * MM]
    x = p[:, 0].copy()
    for _ in range(12 if motor_lean(params) else 0):  # The section's plane through the point: it leans less, the further aft it is
        normal = _section_turns(params, x)[:, :, 0]
        x = p[:, 0] + (p[:, 1] * normal[:, 1] + p[:, 2] * normal[:, 2]) / normal[:, 0]
    flat = onp.einsum("ni,nij->nj", p - onp.stack([x, 0 * x, 0 * x], axis=1), _section_turns(params, x)) if motor_lean(params) else p
    z, a, b, e = shell_curves(params, x)
    z = z - geo.motor_z(params) * MM
    return x, onp.abs(flat[:, 1] / (a + outset)) ** e + onp.abs((flat[:, 2] - z) / (b + outset)) ** e


def shell_height(params: dict, x: float, up: int) -> float:
    """z [mm] of the shell's outer surface at x [mm] on its top (`up` 1) or its bottom (-1), in the plane of symmetry."""
    high = onp.linspace(3.0, 40.0, 3701)
    inside = shell_depth(params, onp.stack([0 * high + x, 0 * high, geo.motor_z(params) * MM + up * high], axis=1))[1] < 1
    return geo.motor_z(params) * MM + up * float(high[inside][-1])


def _loft(sections: list) -> cq.Solid:
    """A smooth loft through closed, periodic splines through each list of points."""
    wires = [cq.Wire.assembleEdges([cq.Edge.makeSpline(points, periodic=True)]) for points in sections]
    return cq.Solid.makeLoft(wires, ruled=False)


@_once
def shell_loft(params: dict, inset: float = 0.0) -> cq.Workplane:
    """Everything `inset` [mm] inside the shell's outer surface, all along it: one through fewer sections would swing up to 1 mm off it."""
    return cq.Workplane().add(_loft([shell_section(params, float(q.xyz_c[0]) * MM, inset) for q in geo.pod_xsecs(params)]))


@_once
def shell_wall_between(params: dict, outer: float, inner: float, x0: float = None, x1: float = None) -> cq.Workplane:
    """The wall [mm] from `outer` to `inner` inside the shell's outer surface, all along it or from x0 to x1, open at both ends: the two lofts' sides, closed by flat rings."""
    if x0 is not None:
        return shell_wall_between(params, outer, inner).intersect(_box(x0, x1, -50, 50, -100, 100))
    lofts = [shell_loft(params, inset).val() for inset in (outer, inner)]
    sides = [[f for f in loft.Faces() if f.geomType() != "PLANE"] for loft in lofts]
    ends = [sorted((f for f in loft.Faces() if f.geomType() == "PLANE"), key=lambda f: f.Center().x) for loft in lofts]
    rings = [cq.Face.makeFromWires(big.outerWire(), [small.outerWire()]) for big, small in zip(*ends)]
    solid = cq.Solid.makeSolid(cq.Shell.makeShell([*sides[0], *sides[1], *rings]))
    return cq.Workplane().add(solid.fix())


def shell_inside(params: dict) -> cq.Solid:
    """Everything inside the pod's shell [mm]: what the shell holds must lie in it."""
    return shell_loft(params, shell_wall).val()


@_once
def pod_shell(params: dict) -> cq.Workplane:
    """
    The pod's shell [mm], in LW-PLA, `hardware.pod_shell_thickness` thick: the model's outer surface (`geometry.pod_xsecs`) less the
    same, one wall inside it. Open in front, where the motor's plate and the mount's ring fill it, `geometry.spinner_gap` behind the
    spinner's rim and just inside it; behind, it ends on the boom as a plain ring. The pushrods leave it, and the cooling air,
    through two round-ended holes in the top of its tail (`rod_exits`); the battery through the hatch's opening in its top. It prints as two halves
    (`shell_halves`) and the tail cone behind them (`tail_cone`).
    """
    shell = shell_wall_between(params, 0.0, shell_wall)
    return shell.cut(rod_exits(params)).cut(_hatch_box(params))


def _surface_radius(params: dict, x, side_y: float, inset: float = 0.0):
    """How far [mm] the shell's surface, `inset` inside its outer one, is from the boom's axis at each `x`, in the direction of the right rod
    turned `side_y` [mm] round the axis at the rod."""
    _, y, height = tail.rod_passage(params)
    t = onp.arctan2(height, y) + side_y / onp.hypot(y, height)
    z, a, b, e = shell_curves(params, x)
    z = z - geo.boom_z(params) * MM
    r = onp.linspace(0.5, 30, 1200)[:, None]
    inside = (onp.abs(r * onp.cos(t) / (a - inset)) ** e + onp.abs((r * onp.sin(t) - z) / (b - inset)) ** e) < 1
    return r[:, 0][onp.sum(inside, axis=0)]


@_once
def tail_cone_range(params: dict) -> tuple:
    """x [mm] of the tail cone's front edge, of the ends of the halves' tongues in it, and of its holes' front and rear ends: as far aft as the
    rods still pass under the tongues, and from there to where they are clear above the cone."""
    _, y, height = tail.rod_passage(params)
    rod, xs = onp.hypot(y, height), onp.linspace(battery_bay(params)["hatch"][1], shell_end(params), 600)
    low = onp.min([_surface_radius(params, xs, v, 2 * shell_wall + tongue_gap) for v in (-1.0, 0.0, 1.0)], axis=0)
    z, _, b, _ = shell_curves(params, xs)
    x_tongue = float(xs[onp.nonzero((low > rod + tail.rod_diameter / 2 + 0.4) & (z + b > parting_z(params) + 4.0))[0][-1]])  # And the top half is still that high there
    high = onp.max([_surface_radius(params, xs, v) for v in (-exit_width / 2, 0.0, exit_width / 2)], axis=0)
    x_out = float(xs[onp.nonzero(high > rod - tail.rod_diameter / 2 - 0.4)[0][-1]])
    return x_tongue - tongue, x_tongue, x_tongue + 0.8, min(x_out + exit_width / 2, shell_end(params) - 1.5)


def rod_exits(params: dict) -> cq.Workplane:
    """The two holes [mm] in the tail cone, `exit_width` wide and round at both ends, square to the shell over each pushrod: each one smooth curve, a superellipse of exponent 4."""
    _, y, height = tail.rod_passage(params)
    _, _, x0, x1 = tail_cone_range(params)
    t = onp.linspace(0, 2 * onp.pi, 48, endpoint=False) + 0.4
    r = (onp.cos(t) ** 4 + onp.sin(t) ** 4) ** -0.25
    outline = [((x1 - x0) / 2 * a, exit_width / 2 * b) for a, b in zip(r * onp.cos(t), r * onp.sin(t))]
    out = None
    for side in (1, -1):
        plane = cq.Plane(origin=((x0 + x1) / 2, 0, geo.boom_z(params) * MM), xDir=(1, 0, 0), normal=(0, side * y, height))
        hole = cq.Workplane(plane).spline(outline, periodic=True).close().extrude(20)
        out = hole if out is None else out.union(hole)
    return out


def tail_cone(params: dict) -> cq.Workplane:
    """The shell's tail [mm]: a closed cone glued on the boom, with the rods' holes in it; both halves of the shell tuck their tongues into its front edge."""
    x0 = tail_cone_range(params)[0]
    return pod_shell(params).intersect(_box(x0, shell_end(params) + 5, -50, 50, -100, 50))


def parting_z(params: dict) -> float:
    """
    z [mm] of the level plane along which the shell's halves part, `parting` over the boom's axis. The sides are so upright there that the lower half is no
    wider than 0.05 mm more round the brick: each half goes on and comes off straight up or down, past everything the shell holds.
    """
    return geo.boom_z(params) * MM + parting


def _below_parting(params: dict, raised: float = 0.0) -> cq.Workplane:
    """Everything below the parting, `raised` [mm] above it."""
    return _box(params["x_nose"] * MM - 5, shell_end(params) + 5, -100, 100, -200, parting_z(params) + raised)


def lip_ranges(params: dict) -> list:
    """x0 and x1 [mm] of the two pieces of the lip between the shell's halves: ahead of the brick's tray, whose walls back the halves' edges along it, and behind it, as far from the tray and from the tail
    cone as a half needs to be drawn `half_drawn` forward past them."""
    x0, x1 = tray_range(params)
    return [(params["x_nose"] * MM + 8.0, x0 - 0.5), (x1 + half_drawn + 0.5, tail_cone_range(params)[0] - 22.0)]


@_once
def shell_halves(params: dict) -> dict:
    """
    The shell's two halves as printed [mm], {"pod_shell_bottom", "pod_shell_top"}, parted along `parting_z`, from the nose to the tail
    cone. Each is held at both ends: behind, a tongue goes into the cone (`tail_cone`); in front, one countersunk nylon screw
    (`shell_screw`) holds it to the motor's mount. The bottom one goes on from below; it is whole, and lands. The top one has the battery's hatch in it, and comes off in a repair, for the brick, the
    motor's leads and the rods at the servos: screw out, its front lifted past the spinner's rim, and forward out of the cone. It sits over a lip that stands
    `shell_lip` above the parting inside it (`lip_ranges`; `shell_lip_gap` of room). Neither is glued. A lip like it stands all round the hatch's opening.
    """
    below = _below_parting(params)
    x_cone, x_tongue, _, _ = tail_cone_range(params)
    front = _box(params["x_nose"] * MM - 5, x_cone - tongue_gap, -50, 50, -100, 50)
    whole = pod_shell(params).intersect(front)

    band = _below_parting(params, shell_lip).cut(_below_parting(params, -shell_lip))
    lips = None
    for x0, x1 in lip_ranges(params):
        lip_ = shell_wall_between(params, shell_wall + shell_lip_gap, 2 * shell_wall + shell_lip_gap, x0, x1).intersect(band)
        foot = shell_wall_between(params, shell_wall - 0.15, shell_wall + shell_lip_gap + 0.1, x0, x1).intersect(band).intersect(below)  # Joins it to the wall
        lips = lip_.union(foot) if lips is None else lips.union(lip_).union(foot)
    # The tongues: what fits in the cone, and ahead of it reaches into the wall, hollowed out half by half (cut whole, some designs' came out as no valid solid)
    solid = shell_loft(params, shell_wall + tongue_gap).intersect(_box(x_cone - tongue_gap - 0.01, x_tongue, -50, 50, -100, 50))
    solid = solid.union(shell_loft(params, shell_wall - 0.15).intersect(_box(x_cone - 2.5, x_cone - tongue_gap, -50, 50, -100, 50)))
    hollow = shell_loft(params, 2 * shell_wall + tongue_gap)
    bottom = whole.intersect(below).union(solid.intersect(below).cut(hollow)).union(lips)
    top = whole.cut(below).union(solid.cut(below).cut(hollow)).union(_hatch_lip(params))
    out = {}
    for name, half, up in (("pod_shell_bottom", bottom, -1), ("pod_shell_top", top, 1)):
        x, z = shell_screw_place(params, up)
        out[name] = _countersunk(params, half, x, z, up)
    return out


def shell_screw_place(params: dict, up: int) -> tuple:
    """x and z [mm] of the head's face of the screw on top (`up` 1) or below (-1): through the shell into the motor mount's boss there, as far behind
    the leaning plate as on a straight one."""
    behind = motor_plate + mount_ring[1] + (5.5 if up > 0 else 3.2)  # On top its pad clear of the plate's rim and the bolts' heads, below of the boom's socket, for any lean to 12 deg
    x = float(shaft_points(params, [(params["x_nose"] * MM + behind, 0.0, geo.motor_z(params) * MM + up * geo.pod_front_radius * MM)])[0, 0])
    if not motor_lean(params):
        z, _, b, _ = shell_curves(params, x)
        return x, float(z + up * (b - 0.15))
    return x, shell_height(params, x, up) - up * 0.15


def _countersunk(params: dict, piece: cq.Workplane, x: float, z: float, up: int) -> cq.Workplane:
    """A piece of the shell with a pad inside it round the screw at `x`, and the hole for its countersunk head, its face at `z`."""
    r_head, r = shell_screw["head"][0] / 2 + 0.1, shell_screw["d"] / 2 + 0.1
    round_ = cq.Workplane("XY", origin=(x, 0, min(z, z - up * 6))).circle(r_head + 1.0).extrude(6)
    pad = round_.translate((0, 0, up)).intersect(shell_loft(params, shell_wall - 0.15)).cut(shell_loft(params, shell_pad))
    cone = cq.Solid.makeCone(r, r_head + 2, r_head + 2 - r, cq.Vector(x, 0, z - up * (r_head - r)), cq.Vector(0, 0, up))
    shaft = cq.Workplane("XY", origin=(x, 0, z - 5)).circle(r).extrude(10)
    return piece.union(pad).cut(shaft).cut(cq.Workplane().add(cone))


def _screws_shape(places) -> cq.Workplane:
    """Countersunk screws (`shell_screw`) [mm]: [(x, z of the face, up)]."""
    out, r, r_head, n = None, shell_screw["d"] / 2, shell_screw["head"][0] / 2, shell_screw["length"]
    for x, z, up in places:
        axis = cq.Vector(0, 0, -up)
        one = cq.Solid.makeCylinder(0.8, n, cq.Vector(x, 0, z), axis).fuse(cq.Solid.makeCone(r_head, r, r_head - r, cq.Vector(x, 0, z), axis))
        slot = cq.Solid.makeBox(4, 0.5, 0.5, cq.Vector(x - 2, -0.25, z - 0.25))
        one = cq.Workplane().add(one.cut(slot))
        out = one if out is None else out.union(one)
    return out


def shell_screws(params: dict) -> cq.Workplane:
    """The two nylon screws [mm] that hold the shell's top and its bottom."""
    return _screws_shape([(*shell_screw_place(params, 1), 1), (*shell_screw_place(params, -1), -1)])


def _hatch_box(params: dict, grow: float = 0.0, up: float = 0.0) -> cq.Workplane:
    """The hatch's opening [mm]: all above its sill, from just ahead of the cell to behind its room, its lower corners cut at 45 deg; `grow` larger all round, its sill `up` higher still."""
    bay = battery_bay(params)
    x0, x1 = bay["hatch"]
    z = bay["sill"] - grow + up
    return _box(x0 - grow, x1 + grow, -40, 40, z, z + 60).edges("|Y and <Z").chamfer(2.0)


def _hatch_lip(params: dict) -> cq.Workplane:
    """The lip [mm] all round inside the opening's edge, which the hatch goes over and lies on: it sets the hatch level, and keeps it from sliding."""
    x0, x1 = battery_bay(params)["hatch"]
    x0, x1 = x0 - shell_lip, x1 + shell_lip
    frame, hole = _hatch_box(params, shell_lip).cut(_hatch_box(params, -shell_lip)), _hatch_box(params)
    lip_ = shell_wall_between(params, shell_wall + shell_lip_gap, 2 * shell_wall + shell_lip_gap, x0, x1).intersect(frame)
    return lip_.union(shell_wall_between(params, shell_wall - 0.15, shell_wall + shell_lip_gap + 0.1, x0, x1).intersect(frame).cut(hole))  # Its foot


def pod_hatch(params: dict) -> cq.Workplane:
    """The hatch [mm]: the piece of the shell over the battery, as deep as the cell stands out of its opening, so that its bent sides make it stiff; a second line along their lower edges. Tape
    along its left side is its hinge (`hatch_tapes`), a tab of tape on the right shuts it. It carries nothing."""
    x0, x1 = battery_bay(params)["hatch"]
    box = _hatch_box(params, -hatch_gap, 0.05 - hatch_gap)
    sides = _box(x0 + 8, x1 - 8, -40, 40, battery_bay(params)["sill"] + shell_lip + 0.1, battery_bay(params)["sill"] + shell_lip + 1.3)
    return shell_wall_between(params, 0.0, shell_wall).intersect(box).union(shell_wall_between(params, shell_wall - 0.15, 2 * shell_wall, x0, x1).intersect(sides))


def hatch_hinge(params: dict) -> tuple:
    """Two points [mm] on the axis that the hatch turns about: its lower left edge, along the tape."""
    x, z = params["x_nose"] * MM + (geo.pod_swell[2] + geo.brick_x) / 2 * MM, battery_bay(params)["sill"]
    c, a, b, e = shell_curves(params, x)
    y = -float(a * (1 - onp.abs((z - c) / b) ** e) ** (1 / e)) - hinge_tape["thickness"]
    return cq.Vector(x, y, z), cq.Vector(x + 1, y, z)


def open_hatch(params: dict, shape, angle: float = 165.0):
    """A shape that goes with the hatch [mm], where it is with the hatch open by `angle` [deg]: over the left side, where it lies on the folded blade."""
    return shape.rotate(*hatch_hinge(params), angle)


def hatch_tapes(params: dict) -> dict:
    """The hatch's tape [mm]: {"hatch_hinge": along its left side, half on the shell, "hatch_film": smooth film that stays on the shell's right side, "hatch_tab": from the hatch down on that film}. The tab
    stands behind the tips of the folded blades."""
    t, sill = hinge_tape["thickness"], battery_bay(params)["sill"]
    xh = params["x_nose"] * MM + geo.pod_swell[2] * MM + 2.0
    x = tab_x(params)
    skin = lambda k, x0, x1: shell_wall_between(params, -(k + 1) * t, -k * t, x0, x1)  # noqa: E731
    w, h = hatch_tab["width"] / 2, hatch_tab["film"] / 2
    return dict(hatch_hinge=skin(0, xh, xh + hinge_tape["length"]).intersect(_box(xh, xh + hinge_tape["length"], -40, 0, sill - hinge_tape["width"] / 2, sill + hinge_tape["width"] / 2 - 1.5)),
                hatch_film=skin(0, x - h, x + h).intersect(_box(x - h, x + h, 0, 40, sill - hatch_tab["down"] - 2, sill - 0.3)),
                hatch_tab=skin(1, x - w, x + w).intersect(_box(x - w, x + w, battery_bay(params)["half"] - hatch_tab["over"], 40, sill - hatch_tab["down"], sill + 40)))


def tab_x(params: dict) -> float:
    """x [mm] of the middle of the hatch's tab: behind the folded blades."""
    return battery_bay(params)["hatch"][1] - 8.0 - hatch_tab["film"] / 2


def belly_glass(params: dict) -> cq.Workplane:
    """The ply of glass on the belly's outside [mm], drawn `belly_drawn` thick, on which the airplane lands: under the shell's bottom half, behind its screw."""
    x0, x1 = params["x_nose"] * MM + 9.0, tail_cone_range(params)[0] - 0.5
    return shell_wall_between(params, -belly_drawn, 0.0, x0, x1).intersect(_box(x0, x1, -40, 40, -100, geo.boom_z(params) * MM - float(geo.pod_box(params)["bottom"]) * MM + belly_height))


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
    return _leaning(params, plate)


def motor_shim(params: dict, lean: float) -> cq.Workplane:
    """
    A wedge [mm], in PETG, between the motor's plate and the ring of its mount, that leans the shaft's front by `lean` [deg] away from its thick side: a ring like the mount's, with an
    ear for a screw at every quarter turn, so that it goes in four ways round, a gap between two of them on the thin side, by which it slips over the motor's leads, and a notch for each degree in its rim, on the thick side. Drawn along the boom's axis, its flat
    face at x_nose, thick on the right.
    """
    _, z, x = motor_axis(params)
    r, r_ear = geo.pod_front_radius * MM - shell_wall - plate_fit, plate_boss
    ring = _rod(x - 9, x, 0, z, r).cut(_rod(x - 10, x + 1, 0, z, r - shim_ring))
    ears = [(plate_screw_y * onp.cos(t), z + plate_screw_y * onp.sin(t)) for t in onp.radians([0, 90, 180, 270])]
    for y, zb in ears:
        ring = ring.union(_rod(x - 9, x, y, zb, r_ear).intersect(_rod(x - 10, x + 1, 0, z, r)))
    for y, zb in ears:
        ring = ring.cut(_rod(x - 10, x + 1, y, zb, motor_bolt_hole / 2))
    for k in range(round(lean)):
        t = onp.radians(14 + 7 * k)
        ring = ring.cut(_rod(x - 10, x + 1, r * onp.cos(t), z + r * onp.sin(t), 0.5))
    ring = ring.cut(_box(x - 10, x + 1, 0, r + 1, -shim_gap / 2, shim_gap / 2).rotate((0, 0, 0), (1, 0, 0), 225).translate((0, 0, z)))
    front = [(x - shim_least - (y + r) * onp.tan(onp.radians(lean)), y) for y in (-r - 5, r + 5)]
    return ring.cut(cq.Workplane("XY", origin=(0, 0, z - 30)).polyline([*front, (x - 20, r + 5), (x - 20, -r - 5)]).close().extrude(60))


def shim_thickness(params: dict, lean: float) -> tuple:
    """The least and the most [mm] of a shim (`motor_shim`), and at the plate's screw on its thick side."""
    r = geo.pod_front_radius * MM - shell_wall - plate_fit
    return tuple(shim_least + v * float(onp.tan(onp.radians(lean))) for v in (0.0, 2 * r, r + plate_screw_y))


def motor_mount(params: dict) -> cq.Workplane:
    """
    The motor mount [mm], in PETG, behind the motor's plate. In front a ring inside the shell, with an ear for each of the plate's screws, its face square to the motor's shaft; behind, and below the shaft,
    a socket for the boom's front end, closed in front, so that a nose-in goes straight into the boom's end. An upright web in the middle joins them, a strut goes from each ear to the socket, and a post on
    the web above and below takes the shell's screws. At its rear the web widens into a flange, against which the cell stands. The boom goes in the socket with a
    wrap of thread and one drop of CA, so that a twist breaks it out again.
    """
    _, z, x_nose = motor_axis(params)
    z_boom, x_boom = geo.boom_z(params) * MM, boom_front(params)
    x0, x1, x_stop = x_nose + motor_plate, x_boom + mount_socket, x_nose + geo.battery_front * MM
    r_bore = boom_radius(params, x_boom) + clearance
    r_socket, r_out = r_bore + wall, geo.pod_front_radius * MM - shell_wall
    at = geo.pod_levels(params)
    low, below, cell_top = (float(v) * MM for v in (at["shelf"], at["pocket"], at["cell"][1]))  # Over the boom's axis: the cell, and under it the shelf's pocket
    plate = lambda points, angle=0.0: (cq.Workplane("XZ", origin=(0, mount_web / 2, z_boom)).polyline(points).close().extrude(mount_web)  # noqa: E731
                                       .rotate((0, 0, z_boom), (1, 0, z_boom), angle))  # A web on the boom's axis, by its x and its distance from that axis
    in_web = r_bore + wall / 2  # Where a web ends in the socket's wall
    under = lambda x: shell_height(params, x, 1) - shell_pad - 0.7 - z_boom  # The most that stays under the shell's pads and lips  # noqa: E731
    (x_top, _), (x_low, _) = (shell_screw_place(params, up) for up in (1, -1))
    x_flange = x_stop - wall - mount_flange
    high = min(cell_top - 1.5, under(x_flange))
    (xa, _, za), (xb, _, zb) = (shaft_points(params, [(x0 + 0.7 * mount_ring[1], 0, z + up * (r_out - mount_ring[0] / 2))])[0] - [0, 0, z_boom] for up in (-1, 1))  # In the ring, below and above
    # The upright web: its top edge under the shell, its rear one down the flange, clear of the shelf's pocket, and on down to the socket's end; the leads pass through a hole in it
    web = plate([(xa, za), (x_low, za - 1.0), (x_boom, wall - r_socket), (x_boom, in_web), (x1, in_web), (x_stop, below - shelf - 0.5), (x_stop, high), (x_flange, high), (x_top, under(x_top)), (xb, zb)])
    hole = [(x_boom - 4.5, r_socket + 2.0), (x_stop, r_socket + 2.0), (x_flange + 0.5, low - 1.2), (x_boom - 4.5, low - 1.2)]
    web = web.cut(cq.Workplane("XZ", origin=(0, 5, z_boom)).polyline(hole).close().extrude(10).edges("|Y").fillet(0.8))
    flange = [(x_stop, -mount_flange), (x_stop, mount_flange), (x_stop - wall, mount_flange), (x_flange, 0), (x_stop - wall, -mount_flange)]
    web = web.union(cq.Workplane("XY", origin=(0, 0, z_boom + low)).polyline(flange).close().extrude(high - low))
    for up in (1, -1):  # Its posts, each long enough to close the end of its screw's hole, under the shell's pad
        x_s, z_s = shell_screw_place(params, up)
        post = cq.Workplane("XY", origin=(x_s, 0, min(z_s, z_s - up * (shell_screw["length"] + 1.5)))).circle(mount_post).extrude(shell_screw["length"] + 1.5)
        web = web.union(post.intersect(shell_loft(params, shell_pad + 0.4)))
    # Hollow behind the bolts' heads and the shaft's end, at 45 deg to the ring
    deep = motor_head_room
    web = web.cut(_leaning(params, cq.Workplane().add(cq.Solid.makeCone(mount_pocket + deep + 1, mount_pocket, deep + 1, cq.Vector(x0 - 1, 0, z), cq.Vector(1, 0, 0)))))
    # The struts, from inside the ears to the socket
    body = web
    for side in (1, -1):
        (xa, y, za), (xb, _, _) = shaft_points(params, [(x0 + v, side * plate_screw_y, z) for v in (3.2, 4.4)]) - [0, 0, z_boom]
        arm = float(onp.hypot(y, za))
        body = body.union(plate([(xa, arm), (xb, arm), (x1, in_web), (x_boom, in_web), (xa, arm - 1.2)], float(onp.degrees(onp.arctan2(-y, za)))))
    ring = _rod(x0, x0 + mount_ring[1], 0, z, r_out).cut(_rod(x0 - 1, x0 + 5, 0, z, r_out - mount_ring[0]))
    for side in (1, -1):
        ear = _rod(x0, x0 + mount_ear, side * plate_screw_y, z, plate_boss).union(_box(x0, x0 + mount_ear, *sorted((side * plate_screw_y, side * (r_out + 2))), z - plate_boss, z + plate_boss))
        ring = ring.union(ear.intersect(_rod(x0 - 1, x0 + 20, 0, z, r_out)))
    body = body.union(_leaning(params, ring).intersect(shell_loft(params, shell_wall + 0.15)))  # The shaft's axis climbs behind the plate, and the shell's does not
    nose = cq.Workplane().add(cq.Solid.makeCone(r_socket - wall, r_socket, wall, cq.Vector(x_boom - wall, 0, z_boom), cq.Vector(1, 0, 0)))
    body = body.union(nose).union(_rod(x_boom, x1, 0, z_boom, r_socket)).cut(_rod(x_boom, x1 + 1, 0, z_boom, r_bore))
    # The screws cut their thread
    for side in (1, -1):
        body = body.cut(_leaning(params, _rod(x0 - 1, x0 + mount_ear - 0.8, side * plate_screw_y, z, 0.8)))
    for up in (1, -1):
        x_s, z_s = shell_screw_place(params, up)
        body = body.cut(cq.Workplane("XY", origin=(x_s, 0, min(z_s, z_s - up * (shell_screw["length"] + 0.5)))).circle(0.8).extrude(shell_screw["length"] + 0.5))
    return body.clean()


def motor_bolt_axes(params: dict) -> list:
    """The (y, z) [mm] of the motor's four bolts, on a square of `motor_bolt_square` about the motor's axis."""
    _, z_motor, _ = motor_axis(params)
    h = motor_bolt_square / 2
    return [(sy * h, z_motor + sz * h) for sy in (1, -1) for sz in (1, -1)]


def motor_bolts(params: dict) -> cq.Workplane:
    """The motor's four M2 pan-head bolts [mm] (`motor_bolt_head`), from behind its plate into its base."""
    return _leaning(params, _motor_bolts(params))


def _motor_bolts(params: dict) -> cq.Workplane:
    """`motor_bolts`, along the boom's axis."""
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
    return _leaning(params, out)


def avionics_layout(params: dict) -> dict:
    """
    Where the brick and battery go [mm]: {"brick": (x0, x1, z0, z1), "battery": (x0, x1, z0, z1)}, the
    battery (the design's cell, `hardware.battery`) with its front against the motor mount, at the same heights as in
    `feather.mass`.
    """
    x_nose, z_boom = params["x_nose"] * MM, geo.boom_z(params) * MM
    at = geo.pod_levels(params)
    L, l = hw.brick_size[0] * MM, float(hw.battery(params)["size"][0]) * MM
    xb, x0 = x_nose + geo.brick_x * MM, x_nose + geo.battery_front * MM
    return {"brick": (xb - L / 2, xb + L / 2, *(z_boom + float(z) * MM for z in at["brick"])), "battery": (x0, x0 + l, *(z_boom + float(z) * MM for z in at["cell"]))}


def battery_bay(params: dict) -> dict:
    """The battery's bay [mm]: `x0`, where a cell's front stands, and `x1`, the end of the longest one and the room behind it; `shelf` and `pocket`, the z of its floor and of the pockets' in it; `hatch`, the x of the opening's ends, `sill`, the z of its
    lower edge, and `half`, half the shell's width."""
    x0 = params["x_nose"] * MM + geo.battery_front * MM
    x1 = params["x_nose"] * MM + float(geo.pod_size(params)["length"]) * MM
    at = geo.pod_levels(params)
    behind = max(x1 + hatch_behind, x0 + velcro["patches"][-1][1] + 2 * well["deep"] + plug["size"][0] + well["bend"])  # However short the cell, the plugs' scoop is as long
    return dict(x0=x0, x1=x1, shelf=(geo.boom_z(params) + float(at["shelf"])) * MM, pocket=(geo.boom_z(params) + float(at["pocket"])) * MM, hatch=(x0 - hatch_ahead, behind), sill=(geo.boom_z(params) + float(at["sill"])) * MM, half=float(geo.pod_box(params)["half_width"]) * MM)


def tray_range(params: dict) -> tuple:
    """x0 and x1 [mm] of the avionics mount's walls: `brick_end` past the brick at both its ends."""
    x0, x1 = avionics_layout(params)["brick"][:2]
    return x0 - brick_end, x1 + brick_end


def battery_shelf(params: dict) -> cq.Workplane:
    """
    The cell's shelf [mm], in LW-PLA: a floor over the brick on the walls of its tray, with windows for the ESC's cooling air; ahead of the brick and behind it a pocket each for the hook and loop, so that the cell
    lies on the floor, whose cross walls stand against the ends of the tray's walls; and behind, as wide as the pocket, a scoop over the servos and the rods, in which the plugs lie, with two eyes on its left for the
    antenna. It prints upside down, its floor and
    all rims on the bed. Glued with a drop of thin CA at each of the tray's four corners: a knife takes it off, for the brick.
    """
    bay, (x_tray, x_end) = battery_bay(params), tray_range(params)
    x0, top, low, t = bay["x0"], bay["shelf"], bay["pocket"], shelf
    half, inside = hw.brick_size[1] * MM / 2 + wall, velcro["width"] / 2 + pocket["room"]
    x_a, x_b = x_tray - 0.05, x_end + 0.05  # The cross walls' faces on the tray's walls
    out = _box(x_a - wall, x_b + wall, -half, half, top - t, top)
    for x in (x_a - wall, x_b):
        out = out.union(_box(x, x + wall, -half, half, low - t, top))
    (_, front), (_, rear) = velcro["patches"]
    trough = lambda points, y: cq.Workplane("XZ", origin=(0, y, 0)).polyline(points).close().extrude(2 * y)  # noqa: E731
    out = out.union(_box(x0 + 0.1, x_a, -inside - pocket["wall"], inside + pocket["wall"], low - t, top)).cut(_box(x0 - 1, x0 + front + pocket["room"], -inside, inside, low, top + 1))
    # Behind, the pocket, then down at 45 deg to the scoop's floor, and up again at 45 deg
    deep, x1, x_up = top - well["deep"], x0 + rear + pocket["room"], bay["hatch"][1] - 3.0
    corner = t * onp.tan(onp.pi / 8)  # By which a bend is ahead or behind on the outside
    x2, x3 = x1 + low - deep, x_up - well["deep"]
    out = out.union(trough([(x_b, top), (x_b, low - t), (x1 - corner, low - t), (x2 - corner, deep - t), (x3 + corner, deep - t), (x_up + 2**0.5 * t, top)], inside + pocket["wall"]))
    out = out.cut(trough([(x_b + wall, top + 1), (x_b + wall, low), (x1, low), (x2, deep), (x3, deep), (x_up + 1, top + 1)], inside))
    q = plug_shape(params).val().BoundingBox()
    out = out.cut(_box(q.xmin - well["notch"][0], q.xmin - 0.8, inside - 1, inside + 5, top - well["notch"][1], top + 1))
    out = out.union(antenna_eyes(params))
    n, bar = 3, 3.0  # Windows along, on each side of the middle
    long = (x_end - x_tray - bar * (n + 1)) / n
    for k in range(n):
        for side in (1, -1):
            a = x_tray + bar + k * (long + bar)
            out = out.cut(_box(a, a + long, *sorted((side * bar / 2, side * (half - wall - 1.5))), top - t - 1, top + 1))
    return out


def velcro_patches(params: dict) -> list:
    """From where to where [mm] behind the cell's front the hook and loop is that holds the design's cell: one too short to reach the second patch has the first alone."""
    return [q for q in velcro["patches"] if q[1] < float(hw.battery(params)["size"][0]) * MM]


def velcro_patch(params: dict) -> cq.Workplane:
    """The hook and loop under the cell [mm], engaged."""
    w, bay = velcro["width"], battery_bay(params)
    out = None
    for a, b in velcro_patches(params):
        one = _box(bay["x0"] + a, bay["x0"] + b, -w / 2, w / 2, bay["pocket"], bay["shelf"])
        out = one if out is None else out.union(one)
    return out


def plug_shape(params: dict) -> cq.Workplane:
    """The joined plugs of the cell's lead and the brick's [mm], where they lie in the scoop behind the cell."""
    (l, w, h), bay = plug["size"], battery_bay(params)
    z = bay["shelf"] - well["deep"]
    x = bay["hatch"][1] - 3.0 - well["deep"] - 0.3  # Against the foot of the scoop's rear slope
    return _box(x - l, x, -w / 2, w / 2, z, z + h)


def cell_tongue(params: dict) -> cq.Workplane:
    """The tongue of tape [mm] on top of the cell, free behind it: to pull the cell off its velcro by, from behind."""
    _, x1, _, z1 = avionics_layout(params)["battery"]
    t, w = hinge_tape["thickness"], 5.0
    return cq.Workplane("XZ", origin=(0, w, 0)).polyline([(x1 - 25, z1), (x1, z1), (x1, z1 - 6), (x1 + 5, z1 - 6), (x1 + 5, z1 - 6 + t), (x1 + t, z1 - 6 + t), (x1 + t, z1 + t), (x1 - 25, z1 + t)]).close().extrude(2 * w)


def lead_paths(params: dict) -> dict:
    """The paths [mm] of the brick's lead and of the cell's to the plugs between them."""
    q, lay = plug_shape(params).val().BoundingBox(), avionics_layout(params)
    z, (_, xb, zb, _), (_, xc, zc, hc) = (q.zmin + q.zmax) / 2, lay["brick"], lay["battery"]
    beside, notch, mid = velcro["width"] / 2 + pocket["room"] + pocket["wall"] + 1.5, zc - well["notch"][1] + cell_lead / 2 + 0.2, (zc + hc) / 2
    return dict(brick_lead=onp.array([(xb + 1.0, beside, zb + 3), (q.xmin - 6.5, beside, notch), (q.xmin - 4.2, beside - 1.0, notch), (q.xmin - 2.4, 4.0, notch), (q.xmin - 1.0, 2.0, z + 0.6), (q.xmin - 0.4, 1.0, z)]),
                cell_lead=onp.array([(xc + 0.9, 3.0, mid), (xc + 3.5, 3.0, mid), (q.xmax + 3.2, 2.5, q.zmax + 4.0), (q.xmax + 2.2, 1.5, z + 1.9), (q.xmax + 1.0, 1.0, z + 0.3), (q.xmax + 0.1, 1.0, z)]))


def margins(params: dict) -> list:
    """
    What the pod's layout stands: [dict(case, part, load [N or N mm], strength, margin)], the smallest margin first. `wing_mount.nose_strike` stops the airplane by its nose, and its cell sideways or upside down as fast; the cell's hook and loop, pulled
    straight off the shelf with all that it holds (a pull on the tongue, from one end, takes less).
    """
    from feather.cad import wing_mount
    from feather import design

    hit = wing_mount.nose_strike["speed"] ** 2 / 2 / wing_mount.nose_strike["stop"]  # [m/s^2], the mean
    dsn = design.make_design(params)
    m, mass, cell = dsn.mass_props, float(dsn.mass_props_TOGW.mass), hw.battery(params)
    ahead = sum(float(m[k].mass) for k in ("motor", "motor_bolts", "propeller"))
    push, areas = float(cell["mass"]) * hit, [(b - a) * velcro["width"] * 1e-2 for a, b in velcro_patches(params)]  # [cm^2]
    nose, rise = (mass - ahead) * hit, (geo.motor_z(params) - geo.boom_z(params)) * MM
    r, r_out = boom_radius(params, boom_front(params)), boom_radius(params, boom_front(params)) + clearance + wall
    at = geo.pod_levels(params)
    # The mount's web where the hole for the leads is: two flanges, the thrust's line between them
    upper = float(at["shelf"]) * MM - 1.2, float(at["shelf"]) * MM + 5.0
    lower = -r_out, r_out + 2.0
    top, low = sum(upper) / 2, sum(lower) / 2
    flange = nose * max((rise - low) / (top - low) / (upper[1] - upper[0]), (top - rise) / (top - low) / (lower[1] - lower[0])) / mount_web  # [MPa]
    pull, pulls = velcro["pull"] * sum(areas), velcro["pull"] * max(areas)
    beside = (hw.brick_size[1] * MM - velcro["width"]) / 2  # From the tray's wall to the pocket's
    (rib, out_to, deep), half = sleeve_rib, hw.brick_size[1] * MM / 2 + wall
    low_at = lambda y: tray + deep * (out_to - y) / out_to  # Of a rib and the floor over it, y from the boom's axis  # noqa: E731
    belly = (hw.brick_mass + float(cell["mass"])) * hit / 4  # On each of the four arms, at the tray's wall
    petg = petg_strength[1] * 1e-6  # The mount prints standing on its ring: these loads go across its layers
    rows = [
        ("nose first", "the web of the motor mount [MPa]", flange, petg), ("nose first", "the socket's front on the boom's end [MPa]", nose / (onp.pi * (r**2 - (geo.boom_diameters(params, 0.0)[1] * MM / 2) ** 2)), petg),
        ("nose first", "the boom in the socket, as the motor is above it [MPa]", 6 * nose * rise / (2 * r * mount_socket**2), petg),
        ("sideways", "the cell's hook and loop, in shear [N]", push, velcro["shear"] * sum(areas)), ("on its back", "the cell's hook and loop, pulled off [N]", push, pull),
        ("on its belly", "the ribs under the tray, beside the boom [MPa]", 6 * belly * (half - r_out) / (rib * low_at(r_out) ** 2), hw.lw_pla_strength * 1e-6),
        ("the cell pulled off", "the shelf's cross walls, bent between the tray's [MPa]", pulls / 2 * beside / (wall * (geo.pod_velcro * MM + shelf) ** 2 / 6), hw.lw_pla_strength * 1e-6),
        ("the cell pulled off", "the shelf's glue at the tray's four corners [MPa]", pull / (4 * wall * geo.pod_velcro * MM), hw.lw_pla_strength * 1e-6 / 2)]
    return sorted((dict(case=c, part=p, load=float(a), strength=float(b), margin=float(b / a)) for c, p, a, b in rows), key=lambda q: q["margin"])


def antenna_path(params: dict) -> onp.ndarray:
    """The antenna's path [mm], all inside the shell, whose plastic the radio's waves pass: from the brick's rear left corner to the left wall, and straight aft along it, `antenna["inside"]` within its outer surface: as far
    from the boom and the rods, the cell and the plugs as the pod allows."""
    x, z = avionics_layout(params)["brick"][1], geo.boom_z(params) * MM + antenna["up"]

    def at(x):
        c, a, b, e = shell_curves(params, x)
        return onp.array([x, antenna["inside"] - float(a * (1 - onp.abs((z - c) / b) ** e) ** (1 / e)), z])

    start = at(x + 2.5)
    end = at(start[0] + antenna["length"])
    for _ in range(5):  # Straight between them, `length` long
        end = at(start[0] + (antenna["length"] ** 2 - (end[1] - start[1]) ** 2) ** 0.5)
    return onp.array([start + [-2.0, 1.5, -1.2], start, end])


def antenna_way_out(params: dict) -> float:
    """How far behind the shell's front edge [mm] the antenna can come out on the left, should the range ask for it: just behind the brick."""
    return float(antenna_path(params)[1, 0]) + 5.0 - params["x_nose"] * MM


def antenna_eyes(params: dict) -> cq.Workplane:
    """Two fins [mm] on the left wall of the plugs' scoop, each with an eye at its end through which the antenna is threaded."""
    _, a, b = antenna_path(params)
    wall_, (t, hole, rim), top = velcro["width"] / 2 + pocket["room"] + pocket["wall"], antenna["eye"], battery_bay(params)["shelf"]
    x_rear = battery_bay(params)["hatch"][1] - 3.0 - well["deep"] - 1.0  # At the foot of the scoop's rear slope
    out = None
    for x in (a[0] + 3.0, x_rear):
        y, z = (a + (b - a) * (x - a[0]) / (b[0] - a[0]))[1:]
        fin = cq.Workplane("YZ", origin=(x - t, 0, 0)).polyline([(0.3 - wall_, top), (0.3 - wall_, z - rim / 2), (y, z - rim / 2), (y, z + rim / 2), (-wall_ - 1.5, top)]).close().extrude(t)
        fin = fin.union(_rod(x - t, x, y, z, rim / 2)).cut(_rod(x - t - 1, x + 1, y, z, hole / 2))
        out = fin if out is None else out.union(fin)
    return out


def avionics_mount(params: dict) -> cq.Workplane:
    """
    The avionics mount [mm], in LW-PLA: two walls with windows, as high as the brick, which carry the cell's shelf (`battery_shelf`); between them, at the front and ahead of the servos, whose pushrods' ends move
    under the brick, a floor beside the boom, level with its top, with the brick's foam tape on it, a rib under it, and a collar on the boom; the front one reaches to the motor mount's socket, which sets its place. It prints upside
    down, with supports under the collars alone, whose tops lie a little over the floor.
    """
    _, _, bz0, bz1 = avionics_layout(params)["brick"]
    x0, x1 = tray_range(params)
    x_rear = x1 - tail.servo_stroke / 2 - 0.5  # Of the rear floor
    floor, w = bz0 - brick_tape, hw.brick_size[1] * MM / 2 + wall
    z_boom, high = geo.boom_z(params) * MM, bz1 + geo.pod_shelf_gap * MM
    r_bore = boom_radius(params, x0) + clearance
    out = _box(x0, x1, -w, w, floor - tray, high).cut(_box(x0 - 1, x1 + 1, wall - w, w - wall, floor, high + 1))
    for a, b in ((x0 + sleeve_collar, x_rear - sleeve_collar), (x_rear, x1 + 1)):
        out = out.cut(_box(a, b, wall - w, w - wall, floor - 5, floor + 5))
    for a, b in ((x0 + 4, (x0 + x1) / 2 - 1.5), ((x0 + x1) / 2 + 1.5, x1 - 4)):  # Two windows in each side
        out = out.cut(_box(a, b, -30, 30, floor + 1.5, high - 2.0))
    thick, out_to, deep = sleeve_rib
    for a, b, x_rib in ((boom_front(params) + mount_socket, x0 + sleeve_collar, x0), (x_rear - sleeve_collar, x_rear, x_rear - thick)):
        rib = cq.Workplane("YZ", origin=(x_rib, 0, 0)).polyline([(-out_to, floor - 0.5), (out_to, floor - 0.5), (out_to, floor - tray), (0, floor - tray - deep), (-out_to, floor - tray)]).close().extrude(thick)
        out = out.union(rib).union(_rod(a, b, 0, z_boom, r_bore + wall))
    return out.cut(_boom_bore(params, boom_front(params), x1))


def shell_end(params: dict) -> float:
    """x [mm] where the pod's shell ends on the boom."""
    return float(geo.pod_xsecs(params)[-1].xyz_c[0]) * MM


def has_spar_tube(params: dict) -> bool:
    """Whether the wing's spar is a carbon tube (`geometry.spar_ends`), as on the designs before 2026-12-27, rather
    than the caps and web of `feather.constructions`."""
    from feather import constructions

    return params.get("wing_construction") not in constructions.CONSTRUCTIONS


def pod_parts(params: dict) -> dict:
    """The printed parts of the pod: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    from feather.cad import wing_mount

    return {
        "motor_plate": (motor_plate_part(params), petg_density),
        "motor_mount": (motor_mount(params), petg_density),
        "avionics_mount": (avionics_mount(params), hw.lw_pla_density),
        "battery_shelf": (battery_shelf(params), hw.lw_pla_density),
        "wing_mount": (wing_mount.mount(params), hw.lw_asa_density),
        **{k: (v, hw.lw_pla_density) for k, v in shell_halves(params).items()},
        "pod_tail_cone": (tail_cone(params), hw.lw_pla_density),
        "pod_hatch": (pod_hatch(params), hw.lw_pla_density),
    }


def _tube(start, end, r_out, r_in=0.0) -> cq.Shape:
    """A straight tube [mm] from `start` to `end` (points in mm)."""
    start, end = cq.Vector(*start), cq.Vector(*end)
    d = end - start
    solid = cq.Solid.makeCylinder(r_out, d.Length, start, d.normalized())
    if r_in > 0:
        solid = solid.cut(cq.Solid.makeCylinder(r_in, d.Length, start, d.normalized()))
    return solid


def boom_front(params: dict) -> float:
    """Where the boom starts [mm], in the motor mount's socket (`geometry.boom_front`)."""
    return (params["x_nose"] + geo.boom_front) * MM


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
    p, d = cq.Vector(x0, 0, geo.boom_z(params) * MM), cq.Vector(1, 0, 0)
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
    motor = _leaning(params, motor.cut(_motor_bolts(params).val()))
    x_prop, d_prop = (pin_x(params), blades.sizes(params)["propeller_diameter"] * MM) if params["folding_propeller"] else (x_nose + geo.propeller_x * MM, hw.propeller_diameter * MM)
    propeller = _leaning(params, _tube((x_prop - 0.25, 0, z_motor), (x_prop + 0.25, 0, z_motor), d_prop / 2))
    lay = avionics_layout(params)

    def box(x0, x1, z0, z1, width):
        return cq.Solid.makeBox(x1 - x0, width, z1 - z0, cq.Vector(x0, -width / 2, z0))

    return {
        "motor": motor,
        "propeller_disk": propeller,
        "brick": box(*lay["brick"], hw.brick_size[1] * MM),
        "battery": box(*lay["battery"], float(hw.battery(params)["size"][1]) * MM),
    }


def blade_sections(params: dict) -> onp.ndarray:
    """`blade_outline` for the design's propeller: as many [mm] from the pins at its shank, stretched beyond to the tip, and as much wider as its widest chord is; no thinner or thicker."""
    p = blades.sizes(params)
    out, pin, tip = onp.array(blade_outline, dtype=float), p["propeller_pins"] * MM, p["propeller_diameter"] * MM / 2
    shank, old_tip = out[0, 0] - blades.PIN * MM, blades.DEFAULTS["propeller_diameter"] * MM / 2
    out[:, 0] = pin + shank + (out[:, 0] - out[0, 0]) * (tip - pin - shank) / (old_tip - out[0, 0])
    out[1:, 1:3] *= p["propeller_chord"] / blades.DEFAULTS["propeller_chord"]
    return out


def blade_hinge(params: dict) -> float:
    """Of each blade's pin from the shaft's axis [mm]."""
    return float(blades.sizes(params)["propeller_pins"]) * MM


def _blade(params: dict) -> cq.Shape:
    """
    The right-hand folding blade [mm], open, along +y from its pin, the shaft along the boom's axis (`_leaning`): its root round the pin, and sections (`blade_sections`) set at the
    pitch's angle, atan(pitch / (2 pi r)), to the propeller's plane. Seen from behind the propeller turns clockwise: this blade's leading edge is
    down and forward, its hollow face aft.
    """
    _, z_m, _ = motor_axis(params)
    x_pin, hinge, sections, pitch = pin_x(params), blade_hinge(params), blade_sections(params), float(blades.sizes(params)["propeller_pitch"]) * MM
    wires = []
    for k, (r, le, te, thick) in enumerate(sections):
        beta = onp.arctan(pitch / (2 * onp.pi * r))
        airfoil = min(k / 3, 1.0)  # From an oval at the shank to a thin cambered section
        f = (1 - onp.cos(onp.linspace(0, onp.pi, 15))) / 2  # From the leading edge to the trailing one
        oval = onp.sqrt(4 * f * (1 - f))
        thin = 2.6 * onp.sqrt(f) - 1.6 * f - 1.0 * f**4 + 0.12 * f  # A round nose, thickest at a third, a trailing edge of 0.12 of it
        thin = thin / thin.max()
        t = thick / 2 * ((1 - airfoil) * oval + airfoil * thin)
        t[-1] = max(t[-1], 0.06 * thick, 0.055)  # (A molded blade's edge is no thinner)
        camber = airfoil * blade_camber * (le - te) * 4 * f * (1 - f)
        chordwise = le + f * (te - le)  # Along the chord, positive towards the leading edge

        def at(c, n):  # n: normal to the chord, forward
            return cq.Vector(x_pin - c * onp.sin(beta) - n * onp.cos(beta), r, z_m - c * onp.cos(beta) + n * onp.sin(beta))

        front, back = [at(c, n) for c, n in zip(chordwise, camber + t)], [at(c, n) for c, n in zip(chordwise, camber - t)]
        back[0] = front[0]
        wires.append(cq.Wire.assembleEdges([cq.Edge.makeSpline(front), cq.Edge.makeLine(front[-1], back[-1]), cq.Edge.makeSpline(back[::-1])]))
    width, r_root = blade_root
    eye = cq.Solid.makeCylinder(r_root, width, cq.Vector(x_pin, hinge, z_m - width / 2), cq.Vector(0, 0, 1))
    shank = cq.Solid.makeBox(2 * blade_shank, sections[0, 0] + 1.2 - hinge, width, cq.Vector(x_pin - blade_shank, hinge, z_m - width / 2))
    pin = cq.Solid.makeCylinder(blade_pin / 2, width + 2, cq.Vector(x_pin, hinge, z_m - width / 2 - 1), cq.Vector(0, 0, 1))
    return cq.Workplane().add(cq.Solid.makeLoft(wires, ruled=False)).union(cq.Workplane().add(eye.fuse(shank))).cut(cq.Workplane().add(pin)).val()


def pin_x(params: dict) -> float:
    """x [mm] of the blades' pins, along the shaft."""
    return params["x_nose"] * MM - geo.spinner_gap * MM - blade_pin_x


def fold_angle(params: dict, stopped: float = 0.0, blade: cq.Shape = None) -> float:
    """
    The angle [deg] between the shaft and a folded blade, where it lies on the shell (`blade_fold_clearance` off it), if the
    propeller stops with that blade `stopped` [deg] from level, on the right: 90 is on top, -90 under the belly, where a shaft that leans down brings it nearer.
    """
    _, z_m, _ = motor_axis(params)
    verts, _ = (_blade(params) if blade is None else blade).tessellate(0.1)
    q = onp.array([v.toTuple() for v in verts]) - [pin_x(params), blade_hinge(params), z_m]
    turn = onp.radians(stopped)

    def clear(angle):
        s, c = onp.sin(onp.radians(90 - angle)), onp.cos(onp.radians(90 - angle))
        x, y, z = q[:, 0] * c + q[:, 1] * s + pin_x(params), q[:, 1] * c - q[:, 0] * s + blade_hinge(params), q[:, 2]
        at = onp.stack([x, y * onp.cos(turn) - z * onp.sin(turn), y * onp.sin(turn) + z * onp.cos(turn) + z_m], axis=1)
        station, depth = shell_depth(params, shaft_points(params, at), blade_fold_clearance)
        return depth[station > params["x_nose"] * MM - 0.5].min(initial=2.0) >= 1

    low, high = -motor_lean(params), 60.0
    while high - low > 0.05:
        middle = (low + high) / 2
        low, high = (low, middle) if clear(middle) else (middle, high)
    return high


def folded_blades(params: dict, stopped: float = 0.0) -> dict:
    """The two blades [mm] as they lie in the glide, {name: shape} under their names in `parts` (which has them open): back along the
    shell, each as far as it lets it (`fold_angle`), with the propeller stopped `stopped` [deg] from level."""
    _, z_m, _ = motor_axis(params)
    blade, axis = _blade(params), (cq.Vector(0, 0, z_m), cq.Vector(1, 0, z_m))
    pin = cq.Vector(pin_x(params), blade_hinge(params), 0)
    back = [blade.rotate(pin, pin + cq.Vector(0, 0, 1), -(90 - fold_angle(params, stopped + 180 * k, blade))) for k in (0, 1)]
    return {f"propeller_blade_{k + 1}": _leaning(params, back[k].rotate(*axis, stopped + 180 * k)) for k in (0, 1)}


def _spinner_radius(params: dict, x: float) -> float:
    """Of the spinner's outside [mm] at `x`."""
    x_rim, L = params["x_nose"] * MM - geo.spinner_gap * MM, geo.spinner_length * MM
    return float(spinner_diameter / 2 * geo.spinner_profile(1 - (x_rim - x) / L))


def _spinner(params: dict, turn: float = 0.0) -> cq.Workplane:
    """
    The spinner, yoke and hub [mm], one print: a thin cone round the motor, holes in its nose for the cooling air, a hub from its tip to the motor's bell, and two plates across it,
    above and below the blades' roots, whose ends are the cheeks that hold the pins. Ahead of each root a block between the cheeks carries them while they print, and
    keeps the blade from swinging forward of the disc. `turn` [deg] of the cheeks about their blade (`yoke_turns`).
    """
    _, z_m, x_nose = motor_axis(params)
    L, R, lug, t = geo.spinner_length * MM, spinner_diameter / 2, yoke_cheek["radius"], yoke_cheek["thickness"]
    x_rim, x_bell, x_pin, hinge, half = x_nose - geo.spinner_gap * MM, x_nose - motor_can_length - yoke_bell_gap[2], pin_x(params), blade_hinge(params), blade_root[0] / 2 + yoke_cheek["play"]
    x_tip = x_rim - L

    def cone(radius, length):
        f = onp.linspace(0, 1, 9)
        pts = [cq.Vector(x_rim - length * (1 - v), float(radius * geo.spinner_profile(v)), 0) for v in f]
        edges = [cq.Edge.makeLine(cq.Vector(pts[0].x, 0, 0), pts[0]), cq.Edge.makeSpline(pts), cq.Edge.makeLine(pts[-1], cq.Vector(x_rim, 0, 0)),
                 cq.Edge.makeLine(cq.Vector(x_rim, 0, 0), cq.Vector(pts[0].x, 0, 0))]
        return cq.Workplane().add(cq.Solid.revolve(cq.Wire.assembleEdges(edges), [], 360, cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))).translate((0, 0, z_m))

    def slab(points, z0, z1):
        return cq.Workplane("XY", origin=(0, 0, z0)).polyline(points).close().extrude(z1 - z0)

    def both(right):
        """What is on the right, turned with its cheeks, and the same on the left."""
        right = right.rotate((x_pin, 0, z_m), (x_pin, 1, z_m), turn)
        return right, right.rotate((0, 0, z_m), (1, 0, z_m), 180)

    whole, groove = cone(R, L), cq.Solid.makeTorus(_spinner_radius(params, x_pin + blade_elastic["aft"]), blade_elastic["diameter"] / 2 + 0.03, cq.Vector(x_pin + blade_elastic["aft"], 0, z_m), cq.Vector(1, 0, 0))
    shell = whole.cut(cone(R - spinner_wall, L - spinner_wall)).cut(cq.Workplane().add(groove))  # The groove for the blades' elastic: half its thickness deep
    for r, a in spinner_holes["at"]:
        shell = shell.cut(_rod(x_tip - 1, x_bell + 2, r * onp.cos(onp.radians(a)), z_m + r * onp.sin(onp.radians(a)), spinner_holes["diameter"] / 2))
    ### Of the right half: a plate inside the cone; the cheek's round end outside it, and the rib that leads to it from the cone, deepest at the bell's corner, where the blade's pull bends the plate most
    x_plate, x_stop, r_bell = x_nose - motor_can_length - yoke_bell_gap[1], x_pin - blade_shank - yoke_stop, hw.motor_diameter * MM / 2 + yoke_bell_gap[0]
    x_rib, slope = x_tip + yoke_rib[0], _spinner_radius(params, x_tip + yoke_rib[0] + 0.05) - _spinner_radius(params, x_tip + yoke_rib[0] - 0.05)
    middle = onp.array([x_plate, _spinner_radius(params, x_plate) + yoke_rib[1]])
    to = onp.array([x_pin, hinge]) - middle
    a = onp.arctan2(to[1], to[0]) + onp.arcsin(lug / onp.hypot(*to))  # Of the line from there that touches the cheek's round end
    touch = onp.array([x_pin - lug * onp.sin(a), hinge + lug * onp.cos(a)])

    def rib(z0, z1):
        line = cq.Workplane("XY", origin=(0, 0, z0)).moveTo(x_rib, _spinner_radius(params, x_rib) - 0.02)
        return line.spline([tuple(middle), tuple(touch)], tangents=[(0.1, slope), (onp.cos(a), onp.sin(a))], includeCurrent=True).lineTo(x_pin, hinge).lineTo(x_pin, 7.0).lineTo(x_rib, 7.0).close().extrude(z1 - z0)

    halves = None
    for up in (1, -1):
        z0, z1 = sorted((z_m + up * half, z_m + up * (half + t)))
        plate = slab([(x_tip, -1), (x_pin, -1), (x_pin, R), (x_tip, R)], z0, z1).intersect(whole)
        plate = plate.union(rib(z0, z1)).union(cq.Workplane("XY", origin=(0, 0, z0)).center(x_pin, hinge).circle(lug).extrude(t))
        halves = plate if halves is None else halves.union(plate)
    block = rib(z_m - half - 0.01, z_m + half + 0.01).cut(_box(x_stop, x_rim, 0, 30, z_m - 10, z_m + 10)).cut(cone(R - spinner_wall, L - spinner_wall))
    floor = [(x_plate - yoke_floor, -1), (x_plate, -1), (x_plate, r_bell), (x_pin, r_bell), (x_pin, r_bell + yoke_floor), (x_plate - yoke_floor, r_bell + yoke_floor)]  # Round the bell, where the pull stretches the plates
    block = block.union(slab(floor, z_m - half - 0.01, z_m + half + 0.01).intersect(whole)).cut(cq.Workplane("XY", origin=(0, 0, z_m - 10)).center(x_pin, hinge).circle(blade_root[1] + 0.4).extrude(20))
    slot = _box(x_pin - blade_root[1] - 0.4, x_rim + 1, hinge - blade_root[1] - 1.0, 30, z_m - half, z_m + half)  # For the root, which swings in it
    hole = cq.Workplane("XY", origin=(0, 0, z_m - 10)).center(x_pin, hinge).circle(blade_pin / 2).extrude(20)
    body = shell
    for q in both(slot):
        body = body.cut(q)
    for q in both(halves.union(block)):
        body = body.union(q)
    bell = _rod(x_plate, x_rim + 1, 0, z_m, r_bell).faces("<X").edges().chamfer(yoke_corner)
    body = body.cut(bell).union(_rod(x_tip, x_bell, 0, z_m, prop_hub_radius))
    for q in both(hole):
        body = body.cut(q)
    x_shaft = x_nose - hw.motor_length * MM - 0.2
    return body.cut(_rod(x_shaft, x_bell + 1, 0, z_m, motor_shaft_diameter / 2 + prop_hub_fit)).cut(_rod(x_tip - 1, x_shaft + 0.1, 0, z_m, prop_hub_vent / 2))


def blade_elastic_paths(params: dict) -> dict:
    """
    The elastic thread [mm] that folds the blades: one loop round the spinner, half sunk in a groove behind the pins (`_spinner`), and round the front of each open blade's root, just outside its cheeks. Drawn where it
    lies on the spinner, above and below. The motor has no brake, and air alone does not do it: at 2.3 m/s it pushes a hanging blade back with some 0.06 N mm about its pin, and the blade's own weight holds it down with 0.15.
    """
    _, z_m, _ = motor_axis(params)
    x = pin_x(params) + blade_elastic["aft"]
    r = _spinner_radius(params, x)
    clear = onp.degrees(onp.arcsin((blade_root[0] / 2 + yoke_cheek["play"] + yoke_cheek["thickness"] + 0.5) / r))
    t = onp.radians(onp.linspace(clear, 180 - clear, 25))
    return {f"blade_elastic_{name}": shaft_points(params, onp.stack([0 * t + x, r * onp.cos(t), z_m + side * r * onp.sin(t)], axis=1)) for name, side in (("top", 1), ("bottom", -1))}


def elastic_moment(params: dict, back) -> onp.ndarray:
    """What the elastic turns each blade back with [N mm], `back` [deg] behind the disc (negative: ahead of it): the pull of its two strands between the front of the root, just outside the cheeks, and the groove."""
    a = onp.radians(onp.asarray(back, dtype=float))
    d, out = blade_shank + blade_elastic["diameter"] / 2, yoke_cheek["radius"] + 0.6  # Of the thread ahead of the blade's middle, and out from its pin
    x, y = out * onp.sin(a) - d * onp.cos(a), out * onp.cos(a) + d * onp.sin(a)  # Aft and out from the pin
    _, r = None, _spinner_radius(params, pin_x(params) + blade_elastic["aft"])
    z = blade_root[0] / 2 + yoke_cheek["play"] + yoke_cheek["thickness"] + 0.5
    to = onp.array([blade_elastic["aft"], (r**2 - z**2) ** 0.5 - blade_hinge(params), z])
    way = onp.stack([to[0] - x, to[1] - y, 0 * x + to[2] - blade_root[0] / 2])
    way = way / onp.linalg.norm(way, axis=0)
    return 2 * blade_elastic["pull"] * (y * way[0] - x * way[1])


def propeller(params: dict) -> dict:
    """
    The propeller's parts [mm], open (under power), the blades in the plane through the motor's axis and y:
    {name: (shape, mass [kg])}. A folding one (params["folding_propeller"]): two blades, their two pins, and the print that holds them on the
    shaft (`folded_blades` has them as in the glide); else the rigid GWS EP-5030, as one part.
    """
    _, z_motor, x_nose = motor_axis(params)
    x_bell = x_nose - motor_can_length
    if not params["folding_propeller"]:
        x_prop, r = x_nose + geo.propeller_x * MM, hw.propeller_diameter * MM / 2
        hub = _tube((x_prop - 3, 0, z_motor), (x_bell, 0, z_motor), 3.0)
        face = cq.Workplane("XY").polyline([(x_prop - 6, 2.5), (x_prop - 3.5, r), (x_prop + 3.5, r), (x_prop + 6, 2.5)]).close().extrude(1.2)
        face = face.translate((0, 0, z_motor - 0.6)).val()
        return {"propeller": (_leaning(params, cq.Compound.makeCompound([hub, face, face.mirror("XZ")])), hw.propeller_mass + hw.propeller_band_mass)}
    blade, yoke, pins = _blade(params), _spinner(params).val(), _blade_pins(params)
    each = float(hw.folding_blades_mass * blades.size(params)) / 2
    out = {
        "spinner_yoke": (yoke, petg_density * yoke.Volume() * 1e-9),
        "propeller_pins": (pins, tail.wire_density * pins.Volume() * 1e-9),
        "propeller_blade_1": (blade, each),
        "propeller_blade_2": (blade.rotate(cq.Vector(0, 0, z_motor), cq.Vector(1, 0, z_motor), 180), each),
    }
    return {k: (_leaning(params, shape), mass) for k, (shape, mass) in out.items()}


def _blade_pins(params: dict) -> cq.Shape:
    """The two pins [mm], flush with the cheeks."""
    _, z_m, _ = motor_axis(params)
    half, y = blade_root[0] / 2 + yoke_cheek["play"] + yoke_cheek["thickness"], blade_hinge(params)
    return cq.Compound.makeCompound([_tube((pin_x(params), side * y, z_m - half), (pin_x(params), side * y, z_m + half), blade_pin / 2) for side in (1, -1)])


def yoke_half() -> float:
    """From the middle of a blade's root to its cheek's outside [mm]."""
    return blade_root[0] / 2 + yoke_cheek["play"] + yoke_cheek["thickness"]


def in_inches(params: dict) -> tuple:
    """The folding propeller's diameter and pitch, as blades are sold."""
    return tuple(float(blades.sizes(params)[k]) / 0.0254 for k in ("propeller_diameter", "propeller_pitch"))


def blades_to_buy(params: dict) -> list:
    """Of `BLADES`: those of the design's size first, then the other choice; none, if it has another size."""
    at = next((q for q in BLADES if onp.allclose((q["diameter"], q["pitch"]), in_inches(params), rtol=0.01)), None)
    return [at, *(q for q in BLADES if q is not at)] if at else []


def propeller_margins(params: dict, dive_speed: float) -> dict:
    """
    What the print, its pins and its glue bear, by hand formulas: dict(rpm, pull [N], climb_rpm, climb_pull, rows=[dict(part, stress [Pa], strength, margin)], strike={part: grams}).
    The pull is a blade's at the fastest that the propeller turns: a fresh cell, full throttle, at the dive speed; in the climb it is about three quarters of that. It bends the channel round the bell (two
    plates, and the floor between them), whose arm is from the pins to the bell's front; the thin cone carries little. At the channel's corner `yoke_notch` times the formula's stress stands over 1 mm^3.
    `strike`: what at a blade's tip, across it in the disc, turns the glue loose, and what breaks a cheek, if the ground stops a blade.
    """
    from feather.analysis import mission

    at, t, half = blades.sizes(params), yoke_cheek["thickness"], blade_root[0] / 2 + yoke_cheek["play"]
    speeds = onp.array([dive_speed, 4.0])
    rpm = mission.powertrain(1.0, speeds, battery_voltage=hw.battery_voltage_full, battery_resistance=hw.battery(params)["resistance"], folding=blades.of(params))["rpm"]
    (r, front, rear, thick), tip = blade_sections(params).T, at["propeller_diameter"] / 2
    center = onp.trapezoid(r * (front - rear) * thick, r) / onp.trapezoid((front - rear) * thick, r) / MM
    P, climb = (float(hw.folding_blades_mass * blades.size(params)) / 2 * center * (rpm * onp.pi / 30) ** 2).tolist()

    def channel(depth, lever, outer=0.0):
        """The stress [MPa] at the inner edge of two plates `depth` deep, with the floor between them there and a block `outer` thick between them at the other edge, `lever` from the pins: (bent, stretched)."""
        pieces = [(w * h, y, w * h**3 / 12) for w, h, y in ((2 * t, depth, depth / 2), (2 * half, yoke_floor, yoke_floor / 2), (2 * half, outer, depth - outer / 2))]
        area = sum(A for A, _, _ in pieces)
        middle = sum(A * y for A, y, _ in pieces) / area
        return P * (lever + (0 if outer else middle)) * middle / sum(I + A * (y - middle) ** 2 for A, y, I in pieces), P / area

    x_nose = params["x_nose"] * MM
    r_bell, x_plate = hw.motor_diameter * MM / 2 + yoke_bell_gap[0], x_nose - motor_can_length - yoke_bell_gap[1]
    lever, ahead = pin_x(params) - x_plate, onp.linspace(0, x_plate - x_nose + (geo.spinner_gap + geo.spinner_length) * MM, 200)
    deep = float(ahead[[_spinner_radius(params, x_plate - v) > r_bell - yoke_corner for v in ahead]][-1])  # Of the plates ahead of the bell, at its corner
    bar, side = yoke_notch * sum(channel(deep, lever)), yoke_notch * channel(_spinner_radius(params, x_plate) + yoke_rib[1] - r_bell, lever - yoke_corner, yoke_rib[1] + spinner_wall)[0]
    glued = onp.pi * motor_shaft_diameter * (hw.motor_length * MM - motor_can_length - yoke_bell_gap[2])  # [mm^2]
    rows = [("the plates ahead of the bell, bent, along the layers", bar, petg_strength[0]),
            ("the plates beside the bell, bent, across the layers", side, petg_strength[1]),
            ("a cheek, torn out by its pin", P / 2 / (2 * t * (yoke_cheek["radius"] - blade_pin / 2)), petg_strength[0] / 2),
            ("a cheek's hole, pressed by its pin", P / 2 / (blade_pin * t), petg_strength[0]),
            ("a pin, bent", P / 2 * (t + half) / 2 / (onp.pi * blade_pin**3 / 32), pin_strength),
            ("the glue on the shaft, at the ESC's most current", 60 / (2 * onp.pi * hw.motor_kv) * hw.esc_current_max * 1e3 / (glued * motor_shaft_diameter / 2), hub_glue)]
    grams, out = 1e3 / hw.g, tip * MM - blade_hinge(params)
    return dict(rpm=float(rpm[0]), pull=P, climb_rpm=float(rpm[1]), climb_pull=climb, rows=[dict(part=k, stress=float(a) * 1e6, strength=b, margin=float(b / a / 1e6)) for k, a, b in rows],
                strike=dict(glue=grams * hub_glue * 1e-6 * glued * motor_shaft_diameter / 2 / (tip * MM), cheek=grams * yoke_twist / out))


def yoke_parts(params: dict) -> list:
    """The spinner for the second choice of blades (`BLADES`), its cheeks turned: printed with the first, and in the box for the bench test. Not in the airplane as it is drawn."""
    other = blades_to_buy(params)[1:]
    if not params["folding_propeller"] or not other:
        return []
    shape = _spinner(params, other[0]["turn"] - blades_to_buy(params)[0]["turn"]).val()
    return [SolidPart(name="spinner_flatter", group="jig_spinner", material="PETG", density=petg_density, shape=shape, mirrored_twin=False, frame="own", printed=True, print_placement=_bed(shape, X_UP),
                      label=f"as the spinner, its cheeks turned {abs(yoke_turns[1]):g} deg: for the {other[0]['name']} blades, if the bench test picks them; nose down")]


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


OVER = onp.diag([1.0, -1.0, -1.0])  # Upside down
X_UP = onp.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])  # Turns x into z: a part printed standing on its front face
LEANING = ("motor_plate", "motor_mount", "pod_shell_bottom", "pod_shell_top")  # Whose front face is square to the motor's shaft


def parts(params: dict) -> list:
    """
    Every part of the pod and boom, in the airplane's frame (geometry axes, mm), as `feather.cad.parts` types:
    the printed motor's plate and mount, avionics mount, wing mount and shell (each with its pose on the printer's bed), the
    boom, the motor and its bolts, the propeller, the brick (with its receiver, ESC and two linear servos), the
    battery with its shelf, its hook and loop and its plug, the wing's screws and block, and the wires (the battery's leads, with the
    mass `hardware.pod_mass` allows all of them). The pushrods are the tail's (`tail.pushrod_parts`).
    """
    from feather.cad import wing_mount

    printed = pod_parts(params)
    unlean = onp.asarray(geo.motor_turn(params)).T
    poses = {  # How each prints (judged): the motor mount and the shell standing on their front faces, the others
        # upright, as drawn
        "motor_plate": X_UP, "motor_mount": X_UP, "pod_shell_bottom": X_UP, "pod_shell_top": X_UP, "pod_tail_cone": X_UP, "avionics_mount": OVER, "battery_shelf": OVER, "wing_mount": onp.eye(3) if has_spar_tube(params) else X_UP, "pod_hatch": X_UP,
    }
    out = [
        SolidPart(name=k, group="printed", material="PETG" if density == petg_density else "LW-ASA" if k == "wing_mount" else "LW-PLA", density=density,
                  shape=shape, mirrored_twin=False, frame="airplane", printed=True,
                  print_placement=_bed(shape, poses[k] @ (unlean if k in LEANING else onp.eye(3))), label=k.replace("_", " "))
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
                  label=f"{hw.brick_name}, the brick, in the version with the 3-axis gyro (-G): receiver, 5 A ESC, two linear servos, gyro; sold with the motor as Buzzard Models' 4gram 1S PRO-BRICK"),
        SolidPart(name="battery", group="bought", material="LiPo", density=0, shape=bought["battery"],
                  mirrored_twin=False, frame="airplane", mass_override=float(cell["mass"]),
                  label=f"1S LiPo {float(cell['capacity']) / 3.6:.0f} mAh, "
                        + " x ".join(f"{float(v) * MM:.1f}" for v in cell["size"]) + " mm"),
    ]
    bought_blades = blades_to_buy(params)
    blade = f"{bought_blades[0]['name']} folding blades, 4 mm root, {bought_blades[0]['hole']:g} mm hole, of a pair" if bought_blades else "folding blades {:.3g} x {:.3g} in, 4 mm root, of a pair".format(
        *in_inches(params))
    labels = dict(propeller="GWS EP-5030", propeller_blade_1=blade, propeller_blade_2=blade, propeller_pins=f"spring steel wire {blade_pin:g} mm, cut to two pins of {2 * yoke_half():.1f} mm",
                  spinner_yoke=f"spinner, yoke and hub in one, solid PETG or ASA, {spinner_diameter:g} mm across, glued on the motor's shaft")
    for k, (shape, mass) in propeller(params).items():
        printed_, pins = k == "spinner_yoke", k == "propeller_pins"
        out.append(SolidPart(name=k, group="propeller", material="PETG" if printed_ else "steel" if pins else "bought", density=petg_density if printed_ else 0, shape=shape,
                             mirrored_twin=False, frame="airplane", mass_override=None if printed_ else mass, printed=printed_,
                             print_placement=_bed(shape, X_UP @ unlean) if printed_ else None, label=labels[k]))
    if has_spar_tube(params):
        return out
    out += wing_mount.parts(params)
    out.append(SolidPart(name="battery_velcro", group="fastening", material="hook and loop", density=velcro["density"], shape=velcro_patch(params), mirrored_twin=False, frame="airplane",
                         label="adhesive hook and loop, woven nylon, " + " and ".join(f"{b - a:.1f}" for a, b in velcro_patches(params)) + f" x {velcro['width']:g} mm: hook in the shelf's pockets, loop on each cell"))
    tape = f"clear tape {hinge_tape['thickness']:g} mm"
    for name, label in dict(hatch_hinge=f"{tape}, {hinge_tape['length']:g} x {hinge_tape['width']:g} mm: the hatch's hinge, along its left side", hatch_film=f"{tape}, smooth: stays on the shell under the hatch's tab",
                            hatch_tab=f"{tape}, {hatch_tab['width']:g} mm wide, its end folded over: shuts the hatch", cell_tongue=f"{tape}, 10 mm wide: to pull the cell by, one on each cell").items():
        out.append(SolidPart(name=name, group="fastening", material="tape", density=hinge_tape["density"], shape=cell_tongue(params) if name == "cell_tongue" else hatch_tapes(params)[name], mirrored_twin=False, frame="airplane", label=label))
    glass = belly_glass(params)
    area = glass.val().Volume() / belly_drawn
    out.append(SolidPart(name="belly_glass", group="fastening", material="glass", density=0, shape=glass, mirrored_twin=False, frame="airplane",
                         mass_override=sum(belly_ply.values()) * area * 1e-6, label=f"one ply of 25 g/m^2 glass in epoxy on the belly's outside, {area / 100:.0f} cm^2"))
    out.append(SolidPart(name="plate_screws", group="fastening", material="nylon", density=plate_screw["density"], shape=plate_screws(params), mirrored_twin=False,
                         frame="airplane", label=f"2 x M2 x {plate_screw['length']:g} nylon, pan head: the motor's plate to its mount"))
    out.append(SolidPart(name="shell_screws", group="fastening", material="nylon", density=shell_screw["density"], shape=shell_screws(params), mirrored_twin=False,
                         frame="airplane", label=f"2 x M2 x {shell_screw['length']:g} nylon, countersunk: the shell's top and its bottom"))
    if params["folding_propeller"]:
        out += [StockPart(name=k, group="fastening", material="elastic", stock=f"elastic thread {blade_elastic['diameter']:g} mm, one loop round both blades' roots", section=(blade_elastic["diameter"],),
                          density=blade_elastic["density"], path=path, mirrored_twin=False, frame="airplane", label="folds the blades") for k, path in blade_elastic_paths(params).items()]
    ### The wires: the brick's lead and the cell's to the plugs between them, which have the mass of all the model's wires, the motor's three leads with them
    # and the receiver's antenna, whose mass is the brick's
    out.append(SolidPart(name="battery_plug", group="bought", material="plug", density=0, shape=plug_shape(params), mirrored_twin=False, frame="airplane", mass_override=plug["mass"],
                         label=f"{plug_name} plug, male, for a lead of 22 AWG: soldered on the brick's lead in place of its own; drawn joined with the cell's"))
    paths, d = lead_paths(params), cell_lead
    length = sum(float(onp.sum(onp.linalg.norm(onp.diff(q, axis=0), axis=1))) for q in paths.values())
    for name, path in paths.items():
        out.append(StockPart(name=name, group="wiring", material="wire", stock="wires: the brick's and the cell's leads, the motor's 3",
                             section=(d,), density=(pod_wires_mass - plug["mass"]) / (onp.pi * d**2 / 4 * length * 1e-9), path=path, mirrored_twin=False,
                             frame="airplane", label="drawn as one; the mass is the model's allowance for all the wires"))
    out.append(StockPart(name="antenna", group="wiring", material="wire", stock="the receiver's own antenna", section=(antenna["diameter"],), density=1e-3,
                         path=antenna_path(params), mirrored_twin=False, frame="airplane", label="inside the shell, along its left wall, threaded through two eyes on the cell's shelf; its mass is in the brick's"))
    return out


def shim_parts(params: dict) -> list:
    """The motor's shims (`motor_shim`), one of each: printed, and in the box for the first flights. Not in the airplane as it is drawn, whose shaft leans by its mount alone."""
    if params.get("motor_down") is None:
        return []
    lay = onp.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # Its flat face down
    return [SolidPart(name=f"motor_shim_{lean:g}deg", group="jig_motor_shim", material="PETG", density=petg_density, shape=(shape := motor_shim(params, lean)).val(), mirrored_twin=False,
                      frame="own", printed=True, print_placement=_bed(shape, lay),
                      label=f"wedge of {lean:g} deg between the motor's plate and mount, {shim_least:g} to {shim_thickness(params, lean)[1]:.1f} mm thick, open for the leads, flat face down, 0.1 mm layers: for the first flights, only if she turns under power")
            for lean in shims]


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
