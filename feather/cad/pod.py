"""
CAD of Feather's pod: the printed motor mount, avionics mount and wing mount on the front of the boom.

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

from feather import geometry as geo
from feather import hardware as hw
from feather.cad.tail import MM, printed_mass

pla_density = 1.24e3  # Solid PLA, for parts that must be stiff [kg/m^3] (NatureWorks Ingeo 4043D data sheet)

wall = 0.8  # Of sleeves and trays [mm]
clearance = 0.1  # Radial, of bores over the boom and the spar [mm]

### Motor mount [mm]
motor_axis_above_boom = 8.95  # Measured on the 2023 Motor Mount
motor_bolt_square = 6.3  # Side of the square of the 4 bolt holes (9.0 mm circle), measured
motor_bolt_hole = 2.2  # Measured
motor_shaft_hole = 3.5  # Measured
motor_plate = 1.2  # Thickness; 0.8 mm in 2023, in LW-PLA
motor_socket_length = geo.battery_slot_front * MM - motor_plate  # Of the boom socket behind the plate, to the slot

### Avionics mount [mm]
tray = geo.pod_tray * MM  # Floor under the brick, and roof over the battery
lip = 1.5  # Height of the rims that locate the brick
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


def motor_mount(params: dict) -> cq.Workplane:
    """
    The motor mount [mm], in PLA: a plate for the EX1103's four bolts, front face at x_nose, with the
    motor axis `motor_axis_above_boom` above the boom, a socket behind it for the front end of the boom,
    and a gusset between the two.
    """
    _, z_motor, x_nose = motor_axis(params)
    z_boom = geo.boom_z * MM
    r_bore = boom_radius(params, x_nose) + clearance
    r_socket = r_bore + wall
    r_plate = hw.motor_diameter * MM / 2 + 0.5
    plate = (
        cq.Workplane("YZ", origin=(x_nose, 0, 0))
        .pushPoints([(0, z_motor), (0, z_boom)])
        .circle(r_plate)  # The motor's footprint, and below it, the boom's
        .extrude(motor_plate)
    )
    plate = plate.intersect(_box(x_nose - 1, x_nose + motor_plate + 1, -r_plate, r_plate, z_boom - r_socket, z_motor + r_plate))
    socket = _rod(x_nose, x_nose + motor_plate + motor_socket_length, 0, z_boom, r_socket)
    gusset = (
        cq.Workplane("XZ", origin=(0, wall / 2, 0))
        .polyline(
            [
                (x_nose + motor_plate - 0.01, z_boom),
                (x_nose + motor_plate - 0.01, z_motor + r_plate - 2),
                (x_nose + motor_plate + motor_socket_length, z_boom),
            ]
        )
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
    shaft = _rod(x_nose - 1, x_nose + motor_plate + 1, 0, z_motor, motor_shaft_hole / 2)
    socket_bore = _rod(x_nose + motor_plate, x_nose + motor_plate + motor_socket_length + 1, 0, z_boom, r_bore)
    return plate.union(socket).union(gusset).cut(bolts).cut(shaft).cut(socket_bore)


def avionics_layout(params: dict) -> dict:
    """
    Where the brick and battery go [mm]: {"brick": (x0, x1, z0, z1), "battery": (x0, x1, z0, z1)}, the
    battery (the design's cell, `hardware.battery`) at the middle of its travel, with the same heights as in
    `feather.mass`.
    """
    x_nose = params["x_nose"] * MM
    z_boom = geo.boom_z * MM
    r = boom_radius(params, x_nose)
    L, _, H = (s * MM for s in hw.brick_size)
    l, _, h = (float(s) * MM for s in hw.battery(params)["size"])
    xb, xp = x_nose + geo.brick_x * MM, x_nose + float(geo.battery_x(params)) * MM
    z1 = z_boom - r - tray - clearance
    return {
        "brick": (xb - L / 2, xb + L / 2, z_boom + r + tray, z_boom + r + tray + H),
        "battery": (xp - l / 2, xp + l / 2, z1 - h, z1),
    }


def avionics_mount(params: dict) -> cq.Workplane:
    """
    The avionics mount [mm], in LW-PLA: a sleeve on the boom carrying a tray for the brick on top and,
    below, a slot in which the battery slides `battery_slide` either way to set the CG.
    """
    lay = avionics_layout(params)
    bx0, bx1, bz0, _ = lay["brick"]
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
    slot = slot.cut(_box(px0 + 4, px1 - 4, -yi + battery_window, yi - battery_window, zi0 - wall - 1, zi0 + 0.1))
    return sleeve.union(brick_tray).union(slot).cut(_boom_bore(params, x0, x1))


def _wing_lower_cutter(params: dict, side: int) -> cq.Workplane:
    """
    Everything above the lower surface of one half of the wing, from the root to its next cross-section
    [mm]: a ruled loft, as AeroSandbox lofts the wing, of the cross-sections' lower surfaces, each closed
    far above, in the planes in which AeroSandbox draws them (normal to the half's span).
    """
    wing = geo.make_wing(params)
    lower = geo.make_wing_airfoil(params).to_airfoil().lower_coordinates()
    lower = lower[np.argsort(lower[:, 0])]
    wires = []
    for i in (0, 1):
        xsec = wing.xsecs[i]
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
    sockets for the root ends of both spar tubes (`geometry.spar_ends`); and a rubber-band peg at the front
    and rear, through the ribs below the boom, to hold the wing down; and passages over the boom for the
    two pull lines. The wing's foam must be relieved
    around the spar sockets, which stand above the wing's lower surface.
    """
    c = params["wing_root_chord"] * MM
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
    return saddle.cut(bores).cut(lines).cut(_boom_bore(params, x0 - collar_length, x1 + collar_length))


def pod_parts(params: dict) -> dict:
    """The printed parts of the pod: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    return {
        "motor_mount": (motor_mount(params), pla_density),
        "avionics_mount": (avionics_mount(params), hw.lw_pla_density),
        "wing_mount": (wing_mount(params), hw.lw_pla_density),
    }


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
