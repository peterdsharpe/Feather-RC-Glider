"""
CAD of Feather's V-tail: the two printed LW-PLA panels and the printed mount that holds them on the boom.

Units: CadQuery works in millimeters, so every shape here is in mm, in geometry axes (see
`feather.geometry`: x aft, y right, z up, origin at the wing root leading edge) unless a function says
it is in the panel's own, flat frame. Parameters come in meters and degrees, as everywhere else.

Each panel is a flat plate with the planform `hardware.vtail_planform`, scaled by `geometry.vtail_scales`, placed where
`feather.geometry.make_vtail` puts it: root leading edge on the boom axis, rotated by `vtail_incidence`
about its span line and then by `vtail_dihedral`. A printed living hinge at `hardware.vtail_hinge_x_over_c`
splits off the ruddervator; it is a thin web between two V-grooves (the bevels) that close at +/- 25 deg
of travel. A printed horn inside the V takes the Spectra pull line; a torsion spring of 9 thou music wire,
Z-bent and CA-glued across the hinge, pulls the surface back, as in 2023 (CAD/feather.png).

The mount is a sleeve over the rear end of the boom with a socket for each panel's root tab and a guide
for the two pull lines at its front, doing the job of the 2023 "VTail Mount" (CAD/STLs).

Dimensions measured on the 2023 STLs (CAD/STLs, in mm):
    VTail panel: a tapered plate, 0.1 to 0.9 mm thick, 0.50 mm on average (4.18 cm^3 over 83 cm^2), which
        at 0.40 g/cm^3 makes the 4.26 g of `hardware.vtail_mass` for both panels with their horns. Here the
        plate is flat, 0.6 mm thick, for the same mass.
    VTail Mount: sleeve bore 5.1 mm, wall about 1.2 mm; linkage guide tube with a 2.5 mm bore on top.
"""

import sys
from pathlib import Path

import aerosandbox.numpy as np
import cadquery as cq

from feather import geometry as geo
from feather import hardware as hw

MM = 1e3  # Millimeters per meter

### Panel, in mm. The thickness scales with vtail_scale; the hardware-driven sizes (horn, clearances) do not.
panel_thickness_2023 = 0.6  # For the mass of the 2023 panels, which taper from 0.9 to 0.1 mm
hinge_web = 0.2  # Of the living hinge: one or two layers
travel = 25.0  # Of each ruddervator, either way [deg]
groove_angle = travel + 5  # Included angle of each V-groove: closes just past full travel [deg]
gap = 1.0  # Clearance around moving parts and in sockets, total
horn_thickness = 1.2  # Spanwise
horn_height = 7.0  # Above the panel's inner face
horn_hole_diameter = 1.0  # For the Spectra line
horn_hole_arm = 5.5  # Of the line, from the hinge axis, normal to the panel

### Mount, in mm
mount_wall = 0.8
mount_bore_clearance = 0.1  # Radial, on the boom's outer diameter
tab_depth = 3.0  # Of each panel's root tab, into its socket
tab_margin = 3.0  # From the root tab to the leading edge and to the hinge
guide_hole_diameter = 1.0
guide_length = 4.0


def printed_mass(part: cq.Workplane, density: float) -> float:
    """The mass [kg] of a printed part [mm] at a solid density [kg/m^3], as solid (100 % infill) extrusion."""
    return part.val().Volume() * 1e-9 * density


def panel_thickness(params: dict) -> float:
    """Of each V-tail panel [mm]: that of 2023, scaled with the panel."""
    return panel_thickness_2023 * params["vtail_scale"]


def planform(params: dict):
    """
    The planform of one panel in its own flat frame [mm]: X aft from the root leading edge, Y along the span.
    Returns (y, x_le, chord) at the measured stations of `hardware.vtail_planform`, scaled.
    """
    sx, sy = geo.vtail_scales(params)
    return (
        np.array(hw.vtail_planform["y_le"]) * sy * MM,
        np.array(hw.vtail_planform["x_le"]) * sx * MM,
        np.array(hw.vtail_planform["chord"]) * sx * MM,
    )


def hinge_x(params: dict, y):
    """X of the hinge line [mm] at span station y [mm], in the panel's flat frame."""
    ys, x_le, chord = planform(params)
    return np.interp(y, ys, x_le + hw.vtail_hinge_x_over_c * chord)


def bore_radius(params: dict) -> float:
    """Of the mount's bore over the rear end of the boom [mm]."""
    return hw.boom_outer_diameter_rear / 2 * MM + mount_bore_clearance


def root_stations(params: dict):
    """
    Where each panel starts, along its span from the boom axis [mm]: (y_tab, y_fixed, y_moving).

    The root tab runs from y_tab to y_fixed, in the socket; the fixed part of the panel starts at y_fixed;
    the ruddervator starts at y_moving, far enough out that, deflected `travel` degrees into the V, it
    clears the plane of symmetry (and so the other ruddervator) by `gap`.
    """
    y_tab = bore_radius(params) + mount_wall
    y_fixed = y_tab + tab_depth
    _, _, chord = planform(params)
    dihedral = params["vtail_dihedral"]
    reach = (1 - hw.vtail_hinge_x_over_c) * chord[0] * np.sind(travel) * np.sind(dihedral)
    y_moving = max(y_fixed, (reach + gap) / np.cosd(dihedral))
    return y_tab, y_fixed, y_moving


def _groove(p0, p1, z_face, z_root, half_width):
    """A prism of triangular section along the segment p0 -> p1 (in the XY plane), from z_face to z_root."""
    d = cq.Vector(p1[0] - p0[0], p1[1] - p0[1], 0)
    plane = cq.Plane(origin=(p0[0], p0[1], 0), xDir=(0, 0, 1), normal=d.normalized())
    return (
        cq.Workplane(plane)
        .polyline([(z_face, -half_width), (z_face, half_width), (z_root, 0)])
        .close()
        .extrude(d.Length)
    )


def vtail_panel_flat(params: dict) -> cq.Workplane:
    """
    One (right) V-tail panel in its flat print frame [mm]: X aft from the root leading edge, Y along the
    span from the boom axis, Z normal to the plate, toward the inside of the V. Includes the root tab, the
    living hinge, and the horn on the +Z face. The left panel is its mirror image in Y.
    """
    t = panel_thickness(params)
    ys, x_le, chord = planform(params)
    y_tab, y_fixed, y_moving = root_stations(params)

    outline = list(zip(x_le, ys)) + list(zip(x_le + chord, ys))[::-1]
    plate = cq.Workplane("XY").polyline(outline).close().extrude(t / 2, both=True)
    plate = plate.cut(  # The root, where the mount is
        cq.Workplane("XY").box(1e3, y_fixed, 2 * t, centered=(True, False, True))
    )
    x_hinge_root = float(np.min(hinge_x(params, np.linspace(0, y_moving, 10))))
    plate = plate.cut(  # Clearance for the ruddervator's root
        cq.Workplane("XY")
        .box(1e3, y_moving, 2 * t, centered=(False, False, True))
        .translate((x_hinge_root - gap / 2, 0, 0))
    )
    x_tab = (tab_margin, x_hinge_root - tab_margin)
    plate = plate.union(
        cq.Workplane("XY")
        .box(x_tab[1] - x_tab[0], y_fixed - y_tab + 0.01, t, centered=(False, False, True))
        .translate((x_tab[0], y_tab, 0))
    )

    ### Living hinge: a V-groove in each face, along the hinge line, leaving a thin web
    y_hinge = np.concatenate([[y_moving - 1], ys[(ys > y_moving)], [ys[-1] + 1]])
    x_hinge = hinge_x(params, y_hinge)
    half_width = (t - hinge_web) / 2 * np.tand(groove_angle / 2)
    for i in range(len(y_hinge) - 1):
        p0, p1 = (x_hinge[i], y_hinge[i]), (x_hinge[i + 1], y_hinge[i + 1])
        for sign in (1, -1):
            plate = plate.cut(
                _groove(p0, p1, sign * (t / 2 + 0.1), sign * hinge_web / 2, half_width + 0.1 * np.tand(groove_angle / 2))
            )

    ### Control horn, on the ruddervator, inside the V
    y_horn = y_moving + 2.0
    x_h = float(hinge_x(params, y_horn))
    horn = (
        cq.Workplane("XZ", origin=(0, y_horn + horn_thickness, 0))
        .polyline(
            [
                (x_h + gap, t / 2 - 0.01),
                (x_h + gap + 9.0, t / 2 - 0.01),
                (x_h + gap + 3.0, t / 2 + horn_height),
                (x_h + gap, t / 2 + horn_height),
            ]
        )
        .close()
        .extrude(horn_thickness)
    )
    hole = (
        cq.Workplane("XZ", origin=(0, y_horn + horn_thickness + 1, 0))
        .center(x_h + gap + 1.5, t / 2 + horn_hole_arm)
        .circle(horn_hole_diameter / 2)
        .extrude(horn_thickness + 2)
    )
    return plate.union(horn).cut(hole)


def panel_to_geometry(part: cq.Workplane, params: dict, side: int = 1) -> cq.Workplane:
    """
    Moves a shape from the right panel's flat frame to geometry axes [mm], as `geometry.make_vtail` places
    the panel: incidence about the span line (leading edge up for positive), then dihedral, then to the
    root leading edge. With side=-1, mirrors it to the left.
    """
    _, _, chord = planform(params)
    x_le_root = (params["x_tail"] - geo.vtail_root_on_boom * chord[0] / MM) * MM
    part = (
        part.rotate((0, 0, 0), (0, 1, 0), params["vtail_incidence"])
        .rotate((0, 0, 0), (1, 0, 0), params["vtail_dihedral"])
        .translate((x_le_root, 0, geo.boom_z * MM))
    )
    return part.mirror("XZ") if side < 0 else part


def vtail_panel(params: dict, side: int = 1) -> cq.Workplane:
    """One V-tail panel in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_panel_flat(params), params, side)


def vtail_mount(params: dict) -> cq.Workplane:
    """
    The V-tail mount in geometry axes [mm]: a sleeve over the rear end of the boom, closed at x_tail, with a
    socket for each panel's root tab (at the panel's dihedral and incidence) and a guide with one hole per
    pull line on top of its front end.
    """
    t = panel_thickness(params)
    r_bore = bore_radius(params)
    r_out = r_bore + mount_wall
    y_tab, y_fixed, y_moving = root_stations(params)
    x_hinge_root = float(np.min(hinge_x(params, np.linspace(0, y_moving, 10))))
    x_tab = (tab_margin, x_hinge_root - tab_margin)
    _, _, chord = planform(params)
    x_le_root = (params["x_tail"] - geo.vtail_root_on_boom * chord[0] / MM) * MM
    x_tail = params["x_tail"] * MM
    z_boom = geo.boom_z * MM

    ### Sockets, in the panel's flat frame, then placed like the panels
    w = mount_wall
    socket = (
        cq.Workplane("XY")
        .box(x_tab[1] - x_tab[0] + 2 * w, y_fixed + 2, t + 2 * w, centered=(False, False, True))
        .translate((x_tab[0] - w, -2, 0))
    )
    slot = (
        cq.Workplane("XY")
        .box(x_tab[1] - x_tab[0] + gap, tab_depth + 1, t + gap / 2, centered=(False, False, True))
        .translate((x_tab[0] - gap / 2, y_tab, 0))
    )

    x_front = x_le_root + x_tab[0] - w
    sleeve = (
        cq.Workplane("YZ", origin=(x_front, 0, z_boom)).circle(r_out).extrude(x_tail + w - x_front)
    )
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
    bore = cq.Workplane("YZ", origin=(x_front - 1, 0, z_boom)).circle(r_bore).extrude(x_tail - x_front + 1)
    guide_holes = (
        cq.Workplane("YZ", origin=(x_front - 1, 0, z_boom + r_out + 0.3))
        .pushPoints([(s * (guide_hole_diameter / 2 + 0.5), 0) for s in (1, -1)])
        .circle(guide_hole_diameter / 2)
        .extrude(guide_length + 2)
    )
    return mount.cut(bore).cut(guide_holes)


def vtail_parts(params: dict) -> dict:
    """The printed parts of the tail: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    return {
        "vtail_panel_right": (vtail_panel(params, 1), hw.lw_pla_density),
        "vtail_panel_left": (vtail_panel(params, -1), hw.lw_pla_density),
        "vtail_mount": (vtail_mount(params), hw.lw_pla_density),
    }


def main(path: str = "designs/design_2023.json", out_dir: Path = Path("build/cad/parts")):
    from feather import design

    params = design.load_params(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = vtail_panel_flat(params)
    cq.exporters.export(flat, str(out_dir / "vtail_panel_right.stl"))
    cq.exporters.export(flat.mirror("XZ"), str(out_dir / "vtail_panel_left.stl"))
    cq.exporters.export(vtail_mount(params), str(out_dir / "vtail_mount.stl"))
    total = 0
    for name, (part, density) in vtail_parts(params).items():
        m = printed_mass(part, density)
        total += m
        print(f"{name:20s} {part.val().Volume() / 1e3:6.2f} cm^3  {m * 1e3:5.2f} g")
    print(f"{'total':20s} {'':11s} {total * 1e3:5.2f} g  (model: hardware.vtail_mass x scale^2 = "
          f"{hw.vtail_mass * params['vtail_scale'] ** 2 * 1e3:.2f} g for the panels)")


if __name__ == "__main__":
    main(*sys.argv[1:2])
