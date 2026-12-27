"""
CAD of Feather's V-tail: the two balsa panels, their printed horns, and the printed mount that holds them
on the boom.

Units: CadQuery works in millimeters, so every shape here is in mm, in geometry axes (see
`feather.geometry`: x aft, y right, z up, origin at the wing root leading edge) unless a function says
it is in the panel's own, flat frame. Parameters come in meters and degrees, as everywhere else.

Each panel is cut from 1 mm contest-grade balsa sheet (`hardware.vtail_sheet_thickness`) to the planform
`hardware.vtail_planform`, scaled by `geometry.vtail_scales`, and placed where `feather.geometry.make_vtail`
puts it, with the sheet's mid-plane on the aerodynamic surface at the root: root leading edge on the boom
axis, rotated by `vtail_incidence` about its span line and then by `vtail_dihedral`. (The model turns each
section about its own leading edge; a flat sheet turns as one, so its tip sits a few mm off the model's.) The
panel is cut in two along the hinge line, into the fixed part, with a root tab that is glued into the mount,
and the ruddervator; tape bridges the 0.2 mm gap between them on both faces. The hinge of a rigid surface must
be straight, so it is the straight line closest to `hardware.vtail_hinge_x_over_c` of the chord at the
measured stations; the ruddervator's leading edge is sanded to a V so that it swings +/- 25 deg. A horn
printed in PLA, glued on the ruddervator inside the V, takes the Spectra pull line; a torsion spring of 9 thou
music wire, Z-bent and CA-glued across the hinge, pulls the surface back, as in 2023 (docs/history/feather-2023.png).

The mount is a printed LW-PLA sleeve over the rear end of the boom with a socket for each panel's root tab
and a guide for the two pull lines at its front, doing the job of the 2023 "VTail Mount" (its STL is in the git history, CAD/STLs, before 2026-12-27).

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

from feather import geometry as geo
from feather import hardware as hw

MM = 1e3  # Millimeters per meter

### Panel, in mm. Balsa comes in sheets of stock thickness, so the thickness does not scale with the panel;
# nor do the hardware-driven sizes (horn, clearances).
hinge_gap = 0.2  # Between the fixed part and the ruddervator, bridged by the tape
bevel = 30.0  # Of each face of the V that the ruddervator's leading edge is sanded to, from the sheet's normal [deg]
travel = hw.ruddervator_travel  # Of each ruddervator, either way [deg]
gap = hw.ruddervator_gap * MM  # Clearance around moving parts, total
horn_thickness = 1.2  # Spanwise
horn_height = 7.0  # Above the panel's inner face
horn_hole_diameter = 1.0  # For the Spectra line
horn_hole_arm = 5.5  # Of the line, from the hinge axis, normal to the panel
horn_foot = (9.0, 5.0, 0.6)  # Chordwise, spanwise and thick: the face glued to the balsa

### Mount, in mm
mount_wall = hw.vtail_mount_wall * MM
mount_bore_clearance = hw.vtail_mount_bore_clearance * MM  # Radial, on the boom's outer diameter
slot_clearance = 0.2  # Of each socket on the sheet's thickness, total: a snug fit for a glued tab
tab_depth = hw.vtail_tab_depth * MM  # Of each panel's root tab, into its socket
tab_margin = 3.0  # From the root tab to the leading edge and to the hinge
guide_hole_diameter = 1.0
guide_length = 4.0


def printed_mass(part: cq.Workplane, density: float) -> float:
    """The mass [kg] of a part [mm] at a solid density [kg/m^3]: for a print, at 100 % infill."""
    return part.val().Volume() * 1e-9 * density


def panel_thickness(params: dict) -> float:
    """Of each V-tail panel [mm]: the balsa sheet's."""
    return params["vtail_sheet_thickness"] * MM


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
    """
    X of the hinge line [mm] at span station y [mm], in the panel's flat frame: the straight line of
    `geometry.vtail_hinge_fractions`, the least-squares line through `hardware.vtail_hinge_x_over_c` of the chord
    at the measured stations.
    """
    ys, x_le, chord = planform(params)
    # Through the straight line's points at the measured stations (geometry.vtail_hinge_fractions, the aerodynamic
    # model's): the fit is exact
    slope, x0 = np.polyfit(ys, x_le + geo.vtail_hinge_fractions() * chord, 1)
    return x0 + slope * np.asarray(y)


def bore_radius(params: dict) -> float:
    """Of the mount's bore over the rear end of the boom [mm]."""
    return geo.boom_diameters(params, 1.0)[0] / 2 * MM + mount_bore_clearance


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
    t, incidence, dihedral = panel_thickness(params), params["vtail_incidence"], params["vtail_dihedral"]
    ### The inner corner of the ruddervator's root trailing edge, at full travel into the V, in the flat frame
    x_hinge = float(hinge_x(params, 0.0))
    aft = chord[0] - x_hinge
    x = x_hinge + aft * np.cosd(travel) - t / 2 * np.sind(travel)
    z = aft * np.sind(travel) + t / 2 * np.cosd(travel)
    z = z * np.cosd(incidence) - x * np.sind(incidence)  # Negative incidence lifts the trailing edge into the V
    y_moving = max(y_fixed, (z * np.sind(dihedral) + gap) / np.cosd(dihedral))
    return y_tab, y_fixed, y_moving


def tab_x(params: dict) -> tuple:
    """The chordwise extent of the root tab [mm], in the panel's flat frame."""
    _, y_fixed, _ = root_stations(params)
    return tab_margin, float(hinge_x(params, y_fixed)) - tab_margin


def horn_station(params: dict) -> tuple:
    """Where the horn's foot starts on the ruddervator [mm], in the panel's flat frame: (x, y) of its center."""
    _, _, y_moving = root_stations(params)
    y = y_moving + gap + horn_foot[1] / 2
    return float(hinge_x(params, y)) + gap, y


def outlines(params: dict) -> dict:
    """
    The cut outlines of the right panel in its flat frame [mm], as closed polygons {name: [(x, y), ...]}:
    the fixed part with its root tab, and the ruddervator. Each runs along the hinge, half the gap from it.
    """
    ys, x_le, chord = planform(params)
    y_tab, y_fixed, y_moving = root_stations(params)
    x_tab = tab_x(params)
    h = lambda y: float(hinge_x(params, y))  # noqa: E731
    out = lambda y, x: [(float(np.interp(y, ys, x)), y)] + list(zip(x[ys > y], ys[ys > y]))  # noqa: E731
    x_te = x_le + chord
    fixed = (
        [(x_tab[0], y_tab), (x_tab[1], y_tab), (x_tab[1], y_fixed)]
        + [(h(y_fixed) - hinge_gap / 2, y_fixed), (h(ys[-1]) - hinge_gap / 2, ys[-1])]
        + out(y_fixed, x_le)[::-1]
        + [(x_tab[0], y_fixed)]
    )
    ruddervator = [(h(y_moving) + hinge_gap / 2, y_moving), (h(ys[-1]) + hinge_gap / 2, ys[-1])] + out(
        y_moving, x_te
    )[::-1]
    return {"fixed": fixed, "ruddervator": ruddervator}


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


def _deflect(part: cq.Workplane, params: dict, deflection: float) -> cq.Workplane:
    """Rotates a shape of the ruddervator [mm, flat frame] about the hinge axis, trailing edge toward +Z [deg]."""
    if deflection == 0:
        return part
    axis = [(float(hinge_x(params, y)), y, 0.0) for y in (0.0, 1.0)]
    return part.rotate(axis[0], axis[1], -deflection)


def vtail_panel_flat(params: dict, deflection: float = 0.0) -> cq.Workplane:
    """
    One (right) V-tail panel in its flat frame [mm]: X aft from the root leading edge, Y along the span from
    the boom axis, Z normal to the sheet, toward the inside of the V, with the mid-plane at Z = 0. A compound
    of two solids: the fixed part with its root tab, and the ruddervator, its leading edge sanded to a V,
    deflected `deflection` [deg] toward +Z. The left panel is its mirror image in Y.
    """
    t = panel_thickness(params)
    ys, _, _ = planform(params)
    _, _, y_moving = root_stations(params)
    plates = {k: cq.Workplane("XY").polyline(v).close().extrude(t / 2, both=True) for k, v in outlines(params).items()}

    ### Bevel: a V-groove in each face along the ruddervator's leading edge, leaving a 0.04 mm flat at the middle
    p0, p1 = ((float(hinge_x(params, y)) + hinge_gap / 2, y) for y in (y_moving - 1, ys[-1] + 1))
    z_root = 0.02
    half_width = (t / 2 + 0.1 - z_root) * np.tand(bevel)
    ruddervator = plates["ruddervator"]
    for sign in (1, -1):
        ruddervator = ruddervator.cut(_groove(p0, p1, sign * (t / 2 + 0.1), sign * z_root, half_width))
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
        .center(x0 + 1.5, horn_hole_arm)
        .circle(horn_hole_diameter / 2)
        .extrude(horn_thickness + 2)
    )
    return _deflect(foot.union(fin).cut(hole), params, deflection)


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


def vtail_panel(params: dict, side: int = 1, deflection: float = 0.0) -> cq.Workplane:
    """One V-tail panel in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_panel_flat(params, deflection), params, side)


def vtail_horn(params: dict, side: int = 1, deflection: float = 0.0) -> cq.Workplane:
    """One ruddervator's horn in geometry axes [mm]: right for side=1, left for side=-1."""
    return panel_to_geometry(vtail_horn_flat(params, deflection), params, side)


def vtail_mount(params: dict) -> cq.Workplane:
    """
    The V-tail mount in geometry axes [mm]: a sleeve over the rear end of the boom, closed at x_tail, with a
    socket for each panel's root tab (at the panel's dihedral and incidence) and a guide with one hole per
    pull line on top of its front end.
    """
    t = panel_thickness(params)
    r_bore = bore_radius(params)
    r_out = r_bore + mount_wall
    y_tab, y_fixed, _ = root_stations(params)
    x_tab = tab_x(params)
    _, _, chord = planform(params)
    x_le_root = (params["x_tail"] - geo.vtail_root_on_boom * chord[0] / MM) * MM
    x_tail = params["x_tail"] * MM
    z_boom = geo.boom_z * MM

    ### Sockets, in the panel's flat frame, then placed like the panels
    w = mount_wall
    slot_thickness = t + slot_clearance
    socket = (
        cq.Workplane("XY")
        .box(x_tab[1] - x_tab[0] + 2 * w, y_fixed + 2, slot_thickness + 2 * w, centered=(False, False, True))
        .translate((x_tab[0] - w, -2, 0))
    )
    slot = (
        cq.Workplane("XY")
        .box(x_tab[1] - x_tab[0] + gap, tab_depth + 1, slot_thickness, centered=(False, False, True))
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
    note = (
        f"Feather V-tail panel, right (left: turn over), 1:1 [mm], from {hw.vtail_sheet_thickness * MM:g} mm balsa"
    )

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
