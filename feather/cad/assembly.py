"""
CAD of the whole of Feather, in geometry axes (see `feather.geometry`) and millimeters: the wing's outer
surface (from AeroSandbox), its spar, the boom, the motor, brick and battery, the propeller's disk, the
balsa V-tail panels, and every printed part of `feather.cad.pod` and `feather.cad.tail`.

    uv run --no-sync python -m feather.cad.assembly [path/to/design.json]

writes build/cad/feather.step (the assembly), build/cad/parts/*.stl (each printed part, the horns standing
on their feet, as printed), and build/cad/masses.txt (the parts' masses, against the mass model's).
"""

import sys
from pathlib import Path

import aerosandbox as asb
import cadquery as cq

from feather import geometry as geo
from feather import hardware as hw
from feather.cad import pod, tail
from feather.cad.tail import MM, printed_mass

### Colors: gray for bought parts and context, one saturated color for what is printed
context = cq.Color(0.6, 0.6, 0.6)
carbon = cq.Color(0.2, 0.2, 0.2)
printed = cq.Color(0.85, 0.35, 0.1)
balsa = cq.Color(0.9, 0.8, 0.6)


def printed_parts(params: dict) -> dict:
    """Every printed part: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    return {**pod.pod_parts(params), **tail.vtail_parts(params)}


def _tube(start, end, r_out, r_in=0.0):
    """A straight tube [mm] from `start` to `end` (points in mm)."""
    start, end = cq.Vector(*start), cq.Vector(*end)
    d = end - start
    solid = cq.Solid.makeCylinder(r_out, d.Length, start, d.normalized())
    if r_in > 0:
        solid = solid.cut(cq.Solid.makeCylinder(r_in, d.Length, start, d.normalized()))
    return solid


def boom(params: dict) -> cq.Shape:
    """The tapered carbon boom [mm], from the motor mount's plate to x_tail."""
    x0 = params["x_nose"] * MM + pod.motor_plate
    x1 = params["x_tail"] * MM
    p, d = cq.Vector(x0, 0, geo.boom_z * MM), cq.Vector(1, 0, 0)
    r = lambda dia: dia * MM / 2  # noqa: E731
    (outer_front, inner_front), (outer_rear, inner_rear) = (geo.boom_diameters(params, a) for a in (0.0, 1.0))
    outer = cq.Solid.makeCone(r(outer_front), r(outer_rear), x1 - x0, p, d)
    inner = cq.Solid.makeCone(r(inner_front), r(inner_rear), x1 - x0, p, d)
    return outer.cut(inner)


def wing(params: dict) -> cq.Shape:
    """Both halves of the wing's foam core [mm], lofted by AeroSandbox from `geometry.make_wing`."""
    assembly = asb.Airplane(wings=[geo.make_wing(params)]).generate_cadquery_geometry()
    return assembly.toCompound()


def spar(params: dict) -> cq.Shape:
    """Both halves of the spar tube [mm], from `geometry.spar_ends`."""
    root, end = ([float(v) * MM for v in p] for p in geo.spar_ends(params))
    D = params["spar_diameters"][0]  # One straight tube, the root's
    r_out = D * MM / 2
    r_in = (D - 2 * min(hw.spar_wall, D / 4)) * MM / 2
    return cq.Compound.makeCompound(
        [_tube(root, end, r_out, r_in), _tube(root, [end[0], -end[1], end[2]], r_out, r_in)]
    )


def bought_parts(params: dict) -> dict:
    """The motor, propeller disk, brick and battery [mm], as simple solids where they sit."""
    _, z_motor, x_nose = pod.motor_axis(params)
    r_can = hw.motor_diameter * MM / 2
    can_length = 11.0  # Of the EX1103's can; the shaft makes up the rest of `hardware.motor_length`
    motor = _tube((x_nose - can_length, 0, z_motor), (x_nose, 0, z_motor), r_can).fuse(
        _tube((x_nose - hw.motor_length * MM, 0, z_motor), (x_nose, 0, z_motor), 0.75)
    )
    x_prop = x_nose + geo.propeller_x * MM
    propeller = _tube((x_prop - 0.25, 0, z_motor), (x_prop + 0.25, 0, z_motor), hw.propeller_diameter * MM / 2)
    lay = pod.avionics_layout(params)

    def box(x0, x1, z0, z1, width):
        return cq.Solid.makeBox(x1 - x0, width, z1 - z0, cq.Vector(x0, -width / 2, z0))

    return {
        "motor": motor,
        "propeller_disk": propeller,
        "brick": box(*lay["brick"], hw.brick_size[1] * MM),
        "battery": box(*lay["battery"], hw.battery(params)["size"][1] * MM),
    }


def make_assembly(params: dict, parts: dict = None) -> cq.Assembly:
    """The whole airplane as a CadQuery assembly, in geometry axes [mm], with `parts` = `printed_parts(params)`."""
    parts = printed_parts(params) if parts is None else parts
    assembly = cq.Assembly(name="Feather")
    assembly.add(wing(params), name="wing", color=context)
    assembly.add(spar(params), name="spar", color=carbon)
    assembly.add(boom(params), name="boom", color=carbon)
    for name, shape in bought_parts(params).items():
        assembly.add(shape, name=name, color=context)
    for name, (part, _) in tail.vtail_panels(params).items():
        assembly.add(part.val(), name=name, color=balsa)
    for name, (part, _) in parts.items():
        assembly.add(part.val(), name=name, color=printed)
    return assembly


def mass_report(params: dict, parts: dict = None) -> str:
    """
    A table of the parts' masses [g], the printed ones at 100 % infill, with `parts` = `printed_parts(params)`;
    against the mass model's `pod_mass` and, for a balsa V-tail (`hardware.vtail_areal_density`), its panels
    and their fittings.
    """
    parts = printed_parts(params) if parts is None else parts
    panels = tail.vtail_panels(params)
    lines = [f"{'part':20s} {'volume [cm^3]':>14s} {'density [g/cm^3]':>17s} {'mass [g]':>9s}"]
    masses = {}
    for name, (part, density) in {**parts, **panels}.items():
        masses[name] = printed_mass(part, density)
        lines.append(f"{name:20s} {part.val().Volume() / 1e3:14.2f} {density / 1e3:17.2f} {masses[name] * 1e3:9.2f}")
    pod_total = sum(masses[k] for k in ("motor_mount", "avionics_mount", "wing_mount"))
    balsa = sum(masses[k] for k in panels)
    horns = masses["vtail_horn_right"] + masses["vtail_horn_left"]
    area = geo.make_vtail(params).area()
    sheet = hw.vtail_sheet_density * hw.vtail_sheet_thickness * area
    fittings = hw.vtail_areal_density * area - sheet
    lines += [
        "",
        f"Motor, avionics and wing mounts: {pod_total * 1e3:.2f} g; "
        f"the model's hardware.pod_mass: {hw.pod_mass * 1e3:.2f} g",
        f"V-tail balsa panels: {balsa * 1e3:.2f} g; the model's sheet (vtail_sheet_density x thickness x area): "
        f"{sheet * 1e3:.2f} g",
        f"V-tail horns: {horns * 1e3:.2f} g; the model's allowance for fittings: {fittings * 1e3:.2f} g, which also "
        "holds the tape hinges and glue (not drawn)",
        f"V-tail panels and horns: {(balsa + horns) * 1e3:.2f} g; the model's for a balsa tail "
        f"(hardware.vtail_areal_density x area): {(sheet + fittings) * 1e3:.2f} g",
        *(
            [
                f"  This design's mass model has another tail: {params['vtail_areal_density'] * area * 1e3:.2f} g "
                f"(vtail_areal_density {params['vtail_areal_density']:.4f} kg/m^2)"
            ]
            if abs(params["vtail_areal_density"] - hw.vtail_areal_density) > 1e-9
            else []
        ),
        f"V-tail mount: {masses['vtail_mount'] * 1e3:.2f} g; the model's (geometry.vtail_adapter): "
        f"{float(geo.vtail_adapter(params)['mass']) * 1e3:.2f} g",
    ]
    return "\n".join(lines)


def export(params: dict, out_dir: Path = Path("build/cad")) -> None:
    """Writes feather.step, parts/*.stl and masses.txt to `out_dir`."""
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = printed_parts(params)
    make_assembly(params, parts).export(str(out_dir / "feather.step"))
    for name, (part, _) in parts.items():
        if name.startswith("vtail_horn"):  # Standing on its foot, as printed
            part = tail.vtail_horn_flat(params)
            part = part.mirror("XZ") if name.endswith("left") else part
        cq.exporters.export(part, str(parts_dir / f"{name}.stl"))
    (out_dir / "masses.txt").write_text(mass_report(params, parts) + "\n")


def main(path: str = "designs/design_2023.json", out_dir: Path = Path("build/cad")):
    from feather import design

    params = design.load_params(path)
    export(params, out_dir)
    print((out_dir / "masses.txt").read_text())
    print(f"Wrote {out_dir / 'feather.step'} and {out_dir / 'parts'}/*.stl")


if __name__ == "__main__":
    main(*sys.argv[1:2])
