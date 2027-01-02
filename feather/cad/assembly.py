"""
The assembly of Feather's CAD: every part of every module of `feather.cad` (`feather.cad.parts` types), placed in
the airplane's frame (geometry axes, see `feather.geometry`) in millimeters, named and colored by group; and the
mass check of the fuselage and tail against the mass model (`feather.mass`).

`fuselage_parts(params)` is every part outside the wing: `pod.parts` (the pod, boom, motor, propeller, brick,
battery) and `tail.parts` (the V-tail's panels, skins, hinges, horns, adapter and its straps, the pushrods and their guides).

    python -m feather.cad.assembly [path/to/design.json] [out_dir]

writes out_dir/feather.step (the fuselage and tail, with the wing's outer surface as a placeholder),
out_dir/parts/*.stl (each printed part, on the bed as printed) and out_dir/masses.txt.
"""

import sys
import dataclasses
from pathlib import Path

import aerosandbox as asb
import cadquery as cq
import numpy as onp

from feather import design as dsn
from feather import geometry as geo
from feather import hardware as hw
from feather import mass as mass_model
from feather.cad import pod, tail
from feather.cad.parts import FlatPart, SolidPart, StockPart
from feather.cad.tail import MM

### Colors by group: gray for bought parts, dark for carbon, warm for wood, orange for prints
COLORS = {
    "printed": (0.85, 0.35, 0.1),
    "bought": (0.55, 0.55, 0.6),
    "propeller": (0.15, 0.15, 0.15),
    "boom": (0.2, 0.2, 0.2),
    "linkage": (0.9, 0.9, 0.2),
    "fastening": (0.75, 0.55, 0.3),
    "wiring": (0.8, 0.1, 0.1),
    "hinge": (0.6, 0.8, 0.9),
    "vtail_panel": (0.95, 0.85, 0.6),
    "vtail_skin": (0.8, 0.9, 0.8),
    "wing": (0.7, 0.7, 0.7),
    "spar_cap": (0.15, 0.15, 0.15),
    "rib": (0.9, 0.8, 0.6),
    "web": (0.85, 0.75, 0.55),
    "film": (0.8, 0.85, 1.0),
    "core": (0.6, 0.75, 0.95),
}
pod_wires_mass = pod.pod_wires_mass


def color(group: str) -> cq.Color:
    """The color of a group; one from its name's hash for a group not listed."""
    rgb = COLORS.get(group) or tuple(0.3 + 0.6 * ((hash(group) >> k) % 256) / 255 for k in (0, 8, 16))
    return cq.Color(*rgb)


def fuselage_parts(params: dict) -> list:
    """Every part outside the wing (`pod.parts` and `tail.parts`), in the airplane's frame [mm]."""
    return pod.parts(params) + tail.parts(params)


def printed_parts(params: dict) -> dict:
    """Every printed part of the pod and tail: {name: (shape in geometry axes [mm], density [kg/m^3])}."""
    return {**pod.pod_parts(params), **tail.vtail_parts(params)}


def boom(params: dict) -> cq.Shape:
    """The tapered carbon boom [mm] (`pod.boom`)."""
    return pod.boom(params)


def bought_parts(params: dict) -> dict:
    """The motor, propeller disk, brick and battery [mm], as simple solids where they sit (`pod.bought_shapes`)."""
    return pod.bought_shapes(params)


def wing(params: dict) -> cq.Shape:
    """Both halves of the wing's outer surface [mm], lofted by AeroSandbox from `geometry.make_wing`: a placeholder
    for the wing's own parts."""
    assembly = asb.Airplane(wings=[geo.make_wing(params)]).generate_cadquery_geometry()
    return assembly.toCompound()


def wing_placeholder(params: dict) -> SolidPart:
    """`wing` as a part, for an assembly of the fuselage and tail alone. No mass: the wing's lanes carry it."""
    return SolidPart(name="wing_placeholder", group="wing", material="placeholder", density=0.0, shape=wing(params),
                     mirrored_twin=False, frame="airplane", mass_override=0.0, label="The wing's outer surface")


##### Shapes of parts, in their frames


def move(shape: cq.Shape, m) -> cq.Shape:
    """`shape` moved by the 4 x 4 `m` [mm]: a rotation and translation, or with a reflection (det < 0)."""
    return pod._transformed(shape, m)


def flat_shape(part: FlatPart) -> cq.Shape:
    """A FlatPart's sheet [mm]: its outline less its holes, from w = 0 to its thickness, placed by `placement`; its edges square, or at its `slant`."""
    def wire(points):
        return cq.Wire.makePolygon([cq.Vector(float(u), float(v), 0) for u, v in points], close=True)

    face = cq.Face.makeFromWires(wire(part.outline), [wire(h) for h in part.holes])
    if part.slant is None:
        solid = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, part.thickness))
    else:
        solid = cq.Solid.extrudeLinear(face.moved(cq.Location(cq.Vector(0, 0, part.thickness))), cq.Vector(*map(float, part.slant), -part.thickness))
    return solid if part.placement is None else move(solid, part.placement)


def _bends(points, tol: float = 0.01) -> onp.ndarray:
    """The indices of the rows of a polyline (N, k) [mm] that keep it within `tol` of itself (Douglas-Peucker): a strip along an airfoil has hundreds."""
    keep, spans = {0, len(points) - 1}, [(0, len(points) - 1)]
    while spans:
        a, c = spans.pop()
        if c - a < 2:
            continue
        e, r = points[c] - points[a], points[a + 1:c] - points[a]
        off = onp.linalg.norm(r - onp.clip(r @ e / max(e @ e, 1e-12), 0, 1)[:, None] * e, axis=1)
        k = int(onp.argmax(off))
        if off[k] > tol:
            keep.add(a + 1 + k)
            spans += [(a, a + 1 + k), (a + 1 + k, c)]
    return onp.array(sorted(keep))


def stock_rings(part: StockPart, tolerance: float = 0.01, sides: int = 24) -> tuple:
    """A StockPart's outline (M, 3) [mm] at each bend of its path, to `tolerance`, in the plane that halves the bend, as its pieces are mitred; a round as a prism of `sides` and as much
    area; and whether the path is a loop, as a rubber band's, whose last ring is its first."""
    path = onp.asarray(part.path, dtype=float)
    keep = onp.append(True, onp.linalg.norm(onp.diff(path, axis=0), axis=1) > 1e-6)  # No point twice
    keep[-1] = True
    heights = onp.full(len(path), part.section[-1]) if part.heights is None else onp.asarray(part.heights, dtype=float)
    ups = onp.tile([0.0, 0.0, 1.0], (len(path), 1)) if part.up is None else onp.asarray(part.up, dtype=float)
    path, heights, ups = path[keep], heights[keep], ups[keep]
    some = _bends(onp.hstack([path, heights[:, None], 5 * ups]), tolerance)
    path, heights, ups = path[some], heights[some], ups[some]
    steps = onp.diff(path, axis=0)
    steps /= onp.linalg.norm(steps, axis=1, keepdims=True)
    loop = onp.linalg.norm(path[-1] - path[0]) < 1e-6
    before, after = onp.vstack([steps[-1:] if loop else steps[:1], steps]), onp.vstack([steps, steps[:1] if loop else steps[-1:]])
    cut = before + after  # The normals of the planes that the pieces meet in
    turned_back = onp.linalg.norm(cut, axis=1) < 0.2
    cut[turned_back] = after[turned_back]
    if part.ends is not None:
        cut[[0, -1]] = part.ends
    rings, rings_up = [], onp.zeros(3)
    for k, (p, up, h) in enumerate(zip(path, ups, heights)):
        d = before[k]
        if onp.linalg.norm(onp.cross(up, d)) < 1e-6:  # Any normal there; the last one's, if it has one
            up = rings_up if k else onp.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else onp.array([0, 1.0, 0])
        up = up - (up @ d) * d
        up /= onp.linalg.norm(up)
        up = -up if k and up @ rings_up < 0 else up  # Half a turn leaves the section as it is, and the piece untwisted
        side = onp.cross(up, d)
        if len(part.section) == 1:
            angle = onp.linspace(0, 2 * onp.pi, sides, endpoint=False)
            ring = part.section[0] / 2 * onp.sqrt(2 * onp.pi / sides / onp.sin(2 * onp.pi / sides)) * (onp.cos(angle)[:, None] * side + onp.sin(angle)[:, None] * up)
        else:
            ring = onp.array([a * part.section[0] / 2 * side + b * h / 2 * up for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        ring = ring - onp.outer(ring @ cut[k] / (d @ cut[k]), d) if abs(d @ cut[k]) > 0.2 else ring
        rings.append(p + ring)
        # The section's height direction carried round the bend, for a path that turns onto it
        rings_up = up - (up @ after[k]) * after[k] if onp.linalg.norm(onp.cross(up, after[k])) > 1e-6 else -d
    if loop:
        rings[-1] = min((onp.roll(rings[0], k, axis=0) for k in (0, len(rings[0]) // 2)), key=lambda ring: onp.linalg.norm(ring - rings[-1]))
    return onp.array(rings), loop


def stock_shape(part: StockPart) -> cq.Shape:
    """A StockPart [mm]: its section (a round, or a rectangle whose height is along `up`) along its path, in one solid, mitred where the path bends (`stock_rings`); a loop in straight pieces."""
    path = onp.asarray(part.path, dtype=float)
    if len(part.section) == 1 and len(path) == 2:
        return cq.Solid.makeCylinder(part.section[0] / 2, float(onp.linalg.norm(path[1] - path[0])), cq.Vector(*path[0]), cq.Vector(*(path[1] - path[0])))
    if len(path) > 2 and onp.linalg.norm(path[-1] - path[0]) < 1e-6:  # A rubber band folds round its hooks: its strands, each square
        up = [None if part.up is None else onp.asarray(part.up)[[k, k]] for k in range(len(path) - 1)]
        return cq.Compound.makeCompound([stock_shape(dataclasses.replace(part, path=path[k:k + 2], up=up[k])) for k in range(len(path) - 1)])
    rings, _ = stock_rings(part)
    solid = cq.Solid.makeLoft([cq.Wire.makePolygon([cq.Vector(*q) for q in ring], close=True) for ring in rings], True)
    return solid if solid.Volume() > 0 else cq.Shape.cast(solid.wrapped.Reversed())  # (Some come inside out)


def part_shape(part) -> cq.Shape:
    """A part's shape [mm] in its frame, less what its `cut_by` takes."""
    if getattr(part, "cut_by", None) is not None:
        solids = part_shape(dataclasses.replace(part, cut_by=None)).cut(part.cut_by).Solids()
        solids = [s for s in solids if s.Volume() > 1e-3 * max(q.Volume() for q in solids)]  # No crumbs beside the cut
        return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
    if isinstance(part, FlatPart) and part.formed is not None:  # A sheet formed to the wing (`parts.FlatPart.formed`)
        from feather.cad import builtup

        return builtup.formed_shape(part)
    if isinstance(part, FlatPart):
        return flat_shape(part)
    if isinstance(part, StockPart):
        return stock_shape(part)
    return part.shape.val() if hasattr(part.shape, "val") else part.shape


def without_tabs(part: FlatPart) -> FlatPart:
    """A rib without its jig tabs, as it flies: cut along its `marks`."""
    outline = onp.asarray(part.outline, dtype=float)
    for mark in part.marks:
        tab = (outline[:, 0] > mark[0, 0] - 1e-6) & (outline[:, 0] < mark[-1, 0] + 1e-6) & (outline[:, 1] < onp.interp(outline[:, 0], *mark.T) - 1e-4)
        if tab.any() and not tab.all():
            start = int(onp.argmax(tab & ~onp.roll(tab, 1)))
            outline, tab = onp.roll(outline, -start, axis=0), onp.roll(tab, -start)
            outline = onp.vstack([mark, outline[~tab]])  # The outline runs counterclockwise, so aft along the lower edge
    return dataclasses.replace(part, outline=outline)


def placed(params: dict, part) -> list:
    """
    The part's instances in the airplane's frame [mm]: [(name, shape)]. A wing-half part goes on the right half,
    turned about the root's leading edge (the x axis) by the dihedral, and its mirrored twin on the left; an
    airplane-frame part stays as it is (with its twin mirrored, if it has one); a part in its own frame is not
    placed. The ribs fly without their jig tabs.
    """
    if part.frame == "own":
        return []
    shape = part_shape(without_tabs(part) if part.group == "rib" else part)
    if part.frame == "wing_half":
        shape = shape.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), params["wing_dihedral"])
    elif part.frame != "airplane":
        raise ValueError(f"{part.name}: unknown frame {part.frame!r}")
    out = [(part.name, shape)]
    if part.mirrored_twin:
        out.append((part.name + "_mirror", shape.mirror("XZ")))
    return out


def make_assembly(params: dict, parts: list = None) -> cq.Assembly:
    """
    The airplane as a CadQuery assembly [mm], in geometry axes: every part of `parts` (any lane's; by default the
    fuselage and tail, `fuselage_parts`, with the wing's outer surface as a placeholder), placed (`placed`), named
    by its name ("_mirror" on a left twin) and colored by its group.
    """
    parts = fuselage_parts(params) + [wing_placeholder(params)] if parts is None else parts
    assembly = cq.Assembly(name="Feather")
    names = set()
    for part in parts:
        for name, shape in placed(params, part):
            if name in names:
                raise ValueError(f"Two parts named {name!r}")
            names.add(name)
            assembly.add(shape, name=name, color=color(part.group))
    return assembly


def write_step(assembly: cq.Assembly, path: Path) -> Path:
    """Writes the assembly as STEP [mm]: each part a named, colored solid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assembly.export(str(path), exportType="STEP", write_pcurves=False)  # Curves on surfaces that every reader works out itself: half the file
    return path


def write_stls(parts: list, out_dir: Path) -> list:
    """Writes each printed part as STL [mm], on the bed as printed (its `print_placement`); returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for part in parts:
        if isinstance(part, SolidPart) and part.printed:
            shape = part_shape(part)
            shape = shape if part.print_placement is None else move(shape, part.print_placement)
            paths.append(out_dir / f"{part.name}.stl")
            cq.exporters.export(cq.Workplane().add(shape), str(paths[-1]))
    return paths


##### Mass check


def model_masses(params: dict) -> dict:
    """The mass model's items [kg] (`feather.mass.make_mass_props`), by name."""
    props = mass_model.make_mass_props(params, geo.make_airplane(params), dsn.wing_structure_of(params))
    return {k: float(v.mass) for k, v in props.items()}


def mass_check(params: dict, parts: list = None) -> list:
    """
    The fuselage's and tail's CAD masses against the model's, group by group: [(group, CAD [kg], model [kg], note)].
    The model's V-tail (params["vtail_areal_density"] over both panels to the boom's axis) splits into its sheet
    (the core and skins, `hardware.vtail_cores` and `vtail_skins`) and the fittings (`vtail_fittings_areal_density`:
    the tape hinges and glue); its horns are in `hardware.pushrods_mass`, with the pushrods and guides.
    """
    parts = fuselage_parts(params) if parts is None else parts
    cad = {}
    for part in parts:
        cad[part.name] = part.mass() * part.quantity
    model = model_masses(params)

    def total(names):
        return sum(cad[n] for n in names if n in cad)

    def named(prefix):
        return [p.name for p in parts if p.name.startswith(prefix)]

    area = geo.make_vtail(params).area()  # Both panels, to the boom's axis [m^2]
    fittings = hw.vtail_fittings_areal_density * area
    mounts = ["motor_plate", "motor_mount", "avionics_mount", "battery_shelf", "wing_mount", "root_block"]
    wires = ["battery_plug", "brick_lead", "cell_lead"]
    propeller = [p.name for p in parts if p.group == "propeller"]
    a = tail.adapter(params)
    ### The sheet's area, the CAD's against the model's (both panels, mm^2), and where they differ: inside the sleeve's
    # radius, where the model's panels run to the boom's axis, and the rest (aft of the hinge inboard of the
    # ruddervator's root, cut away so that it swings clear; the hinge gap)
    sheet_area = sum(p.area() for p in parts if p.group == "vtail_panel")
    inside = 2 * a["tab_root"] * float(geo.vtail_root_chord(params, a["tab_root"] / MM / 2)) * MM
    missing = area * MM**2 - sheet_area
    sheet_note = (f"{sheet_area / 100:.1f} cm^2 of sheet against the model's {area * 1e4:.1f}: {inside / 100:.1f} inside "
                  f"the sleeve's radius ({a['tab_root']:.1f} mm), where the model's panels run to the boom's axis, "
                  f"{(missing - inside) / 100:.1f} aft of the hinge inboard of the ruddervators and in the hinge gap")
    shell_note = "with the lip between its halves, their tongues and pads, less the pushrods' holes" if any(p.name.startswith("pod_shell") for p in parts) else "no shell"
    rows = [
        ("motor, avionics and wing mounts, and the wing's block", total(mounts), model["pod"] - pod_wires_mass,
         "the model takes the 2023 design's prints, and what the pylon and the wing's block weigh over its saddle; "
         "it does not scale with the root chord or the boom"),
        ("wires and connectors", total(wires), pod_wires_mass if "brick_lead" in cad else 0.0, "the model's allowance"),
        ("wing's and shell's screws and inserts, the hatch's tape, hook and loop, belly's glass", total([p.name for p in parts if p.group == "fastening"]), 0.0,
         "the model has them in its glue"),
        ("pod shell and hatch", total(["pod_shell_bottom", "pod_shell_top", "pod_tail_cone", "pod_hatch"]), model["pod_shell"], shell_note),
        ("boom", total(["boom"]), model["boom"], "from the motor mount's socket"),
        ("motor", total(["motor"]), model["motor"], "bought"),
        ("motor bolts", total(["motor_bolts"]), model["motor_bolts"], "bought"),
        ("propeller", total(propeller), model["propeller"], "bought blades, in proportion to their area, on a printed spinner; the model has its glue too"),
        ("brick", total(["brick"]), model["brick"], "bought"),
        ("battery", total(["battery"]), model["battery"], "bought"),
        ("V-tail sheet (core and skins)", total([p.name for p in parts if p.group in ("vtail_panel", "vtail_skin")]),
         model["vtail"] - fittings, sheet_note),
        ("V-tail tape hinges", total(named("vtail_hinge_tape")), fittings,
         "the model's allowance also holds the glue, which is not drawn"),
        ("tail adapter and its straps", total(["vtail_mount"]) + total(named("vtail_strap")), model["vtail_mount"],
         "geometry.vtail_adapter's mass takes the two fairing skins and the straps by their widths, and leaves out the ramp in front"),
        ("pushrods, their guides and horns", total(named("vtail_horn")) + total(named("pushrod")), model["linkages"],
         "model: hardware.pushrods_mass, with their glue; on the designs before 2026-12-27, hardware.linkages_mass, a 2023 estimate"),
    ]
    return rows


def balance_check(params: dict, parts: list = None) -> dict:
    """
    Where the CAD's parts outside the wing balance, against the mass model: {item of the model: (CAD [kg], its x [m], model [kg], its x [m])}, of "small parts" those screws, tapes and glass that the model has in
    its glue; and "shift", how far [m] the CG of the whole airplane would move if each item were where the CAD has it. What an item has beyond the CAD's drawn parts (glue, hinge tape) is taken where the model has it. The
    propeller is left out: the CAD draws it with its blades open, the model folded.
    """
    parts = fuselage_parts(params) if parts is None else parts
    props = mass_model.make_mass_props(params, geo.make_airplane(params), dsn.wing_structure_of(params))
    whole = mass_model.total(props)
    x_nose, x_mount = params["x_nose"], params["spar_x_over_c"] * params["wing_chords"][0] + hw.wing_mount_x_spar
    small = mass_model.point(hw.wing_screws_mass, x_mount, geo.boom_z(params)) + mass_model.point(hw.pod_fastenings_mass, x_nose + hw.pod_fastenings_x, geo.boom_z(params) + hw.pod_fastenings_z)

    def item(part):
        if part.group in ("vtail_panel", "vtail_skin", "hinge"):
            return "vtail"
        if part.group in ("boom", "vtail_strap", "fastening"):
            return dict(boom="boom", vtail_strap="vtail_mount", fastening="small parts")[part.group]
        for start, name in (("pod_", "pod_shell"), ("vtail_mount", "vtail_mount"), ("vtail_horn", "linkages"), ("pushrod", "linkages"), ("motor_bolts", "motor_bolts"), ("motor_", "pod"), ("avionics_mount", "pod"),
                            ("wing_mount", "pod"), ("root_block", "pod"), ("battery_shelf", "pod"), ("battery_plug", "pod"), ("brick_lead", "pod"), ("cell_lead", "pod"), ("antenna", "pod"), ("motor", "motor"), ("brick", "brick"), ("battery", "battery")):
            if part.name.startswith(start):
                return name
        return None

    drawn = {}
    for part in parts:
        if (name := item(part)) is None:
            continue
        for _, shape in placed(params, part):
            m, x = drawn.get(name, (0.0, 0.0))
            drawn[name] = (m + part.mass(), x + part.mass() * cq.Shape.centerOfMass(shape).x / MM)
    out, shift = {}, 0.0
    for name, (m, moment) in drawn.items():
        model = small if name == "small parts" else props[name]
        mass, x = float(model.mass), float(model.x_cg)
        out[name] = (m, moment / m, mass, x)
        shift += moment - m * float(whole.x_cg) - min(m, mass) * (x - float(whole.x_cg))
    out["shift"] = shift / float(whole.mass)
    return out


def mass_report(params: dict, parts: list = None) -> str:
    """`mass_check` as a table [g], the printed parts at 100 % infill, with each part's own mass after it."""
    parts = fuselage_parts(params) if parts is None else parts
    rows = mass_check(params, parts)
    lines = [f"{'group':34s} {'CAD [g]':>8s} {'model [g]':>10s} {'diff':>7s}  note"]
    for group, cad, model, note in rows:
        diff = f"{(cad / model - 1) * 100:+6.1f}%" if model > 0 else "   n/a"
        lines.append(f"{group:34s} {cad * 1e3:8.3f} {model * 1e3:10.3f} {diff}  {note}")
    cad_total, model_total = sum(r[1] for r in rows), sum(r[2] for r in rows)
    lines.append(f"{'total':34s} {cad_total * 1e3:8.3f} {model_total * 1e3:10.3f} {(cad_total / model_total - 1) * 100:+6.1f}%")
    lines += ["", f"{'part':34s} {'mass [g]':>8s}  material"]
    lines += [f"{p.name:34s} {p.mass() * p.quantity * 1e3:8.3f}  {p.material}" for p in parts]
    return "\n".join(lines)


def export(params: dict, out_dir: Path = Path("build/cad"), parts: list = None) -> Path:
    """Writes feather.step (`make_assembly`), parts/*.stl (`write_stls`) and masses.txt to `out_dir`, of `parts`
    (by default the fuselage and tail, with the wing as a placeholder); returns the STEP's path."""
    out_dir = Path(out_dir)
    fuselage = fuselage_parts(params) if parts is None else parts
    step = write_step(make_assembly(params, fuselage + ([wing_placeholder(params)] if parts is None else [])),
                      out_dir / "feather.step")
    write_stls(fuselage, out_dir / "parts")
    (out_dir / "masses.txt").write_text(mass_report(params, fuselage) + "\n")
    return step


def main(path: str = "designs/design_2023.json", out_dir: str = "build/cad"):
    params = dsn.load_params(path)
    step = export(params, Path(out_dir))
    print((Path(out_dir) / "masses.txt").read_text())
    print(f"Wrote {step} and {Path(out_dir) / 'parts'}/*.stl")


if __name__ == "__main__":
    main(*sys.argv[1:3])
