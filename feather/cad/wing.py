"""
CAD of the right half of Feather's wing: a foam core through its airfoil, ruled between the wing's stations as
`feather.geometry.make_wing` builds it, with a bore for the spar.

The half is built in its own plane, before the dihedral: x aft along the root chord, y outboard along the
surface, z up, with the origin at the root leading edge and the flat root face at y = 0 (the axes of
`feather.geometry`, unrotated). CAD units are millimeters, as in the 2023 STL files; `params` are in
meters, as everywhere else in `feather`.

Run `python -m feather.cad.wing [design.json]` to write build/cad/wing_half.step and .stl.
"""

import sys
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from feather import geometry as geo
from feather import hardware as hw
from feather.constructions import wing_lower_side

MM = 1e3  # Millimeters per meter

n_points = 60  # Points on each surface of each cross-section
te_thickness_min_default = 0.5  # Trailing-edge thickness below which foam does not fill the mold [mm]
spar_clearance = 0.2  # Diametral, between the spar and its bore or the hole in the mold [mm]
build_dir = Path("build/cad")


def stations(params: dict) -> np.ndarray:
    """Fractions of the half-span at which the loft has cross-sections, root to tip: the wing's stations,
    which hold the planform's breaks, so that a ruled loft between them is the wing's shape."""
    return np.asarray(geo.wing_stations(params), dtype=float)


def chord(params: dict, eta) -> np.ndarray:
    """The chord at fraction `eta` of the half-span [mm]."""
    return np.asarray(geo.wing_chords(params, eta), dtype=float).reshape(np.shape(eta)) * MM


def twist(params: dict, eta) -> np.ndarray:
    """The built-in twist at fraction `eta` of the half-span [deg, nose-up]."""
    return np.asarray(geo.wing_twists(params, eta), dtype=float).reshape(np.shape(eta))


def x_leading_edge(params: dict, eta) -> np.ndarray:
    """The leading edge's x at fraction `eta` of the half-span [mm] (`geometry.wing_leading_edge_x`)."""
    eta = np.asarray(eta, dtype=float)
    return np.asarray(geo.wing_leading_edge_x(params, chord(params, eta) / MM, eta), dtype=float) * MM


def x_trailing_edge(params: dict, eta) -> np.ndarray:
    """The trailing edge's x at fraction `eta` of the half-span, before the twist [mm]."""
    return x_leading_edge(params, eta) + chord(params, eta)


def section(params: dict, eta: float, te_thickness_min: float = te_thickness_min_default):
    """
    The airfoil at fraction `eta` of the half-span (the station's own, `geometry.wing_airfoil_at`), scaled and placed: returns (x, z_upper, z_lower) [mm],
    with x from the leading edge to the trailing edge (cosine-spaced) and both surfaces at the same x. Behind the spar of a wing with
    an open bottom the lower one is the ribs' lower edge (`constructions.wing_lower_side`).

    Where the airfoil is thinner than `te_thickness_min` [mm] (near the trailing edge, and most near the
    tip), both surfaces move apart about the camber line to make it that thick, so that the foam fills
    the mold there. This changes the volume by far less than 1%. The section turns by its built-in twist
    about the spar, as in `feather.geometry.make_wing`, and both surfaces are then resampled at the x of the
    turned chord line's points.
    """
    airfoil = geo.wing_airfoil_at(params, float(eta))
    x_over_c = (1 - np.cos(np.linspace(0, np.pi, n_points))) / 2
    x_over_c = np.union1d(x_over_c, wing_lower_side(params, eta, x_over_c)[1])
    c = float(chord(params, eta))
    z_upper = airfoil.upper_coordinates(x_over_c)[:, 1] * c
    z_lower = wing_lower_side(params, eta, x_over_c)[0] * c
    thicken = np.maximum(0, te_thickness_min - (z_upper - z_lower)) / 2
    thicken[0] = 0  # The leading edge stays a point
    thicken[x_over_c < 0.5] = 0  # Only the trailing edge is thin
    t = np.radians(float(twist(params, eta)))
    x_spar = float(geo.spar_x(params, eta)) * MM
    aft = (x_over_c - params["spar_x_over_c"]) * c  # Of the spar, along the chord

    def turned(z):  # Nose-up about the spar: (x, z) of the surface
        return x_spar + aft * np.cos(t) + z * np.sin(t), z * np.cos(t) - aft * np.sin(t)

    x = x_spar + aft * np.cos(t)
    (xu, zu), (xl, zl) = turned(z_upper + thicken), turned(z_lower - thicken)
    return x, np.interp(x, xu, zu), np.interp(x, xl, zl)


def _section_wire(params: dict, eta: float, te_thickness_min: float) -> cq.Wire:
    """A closed wire at y = eta * half-span: one spline round the leading edge, and a line across the trailing edge."""
    x, z_upper, z_lower = section(params, eta, te_thickness_min)
    y = eta * params["span"] / 2 * MM
    points = [cq.Vector(xi, y, zi) for xi, zi in zip(x[::-1], z_upper[::-1])] + [
        cq.Vector(xi, y, zi) for xi, zi in zip(x[1:], z_lower[1:])
    ]
    surface = cq.Edge.makeSpline(points)
    trailing_edge = cq.Edge.makeLine(points[-1], points[0])
    return cq.Wire.assembleEdges([surface, trailing_edge])


def spar_axis(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    The two ends of the spar's axis in the wing's own plane [mm], [x, y, z] each: at the x of
    `feather.geometry.spar_ends`, at their distance along the span, and at the local mid-thickness of
    the airfoil.
    """
    ends = []
    for point in geo.spar_ends(params):
        x = float(point[0]) * MM
        y = float(np.hypot(float(point[1]), float(point[2]))) * MM  # Along the span, undoing the dihedral
        ends.append(np.array([x, y, _mid_thickness(params, y, x)]))
    return ends[0], ends[1]


def _surfaces_at(params: dict, y: float, x):
    """The upper and lower surfaces' z at span station y and chordwise positions x [mm]."""
    xs, z_upper, z_lower = section(params, y / (params["span"] / 2 * MM))
    return np.interp(x, xs, z_upper), np.interp(x, xs, z_lower)


def _mid_thickness(params: dict, y: float, x: float) -> float:
    z_upper, z_lower = _surfaces_at(params, y, x)
    return float((z_upper + z_lower) / 2)


def spar_foam_cover(params: dict, n: int = 60) -> np.ndarray:
    """
    The thinnest foam between the spar and the wing's surface, at `n` stations along the spar [mm].

    At each station, the distance in the cross-section from the spar's axis to the upper and the lower
    surface (over the chord within one spar diameter), less the spar's radius.
    """
    root, end = spar_axis(params)
    radius = params["spar_diameters"][0] * MM / 2
    covers = []
    for t in np.linspace(0, 1, n):
        x_c, y, z_c = root + t * (end - root)
        x = np.linspace(x_c - 2 * radius, x_c + 2 * radius, 41)
        z_upper, z_lower = _surfaces_at(params, y, x)
        to_upper = np.min(np.hypot(x - x_c, z_upper - z_c))
        to_lower = np.min(np.hypot(x - x_c, z_lower - z_c))
        sign = 1 if np.interp(x_c, x, z_upper) > z_c > np.interp(x_c, x, z_lower) else -1
        covers.append(sign * min(to_upper, to_lower) - radius)
    return np.array(covers)


def check_spar_fits(params: dict) -> float:
    """
    Raises ValueError unless at least `hardware.spar_foam_cover` of foam surrounds the spar everywhere.
    Returns the thinnest cover [mm].
    """
    cover = spar_foam_cover(params)
    required = hw.spar_foam_cover * MM
    if cover.min() < required:
        root, end = spar_axis(params)
        where = np.linspace(root[1], end[1], len(cover))[np.argmin(cover)]
        raise ValueError(
            f"The spar does not fit in the wing: {cover.min():.2f} mm of foam covers it at "
            f"y = {where:.0f} mm from the root, and casting needs {required:.2f} mm. Thicken the "
            f"airfoil or move the spar (feather.geometry.spar_x_over_c, the spar_diameters)."
        )
    return float(cover.min())


def spar_solid(params: dict, diameter: float, extend_root: float = 0.0) -> cq.Solid:
    """A cylinder of `diameter` [mm] along the spar's axis, extended past the root face by `extend_root` [mm]."""
    root, end = spar_axis(params)
    direction = (end - root) / np.linalg.norm(end - root)
    start = root - direction * extend_root
    return cq.Solid.makeCylinder(
        diameter / 2,
        float(np.linalg.norm(end - start)),
        cq.Vector(*start),
        cq.Vector(*direction),
    )


def wing_half_solid(
    params: dict, te_thickness_min: float = te_thickness_min_default, spar_bore: bool = True
) -> cq.Solid:
    """
    The right half of the wing's foam core, in its own plane (before the dihedral; flat root face at y = 0)
    [mm].

    Ruled through the airfoil at the wing's stations (`stations`), as `feather.geometry.make_wing` builds it:
    straight edges between them, and the spar's line at `spar_x_over_c` of every chord. The
    trailing edge is at least `te_thickness_min` [mm] thick (see `section`). With `spar_bore`, a straight
    bore for the 3 mm spar runs from the root face to the spar's end (see `spar_axis`), after checking
    that enough foam covers it (see `check_spar_fits`).
    """
    wires = [_section_wire(params, eta, te_thickness_min) for eta in stations(params)]
    solid = cq.Solid.makeLoft(wires, ruled=True)
    if spar_bore:
        check_spar_fits(params)
        bore = spar_solid(params, params["spar_diameters"][0] * MM, extend_root=1.0)
        solid = solid.cut(bore).Solids()[0]
    return solid


def volume(shape: cq.Shape) -> float:
    """
    The volume of `shape` [mm^3], integrated to a relative error of 1e-7.

    CadQuery's `Shape.Volume()` integrates B-spline faces with a fixed, coarse rule, which is 30% off on
    the lofted wing; this asks OpenCASCADE for an adaptive integration instead.
    """
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props, 1e-7, False, False)
    return props.Mass()


def export(params: dict, out_dir: Path = build_dir) -> dict:
    """Writes the wing half as STEP and STL to `out_dir`; returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    solid = wing_half_solid(params)
    paths = dict(step=out_dir / "wing_half.step", stl=out_dir / "wing_half.stl")
    cq.exporters.export(solid, str(paths["step"]))
    cq.exporters.export(solid, str(paths["stl"]), tolerance=0.02, angularTolerance=0.1)
    return paths


def main(argv=None):
    from feather import design as d

    argv = sys.argv[1:] if argv is None else argv
    params = d.load_params(argv[0] if argv else "designs/design_2023.json")
    solid = wing_half_solid(params)
    paths = export(params)
    foam = volume(solid)  # mm^3
    print(f"Wing half: {foam / 1e3:.1f} cm^3 of foam, {foam * 1e-9 * params['foam_density'] * 1e3:.2f} g")
    print(f"AeroSandbox's wing.volume() / 2: {geo.make_wing(params).volume() / 2 * 1e6:.1f} cm^3")
    print(f"Thinnest foam over the spar: {check_spar_fits(params):.2f} mm")
    for p in paths.values():
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
