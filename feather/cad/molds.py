"""
CAD of the two-part molds in which a half of Feather's wing is cast in expanding foam around its spar.

What the 2023 casts taught (README, "Build Progress"), and how these molds answer it:
- The foam pushed the halves apart against ~40 lb of weights: the halves bolt together through flanges
  along both long edges, with a bolt (or a C-clamp) every `bolt_pitch`, close to the cavity.
- Release was hard: the parting surface follows the wing's lower surface where it rises above the chord
  plane (so no sliver of mold sits under the trailing edge), and the spar's hole in the root wall is a
  slot open to the parting surface, so both halves lift off the cast wing and its protruding spar.
- A vent lets air and excess foam out. The mold stands on its tip while the foam rises, so the pour
  channel and the vent are in the root wall, at its top, as channels in the parting surface.

Each half is a block with a flat back (prints cavity up, without supports), split spanwise into pieces
that fit a `bed` x `bed` printer. The splits of the upper half are staggered from those of the lower half,
so that the bolted mold bridges every split; pegs on one piece and holes in the next align them, and
glue joins them. Splits lie between bolts, as far from the thin tip as the bed allows.

Axes and units as in `feather.cad.wing`: millimeters, in the wing's own plane, parting plane z = 0.
Run `python -m feather.cad.molds [design.json]` to write the STL of every piece to build/cad/molds/.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np

from feather.cad import wing as wing_cad

bed = 250.0  # Printer bed, square [mm]
petg_density = 1.27e-3  # [g/mm^3]
wall = 3.0  # Thinnest mold wall anywhere, here behind the cavity's deepest point [mm]
back = 6.0  # Mold behind the cavity's deepest point: over `wall`, for stiffness against the foam [mm]
rim = 20.0  # Mold around the cavity, on the parting surface, along both long edges and the tip [mm]
root_wall = 10.0  # Mold between the root face of the wing and the end of the mold [mm]
bolt_offset = 12.0  # From the cavity's edge to the axes of the bolts and pins [mm]
bolt_diameter = 4.5  # Clearance holes for M4 bolts [mm]
bolt_pitch = 40.0  # Target spacing of bolts along the span [mm]
pin_diameter = 4.0  # Registration pins, on the lower half [mm]
pin_height = 4.0
pin_clearance = 0.4  # Diametral, of their holes in the upper half [mm]
key_diameter = 5.0  # Pegs that align neighboring pieces of one half [mm]
key_length = 6.0
key_clearance = 0.4  # Diametral, of their holes [mm]
pour_diameter = 8.0  # Pour channel, in the root wall [mm]
pour_x_over_c = 0.6
vent_diameter = 3.0  # Vent channel, in the root wall [mm]
vent_x_over_c = 0.1
parting_z = 0.01  # The parting plane: OpenCASCADE fails on a plane through the leading edge [mm]
parting_overlap = 0.2  # See `_below_parting` [mm]
build_dir = Path("build/cad/molds")


@dataclass
class Molds:
    upper: list  # Pieces of the upper half, root to tip, as cq.Solid [mm]
    lower: list
    upper_splits: list  # Spanwise positions of the splits [mm]
    lower_splits: list


def _planform(params: dict) -> np.ndarray:
    """The outline of the wing half seen from above, (x, y) [mm], counterclockwise from the root leading edge:
    the leading edge from the root to the tip, then the trailing edge back, straight between the stations."""
    eta = wing_cad.stations(params)
    y = eta * params["span"] / 2 * wing_cad.MM
    le = np.column_stack([wing_cad.x_leading_edge(params, eta), y])
    te = np.column_stack([wing_cad.x_trailing_edge(params, eta), y])
    return np.vstack([le, te[::-1]])


def _distance_to_outline(outline: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The distance from each point (x, y) to the closed polygon `outline` [mm]."""
    a = outline
    b = np.roll(outline, -1, axis=0)
    ab = b - a
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab, axis=2) / np.sum(ab * ab, axis=1), 0, 1)
    closest = a[None, :, :] + t[..., None] * ab[None, :, :]
    return np.min(np.linalg.norm(points[:, None, :] - closest, axis=2), axis=1)


def bolt_stations(params: dict) -> np.ndarray:
    """Spanwise positions of the bolts, about `bolt_pitch` apart, from the root to the tip [mm]."""
    y_tip = params["span"] / 2 * wing_cad.MM
    y_first = root_wall / 2
    n = int(round((y_tip - y_first) / bolt_pitch)) + 1
    return np.linspace(y_first, y_tip, n)


def flange_points(params: dict, y: np.ndarray, offset: float = bolt_offset) -> np.ndarray:
    """
    Points at distance `offset` [mm] from the cavity's edge, ahead of the leading edge and behind the
    trailing edge, at each spanwise position y. Returns an array (len(y), 2 sides, [x, y]) [mm].
    """
    outline = _planform(params)
    eta = wing_cad.stations(params)
    y_stations = eta * params["span"] / 2 * wing_cad.MM
    x_le = wing_cad.x_leading_edge(params, eta)
    x_te = wing_cad.x_trailing_edge(params, eta)

    def at_offset(outside, edge):
        # Bisection, between a point well outside the planform and its edge: the planform is convex, so
        # the distance falls monotonically between them.
        for _ in range(50):
            mid = (outside + edge) / 2
            if _distance_to_outline(outline, np.array([[mid, yi]]))[0] > offset:
                outside = mid
            else:
                edge = mid
        return outside

    points = []
    for yi in y:
        le, te = np.interp(yi, y_stations, x_le), np.interp(yi, y_stations, x_te)
        points.append([[at_offset(le - offset - 1.0, le), yi], [at_offset(te + offset + 1.0, te), yi]])
    return np.array(points)


def _splits(candidates: np.ndarray, y_min: float, y_max: float, length_max: float) -> list:
    """Split positions, from `candidates`, that cut [y_min, y_max] into pieces no longer than length_max,
    taking each piece from the tip as long as it may be, so that the splits fall where the wing is thick."""
    splits = []
    end = y_max
    while end - y_min > length_max:
        fitting = [c for c in candidates if 0 < end - c <= length_max]
        if not fitting:
            raise ValueError("No split position between the bolts gives pieces that fit the bed.")
        end = min(fitting)
        splits.append(end)
    return sorted(splits)


def _cylinder(diameter: float, start, direction, length: float) -> cq.Solid:
    return cq.Solid.makeCylinder(diameter / 2, length, cq.Vector(*start), cq.Vector(*direction))


def _box(x0, x1, y0, y1, z0, z1) -> cq.Solid:
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))


def _below_parting(params: dict, t_lower: float) -> cq.Solid:
    """
    The region of the lower half: below the parting surface, which is the plane z = `parting_z` except
    where the wing's lower surface rises above it, where it follows the lower surface.

    The region's top is lofted through the lower surface raised by `parting_overlap` (inside the wing,
    so that the cut faces do not coincide with the wing's), from 2% of the chord to just ahead of the
    trailing edge, where the lower surface is below the plane, and from 1 mm inboard of the root to 1 mm
    outboard of the tip (a ridge on the lower half, outside the cavity, that the upper half fits over).
    """
    wires = []
    bottom = -t_lower - 1
    half_span = params["span"] / 2 * wing_cad.MM
    etas = wing_cad.stations(params)
    ys = np.concatenate([[-1], etas * half_span, [half_span + 1]])  # 1 mm past the root and the tip
    for eta, y in zip(np.concatenate([[0], etas, [1]]), ys):
        x, _, z_lower = wing_cad.section(params, eta)
        c = x[-1] - x[0]
        inside = (x - x[0] >= 0.02 * c) & (x - x[0] <= 0.995 * c)
        x, z_lower = x[inside], z_lower[inside] + parting_overlap
        points = [cq.Vector(xi, y, zi) for xi, zi in zip(x, z_lower)]
        edges = [
            cq.Edge.makeSpline(points),
            cq.Edge.makeLine(points[-1], cq.Vector(x[-1], y, bottom)),
            cq.Edge.makeLine(cq.Vector(x[-1], y, bottom), cq.Vector(x[0], y, bottom)),
            cq.Edge.makeLine(cq.Vector(x[0], y, bottom), points[0]),
        ]
        wires.append(cq.Wire.assembleEdges(edges))
    under_wing = cq.Solid.makeLoft(wires, ruled=True)  # As the wing (`wing_cad.wing_half_solid`)
    return _box(-500, 1000, -1000, 1000, bottom, parting_z).fuse(under_wing)


def mold_halves(params: dict):
    """
    The upper and lower halves of the mold for the right wing half, whole (before splitting into
    pieces) [mm]: flat-backed blocks with the cavity and the clamping-bolt holes. Returns (upper, lower,
    the spanwise positions midway between bolts, the halves' thicknesses, and the mold's tip end y).
    """
    wing = wing_cad.wing_half_solid(params, spar_bore=False)
    wing_cad.check_spar_fits(params)
    bb = wing.BoundingBox()
    t_upper = bb.zmax + wall + back
    t_lower = -bb.zmin + wall + back

    outline = cq.Wire.makePolygon([cq.Vector(x, y, 0) for x, y in _planform(params)], close=True)
    outer = outline.offset2D(rim, "arc")[0]
    face = cq.Face.makeFromWires(outer)
    y_max = face.BoundingBox().ymax
    block = cq.Solid.extrudeLinear(
        face.translate(cq.Vector(0, 0, -t_lower)), cq.Vector(0, 0, t_lower + t_upper)
    ).intersect(_box(-500, 1000, -root_wall, y_max + 1, -100, 100))
    mold = block.cut(wing)
    lower_region = _below_parting(params, t_lower)
    upper, lower = mold.cut(lower_region), mold.intersect(lower_region)

    ### Bolt holes through both halves, and registration pins between them
    stations = bolt_stations(params)
    tip = flange_points(params, [stations[-1]])[0]
    y_tip = stations[-1]
    bolts = [p for pair in flange_points(params, stations) for p in pair]
    bolts.append([(tip[0][0] + tip[1][0]) / 2, y_tip + bolt_offset])  # Beyond the tip
    for x, y in bolts:
        hole = _cylinder(bolt_diameter, (x, y, -t_lower - 1), (0, 0, 1), t_lower + t_upper + 2)
        upper, lower = upper.cut(hole), lower.cut(hole)
    midpoints = (stations[1:] + stations[:-1]) / 2
    return upper, lower, midpoints, (t_upper, t_lower), y_max


def _add_pins_and_root(params, upper, lower, pin_ys):
    """Registration pins at pin_ys, the pour and vent channels, and the spar's hole in the root wall."""
    for x, y in [p for pair in flange_points(params, pin_ys) for p in pair]:
        lower = lower.fuse(_cylinder(pin_diameter, (x, y, -1), (0, 0, 1), pin_height + 1))
        upper = upper.cut(_cylinder(pin_diameter + pin_clearance, (x, y, -1), (0, 0, 1), pin_height + 1.5))

    ### Pour and vent channels: half-round grooves in the upper half's parting surface, through the root wall
    root_chord = params["wing_chords"][0] * wing_cad.MM
    for diameter, x_over_c in [(pour_diameter, pour_x_over_c), (vent_diameter, vent_x_over_c)]:
        upper = upper.cut(
            _cylinder(diameter, (x_over_c * root_chord, -root_wall - 1, 0), (0, 1, 0), root_wall + 1.5)
        )

    ### The spar's hole in the root wall, along the spar's axis. It is a slot open to the parting
    # surface, so that both halves lift off the spar; the other half fills the slot up to the spar.
    root, end = wing_cad.spar_axis(params)
    direction = (end - root) / np.linalg.norm(end - root)
    hole_diameter = params["spar_diameters"][0] * wing_cad.MM + wing_cad.spar_clearance
    length = (root_wall + 2) / direction[1]
    start = root - direction * length
    hole = _cylinder(hole_diameter, start, direction, length + 1 / direction[1])
    z_c = root[2]
    r = hole_diameter / 2
    side = 1 if z_c >= 0 else -1  # Which half the spar's axis is in
    # The axis climbs or sinks through the wall (the spar runs on the mean line, which falls toward the
    # tip), so the slot reaches this far past the parting surface, to open onto it everywhere:
    pad = abs(direction[2]) * (length + 1 / direction[1]) + 1
    slot_face = cq.Face.makeFromWires(
        cq.Wire.makePolygon(
            [cq.Vector(start[0] + dx, start[1], start[2] - z_c + dz) for dx, dz in
             [(-r, -side * pad), (r, -side * pad), (r, z_c), (-r, z_c)]],
            close=True,
        )
    )
    slot = cq.Solid.extrudeLinear(slot_face, cq.Vector(*(direction * (length + 1 / direction[1]))))
    root_region = _box(-500, 1000, -root_wall - 1, 0, -100, 100)
    slot = slot.intersect(root_region)
    hole = hole.intersect(root_region)
    slot_side = _box(-500, 1000, -root_wall - 1, 0, 0 if side > 0 else -100, 100 if side > 0 else 0)
    filler = slot.intersect(slot_side).cut(hole)
    if side > 0:
        upper = upper.cut(slot).cut(hole)
        lower = lower.fuse(filler).cut(hole)
    else:
        lower = lower.cut(slot).cut(hole)
        upper = upper.fuse(filler).cut(hole)
    return upper, lower


def _split(params, half, splits, z_key, y_min, y_max) -> list:
    """Cuts a half into pieces at `splits`, with pegs on the outboard face of each piece but the last and
    holes for them in the inboard face of the next, in the flanges at height z_key."""
    bounds = [y_min - 1] + list(splits) + [y_max + 1]
    pieces = []
    for i in range(len(bounds) - 1):
        piece = half.intersect(_box(-500, 1000, bounds[i], bounds[i + 1], -100, 100))
        for x, y in flange_points(params, [bounds[i + 1]])[0] if i < len(bounds) - 2 else []:
            piece = piece.fuse(_cylinder(key_diameter, (x, y - 1, z_key), (0, 1, 0), key_length + 1))
        for x, y in flange_points(params, [bounds[i]])[0] if i > 0 else []:
            piece = piece.cut(
                _cylinder(key_diameter + key_clearance, (x, y - 1, z_key), (0, 1, 0), key_length + 1.5)
            )
        pieces.append(piece.clean())
    return pieces


def make_molds(params: dict) -> Molds:
    """
    The mold for the right wing half, as printable pieces (see the module's docstring) [mm]. The mold for
    the left half is the mirror image (see `export`).
    """
    upper, lower, midpoints, (t_upper, t_lower), y_max = mold_halves(params)
    length_max = bed - key_length - 2  # Leaves room for the pegs and a margin on the bed
    lower_splits = _splits(midpoints, -root_wall, y_max, length_max)
    i = [list(midpoints).index(s) for s in lower_splits]
    upper_splits = None
    for shift in (1, -1, 2, -2):  # Stagger the upper half's splits from the lower half's
        try:
            candidate = [midpoints[j + shift] for j in i]
        except IndexError:
            continue
        lengths = np.diff([-root_wall] + candidate + [y_max])
        if min(j + shift for j in i) >= 0 and lengths.max() <= length_max:
            upper_splits = candidate
            break
    if upper_splits is None:
        raise ValueError("Cannot stagger the splits of the two halves within the bed.")
    pin_ys = [m for m in midpoints if m not in lower_splits and m not in upper_splits]
    upper, lower = _add_pins_and_root(params, upper, lower, pin_ys)
    return Molds(
        upper=_split(params, upper, upper_splits, t_upper / 2, -root_wall, y_max),
        lower=_split(params, lower, lower_splits, -t_lower / 2, -root_wall, y_max),
        upper_splits=upper_splits,
        lower_splits=lower_splits,
    )


def fits_bed(piece: cq.Shape) -> bool:
    """Whether a piece fits the bed, lying on its back (so its height is its thickness)."""
    bb = piece.BoundingBox()
    return bb.xlen <= bed and bb.ylen <= bed and bb.zlen <= bed


def mass(molds: Molds) -> float:
    """The mass of the molds for one wing half if printed solid in PETG [g]."""
    return sum(wing_cad.volume(p) for p in molds.upper + molds.lower) * petg_density


def export(molds: Molds, out_dir: Path = build_dir) -> list:
    """Writes each piece, for the right wing half and mirrored for the left, as STL to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, pieces in [("upper", molds.upper), ("lower", molds.lower)]:
        for i, piece in enumerate(pieces, start=1):
            for side, shape in [("right", piece), ("left", piece.mirror("XZ"))]:
                path = out_dir / f"{side}_{name}_{i}.stl"
                cq.exporters.export(shape, str(path), tolerance=0.02, angularTolerance=0.1)
                paths.append(path)
    return paths


def main(argv=None):
    from feather import design as d

    argv = sys.argv[1:] if argv is None else argv
    params = d.load_params(argv[0] if argv else "designs/design_2023.json")
    molds = make_molds(params)
    for name, pieces, splits in [
        ("Upper", molds.upper, molds.upper_splits),
        ("Lower", molds.lower, molds.lower_splits),
    ]:
        print(f"{name} half: split at y = {', '.join(f'{s:.0f}' for s in splits)} mm")
        for i, piece in enumerate(pieces, start=1):
            bb = piece.BoundingBox()
            print(
                f"  piece {i}: {bb.xlen:.0f} x {bb.ylen:.0f} x {bb.zlen:.0f} mm, "
                f"{wing_cad.volume(piece) * petg_density:.0f} g, valid: {piece.isValid()}, "
                f"fits the bed: {fits_bed(piece)}"
            )
    print(f"Molds for one wing half, solid PETG: {mass(molds):.0f} g; for both halves print twice (left mirrored).")
    for path in export(molds):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
