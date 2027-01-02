"""
The building jig of Feather's wing: printed parts and a full-size board plan that hold every part where the
model puts it, with no play and no forcing (Peter: the jig is "crucial"; 1-2 deg of build twist is
unacceptable, aim at 0.25 deg).

The ribbed wings (A, A', H) are built on a flat building board, one half at a time, as in free-flight practice:
every rib's tail stands on two jig tabs (`feather.cad.builtup`: the tabs' bottoms on the plane z = `board_z` of the
wing half's frame), and the nose lies in a cradle that stands on the same board. On A and A' the D-box, whose closed
box alone holds the washout, is closed in the jig: its bottom sheet first, in the cradle, then what is inside, then its
top sheet, pressed down into the cradle. Everything lifts straight up:

- cradle (`jig_cradle`, A, A'): a printed trough whose top is the outer lower surface, from a shelf at the leading
  edge's height (to tape the sheet's front edge to) to the spar caps' aft edge, ruled between ribs, in keyed pieces;
- comb rails (`jig_rail`): printed strips taped to the board over the plan, under the tails' front and rear tabs,
  with a pocket for each tab, as long as the tab and as wide as the rib sheet plus a fit allowance, through to
  the board. They hold each rib at its station (y), its chordwise place (x) and upright. The root rib stands in
  the plane of symmetry, canted by the dihedral: its pockets lean as it does and are open inboard, as a leaning tab
  cannot lift out of a closed one.
- root fence (`jig_root_fence`): a wedge taped down inboard of the root rib, its face the plane of symmetry: it
  sets the root rib's cant, holds its tabs in their open pockets, and stops every member's root end. It comes away first.
- rest (`jig_rest`) under the trailing-edge strip, whose top is at the height of the strip at every rib, ruled
  between ribs, with a lip behind it, and slots that clear the ribs. Where it would run into a rail (near the tip, at
  short chords), it stops: the ribs alone hold the strip there.
- web squares (`jig_web_square`): blocks that stand on the front rail, with a vertical face to hold a web piece plumb
  on the bottom cap while its glue sets;
- incidence gauges (`jig_incidence_gauge`), one per rib: a plate that stands beside the rib's tail, its front foot on
  the front rail and its aft foot on the board, its top edge the rib's lower edge as the model has it. Any error in the
  rib's angle opens a wedge of light between them: 0.25 deg over the gauge's length (most of the tail) is 0.11 mm at a
  48 mm tip chord and 0.7 mm at a 240 mm root, which shows against a lamp. The bottom rib caps, glued on off the jig, are
  checked on them too.
- nose gauges (`jig_nose_gauge`, A, A'), one per rib: a plate with a slot of the outer section's shape, `NOSE_REACH` back from the
  leading edge, square to the chord: the nose is sanded until the slot goes on with no light round it. Small notches in its
  front edge count its rib, one more than its number. It is turned over for the left half;
- a bevel guide (`jig_bevel_guide`): a block whose face leans back by the dihedral, sandpaper on it, pushed along the table against an edge of a root rib that lies there: all of
  the root rib's edges, its tabs' feet too, are sanded to the wing's surface, which leans by that against the rib;
- a fit coupon (`jig_fit_coupon`): pockets at the rib sheet's thickness plus 0 to 0.2 mm, to choose the fit
  allowance on Peter's printer and sheet before printing the rails (`FIT`).

The foam wings and H's nose (H, B', B) lie in cradles (`jig_cradle`): the lower offcuts of their hot-wire blocks,
whose flat bottoms are the half's datum plane z = `datum_z` (the blocks must be cut with their bottoms on it).

The ribbed halves are joined standing on their tabs, which come off only after: the two root ribs' tabs side by side in
the pockets of one joining stand (`jig_joining_root`) and each half's outermost rib that a printed stand can reach on its
tip stand (`jig_tip_stand`), whose top is the half's datum plane there, at the dihedral, under both tabs: a gap under one
of the four would show a twist. The foam wings, which have no tabs, are joined in their cradles on V-blocks
(`jig_joining_v`, front and rear), whose two top faces are the halves' datum planes at the dihedral, meeting in the plane
of symmetry, and tip stands farther out.

Every part's group starts "jig_": tooling, not part of the airplane (no mass in it, not in the assembly). Parts in
the wing half's frame (mm), as `feather.cad.wing`; `parts(params)` returns them, `write_board_plan` writes the plan
as a PDF tiled on letter paper. Numbers marked "judged" are ours (the model is silent on the jig).

Until lane cad-builtup's `feather.cad.builtup` lands, ribs are synthesized from `feather.cad.wing.section` by the
rules its brief documents (`rib_stations`, `board_z`), with tabs by `_TAB_AT` (`rib_tabs`).
"""

from dataclasses import dataclass, replace

import cadquery as cq
import numpy as np

from feather import constructions as con
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import wing
from feather.cad.nesting import ROOM
from feather.cad.parts import FlatPart, SolidPart

MM = 1e3

# The printer (judged: Peter's printer's bed is not on record; a common 220 x 220 x 250 mm bed)
BED = (220.0, 220.0, 250.0)
BED_MARGIN = 5.0  # Kept clear round a part on the bed (judged)
FIT = 0.10  # [mm] A rail's pocket over the rib sheet's thickness, for LW-PLA (judged; check with the fit coupon)
FIT_LENGTH = FIT  # [mm] A pocket over the tab's length: as little play as across it (a short tab rocks in it)
CLEAR = 1.0  # [mm] Between a jig part and a part it does not locate (judged)
KEY_CLEARANCE = 0.15  # [mm] Each side of a dovetail key in its socket (judged, LW-PLA)
LW_PLA_INFILL = 1.0  # Rails print solid: thin walls (judged)
_TAB_LENGTH = 10.0  # [mm] Chordwise, of a synthesized tab (judged; cad-builtup's own tabs replace these)
_TAB_AT = dict(A=(0.18, 0.78), H=(1 / 3, 0.8))  # Synthesized tabs' centers: of the chord (A, A'), of the aft section (H)
RAIL_WALL = 3.0  # [mm] Round a tab's pocket (judged)
RAIL_HEIGHT_MAX = 6.0  # [mm] Of a rail; less where a rib's lower edge comes closer to the board (judged)
REST_WIDTH = 8.0  # [mm] Of a rest, chordwise (judged)
LIP = 1.0  # [mm] Height of a rest's lips at most (judged)
SPLICE_ROOM = 1.0  # [mm] Under a splice of the trailing-edge strip in its pocket in the rest: a slip of foam tape and film (`hardware`'s 1 mm tape; judged)
TICK = (0.6, 0.5)  # [mm] Wide and deep: the notches in the cradle's shelf at the riblets (judged: a pencil's point drops in)
GAUGE_THICKNESS = 2.0  # [mm] Of an incidence gauge's plate (judged)
GAUGE_FOOT = 8.0  # [mm] Of an incidence gauge's feet on the board, ahead of and behind the rails (judged)
NOSE_REACH = 8.0  # [mm] Of a nose gauge's slot behind the leading edge (judged: past the round, onto both surfaces)
NOSE_WALL = 6.0  # [mm] Of a nose gauge round its slot (judged)
CRADLE_INFILL = 0.25  # Of a printed cradle, its walls and skins included (judged: 3 walls, 15% infill)
FENCE_DEPTH = 25.0  # [mm] Along the span, of the root fence (judged)
FENCE_OVER = 3.0  # [mm] Of the root fence above the root section (judged)
POCKET_DEPTH = 3.0  # [mm] Of the joining stand's pockets, and height of the tip stands' lips (judged)
JOIN_FOOT = 20.0  # [mm] Either side of a joining part's middle along the span, its foot (judged)
CRADLE_FLOOR = 10.0  # [mm] Foam under a cradle's lowest point (judged)
CRADLE_MARGIN = 15.0  # [mm] Of a cradle ahead of the leading edge and behind the trailing edge (judged)
V_ARM = 100.0  # [mm] Of each arm of a joining V-block, along the span (judged; within the bed)
V_WIDTH = 20.0  # [mm] Chordwise, of a joining V-block (judged)
V_BASE = 5.0  # [mm] Under the V-block's apex (judged)
TIP_STAND_ETA = 0.45  # Fraction of the half-span at which a tip stand carries the half (judged)
TIP_STAND_SIZE = 30.0  # [mm] Square footprint of a tip stand (judged)
TWIST = (0.25, 0.5)  # [deg] A rib may stand off the design's angle, and the most (judged: Peter does not accept 1 to 2)
WEB_SQUARE = 20.0  # [mm] Along the span, of a web square (judged)
WEB_SQUARES = 4  # A half's set (judged)
BEVEL_GUIDE = (30.0, 25.0, 20.0)  # [mm] Of the bevel guide: along the edge, away from it, high (judged: a grip for two fingers)
BEVEL_CROWN = 60.0  # [mm] The radius of its face along the edge (judged: less than that of the ribs' hollow lower edge, so that it touches all along)
# The airplane's box, which is its stand at the field: two saddles of soft foam under the wing's nose, a rib each side
SADDLE = dict(thick=40.0, wall=12.0, lip=4.0, behind=30.0, drop=15.0, under=15.0)  # [mm] Along the span; ahead of the leading edge, and above it; behind the spar, and how far below the wing there, clear of ribs and film; under the pod (judged)
BOX_ROOM = 20.0  # [mm] Round the airplane in its box, all ways but down (judged)


##### Ribs: lane cad-builtup's, or synthesized by its documented rules


def _builtup():
    try:
        from feather.cad import builtup
    except ImportError:
        return None
    return builtup


def half_span(params) -> float:
    """[mm]"""
    return params["span"] / 2 * MM


def settings(params) -> con.Settings:
    return con.settings_of(params)


def ribbed(params) -> bool:
    return params["wing_construction"] in con._RIBBED


def rib_sheet(params) -> float:
    """[mm]"""
    return settings(params).rib_sheet * MM


def dihedral(params) -> float:
    """[deg]"""
    return float(params["wing_dihedral"])


def rib_stations(params) -> np.ndarray:
    """y [mm] of each rib of the half, root to tip (`builtup.rib_stations`; its rule until it lands)."""
    b = _builtup()
    if b is not None and hasattr(b, "rib_stations"):
        return np.asarray(b.rib_stations(params), dtype=float)
    n = max(2, round(params["span"] / 2 / float(params["rib_spacing"])) + 1)
    return np.linspace(0, half_span(params), n)


def outer_section(params, y):
    """(x, z_upper, z_lower) [mm] of the outer surface at span y [mm] (`wing.section`, turned about the spar)."""
    return wing.section(params, float(np.clip(y / half_span(params), 0, 1)))


def rib_x_range(params, y) -> tuple:
    """Chordwise ends [mm] of the rib at y: leading to trailing edge (A, A'), web's aft face to trailing edge (H)."""
    x, _, _ = outer_section(params, y)
    if params["wing_construction"] == "H":
        return float(geo.spar_x(params, y / half_span(params)) * MM + spar_member_width(params, y) / 2), float(x[-1])
    return float(x[0]), float(x[-1])


def tail_x_range(params, y) -> tuple:
    """Chordwise ends [mm] of the rib's tail at y, behind the spar caps, to the trailing edge."""
    return (float(geo.spar_x(params, y / half_span(params)) * MM + spar_member_width(params, y) / 2),
            float(outer_section(params, y)[0][-1]))


def lower_edge(params, y, x) -> np.ndarray:
    """z [mm] of the outer lower surface at span y and chordwise x [mm]."""
    xs, _, zl = outer_section(params, y)
    return np.interp(x, xs, zl)


def rib_tabs(params) -> list:
    """
    For each rib, root to tip, the chordwise extents [mm] ((x0, x1), (x0, x1)) of its front and rear jig tab
    (`builtup.tabs`; until it lands, `_TAB_LENGTH` long, centered at `_TAB_AT` of the rib).
    """
    b = _builtup()
    if b is not None and hasattr(b, "tabs"):  # Dicts of rib (piece), y, x0, x1: grouped by station, front first
        ys = rib_stations(params)
        out = [[] for _ in ys]
        for tab in b.tabs(params):
            out[int(np.argmin(np.abs(ys - float(tab["y"]))))].append((float(tab["x0"]), float(tab["x1"])))
        if any(len(rib) != 2 for rib in out):
            raise ValueError("The jig holds ribs by two tabs each: builtup.tabs gives " + str([len(r) for r in out]))
        return [tuple(sorted(rib)) for rib in out]
    at = _TAB_AT["H" if params["wing_construction"] == "H" else "A"]
    out = []
    for y in rib_stations(params):
        x0, x1 = rib_x_range(params, y)
        out.append(tuple((x0 + f * (x1 - x0) - _TAB_LENGTH / 2, x0 + f * (x1 - x0) + _TAB_LENGTH / 2) for f in at))
    return out


def board_z(params) -> float:
    """
    The building board's plane [mm, wing half's frame] on which every rib's tabs stand (`builtup.board_z`; until
    it lands, its rule: the lowest point of any rib's lower edge, less `Settings.rib_tab_height`).
    """
    b = _builtup()
    if b is not None and hasattr(b, "board_z"):
        return float(b.board_z(params))
    low = min(float(lower_edge(params, y, np.linspace(*rib_x_range(params, y), 200)).min()) for y in rib_stations(params))
    return low - settings(params).rib_tab_height * MM


def datum_z(params) -> float:
    """The half's datum plane [mm]: the board (A, A', H) or the foam cradles' flat bottoms (B', B)."""
    if ribbed(params):
        return board_z(params)
    eta = geo.wing_stations(params)
    return min(float(wing.section(params, e)[2].min()) for e in eta) - CRADLE_FLOOR


def rib_plane(params, i) -> tuple:
    """
    The rib's middle plane y = y0 + z tan(cant) [mm]: (y0, tan(cant)). Every rib stands upright at its station but
    the root rib, which lies in the plane of symmetry (canted by the dihedral), its inboard face on it.
    """
    if i == 0:
        t = np.radians(dihedral(params))
        return rib_sheet(params) / 2 / np.cos(t), float(np.tan(t))
    return float(rib_stations(params)[i]), 0.0


def rib_y_at(params, i, z) -> float:
    y0, cant = rib_plane(params, i)
    return y0 + z * cant


def _sec(params, y):
    """The construction's section at span y [mm], at the rib's own chord (cap layers of the nearest station;
    of a design that says where each layer ends, the layers there: `builtup.layers_at`)."""
    eta = y / half_span(params)
    stations = geo.wing_stations(params)
    variables = con.variables_of(params)
    layers = np.asarray(variables["cap_layers"], dtype=float)
    here = float(_builtup().layers_at(params, y)) if "cap_ends" in params else layers[np.argmin(np.abs(stations - eta))]
    variables = dict(variables, cap_layers=np.array([here]))
    chord = np.asarray(geo.wing_chords(params, eta), dtype=float).ravel()
    return con.section(geo.wing_airfoil_at(params, eta), chord, settings(params), variables, params["spar_x_over_c"])


def spar_member_width(params, y) -> float:
    """[mm] Chordwise, of the spar caps at y: the model's cap width."""
    return float(np.ravel(_sec(params, y)["cap_width"])[0]) * MM


##### Building blocks


def _loft(sections) -> cq.Solid:
    """A ruled solid through closed polygons [(N, 3) arrays, the same N], root to tip."""
    wires = [cq.Wire.makePolygon([cq.Vector(*p) for p in s], close=True) for s in sections]
    return cq.Solid.makeLoft(wires, ruled=True)


def _prism(points, direction) -> cq.Solid:
    """A prism of the closed polygon `points` [(N, 3)] swept along the vector `direction` [mm]."""
    wire = cq.Wire.makePolygon([cq.Vector(*p) for p in points], close=True)
    return cq.Solid.extrudeLinear(wire, [], cq.Vector(*direction))


def _slot(y0, cant, z_lo, z_hi, width, x0, x1) -> cq.Solid:
    """A cutter for a rib's slot: `width` across its plane y = y0 + z cant, from z_lo to z_hi, x0 to x1."""
    yl, yh = y0 + z_lo * cant, y0 + z_hi * cant
    pts = [(x0, yl - width / 2, z_lo), (x0, yl + width / 2, z_lo), (x0, yh + width / 2, z_hi), (x0, yh - width / 2, z_hi)]
    return _prism(pts, (x1 - x0, 0, 0))


def _cut(solid, cutters):
    for c in cutters:
        solid = solid.cut(c)
    return solid


def _clean(shape) -> cq.Solid:
    solids = shape.Solids()
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _trsf(m):
    from OCP.gp import gp_Trsf

    m = np.asarray(m, dtype=float)
    t = gp_Trsf()
    t.SetValues(*m[0], *m[1], *m[2])
    return t


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _rx(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def _translate(v):
    m = np.eye(4)
    m[:3, 3] = v
    return m


def transformed(shape, m):
    """`shape` moved by the 4 x 4 transform `m` [mm]."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, _trsf(m), True).Shape())


def bed_placement(shape, lay=np.eye(4)) -> np.ndarray:
    """
    A 4 x 4 transform from the shape's frame to the printer's bed: `lay` (the face to print on turned down), then a
    turn about z that fits its footprint on the bed with `BED_MARGIN` round it (the smallest that fits), its bottom on
    z = 0, centered. Raises ValueError if it does not fit.
    """
    laid = transformed(shape, lay)
    pts = np.array([v.toTuple() for v in laid.Vertices()])
    for deg in np.r_[0:91:1, -1:-90:-1]:
        r = _rz(np.radians(deg))
        q = pts @ r[:3, :3].T
        lo, hi = q.min(axis=0), q.max(axis=0)
        size = hi - lo
        if size[0] <= BED[0] - 2 * BED_MARGIN and size[1] <= BED[1] - 2 * BED_MARGIN and size[2] <= BED[2]:
            center = np.array([BED[0] / 2 - (lo[0] + hi[0]) / 2, BED[1] / 2 - (lo[1] + hi[1]) / 2, -lo[2]])
            return _translate(center) @ r @ lay
    raise ValueError(f"A part of {np.ptp(pts, axis=0).round(1)} mm does not fit the {BED} mm bed")


def _check_on_bed(shape, placement):
    bb = transformed(shape, placement).BoundingBox()
    assert bb.xmin >= -1e-6 and bb.ymin >= -1e-6 and bb.zmin >= -1e-6, bb
    assert bb.xmax <= BED[0] + 1e-6 and bb.ymax <= BED[1] + 1e-6 and bb.zmax <= BED[2] + 1e-6, bb


@dataclass
class Strip:
    """A jig strip on the datum along the span: its cross-section (x, z) [mm] at each station y."""

    name: str
    y: np.ndarray  # Stations, root to tip [mm]
    sections: list  # Each an (N, 2) polygon of (x, z) at its station, counterclockwise, the same N
    slots: list  # Cutters

    def x_center(self, y):
        mid = [(s[:, 0].min() + s[:, 0].max()) / 2 for s in self.sections]
        return np.interp(y, self.y, mid)

    def x_extent(self):
        """(N, 2): x min and max at each station."""
        return np.array([(s[:, 0].min(), s[:, 0].max()) for s in self.sections])

    def top(self, y):
        return np.interp(y, self.y, [s[:, 1].max() for s in self.sections])

    def solid(self):
        body = _loft([np.column_stack([s[:, 0], np.full(len(s), y), s[:, 1]]) for y, s in zip(self.y, self.sections)])
        return _cut(body, self.slots)


def _split_points(strip: Strip, keep_clear: np.ndarray, clear: float):
    """Spanwise y [mm] of the cuts that divide a strip into the fewest pieces that fit the bed, as nearly alike in length as
    its slots allow."""
    usable = BED[0] - 2 * BED_MARGIN - 12  # Room for the key and the strip's width across (judged)
    ext = strip.x_extent()
    xc = (ext[:, 0] + ext[:, 1]) / 2
    ys = np.linspace(strip.y[0], strip.y[-1], 8001)
    # Lengths along its path; the bed's diagonal is not used
    length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ys), np.diff(np.interp(ys, strip.y, xc))))])
    ok = np.flatnonzero(np.all(np.abs(ys[:, None] - np.r_[ys[0] - clear, keep_clear, ys[-1] + clear]) > clear, axis=1))
    fewest = int(np.ceil(length[-1] / usable - 1e-9))
    for n in range(fewest, 3 * fewest + 1):
        cuts = [ok[np.argmin(np.abs(length[ok] - length[-1] * q / n))] for q in range(1, n)] if len(ok) else []
        if len(cuts) == n - 1 and np.all(np.diff([0.0, *length[cuts], length[-1]]) <= usable):
            return [float(ys[k]) for k in cuts]
    raise ValueError(f"No place to cut {strip.name} clear of its slots into pieces under {usable:.0f} mm")


def _pieces(strip: Strip, keep_clear, z0) -> list:
    """The strip's solid, cut into bed-sized pieces at `_split_points`, joined by dovetail keys (a tongue on each
    piece's outboard end in a socket in the next): vertical prisms, so they print upright and drop in from above."""
    body = strip.solid()
    width = float(np.min(np.diff(strip.x_extent(), axis=1)))
    tongue_root = 0.35 * width
    key = 6.0  # [mm] Length of a tongue (judged), less where slots are close
    gaps = np.diff(np.sort(keep_clear))  # Between ribs: a cut falls between two of them
    key = float(min(key, max(2.0, (gaps.min() if len(gaps) else 2 * key + 4) / 2 - 2)))
    cuts = _split_points(strip, np.asarray(keep_clear), key + 1.5)
    if not cuts:
        return [body]
    flare = np.tan(np.radians(15))
    z_top = 1000.0
    pieces, rest = [], body
    for y in cuts:
        x = float(strip.x_center(y))
        d = np.array([strip.x_center(y + 1) - strip.x_center(y - 1), 2.0])
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])  # Across the strip, in the board's plane
        p = np.array([x, y])

        def poly(a, length, grow):
            pts = [p - d - n * (a / 2 + grow), p + d * (length + grow) - n * (a / 2 + length * flare + grow),
                   p + d * (length + grow) + n * (a / 2 + length * flare + grow), p - d + n * (a / 2 + grow)]
            return [(q[0], q[1], z0 - 1) for q in pts]

        tongue = _prism(poly(tongue_root, key, 0), (0, 0, z_top))
        socket = _prism(poly(tongue_root, key, KEY_CLEARANCE), (0, 0, z_top))
        big = 4000.0
        half = [p - n * big, p + n * big, p + n * big - d * big, p - n * big - d * big]  # Inboard of the cut
        inboard = _prism([(q[0], q[1], z0 - 1) for q in half], (0, 0, z_top))
        pieces.append(_clean(rest.intersect(inboard.fuse(tongue)).clean()))
        rest = rest.cut(inboard.fuse(socket))
    pieces.append(_clean(rest.clean()))
    return pieces


##### The jig of the ribbed wings


def _root_cutter(params) -> cq.Solid:
    """What a strip leaves free at the root: everything inboard of the root rib's inboard face (the plane of symmetry), and
    0.1 mm outboard of it, so that the fence bears on the rib."""
    y0, cant = rib_plane(params, 0)
    zb, wide = board_z(params), 100.0
    return _slot(y0 - rib_sheet(params) / 2 + 0.1 - wide / 2, cant, zb - 1, zb + 100, wide, -100.0, 1000.0)


def _rails(params) -> list:
    """
    The front and rear comb rails as `Strip`s: `RAIL_WALL` round each tab's pocket, the walls between the two rails
    thinned where the tabs come close (short aft sections near the tip) to leave `CLEAR` between the rails; as high
    as `RAIL_HEIGHT_MAX`, less where a rib's lower edge comes within 3 mm of it.
    """
    ys = rib_stations(params)
    tabs = np.array(rib_tabs(params), dtype=float)  # (rib, front/rear, start/end)
    zb = board_z(params)
    t = rib_sheet(params)
    y = np.concatenate([[min(0.0, rib_y_at(params, 0, zb)) - RAIL_WALL - t], ys, [ys[-1] + RAIL_WALL + t]])

    def along(v):  # At the rails' stations: the ribs', and extrapolated past the ends
        v = np.asarray(v, dtype=float)
        return np.concatenate([[v[0] + (v[1] - v[0]) / (ys[1] - ys[0]) * (y[0] - ys[0])], v,
                               [v[-1] + (v[-1] - v[-2]) / (ys[-1] - ys[-2]) * (y[-1] - ys[-1])]])

    pockets = [(along(tabs[:, k, 0] - FIT_LENGTH / 2), along(tabs[:, k, 1] + FIT_LENGTH / 2)) for k in (0, 1)]
    between = pockets[1][0] - pockets[0][1]
    inner = np.minimum(RAIL_WALL, (between - CLEAR) / 2)
    if inner.min() < 1.0:
        raise ValueError(f"The jig tabs are {between.min():.1f} mm apart: too close for two rails' walls")
    edges = [(pockets[0][0] - RAIL_WALL, pockets[0][1] + inner), (pockets[1][0] - inner, pockets[1][1] + RAIL_WALL)]
    rails = []
    for k, name in enumerate(("front", "rear")):
        lo, hi = edges[k]
        gap = min(float(lower_edge(params, yi, np.linspace(a, b, 30)).min()) - zb for yi, a, b in zip(ys, lo[1:-1], hi[1:-1]))
        height = min(RAIL_HEIGHT_MAX, gap - 3.0)
        if height < 2.0:
            raise ValueError(f"The {name} rail has {gap:.1f} mm under the ribs: lengthen the jig tabs")
        sections = [np.array([(a, zb), (b, zb), (b, zb + height), (a, zb + height)]) for a, b in zip(lo, hi)]
        slots = []
        for i in range(len(ys)):
            y0, cant = rib_plane(params, i)
            x0, x1 = tabs[i, k]
            slots.append(_slot(y0, cant, zb - 1, zb + height + 1, t + FIT, x0 - FIT_LENGTH / 2, x1 + FIT_LENGTH / 2))
        slots.append(_root_cutter(params))
        rails.append(Strip(f"jig_rail_{name}", y, sections, slots))
    return rails


def _rest(params, name, y, sections, rails):
    """A rest along the ribs from the root, as far out as it stays `CLEAR` from both rails; slots clear the ribs."""
    zb = board_z(params)
    ys = rib_stations(params)
    ext_rails = [np.column_stack([np.interp(ys, r.y, r.x_extent()[:, 0]), np.interp(ys, r.y, r.x_extent()[:, 1])])
                 for r in rails]
    keep = 0
    for i in range(len(ys)):
        lo, hi = sections[i][:, 0].min(), sections[i][:, 0].max()
        if any(not (hi + CLEAR <= e[i, 0] or lo - CLEAR >= e[i, 1]) for e in ext_rails):
            break
        keep = i + 1
    if keep < 2:
        return None
    t = rib_sheet(params)
    y_root = min(0.0, rib_y_at(params, 0, zb)) - 2 * t
    y = np.concatenate([[y_root], ys[:keep]])
    sections = [sections[0]] + list(sections[:keep])
    slots = []
    for i in range(keep):
        y0, cant = rib_plane(params, i)
        lo, hi = sections[i + 1][:, 0].min(), sections[i + 1][:, 0].max()
        slots.append(_slot(y0, cant, zb - 1, zb + 1000, t + 2 * CLEAR, lo - 1, hi + 1))
    # Each slot stops below the rib's lower edge: the rest's floor under it stays whole
    floor = []
    for i in range(keep):
        lo, hi = sections[i + 1][:, 0].min(), sections[i + 1][:, 0].max()
        floor.append(float(lower_edge(params, ys[i], np.linspace(lo, hi, 20)).min()) - CLEAR)
    slots = [s.cut(_prism([(-1e3, -1e4, zb - 2), (2e3, -1e4, zb - 2), (2e3, 1e4, zb - 2), (-1e3, 1e4, zb - 2)],
                          (0, 0, max(f - zb, 1.5) + 2))) for s, f in zip(slots, floor)]
    return Strip(name, y, sections, slots + [_root_cutter(params)])


def _lipped(x_center, z_bottom, z_top, half_width, lip_front, lip_back, lip):
    """A rest's cross-section (x, z): flat top at z_top between lips of height `lip` at x_center + lip_front and
    x_center + lip_back (None for none)."""
    x0, x1 = x_center - half_width, x_center + half_width
    pts = [(x0, z_bottom), (x1, z_bottom)]
    if lip_back is not None:
        pts += [(x1, z_top + lip), (x_center + lip_back, z_top + lip), (x_center + lip_back, z_top)]
    else:
        pts += [(x1, z_top)]
    if lip_front is not None:
        pts += [(x_center + lip_front, z_top), (x_center + lip_front, z_top + lip), (x0, z_top + lip)]
    else:
        pts += [(x0, z_top)]
    return np.array(pts)


def _rests(params, rails) -> list:
    """The rest of the trailing-edge strip, as a list of `Strip`s: none where it has no room beside the rear rail."""
    zb = board_z(params)
    ys = rib_stations(params)
    te = hw.cap_stocks[settings(params).te_strip]
    tw, th = te["width"] * MM, te["height"] * MM
    secs = []
    for y in ys:  # Laid flat, its aft edge at the trailing edge
        st = _builtup().station(params, float(y))
        xc, zc = (float(q) for q in st.to_half(st.te_strip()[0][None])[0])
        secs.append(_lipped(xc, zb, zc - th / 2, REST_WIDTH / 2, None, tw / 2 + 0.1, min(LIP, th + 0.5)))
    rest = _rest(params, "jig_rest_te", ys, secs, rails)
    if rest is None:
        return []
    # The rest holds the strip, and with it the ribs' tails, while the splices and the bottom rib caps go on under it: under each rib a pocket for the splice there and for the rib's end, as deep as that is
    arms = {s["rib"]: s["arm"] for s in _builtup().te_splices(params)}
    for i in range(len(rest.y) - 1):
        half, top = arms.get(i, rib_sheet(params)) + CLEAR, zb + 1000
        lo, hi = float(rest.x_extent()[:, 0].min()) - 1, float(rest.x_extent()[:, 1].max()) + 1
        st = _builtup().station(params, float(ys[i]))
        x = np.linspace(float(np.interp(ys[i], rest.y, rest.x_extent()[:, 0])), float(st.to_half(np.array([[st.x_te, 0.0]]))[0, 0]), 9)
        under = float(lower_edge(params, ys[i], x).min()) - CLEAR  # The rib's end ahead of the strip, which an open bottom's ribs have deeper
        floor = [(y, min(under, float(np.interp(y, rest.y, [np.sort(q[:, 1])[2] for q in rest.sections])) - th - SPLICE_ROOM)) for y in (ys[i] - half, ys[i], ys[i] + half)]
        rest.slots.append(_prism([(lo, y, z) for y, z in floor] + [(lo, floor[-1][0], top), (lo, floor[0][0], top)], (hi - lo, 0, 0)))
    return [rest]


def _cradle(params, rails) -> Strip:
    """The D-box's cradle (A, A'): `_cradle_sections`' at the root, the ribs and the planform's breaks, cut at the root by
    the plane of symmetry; across its shelf, which the sheets leave open, a notch at each riblet (`TICK`)."""
    ys = np.unique(np.round(np.r_[rib_stations(params), geo.wing_breaks(params) * half_span(params)], 6))  # (A break at a rib once)
    sections = [_cradle_section(params, y, rails) for y in ys]
    sections[0] = sections[0] + (sections[0] - sections[1]) * 10.0 / (ys[1] - ys[0])  # Straight on past the plane of symmetry, with no bend where the cut is
    strip = Strip("jig_cradle", np.r_[ys[0] - 10.0, ys[1:]], sections, [_root_cutter(params)])
    for y in _builtup().riblet_stations(params):
        x, z = (float(np.interp(y, strip.y, [s[-1, k] for s in strip.sections])) for k in (0, 1))  # The shelf's front edge
        strip.slots.append(cq.Solid.makeBox(CRADLE_MARGIN + 0.5, TICK[0], 20.0, cq.Vector(x - 1, y - TICK[0] / 2, z - TICK[1])))
    return strip


def _gauge_range(params, i, rails) -> tuple:
    """x [mm] from which to which rib i's incidence gauge meets the rib's lower edge."""
    y = float(rib_stations(params)[i])
    x0, x1 = tail_x_range(params, y)
    x1 -= hw.cap_stocks[settings(params).te_strip]["width"] * MM + 1.0  # Ahead of the TE strip's seat
    xa = min(float(np.interp(y, r.y, r.x_extent()[:, 0])) for r in rails) + 0.5  # Its front end, on the front rail
    return max(x0 + 1.5, xa), x1  # Clear of the bottom cap and its notch in the rib


def twist_light(params, angle=TWIST[0]) -> list:
    """[(on its gauge, between its two tabs' middles)] of each rib [mm]: how far a turn by `angle` [deg] opens the one end."""
    rails = _rails(params)
    turn = np.tan(np.radians(angle))
    return [(turn * float(np.diff(_gauge_range(params, i, rails))[0]), turn * (sum(tabs[1]) - sum(tabs[0])) / 2) for i, tabs in enumerate(rib_tabs(params))]


def _incidence_gauge(params, i, rails) -> cq.Solid:
    """The plate that checks rib i's angle on the board: its top edge the rib's lower edge, notched over the rails."""
    zb = board_z(params)
    y = float(rib_stations(params)[i])
    ext = [(float(np.interp(y, r.y, r.x_extent()[:, 0])) - CLEAR, float(np.interp(y, r.y, r.x_extent()[:, 1])) + CLEAR,
            float(r.top(y)) + CLEAR) for r in rails]
    x0, x1 = _gauge_range(params, i, rails)
    xa = min(e[0] for e in ext) + CLEAR + 0.5  # Its front end, on the front rail
    x = np.linspace(x0, x1, 120)
    z = lower_edge(params, y, x)
    xb = max(x1, max(e[1] for e in ext)) + GAUGE_FOOT
    # The nose's cradle covers the board ahead of the front rail: the gauge's front foot stands on the rail's top
    # (printed flat, as the board's datum less the rail's height), its aft foot on the board
    front = ext.pop(int(np.argmin([e[0] for e in ext])))
    bottom = [(xa, front[2] - CLEAR), (front[1], front[2] - CLEAR), (front[1], zb)]
    top = [(xb, z[-1])] + list(zip(x[::-1], z[::-1])) + [(xa, z[0])]
    merged = []  # Notches that touch become one
    for lo, hi, h in sorted(ext):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]), max(h, merged[-1][2]))
        else:
            merged.append((lo, hi, h))
    for lo, hi, h in merged:
        if lo <= bottom[-1][0] + 1e-9:  # Overlaps the front foot on the rail: rise from it
            bottom = bottom[:-1] if bottom[-1][1] == zb and len(bottom) > 1 else bottom
            bottom += [(bottom[-1][0], h), (hi, h), (hi, zb)]
        else:
            bottom += [(lo, zb), (lo, h), (hi, h), (hi, zb)]
    bottom += [(xb, zb)]
    pts = bottom + top
    # Beside the rib's outboard face, parallel to it (the root rib's is canted: so is its gauge)
    y0, cant = rib_plane(params, i)
    off = rib_sheet(params) / 2 + 0.2
    return _prism([(p[0], y0 + p[1] * cant + off, p[1]) for p in pts], (0, GAUGE_THICKNESS, 0))


def _nose_gauge(params, i) -> cq.Solid:
    """The plate that checks the nose at rib i, once sanded: a slot of the outer section's own shape, open aft."""
    y = float(rib_stations(params)[i])
    st = _builtup().station(params, y)
    x = st.outer_upper[:, 0]
    x = np.append(x[x < NOSE_REACH], NOSE_REACH)
    top, bottom = (np.interp(x, *line.T) for line in (st.outer_upper, st.outer_lower))
    lo, hi = bottom.min() - NOSE_WALL, top.max() + NOSE_WALL
    edge = [(NOSE_REACH, hi), (-NOSE_WALL, hi)]
    pitch = min(1.8, (hi - lo - 2.0) / (i + 1))
    for k in range(i + 1):  # Its rib's number, and one, in notches 1 mm deep down its front edge
        z = hi - 1.5 - pitch * k
        edge += [(-NOSE_WALL, z), (1 - NOSE_WALL, z - 0.3 * pitch), (-NOSE_WALL, z - 0.6 * pitch)]
    edge += [(-NOSE_WALL, lo), (NOSE_REACH, lo)]
    slot = [*zip(x[::-1], bottom[::-1]), *zip(x[1:], top[1:])]
    pts = _builtup()._decimate(st.to_half(np.array(edge + slot)))
    return _prism([(q[0], y, q[1]) for q in pts], (0, GAUGE_THICKNESS, 0))


def nose_radius(params, y) -> float:
    """Of the outer section's leading edge [mm] at span y [mm]."""
    eta = float(np.clip(y / half_span(params), 0, 1))
    return float(geo.wing_airfoil_at(params, eta).LE_radius()) * float(np.ravel(geo.wing_chords(params, eta))[0]) * MM


def nose_drill(params) -> float:
    """The drill [mm, to 0.1 below] whose shank reaches the bottom of every nose gauge's slot, printed true."""
    return float(np.floor(20 * min(nose_radius(params, y) for y in rib_stations(params)) + 0.05) / 10)


def gauge_lay(params, i) -> np.ndarray:
    """The turn that lays rib i's incidence gauge on its face on the bed."""
    return _rx(-(np.pi / 2 - np.arctan(rib_plane(params, i)[1])))


def _strips(params) -> list:
    """The jig's strips on the board: the rails, the D-box's cradle (A, A') and the trailing-edge strip's rest."""
    rails = _rails(params)
    return rails + ([_cradle(params, rails)] if params["wing_construction"] in con._BUILT_UP else []) + _rests(params, rails)


def _root_fence(params) -> cq.Solid:
    """The root fence: a wedge on the board whose outboard face is the root rib's inboard face, the plane of symmetry,
    canted by the dihedral, from the rear tab forward to the leading edge (or as far as the bed allows); with a notch, open
    at the top and inboard, through which the dihedral brace and the block on it (or their dummy) stand out of the half."""
    zb = board_z(params)
    tan = np.tan(np.radians(dihedral(params)))
    y0 = rib_y_at(params, 0, zb) - rib_sheet(params) / 2 / np.cos(np.radians(dihedral(params)))  # That face at the board
    x, zu, _ = outer_section(params, 0.0)
    h = float(zu.max()) + FENCE_OVER - zb
    x1 = rib_tabs(params)[0][1][1] + RAIL_WALL
    x0 = max(float(x[0]), x1 - (BED[0] - 2 * BED_MARGIN))
    pts = [(x0, y0 - FENCE_DEPTH, zb), (x0, y0, zb), (x0, y0 + h * tan, zb + h), (x0, y0 - FENCE_DEPTH, zb + h)]
    fence = _prism(pts, (x1 - x0, 0, 0))
    b = _builtup()
    brace = b._brace(params)
    _, _, bottom = b._brace_edges(params, brace["x"], brace["thickness"], brace["y1"])
    w, z = brace["thickness"] / 2 + 0.5 + CLEAR, float(bottom[0].min()) - CLEAR
    # And ahead of the brace for the wing mount's block, which stands out as far, down to the bottom sheet
    low = float(outer_section(params, 0.0)[2][x < brace["x"]].min()) - CLEAR
    fence = fence.cut(cq.Solid.makeBox(brace["x"] - x0 + 5, FENCE_DEPTH + 50, h + 10, cq.Vector(x0 - 5, y0 - FENCE_DEPTH - 10, low)))
    return fence.cut(cq.Solid.makeBox(2 * w, FENCE_DEPTH + 50, h + 10, cq.Vector(brace["x"] - w, y0 - FENCE_DEPTH - 10, z)))


def _fit_coupon(params) -> cq.Solid:
    """Pockets of the rails' kind at the rib sheet plus 0, 0.05, 0.1, 0.15 and 0.2 mm (left to right; a notch marks
    the 0 end): seat a tab of the actual sheet in each and choose the snuggest that takes it without force."""
    t = rib_sheet(params)
    tab = _TAB_LENGTH + FIT_LENGTH
    pitch = 8.0
    n = 5
    w, h = n * pitch + 4, tab + 2 * RAIL_WALL
    body = cq.Solid.makeBox(w, h, RAIL_HEIGHT_MAX)
    for k in range(n):
        y = 4 + k * pitch
        body = body.cut(cq.Solid.makeBox(t + 0.05 * k, tab, RAIL_HEIGHT_MAX + 2, cq.Vector(y - (t + 0.05 * k) / 2, RAIL_WALL, -1)))
    return body.cut(cq.Solid.makeBox(3, 3, RAIL_HEIGHT_MAX + 2, cq.Vector(-1.5, -1.5, -1)))


def _bevel_guide(params) -> cq.Solid:
    """The block that sands the root ribs' edges: on the table, its face (y = 0 at the table, toward the rib) leans back by the dihedral, and is a little round along the edge."""
    lean = np.radians(dihedral(params))
    up, (w, deep, h) = np.array([0.0, np.sin(lean), np.cos(lean)]), BEVEL_GUIDE
    round_ = cq.Solid.makeCylinder(BEVEL_CROWN, 4 * h, cq.Vector(*(np.array([0.0, BEVEL_CROWN / np.cos(lean), 0.0]) - 2 * h * up)), cq.Vector(*up))
    return _clean(cq.Solid.makeBox(w, deep, h, cq.Vector(-w / 2, 0, 0)).intersect(round_))


def _web_square(params) -> cq.Solid:
    """A block that stands on the front rail's top, its vertical face (x = 0) against a web piece's aft face, over the
    bottom cap; as high as the highest web's top."""
    sv = settings(params)
    rail = _rails(params)[0]
    tops, notches = [], []
    for y in rib_stations(params):
        sec = _sec(params, y)
        x_spar = float(geo.spar_x(params, y / half_span(params))) * MM
        xs, zu, zl = outer_section(params, y)
        skin, stack = float(np.ravel(sec["t_skin"])[0]) * MM, float(np.ravel(sec["stack"])[0]) * MM
        tops.append(float(np.interp(x_spar, xs, zu)) - skin - stack - float(rail.top(y)))
        notches.append(float(np.interp(x_spar, xs, zl)) + skin + stack + CLEAR / 2 - float(rail.top(y)))
    b = _builtup()
    front = (spar_member_width(params, 0.0) - sv.web_sheet * MM) / 2 + b.TAB_GAP - RAIL_WALL - FIT_LENGTH / 2  # The rail's
    foot = b.TAB_WIDTH + 2 * RAIL_WALL
    pts = [(front, 0), (front + foot, 0), (front + foot, 3.0), (front + 4.0, max(tops)), (0, max(tops)), (0, max(notches)),
           (front, max(notches))]
    return _prism([(p[0], 0, p[1]) for p in pts], (0, WEB_SQUARE, 0))


##### The foam wings' cradles, and the joining jig


def _cradles(params) -> list:
    """The hot-wire blocks' lower offcuts, one per panel (between the planform's breaks), whose flat bottoms are the
    datum: ruled between the panel's end sections, their top the outer lower surface (H: the nose's only)."""
    return [_loft(secs) for secs in _cradle_sections(params)]


def _cradle_section(params, y, rails=()) -> np.ndarray:
    """A cradle's section at y: (N, 2) polygon of (x, z) [mm], its top the outer lower surface behind a shelf at the
    leading edge's height; over the whole chord (B', B), or, short of the front rail, under the D-box (A, A': to the
    caps' aft edge) or H's nose (to their front edge)."""
    z0 = datum_z(params)
    x, zu, zl = outer_section(params, y)
    if ribbed(params):
        side = -1 if params["wing_construction"] == "H" else 1
        x_end = float(geo.spar_x(params, y / half_span(params))) * MM + side * spar_member_width(params, y) / 2
        x_end = min(x_end, float(np.interp(y, rails[0].y, rails[0].x_extent()[:, 0])) - CLEAR)
        s = np.linspace(0, 1, wing.n_points)
        xs = x[0] + (x_end - x[0]) * (0.15 * s + 0.85 * (1 - np.cos(np.pi / 2 * s)))  # Closer at the nose, but no closer than can be printed
        zs = np.interp(xs, x, zl)
        aft = [(xs[-1], z0)]
    else:
        xs, zs = x, zl
        aft = [(xs[-1] + CRADLE_MARGIN, z0), (xs[-1] + CRADLE_MARGIN, zs[-1])]
    return np.array([(xs[0] - CRADLE_MARGIN, z0), *aft, *zip(xs[::-1], zs[::-1]), (xs[0] - CRADLE_MARGIN, zs[0])])


def _cradle_sections(params) -> list:
    """Each foam cradle's two end sections, (N, 3) polygons [mm], root to tip."""
    ys = geo.wing_breaks(params) * half_span(params)
    rails = _rails(params) if ribbed(params) else ()
    secs = [np.insert(_cradle_section(params, y, rails), 1, y, axis=1) for y in ys]
    return [[a, b] for a, b in zip(secs[:-1], secs[1:])]


def to_airplane(params, y, z) -> tuple:
    """(y, z) [mm] of the right half's frame in the airplane's: turned by the dihedral."""
    g = np.radians(dihedral(params))
    return float(y * np.cos(g) - z * np.sin(g)), float(y * np.sin(g) + z * np.cos(g))


def _joining_root(params) -> cq.Solid:
    """The joining stand of the ribbed halves, in the airplane's frame: on its base two pockets, each for both
    halves' root tabs side by side in the plane of symmetry, their floor at the tabs' feet, whose bevels make it a shallow V."""
    z_floor = datum_z(params) / np.cos(np.radians(dihedral(params)))
    front, rear = rib_tabs(params)[0]
    x0, x1 = front[0] - FIT_LENGTH / 2 - RAIL_WALL, rear[1] + FIT_LENGTH / 2 + RAIL_WALL
    body = cq.Solid.makeBox(x1 - x0, 2 * JOIN_FOOT, V_BASE, cq.Vector(x0, -JOIN_FOOT, z_floor - V_BASE))
    half = rib_sheet(params) + FIT / 2
    up = half * np.tan(np.radians(dihedral(params)))  # The tabs' feet are beveled: lowest where they meet
    for a, b in (front, rear):
        a, b = a - FIT_LENGTH / 2, b + FIT_LENGTH / 2
        w = half + RAIL_WALL
        body = body.fuse(cq.Solid.makeBox(b - a + 2 * RAIL_WALL, 2 * w, POCKET_DEPTH + 1, cq.Vector(a - RAIL_WALL, -w, z_floor - 1)))
        top = z_floor + POCKET_DEPTH + 1
        body = body.cut(_prism([(a, 0, z_floor), (a, half, z_floor + up), (a, half, top), (a, -half, top), (a, -half, z_floor + up)], (b - a, 0, 0)))
    return _clean(body.clean())


def joining_rib(params) -> int:
    """The rib that stands on a tip stand: the outermost whose stand the printer can print."""
    z_bottom = datum_z(params) / np.cos(np.radians(dihedral(params))) - V_BASE
    for i, y in reversed(list(enumerate(rib_stations(params)))[1:]):
        (a, _), (_, b) = rib_tabs(params)[i]
        if (to_airplane(params, y + JOIN_FOOT / 2, datum_z(params))[1] + POCKET_DEPTH - z_bottom <= BED[2]
                and b - a + 10 <= BED[0] - 2 * BED_MARGIN):
            return i
    raise ValueError("No rib's tip stand fits the printer")


def _rib_stand(params) -> cq.Solid:
    """The ribbed halves' tip stand, in the airplane's frame: a wall on a foot, its top the right half's datum plane under
    both tabs of rib `joining_rib`, with a lip ahead of the front tab and one behind the rear one."""
    z0 = datum_z(params)
    z_bottom = z0 / np.cos(np.radians(dihedral(params))) - V_BASE
    i = joining_rib(params)
    y = float(rib_stations(params)[i])
    (a, _), (_, b) = rib_tabs(params)[i]
    w = JOIN_FOOT / 2
    p, q, r, s = (to_airplane(params, y + dy, z) for dy, z in ((-w, z0), (w, z0), (w, z0 + POCKET_DEPTH), (-w, z0 + POCKET_DEPTH)))
    wall = _prism([(a - 4, *p), (a - 4, *q), (a - 4, q[0], z_bottom), (a - 4, p[0], z_bottom)], (b - a + 8, 0, 0))
    foot = cq.Solid.makeBox(b - a + 8, 2 * JOIN_FOOT, 3.0, cq.Vector(a - 4, (p[0] + q[0]) / 2 - JOIN_FOOT, z_bottom))
    for x in (a - 4, b + 0.2):
        wall = wall.fuse(_prism([(x, *v) for v in (p, q, r, s)], (3.8, 0, 0)))
    return _clean(wall.fuse(foot).clean())


def _joining_v(params) -> cq.Solid:
    """
    A V-block in the airplane's frame: its two top faces the halves' datum planes (z = datum_z in each half's
    frame, at the dihedral), which meet in the plane of symmetry at z = datum_z / cos(dihedral); flat bottom.
    """
    g = np.radians(dihedral(params))
    z_apex = datum_z(params) / np.cos(g)
    arm = min(V_ARM, (BED[0] - 2 * BED_MARGIN) / 2)
    z_bottom = z_apex - V_BASE
    pts = [(-arm, z_bottom), (arm, z_bottom), (arm, z_apex + arm * np.tan(g)), (0, z_apex), (-arm, z_apex + arm * np.tan(g))]
    return _prism([(0, p[0], p[1]) for p in pts], (V_WIDTH, 0, 0))


def _tip_stand(params) -> cq.Solid:
    """A column in the airplane's frame on the joining board (V_BASE under the V-blocks' apex) whose top is the
    right half's datum plane at `TIP_STAND_ETA` of its span."""
    g = np.radians(dihedral(params))
    z_apex = datum_z(params) / np.cos(g)
    z_bottom = z_apex - V_BASE
    y_air = TIP_STAND_ETA * half_span(params) * np.cos(g)
    s = TIP_STAND_SIZE / 2
    tops = [z_apex + (y_air + d) * np.tan(g) for d in (-s, s)]
    if tops[1] - z_bottom > BED[2]:
        raise ValueError("The tip stand is taller than the printer prints: move it inboard (TIP_STAND_ETA)")
    pts = [(y_air - s, z_bottom), (y_air + s, z_bottom), (y_air + s, tops[1]), (y_air - s, tops[0])]
    return _prism([(0, p[0], p[1]) for p in pts], (TIP_STAND_SIZE, 0, 0))


def _x_joining(params) -> list:
    """x [mm] of the foam wings' joining V-blocks' front faces: at 15% and 70% of the root chord (judged)."""
    c = params["wing_chords"][0] * MM
    return [0.15 * c - V_WIDTH / 2, 0.7 * c - V_WIDTH / 2]


##### The board plan


def plan_lines(params) -> dict:
    """
    The board plan of the right half [mm, (x, y) on the board]: polylines under 'outline' (LE, TE: the section's
    ends as turned), 'spar', 'ribs' (each rib's line at the board, with its tabs as rectangles under 'tabs'),
    'jig' (the rails' and rests' outlines), 'cuts' (the jig pieces' joints), 'center' (the plane of symmetry's
    trace) and 'labels' [(x, y, text)].
    """
    hs = half_span(params)
    ys = np.union1d(geo.wing_stations(params) * hs, rib_stations(params))
    le = np.array([(outer_section(params, y)[0][0], y) for y in ys])
    te = np.array([(outer_section(params, y)[0][-1], y) for y in ys])
    spar = np.array([(float(geo.spar_x(params, y / hs)) * MM, y) for y in ys])
    out = dict(outline=[le, te, np.array([le[-1], te[-1]]), np.array([le[0], te[0]])], spar=[spar], ribs=[], tabs=[],
               jig=[], cuts=[], labels=[])
    zb = datum_z(params)
    out["center"] = [np.array([(le[:, 0].min() - 30, 0.0), (te[:, 0].max() + 30, 0.0)])]
    if ribbed(params):
        t = rib_sheet(params)
        for i, (y, tabs) in enumerate(zip(rib_stations(params), rib_tabs(params))):
            yb = rib_y_at(params, i, zb)
            x0, x1 = rib_x_range(params, y)
            out["ribs"].append(np.array([(x0, yb), (x1, yb)]))
            for a, b in tabs:
                out["tabs"].append(np.array([(a, yb - t / 2), (b, yb - t / 2), (b, yb + t / 2), (a, yb + t / 2), (a, yb - t / 2)]))
            out["labels"].append((x1 + 4, yb, f"R{i:02d}"))
        for strip in _strips(params):
            e = strip.x_extent()
            out["jig"].append(np.vstack([np.column_stack([e[:, 0], strip.y]), np.column_stack([e[::-1, 1], strip.y[::-1]]),
                                         [(e[0, 0], strip.y[0])]]))
            out["labels"].append((e[0, 0], strip.y[0] - 6, strip.name.removeprefix("jig_")))
        bb = _root_fence(params).BoundingBox()  # The root fence, its foot
        y1 = rib_y_at(params, 0, zb) - t / 2
        out["jig"].append(np.array([(bb.xmin, bb.ymin), (bb.xmax, bb.ymin), (bb.xmax, y1), (bb.xmin, y1), (bb.xmin, bb.ymin)]))
        out["labels"].append((bb.xmin, bb.ymin - 6, f"root fence (R00 leans {dihedral(params):.2f} deg outboard)"))
    if params["wing_construction"] not in con._BUILT_UP:
        for k, (root, tip) in enumerate(_cradle_sections(params)):
            a, b = root[:, 0].min(), root[:, 0].max()
            c, d = tip[:, 0].min(), tip[:, 0].max()
            ya, yb = root[0, 1], tip[0, 1]
            out["jig"].append(np.array([(a, ya), (b, ya), (d, yb), (c, yb), (a, ya)]))
            out["labels"].append((a + 2, (ya + yb) / 2, f"cradle_{k + 1}"))
    return out


def board_plan(params) -> FlatPart:
    """The board plan of the right half as a FlatPart: paper on the board, its outline the planform, every line a mark."""
    lines = plan_lines(params)
    le, te = lines["outline"][0], lines["outline"][1]
    outline = np.vstack([te, le[::-1]])
    if _signed_area(outline) < 0:
        outline = outline[::-1]
    marks = [m for key in ("outline", "spar", "ribs", "tabs", "jig", "center") for m in lines[key]]
    placement = _translate([0, 0, datum_z(params)])
    return FlatPart(name="board_plan", group="jig_board_plan", material="paper", thickness=0.1, density=800.0,
                    outline=outline, grain=None, marks=marks, label="Board plan, right half (mirror for the left)",
                    placement=placement, frame="wing_half")


def _signed_area(p):
    x, y = np.asarray(p, dtype=float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


##### All the jig's parts


def parts(params) -> list:
    """Every jig part of the design's construction: printed SolidParts on the bed, foam cradles, and the board plan."""
    out = []
    z0 = datum_z(params)
    lw = hw.lw_pla_density * LW_PLA_INFILL

    def printed(name, group, shape, lay=np.eye(4), quantity=1, twin=True, frame="wing_half", label="", infill=1.0):
        placement = bed_placement(shape, lay)
        out.append(SolidPart(name=name, group=group, material="LW-PLA", density=lw * infill, shape=shape, quantity=quantity,
                             mirrored_twin=twin, frame=frame, printed=True, print_placement=placement, label=label))

    if ribbed(params):
        rails = _rails(params)
        ys = rib_stations(params)
        keep = np.array([rib_y_at(params, i, z0) for i in range(len(ys))])
        for strip in _strips(params):
            pieces = _pieces(strip, keep, z0)
            for k, piece in enumerate(pieces):
                group = strip.name if strip.name == "jig_cradle" else strip.name.rsplit("_", 1)[0]
                printed(f"{strip.name}_{k + 1}", group, piece, infill=CRADLE_INFILL if group == "jig_cradle" else 1.0,
                        label=f"{strip.name} piece {k + 1} of {len(pieces)}"
                              + (": 0.1 mm layers, 3 walls, 15% infill; packing tape on its top" if group == "jig_cradle" else ""))
        for i in range(len(ys)):
            printed(f"jig_incidence_gauge_{i:02d}", "jig_incidence_gauge", _incidence_gauge(params, i, rails),
                    lay=gauge_lay(params, i), label=f"Incidence gauge of rib {i:02d}")
        printed("jig_root_fence", "jig_root_fence", _root_fence(params), infill=CRADLE_INFILL,
                label=f"Root fence: the root rib's cant, {dihedral(params):.2f} deg")
        brace = next(p for p in _builtup().parts(params) if p.name == "dihedral_brace")
        out.append(FlatPart(name="jig_dummy_brace", group="jig_dummy_brace", material=brace.material, thickness=brace.thickness, density=brace.density,
                            outline=brace.outline, grain=brace.grain, mirrored_twin=False, frame="own",
                            label="dummy of the dihedral brace, on a second root block, both sanded by their wrap of release film: it keeps the left half's slot"))
        from feather.cad import pod, wing_mount  # Here, as they import the wing's modules

        if not pod.has_spar_tube(params):
            block = next(p for p in wing_mount.parts(params) if p.name == "root_block")
            out.append(replace(block, name="jig_dummy_block", group="jig_dummy_brace", frame="own", shape=block.shape.val(), print_placement=_translate([BED[0] / 2, BED[1] / 2, 0]) @ block.print_placement, label="the dummy brace's block: the root block again"))
        printed("jig_fit_coupon", "jig_fit_coupon", _fit_coupon(params), twin=False, frame="own",
                label=f"Pockets {rib_sheet(params):.2f} mm + 0 ... 0.2 mm: print and try it before the rails")
        printed("jig_bevel_guide", "jig_bevel_guide", _bevel_guide(params), twin=False, frame="own",
                label=f"Bevel guide: sandpaper on its leaning face, {dihedral(params):.2f} deg, for the root ribs' edges")
        if params["wing_construction"] != "H":
            for i in range(len(ys)):
                printed(f"jig_nose_gauge_{i:02d}", "jig_nose_gauge", _nose_gauge(params, i), lay=_rx(np.pi / 2), twin=False,
                        label=f"Nose gauge at rib {i:02d}, nose radius {nose_radius(params, ys[i]):.2f} mm; {i + 1} notches")
            printed("jig_web_square", "jig_web_square", _web_square(params), quantity=WEB_SQUARES, twin=False, frame="own",
                    label="Holds the web plumb; stands on the front rail")
    if params["wing_construction"] not in con._BUILT_UP:
        foam = hw.foam_cores[settings(params).foam]
        for k, c in enumerate(_cradles(params)):
            out.append(SolidPart(name=f"jig_cradle_{k + 1}", group="jig_cradle", material=settings(params).foam,
                                 density=foam["density"], shape=c, label=f"Lower offcut of panel {k + 1}"))
    if ribbed(params):
        printed("jig_joining_root", "jig_joining", _joining_root(params), twin=False, frame="airplane",
                label="Joining stand: both halves' root tabs side by side in its pockets")
        from feather.cad import pod

        if params["wing_construction"] in con._BUILT_UP and not pod.has_spar_tube(params):
            out.append(saddle(params))
        i = joining_rib(params)
        printed("jig_tip_stand", "jig_joining", _rib_stand(params), frame="airplane", infill=CRADLE_INFILL,
                label=f"Tip stand under rib {i:02d}'s two tabs (the left half's is its mirror)")
    else:
        for k, x in enumerate(_x_joining(params)):
            v = transformed(_joining_v(params), _translate([x, 0, 0]))
            printed(f"jig_joining_v_{'front' if k == 0 else 'rear'}", "jig_joining", v, twin=False, frame="airplane",
                    label=f"Joining V-block, {dihedral(params):.2f} deg a side")
        stand = transformed(_tip_stand(params), _translate([float(geo.spar_x(params, TIP_STAND_ETA)) * MM - TIP_STAND_SIZE / 2, 0, 0]))
        printed("jig_tip_stand", "jig_joining", stand, frame="airplane", label="Tip stand (the left half's is its mirror)")
    from feather.cad import pod

    out += pod.shim_parts(params) + pod.yoke_parts(params)
    out.append(board_plan(params))
    return out


def _belly(params) -> float:
    """z [mm] of the pod's lowest line, the airplane's lowest."""
    return (geo.boom_z(params) - float(geo.pod_box(params)["bottom"])) * MM


def saddle(params) -> FlatPart:
    """A saddle of the airplane's box: a block of soft foam whose top is the wing's own underside from the leading edge to the spar caps' aft edge, on a middle
    rib. It holds the wing by its nose and spar alone, as high as a hand needs under the pod; behind the spar it stands clear of the open bottom."""
    i = (len(rib_stations(params)) - 1) // 2
    y, a = float(rib_stations(params)[i]), SADDLE
    st, g = _builtup().station(params, y), np.radians(dihedral(params))
    x = np.linspace(0.0, st.x_cap_aft, 40)
    under = st.to_half(np.stack([x, st.z_lower(0.0, x)], axis=1))
    floor = (_belly(params) - a["under"] - y * np.sin(g)) / np.cos(g)  # In the half's frame there
    (x0, z0), (x1, z1) = under[0], under[-1]
    p = np.vstack([[[x0 - a["wall"], floor], [x1 + a["behind"], floor], [x1 + a["behind"], z1 - a["drop"]], [x1, z1 - a["drop"]]], under[::-1], [[x0, z0 + a["lip"]], [x0 - a["wall"], z0 + a["lip"]]]])
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]] - [0.0, floor]
    return FlatPart(name="box_saddle", group="jig_box_saddle", material="soft_foam", thickness=a["thick"], density=30.0, outline=p, grain=None, frame="own",
                    label=f"saddle of the box, under rib {i:02d} on each side, y {y:.0f}: its front to the nose, its top shaved to lean {dihedral(params):.0f} deg outboard and up")


def box_size(params) -> tuple:
    """(along the span, along the boom, high) [mm] inside the airplane's box, the wing on its saddles, the propeller folded."""
    from feather.cad import tail

    g, v = np.radians(dihedral(params)), np.radians(params["vtail_dihedral"])
    low = _belly(params) - SADDLE["under"]
    high = max(half_span(params) * np.sin(g) + 10, geo.boom_z(params) * MM + params["vtail_panel_span"] * MM * np.sin(v))
    length = params["x_tail"] * MM + ((1 - geo.vtail_hinge_fraction(params)) * tail.planform(params)[2]).max() - params["x_nose"] * MM + 40.0  # And the spinner ahead of the motor
    return tuple(float(np.ceil(q / 10) * 10) for q in (2 * half_span(params) * np.cos(g) + 2 * BOX_ROOM, length + 2 * BOX_ROOM, high - low + BOX_ROOM))


##### The board plan as a PDF, tiled on letter paper

LETTER = (215.9, 279.4)  # [mm]
PAGE_MARGIN = 10.0  # [mm] Unprinted round a page (judged: most printers print to 5-6 mm)
OVERLAP = 15.0  # [mm] Shared by neighbouring tiles, where their registration marks coincide (judged)
REGISTRATION_PITCH = 50.0  # [mm] Grid of the registration marks, in the plan's coordinates
BAND = 16.0  # [mm] At a page's foot, below its tile: the title and the scale check bars


def write_board_plan(params, path, title: str = "") -> list:
    """
    Writes the board plan of both halves (the right, then its mirror for the left) as a PDF, full size, tiled on
    letter paper (print at 100%, "actual size"). Each page has its tile's row and column, registration crosses
    on the middle lines of its overlaps with its neighbours (`OVERLAP`; the neighbour has the same crosses: lay
    them over each other), labeled with their plan coordinates, and scale check bars (100 mm and 4 in) to
    measure. Returns the pages' (half, row, column).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lines = plan_lines(params)
    w, h = LETTER[0] - 2 * PAGE_MARGIN, LETTER[1] - 2 * PAGE_MARGIN - BAND
    pages = []
    with PdfPages(path) as pdf:
        for half, sign in (("right", 1), ("left", -1)):
            # The plan with the span up the page: page x = plan x (chordwise), page y = plan y (spanwise), mirrored
            def tr(p):
                p = np.asarray(p, dtype=float)
                return np.column_stack([p[:, 0], sign * p[:, 1]])

            every = np.vstack([tr(p) for key in ("outline", "jig", "center", "ribs") for p in lines[key]])
            lo, hi = every.min(axis=0) - 12, every.max(axis=0) + 12
            nx = max(1, int(np.ceil((hi[0] - lo[0] - OVERLAP) / (w - OVERLAP))))
            ny = max(1, int(np.ceil((hi[1] - lo[1] - OVERLAP) / (h - OVERLAP))))
            for r in range(ny):
                for c in range(nx):
                    x0 = lo[0] + c * (w - OVERLAP)
                    y0 = lo[1] + r * (h - OVERLAP)
                    fig = plt.figure(figsize=(LETTER[0] / 25.4, LETTER[1] / 25.4))
                    ax = fig.add_axes([PAGE_MARGIN / LETTER[0], (PAGE_MARGIN + BAND) / LETTER[1], w / LETTER[0], h / LETTER[1]])
                    ax.set_xlim(x0, x0 + w)
                    ax.set_ylim(y0, y0 + h)
                    ax.set_axis_off()
                    style = dict(outline=("k", 0.5), spar=("b", 0.4), ribs=("k", 0.3), tabs=("r", 0.3), jig=("g", 0.3),
                                 center=("m", 0.4))
                    for key, (color, lw) in style.items():
                        for p in lines[key]:
                            q = tr(p)
                            ax.plot(q[:, 0], q[:, 1], color=color, lw=lw, dashes=(6, 3) if key == "center" else (None, None))
                    for x, y, text in lines["labels"]:
                        ax.text(x, sign * y, text, fontsize=5, va="center")
                    ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, lw=0.3, ls=":", color="0.5"))
                    # Registration crosses on the middle lines of the overlaps with each neighbour (where the neighbour
                    # has the same crosses), every REGISTRATION_PITCH along them on the plan's grid
                    def cross(X, Y):
                        ax.plot([X - 3, X + 3], [Y, Y], "k", lw=0.3)
                        ax.plot([X, X], [Y - 3, Y + 3], "k", lw=0.3)
                        ax.add_patch(plt.Circle((X, Y), 1.5, fill=False, lw=0.3))
                        ax.text(X + 1.5, Y + 1.5, f"{X:.1f}, {sign * Y:.1f}", fontsize=3)

                    def grid(a, b):
                        return np.arange(np.ceil((a + 5) / REGISTRATION_PITCH), np.floor((b - 5) / REGISTRATION_PITCH) + 1) * REGISTRATION_PITCH

                    for X, has in ((x0 + OVERLAP / 2, c > 0), (x0 + w - OVERLAP / 2, c < nx - 1)):
                        for Y in grid(y0, y0 + h) if has else []:
                            cross(X, Y)
                    for Y, has in ((y0 + OVERLAP / 2, r > 0), (y0 + h - OVERLAP / 2, r < ny - 1)):
                        for X in grid(x0, x0 + w) if has else []:
                            cross(X, Y)
                    # The foot: scale check bars (100 mm and 4 in) and the title, at full size too
                    foot = fig.add_axes([PAGE_MARGIN / LETTER[0], PAGE_MARGIN / LETTER[1], w / LETTER[0], BAND / LETTER[1]])
                    foot.set_xlim(0, w)
                    foot.set_ylim(0, BAND)
                    foot.set_axis_off()
                    for length, text, by in ((100.0, "100 mm", 3.0), (101.6, "4 in", 7.0)):
                        foot.plot([0, length], [by, by], "k", lw=0.6)
                        for X in (0, length):
                            foot.plot([X, X], [by - 1.2, by + 1.2], "k", lw=0.6)
                        foot.text(length + 2, by, f"{text}: check this bar's length", fontsize=5, va="center")
                    foot.text(0, 10.5, f"{title} board plan, {half} half: row {r + 1} of {ny} (root first), column {c + 1} of {nx} "
                              f"(leading edge first). Full size, mm: print at 100% (actual size). Datum z = {datum_z(params):.2f} mm.",
                              fontsize=5, va="bottom")
                    foot.text(0, 13.5, "Black: wing (LE, TE, ribs at the board, R00 the root); blue: spar; red: jig tabs; green: jig rails, "
                              "rests and cradles; magenta dashes: plane of symmetry; crosses: registration, plan x, y [mm].",
                              fontsize=5, va="bottom")
                    pdf.savefig(fig)
                    plt.close(fig)
                    pages.append((half, r, c))
    return pages


##### Stand-in flat parts, until lane cad-builtup's land (for the nesting demo and tests only)


def _outline_with_tabs(x, zu, zl, x0, x1, tabs, zb):
    """The closed outline (u = x, v = z) [mm] of the section between x0 and x1, with rectangular tabs down to zb."""
    xs = np.concatenate([[x0], x[(x > x0) & (x < x1)], [x1]])
    up, lo = np.interp(xs, x, zu), np.interp(xs, x, zl)
    lower = [(xs[0], lo[0])]
    for xi, zi in zip(xs[1:], lo[1:]):
        for a, b in tabs:
            if lower[-1][0] < a <= xi:
                lower += [(a, float(np.interp(a, x, zl))), (a, zb), (b, zb), (b, float(np.interp(b, x, zl)))]
        if not any(a < xi < b for a, b in tabs):
            lower.append((xi, zi))
    pts = np.array(lower + list(zip(xs[::-1], up[::-1])))
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-6])
    pts = pts[keep]
    return pts if _signed_area(pts) > 0 else pts[::-1]


def synthesized_flat_parts(params) -> list:
    """
    Stand-ins for lane cad-builtup's balsa parts, by its brief's rules, so far as the nesting needs them: ribs (A,
    A': nose and tail, cut apart at the web; H: tails) with their tabs, riblets, web pieces and D-box pieces, no
    insets or notches. Not for the airplane: for the cut files' demo and tests until `feather.cad.builtup` lands.
    """
    sv = settings(params)
    kind = params["wing_construction"]
    zb = board_z(params) if ribbed(params) else 0.0
    rib_t, riblet_t, web_t = sv.rib_sheet * MM, sv.riblet_sheet * MM, sv.web_sheet * MM
    out = []
    hs = half_span(params)

    def flat(name, group, t, outline, grain):
        out.append(FlatPart(name=name, group=group, material="balsa", thickness=t, density=hw.balsa_density,
                            outline=np.asarray(outline, dtype=float), grain=grain, label=name))

    if ribbed(params):
        for i, (y, tabs) in enumerate(zip(rib_stations(params), rib_tabs(params))):
            x, zu, zl = outer_section(params, y)
            xs = float(geo.spar_x(params, y / hs)) * MM
            if kind in con._BUILT_UP:
                flat(f"rib_{i:02d}_nose", "rib", rib_t, _outline_with_tabs(x, zu, zl, x[0], xs - web_t / 2, [tabs[0]], zb), (1.0, 0.0))
                flat(f"rib_{i:02d}_tail", "rib", rib_t, _outline_with_tabs(x, zu, zl, xs + web_t / 2, x[-1], [tabs[1]], zb), (1.0, 0.0))
            else:
                x0, _ = rib_x_range(params, y)
                flat(f"rib_{i:02d}_tail", "rib", rib_t, _outline_with_tabs(x, zu, zl, x0, x[-1], list(tabs), zb), (1.0, 0.0))
    ys = rib_stations(params)
    if kind in con._BUILT_UP:
        per_bay = max(int(round(float(params["rib_spacing"]) / float(params["riblet_spacing"]))) - 1, 0)
        for i in range(len(ys) - 1):
            for k in range(per_bay):
                y = ys[i] + (k + 1) * (ys[i + 1] - ys[i]) / (per_bay + 1)
                x, zu, zl = outer_section(params, y)
                xs = float(geo.spar_x(params, y / hs)) * MM
                keep = x <= xs
                flat(f"riblet_{i:02d}_{k + 1}", "riblet", riblet_t, np.vstack([np.stack([x[keep], zl[keep]], 1), np.stack([x[keep], zu[keep]], 1)[:0:-1]]), (1.0, 0.0))
        piece = ROOM[0]
        y0 = 0.0
        k = 0
        while y0 < hs - 1:
            y1 = min(hs, y0 + piece)
            widths = []
            for y in (y0, y1):
                x, zu, _ = outer_section(params, y)
                xs = float(geo.spar_x(params, y / hs)) * MM
                keep = x <= xs
                widths.append(min(float(np.sum(np.hypot(np.diff(x[keep]), np.diff(zu[keep])))), ROOM[1]))
            for side in ("top", "bottom"):
                flat(f"dbox_{side}_{k + 1}", "dbox", sv.dbox_sheet * MM,
                     [(0, 0), (y1 - y0, 0), (y1 - y0, widths[1]), (0, widths[0])], (1.0, 0.0))
            y0, k = y1, k + 1
    w = ROOM[1]
    for k, y in enumerate(np.arange(0, hs, w)):
        y1 = min(hs, y + w)
        heights = []
        for yy in (y, y1):
            sec = _sec(params, yy)
            heights.append(float(np.ravel(sec["h_web"])[0]) * MM)
        if min(heights) < 1.0:  # No web where the spar's depth runs out (the model's h_web, near the tip)
            continue
        flat(f"web_{k + 1:02d}", "web", web_t, [(0, 0), (y1 - y, 0), (y1 - y, heights[1]), (0, heights[0])], (0.0, 1.0))
    return out


##### Printing and the demo


def bed_shapes(part: SolidPart) -> dict:
    """A printed part's shapes on the bed, by file name: the part, and for a wing-half part with a mirror twin the left
    half's, "<name>_L", mirrored (y to -y) and placed on the bed anew (a mirrored print, not the right's turned over:
    a rest's sloped top or a canted pocket is handed)."""
    out = {part.name: transformed(part.shape, part.print_placement)}
    if part.mirrored_twin:
        mirrored = part.shape.mirror("XZ")
        lay = part.print_placement.copy()  # The same face down: undo the turn, mirror, and fit again
        lay[:3, 3] = 0
        r = lay[:3, :3]
        mirror = np.diag([1.0, -1.0, 1.0])
        lay_left = np.eye(4)
        lay_left[:3, :3] = mirror @ r @ mirror
        out[part.name + "_L"] = transformed(mirrored, bed_placement(mirrored, lay_left))
    return out


def main(argv=None):
    """`python -m feather.cad.jig design.json [out_dir]`: the jig's printed parts as STL on the bed (both halves'),
    the foam cradles as STEP, and the board plan as a tiled PDF."""
    import sys
    from pathlib import Path

    from feather import design as d

    argv = sys.argv[1:] if argv is None else argv
    params = d.load_params(argv[0])
    out = Path(argv[1] if len(argv) > 1 else "build/cad/jig")
    (out / "printed").mkdir(parents=True, exist_ok=True)
    for part in parts(params):
        if isinstance(part, SolidPart) and part.printed:
            for name, shape in bed_shapes(part).items():
                cq.exporters.export(shape, str(out / "printed" / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
        elif isinstance(part, SolidPart):
            cq.exporters.export(part.shape, str(out / f"{part.name}.step"))
    pages = write_board_plan(params, out / "board_plan.pdf", Path(argv[0]).stem)
    print(f"Wrote {out}: {len(list((out / 'printed').glob('*.stl')))} STL, board plan of {len(pages)} pages")


if __name__ == "__main__":
    main()
