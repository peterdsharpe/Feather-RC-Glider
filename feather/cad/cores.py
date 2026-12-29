"""
CAD of the hot-wired foam of Feather's wing: H's nose (leading edge to the web, under one ply of glass), and the
molded wings' cores and skins (B': carbon tissue, B: one ply of glass a side, vacuum-bagged on Mylar sheets),
with the cloth patterns and the Mylar mold sheets. The spar caps and the web are `feather.cad.builtup`'s; here
the foam leaves their slot.

The right half, in the wing half's frame (`feather.cad.wing`: x aft along the root chord, y outboard along the
surface before the dihedral, z up, origin at the root leading edge), mm. Every part has `mirrored_twin=True`.

How the foam is built:

- Panels (`panels`): each half is cut in hot-wire panels between the planform's breaks
  (`feather.geometry.wing_breaks`), where the planform has straight edges and linear chord and twist: one ruled cut
  between the panel's end sections, point by point at the same chord fraction. (With twist the model's panel is not
  quite ruled, its z going as chord times twist: the cut departs from it midway by up to |dc dtheta| |x/c - x_spar|
  / 4, 0.09 mm at the trailing edge for 0.5 deg over a 56 mm change of chord; none untwisted.) Each end's section is
  its own station's airfoil (`geometry.wing_airfoil_at`), so with a tip airfoil the root and tip templates differ.
  The model blends the airfoil linearly in eta, its z at a chord fraction going as chord times the blended ordinate:
  the cut departs from it midway by |dc dz| / 4 too, dz the change of the unit-chord ordinate along the panel (0.07
  mm, near the thickest point, for a tip 6.0% thick to a 4.1% root over a 56 mm change of chord; none with one
  airfoil).
- Sections (`section_layers`): the outer section is `feather.cad.wing.section` (the airfoil scaled, twisted about
  the spar as the loft is). The foam is that section inset normal to the surface by the skin
  (`constructions.Settings.skin`'s thickness). The slot of the spar is the I of the caps and the web: the caps'
  width (`constructions.section`'s cap_width, strips one wide, rods n wide) by their stack under the skin, top
  and bottom, and the web (`Settings.web_sheet`) between the caps' inner faces, all centered on the spar line
  (`feather.geometry.spar_x`), vertical in the rib's plane. A panel's slot holds its thickest cap (the layers
  end inside panels, as `builtup` lays them: `cap_layers_at`), so that it is one ruled cut; where a layer has
  ended, the caps' adhesive fills the step under the cap.
- H: one core per panel, from the leading edge to the web's front face, notched for the caps' front halves. The
  ply wraps the nose from the caps' aft edge on top round the leading edge to the caps' aft edge below: it
  overlaps the spar caps (`ply_overlap`, judged), which it ties to the nose.
- B', B: per panel a front core (leading edge to the slot) and an aft core (slot to where the core ends), from one
  block in three passes (top, bottom, slot; `constructions.build` counts 3). The core ends at one chord fraction
  along the half (`core_end_index`), so that neighbouring panels meet, where the thinnest of the panels' end
  sections is `core_edge_min` (judged) thick; aft of that, the skins run straight to the trailing edge, as the
  Mylar sheets bridge it, and bond there into a laminate 2 skins thick (constructions.constraints' comment): the
  wedge between them (as deep as the core's end, `core_edge_min` where the section is thinnest) is left to the
  laminating resin.
- Cloth patterns: each skin developed flat (spanwise u, arc length from the leading edge v), with `cloth_trim`
  (judged) all round; Mylar mold sheets: the same development with `mold_margin` (judged) for the bag.

`mass_check` compares the cores and skins with the mass model's (`constructions.section(...)["parts"]`).
"""

import json
from dataclasses import dataclass

import cadquery as cq
import numpy as np

from feather import constructions as cs
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import wing as wing_cad
from feather.cad.parts import FlatPart, SolidPart

MM = 1e3  # Millimeters per meter
spacing = 1.5  # Of the points along each curved segment, at the bigger end of a panel [mm]
turn_step = 0.05  # And at most this turn [rad] between them, so the leading edge is resolved: chord error < 0.01 mm
section_points = 400  # Points on each surface of `feather.cad.wing.section`'s sections, for these (its default: 60)
# Hot-wire-cut foam does not hold a thin edge: the core stops where it is about 0.8 mm thick (hardware's note at
# trailing_edge_strip_area), or one cell, if more (judged): see `core_edge_min`.
core_edge_thickness = 0.8  # [mm], judged
cloth_trim = 10.0  # Trim margin of a cloth pattern, all round [mm] (judged)
mold_margin = 25.0  # Of a Mylar mold sheet past the skin, all round, for the bag's seal [mm] (judged)
mold_sheet_thickness = 0.25  # Polyester (Mylar) mold sheet, 0.010 in [mm] (judged; the model has none)
mold_sheet_density = 1390.0  # Polyester [kg/m^3]
# A foam block's margins past its panel's cores (`foam_block`) [mm], judged: 10 on the chord (the wire's lead-in and
# lead-out), 5 above and below (the cradle under the core); none on the span: the block is cut to the panel's length,
# its end faces the root and tip planes, where the templates are pinned and the cut files' paths are given
block_margin = (10.0, 5.0)  # (chord, depth) [mm] (judged)
skin_materials = {"B'": "carbon_tissue", "B": "glass", "H": "glass"}
FOAMED = ("H",) + cs._MOLDED


def _half(params) -> float:
    return params["span"] / 2 * MM


def _foam(params) -> dict:
    return hw.foam_cores[cs.settings_of(params).foam]


def core_edge_min(params) -> float:
    """The thinnest the core is cut at its aft end [mm]: `core_edge_thickness`, or one foam cell if thicker."""
    return max(core_edge_thickness, _foam(params)["cell_size"] * MM)


def skin_thickness(params) -> float:
    """[mm]: of the ply (H), the tissue (B') or the glass (B), `Settings.skin`."""
    return cs.settings_of(params).skin["thickness"] * MM


def skin_density(params) -> float:
    """[kg/m^3]: the skin's areal density over its thickness (`Settings.skin`), so a solid of it weighs as the model's."""
    skin = cs.settings_of(params).skin
    return skin["areal_density"] / skin["thickness"]


def panels(params: dict) -> list[tuple[float, float]]:
    """Each hot-wire panel's root and tip y [mm]: between the planform's breaks (`geometry.wing_breaks`)."""
    breaks = geo.wing_breaks(params) if "wing_station_eta" in params else np.array([0.0, 1.0])
    y = np.asarray(breaks, dtype=float) * _half(params)
    return [(float(a), float(b)) for a, b in zip(y[:-1], y[1:])]


def _panel_of(params, y) -> int:
    ends = [b for _, b in panels(params)]
    return int(min(np.searchsorted(ends, y - 1e-9), len(ends) - 1))


##### The spar caps' stack (as `feather.cad.builtup` lays the layers)


def cap_layers_at(params: dict, y) -> int:
    """
    Whole layers in each spar cap at span y [mm], by `feather.cad.builtup`'s rule exactly (`builtup.layers_at`), so
    that the slots hold the caps it lays: layer k runs from the root to the midpoint between the last analysis
    station with at least k layers (params["cap_layers"]) and the next, or to the tip, or to its own end where the
    design has one (params["cap_ends"]), which reproduces the model's trapezoidal mass; a strip layer above the first
    ends sooner where it would leave the web less than builtup.DEPTH_MIN (`builtup.cap_layer_ends`).
    """
    from feather.cad import builtup

    return builtup.layers_at(params, y)


def cap_size(params: dict, layers: int) -> tuple[float, float]:
    """A spar cap's (width, height) [mm] of `layers` layers of `Settings.cap_stock`: strips stack, rods bundle."""
    cap = hw.cap_stocks[cs.settings_of(params).cap_stock]
    if layers <= 0:
        return 0.0, 0.0
    if cap.get("bundled", False):
        return cap["width"] * layers * MM, cap["height"] * MM
    return cap["width"] * MM, cap["height"] * layers * MM


def panel_cap(params: dict, panel: int) -> tuple[float, float]:
    """The thickest cap (width, height) [mm] within a panel, the slot's: at its root end, as every layer runs from the
    wing's root to where it ends (`cap_layers_at`)."""
    return cap_size(params, cap_layers_at(params, panels(params)[panel][0]))


##### Sections


def _outer(params, y):
    """
    The outer section at y [mm]: (upper, lower), each (N, 2) (x, z) from the leading edge to the trailing edge. The
    untwisted `feather.cad.wing.section` (no trailing-edge thickening: aft of the core the skins make the edge), its
    points then turned nose-up by the twist about the spar as `wing.section` turns them, but not resampled: so vertex i
    is the same chord fraction of the airfoil at every y, and the leading edge stays closed (`wing.section` resamples
    the turned surfaces at the chord line's x, which holds the end value at a twisted leading edge, open there by up
    to 0.05 mm).
    """
    eta = y / _half(params)
    flat = dict(params, wing_twists=[0.0] * len(params["wing_twists"]))
    default, wing_cad.n_points = wing_cad.n_points, section_points
    try:
        x, zu, zl = wing_cad.section(flat, eta, te_thickness_min=0.0)
    finally:
        wing_cad.n_points = default
    t = np.radians(float(wing_cad.twist(params, eta)))
    x_spar = float(geo.spar_x(params, eta)) * MM
    aft = x - x_spar

    def turned(z):
        return np.column_stack([x_spar + aft * np.cos(t) + z * np.sin(t), z * np.cos(t) - aft * np.sin(t)])

    return turned(zu), turned(zl)


def _normals(poly):
    """Unit normals to the left of each edge of a closed polygon (inward if it is counterclockwise)."""
    t = np.roll(poly, -1, axis=0) - poly
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.column_stack([-t[:, 1], t[:, 0]])


def offset(poly: np.ndarray, d: float) -> np.ndarray:
    """A closed counterclockwise polygon offset outward by d [mm] (inward if negative), each vertex along the miter
    of its two edges' normals: exact on straight edges and square corners, and on curves to O(d^2 / radius)."""
    n2 = -_normals(poly)  # Outward, of edge i (i to i + 1)
    n1 = np.roll(n2, 1, axis=0)  # Of edge i - 1
    same = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1) < 1e-12
    n2[same] = n1[same]  # A repeated point keeps its neighbour's normal
    prev_same = np.roll(same, 1)
    n1[prev_same] = n2[prev_same]
    miter = (n1 + n2) / np.maximum(1 + np.sum(n1 * n2, axis=1), 0.2)[:, None]
    return _untangle(poly + d * miter)


LOOP_SPAN = 24  # Edges apart, at most, of two edges that an offset's local loop crosses (`_untangle`; judged)


def _untangle(poly: np.ndarray) -> np.ndarray:
    """
    A closed polygon with its offset's local loops cut off, vertex for vertex: where edge i crosses edge j (at most
    `LOOP_SPAN` edges on, round the polygon) at X, vertices i + 1 to j move onto the straight lines from vertex i to X
    and from X to vertex j + 1, evenly, the middle one to X: the trimmed offset of a curve sharper than the offset (a
    leading edge of radius under the skin's thickness), with no repeated points. A polygon without such crossings
    comes back as it is.
    """
    n = len(poly)
    out = poly.copy()
    for k in range(2, min(LOOP_SPAN, n - 1) + 1):  # Edge i against edge i + k, the nearest crossings first
        a, b = out, np.roll(out, -1, axis=0)
        c, e = np.roll(a, -k, axis=0), np.roll(b, -k, axis=0)
        r, q = b - a, e - c
        den = r[:, 0] * q[:, 1] - r[:, 1] * q[:, 0]
        ok = np.abs(den) > 1e-15
        w = c - a
        t = np.where(ok, (w[:, 0] * q[:, 1] - w[:, 1] * q[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / np.where(ok, den, 1), -1)
        for i in np.flatnonzero(ok & (t > 0) & (t < 1) & (u > 0) & (u < 1)):
            x, m = a[i] + t[i] * r[i], (k + 1) // 2  # The crossing; vertex i + m goes to it
            f = np.arange(1, k + 1)[:, None]
            out[(i + f[:, 0]) % n] = np.where(f <= m, a[i] + f / m * (x - a[i]), x + (f - m) / (k + 1 - m) * (e[i] - x))
    return out


@dataclass
class _Curves:
    """The section at one y: outer surfaces P and the foam's surfaces Q (P inset by the skin), each from the leading
    edge aft, vertex by vertex together."""

    y: float
    upper: np.ndarray  # (N, 2) outer, LE to TE
    lower: np.ndarray
    upper_in: np.ndarray  # Inset
    lower_in: np.ndarray
    x_spar: float


def _curves(params, y) -> _Curves:
    upper, lower = _outer(params, y)
    n = len(upper)
    closed = np.vstack([lower, upper[:0:-1]])  # Counterclockwise: lower LE to TE, upper TE back to the LE
    inset = offset(closed, -skin_thickness(params))
    lower_in = inset[:n]
    upper_in = np.vstack([inset[:1], inset[n:][::-1]])
    return _Curves(y, upper, lower, upper_in, lower_in, float(geo.spar_x(params, y / _half(params))) * MM)


def _at(curve, x):
    """The fractional vertex index of a curve (x increasing from the leading edge) where it reaches x."""
    xs = np.maximum.accumulate(curve[:, 0])
    i = np.interp(x, xs, np.arange(len(curve)))
    return float(i) if np.ndim(x) == 0 else i


def _z(curve, x):
    z = np.interp(_at(curve, x), np.arange(len(curve)), curve[:, 1])
    return float(z) if np.ndim(x) == 0 else z


def _take(curve, i0, i1):
    """The polyline of `curve` from fractional index i0 to i1 (either way round)."""
    lo, hi = min(i0, i1), max(i0, i1)
    idx = np.arange(len(curve))
    inner = [curve[i] for i in idx if lo < i < hi]
    ends = [np.array([np.interp(t, idx, curve[:, 0]), np.interp(t, idx, curve[:, 1])]) for t in (lo, hi)]
    out = np.array([ends[0]] + inner + [ends[1]])
    return out if i0 <= i1 else out[::-1]


class Arc:
    """A stretch of a section's curve, from fractional vertex index i0 to i1 (either way round). Vertex i of every
    section is at the same chord fraction (`feather.cad.wing.section`'s points), so equal indices at a panel's ends
    lie on one ruling of the planform."""

    def __init__(self, curve, i0, i1):
        self.curve, self.i0, self.i1 = curve, float(i0), float(i1)

    def at(self, f):
        idx = np.arange(len(self.curve))
        return np.column_stack([np.interp(f, idx, self.curve[:, 0]), np.interp(f, idx, self.curve[:, 1])])

    def poly(self):
        return _take(self.curve, self.i0, self.i1)


def _core_end_index(params, c: _Curves) -> float:
    """The fractional vertex index where the molded core ends at one section: the first point aft of its thickest
    where it is thinner than `core_edge_min`, or the trailing edge."""
    x = np.linspace(c.x_spar, c.upper_in[-1, 0], 2000)
    t = _z(c.upper_in, x) - _z(c.lower_in, x)
    i0 = int(np.argmax(t))
    thin = np.nonzero(t[i0:] < core_edge_min(params))[0]
    if not len(thin):
        return float(len(c.upper_in) - 1)
    j = i0 + thin[0]
    return _at(c.upper_in, float(np.interp(core_edge_min(params), [t[j], t[j - 1]], [x[j], x[j - 1]])))


def core_end_index(params: dict, panel: int) -> float:
    """Where the molded core ends in a panel, as a fractional vertex index (a chord fraction): the most forward of every
    panel end's (`_core_end_index`). One chord fraction along each panel makes its end one ruling, at least
    `core_edge_min` thick along it; the same at both sides of every joint makes neighbouring panels' cores meet
    there: so one for the whole half. (`panel` is kept for the callers: the end does not depend on it.)"""
    key = ("core_end", json.dumps(params, sort_keys=True, default=str))
    if key not in _cache:
        ys = sorted({y for ends in panels(params) for y in ends})
        _cache[key] = min(_core_end_index(params, _curves(params, y)) for y in ys)
    return _cache[key]


@dataclass
class Slot:
    """The spar's slot at one y [mm]: the caps' void, x_front to x_aft, `stack` deep under each surface's foam (the
    cap laid against the skin, so its inner face parallel to the surface's chord across its width), and the web's,
    x_web_front to x_web_aft, between the caps' inner faces."""

    x_front: float
    x_aft: float
    x_web_front: float
    x_web_aft: float
    stack: float
    upper: tuple  # z of the foam's upper surface at x_front and x_aft
    lower: tuple
    caps: bool

    def floor_upper(self, x):  # The upper cap's inner face
        f = (x - self.x_front) / (self.x_aft - self.x_front)
        return (1 - f) * self.upper[0] + f * self.upper[1] - self.stack

    def floor_lower(self, x):
        f = (x - self.x_front) / (self.x_aft - self.x_front)
        return (1 - f) * self.lower[0] + f * self.lower[1] + self.stack


def slot_at(params: dict, panel: int, c: _Curves) -> Slot:
    """The slot at the section `c` of `panel`: its caps the panel's thickest (`panel_cap`), its web
    `Settings.web_sheet`, centered on the spar line. Raises ValueError if the caps leave no room for the web."""
    width, stack = panel_cap(params, panel)
    t_web = cs.settings_of(params).web_sheet * MM
    xs = c.x_spar
    caps = stack > 1e-6
    xf, xa = (xs - width / 2, xs + width / 2) if caps else (xs - t_web / 2, xs + t_web / 2)
    s = Slot(xf, xa, xs - t_web / 2, xs + t_web / 2, stack, (_z(c.upper_in, xf), _z(c.upper_in, xa)),
             (_z(c.lower_in, xf), _z(c.lower_in, xa)), caps)
    if min(s.floor_upper(x) - s.floor_lower(x) for x in (s.x_web_front, s.x_web_aft)) <= 0:
        raise ValueError(f"The spar caps ({stack:.2f} mm) leave no room for the web at y = {c.y:.1f} mm")
    return s


def _segments(params, panel: int, y: float) -> dict:
    """
    The outlines at y in panel `panel`, as ordered segments: "curve" segments (an `Arc`) are resampled in `matched`,
    "line" segments (a polyline) keep their vertices; the same topology at both ends of a panel, so that they match
    vertex by vertex. Returns {outline name: [(segment name, kind, polyline), ...]}, every outline counterclockwise.
    """
    kind = params["wing_construction"]
    c = _curves(params, y)
    s = slot_at(params, panel, c)
    up, lo, upi, loi = c.upper, c.lower, c.upper_in, c.lower_in
    i_front, i_aft = _at(loi, s.x_front), _at(loi, s.x_aft)  # Lower and upper share x (cosine points, tiny inset)
    j_front, j_aft = _at(upi, s.x_front), _at(upi, s.x_aft)

    def wall(x_out, x_web):
        """The slot's face at x_out: from the lower surface up round the web's face to the upper surface."""
        z_lo, z_up = _z(loi, x_out), _z(upi, x_out)
        if not s.caps:
            return np.array([[x_web, z_lo], [x_web, z_up]])
        return np.array([[x_out, z_lo], [x_out, s.floor_lower(x_out)], [x_web, s.floor_lower(x_web)],
                         [x_web, s.floor_upper(x_web)], [x_out, s.floor_upper(x_out)], [x_out, z_up]])

    front_wall = wall(s.x_front, s.x_web_front)
    aft_wall = wall(s.x_aft, s.x_web_aft)
    out = {}
    if kind == "H":
        k = len(front_wall) // 2
        mid = (front_wall[k - 1, 1] + front_wall[k, 1]) / 2
        aft_lo = np.vstack([front_wall[:k], [[front_wall[k - 1, 0], mid]]])
        aft_up = np.vstack([[[front_wall[k, 0], mid]], front_wall[k:]])
        out["core"] = [("lower", "curve", Arc(loi, 0, i_front)), ("aft_lower", "line", aft_lo),
                       ("aft_upper", "line", aft_up), ("upper", "curve", Arc(upi, j_front, 0))]
        # The ply: outer surface from the caps' aft edge on top, round the leading edge, to it below; back inside
        jo_u, jo_l = _at(upi, s.x_aft), _at(loi, s.x_aft)
        out["skin"] = [("outer_upper", "curve", Arc(up, jo_u, 0)), ("outer_lower", "curve", Arc(lo, 0, jo_l)),
                       ("end_lower", "line", np.array([_take(lo, 0, jo_l)[-1], _take(loi, 0, jo_l)[-1]])),
                       ("inner_lower", "curve", Arc(loi, jo_l, 0)), ("inner_upper", "curve", Arc(upi, 0, jo_u)),
                       ("end_upper", "line", np.array([_take(upi, 0, jo_u)[-1], _take(up, 0, jo_u)[-1]]))]
    else:
        ie = je = core_end_index(params, panel)
        (x_e, z_e_lo), (_, z_e_up) = Arc(loi, ie, ie).at(ie)[0], Arc(upi, je, je).at(je)[0]
        if x_e - s.x_aft < core_edge_min(params):
            raise ValueError(
                f"Panel {panel + 1}'s {cs.settings_of(params).foam} core ends {x_e - s.x_aft:.2f} mm aft of the spar's slot "
                f"at y = {y:.1f} mm: the section is thinner than the core's edge ({core_edge_min(params):g} mm) almost "
                f"from the spar on, too thin for a hot-wired aft core. Thicken the aft section or use a finer foam.")
        mid = (z_e_lo + z_e_up) / 2
        out["core_front"] = [("lower", "curve", Arc(loi, 0, i_front)), ("wall", "line", front_wall),
                             ("upper", "curve", Arc(upi, j_front, 0))]
        out["core_aft"] = [("lower", "curve", Arc(loi, i_aft, ie)),
                           ("end", "line", np.array([[x_e, z_e_lo], [x_e, mid], Arc(upi, je, je).at(je)[0]])),
                           ("upper", "curve", Arc(upi, je, j_aft)), ("wall", "line", aft_wall[::-1])]
        # The envelope of both cores (for the top and bottom passes and the templates)
        out["envelope"] = [("lower", "curve", Arc(loi, 0, ie)), ("end_lower", "line", np.array([[x_e, z_e_lo], [x_e, mid]])),
                           ("end_upper", "line", np.array([[x_e, mid], Arc(upi, je, je).at(je)[0]])), ("upper", "curve", Arc(upi, je, 0))]
        # Skins: outer surface to the core's end, then straight to the trailing edge, where they meet as a laminate
        te = (up[-1] + lo[-1]) / 2
        t = skin_thickness(params)
        po_u, po_l = _take(up, 0, je), _take(lo, 0, ie)
        out["skin_upper"] = [("outer", "curve", Arc(up, je, 0)), ("le", "line", np.array([up[0], upi[0]])),
                             ("inner", "curve", Arc(upi, 0, je)), ("bridge_in", "line", np.array([Arc(upi, je, je).at(je)[0], te])),
                             ("bridge_out", "line", np.array([te, te + [0, t], po_u[-1]]))]
        out["skin_lower"] = [("outer", "curve", Arc(lo, 0, ie)), ("bridge_out", "line", np.array([po_l[-1], te - [0, t], te])),
                             ("bridge_in", "line", np.array([te, [x_e, z_e_lo]])), ("inner", "curve", Arc(loi, ie, 0)),
                             ("le", "line", np.array([loi[0], lo[0]]))]
    # The slot (empty: the caps and the web fill it), counterclockwise
    if s.caps:
        out["slot"] = [("lower", "curve", Arc(loi, i_front, i_aft)), ("aft", "line", aft_wall),
                       ("upper", "curve", Arc(upi, j_aft, j_front)), ("front", "line", front_wall[::-1])]
    else:
        out["slot"] = [("lower", "line", np.array([front_wall[0], aft_wall[0]])), ("aft", "line", aft_wall),
                       ("upper", "line", np.array([aft_wall[-1], front_wall[-1]])), ("front", "line", front_wall[::-1])]
    return out


def _match_arcs(root: "Arc", tip: "Arc") -> list:
    """Two arcs at a panel's ends as polylines of as many points: the ends their own, and between them common
    fractional indices (one ruling of the planform each), spaced `spacing` apart along the longer arc."""
    rev = root.i0 > root.i1
    lo_r, hi_r = sorted((root.i0, root.i1))
    lo_t, hi_t = sorted((tip.i0, tip.i1))
    lo, hi = max(lo_r, lo_t), min(hi_r, hi_t)
    longer = root if _length(root.poly()) >= _length(tip.poly()) else tip
    inner = np.array([])
    if hi > lo:
        # A metric of arc length and turn (`spacing`, `turn_step`) along the longer arc, split evenly
        f = np.unique(np.concatenate([np.linspace(lo, hi, 2000), np.arange(np.ceil(lo), hi)]))
        pts = longer.at(f)
        d = np.diff(pts, axis=0)
        ds = np.linalg.norm(d, axis=1)
        heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        turn = np.abs(np.diff(heading, prepend=heading[0]))
        s = np.concatenate([[0], np.cumsum(ds / spacing + turn / turn_step)])
        n = max(2, int(np.ceil(s[-1])) + 1)
        inner = np.interp(np.linspace(0, s[-1], n)[1:-1], s, f)
    out = []
    for arc, (a, b) in ((root, (lo_r, hi_r)), (tip, (lo_t, hi_t))):
        poly = arc.at(np.concatenate([[a], inner, [b]]))
        out.append(poly[::-1] if rev else poly)
    return out


def _length(poly):
    return float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))


_cache = {}


def matched(params: dict, panel: int) -> dict:
    """
    Each outline of panel `panel` at its root and tip, matched vertex by vertex: {name: ([root polygon, tip polygon],
    segment index ranges {segment: (i0, i1)})}, polygons (N, 2) closed (the first point not repeated). Curved
    segments are resampled at equal fractions of their arc length, as many points at both ends.
    """
    key = (json.dumps(params, sort_keys=True, default=str), panel)
    if key not in _cache:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = _matched(params, panel)
    return _cache[key]


def _matched(params, panel):
    y0, y1 = panels(params)[panel]
    ends = [_segments(params, panel, y) for y in (y0, y1)]
    out = {}
    for name in ends[0]:
        polys, ranges, at = [[], []], {}, 0
        for k, (seg, kind, _) in enumerate(ends[0][name]):
            pieces = [e[name][k][2] for e in ends]
            if kind == "curve":
                pieces = _match_arcs(*pieces)
            elif len(pieces[0]) != len(pieces[1]):
                raise ValueError(f"Panel {panel}'s {name}.{seg} changes topology between its ends")
            for i in range(2):
                if k > 0 and np.linalg.norm(pieces[i][0] - polys[i][-1][-1]) > 1e-6:
                    raise ValueError(f"{name}.{seg} does not start where the outline's last segment ends")
                polys[i].append(pieces[i] if k == 0 else pieces[i][1:])
            m = len(pieces[0]) - (0 if k == 0 else 1)
            ranges[seg] = (at - (0 if k == 0 else 1), at + m - 1)
            at += m
        for p in polys:
            if np.linalg.norm(p[-1][-1] - p[0][0]) > 1e-6:
                raise ValueError(f"{name} does not close")
        out[name] = ([np.vstack(p)[:-1] for p in polys], ranges)  # The last point is the first
    return out


def segment(poly: np.ndarray, r: tuple) -> np.ndarray:
    """The points of a matched polygon's segment, its index range `r` (the last segment wraps to the first point)."""
    return poly[np.arange(r[0], r[1] + 1) % len(poly)]


def _interp_section(params, panel, y, cache=None):
    """The matched outlines at y within a panel: the ruled surface between its ends, as the hot wire cuts it."""
    y0, y1 = panels(params)[panel]
    m = matched(params, panel) if cache is None else cache
    f = (y - y0) / (y1 - y0)
    return {name: (1 - f) * polys[0] + f * polys[1] for name, (polys, _) in m.items()}


def section_layers(params: dict, y: float) -> list[tuple[str, str, np.ndarray]]:
    """
    The as-built section at span y [mm] in the rib's plane, (x, z) [mm]: (group, material, closed polygon,
    counterclockwise) of the foam ("core"), the skins ("skin"), and the slot for the caps and web ("slot", material
    "empty"). The ruled surface between the panel's ends, as cut. Empty for a construction without foam.
    """
    kind = params["wing_construction"]
    if kind not in FOAMED:
        return []
    sec = _interp_section(params, _panel_of(params, y), y)
    foam, skin = cs.settings_of(params).foam, skin_materials[kind]
    names = (["core"] if kind == "H" else ["core_front", "core_aft"])
    layers = [("core", foam, sec[n]) for n in names]
    layers += [("skin", skin, sec[n]) for n in (["skin"] if kind == "H" else ["skin_upper", "skin_lower"])]
    layers.append(("slot", "empty", sec["slot"]))
    return layers


##### Solids, patterns, parts


def _polygon_area(p):
    x, z = p.T
    return 0.5 * float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def _ruled_volume(polys) -> float:
    """[mm^3] of the ruled solid between matched polygons at a panel's ends (polys[0], polys[1]) over its length:
    the interpolated section's area is quadratic along it, so Simpson's rule is exact."""
    a0, a1 = _polygon_area(polys[0]), _polygon_area(polys[1])
    am = _polygon_area((polys[0] + polys[1]) / 2)
    return (a0 + 4 * am + a1) / 6


MIN_EDGE = 5e-7  # [mm] The shortest edge a ruled solid keeps (`ruled_solid`): over OpenCASCADE's 1e-7 mm (judged)


def ruled_solid(polys, y0: float, y1: float) -> cq.Solid:
    """The ruled solid between matched polygons (x, z) at y0 and y1 [mm]. A vertex whose edge on to the next is under
    `MIN_EDGE` at either end leaves both polygons (OpenCASCADE refuses an edge that short; the surface moves by less)."""
    edges = [np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) for p in polys]
    keep = (edges[0] >= MIN_EDGE) & (edges[1] >= MIN_EDGE)
    polys = [p[keep] for p in polys] if not keep.all() else polys
    wires = [cq.Wire.makePolygon([cq.Vector(px, y, pz) for px, pz in p], close=True) for p, y in zip(polys, (y0, y1))]
    return cq.Solid.makeLoft(wires, ruled=True)


def _parts_of_outline(params):
    """{outline name: (group, material, density [kg/m^3])} of the parts that the foam's outlines make."""
    kind = params["wing_construction"]
    foam_name, foam = cs.settings_of(params).foam, _foam(params)
    skin = (skin_materials[kind], skin_density(params))
    core = ("core", foam_name, foam["density"])
    if kind == "H":
        return {"core": core, "skin": ("skin",) + skin}
    return {"core_front": core, "core_aft": core, "skin_upper": ("skin",) + skin, "skin_lower": ("skin",) + skin}


def _develop(params, outline: str, segs: tuple, signs: tuple):
    """
    A skin developed flat: at the panels' ends and middles, its arc length from the leading edge along the outer
    curves `segs`, each counted up (sign +1) or down (-1) from it, against y [mm]. Returns (y, v_min, v_max).
    """
    ys, lo, hi = [], [], []
    for p, (y0, y1) in enumerate(panels(params)):
        m = matched(params, p)
        polys, ranges = m[outline]
        for f in (0.0, 0.5, 1.0) if p == 0 else (0.5, 1.0):
            poly = (1 - f) * polys[0] + f * polys[1]
            lengths = [_length(segment(poly, ranges[s])) for s in segs]
            ys.append(y0 + f * (y1 - y0))
            lo.append(-sum(L for sg, L in zip(signs, lengths) if sg < 0))
            hi.append(sum(L for sg, L in zip(signs, lengths) if sg > 0))
    return np.array(ys), np.array(lo), np.array(hi)


def _pattern_outline(y, lo, hi, margin):
    """The developed outline (u along the span, v round the section) grown by `margin`, counterclockwise."""
    u = np.concatenate([[y[0] - margin], y, [y[-1] + margin]])
    bottom = np.concatenate([[lo[0]], lo, [lo[-1]]]) - margin
    top = np.concatenate([[hi[0]], hi, [hi[-1]]]) + margin
    return np.vstack([np.column_stack([u, bottom]), np.column_stack([u, top])[::-1]])


def _patterns(params) -> list:
    kind = params["wing_construction"]
    skin = cs.settings_of(params).skin
    material = skin_materials[kind]
    grain = None if material == "carbon_tissue" else (1.0, 0.0)  # Tissue is a random mat; glass 0/90, warp spanwise
    t, rho = skin["thickness"] * MM, skin["areal_density"] / skin["thickness"]
    if kind == "H":
        devs = {"ply": _develop(params, "skin", ("outer_upper", "outer_lower"), (1, -1))}
    else:
        devs = {"skin_upper": _develop(params, "skin_upper", ("outer", "bridge_out"), (1, 1)),
                "skin_lower": _develop(params, "skin_lower", ("outer", "bridge_out"), (-1, -1))}
    out = []
    for name, (y, lo, hi) in devs.items():
        marks = [np.column_stack([y, np.zeros_like(y)])]  # The leading edge's line
        out.append(FlatPart(
            name=f"{name}_pattern", group="skin_pattern", material=material, thickness=t, density=rho,
            outline=_pattern_outline(y, lo, hi, cloth_trim), grain=grain, marks=marks, frame="own",
            label=f"{name} pattern, {material}: u spanwise from the root, v arc length from the LE (up +); "
                  f"trim {cloth_trim:g} mm all round (judged)"))
        if kind in cs._MOLDED:
            out.append(FlatPart(
                name=f"{name}_mold_sheet", group="mold_sheet", material="mylar_sheet", thickness=mold_sheet_thickness,
                density=mold_sheet_density, outline=_pattern_outline(y, lo, hi, mold_margin), grain=None, marks=marks,
                frame="own", label=f"{name} Mylar mold sheet, {mold_sheet_thickness} mm: {mold_margin:g} mm past the "
                                   f"skin for the bag (judged)"))
    return out


def foam_block(params: dict, panel: int) -> dict:
    """The panel's foam block [mm]: its datum (x0, z0) in the wing half's frame, size (x, y, z), and the faces' y.
    The block's faces are the panel's root and tip planes; it holds both ends' cores with `block_margin` on the chord
    and the depth, out to whole mm. The one source of a block's size: the cut files'
    headers, the templates and the drawings take it from here."""
    y0, y1 = panels(params)[panel]
    polys = [p for name, (ps, _) in matched(params, panel).items() if name.startswith("core") or name == "envelope"
             for p in ps]
    pts = np.vstack(polys)
    mx, mz = block_margin
    x0, z0 = np.floor(pts.min(axis=0) - [mx, mz])
    x1, z1 = np.ceil(pts.max(axis=0) + [mx, mz])
    return dict(x0=float(x0), z0=float(z0), size=(float(x1 - x0), float(y1 - y0), float(z1 - z0)), y0=y0, y1=y1)


def parts(params: dict) -> list:
    """
    The foam's parts of the right half (`mirrored_twin`), wing half frame: per panel the cores and the skins (thin
    solids, their density the skin's areal density over its thickness), the cloth patterns and Mylar mold sheets
    (flat, frame "own"), and the foam blocks (group "foam_block", for the BOM: stock, not flown). The hot-wire
    templates are `feather.cad.hotwire.templates`. Empty for a construction without foam.
    """
    kind = params["wing_construction"]
    if kind not in FOAMED:
        return []
    foam_name, foam = cs.settings_of(params).foam, _foam(params)
    roles = _parts_of_outline(params)
    out = []
    for p, (y0, y1) in enumerate(panels(params)):
        m = matched(params, p)
        for name, (group, material, rho) in roles.items():
            out.append(SolidPart(name=f"panel{p + 1}_{name}", group=group, material=material, density=rho,
                                 shape=ruled_solid(m[name][0], y0, y1), label=f"panel {p + 1}, y {y0:.1f} to {y1:.1f} mm"))
        b = foam_block(params, p)
        X, Y, Z = b["size"]
        box = cq.Solid.makeBox(X, Y, Z, cq.Vector(b["x0"], y0, b["z0"]))
        out.append(SolidPart(name=f"panel{p + 1}_block", group="foam_block", material=foam_name, density=foam["density"],
                             shape=box, label=f"{foam_name} block {Y:.1f} x {X:.0f} x {Z:.0f} mm (span x chord x depth)"))
    return out + _patterns(params)


def mass_check(params: dict) -> list[tuple[str, float, float]]:
    """
    (group, CAD mass of both halves [kg], the model's [kg]) of the cores ("core") and skins ("skin"): the CAD's from
    the ruled panels' volumes (exact: `_ruled_volume`), the model's from `constructions.section(...)["parts"]`,
    mass per length integrated along both halves by the trapezoidal rule at the wing's stations.
    """
    kind = params["wing_construction"]
    if kind not in FOAMED:
        return []
    roles = _parts_of_outline(params)
    cad = {"core": 0.0, "skin": 0.0}
    for p, (y0, y1) in enumerate(panels(params)):
        m = matched(params, p)
        for name, (group, _, rho) in roles.items():
            cad[group] += 2 * _ruled_volume(m[name][0]) * (y1 - y0) * 1e-9 * rho
    ws = cs.wing_structure(params)
    model_names = {"core": "nose_core", "skin": "nose_skin"} if kind == "H" else {"core": "core", "skin": "skins"}
    out = []
    for group, name in model_names.items():
        mpl = np.asarray(ws["section"]["parts"][name][0], dtype=float)
        out.append((group, cad[group], float(2 * np.trapezoid(mpl, ws["y"]))))
    return out


def _per_panel(params, fn) -> float:
    """fn(panel, y) [per mm of span] integrated along the half by Simpson's rule on each panel [x mm]."""
    total = 0.0
    for p, (y0, y1) in enumerate(panels(params)):
        v = [fn(p, y) for y in (y0, (y0 + y1) / 2, y1)]
        total += (v[0] + 4 * v[1] + v[2]) / 6 * (y1 - y0)
    return total


def mass_reconciliation(params: dict) -> dict:
    """
    What makes the CAD's cores and skins differ from the model's (`mass_check`), both halves [kg]: {group: {cause:
    mass the CAD has less (+) or more (-) than the model}}, and under "residual" what they leave unexplained.

    Core: the model counts foam over the airfoil's whole section (B', B) or its whole nose to the spar line (H). The
    CAD's foam leaves out the slot of the caps and web (H: its half ahead of the spar line), the skins' own thickness,
    and (B', B) the section aft of the core's end (`core_end_index`: one chord fraction along the half, where its
    thinnest section is `core_edge_min` thick). Skin: H's ply laps over the caps'
    aft halves, aft of the spar line where the model's ends.
    """
    kind = params["wing_construction"]
    if kind not in FOAMED:
        return {}
    rho = _foam(params)["density"] * 1e-9 * 2  # kg/mm^3, both halves
    t = skin_thickness(params)
    areal = cs.settings_of(params).skin["areal_density"] * 1e-6 * 2  # kg/mm^2, both halves

    def slot_area(p, y):
        return _polygon_area(_interp_section(params, p, y, matched(params, p))["slot"])

    def closed(c, inset=False):
        lo, up = (c.lower_in, c.upper_in) if inset else (c.lower, c.upper)
        return np.vstack([lo, up[:0:-1]])

    out = {"core": {}, "skin": {}}
    if kind == "H":
        def nose_arc(p, y):
            c = _curves(params, y)
            return _length(_take(c.upper, _at(c.upper, c.x_spar), 0)) + _length(_take(c.lower, 0, _at(c.lower, c.x_spar)))

        def lap(p, y):
            c = _curves(params, y)
            s = slot_at(params, p, c)
            return sum(_length(_take(curve, _at(curve, c.x_spar), _at(curve, s.x_aft))) for curve in (c.upper, c.lower))

        out["core"]["slot ahead of the spar line (caps' notches, half the web)"] = rho * _per_panel(params, lambda p, y: slot_area(p, y) / 2)
        out["core"]["the ply's thickness over the nose"] = rho * t * _per_panel(params, nose_arc)
        out["skin"]["the ply's lap over the caps' aft halves"] = -areal * _per_panel(params, lap)
    else:
        def aft_area(p, y):
            c = _curves(params, y)
            fe, n = core_end_index(params, p), len(c.upper_in) - 1
            return _polygon_area(np.vstack([_take(c.lower_in, fe, n), _take(c.upper_in, n, fe)]))

        def inset_area(p, y):
            c = _curves(params, y)
            return _polygon_area(closed(c)) - _polygon_area(closed(c, inset=True))

        out["core"]["slot of the caps and web"] = rho * _per_panel(params, slot_area)
        out["core"]["the skins' thickness"] = rho * _per_panel(params, inset_area)
        out["core"][f"aft of the core's end (one chord fraction along the half, where the thinnest section is "
                    f"{core_edge_min(params):g} mm thick)"] = rho * _per_panel(params, aft_area)
    for group, cad, model in mass_check(params):
        out[group]["residual"] = model - cad - sum(out[group].values())
    return out


def mass_notes(params: dict) -> list[str]:
    """Lines for the package's masses.txt: each group's CAD and model masses, and what makes them differ
    (`mass_reconciliation`)."""
    rec = mass_reconciliation(params)
    lines = []
    for group, cad, model in mass_check(params):
        lines.append(f"{group}: CAD {cad * 1e3:.2f} g, model {model * 1e3:.2f} g ({(cad / model - 1) * 100:+.1f}%), both halves")
        for cause, m in rec[group].items():
            lines.append(f"  {'less' if m >= 0 else 'more'} in the CAD, {cause}: {abs(m) * 1e3:.2f} g")
    return lines
