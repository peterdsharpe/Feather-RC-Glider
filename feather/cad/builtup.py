"""
The ribbed structure of Feather's wing, and every construction's spar, as parts (`feather.cad.parts`): the ribs,
riblets, rib caps, D-box sheets, leading- and trailing-edge strips and films of the built-up wings A and A' and of
H's aft section, and the spar caps, shear web and dihedral brace of all five constructions (A, A', H, B', B; the
foam and skins of H, B' and B are `feather.cad.cores`'). The right half, in the wing half's frame
(`feather.cad.wing`: x aft along the root chord, y outboard along the surface before the dihedral, z up, origin at
the root leading edge), each part with `mirrored_twin` True unless it says otherwise. Millimeters throughout.

Every size is the model's (`feather.constructions`, `feather.geometry`, `feather.hardware`); what the model leaves
open is a named constant here, marked "judged". The section at a span station is laid out in its chord's frame
(x' aft along the chord from the leading edge, z' normal to it), then turned nose-up about the spar by the
built-in twist, as `feather.cad.wing.section` and the loft turn it:

- the outer surface is the station's airfoil (`geometry.wing_airfoil_at`) at its chord, sampled as
  `wing.section` samples it but more densely (`N_SURFACE`), with no trailing-edge thickening (a carbon strip
  makes the trailing edge here, not foam). Behind the spar caps of an open bottom (A, H) its lower
  side is the ribs' own lower edge (`constructions.rib_edge`): their depth falls evenly to the trailing-edge strip;
- skins lie inside it: an inset of the outer contour normal to the surface, by the D-box sheet (A, A') or the skin
  (H's ply, B' and B's molded skin, `Settings.skin`) over the nose and the spar caps, and by the rib caps'
  thickness on the rib tails;
- the spar caps lie on the skin's inside at the spar line, centered on it and tilted to the surface's slope there:
  strips stack (layer 1 against the skin), rods bundle side by side, one high. Layer k of a cap runs from the
  plane of symmetry to the midpoint between the last analysis station with at least k layers
  (`params["cap_layers"]`, rounded to whole layers) and the next, or to the tip; or, where the design says so, to its
  own end (`params["cap_ends"]`): so the CAD's caps weigh what the model's trapezoidal rule gives. (The model takes
  the caps flat; tilted, their edges take up to slope x width / 2 of the web's room: `conflicts` lists where the
  stacks then meet);
- the web (`Settings.web_sheet`, grain vertical) is centered on the spar line between the stacks' inner faces, from
  the brace's end to where they leave it `WEB_DEPTH_MIN`; outboard of there a strip of the leading edge's 1/16 in square
  balsa, grain along the span, sanded to a wedge, fills the gap between the caps (`web_span`);
- ribs (`Settings.rib_sheet`, grain along the chord; the riblets and gussets are of `Settings.riblet_sheet`) are cut apart at the web into a nose (A, A': from the leading-
  edge strip's aft face to the web's front face) and a tail (from the web's aft face, or the brace's, to the
  trailing-edge strip's front edge, `constructions._rib_tail_gate`), notched for the caps;
- the D-box (`Settings.dbox_sheet`, grain spanwise) runs from the leading edge, where the top and bottom sheets
  meet over the leading-edge strip, round the nose to the spar caps' aft edge, top and bottom, developed flat by
  unfolding its mid-surface (`_develop`: true to 0.02% in every direction), in one length, cut by hand from a sheet as sold,
  or, of a longer half, in pieces that end on ribs. At the root the top one has a tongue (`_root_tongue`) that closes the corner over the brace. A D-box sheet or film has no rigid placement: its `placement` is None, and its attribute
  `formed` holds its formed surface's 3-D rows (`formed_shape` makes the CadQuery shape);
- a ply of light glass, its threads at 45 deg to the span, may lie on the outside of the top sheet or of both (`Settings.dbox_glass`), from the root to
  a rib (`constructions.glass_end`), as far back as the sheet, but for the top one's tongue: outside the airfoil by its thickness, as the film is. Each sheet is glassed before it is glued on, lying where it will be
  (the top one on the closed frame, the bottom one in the cradle), so that it can be weighed first (`glass_budget`);
- the leading-edge strip is a square of `Settings.le_strip_area` at the nose inside the D-box, its front face at the
  sheet's inside at the leading edge, centered between the sheets, its front corners sanded to the sheet's inside
  (judged shape); the rib noses butt against its aft face (a flat seat);
- the trailing-edge strip (`Settings.te_strip`, carbon) lies flat over the last of the chord, on the mean line
  from its point at the strip's front edge to the trailing edge's (it stands proud of a trailing edge thinner than
  the strip, under the film). It runs on through a rib where it springs into place, as where the trailing edge runs nearly
  straight on (`te_runs`); elsewhere it is mitred on the rib, and under each such joint a splice of the same strip carries the
  bending of the films' pull across it (`te_splices`). The leading-edge strip, of balsa, and the rod ahead of it bend round
  the edge's turns, and are cracked, or cut, only at those too sharp for that (`turns`);
- the root rib has no nose: the wing mount's block fills the D-box there, across both halves (`wing_mount.root_block`), and the root
  rib caps' strips end on it;
- the root rib's tail stands behind the brace's way in, clear of the caps: a balsa gusset behind the brace, `_root_gusset`,
  joins it to them and to the web;
- the rib caps carry each rib tail's moment past the spar, on A and A' (`Station.over_spar`): both run on, over and under the
  spar caps and along the nose's edges, nearly to the leading-edge strip, under the D-box's sheets. Where they cross the spar caps the sheet's inside is pressed in by
  their thickness; ahead of there they lie in the nose's edges, which are cut lower by as much;
- rib caps (carbon, `hw.rib_cap_width` x `rib_cap_thickness`) run on each rib tail's top and bottom edges from the
  spar caps' aft edge (or the brace's aft face) onto the trailing-edge strip. Their aft ends are sanded to a scarf on
  the inside (`Station.rib_cap_thickness_at`): from full thickness where the balsa ends (too thin to cut, `DEPTH_MIN`,
  or `RIB_CAP_SCARF` ahead of the strip) to what the section leaves above and below the strip at its front edge, and
  then to nothing, lapped on the strip and glued to it (under a joint of the strip they end at its front edge, on the splice; under an
  open bottom all the bottom ones do, as the rib's end is deeper than the strip, which lies close under the top cap);
- the films (Mylar, `Settings.mylar`) cover the top aft of the spar caps (A, H) and the bottom too (A'), cut with a
  `FILM_GLUE_MARGIN` all round (judged).

Ribs: `rib_stations`. The root rib stands in the plane of symmetry as the dihedral puts it (canted by the
dihedral in the half's frame, its back face on that plane), so that it meets its twin's: it is higher than the section by
1 / cos(dihedral), and the wing's surface leans against it by the dihedral. Its edges, cut square with room for it (`FlatPart.as_cut`), are beveled
by as much (`FlatPart.slant`; `jig`'s bevel guide), and its strips and the film lie flat on them, in the surface: the strips bend a little
edgewise for that (`root_strip`). The other ribs, and the D-box sheets' root edges, stay square: the taper and the sweep leave at most 0.15 mm
between a rib's edge and what lies on it, and at the ends of a rib up to 0.2 mm either side of its middle, where the glue, or a stroke with a sanding stick, takes it up. The tip is the last rib
(judged: the model's planform ends square at the tip chord, and a tip block would add mass and span that it does
not count). Riblets (A, A'): round(s / riblet_spacing) - 1 in each bay, evenly spaced: noses as the ribs', of thinner balsa and without carbon, in one piece
between the D-box's two sheets (the same shear flow runs in both), with a hole where the nose is deep enough (`_riblet_hole`).

In the building jig (`feather.cad.jig`), on a board at z = `board_z(params)` of the half's frame, each rib's tail lies on its bottom cap, glued on
before, and that in two printed seats: it is cut with nothing to come off later. The noses lie on the D-box's bottom sheet, or, on H, the foam nose does in its cradle.

Dihedral joint: a brace of 7075-T6 aluminium plate (not plywood, because the caps meet end to end in the
plane of symmetry and the brace alone carries the root's ultimate bending moment across it, only as deep as the web: some
340 MPa on Feather; and not carbon plate, whose fibres its arms would cross: `hw.brace_strength`), standing on edge between the stacks' inner faces in the web's place (the web starts at its
ends), its edges glued to the caps' inner faces with epoxy. Two things size it, at the root's ultimate moment
(`feather.structure`), times `FITTING_FACTOR`: its section modulus, at `BRACE_STRENGTH` with a margin of `BRACE_MARGIN`; and
its bond, which takes each cap's force (that moment over the caps' distance) through the area where the brace's edge lies on
the cap, at `BRACE_BOND_STRENGTH` with a margin of `BRACE_BOND_MARGIN` (`_brace`). Each half slides onto it along its own spar caps
(`slide_direction`), so its edges are no deeper than the gap between the caps anywhere on that way (`_brace_edges`), and the
root rib is open over it (`_brace_way`). It leans as the caps do (`_brace_lean`), and so has square edges: nothing to file but its outline. It is one flat part in the airplane's frame (`mirrored_twin` False), straight across
the swept spar's V, which it crosses halfway along each arm: the sweep, not the arm, then limits the area. The rib
pieces it passes end at its faces; on H, B' and B the foam is relieved by hand where it stands.

Run `python -m feather.cad.builtup design.json [out_dir]` to write the half's structure as STEP.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from feather import constructions as C
from feather import geometry as geo
from feather import hardware as hw
from feather.cad.nesting import ROOM
from feather.cad.parts import MM, FlatPart, StockPart, _polygon_area

N_SURFACE = 241  # Points on each surface of a section (`wing.section` has 60; the offsets want more near the nose)
N_ARC = 81  # Points across a developed sheet (D-box, film) at each station
BOARD_ROOM = 10.0  # Under the ribs' lowest point, down to the building board [mm] (judged: the jig's cradle under it, and fingers)
FILM_GLUE_MARGIN = 5.0  # All round a film's pattern [mm] (judged, as the brief says)
GLASS_MARGIN = 10.0  # Of the D-box's cloth beyond its sheet at the root, in front and behind, trimmed off once cured [mm] (judged: cloth cut on the bias frays at its edge)
GLASS_PRESSURE = 250.0  # Of the sandbags on it while it cures [Pa] (judged: to hold film and cloth down; three times that leaves 0.1 mm of sag between riblets in the glassed sheet)
FILM_LINE = 20e-3  # [kg/m^2] Of dry film adhesive where it is brushed on (judged)
DBOX_SHEET = (hw.balsa_sheet_length * MM - 14.0, hw.balsa_sheet_width * MM - 3.0)  # The largest D-box sheet, along the span and across [mm]: cut by hand from one as sold, its edges trued (judged)
DEPTH_MIN = 0.05  # Thinner than this [mm], a rib tail is not cut (judged: the Cricut's knife can't)
# The shallowest web that is cut, its grain vertical: as the shallowest rib tail (judged there: 1.0 mm)
WEB_DEPTH_MIN = hw.rib_tail_depth_min * MM
WEB_PIECE_MAX = ROOM[1]  # Of a web piece along the span [mm]: as wide as a sheet takes, its grain upright. Tape on its back carries it from the mat to the spar cap
WEDGE_MIN = 0.3  # Thinner than this [mm] the wedge outboard of the web is not sanded: epoxy with microballoons fills the rest (judged)
FILLER_DENSITY = 700.0  # [kg/m^3] Of that epoxy (judged)
RIB_CAP_SCARF = 3.0  # Of the rib caps' aft ends ahead of the trailing-edge strip, at least [mm] (judged: 10:1 or so)
JOINT_RAMP = hw.rib_cap_ramp * MM  # Behind the spar caps, over which a rib cap sinks under the D-box's sheet [mm]
JOINT_STEP = 8.0  # Ahead of the spar caps, over which the rib caps sink into the edges of the nose [mm] (judged, as JOINT_RAMP)
JOINT_NOSE = 2.0  # From the leading-edge strip to their front ends [mm] (judged: clear of its glue and its sanding)
RIBLET_HOLE = 10.0  # The shortest hole that a riblet is cut with, along the chord [mm] (judged: it saves 1 mg), where it is `Settings.riblet_hole` high
RIBLET_POST = 3.0  # And ahead of it and behind, at least [mm] (judged: twice that, as the grain crosses there)
ROOT_STRIP = 1.0  # How far the root ribs' run on ahead of the spar caps, on the block there [mm] (judged: clear of the wing's rear screw)
LE_ROD_GLUE = 0.01  # Between the leading edge's rod and its groove [mm] (judged: thin CA)
CORNER = 8.0  # Legs of the gusset in the tip's rear corner [mm] (judged, as TAIL_GUSSET)
SLIVER = 0.05  # Pieces of a boolean smaller than this [mm^2] are dropped
BRACE_PLATES = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)  # Sheet and plate as sold [mm] (judged: common stock)
BRACE_STRENGTH = hw.brace_strength  # In tension, as in bending [Pa]
BRACE_MARGIN = hw.brace_margin  # The least margin of its bending on that strength, `FITTING_FACTOR` in it (judged: for its filing)
BRACE_DENSITY = hw.brace_density  # [kg/m^3]
BRACE_ARM = 3.0  # Of the brace along each half, in web depths, at least (judged: Saint-Venant, the load spreads)
BRACE_ARM_MAX = 40.0  # [mm] (judged: ahead of the first riblets and ribs)
# Of slow-setting epoxy on abraded carbon and aluminium, the mean over the overlap at the ultimate load [Pa]. Judged: a third of the
# 31 MPa lap shear of a toughened epoxy (3M DP420) on etched aluminium (its data sheet, from memory: check), for a
# hand-abraded, uneven glue line and the shear's peaks at the overlap's ends. CA is brittle and takes no gap: not here.
BRACE_BOND_STRENGTH = hw.brace_bond_strength
# The least margin of that bond: its strength is judged, one half's is made blind, and nothing else holds the wing together.
BRACE_BOND_MARGIN = hw.joint_margin
BRACE_GLUE = hw.brace_glue * 1e3  # Of epoxy at the corner of each of its edges that comes nearest the cap, once home [mm] (judged: it slides in without wiping it off); `brace_gap` has the mean
BRACE_ROOM = 0.1  # Between its faces and the root ribs [mm] (judged)
GUSSET_LAP = 8.0  # Of the root rib's gusset on the web, outboard of the brace's end [mm] (judged: three web depths)
TAIL_GUSSET = 8.0  # Of the gussets of a rib tail outboard of the web, along the rib and along the caps [mm] (judged: as GUSSET_LAP)
GUSSET_RAISED = 1.0  # Its lower edge above the lower surface, behind the caps [mm] (judged: over the wing mount's lips, 0.8)
SPLICE_ARM = 3.0  # Of a trailing-edge splice either side of its joint, in strip widths, at least (judged, as BRACE_ARM)
SPLICE_FEATHER = 5.0  # Of each end of a splice, sanded to nothing [mm] (judged)
SPLICE_ARM_MAX = 20.0  # [mm] (judged)
LE_GLUE = 0.1  # The most that the glue fills between the leading edge's strip or rod and its seat [mm] (judged)
FITTING_FACTOR = hw.fitting_factor  # On a fitting's load, whose strength no test proves (CS 22.625)
_CACHE, _BRACES = {}, {}


##### Small 2-D geometry (numpy; boolean operations through OpenCASCADE's faces)


def _turn(points, t, x_spar, xs):
    """Chord frame (x' from the leading edge, z') to the half's (x, z): nose-up by t [rad] about the spar
    (x' = xs, z' = 0 to x = x_spar, z = 0), as `feather.cad.wing.section` turns the section."""
    p = np.asarray(points, dtype=float)
    aft, z = p[..., 0] - xs, p[..., 1]
    return np.stack([x_spar + aft * np.cos(t) + z * np.sin(t), z * np.cos(t) - aft * np.sin(t)], axis=-1)


def _unturn(points, t, x_spar, xs):
    p = np.asarray(points, dtype=float)
    dx, z = p[..., 0] - x_spar, p[..., 1]
    return np.stack([xs + dx * np.cos(t) - z * np.sin(t), dx * np.sin(t) + z * np.cos(t)], axis=-1)


def _offset(chain, d):
    """An open polyline offset by d to its left (inward on a counterclockwise contour), mitred at each vertex so that
    every offset segment is exactly d from its own."""
    p = np.asarray(chain, dtype=float)
    seg = np.diff(p, axis=0)
    n = np.stack([-seg[:, 1], seg[:, 0]], axis=1) / np.linalg.norm(seg, axis=1)[:, None]
    m = np.empty_like(p)
    m[0], m[-1] = n[0], n[-1]
    a, b = n[:-1], n[1:]
    m[1:-1] = (a + b) / (1 + np.sum(a * b, axis=1))[:, None]
    return p + d * m


def _cross(a, b):
    """The z of the cross product of 2-D vectors."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _area(points):
    return _polygon_area(points) if len(points) > 2 else 0.0


def _ccw(points):
    p = np.asarray(points, dtype=float)
    return p if _area(p) >= 0 else p[::-1]


def _face(points):
    import cadquery as cq

    vs = [cq.Vector(float(x), float(z), 0.0) for x, z in _dedupe(points)]
    return cq.Face.makeFromWires(cq.Wire.makePolygon(vs, close=True))


def _dedupe(points, tol=1e-6):
    p = np.asarray(points, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > tol]
    p = p[keep]
    if np.linalg.norm(p[0] - p[-1]) <= tol:
        p = p[:-1]
    return p


def _outlines(shape):
    """The outer outlines (N, 2), counterclockwise, of the faces of a 2-D OpenCASCADE shape, largest first; slivers
    dropped."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools_WireExplorer

    out = []
    for face in shape.Faces():
        exp = BRepTools_WireExplorer(face.outerWire().wrapped)
        pts = []
        while exp.More():
            p = BRep_Tool.Pnt_s(exp.CurrentVertex())
            pts.append((p.X(), p.Y()))
            exp.Next()
        pts = _dedupe(pts)
        if len(pts) >= 3 and abs(_area(pts)) > SLIVER:
            out.append(_simplify(_ccw(pts)))
    return sorted(out, key=lambda q: -abs(_area(q)))


def _simplify(p, tol=1e-7):
    """Drops vertices on a straight line between their neighbours (OpenCASCADE splits edges at boolean seams)."""
    keep = []
    n = len(p)
    for i in range(n):
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > tol * max(1e-9, np.linalg.norm(c - a)):
            keep.append(b)
    return np.array(keep)


def _decimate(p, tol=0.01):
    """Douglas-Peucker on a closed polygon: the vertices that keep it within `tol` [mm], a tenth of what the knife can follow (judged)."""
    p = np.asarray(p, dtype=float)
    keep = np.zeros(len(p), bool)
    i0 = int(np.argmin(p[:, 0]))
    i1 = int(np.argmax(p[:, 0]))
    keep[[i0, i1]] = True
    stack = [(min(i0, i1), max(i0, i1)), (max(i0, i1), min(i0, i1) + len(p))]
    while stack:
        a, c = stack.pop()
        if c - a < 2:
            continue
        idx = np.arange(a + 1, c) % len(p)
        A, B = p[a % len(p)], p[c % len(p)]
        e = B - A
        L = np.linalg.norm(e)
        dist = np.abs(_cross(e, p[idx] - A)) / L if L > 0 else np.linalg.norm(p[idx] - A, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m % len(p)] = True
            stack += [(a, m), (m, c)]
    p = p[keep]
    while len(p) > 4:  # A step shorter than the knife can follow goes too: of its two corners the one that is missed least
        length = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        i = int(np.argmin(length))
        if length[i] >= 10 * tol:
            break
        chords = [(k % len(p), p[k - 1], p[(k + 1) % len(p)]) for k in (i, i + 1 - len(p))]
        p = np.delete(p, min(chords, key=lambda q: abs(_cross(q[2] - q[1], p[q[0]] - q[1])) / np.linalg.norm(q[2] - q[1]))[0], axis=0)
    return p


def _box(x0, x1, z0, z1):
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], dtype=float)


def _bool(op, a, b):
    """op ('cut', 'fuse', 'intersect') of two faces or shapes."""
    out = getattr(a, op)(b)
    return out.clean() if op == "fuse" else out


def _branches(contour, i_le, outer, n_check=80):
    """An offset contour, given as upper (trailing edge to leading edge) then lower (leading edge to trailing edge)
    with the leading edge's vertex at i_le, split there into upper and lower branches, each leading edge to trailing
    edge. Where the inset is deeper than the nose's radius, the two branches cross ahead of the vertex (a swallowtail):
    they are cut at their last crossing ahead of mid-chord, which becomes the inset's leading edge (a nose with a
    corner, as attempt 12's A_strip_h5_b has at its root, crosses twice). Where they do not cross, but the inset has
    turned their first edges back on those of the `outer` contour (a corner inset by more than its edges are long), those
    edges go, and the next ones meet."""
    up, lo = contour[: i_le + 1][::-1], contour[i_le:]
    m, k = min(n_check, len(up) - 1), min(n_check, len(lo) - 1)
    p, q = up[:m][:, None], up[1 : m + 1][:, None]
    r, s = lo[:k][None, :], lo[1 : k + 1][None, :]
    d = _cross(q - p, s - r)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(r - p, s - r) / d
        u = _cross(r - p, q - p) / d
    hit = (np.abs(d) > 1e-15) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    hit[0, 0] = False  # The shared vertex
    with np.errstate(invalid="ignore"):
        hit &= p[..., 0] + np.nan_to_num(t) * (q - p)[..., 0] < np.ptp(contour[:, 0]) / 2
    if hit.any():
        i, j = np.argwhere(hit)[np.argmax(np.sum(np.argwhere(hit), axis=1))]
        x = up[i] + t[i, j] * (up[i + 1] - up[i])
        return np.vstack([[x], up[i + 1:]]), np.vstack([[x], lo[j + 1:]])

    def first_kept(b, o):  # The first edge that still runs its way
        return int(np.argmax(np.sum(np.diff(b, axis=0) * np.diff(o, axis=0), axis=1) > 0))

    i, j = first_kept(up, outer[: i_le + 1][::-1]), first_kept(lo, outer[i_le:])
    while (i or j) and i + 1 < len(up) and j + 1 < len(lo):
        a, b = up[i + 1] - up[i], lo[j + 1] - lo[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            t, u = _cross(lo[j] - up[i], b) / _cross(a, b), _cross(lo[j] - up[i], a) / _cross(a, b)
        if t >= 1 or u >= 1:  # Past an edge's end: the next
            i, j = i + (t >= 1), j + (u >= 1)
            continue
        x, inset = up[i] + t * a, np.linalg.norm(contour[0] - outer[0])
        if max(np.linalg.norm(x - up[i]), np.linalg.norm(x - lo[j])) < inset:  # Else nearly in line: no corner
            return np.vstack([[x], up[i + (t >= 0):]]), np.vstack([[x], lo[j + (u >= 0):]])
        break
    return up, lo


def _truncate(upper, lower, depth_min=0.0):
    """The two branches cut where they come within `depth_min` of each other aft of mid-chord (an inset deeper than
    half the trailing edge's thickness crosses there); returns (upper, lower) ending at the same x."""
    x = np.union1d(upper[:, 0], lower[:, 0])
    x = x[(x >= max(upper[0, 0], lower[0, 0])) & (x <= min(upper[-1, 0], lower[-1, 0]))]
    gap = np.interp(x, upper[:, 0], upper[:, 1]) - np.interp(x, lower[:, 0], lower[:, 1]) - depth_min
    mid = 0.5 * (x[0] + x[-1])
    bad = np.flatnonzero((gap <= 0) & (x > mid))
    if len(bad) == 0:
        end = min(upper[-1, 0], lower[-1, 0])
    else:
        j = bad[0]
        end = x[j] if j == 0 or gap[j - 1] <= 0 else x[j - 1] + (x[j] - x[j - 1]) * gap[j - 1] / (gap[j - 1] - gap[j])

    def cut(b):
        k = b[:, 0] < end - 1e-9
        return np.vstack([b[k], [[end, np.interp(end, b[:, 0], b[:, 1])]]])

    return cut(upper), cut(lower)


def _between(b, x0, x1):
    """The branch's points within [x0, x1], with its points at x0 and x1 interpolated."""
    k = (b[:, 0] > x0 + 1e-9) & (b[:, 0] < x1 - 1e-9)
    return np.vstack([[[x0, np.interp(x0, b[:, 0], b[:, 1])]], b[k], [[x1, np.interp(x1, b[:, 0], b[:, 1])]]])


def _simple(points) -> bool:
    """Whether a closed polygon is simple: no two non-adjacent edges cross (properly: by more than rounding)."""
    p = np.asarray(points, dtype=float)
    n = len(p)
    a, b = p[:, None], np.roll(p, -1, axis=0)[:, None]
    c, d = p[None, :], np.roll(p, -1, axis=0)[None, :]
    d1, d2 = _cross(b - a, c - a), _cross(b - a, d - a)
    d3, d4 = _cross(d - c, a - c), _cross(d - c, b - c)
    tol = 1e-9 * np.ptp(p, axis=0).max() ** 2
    hit = (d1 * d2 < -tol**2) & (d3 * d4 < -tol**2)
    i, j = np.indices((n, n))
    adjacent = (np.abs(i - j) <= 1) | (np.abs(i - j) == n - 1)
    return not np.any(hit & ~adjacent)


##### The section at a station


def _key(params):
    return json.dumps(params, sort_keys=True, default=lambda o: np.asarray(o).tolist())


def _half_span(params):
    return params["span"] / 2 * MM


def _dihedral(params):
    return np.radians(params["wing_dihedral"])


_ENDS = {}


def cap_layer_ends(params) -> np.ndarray:
    """y [mm] where each spar cap layer ends (layer 1 first): at the midpoint between the last analysis station with
    at least k layers (`params["cap_layers"]`, rounded to whole layers) and the next, or at the tip; of a design with
    `params["cap_ends"]`, where that says, the first at the tip (`constructions.cap_ends_built`); or, a strip layer
    above the first, sooner: where the stacks with it would leave the web less than `DEPTH_MIN` (without cap_ends, the model
    checks its caps' room, caps_fit, at the stations only, for its own fractional layers; whole layers carried to
    the midpoint can cross where the section thins between the stations). Layer 1 is never cut short, as the cap
    would stop; where even it leaves no web, the caps meet (`conflicts`). Rods bundle one high: a rod more takes no
    depth."""
    key = _key(params)
    if key in _ENDS:
        return _ENDS[key].copy()
    y = np.asarray(geo.wing_stations(params), dtype=float) * _half_span(params)
    if "cap_ends" in params:
        n, ends = np.zeros(0), (C.cap_ends_built(params) * _half_span(params)).tolist()
    else:
        n, ends = np.rint(np.asarray(params["cap_layers"], dtype=float)).astype(int), []
    for k in range(1, int(n.max()) + 1 if n.size else 1):
        j = np.flatnonzero(n >= k)
        if len(j) == 0:
            break
        j = j[-1]
        ends.append(y[-1] if j == len(y) - 1 else (y[j] + y[j + 1]) / 2)
    if not hw.cap_stocks[C.settings_of(params).cap_stock].get("bundled", False):
        for k in range(2, len(ends) + 1):
            room = lambda y_: Station(params, y_, n_layers=0).room(k) > DEPTH_MIN  # noqa: E731
            ys = np.r_[y[y < ends[k - 1]], ends[k - 1]]
            bad = [i for i, y_ in enumerate(ys) if not room(y_)]
            if bad and bad[0] == 0:  # No room at the root: no layer k, nor any above it
                del ends[k - 1:]
                break
            if bad:  # The room is linear in y within a panel (with a tip airfoil, quadratic): bisect the first span that loses it
                a, b = ys[bad[0] - 1], ys[bad[0]]
                while b - a > 1e-3:
                    a, b = ((a + b) / 2, b) if room((a + b) / 2) else (a, (a + b) / 2)
                ends[k - 1] = min(a, ends[k - 2])
    if len(_ENDS) > 64:
        _ENDS.clear()
    _ENDS[key] = np.array(ends)
    return _ENDS[key].copy()


def layers_at(params, y) -> int:
    """Spar cap layers present at span y [mm]."""
    return int(np.sum(cap_layer_ends(params) > y - 1e-6))  # A layer that ends at y is still there


_STATIONS = {}


def station(params, y) -> "Station":
    """`Station(params, y)`, memoized."""
    key = (_key(params), round(float(y), 6))
    if key not in _STATIONS:
        if len(_STATIONS) > 4000:
            _STATIONS.clear()
        _STATIONS[key] = Station(params, y)
    return _STATIONS[key]


class Station:
    """The section's geometry at span y [mm], in its chord's frame (x' from the leading edge, z' normal), with what
    turns it into the half's frame (`to_half`)."""

    def __init__(self, params, y, n_layers=None):
        C.built_as_drawn(params)
        self.params = params
        self.sv = C.settings_of(params)
        self.kind = self.sv.construction
        hs = _half_span(params)
        self.y = float(y)
        self.eta = float(np.clip(y / hs, 0.0, 1.0))
        eta = self.eta
        self.c = float(np.asarray(geo.wing_chords(params, eta)).ravel()[0]) * MM
        self.t = np.radians(float(np.asarray(geo.wing_twists(params, eta)).ravel()[0]))
        self.x_spar = float(geo.spar_x(params, eta)) * MM
        self.xs = params["spar_x_over_c"] * self.c
        airfoil = geo.wing_airfoil_at(params, eta)  # The station's own
        self.cap = hw.cap_stocks[self.sv.cap_stock]
        self.bundled = bool(self.cap.get("bundled", False))
        w_full = self.cap["width"] * MM * (max(1, len(cap_layer_ends(params))) if self.bundled else 1)
        self.x_cap_front = self.xs - w_full / 2  # Of the widest stack (at the root), so that the D-box ends one way
        self.x_cap_aft = self.xs + w_full / 2
        u = (1 - np.cos(np.linspace(0, np.pi, N_SURFACE))) / 2
        for corner in C.wing_lower_side(params, eta, u, self.x_cap_aft / self.c)[1]:  # A point where the ribs' lower edge changes
            u[np.argmin(np.abs(u - corner))] = corner
        self.x_over_c = u
        up = np.stack([u * self.c, airfoil.upper_coordinates(u)[:, 1] * self.c], axis=1)
        lo = np.stack([u * self.c, C.wing_lower_side(params, eta, u, self.x_cap_aft / self.c)[0] * self.c], axis=1)
        self.outer_upper, self.outer_lower = up, lo
        self.contour = np.vstack([up[::-1], lo[1:]])  # Counterclockwise, open at the trailing edge
        self._insets = {}
        # The model's section at this chord, with the cap layers present here
        self.n_layers = layers_at(params, y) if n_layers is None else n_layers
        variables = dict(C.variables_of(params), cap_layers=float(self.n_layers))
        if "skin_share" in variables:
            variables["skin_share"] = float(self.y <= rib_stations(params)[C.glass_end(params)] + 1e-6)
        self.model = C.section(airfoil, np.array([self.c / MM]), self.sv, variables, params["spar_x_over_c"])  # Of one station
        self.t_skin = float(self.model["t_skin"]) * MM
        self.t_web = self.sv.web_sheet * MM
        self.t_rib, self.t_riblet = self.sv.rib_sheet * MM, self.sv.riblet_sheet * MM
        self.t_rc = float(C.variables_of(params)["rib_cap_thickness"]) * MM
        te = hw.cap_stocks[self.sv.te_strip]
        self.te_w, self.te_h = te["width"] * MM, te["height"] * MM
        self.x_te = self.c - self.te_w  # The rib tail's end: the trailing-edge strip's front edge
        # Strips stack n high, one wide; rods bundle n wide, one high (the model's rule; its smooth rods_high is
        # 1 at whole n >= 2, and 0.97 at n = 1, where a rod is one rod high)
        if self.bundled:
            self.stack = self.cap["height"] * MM if self.n_layers else 0.0
            self.cap_width = self.cap["width"] * MM * self.n_layers
        else:
            self.stack = self.cap["height"] * MM * self.n_layers
            self.cap_width = self.cap["width"] * MM if self.n_layers else 0.0

    # Insets of the outer contour
    def inset(self, d):
        """(upper, lower) branches of the outer contour inset by d [mm], each leading edge to trailing edge,
        cut where they meet near the trailing edge."""
        d = round(float(d), 9)
        if d not in self._insets:
            if d == 0:
                self._insets[d] = (self.outer_upper, self.outer_lower)
            else:
                up, lo = _branches(_offset(self.contour, d), N_SURFACE - 1, self.contour)
                self._insets[d] = _truncate(up, lo)
        return self._insets[d]

    def inset_face(self, d, x0=None, x1=None):
        up, lo = self.inset(d)
        x0 = up[0, 0] if x0 is None else max(x0, up[0, 0], lo[0, 0])
        x1 = min(up[-1, 0], lo[-1, 0]) if x1 is None else min(x1, up[-1, 0], lo[-1, 0])
        if x1 <= x0:
            return None
        if x0 <= up[0, 0] + 1e-9:
            poly = np.vstack([up[up[:, 0] <= x1][::-1], lo[lo[:, 0] <= x1][1:]])
            poly = np.vstack([[[x1, np.interp(x1, up[:, 0], up[:, 1])]], poly, [[x1, np.interp(x1, lo[:, 0], lo[:, 1])]]])
        else:
            poly = np.vstack([_between(up, x0, x1)[::-1], _between(lo, x0, x1)])
        return _face(_ccw(poly))

    def z_upper(self, d, x):
        up, _ = self.inset(d)
        return np.interp(x, up[:, 0], up[:, 1])

    def z_lower(self, d, x):
        _, lo = self.inset(d)
        return np.interp(x, lo[:, 0], lo[:, 1])

    def slope(self, d, x, upper=True):
        h = 0.05
        f = self.z_upper if upper else self.z_lower
        return float((f(d, x + h) - f(d, x - h)) / (2 * h))

    # Spar caps
    def cap_frame(self, upper=True):
        """(P, T, N): the skin's inside at the spar line, the surface's tangent (aft) and the inward normal there."""
        s = self.slope(self.t_skin, self.xs, upper)
        z = float((self.z_upper if upper else self.z_lower)(self.t_skin, self.xs))
        T = np.array([1.0, s]) / np.hypot(1.0, s)
        N = np.array([s, -1.0]) / np.hypot(1.0, s) if upper else np.array([-s, 1.0]) / np.hypot(1.0, s)
        return np.array([self.xs, z]), T, N

    def rod_offsets(self, n):
        """Along the tangent from the spar line [mm], of rods 1..n of a bundle whose root has `n_max` rods: layer 1
        in the middle slot, then aft, fore, aft..., so that the rods present anywhere lie side by side."""
        n_max = max(1, len(cap_layer_ends(self.params)))
        d = self.cap["width"] * MM
        mid = (n_max - 1) // 2
        slots, k = [mid], 1
        while len(slots) < n_max:
            for s in (mid + k, mid - k):
                if 0 <= s < n_max and len(slots) < n_max:
                    slots.append(s)
            k += 1
        return np.array([(s - (n_max - 1) / 2) * d for s in slots[:n]])

    def cap_layer_polygons(self, upper=True):
        """Each layer's section, layer 1 first (against the skin)."""
        P, T, N = self.cap_frame(upper)
        out = []
        if self.bundled:
            d = self.cap["width"] * MM
            a = np.linspace(0, 2 * np.pi, 33)[:-1]
            for off in self.rod_offsets(self.n_layers):
                center = P + T * off + N * d / 2
                out.append(center + d / 2 * np.stack([np.cos(a), np.sin(a)], axis=1))
        else:
            w, h = self.cap["width"] * MM, self.cap["height"] * MM
            for k in range(self.n_layers):
                pts = [P + T * s * w / 2 + N * (k + r) * h for s, r in ((-1, 0), (1, 0), (1, 1), (-1, 1))]
                out.append(_ccw(np.array(pts)))
        return out

    def cap_notch(self, upper=True, grow=0.5):
        """The stack's bounding rectangle (its width and the model's stack height), extended outward by `grow` [mm]
        past the skin's inside, to cut from a rib."""
        if self.n_layers == 0:
            return None
        P, T, N = self.cap_frame(upper)
        if self.bundled:
            offs = self.rod_offsets(self.n_layers)
            d = self.cap["width"] * MM
            a, b = offs.min() - d / 2, offs.max() + d / 2
        else:
            a, b = -self.cap_width / 2, self.cap_width / 2
        pts = [P + T * a - N * grow, P + T * b - N * grow, P + T * b + N * self.stack, P + T * a + N * self.stack]
        return _ccw(np.array(pts))

    def stack_inner(self, upper, x, stack=None):
        """z' of the stack's inner face (toward the web) at x', of this station's stack or one `stack` [mm] high."""
        P, T, N = self.cap_frame(upper)
        Q = P + N * (self.stack if stack is None else stack)
        return Q[1] + (np.asarray(x) - Q[0]) * T[1] / T[0]

    def room(self, n):
        """The web's depth [mm] at the spar line between stacks of n strip layers."""
        h = n * self.cap["height"] * MM
        return float(self.stack_inner(True, self.xs, h) - self.stack_inner(False, self.xs, h))

    def web_polygon(self, x0=None, x1=None):
        x0 = self.xs - self.t_web / 2 if x0 is None else x0
        x1 = self.xs + self.t_web / 2 if x1 is None else x1
        top = [self.stack_inner(True, x) for x in (x0, x1)]
        bot = [self.stack_inner(False, x) for x in (x0, x1)]
        if min(top[0] - bot[0], top[1] - bot[1]) <= DEPTH_MIN:
            return None
        return np.array([[x0, bot[0]], [x1, bot[1]], [x1, top[1]], [x0, top[0]]])

    @property
    def h_web(self):
        return float(self.stack_inner(True, self.xs) - self.stack_inner(False, self.xs))

    # Leading-edge strip (A, A')
    def le_square(self):
        a = np.sqrt(self.sv.le_strip_area) * MM
        up, lo = self.inset(self.t_skin)
        x_f = up[0, 0]
        zc = 0.5 * (self.z_upper(self.t_skin, x_f + a / 2) + self.z_lower(self.t_skin, x_f + a / 2))
        return _box(x_f, x_f + a, zc - a / 2, zc + a / 2), x_f + a

    # The rod in the seam of the D-box's sheets, at the very front (A, A')
    def le_rod(self):
        """(its middle, its radius) in the chord frame: flush with the leading edge, or, in a nose sharper than it is, as far back as it takes to fit."""
        r = hw.cap_stocks[hw.leading_edge_rod]["height"] * MM / 2
        near = self.contour[self.contour[:, 0] < self.contour[:, 0].min() + 8 * r]
        middles = self.inset(0.0)[0][0] + np.stack([np.linspace(r, 4 * r, 61), np.zeros(61)], axis=1)
        fits = np.linalg.norm(middles[:, None] - near, axis=2).min(axis=1) > r - 0.005
        return middles[np.argmax(fits)], r

    def dbox_section(self, upper, x_aft=None):
        """(outer face, inner face, front edge) of a D-box sheet in the chord frame, the faces from the front to the caps' aft edge, or to x' `x_aft`; the edge, two points from inside to outside,
        goes round the groove for the rod, which a sheet thinner than the rod is filed right through for, and the strip behind it a little."""
        (x, z), r = self.le_rod()
        o, i_, sign, room = self.inset(0.0)[0 if upper else 1], self.inset(self.t_skin)[0 if upper else 1], 1 if upper else -1, r + LE_ROD_GLUE

        def off_seam(b):  # Where a face is clear of the rod's side
            return min(float(np.interp(room, np.maximum.accumulate(sign * (b[:, 1] - z)), b[:, 0])), x + 3 * r)  # (Or behind it: a hollow lower side may never be)

        x_aft = self.x_cap_aft if x_aft is None else x_aft
        outer = _between(o, off_seam(o), x_aft)
        if x + room < i_[0, 0] - 0.05:
            return outer, np.vstack([i_[0:1], _between(i_, i_[0, 0], x_aft)[1:]]), np.array([[x + room, z], [x + room, z + sign * room]])
        inner = _between(i_, off_seam(i_), x_aft)
        return outer, inner, inner[0] + (outer[0] - inner[0]) * np.array([[1 / 3], [2 / 3]])

    def le_strip_polygon(self):
        """The square with its corners sanded to the sheet's inside. (By numpy: OpenCASCADE's intersection of the two,
        which touch at the inset's leading edge, came out empty at the root of a 3% thick airfoil.)"""
        (x0, z0), _, (x1, z1), _ = self.le_square()[0]
        up, lo = self.inset(self.t_skin)
        x = np.union1d(up[:, 0], lo[:, 0])
        x = np.r_[x0, x[(x > x0) & (x < x1)], x1]
        for b, z in ((up, z1), (lo, z0)):  # Where the sheet's inside crosses the square's edge
            d = np.interp(x, b[:, 0], b[:, 1]) - z
            k = np.flatnonzero(d[:-1] * d[1:] < 0)
            x = np.union1d(x, x[k] + (x[k + 1] - x[k]) * d[k] / (d[k] - d[k + 1]))
        top = np.minimum(np.interp(x, up[:, 0], up[:, 1]), z1)
        bottom = np.maximum(np.interp(x, lo[:, 0], lo[:, 1]), z0)
        return _dedupe(np.vstack([np.stack([x, bottom], axis=1), np.stack([x, top], axis=1)[::-1]]))

    def te_strip(self):
        """(center, along, normal) of the trailing-edge strip in the chord frame: laid flat on the mean line of the
        last of the chord, from its point at the strip's front edge to the trailing edge's; or, where the rib's end is deeper than
        the strip because it has a depth of its own (an open bottom), from close under the top rib cap, which laps it."""
        a = np.array([self.x_te, 0.5 * (self.z_upper(0, self.x_te) + self.z_lower(0, self.x_te))])
        if not self.sv.bottom_covered:
            a[1] = self.z_upper(0, self.x_te) - self.t_rc - self.te_h / 2
        b = np.array([self.c, 0.5 * (self.z_upper(0, self.c) + self.z_lower(0, self.c))])
        e = (b - a) / np.linalg.norm(b - a)
        return a + e * self.te_w / 2, e, np.array([-e[1], e[0]])

    def te_strip_polygon(self):
        m, e, n = self.te_strip()
        return np.array([m + e * s * self.te_w / 2 + n * r * self.te_h / 2 for s, r in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    # Rib caps
    def rib_cap_scarf(self, x_tail_end):
        """x' where the rib caps' scarf starts: where the balsa ends, `RIB_CAP_SCARF` ahead of the TE strip at least."""
        return min(x_tail_end, self.x_te - RIB_CAP_SCARF)

    def rib_cap(self, upper, x_start, x_tail_end, lap=True):
        """A rib cap: (points on the outer surface it follows from x' `x_start` aft, its thickness there [mm], the outward
        normals). Full thickness to the scarf; from there evenly to what the surface leaves over the trailing-edge strip at
        its front edge; and over the strip, what it leaves, to where that is nothing. Never past the section's middle. Without
        `lap` it ends at the strip's front edge: under a joint of the strip, on the splice there (`te_splices`). So does every bottom
        one of an open bottom, whose ribs end deeper than the strip."""
        lap = lap and (upper or self.sv.bottom_covered)
        m, e, _ = self.te_strip()
        sign = 1 if upper else -1
        z = self.z_upper if upper else self.z_lower

        def middle(x):
            return (self.z_upper(0, x) + self.z_lower(0, x)) / 2

        def over_strip(x):
            return sign * (z(0, x) - (m[1] + (x - m[0]) * e[1] / e[0])) * e[0] - self.te_h / 2  # Square to the strip

        x_s = self.rib_cap_scarf(x_tail_end)
        over = np.linspace(self.x_te, self.c - 1e-6, 40)
        over = over[(over == self.x_te) | (over > self.x_te + self.t_rc / 2)]  # The section turns there, and a thick cap's inside would fold
        room = np.flatnonzero(over_strip(over) >= 0.02)  # Beyond the last, feathered out: thinner than a glue line [mm]
        over = over[: room[-1] + 1] if len(room) and lap else over[:1]
        b = _between(self.inset(0.0)[0 if upper else 1], x_start, x_s)[:, 0]
        x = np.r_[b[:-1], np.linspace(x_s, self.x_te, 8), over[1:]]
        seg = np.stack([x, z(0, x)], axis=1)
        t = np.where(x <= x_s, self.t_rc, np.interp(x, [x_s, self.x_te], [self.t_rc, max(over_strip(self.x_te), 0.02)]))
        t = np.where(x > self.x_te, over_strip(x), np.minimum(t, sign * (seg[:, 1] - middle(x)) * e[0]))
        nrm = np.gradient(seg, axis=0)
        nrm = np.stack([-nrm[:, 1], nrm[:, 0]], axis=1) * sign
        return seg, np.clip(t, 0.01, self.t_rc), nrm / np.linalg.norm(nrm, axis=1)[:, None]

    def over_spar(self, upper, x_tail, x_start=None):
        """What of a rib cap lies from the nose to `JOINT_RAMP` behind the tail's front at x' `x_tail`: (points of its outer face,
        thickness, outward normals), as `rib_cap`; from x' `x_start`, if that is given. Its outer face is in the section's surface at its aft end; the sheet's
        thickness less its own inside it where it crosses the spar cap, to the tail's front; and the sheet's on the nose. A cap thicker than a third
        of the sheet is sanded down to that on its way there, or the sheet could not take it in."""
        x_end = x_tail + JOINT_RAMP
        t = min(self.t_rc, self.t_skin / 3)
        crossing = self.t_skin - t
        knots = np.array([self.x_cap_front - JOINT_STEP, self.x_cap_front, max(self.x_cap_aft, x_tail), x_end])
        x_start = self.le_square()[1] + JOINT_NOSE if x_start is None else x_start
        b = _between(self.inset(0.0)[0 if upper else 1], x_start, x_end)
        x = np.union1d(b[:, 0], knots[knots > x_start])
        x = x[np.r_[True, np.diff(x) > 1e-6]]  # (The section has a point at the spar cap's aft edge too)
        z = (self.z_upper if upper else self.z_lower)(0.0, x)
        nrm = np.stack([-np.gradient(z, x), np.ones(len(x))], axis=1) * (1 if upper else -1)
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        inside = np.interp(x, knots, [self.t_skin, crossing, crossing, 0.0])
        return np.stack([x, z], axis=1) - nrm * inside[:, None], np.interp(x, knots[2:], [t, self.t_rc]), nrm

    def to_half(self, points):
        """Chord frame to the half's frame (x, z) at this station."""
        return _turn(points, self.t, self.x_spar, self.xs)

    def to_3d(self, points, canted=False):
        """Chord frame to the half's 3-D frame; on the root's canted plane (y = z tan(dihedral)) if `canted`."""
        xz = self.to_half(points)
        y = xz[..., 1] * np.tan(_dihedral(self.params)) if canted else np.full(xz.shape[:-1], self.y)
        return np.stack([xz[..., 0], y, xz[..., 1]], axis=-1)

    def normal_to_3d(self, v):
        """A direction in the chord frame to the half's 3-D frame."""
        v = np.asarray(v, dtype=float)
        x = v[..., 0] * np.cos(self.t) + v[..., 1] * np.sin(self.t)
        z = v[..., 1] * np.cos(self.t) - v[..., 0] * np.sin(self.t)
        return np.stack([x, np.zeros_like(x), z], axis=-1)


##### Ribs


def rib_stations(params) -> np.ndarray:
    """y [mm] of each rib of the half, root to tip: max(2, round(half_span / rib_spacing) + 1), evenly spaced."""
    hs = _half_span(params)
    n = max(2, int(round(hs / (float(params["rib_spacing"]) * MM))) + 1)
    return np.linspace(0.0, hs, n)


def riblets_per_bay(params) -> int:
    """Riblet stations between two ribs: round(s / riblet_spacing) - 1, s the ribs' spacing as built (`rib_stations`):
    n of a design with n whole riblets a bay, its riblet_spacing rib_spacing / (n + 1)."""
    return max(0, int(round(np.diff(rib_stations(params))[0] / (float(params["riblet_spacing"]) * MM))) - 1)


def riblet_stations(params) -> np.ndarray:
    """y [mm] of the riblets (A, A'), root to tip, evenly spaced in each bay."""
    n, ribs = riblets_per_bay(params), rib_stations(params)
    return np.array([y0 + (y1 - y0) * j / (n + 1) for y0, y1 in zip(ribs[:-1], ribs[1:]) for j in range(1, n + 1)])


def slide_direction(params) -> np.ndarray:
    """The unit vector [half's frame] along which a half slides onto the brace: along its spar caps, in plan along the swept
    spar line and in height midway between the caps. Across them (square to the root) a swept spar's would jam: the gap
    between the caps changes along the chord, and the straight plate crosses them."""
    y = 2 * BRACE_ARM_MAX
    a, b = station(params, 0.0), station(params, y)
    middle = [(st.stack_inner(True, st.xs) + st.stack_inner(False, st.xs)) / 2 for st in (a, b)]
    v = np.array([(b.x_spar - a.x_spar) / y, 1.0, float(middle[1] - middle[0]) / y])
    return v / np.linalg.norm(v)


def _brace_lean(params) -> tuple:
    """How the brace leans: the slope (dz/dx) of its thickness, the mean of the two caps' at the root, so that its edges are square; and
    how far forward [mm per mm along the half] it stands, therefore, where the dihedral takes it higher."""
    root = station(params, 0.0)
    slope = np.tan(np.mean([np.arctan2(*root.cap_frame(upper)[1][::-1]) for upper in (True, False)]) - root.t)
    return float(slope), float(np.sin(_dihedral(params)) * slope)


def _brace_edges(params, x, t, y1, glue=BRACE_GLUE, n=17):
    """(y, top, bottom) [mm, half's frame] of the edges of a plate `t` thick, its middle plane at x in the plane of symmetry, from y = 0 to
    y1, on its front and aft faces (the last axis), leaning as `_brace_lean`, its edges square: the highest and lowest that slide in along
    `slide_direction` past every place between the root and their own, less `glue`."""
    y = np.linspace(0.0, y1, n)
    sts = [station(params, q) for q in y]
    lean, forward = _brace_lean(params)
    x_spar = np.array([st.x_spar for st in sts])
    x = x - forward * y
    rise = slide_direction(params)
    rise = rise[2] / rise[1]
    out = []
    for upper, pick, sign in ((True, np.min, -1), (False, np.max, 1)):
        at = np.array([st.to_half(np.stack([st.xs + np.array([-1.0, 1.0]), st.stack_inner(upper, st.xs + np.array([-1.0, 1.0]))], axis=1)) for st in sts])  # Straight across the chord, which the twist turns
        dz = (at[:, 1, 1] - at[:, 0, 1]) / (at[:, 1, 0] - at[:, 0, 0])
        z0 = at[:, 0, 1] + dz * (x_spar - at[:, 0, 0])
        edge = []
        for i in range(n):  # The point's distance behind the spar line stays as the half slides
            off = x[i] + np.array([-0.5, 0.5]) * t - x_spar[i] + sign * lean * sts[0].h_web / 2
            edge.append(pick(z0[: i + 1, None] + dz[: i + 1, None] * off + rise * (y[i] - y[: i + 1, None]), axis=0))
        across = np.array([-0.5, 0.5]) * t * lean  # Square to the plate: the deeper corner sets the edge
        out.append(pick(np.array(edge) - across, axis=1)[:, None] + across + sign * glue)
    return y, out[0], out[1]


def _brace(params):
    """The dihedral brace [mm]: its thickness, arm (each side, from the plane of symmetry), y0 and y1 (that plane and the
    arm's end, in the half's frame at the spar's height), x (its middle plane's), height (at the middle) and bond_area
    [mm^2]; and what it carries: moment [N m] at the root, ultimate, stress [Pa] and force [N] in each cap at that moment, and
    plate_margin and bond_margin (and yield_margin, past which the plate stays bent), all with `FITTING_FACTOR`. The lightest plate whose margins are at least `BRACE_MARGIN` and
    `BRACE_BOND_MARGIN`."""
    from feather import mass as mass_model
    from feather import structure

    key = _key(params)
    if key in _BRACES:
        return _BRACES[key]
    ws = C.wing_structure(params)
    m = mass_model.total(mass_model.make_mass_props(params, geo.make_airplane(params), ws)).mass
    mpl, _ = structure.mass_per_length(ws)
    load = structure.N_ULTIMATE * (structure.lift_per_length(ws, m * hw.g) - hw.g * mpl)
    moment = float(np.asarray(structure.bending_moment(ws, load))[0])
    root = station(params, 0.0)
    h = max(root.h_web, DEPTH_MIN)
    tip = station(params, _half_span(params))
    slope = (tip.x_spar - root.x_spar) / _half_span(params)  # Of the spar line in the half's plan
    force = moment / ((h + root.stack) * 1e-3)  # Each cap's [N]
    w = root.cap_width
    middle = root.to_half(np.array([root.xs, (root.stack_inner(True, root.xs) + root.stack_inner(False, root.xs)) / 2]))
    y_sym = float(middle[1]) * np.tan(_dihedral(params))  # Where the half meets the plane of symmetry, at the spar's height
    lean, forward = _brace_lean(params)

    def size(t, arm):
        """The brace `t` thick with arms `arm` long from the plane of symmetry, crossing the spar line halfway along each."""
        y = np.linspace(0, arm, 201)
        over = np.clip((w + t) / 2 - np.abs((slope + forward) * (arm / 2 - y)), 0, min(t, w))  # The cap's width on its edge
        area = float(np.trapezoid(over, y))
        x, y1 = root.x_spar + slope * (y_sym + arm / 2) + forward * (y_sym + arm / 2), y_sym + float(arm)
        ys, top, bottom = _brace_edges(params, x, t, y1, n=2)
        d = max(float(np.interp(y_sym, ys, (top - bottom).mean(axis=1))) / np.hypot(1.0, lean), DEPTH_MIN)  # Square to its edges, in the plane of symmetry: the filed outline's
        stress = moment / (t * d**2 / 6) * 1e9
        return dict(thickness=t, arm=float(arm), y0=y_sym, y1=y1, moment=moment, height=d, x=x, slope=slope, lean=lean, forward=forward,
                    stress=stress, plate_margin=BRACE_STRENGTH / (FITTING_FACTOR * stress), yield_margin=hw.brace_yield / (FITTING_FACTOR * stress), force=force, bond_area=area,
                    bond_margin=BRACE_BOND_STRENGTH * area * 1e-6 / (FITTING_FACTOR * force))

    arms = np.arange(np.ceil(2 * BRACE_ARM * h) / 2, BRACE_ARM_MAX + 0.1, 0.5)
    sized = [size(t, a) for t in BRACE_PLATES for a in arms]
    good = [b for b in sized if b["plate_margin"] >= BRACE_MARGIN and b["bond_margin"] >= BRACE_BOND_MARGIN]
    if good:  # The lightest
        out = min(good, key=lambda b: (b["thickness"] * b["arm"], b["thickness"]))
    else:
        out = max(sized, key=lambda b: min(b["bond_margin"] / BRACE_BOND_MARGIN, b["plate_margin"] / BRACE_MARGIN))  # `brace_note` says so
    if len(_BRACES) > 64:
        _BRACES.clear()
    _BRACES[key] = out
    return out


def brace_gap(params) -> float:
    """The mean thickness [mm] of the glue between each edge of the brace and its cap: the caps close in on one another across it, and the corner that comes nearest one has `BRACE_GLUE`."""
    brace, root = _brace(params), station(params, 0.0)
    _, top, bottom = _brace_edges(params, brace["x"], brace["thickness"], brace["y1"], n=2)
    x = brace["x"] + np.array([-0.5, 0.5]) * brace["thickness"]
    caps = [np.interp(x, *root.to_half(np.stack([along, root.stack_inner(upper, along)], axis=1)).T) for upper in (True, False) for along in [root.xs + np.linspace(-9.0, 9.0, 3)]]
    return float(np.mean([caps[0] - top[0], bottom[0] - caps[1]]))


def _brace_way(params, brace, y) -> np.ndarray:
    """The room [mm behind the spar line, front and aft] that the brace takes at span y on its way in along the caps: that of
    all of it that passes there."""
    ends = (min(y, brace["y1"]), brace["y1"])
    off = brace["x"] - np.array([station(params, q).x_spar + brace["forward"] * q for q in ends])
    return np.array([off.min(), off.max()]) + np.array([-1, 1]) * (brace["thickness"] / 2 + abs(brace["lean"]) * brace["height"] / 2 + BRACE_ROOM)


def brace_note(params) -> str:
    """The dihedral brace's loads and margins at the root's ultimate moment, for its label and the notes."""
    b = _brace(params)
    plate = (f"{FITTING_FACTOR} x {b['stress'] / 1e6:.0f} MPa in the plate against {BRACE_STRENGTH / 1e6:.0f}, margin "
             f"{b['plate_margin']:.2f} (at least {BRACE_MARGIN:g})")
    bond = (f"each cap's {FITTING_FACTOR} x {b['force']:.0f} N through {b['bond_area']:.1f} mm^2 of epoxy at {BRACE_BOND_STRENGTH / 1e6:.0f} MPa "
            f"(judged), margin {b['bond_margin']:.2f} (at least {BRACE_BOND_MARGIN:g})")
    first, then = (plate, bond) if b["plate_margin"] <= b["bond_margin"] else (bond, plate)
    weak = weak_joint(params)
    return (f"root ultimate moment {b['moment']:.2f} N m, with {FITTING_FACTOR} for a fitting (CS 22.625): {first}; {then}"
            + ("; TOO WEAK: no flat plate carries it with those margins" if weak else ""))


def weak_joint(params) -> list:
    """[(part, margin, the least asked)] of the root joint's parts that are under it, to the two decimals that the sheets give."""
    b = _brace(params)
    return [(part, m, least) for part, m, least in (("the brace's plate", b["plate_margin"], BRACE_MARGIN), ("the brace's glue on the caps", b["bond_margin"], BRACE_BOND_MARGIN)) if np.round(m, 2) < least]


def brace_trial_depth(params) -> float:
    """The depth [mm] of a trial joint's plate, as thick as the brace: the brace's own at its middle, its weakest."""
    return _brace(params)["height"]


def proof_load(params) -> dict:
    """The joint's proof load: the joined half-wings on two supports under the spar at y [mm] either side of the root (the rib
    nearest 0.25 m or so), and `mass` [kg] hung at the middle, which bends the root as the limit load does (the ultimate
    moment over `hw.ultimate_factor`)."""
    ribs = rib_stations(params)[1:]
    y = float(ribs[np.argmin(np.abs(ribs - 200.0))])
    moment = _brace(params)["moment"] / hw.ultimate_factor
    return dict(y=y, moment=moment, mass=2 * moment / (y * 1e-3) / hw.g)


def sealer_mass(params) -> float:
    """Of the dope on the D-box's outside where no glass is, both halves' [kg] (A, A'): `hw.dbox_sealer_areal_density`; in no part, but in the mass model's D-box and in `mass_check`'s."""
    bare = sum(p.area() * (2 if p.mirrored_twin else 1) for p in parts(params) if p.group == "dbox") * 1e-6 - 2 * sum(q["area"] for q in glass_budget(params))
    return bare * hw.dbox_sealer_areal_density


def glass_budget(params) -> list:
    """Of each ply on the right half's D-box: its `face` ("top", "bottom"), its `area` once trimmed [m^2], the rib `end` at which it stops and that rib's `y` [mm], and what its build weighs [g]: the `cloth` as
    cut, the `resin` to mix for it (twice what stays in, for what the roller, the cup and the paper keep), cloth and resin once blotted, `wet`, what the sheet gains once it is trimmed, `gain`, and the `most` it may."""
    out = []
    for p in (q for q in parts(params) if q.group == "dbox_ply"):
        area, cut, k = p.mass() / hw.dbox_ply_areal_density, p.area() * 1e-6, C.glass_end(params)
        cloth = hw.skin_cloths["glass"][0]
        out.append(dict(face=p.name.split("_")[2], area=area, end=k, y=float(rib_stations(params)[k]), cloth=cut * cloth * 1e3, resin=2 * cut * (hw.dbox_ply_areal_density - cloth) * 1e3,
                        wet=cut * hw.dbox_ply_areal_density * 1e3, gain=area * hw.dbox_ply_areal_density * 1e3, most=area * hw.dbox_ply_most * 1e3))
    return out


def turns(part) -> list:
    """[(k, distance along it [mm], turn [deg])] of each inner point of the path of a leading edge's strip or rod where it turns too sharply to bend round, so that it is
    cracked or cut there; the turn is positive aft, going outboard. Glued all along, it may leave a corner by what the glue fills: an arc of radius R does by R t^2 / 8 at a turn t [rad],
    so R is 8 `LE_GLUE` / t^2, and its outer fibres take E a / (2 R), a its thickness: at most their strength over `hw.ultimate_factor`."""
    E, strength = dict(balsa=(hw.balsa_youngs_modulus, hw.balsa_bending_strength), carbon=(hw.carbon_youngs_modulus, hw.carbon_compressive_strength))[part.material]
    most = np.degrees(np.sqrt(16 * LE_GLUE * strength / hw.ultimate_factor / (E * part.section[0])))
    steps = np.diff(np.asarray(part.path, dtype=float), axis=0)
    along = np.cumsum(np.linalg.norm(steps, axis=1))
    turn = np.degrees(np.diff(np.arctan2(steps[:, 0], steps[:, 1])))
    return [(k + 1, float(along[k]), float(turn[k])) for k in range(len(turn)) if abs(turn[k]) > most]


def _te_spring(params):
    """What springing the trailing-edge strip into place asks of it, as a function of the ribs a and b that it runs between in one length: a dict of first and last (a and b),
    length [mm], and, as shares of what they may be, strength, sideways and twist.

    Held at the ribs and free between, it takes the shape of the natural cubic spline through them, whose curvature gives its bending moments, edgewise and flatwise, and their
    slopes' jumps the forces on the ribs, whose tails give way to them. Strength: its stress times `hw.ultimate_factor`, the films' pull on it in service added (w s^2 / 12, as in
    `te_splices`), over its strength. Sideways: before the film holds it, it must not pop out of its plane between two ribs, its edgewise moment over pi / s sqrt(E I_flat G J), as if a
    bay carried its larger end moment throughout (Timoshenko and Gere, Sec. 6.3; 1.75 times safer where the moment falls to nothing at the other rib). Twist: how far it turns a
    rib's tail, a cantilever from the spar, over what passes in the build (`jig.TWIST`)."""
    from scipy.interpolate import CubicSpline

    from feather.cad import jig

    sv = C.settings_of(params)
    te = hw.cap_stocks[sv.te_strip]
    w, h = te["width"] * MM, te["height"] * MM
    E = hw.carbon_youngs_modulus * 1e-6  # [N/mm^2]
    edgewise, flatwise = E * h * w**3 / 12, E * w * h**3 / 12
    GJ = hw.spar_shear_modulus * 1e-6 * w * h**3 / 3 * (1 - 0.63 * h / w)  # (Pultruded as the tubes)
    path, ups = _te_path(params)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    pull = (2 if sv.bottom_covered else 1) * hw.mylar_shrink_stress * sv.mylar / MM  # [N/mm]
    ws, ribs = C.wing_structure(params), rib_stations(params)
    section = ws["section"]
    # A rib tail's length [mm], and how far a force square to the chord moves its end [mm/N]
    tail = np.asarray(section["L_aft"], dtype=float) * MM
    give = C._aft_load_integral(section["EI_rib_tail"], section["L_aft"], section["rib_tail_gate"], tip_share=1.0) * section["L_aft"] * tail
    tail, give = (np.interp(ribs / _half_span(params), np.asarray(ws["eta"], dtype=float), q) for q in (tail, give))
    square = np.array([station(params, y).normal_to_3d(np.array([0.0, 1.0])) for y in ribs])

    def sprung(a, b):
        k, bays = slice(a, b + 1), np.diff(s[a:b + 1])
        n = len(bays) + 1
        # Its curvature at the ribs [1/mm] by where they hold it, and by the moments there the forces that they hold it with
        bend = CubicSpline(s[k], np.eye(n), bc_type="natural")(s[k], 2) if n > 2 else np.zeros((2, 2))
        jumps = np.diff(np.vstack([np.zeros(n), np.diff(np.eye(n), axis=0) / bays[:, None], np.zeros(n)]), axis=0)

        def held(at):  # (moments edgewise and flatwise, forces on the strip square to the chords)
            flat = np.sum((bend @ at) * ups[k], axis=1)[:, None] * ups[k]
            edge = edgewise * (bend @ at - flat)
            return edge, flatwise * flat, np.sum(jumps @ (edge + flatwise * flat) * square[k], axis=1)

        # The tails give way until they push as hard as the strip
        stiffness = np.stack([held(np.eye(n)[:, [i]] * square[k][i])[2] for i in range(n)], axis=1)
        moved = np.linalg.solve(np.eye(n) + give[k][:, None] * stiffness, -give[k] * held(path[k])[2])
        edge, over, _ = held(path[k] + moved[:, None] * square[k])
        edge, over = np.linalg.norm(edge, axis=1), np.linalg.norm(over, axis=1)
        stress = (edge + pull * np.max(bays) ** 2 / 12) / (h * w**2 / 6) + over / (w * h**2 / 6)
        return dict(first=a, last=b, length=float(s[b] - s[a]), strength=float(np.max(stress) * 1e6 * hw.ultimate_factor / hw.carbon_compressive_strength),
                    sideways=float(np.max(np.maximum(edge[1:], edge[:-1]) * bays) / (np.pi * np.sqrt(flatwise * GJ))),
                    twist=float(np.degrees(np.max(np.abs(moved) / tail[k])) / jig.TWIST[0]))

    return sprung


def te_runs(params) -> list:
    """The trailing-edge strip's lengths, root to tip: `_te_spring`'s dicts. As few as can be, each sprung into place through the ribs between its ends within its limits, and no longer
    than a strip as sold; among equals, those that are sprung the least."""
    from feather.cad import bom

    sprung = _te_spring(params)
    best = [(0, 0.0, [])]  # Of the strip as far as each rib: (lengths, the sum of their squared shares, the lengths)
    for b in range(1, len(rib_stations(params))):
        ways = []
        for a in range(b):
            run = sprung(a, b)
            share = max(run["strength"], run["sideways"], run["twist"])
            if b == a + 1 or share <= 1 and run["length"] <= bom.CARBON_LENGTH - bom.KERF:
                ways.append((best[a][0] + 1, best[a][1] + share**2, best[a][2] + [run]))
        best.append(min(ways, key=lambda q: q[:2]))
    return best[-1][2]


def te_splices(params) -> list:
    """The splices under the trailing-edge strip's joints, one at each rib where two of its lengths meet (`te_runs`): dicts of rib (its number), y, turn [deg],
    arm (either side of the joint), moment [N m], stress [Pa], margin, bond_stress [Pa] (at the bond's worst corner) and bond_margin.

    The films pull the strip forward, a beam fixed at the ribs: w s^2 / 12 at each, w the films' tension (as
    `constructions.section`'s te_strip margin has it). All of that moment goes through the splice, by its section in its own
    plane, and into it and out by shear in the glue, a couple on the area where it lies on either strip; both with
    `hw.ultimate_factor` and `FITTING_FACTOR`, the glue at `BRACE_BOND_STRENGTH`. The shortest from `SPLICE_ARM` widths up
    whose bond has `BRACE_BOND_MARGIN`."""
    sv = C.settings_of(params)
    if sv.construction not in ("A", "A'", "H"):
        return []
    te = hw.cap_stocks[sv.te_strip]
    w, h = te["width"] * MM, te["height"] * MM
    pull = (2 if sv.bottom_covered else 1) * hw.mylar_shrink_stress * sv.mylar  # [N/m]
    path = _te_path(params)[0]
    steps = np.diff(path, axis=0)
    bays = np.linalg.norm(steps, axis=1)
    out = []
    for i in (run["last"] for run in te_runs(params)[:-1]):
        half = np.arccos(np.clip(np.dot(steps[i - 1], steps[i]) / (bays[i - 1] * bays[i]), -1, 1)) / 2
        moment = pull * (max(bays[i - 1], bays[i]) / MM) ** 2 / 12
        load = moment * hw.ultimate_factor * FITTING_FACTOR
        for arm in np.arange(SPLICE_ARM * w, SPLICE_ARM_MAX + 0.1, 0.5):
            u, v = np.meshgrid((np.arange(200) + 0.5) / 200 * arm, ((np.arange(60) + 0.5) / 60 - 0.5) * w)
            on = np.abs(v - u * np.tan(half)) < w / 2 / np.cos(half)  # Of the splice, on the strip of one side
            u, v = u[on], v[on]
            area = on.mean() * arm * w
            r = np.hypot(u - u.mean(), v - v.mean())
            tau = load * MM * r.max() / (area * np.mean(r**2)) * 1e6
            if BRACE_BOND_STRENGTH / tau >= BRACE_BOND_MARGIN:
                break
        stress = load / (h * w**2 / 6 * 1e-9)
        out.append(dict(rib=i, y=float(path[i, 1]), turn=float(np.degrees(np.arctan2(steps[i, 0], steps[i, 1]) - np.arctan2(steps[i - 1, 0], steps[i - 1, 1]))),
                        arm=float(arm), moment=float(moment), stress=float(stress), margin=float(hw.carbon_compressive_strength / stress),
                        bond_stress=float(tau), bond_margin=float(BRACE_BOND_STRENGTH / tau)))
    return out


def splice_note(params) -> str:
    """The trailing-edge splices' greatest loads and least margins, for the drawings."""
    splices = te_splices(params)
    s, bond = min(splices, key=lambda s: s["margin"]), min(splices, key=lambda s: s["bond_margin"])
    note = (f"the film pulls the strip forward between ribs, {s['moment'] * MM:.0f} N mm at a rib at the most (w s^2 / 12); x {hw.ultimate_factor:g} x {FITTING_FACTOR:g} it is "
            f"{s['stress'] / 1e6:.0f} MPa in the splice at rib {s['rib']}, margin {s['margin']:.1f}, and {bond['bond_stress'] / 1e6:.1f} MPa at the glue's worst corner at rib {bond['rib']} "
            f"against {BRACE_BOND_STRENGTH / 1e6:.0f} (judged), margin {bond['bond_margin']:.2f} (at least {BRACE_BOND_MARGIN:g})")
    return note + ("; TOO WEAK" if min(s["margin"], bond["bond_margin"] / BRACE_BOND_MARGIN) < 1 else "")


def _te_path(params):
    """(points, normals) [half's frame] of the trailing-edge strip's middle at the ribs, the first in the plane of symmetry."""
    path, ups = [], []
    for y in rib_stations(params):
        st = station(params, y)
        m, _, nrm = st.te_strip()
        path.append(st.to_3d(m[None, :])[0])
        ups.append(st.normal_to_3d(nrm))
    return _from_symmetry(params, path), np.array(ups)


def _te_parts(params) -> list:
    """The trailing-edge strip's lengths (`te_runs`), and the splices under their joints (`te_splices`)."""
    sv = C.settings_of(params)
    te = hw.cap_stocks[sv.te_strip]
    path, ups = _te_path(params)
    d = np.diff(path, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    planes = np.insert(_ends(params), 1, d[:-1] + d[1:], axis=0)  # The plane of symmetry, the mitres, the tip
    common = dict(material="carbon", stock=sv.te_strip, section=(te["width"] * MM, te["height"] * MM), density=te["mass_per_length"] / te["area"])
    out = [StockPart(name=f"te_strip_{k + 1}", group="te_strip", path=path[a:b + 1], up=ups[a:b + 1], ends=planes[[a, b]], **common,
                     label=f"trailing-edge strip, rib {a} to {b}, laid flat, in one length; cut to the plane of symmetry, the mitres and the tip")
           for k, (a, b) in enumerate((run["first"], run["last"]) for run in te_runs(params))]
    for s in te_splices(params):
        i = s["rib"]
        along = (d[i - 1] + d[i]) / np.linalg.norm(d[i - 1] + d[i])
        up = ups[i] - np.dot(ups[i], along) * along
        up /= np.linalg.norm(up)
        run = [path[i] - up * te["height"] * MM]
        for k, sign in ((i - 1, -1), (i, 1)):  # Straight in plan, its ends pressed flat against each strip
            face = ups[i] - np.dot(ups[i], d[k]) * d[k]
            face /= np.linalg.norm(face)
            end = run[0] + sign * s["arm"] * along
            run.append(end - up * (np.dot(end - path[i], face) + te["height"] * MM) / np.dot(up, face))
        out.append(StockPart(name=f"te_splice_{i:02d}", group="brace", path=np.array([run[1], run[0], run[2]]), up=np.array([up, up, up]), cut_by=_outside_strips(path[i - 1:i + 2], te["width"] * MM, s["arm"], up, along, te["height"] * MM), **common,
                             label=f"splice under the trailing-edge strip's joint at rib {i:02d}: a straight {2 * s['arm']:.0f} mm of the same strip, its corners sanded off to the strip's own outline, its ends to a feather"))
    return out


def _outside_strips(p, width, arm, up, along, height):
    """All round the trailing-edge strip's two lengths through the points `p` (3, 3) [mm], in plan: what is sanded off the splice under their joint,
    `arm` long either way `along` it, with a wedge under each of its ends (`up`: the way to the strip), which feathers it over `SPLICE_FEATHER`."""
    import cadquery as cq

    d = np.diff(p[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.stack([d[:, 1], -d[:, 0]], axis=1)
    mitre = (n[0] + n[1]) / (1 + n[0] @ n[1])
    side = lambda s: [p[0, :2] + s * width / 2 * n[0], p[1, :2] + s * width / 2 * mitre, p[2, :2] + s * width / 2 * n[1]]  # noqa: E731
    z, (x, y) = float(p[1, 2]) - 15, p[1, :2]
    reach = 0.9 * min(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1]))
    strips = cq.Workplane("XY", origin=(0, 0, z - 1)).polyline([tuple(map(float, q)) for q in side(1) + side(-1)[::-1]]).close().extrude(32)
    out = cq.Workplane("XY", origin=(float(x), float(y), z)).rect(2 * reach, 2 * reach).extrude(30).cut(strips).val()
    side = np.cross(up, along)
    for sign in (1, -1):
        q = [p[1] - up * (1.5 * height + 0.05) + along * sign * a + up * u for a, u in ((arm - SPLICE_FEATHER, 0.0), (arm + 1, height * (1 + 1 / SPLICE_FEATHER)), (arm + 1, -1.0), (arm - SPLICE_FEATHER, -1.0))]
        face = cq.Face.makeFromWires(cq.Wire.makePolygon([cq.Vector(*map(float, v - side * width)) for v in q], close=True))
        out = out.fuse(cq.Solid.extrudeLinear(face, cq.Vector(*map(float, 2 * width * side))))
    return out


def _root_gusset(params, brace):
    """The gusset [FlatPart] of the root rib's tail, which the brace's way in keeps off the spar: the riblets' sheet on edge, its grain
    along it, from the rib's outboard face, close behind the brace, to the web's aft face `GUSSET_LAP` outboard of the brace's
    end, between the planes of the caps' inner faces, so that it lies glued between the caps where it reaches them."""
    g, root = _dihedral(params), station(params, 0.0)
    t, t_rib, y1 = root.t_riblet, root.t_rib, brace["y1"]
    y_end = y1 + GUSSET_LAP

    def behind(y):  # The brace's way in, in x
        return station(params, y).x_spar + _brace_way(params, brace, y)[1]

    end = station(params, y_end)
    x_end = float(end.to_half(np.array([[end.xs + end.t_web / 2, end.stack_inner(upper, end.xs)] for upper in (True, False)]))[:, 0].max())  # Of the web, which leans as its section does
    y_face = t_rib / np.cos(g) + root.to_half(np.array([root.xs, root.z_upper(0.0, root.xs)]))[1] * np.tan(g)  # At the rib's top
    x_in = max(behind(y_face), x_end + (behind(y1) - x_end) * (y_end - y_face) / GUSSET_LAP)
    u_hat = np.array([x_end - x_in, y_end - y_face, 0.0])
    length = np.linalg.norm(u_hat)
    u_hat /= length
    tops, bottoms, us = [], [], np.linspace(0.0, length, 41)
    for u in us:
        x, y = (np.array([x_in, y_face]) + u * u_hat[:2])
        st = station(params, y)
        xc = st.xs + x - st.x_spar + np.array([0.0, t * u_hat[1]])  # Its front and aft faces
        top = min(np.min(st.stack_inner(True, xc)), np.min(st.z_upper(st.t_rc, xc)))
        low = st.stack_inner(False, xc) if xc[0] < st.x_cap_aft + 0.1 else np.maximum(st.stack_inner(False, xc), st.z_lower(0.0, xc) + GUSSET_RAISED)
        at = st.to_half(np.array([[xc.mean(), top], [xc.mean(), np.max(low)]]))
        tops.append(at[0, 1])
        bottoms.append(at[1, 1])
    p = np.vstack([np.stack([us, bottoms], axis=1), np.stack([us, tops], axis=1)[::-1]])
    p[[0, -1], 0] = (t_rib / np.cos(g) + p[[0, -1], 1] * np.tan(g) - y_face) / u_hat[1]  # Its end on the leaning rib
    return FlatPart(name="root_gusset", group="brace", material="balsa", thickness=t, density=hw.balsa_density, outline=_ccw(_dedupe(p)), grain=(1.0, 0.0),
                    label="root gusset: the root rib's tail to the web and the caps, behind the brace; grain along it",
                    placement=_placement([x_in, y_face, 0.0], u_hat, [0.0, 0.0, 1.0]))


def _screw_holes(params, side):
    """The room for the wing's two screws (`wing_mount.screws`) in the D-box's sheet of the `side`, 'upper' (their heads) or 'lower' [mm, the half's frame], drilled and countersunk once the halves are joined."""
    import cadquery as cq

    from feather.cad import wing_mount

    s, out = wing_mount.layout(params), None
    for k, screw in wing_mount.screws.items():
        r, z = (screw["head"][0] / 2 + 0.1, s["z_head"][k] - 3.0) if side == "upper" else (screw["d"] / 2 + 0.05, s["z_seat"][k] - 4.0)
        hole = cq.Solid.makeCylinder(r, 8.0 if side == "upper" else 6.0, cq.Vector(s[f"x_{k}"], 0, z))
        out = hole if out is None else out.fuse(hole)
    return out.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), -params["wing_dihedral"])


def _root_tongue(params, brace) -> tuple:
    """What closes the top behind the D-box at the root, over the brace and between the root gusset, the root rib and the spar cap's aft edge: from y0 to y1 [mm], as far aft as x (a function of y).
    A tongue of the D-box's top sheet, or on H a fillet (`_root_fillet`). The film is glued to it: over a hole there it would sag, and it reads as a gap."""
    gusset, root, g = _root_gusset(params, brace), station(params, 0.0), _dihedral(params)
    a, b = (gusset.placement @ [u, 0.0, 0.0, 1.0] for u in (gusset.outline[:, 0].min(), gusset.outline[:, 0].max()))
    y0 = root.t_rib / np.cos(g) + root.to_half(np.array([root.xs, root.z_upper(0.0, root.xs)]))[1] * np.tan(g) + 0.1  # Clear of the root rib
    y0 = max(y0, hw.rib_cap_width * MM + 0.1)  # And of its cap
    slope = (b[0] - a[0]) / (b[1] - a[1])

    def aft(y):
        return a[0] + slope * (y - a[1]) + gusset.thickness

    def spare(y):  # Of it behind the cap
        st = station(params, y)
        return aft(y) - float(st.to_half(np.array([st.x_cap_aft, 0.0]))[0])

    y1 = b[1]
    if spare(y1) < 0:  # The gusset's aft face passes under the sheet's edge
        y1 = y0 + (y1 - y0) * spare(y0) / (spare(y0) - spare(y1))
    return y0, y1, aft


def _root_fillet(params, brace):
    """The fillet [FlatPart] of H at the root (`_root_tongue`): of the riblets' sheet, flush with the glass, its grain along the span."""
    (y0, y1, aft), t = _root_tongue(params, brace), station(params, 0.0).t_riblet

    def on(x, y):  # Of the surface over the half's (x, y)
        st = station(params, y)
        xc = st.xs + x - st.x_spar
        return np.array([x, y, float(st.to_half(np.array([[xc, st.z_upper(0.0, xc)]]))[0, 1])])

    front = lambda y: float(station(params, y).to_half(np.array([[station(params, y).x_cap_aft, 0.0]]))[0, 0]) + 0.1  # noqa: E731
    while aft(y1) < front(y1) + 0.5 and y1 > y0 + 2:
        y1 -= 0.25
    p = np.array([on(front(y0), y0), on(aft(y0), y0), on(aft(y1), y1), on(front(y1), y1)])
    u = (p[3] - p[0]) / np.linalg.norm(p[3] - p[0])
    w = np.cross(p[1] - p[0], u)
    w /= np.linalg.norm(w)
    w = w if w[2] > 0 else -w
    v = np.cross(w, u)
    flat = np.stack([(p - p[0]) @ u, (p - p[0]) @ v], axis=1)
    return FlatPart(name="root_fillet", group="brace", material="balsa", thickness=t, density=hw.balsa_density, outline=_ccw(flat), grain=(1.0, 0.0),
                    label="root fillet: closes the top behind the spar over the brace, flush, on the root gusset's edge; the film is glued to it", placement=_placement(p[0] - w * (t + ((p - p[0]) @ w).max(initial=0.0)), u, v))


def _corner_gusset(params):
    """The gusset [FlatPart] in the rear corner of the tip, between its rib and the trailing-edge strip, flat and halfway up: what a hand or a branch pulls at first."""
    hs, st = _half_span(params), station(params, _half_span(params))
    y0 = hs - st.t_rib
    st0, st1 = station(params, y0), station(params, y0 - CORNER)

    def at(s, x):
        return s.to_3d(np.array([[x, (s.z_upper(0.0, x) + s.z_lower(0.0, x)) / 2]]))[0]

    def on_strip(s):  # The middle of the strip's front edge
        m, e, _ = s.te_strip()
        return m - e * s.te_w / 2

    p = np.array([st0.to_3d(on_strip(st0)[None])[0], at(st0, st0.x_te - CORNER), st1.to_3d(on_strip(st1)[None])[0]])
    u = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    w = np.cross(u, p[2] - p[0])
    w /= np.linalg.norm(w)
    v = np.cross(w, u)
    room = max(st.te_h, 2 * float(min(st0.z_upper(0.0, st0.x_te) - on_strip(st0)[1], on_strip(st0)[1] - st0.z_lower(0.0, st0.x_te))))
    sheets = [st.t_riblet, C.settings_of(params).dbox_sheet * MM] if st.kind in ("A", "A'") else [st.t_riblet]  # Those in use: none is bought for it
    fits = [t for t in sheets if t <= room]
    t = max(fits) if fits else room
    outline = np.stack([(p - p[0]) @ u, (p - p[0]) @ v], axis=1)
    grain = outline[2] - outline[1]
    return FlatPart(name="tip_corner_gusset", group="brace", material="balsa", thickness=t, density=hw.balsa_density, outline=_ccw(outline), grain=tuple(grain / np.linalg.norm(grain)),
                    label="gusset in the tip's rear corner, between rib and trailing-edge strip" + ("" if fits else f", sanded to {t:.1f} mm"), placement=_placement(p[0] - w * t / 2, u, v))


def _tail_gussets(params, ribs) -> list:
    """The gussets [FlatPart] of the rib tails that reach no web: outboard of it the wedge, or nothing, is between the caps, and
    the tail only butts on their aft edges. A triangle lies flat in each corner of tail and caps, halfway up the tail, in glue
    along both, its grain along its long side: of the thickest sheet of the riblets' and the D-box's that goes in between the caps
    to the wedge, or, where neither does, against the caps' aft edges."""
    sv = C.settings_of(params)
    _, web_to, fill_to = web_span(params)
    half_wedge = np.sqrt(sv.le_strip_area) * MM / 2
    out = []
    for r in ribs:
        i, y, st = r["index"], r["y"], r["station"]
        if y <= web_to or st.n_layers == 0:
            continue
        faces = {"inner": y - (st.t_rib if i == len(ribs) - 1 else st.t_rib / 2), "outer": y + st.t_rib / 2}
        for side, y0 in faces.items():
            y1 = y0 + TAIL_GUSSET * (1 if side == "outer" else -1)
            if y1 > _half_span(params) or max(y0, y1) > cap_layer_ends(params)[0]:
                continue
            a, b = station(params, y0), station(params, y1)
            room = min(a.h_web, b.h_web) if max(y0, y1) <= fill_to else 0.0
            x2 = a.x_cap_aft + TAIL_GUSSET
            sheets = [st.t_riblet, sv.dbox_sheet * MM] if st.kind in ("A", "A'") else [st.t_riblet]
            sheets = [t for t in sheets if t <= a.z_upper(0.0, x2) - a.z_lower(0.0, x2)] or [min(sheets)]  # No thicker than the tail
            fits = [t for t in sheets if t <= room]
            t = max(fits or sheets)

            def front(s):  # Its front edge, halfway between the caps' inner faces
                x = s.xs + half_wedge if fits else s.x_cap_aft
                return s.to_3d(np.array([[x, (s.stack_inner(True, x) + s.stack_inner(False, x)) / 2]]))[0]

            p0, p1 = front(a), front(b)
            p2 = a.to_3d(np.array([[x2, (a.z_upper(0.0, x2) + a.z_lower(0.0, x2)) / 2]]))[0]
            u = (p2 - p0) / np.linalg.norm(p2 - p0)
            w = np.cross(u, p1 - p0)
            w /= np.linalg.norm(w)
            v = np.cross(w, u)
            outline = np.array([[0.0, 0.0], [np.dot(p2 - p0, u), 0.0], [np.dot(p1 - p0, u), np.dot(p1 - p0, v)]])
            grain = outline[2] - outline[1]
            out.append(FlatPart(
                name=f"gusset_{i:02d}_{side}", group="brace", material="balsa", thickness=t, density=hw.balsa_density, outline=_ccw(outline),
                grain=tuple(grain / np.linalg.norm(grain)), placement=_placement(p0 - w * t / 2, u, v),
                label=f"gusset, flat in the corner of rib {i:02d}'s tail and the caps, on its {'outboard' if side == 'outer' else 'inboard'} side"
                      + (", its front edge between the caps, against the wedge" if fits else ", its front edge on the caps' aft edges")))
    return out


def film_pull(params) -> float:
    """What the shrunk film pulls away from each bottom rib cap with [N per m of rib], where the lower surface is hollow
    (A'): its tension times the hollow's curvature (of the parabola nearest the surface aft of the spar) times the ribs' spacing."""
    tension = hw.mylar_shrink_stress * C.settings_of(params).mylar
    curvature = []
    for y in rib_stations(params):
        st = station(params, y)
        _, lower = st.inset(0.0)
        x, z = lower[lower[:, 0] > st.x_cap_aft].T * 1e-3
        curvature.append(-2 * np.polyfit(x - x.mean(), z, 2)[0])
    return max(0.0, tension * max(curvature) * float(rib_stations(params)[1]) * 1e-3)


def film_line_mass(params) -> float:
    """What the film's adhesive weighs in a line on the top cap of every rib between the root's and the tip's, both halves [kg]: under what the mass model's figure
    (`hw.mylar_adhesive_areal_density`, for the frame's edges) can tell."""
    lengths = [st.x_te - st.x_cap_aft for st in (station(params, float(y)) for y in rib_stations(params)[1:-1])]
    return 2 * float(np.sum(lengths)) / MM * hw.rib_cap_width * FILM_LINE


def web_span(params) -> tuple:
    """(y0, y1, y2) [mm]: the web runs from y0, just clear of the brace's end, to y1, where the caps leave it `WEB_DEPTH_MIN`, and the sanded wedge from there to
    y2, the caps' end, or where they leave it `WEDGE_MIN`."""
    y0, (y1, y2, _) = _web_start(params), _gap_ends(params)
    return y0, y1, y2


def _web_start(params) -> float:
    """Where the web starts along the half [mm]: its end, cut square to a swept spar, clears the brace's."""
    brace = _brace(params)
    return brace["y1"] + station(params, 0.0).t_web / 2 * abs(np.sin(np.arctan(brace["slope"])))


def web_filler(params) -> tuple:
    """(y0, y1, mass) [mm, kg]: where thickened epoxy fills between the caps, from the wedge's end to theirs or to where they meet, and what it weighs in both halves."""
    _, y0, y1 = _gap_ends(params)
    if y1 < y0 + 1:
        return y0, y0, 0.0
    y = np.linspace(y0, y1, 50)
    area = np.trapezoid([max(station(params, q).h_web, 0.0) for q in y], y) * np.sqrt(C.settings_of(params).le_strip_area) * MM  # As wide as the wedge
    return y0, y1, 2 * float(area) * 1e-9 * FILLER_DENSITY


def web_note(params) -> str:
    """What the joints between the web's pieces cost: for the spar's sheet."""
    pieces = [p for p in parts(params) if p.name.startswith("web_") and p.group == "web" and isinstance(p, FlatPart)]
    long = max(float(np.ptp(p.outline[:, 0])) for p in pieces)
    return (f"The web is in {len(pieces)} pieces a half, {long:.0f} long, as its grain is upright and a sheet no wider. Tape on the sheet's back before it is cut carries them: bare, so low a strip snaps across. A butt between two, glued with CA, costs no strength: the shear crosses it along the grain, "
            f"as it crosses every other upright line of the web, and CA holds more than the balsa. Left dry, it would: each piece's ends then carry less over about its own height, some {station(params, 0.0).h_web / long:.0%} of its length")


def _gap_ends(params) -> tuple:
    """Where along the half [mm] the gap between the caps first is under `WEB_DEPTH_MIN`, `WEDGE_MIN` and `DEPTH_MIN`, or the caps' end."""
    y0, y_end = _web_start(params), float(cap_layer_ends(params)[0])
    y = np.unique(np.r_[np.linspace(y0, y_end, 400), cap_layer_ends(params)[1:] + 1e-3])
    y = y[(y >= y0) & (y <= y_end)]
    h = np.array([Station(params, q).h_web for q in y])

    def until(depth):
        low = np.flatnonzero(h <= depth)
        if len(low) == 0:
            return y_end
        k = low[0]
        return y0 if k == 0 else float(np.interp(-depth, [-h[k - 1], -h[k]], [y[k - 1], y[k]]))

    return until(WEB_DEPTH_MIN), until(WEDGE_MIN), until(DEPTH_MIN)


def _web_room(st: Station, brace=None, wedge=False) -> np.ndarray:
    """What keeps the nose and the tail of the rib at st apart [mm behind the spar line, front and aft]: the web, or the
    brace's way in (`_brace_way`), or, where the caps leave too little room for a web (`WEB_DEPTH_MIN`; only the wedge is between them, or nothing: a rib cut to go
    in there would end in a spur too thin to cut), the caps."""
    return np.array([-0.5, 0.5]) * (st.x_cap_aft - st.x_cap_front if wedge else st.t_web) if brace is None else _brace_way(st.params, brace, st.y)


def _less_caps(st: Station, face) -> np.ndarray:
    """The outline of what the spar caps leave of a face."""
    for n in (st.cap_notch(True), st.cap_notch(False)):
        face = face if n is None else _bool("cut", face, _face(n))
    return _outlines(face)[0]


def _nose(st: Station, room):
    """A rib's nose, or a riblet, at st [chord frame]: between the D-box's sheets, from the leading-edge strip to what stands `room` (`_web_room`) about the spar line."""
    face = st.inset_face(st.t_skin, st.le_square()[1], st.xs + room[0])
    return None if face is None else _less_caps(st, face)


def _rib_body(st: Station, brace=None, wedge=False):
    """The rib at station st, in its chord frame: {'nose': outline or None, 'tail': outline}, apart by `_web_room`; and where its caps start and its balsa ends."""
    kind = st.kind
    out = {}
    x_web = _web_room(st, brace, wedge)
    if kind in ("A", "A'"):
        out["nose"] = _nose(st, x_web)
    x_front = st.xs + x_web[1]
    over_caps = st.inset_face(st.t_skin, x_front, st.x_cap_aft)
    x_aft = max(st.x_cap_aft, x_front)  # Where the rib caps start
    aft = st.inset_face(st.t_rc, x_aft, st.x_te)
    up, lo = st.inset(st.t_rc)
    x_end = min(st.x_te, up[-1, 0])
    # The tail ends where it is too thin to cut, ahead of the trailing-edge strip if it must
    xg = np.linspace(x_aft, x_end, 400)
    thin = np.flatnonzero(st.z_upper(st.t_rc, xg) - st.z_lower(st.t_rc, xg) < DEPTH_MIN)
    if len(thin):
        x_end = xg[max(thin[0] - 1, 0)]
        aft = st.inset_face(st.t_rc, x_aft, x_end)
    tail = over_caps if aft is None else (aft if over_caps is None else _bool("fuse", over_caps, aft))
    out["tail"] = _less_caps(st, tail)
    out["x_tail_end"] = x_end
    out["x_rib_caps"] = x_aft
    if kind in ("A", "A'"):  # The caps' way to the nose
        # The root ribs' end on the block there, at the spar caps' front edge (`wing_mount.root_block`), clear of the wing's rear screw
        start = st.x_cap_front - ROOT_STRIP if st.y == 0 else None
        out["joint"] = [st.over_spar(upper, x_aft, start) for upper in (True, False)]
        for piece in [k for k in ("nose", "tail") if out[k] is not None]:
            face = _face(out[piece])
            for seg, t, nrm in out["joint"]:
                face = _bool("cut", face, _face(_ccw(np.vstack([seg + nrm, (seg - nrm * t[:, None])[::-1]]))))
            out[piece] = _outlines(face)[0]
    return out


def root_strip(params) -> dict:
    """What the root rib's top strip takes to lie flat on the rib's beveled edge, in the wing's surface, which leans by the dihedral against the plane that the rib bows in:
    `bow` [mm], how far it has to go sideways between its ends; `radius` [mm], the tightest of that bend; `stress` [Pa], of it, at its edges; `force` [N], at its middle, holds it so."""
    st, g, w = station(params, 0.0), _dihedral(params), hw.rib_cap_width * MM
    x = np.linspace(st.x_cap_aft, st.x_te, 60)
    z = np.polynomial.Polynomial.fit(x, st.z_upper(0.0, x), 4)  # (Smooth: the section is a polyline)
    curvature = float(np.abs(z.deriv(2)(x) / (1 + z.deriv(1)(x) ** 2) ** 1.5).max()) * np.sin(g)
    length = x[-1] - x[0]
    bow = float(np.abs(z(x) - np.interp(x, x[[0, -1]], z(x[[0, -1]]))).max()) * np.tan(g)
    E = hw.carbon_youngs_modulus * 1e-6  # [N/mm^2]
    return dict(bow=bow, radius=1 / curvature, stress=E * w / 2 * curvature * 1e6, force=48 * E * st.t_rc * w**3 / 12 * bow / length**3)


def _riblet_hole(st: Station) -> list:
    """The hole in a riblet's outline [chord frame, clockwise], in a list; none where it would be shorter than `RIBLET_HOLE`."""
    rim = st.t_skin + st.sv.riblet_depth * MM
    x = np.linspace(st.le_square()[1] + RIBLET_POST, st.x_cap_front - RIBLET_POST, 400)
    top, bottom = st.z_upper(rim, x), st.z_lower(rim, x)
    k = np.flatnonzero((top - bottom >= st.sv.riblet_hole * MM) & (x > st.inset(rim)[0][0, 0]))
    if len(k) == 0 or x[k[-1]] - x[k[0]] < RIBLET_HOLE:
        return []
    k = slice(k[0], k[-1] + 1)
    return [np.vstack([np.stack([x[k], top[k]], axis=1), np.stack([x[k], bottom[k]], axis=1)[::-1]])]


def _carbon(r) -> list:
    """The two rib caps of a rib of `_ribs`, each in one length: (side, (points of the outer face, thickness, outward normals)), as `Station.rib_cap`."""
    st, body = r["station"], r["body"]
    out = []
    for k, side in enumerate(("top", "bottom")):
        over = body["joint"][k] if "joint" in body else None
        aft = st.rib_cap(k == 0, body["x_rib_caps"] + (JOINT_RAMP if over else 0.0), body["x_tail_end"], k == 0 or not r["spliced"])
        out.append((side, aft if over is None else tuple(np.concatenate([a[:-1], b]) for a, b in zip(over, aft))))
    return out


def _ribs(params, brace):
    """Each rib: its station, its pieces' outlines in the half frame (x, z)."""
    ribs = []
    _, web_to, _ = web_span(params)
    spliced = {q["rib"] for q in te_splices(params)}
    for i, y in enumerate(rib_stations(params)):
        st = station(params, y)
        dist = y - (st.t_rib if i else 0.0)
        body = _rib_body(st, brace if (brace is not None and dist < brace["y1"]) else None, y > web_to and st.n_layers > 0)
        pieces = {k: st.to_half(v) for k, v in body.items() if k in ("nose", "tail") and v is not None}
        ribs.append(dict(index=i, y=y, station=st, pieces=pieces, body=body, spliced=i in spliced))
    return ribs


def board_z(params) -> float:
    """The building board's datum [mm, the half's frame]: `BOARD_ROOM` under the lowest point of any rib's lower edge."""
    return _build(params)["board_z"]


##### Developed sheets


def _from_symmetry(params, path) -> np.ndarray:
    """A strip's path from y = 0 out [mm, half's frame], its first point moved along its first segment to the plane of
    symmetry, which the dihedral cants."""
    path = np.array(path, dtype=float)
    a, v = path[0], (path[1] - path[0]) / (path[1, 1] - path[0, 1])
    t = np.tan(_dihedral(params))
    path[0] = a + v * (a[2] * t / (1 - v[2] * t))
    return path


def _ends(params) -> np.ndarray:
    """The normals of the planes [half's frame] that a strip along the whole half is cut to: of symmetry, and across the span at its tip."""
    g = _dihedral(params)
    return np.array([[0.0, np.cos(g), -np.sin(g)], [0.0, 1.0, 0.0]])


def _circle_xy(p1, p2, r1, r2, ref):
    """The point at distances r1, r2 from p1, p2 on the side of line p1-p2 away from `ref` (or left of p1->p2)."""
    d = np.linalg.norm(p2 - p1)
    a = (r1**2 - r2**2 + d**2) / (2 * d)
    h = np.sqrt(max(r1**2 - a**2, 0.0))
    e = (p2 - p1) / d
    n = np.array([-e[1], e[0]])
    base = p1 + a * e
    c1, c2 = base + h * n, base - h * n
    if ref is None:
        return c1
    side = np.sign(_cross(p2 - p1, ref - p1))
    return c1 if np.sign(_cross(p2 - p1, c1 - p1)) != side else c2


def _unfold(rows):
    """Flat (u, v) of a surface given as rows of 3-D points [mm] (one row per station, same count), by unfolding the
    triangle strip between each pair of rows: exact on a developable surface (the ruled panels of an untwisted wing)."""
    rows = [np.asarray(r, dtype=float) for r in rows]
    M = len(rows[0])
    flat = [np.zeros((M, 2))]
    a3 = rows[0]
    # The first row: unfolded with the first strip (zigzag), seeded along +v
    A = np.zeros((M, 2))
    B = np.zeros((M, 2))
    b3 = rows[1]
    A[1] = [0.0, np.linalg.norm(a3[1] - a3[0])]
    B[0] = _circle_xy(A[0], A[1], np.linalg.norm(b3[0] - a3[0]), np.linalg.norm(b3[0] - a3[1]), None)
    if B[0][0] < 0:
        B[0][0] = -B[0][0]
    for j in range(M - 1):
        # Triangle (a_{j+1}, b_{j+1}, b_j): b_{j+1}; then (a_{j+1}, a_{j+2}, b_{j+1}): a_{j+2}
        B[j + 1] = _circle_xy(A[j + 1], B[j], np.linalg.norm(b3[j + 1] - a3[j + 1]), np.linalg.norm(b3[j + 1] - b3[j]), A[j])
        if j + 2 < M:
            A[j + 2] = _circle_xy(A[j + 1], B[j + 1], np.linalg.norm(a3[j + 2] - a3[j + 1]), np.linalg.norm(a3[j + 2] - b3[j + 1]), B[j])
    flat = [A, B]
    for r in range(2, len(rows)):
        a3, b3, P = rows[r - 1], rows[r], flat[-1]
        Q = np.zeros((M, 2))
        ref = flat[-2]
        Q[0] = _circle_xy(P[0], P[1], np.linalg.norm(b3[0] - a3[0]), np.linalg.norm(b3[0] - a3[1]), ref[0])
        for j in range(M - 1):
            Q[j + 1] = _circle_xy(P[j + 1], Q[j], np.linalg.norm(b3[j + 1] - a3[j + 1]), np.linalg.norm(b3[j + 1] - b3[j]), P[j])
        flat.append(Q)
    return flat


def _settle(rows, flat):
    """The `flat` rows of `_unfold` moved to where the lengths to each point's neighbours, along, across and on both diagonals, come closest to those on the surface's `rows`, each
    strain squared times its length (Gauss and Newton). Unfolded one triangle after another, a surface that is a little twisted turns on itself: the D-box's sheet of a half in one length
    would be 6 mm off at its tip; settled, its lengths are true to 0.02%."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    x, q = np.concatenate(rows), np.concatenate(flat)
    k = np.arange(len(x)).reshape(len(rows), -1)
    i, j = np.concatenate([np.stack([a.ravel(), b.ravel()]) for a, b in ((k[:, :-1], k[:, 1:]), (k[:-1], k[1:]), (k[:-1, :-1], k[1:, 1:]), (k[:-1, 1:], k[1:, :-1]))], axis=1)
    length = np.linalg.norm(x[i] - x[j], axis=1)
    weight, n = length**-0.5, np.arange(len(length))
    for _ in range(20):
        off = q[i] - q[j]
        now = np.linalg.norm(off, axis=1)
        a = off / now[:, None] * weight[:, None]
        J = sparse.csr_matrix((np.concatenate([a.T.ravel(), -a.T.ravel()]), (np.tile(n, 4), np.concatenate([2 * i, 2 * i + 1, 2 * j, 2 * j + 1]))), shape=(len(n), 2 * len(q)))
        step = spsolve((J.T @ J + 1e-6 * sparse.eye(2 * len(q))).tocsc(), -J.T @ ((now - length) * weight)).reshape(-1, 2)
        q = q + step
        if np.abs(step).max() < 1e-4:
            break
    return list(q.reshape(len(rows), -1, 2))


def _clip_band(poly, v0, v1):
    """Sutherland-Hodgman: the polygon clipped to v0 <= v <= v1."""
    def clip(p, keep, cross):
        out = []
        for i in range(len(p)):
            a, b = p[i - 1], p[i]
            ka, kb = keep(a), keep(b)
            if kb:
                if not ka:
                    out.append(cross(a, b))
                out.append(b)
            elif ka:
                out.append(cross(a, b))
        return np.array(out)

    def at(v):
        return lambda a, b: a + (b - a) * (v - a[1]) / (b[1] - a[1])

    p = clip(np.asarray(poly), lambda q: q[1] >= v0, at(v0))
    return clip(p, lambda q: q[1] <= v1, at(v1)) if len(p) else p


def _grow(poly, d):
    """A counterclockwise polygon grown outward by d [mm], mitred (for the films' glue margins)."""
    p = _ccw(poly)
    closed = np.vstack([p[-1:], p, p[:1]])
    return _offset(closed, -d)[1:-1]


def _sheet_rows(params, ys, side, kind, tongue=None):
    """3-D rows of a sheet's surface at stations ys: 'dbox' (the D-box's mid-surface, leading edge to the caps' aft
    edge) or 'film' (the outer surface, the caps' aft edge to the trailing edge); side 'upper' or 'lower'. Also the
    section bands of the D-box at each station, for its formed shape."""
    rows, bands = [], []
    s = (1 - np.cos(np.linspace(0, np.pi, N_ARC))) / 2 if kind == "dbox" else np.linspace(0, 1, N_ARC)
    for y in ys:
        st = station(params, max(y, 0.0))
        d = st.t_skin / 2 if kind == "dbox" else 0.0
        up, lo = st.inset(d)
        b = up if side == "upper" else lo
        aft = st.x_cap_aft
        if tongue and tongue[0] - 1e-3 <= y <= tongue[1] + 1e-3:
            aft = max(aft, st.xs + tongue[2](y) - st.x_spar)
        x0, x1 = (b[0, 0], aft) if kind == "dbox" else (st.x_cap_aft, st.c)
        seg = _between(b, x0, x1)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
        pts = np.stack([np.interp(s * L[-1], L, seg[:, 0]), np.interp(s * L[-1], L, seg[:, 1])], axis=1)
        rows.append(st.to_3d(pts, canted=(y <= 0)))
        if kind == "dbox":
            op, ip, groove = st.dbox_section(side == "upper", aft)
            Lo = np.r_[0, np.cumsum(np.linalg.norm(np.diff(op, axis=0), axis=1))]
            Li = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ip, axis=0), axis=1))]
            q = np.linspace(0, 1, N_ARC)
            po = np.stack([np.interp(q * Lo[-1], Lo, op[:, 0]), np.interp(q * Lo[-1], Lo, op[:, 1])], axis=1)
            pi = np.stack([np.interp(q * Li[-1], Li, ip[:, 0]), np.interp(q * Li[-1], Li, ip[:, 1])], axis=1)
            bands.append(st.to_3d(np.vstack([po, pi[::-1], groove]), canted=(y <= 0)))
    return rows, bands


def _ply_bands(params, ys, upper) -> list:
    """The 3-D sections [mm] of the glass on a D-box sheet at stations ys: on its outer face, its own thickness outside the airfoil."""
    t, bands = hw.vtail_skins["glass"]["thickness"] * MM, []
    q = 1 - np.cos(np.linspace(0, np.pi / 2, 61))  # Closer at the nose; and no more than `formed_shape` takes, so that a facet of one face lies over its like of the other, closer than either's sag
    for y in ys:
        st = station(params, max(y, 0.0))
        on = st.dbox_section(upper)[0]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(on, axis=0), axis=1))]
        on = np.stack([np.interp(q * L[-1], L, on[:, 0]), np.interp(q * L[-1], L, on[:, 1])], axis=1)
        bands.append(st.to_3d(np.vstack([_offset(on, t if upper else -t), on[::-1]]), canted=(y <= 0)))
    return bands


def _ply(params, side, y1) -> FlatPart:
    """The glass on the D-box's sheet of a `side` from the root to y1 [mm], cut flat as the sheet is: its mark is the sheet's edge, `GLASS_MARGIN` inside the cloth's but at the outer end, which is cut to length."""
    glass, name = hw.vtail_skins["glass"], "top" if side == "upper" else "bottom"
    net, _, _ = _develop(params, 0.0, y1, side, "dbox")
    if side == "lower":  # As the sheet lies on it, its outer face down: seen from inside the wing. (`_develop` has the spar's edge on the same side for both sheets, and so the top one so)
        net = _ccw(net * [1.0, -1.0])
    a, b = (net[np.argmax(net @ [1.0, sign * 0.5])] for sign in (-1, 1))  # The corners of its outer end, and the room beyond, where no cloth goes
    along = (b - a) / np.linalg.norm(b - a)
    beyond = np.array([a - 99 * along, b + 99 * along, b + 99 * along + [99.0, 0.0], a - 99 * along + [99.0, 0.0]])
    outline = _outlines(_bool("cut", _face(_grow(net, GLASS_MARGIN)), _face(_ccw(beyond))))[0]
    t = glass["thickness"] * MM
    part = FlatPart(name=f"dbox_ply_{name}", group="dbox_ply", material="glass", thickness=t, density=hw.dbox_ply_areal_density / glass["thickness"], outline=outline, grain=(0.5**0.5, 0.5**0.5),
                    marks=[np.vstack([net, net[:1]])], mean_thickness=t * abs(_area(net)) / abs(_area(outline)), placement=None,
                    label=f"glass on the D-box's {name} sheet, y 0-{y1:.0f} mm, threads at 45 deg to the spar, seen from inside the wing, as the sheet is laid on it: the mark is the sheet's edge, {GLASS_MARGIN:.0f} mm of cloth outside it to trim off, none at the outer end")
    part.formed = _ply_bands(params, _sheet_stations(params, 0.0, y1), side == "upper")
    part.cut_by = _screw_holes(params, side)
    return part


def _sheet_stations(params, y0, y1, step=25.0, tongue=None):
    """Stations for a sheet from y0 to y1 [mm]: the planform's breaks and ribs within, the ends of its `tongue`, and at most `step` apart."""
    hs = _half_span(params)
    ys = np.r_[y0, y1, geo.wing_breaks(params) * hs, rib_stations(params), () if tongue is None else (tongue[0] - 0.2, *tongue[:2])]
    ys = np.unique(np.round(ys[(ys >= y0) & (ys <= y1)], 6))
    out = [ys[0]]
    for b in ys[1:]:
        n = int(np.ceil((b - out[-1]) / step))
        out.extend(np.linspace(out[-1], b, n + 1)[1:])
    return np.array(out)


def _develop(params, y0, y1, side, kind, tongue=None):
    """A sheet's flat outline (u along the span, v across it, counterclockwise) and its 3-D rows."""
    ys = _sheet_stations(params, y0, y1, tongue=tongue)
    rows, bands = _sheet_rows(params, ys, side, kind, tongue)
    flat = _settle(rows, _unfold(rows))
    # Turn it so that its edge at the spar (a D-box sheet's aft one, a film's front one), root to tip, runs along +u, as the grain does
    spar = -1 if kind == "dbox" else 0
    e = flat[-1][spar] - flat[0][spar]
    ang = -np.arctan2(e[1], e[0])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    flat = [f @ R.T for f in flat]
    o = flat[0][0].copy()
    flat = [f - o for f in flat]
    outline = np.vstack([flat[0][::-1], [f[0] for f in flat[1:]], flat[-1][1:], [f[-1] for f in flat[-2:0:-1]]])
    outline = _dedupe(outline)
    if np.mean(outline[:, 1]) < 0:  # The sheet across +v
        outline[:, 1] *= -1
    return _ccw(outline), rows, bands


def _loft(sections, ruled=True):
    """A solid lofted through closed 3-D polygons (same number of points)."""
    import cadquery as cq

    wires = [cq.Wire.makePolygon([cq.Vector(*map(float, p)) for p in s], close=True) for s in sections]
    return cq.Solid.makeLoft(wires, ruled)


def _ruled_shell(rows):
    import cadquery as cq

    faces = []
    for a, b in zip(rows[:-1], rows[1:]):
        wa = cq.Wire.makePolygon([cq.Vector(*map(float, p)) for p in a])
        wb = cq.Wire.makePolygon([cq.Vector(*map(float, p)) for p in b])
        faces.append(cq.Face.makeRuledSurface(wa, wb))
    return cq.Shell.makeShell(faces)


##### Parts


def _placement(origin, u, v):
    """4 x 4: (u, v, w) of a sheet to the frame, w = u x v."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    w = np.cross(u, v)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = u, v, w, origin
    return T


def _rib_placement(params, y, i, n, t):
    """A rib's sheet at y: (u, v) = the half frame's (x, z), its back face toward +y (w = -y), centered on y; the
    root's on the canted plane of symmetry, outboard of it; the tip's inside the tip."""
    if i == 0:
        g = _dihedral(params)
        v = np.array([0.0, np.sin(g), np.cos(g)])
        out = np.array([0.0, np.cos(g), -np.sin(g)])  # Outboard normal
        return _placement(t * out, [1, 0, 0], v), 1 / np.cos(g)
    y_back = y if i == n - 1 else y + t / 2
    return _placement([0.0, y_back, 0.0], [1, 0, 0], [0, 0, 1]), 1.0


def _build(params):
    key = _key(params)
    if key in _CACHE:
        return _CACHE[key]
    sv = C.settings_of(params)
    kind = sv.construction
    hs = _half_span(params)
    g = _dihedral(params)
    parts, extra = [], {}
    brace = _brace(params)
    ribbed = kind in ("A", "A'", "H")
    built_up = kind in ("A", "A'")
    balsa = hw.balsa_density

    # Ribs, their caps, and the board under them
    z_board = None
    if ribbed:
        ribs = _ribs(params, brace)
        z_low = min(float(p[:, 1].min()) for r in ribs for p in r["pieces"].values())
        z_board = z_low - BOARD_ROOM
        n = len(ribs)
        extra["rib_area"] = 0.0
        for r in ribs:
            i, y, st = r["index"], r["y"], r["station"]
            T, stretch = _rib_placement(params, y, i, n, st.t_rib)
            for piece, outline in r["pieces"].items():
                if i == 0 and piece == "nose":  # The block across the root is in its place (`wing_mount.root_block`)
                    continue
                extra["rib_area"] += abs(_area(outline)) * stretch
                uv = outline * [1.0, stretch]
                grain = np.array([np.cos(st.t), -np.sin(st.t) * stretch])
                parts.append(FlatPart(
                    name=f"rib_{i:02d}_{piece}", group="rib", material="balsa", thickness=st.t_rib, density=balsa,
                    outline=uv, grain=tuple(grain / np.linalg.norm(grain)),
                    label=f"rib {i:02d} {piece}, y = {y:.1f} mm" + (" (root, canted by the dihedral, its edges beveled by as much)" if i == 0 else ""),
                    placement=T, slant=(0.0, st.t_rib * np.tan(g)) if i == 0 else None))
            # Rib caps, top and bottom of the tail, and the strips that carry them past the spar
            for side, (seg, t_cap, nrm) in _carbon(r):
                path, up = st.to_3d(seg - nrm * t_cap[:, None] / 2, canted=(i == 0)), st.normal_to_3d(nrm)
                if i == 0:  # Along the middle of the rib's edge, in the surface: flat on the bevel
                    path[:, 1] += st.t_rib / 2 / np.cos(g)
                elif i == n - 1:
                    path[:, 1] -= st.t_rib / 2
                parts.append(StockPart(
                    name=f"rib_cap_{i:02d}_{side}", group="rib_cap", material="carbon",
                    stock=f"carbon strip {hw.rib_cap_width * MM:.1f} x {np.max(t_cap):.2f} mm",
                    section=(hw.rib_cap_width * MM, float(np.max(t_cap))), density=hw.carbon_density, path=path,
                    up=up, heights=t_cap,
                    label=f"rib {i:02d} {side} cap" + (f", on {'over' if side == 'top' else 'under'} the spar cap and along the nose" if "joint" in r["body"] else "")
                          + (", its aft end flush with the rib's" if side == "bottom" and not sv.bottom_covered else f", its aft {seg[-1, 0] - st.rib_cap_scarf(r['body']['x_tail_end']):.1f} mm "
                          f"sanded to a scarf on the inside: {t_cap[seg[:, 0] <= st.x_te + 1e-9][-1]:.2f} mm at the TE strip's front, "
                          + ("lapped on it" if side == "top" or not r["spliced"] else "where it ends on the splice"))))
        extra["ribs"] = ribs

    # Riblets (A, A'): noses of thinner balsa, holed
    web_from, web_to, fill_to = web_span(params)
    if built_up:
        for k, y in enumerate(riblet_stations(params)):
            st = station(params, y)
            nose = _nose(st, _web_room(st, brace if y < brace["y1"] else None, y > web_to and st.n_layers > 0))
            parts.append(FlatPart(
                name=f"riblet_{k:03d}", group="riblet", material="balsa", thickness=st.t_riblet, density=balsa,
                outline=st.to_half(nose), holes=[st.to_half(h) for h in _riblet_hole(st)], grain=(np.cos(st.t), -np.sin(st.t)), label=f"riblet {k:03d}, y = {y:.1f} mm",
                placement=_placement([0.0, y + st.t_riblet / 2, 0.0], [1, 0, 0], [0, 0, 1])))

    # Spar caps: each layer from the plane of symmetry to its end, top and bottom
    ends = cap_layer_ends(params)
    y_st = np.unique(np.r_[np.asarray(geo.wing_stations(params)) * hs, ends])
    cap = hw.cap_stocks[sv.cap_stock]
    cap_density = cap["mass_per_length"] / cap["area"]
    for k, y_end in enumerate(ends):
        for side, upper in (("top", True), ("bottom", False)):
            path, ups, chordwise = [], [], []
            for y in y_st[y_st <= y_end + 1e-9]:
                st = station(params, min(y, y_end - 1e-6) if y >= y_end else y)
                P, T, N = st.cap_frame(upper)
                h = cap["height"] * MM
                if st.bundled:
                    center = P + T * st.rod_offsets(k + 1)[k] + N * h / 2
                else:
                    center = P + N * (k + 0.5) * h
                p3 = st.to_3d(center[None, :])[0]
                path.append(p3)
                ups.append(-st.normal_to_3d(N))
                chordwise.append(st.normal_to_3d(T))
            path = _from_symmetry(params, path)
            path[-1, 1] = y_end
            flat = np.cross(chordwise, np.gradient(path, axis=0))  # Flat on the skin, along the chord and along itself
            ups = flat / np.linalg.norm(flat, axis=1)[:, None] * np.sign(np.sum(flat * ups, axis=1))[:, None]
            parts.append(StockPart(
                name=f"spar_cap_{side}_{k + 1}", group="spar_cap", material="carbon", stock=sv.cap_stock,
                section=(cap["width"] * MM,) if cap.get("bundled") else (cap["width"] * MM, cap["height"] * MM),
                density=cap_density, path=path, up=np.array(ups), ends=None if cap.get("bundled") else _ends(params),
                label=f"spar cap {side}, layer {k + 1}: {y_end:.1f} mm from the root"))

    # Web: between the stacks' inner faces, in pieces as long along the spar line as the Cricut cuts across a sheet
    root, tip = station(params, 0.0), station(params, hs)
    p0, p1 = np.array([root.x_spar, 0.0]), np.array([tip.x_spar, hs])
    along = np.linalg.norm(p1 - p0)
    u_hat = np.array([(p1 - p0)[0], (p1 - p0)[1], 0.0]) / along
    eps = 1e-3
    joints = np.linspace(web_from, web_to, 1 + max(1, int(np.ceil((web_to - web_from) * along / hs / WEB_PIECE_MAX - 1e-6)))) * along / hs  # Of the web's pieces, all as long
    y_web = np.unique(np.r_[np.linspace(0, hs, 97), np.asarray(geo.wing_stations(params)) * hs, ends - eps, ends + eps,
                            joints * hs / along, web_from, web_to])
    y_web = y_web[(y_web >= 0) & (y_web <= hs)]
    tops, bots = [], []
    for y in y_web:
        st = station(params, y)
        tops.append(float(st.stack_inner(True, st.xs)))
        bots.append(float(st.stack_inner(False, st.xs)))
    tops, bots = np.array(tops), np.array(bots)
    u_all = y_web * along / hs
    extra["web_area"] = 0.0
    for m, (u0, u1) in enumerate(zip(joints, joints[1:])):
        k = (u_all >= u0 - 1e-9) & (u_all <= u1 + 1e-9)
        u, top, bot = u_all[k] - u0, tops[k], bots[k]
        ok = np.r_[False, (y_web[k] >= web_from) & (y_web[k] <= web_to) & (top - bot > DEPTH_MIN), False].astype(int)
        edges = np.flatnonzero(np.diff(ok))  # Runs of the piece where the web has depth
        # A web that ends on a joint reaches the next piece by a rounding error: no piece
        runs = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if u[b - 1] - u[a] > 1e-6]
        twist = np.radians(float(np.mean(np.asarray(geo.wing_twists(params, (u0 + u1) / 2 / along)))))
        v_hat = np.array([np.sin(twist), 0.0, np.cos(twist)])
        v_hat -= u_hat * np.dot(v_hat, u_hat)
        v_hat /= np.linalg.norm(v_hat)
        w_hat = np.cross(u_hat, v_hat)
        y0 = u0 * hs / along
        origin = np.array([station(params, y0).x_spar, y0, 0.0]) - w_hat * root.t_web / 2
        for q, (a, b) in enumerate(runs):
            uu, tt, bb = u[a:b + 1].copy(), top[a:b + 1], bot[a:b + 1]
            outline = _ccw(_dedupe(np.vstack([np.stack([uu, bb], axis=1), np.stack([uu, tt], axis=1)[::-1]])))
            extra["web_area"] += abs(_area(outline))
            parts.append(FlatPart(
                name=f"web_{m:02d}" + (f"_{q}" if len(runs) > 1 else ""), group="web", material="balsa",
                thickness=root.t_web, density=balsa, outline=outline, grain=(0.0, 1.0),
                label=f"web {m:02d}, {y0:.0f} mm from the root, grain vertical", placement=_placement(origin, u_hat, v_hat)))
    if fill_to > web_to:  # Outboard of the web: a square balsa strip sanded to a wedge between the caps
        a = np.sqrt(sv.le_strip_area) * MM
        ys = np.unique(np.r_[web_to, y_web[(y_web > web_to) & (y_web < fill_to)], fill_to])
        sts = [station(params, y) for y in ys]
        mids = [st.to_3d(np.array([[st.xs, (st.stack_inner(True, st.xs) + st.stack_inner(False, st.xs)) / 2]]))[0] for st in sts]
        h_fill = np.array([max(st.h_web, DEPTH_MIN) for st in sts])
        parts.append(StockPart(
            name="web_wedge", group="web", material="balsa", stock=f"{a:.2f} mm sq hard balsa (1/16 in)", section=(a, a),
            density=balsa, path=np.array(mids), up=np.array([st.normal_to_3d(np.array([0.0, 1.0])) for st in sts]),
            heights=h_fill, label=f"wedge between the caps outboard of the web, y {web_to:.0f}-{fill_to:.0f} mm, grain along the "
                                  f"span, sanded from {h_fill[0]:.2f} to {h_fill[-1]:.2f} mm high"))

    # Dihedral brace, in the web's place at the root, across both halves (airplane frame), its edges on the caps: as deep as
    # slides in between them (`_brace_edges`), leaning as they do, so with square edges
    t_b, arm, a_b = brace["thickness"], brace["arm"], np.arctan(brace["lean"])
    y_b, tops, bots = _brace_edges(params, brace["x"], t_b, brace["y1"])

    def to_air(y, z):  # The half's (y, z) to the airplane's (y, z)
        return np.stack([y * np.cos(g) - z * np.sin(g), y * np.sin(g) + z * np.cos(g)], axis=-1)

    # Its edges meet the plane of symmetry where each half's edge crosses it
    def at_center(line):
        a, b = line[0], line[1]
        return a + (b - a) * (0 - a[0]) / (b[0] - a[0])

    right_top, right_bot = to_air(y_b, tops.mean(axis=1)), to_air(y_b, bots.mean(axis=1))
    rt = np.vstack([[at_center(right_top)], right_top[right_top[:, 0] > 0]])
    rb = np.vstack([[at_center(right_bot)], right_bot[right_bot[:, 0] > 0]])
    mirror = np.array([-1.0, 1.0])
    outline = _dedupe(np.vstack([rb, rt[::-1], (rt * mirror)[1:], (rb * mirror)[::-1][:-1]]))
    z_mid = (rt[0, 1] + rb[0, 1]) / 2
    outline = _ccw((outline - [0.0, z_mid]) / [1.0, np.cos(a_b)])  # In its leaning plane, from its middle
    aft, up = np.array([np.cos(a_b), 0.0, np.sin(a_b)]), np.array([-np.sin(a_b), 0.0, np.cos(a_b)])
    parts.append(FlatPart(
        name="dihedral_brace", group="brace", material="7075-T6 aluminium", thickness=t_b, density=BRACE_DENSITY,
        outline=outline, grain=None, mirrored_twin=False, frame="airplane",
        label=(f"dihedral brace, {t_b:g} mm 7075-T6 aluminium plate, {2 * arm:.0f} mm long, on edge between the caps, {brace_gap(params):.1f} mm of glue at each; its edges "
               f"square, it leans {abs(np.degrees(a_b)):.1f} deg {'forward' if a_b > 0 else 'aft'}, as the caps do; " + brace_note(params)),
        placement=_placement(np.array([brace["x"] - brace["forward"] * brace["y0"], 0.0, z_mid]) - aft * t_b / 2, [0, 1, 0], up)))
    extra["brace"], extra["web_span"] = brace, (web_from, web_to, fill_to)

    # D-box sheets (A, A'), leading edge round the nose to the caps' aft edge, as long as a sheet as sold
    if built_up:
        y_r = rib_stations(params)
        mat = DBOX_SHEET[0]
        n_p = int(np.ceil(hs / mat))
        while True:
            cuts = [0.0] + [y_r[np.argmin(np.abs(y_r - hs * q / n_p))] for q in range(1, n_p)] + [hs]
            cuts = sorted(set(cuts))
            pieces = []
            for side in ("upper", "lower"):
                for q, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                    pieces.append((side, q, a, b, _develop(params, a, b, side, "dbox", _root_tongue(params, brace) if side == "upper" and a == 0 else None)))
            if all(np.ptp(o[:, 0]) <= mat for *_, (o, _, _) in pieces) or n_p > 20:
                break
            n_p += 1
        for side, q, a, b, (outline, rows, bands) in pieces:
            sheet = DBOX_SHEET[1]
            n_band = int(np.ceil(np.ptp(outline[:, 1]) / sheet))
            v0 = outline[:, 1].min()
            for j in range(n_band):
                o = outline if n_band == 1 else _ccw(_clip_band(outline, v0 + j * sheet, v0 + (j + 1) * sheet))
                part = FlatPart(
                    name=f"dbox_{'top' if side == 'upper' else 'bottom'}_{q}" + (f"_{j}" if n_band > 1 else ""),
                    group="dbox", material="balsa", thickness=sv.dbox_sheet * MM, density=balsa, outline=o,
                    grain=(1.0, 0.0), label=f"D-box {'top' if side == 'upper' else 'bottom'} {q}, y {a:.0f}-{b:.0f} mm, "
                                            "grain along the spar" + ("; its tongue at the root closes the corner over the brace" if side == "upper" and a == 0 else ""),
                    placement=None)
                part.formed = bands  # 3-D sections of the formed sheet (`formed_shape` lofts them)
                if a == 0.0:
                    part.cut_by = _screw_holes(params, side)
                parts.append(part)
        if C.glass_end(params):
            parts += [_ply(params, side, y_r[C.glass_end(params)]) for side, face in (("upper", "top"), ("lower", "bottom")) if sv.dbox_glass in (face, "both")]

    # Leading-edge strip (A, A') and trailing-edge strip (A, A', H): along the wing's stations
    y_le = np.asarray(geo.wing_stations(params)) * hs
    if built_up:
        a_le = np.sqrt(sv.le_strip_area) * MM
        path, ups = [], []
        for y in y_le:
            st = station(params, y)
            sq, _ = st.le_square()
            path.append(st.to_3d(sq.mean(axis=0)[None, :])[0])
            ups.append(st.normal_to_3d(np.array([0.0, 1.0])))
        parts.append(StockPart(
            name="le_strip", group="le_strip", material="balsa", stock=f"{a_le:.2f} mm sq hard balsa (1/16 in)",
            section=(a_le, a_le), density=balsa, path=_from_symmetry(params, path), up=np.array(ups), ends=_ends(params),
            label="leading-edge strip, front corners sanded to the D-box's inside"))
        cracks = [f"{u:.1f} ({abs(a):.1f} deg {'aft' if a > 0 else 'forward'})" for _, u, a in turns(parts[-1])]
        parts[-1].label += f"; cracked where it turns, at {', '.join(cracks)} from the root" if cracks else "; bent round the edge's turns by hand, not cracked"
        rod = hw.cap_stocks[hw.leading_edge_rod]
        path = _from_symmetry(params, [st.to_3d(st.le_rod()[0][None, :])[0] for st in (station(params, y) for y in y_le)])
        parts.append(StockPart(
            name="le_rod", group="le_strip", material="carbon", stock=hw.leading_edge_rod, section=(rod["width"] * MM,), density=rod["mass_per_length"] / rod["area"], path=path, up=np.tile([0.0, 0.0, 1.0], (len(path), 1)),
            label="leading edge's rod, flush in a groove filed along the seam of the D-box's sheets"))
        parts[-1].label += "; in lengths that butt where it turns" if turns(parts[-1]) else "; bent round the edge's turns, not cut"
        if sv.dbox_sheet * MM < rod["width"] * MM:  # It reaches into the strip
            parts[-2].cut_by = solid_of(replace(parts[-1], section=(rod["width"] * MM + 2 * LE_ROD_GLUE,)))
    if ribbed:
        parts += [_root_gusset(params, brace), *([] if built_up else [_root_fillet(params, brace)]), _corner_gusset(params), *_tail_gussets(params, extra["ribs"]), *_te_parts(params)]

        # Films: top aft of the caps (A, H), and the bottom too (A'); a pattern with its glue margin all round
        film_density = (hw.mylar_films[sv.mylar] + hw.mylar_adhesive_areal_density) / (sv.mylar * MM) * 1e3  # kg/m^3
        extra["film_area"] = 0.0
        for side in ("upper", "lower") if sv.bottom_covered else ("upper",):
            outline, rows, _ = _develop(params, 0.0, hs, side, "film")
            extra["film_area"] += abs(_area(outline))
            part = FlatPart(
                name=f"film_{'top' if side == 'upper' else 'bottom'}", group="film", material="mylar",
                thickness=sv.mylar * MM, density=film_density, outline=_grow(outline, FILM_GLUE_MARGIN), grain=None,
                marks=[np.vstack([outline, outline[:1]])],
                label=f"Mylar {sv.mylar * 1e6:.1f} um, {'top' if side == 'upper' else 'bottom'}: the mark is the "
                      f"covered edge, {FILM_GLUE_MARGIN:.0f} mm glue margin outside it (judged)",
                placement=None)
            part.formed = rows
            parts.append(part)

    for part in parts:  # No steps or edges that only a computer sees
        if isinstance(part, FlatPart) and part.formed is None:
            part.outline, part.holes = _decimate(part.outline), [_decimate(h) for h in part.holes]
    out = dict(parts=parts, board_z=z_board, extra=extra, brace=brace)
    if len(_CACHE) > 8:
        _CACHE.clear()
    _CACHE[key] = out
    return out


def parts(params) -> list:
    """All parts of this module's scope for params["wing_construction"]: the right half's ribbed structure (A, A',
    H's aft section) and every construction's spar caps, web and dihedral brace."""
    return list(_build(params)["parts"])


def formed_shape(part):
    """The CadQuery shape of a formed sheet (a D-box sheet: a solid lofted through its sections; a film: a ruled
    shell through its surface), in the wing half's frame."""
    sections = part.formed[:: max(1, len(part.formed) // 24)] + ([part.formed[-1]] if (len(part.formed) - 1) % max(1, len(part.formed) // 24) else [])
    step = max(1, len(sections[0]) // 64)
    sections = [np.vstack([s[::step], s[-1:]]) if (len(s) - 1) % step else s[::step] for s in sections]
    if part.group != "film":
        return _loft(sections)
    return _ruled_shell(sections)


##### Sections, for the drawings


def _around(outline, holes):
    """One closed polygon round a part and its holes, joined to each by a cut at its front."""
    out = np.asarray(outline, dtype=float)
    for h in holes:
        k = int(np.argmin(h[:, 0]))
        i = int(np.argmin(np.linalg.norm(out - h[k], axis=1)))
        out = np.vstack([out[: i + 1], np.roll(h, -k, axis=0), h[k : k + 1], out[i:]])
    return out


def section_layers(params, y) -> list:
    """
    The as-built section at span y [mm] in the rib's plane, the half's (x, z) [mm]: (group, material, closed polygon)
    for each layer present there. Ribs and riblets appear where y is
    within a sheet's thickness of one (`rib_stations`); films are the outer surface's skin, outside it by their
    thickness.
    """
    b = _build(params)
    sv = C.settings_of(params)
    kind = sv.construction
    st = station(params, y)
    out = []
    to = st.to_half

    def band(outer, inner, x0, x1):
        o, i_ = _between(outer, x0, x1), _between(inner, x0, x1)
        return to(_ccw(np.vstack([o, i_[::-1]])))

    near = [r for r in b["extra"].get("ribs", ()) if abs(r["y"] - y) <= r["station"].t_rib]
    if kind in ("A", "A'"):
        for k in (0, 1):
            op, ip, groove = st.dbox_section(k == 0)
            if near:  # Pressed in where a rib's strip crosses the spar cap
                seg = near[0]["body"]["joint"][k][0]
                x = np.union1d(ip[:, 0], seg[(seg[:, 0] > ip[0, 0]) & (seg[:, 0] < st.x_cap_aft), 0])
                z, over = np.interp(x, ip[:, 0], ip[:, 1]), (x >= seg[0, 0]) & (x >= st.x_cap_front - JOINT_STEP)
                ip = np.stack([x, np.where(over, (np.minimum if k else np.maximum)(z, np.interp(x, seg[:, 0], seg[:, 1])), z)], axis=1)
            out.append(("dbox", "balsa", to(_ccw(np.vstack([op, ip[::-1], groove])))))
            if sv.dbox_glass in (("top", "bottom")[k], "both") and y <= rib_stations(params)[C.glass_end(params)]:
                out.append(("dbox_ply", "glass", band(st.inset(-hw.vtail_skins["glass"]["thickness"] * MM)[k], st.inset(0.0)[k], *op[[0, -1], 0])))
        middle, r = st.le_rod()
        turn = np.linspace(0, 2 * np.pi, 17)[:-1]
        out.append(("le_strip", "carbon", to(middle + r * np.stack([np.cos(turn), np.sin(turn)], axis=1))))
        strip = _bool("cut", _face(st.le_strip_polygon()), _face(middle + (r + LE_ROD_GLUE) * np.stack([np.cos(turn), np.sin(turn)], axis=1)))
        out.append(("le_strip", "balsa", to(_outlines(strip)[0])))
    for upper in (True, False):
        for poly in st.cap_layer_polygons(upper):
            out.append(("spar_cap", "carbon", to(poly)))
    brace, (web_from, web_to, fill_to) = b["brace"], b["extra"]["web_span"]
    if y < web_from:
        x0 = st.xs + brace["x"] - brace["forward"] * y - st.x_spar - brace["thickness"] / 2
        bw = st.web_polygon(x0, x0 + brace["thickness"])
        if bw is not None:
            out.append(("brace", "7075-T6 aluminium", to(_ccw(bw))))
    elif y <= fill_to:
        half = (st.t_web if y <= web_to else np.sqrt(sv.le_strip_area) * MM) / 2
        web = st.web_polygon(st.xs - half, st.xs + half)
        if web is not None:
            out.append(("web", "balsa", to(_ccw(web))))
    if kind in ("A", "A'", "H"):
        if near:
            r = near[0]
            for piece, outline in r["pieces"].items():
                out.append(("printed", "LW-PLA", outline) if r["index"] == 0 and piece == "nose" else ("rib", "balsa", outline))
            for _, (seg, t_cap, nrm) in _carbon(r):
                out.append(("rib_cap", "carbon", to(_ccw(np.vstack([seg, (seg - nrm * t_cap[:, None])[::-1]])))))
        if kind in ("A", "A'") and not near:
            for p in b["parts"]:
                if p.group == "riblet" and abs(p.placement[1, 3] - st.t_riblet / 2 - y) <= st.t_riblet:
                    out.append(("riblet", "balsa", _around(p.outline, p.holes)))
        out.append(("te_strip", "carbon", to(st.te_strip_polygon())))
        t_m = sv.mylar * MM
        x0 = st.x_cap_aft - FILM_GLUE_MARGIN
        for k in ((0, 1) if sv.bottom_covered else (0,)):
            o = st.inset(0.0)[k]
            film = st.inset(-t_m)[k]
            out.append(("film", "mylar", band(film, o, max(x0, film[0, 0]), min(st.c, film[-1, 0]))))
    return out


def conflicts(params) -> list:
    """Where the design's own sizes make parts meet: (y [mm], what, by how much [mm]) at the ribs and the analysis
    stations. "spar caps overlap": the stacks, tilted to the skin's slope at the spar, cross (the model's h_web takes
    them flat); "no web": the stacks leave less than `DEPTH_MIN` between them, and the web stops there."""
    hs = _half_span(params)
    ys = np.unique(np.r_[rib_stations(params) if C.settings_of(params).construction in ("A", "A'", "H") else [],
                         np.asarray(geo.wing_stations(params)) * hs])
    out = []
    for y in ys:
        st = station(params, y)
        if st.n_layers == 0:
            continue
        corners = [st.cap_notch(True, 0.0), st.cap_notch(False, 0.0)]
        x = np.linspace(min(c[:, 0].min() for c in corners), max(c[:, 0].max() for c in corners), 41)
        gap = float(np.min(st.stack_inner(True, x) - st.stack_inner(False, x)))
        if gap < 0:
            out.append((float(y), "spar caps overlap", -gap))
        elif st.h_web < DEPTH_MIN:
            out.append((float(y), "no web", st.h_web))
    return out


##### Mass check


_MODEL_GROUPS = dict(spar_cap="spar_caps", web="web", dbox="dbox", le_strip="leading_edge", te_strip="trailing_edge",
                     rib="ribs", riblet="riblets", rib_cap="rib_caps", film="covering")


def mass_check(params) -> list:
    """(group, the CAD's mass of both halves [kg], the model's [kg]) for each group of this module's parts. The ribs'
    are as built, the films' as covering (their glue margins are a row of their own, 'film
    margin', which the model leaves out); the brace's model mass is the joint's allowance (`hw.wing_joint_mass`,
    which also covers the tips)."""
    b = _build(params)
    ws = C.wing_structure(params)
    sec = ws["section"]
    eta = np.asarray(ws["eta"], dtype=float)
    hs_m = params["span"] / 2
    model = {k: float(C._span_integral(np.asarray(m) * np.ones_like(eta), eta, hs_m)) for k, (m, _) in sec["parts"].items()}
    cad = {}
    for p in b["parts"]:
        cad[p.group] = cad.get(p.group, 0.0) + p.mass() * p.quantity * (2 if p.mirrored_twin else 1)
    sv = C.settings_of(params)
    extra = b["extra"]
    if "rib_area" in extra:
        cad["rib"] = 2 * extra["rib_area"] * sv.rib_sheet * MM * 1e-9 * hw.balsa_density
    rows = []
    for group, key in _MODEL_GROUPS.items():
        if group in cad or key in model:
            m_cad = cad.get(group, 0.0)
            if group == "film":
                areal = hw.mylar_films[sv.mylar] + hw.mylar_adhesive_areal_density
                covered = 2 * extra["film_area"] * 1e-6 * areal
                rows.append(("film", covered, model.get(key, 0.0)))
                rows.append(("film margin", m_cad - covered, 0.0))
                continue
            if group == "dbox":
                m_cad += sealer_mass(params) + cad.get("dbox_ply", 0.0)
            rows.append((group, m_cad, model.get(key, 0.0)))
    rows.append(("brace", cad.get("brace", 0.0), hw.wing_joint_mass[sv.construction]))
    return rows


def mass_reasons(params) -> dict:
    """{group: why its CAD mass differs from the model's} for the groups of `mass_check`."""
    sv = C.settings_of(params)
    hs = _half_span(params)
    n_ribs = len(rib_stations(params))
    s_model = float(params["rib_spacing"]) * MM
    why = dict(
        spar_cap="the caps end in the canted plane of symmetry; and a layer above the "
                 f"first ends sooner where it would leave the web less than {DEPTH_MIN} mm",
        web="the brace stands in its place at the root" + (
            f", and outboard of where it is {WEB_DEPTH_MIN:g} mm deep a wedge of 1/16 in square balsa twice as wide" if np.ptp(web_span(params)[1:]) > 1 else ""),
        dbox="the model's sheet ends at the spar line, the CAD's at the caps' aft edge, and is "
             "developed on the mid-surface of the swept, tapered nose",
        le_strip="as bought (its sanded corners not taken off)",
        rib=f"{n_ribs} ribs a half (the root and the tip included) against the model's half-span / spacing = "
            f"{hs / s_model:.1f}; less "
            + ("the leading-edge strip's seat, " if sv.construction in ("A", "A'") else "")
            + "the web and brace, the caps' notches, the sheet and rib caps over its edges and the trailing-edge "
              "strip's zone, which the model's solid section counts",
        riblet=f"{riblets_per_bay(params)} a bay against the model's smooth count, each cut round the web and the caps",
        rib_cap=f"{n_ribs} ribs a half against {hs / s_model:.1f} (as the ribs), each onto the trailing-edge strip where the model's runs the whole aft length"
                + ("; and they run on along the noses, which the model's do not" if sv.construction in ("A", "A'") else ""),
        film="the covered area: from the caps' aft edge (the model's: the spar line) to the trailing edge",
        **{"film margin": f"the {FILM_GLUE_MARGIN:.0f} mm glue margin all round each pattern (judged), not in the model"},
        brace="the brace, the ribs' gussets and the trailing edge's splices, against the model's allowance for the whole joint "
              "and the tips",
    )
    return why


def mass_report(params) -> str:
    """`mass_check` as text, each difference over 2% explained (`mass_reasons`)."""
    why = mass_reasons(params)
    lines = [f"{'group':12s} {'CAD [g]':>9s} {'model [g]':>10s} {'diff':>7s}"]
    for group, cad, model in mass_check(params):
        diff = (cad / model - 1) if model > 0 else np.inf
        lines.append(f"{group:12s} {cad * 1e3:9.3f} {model * 1e3:10.3f} "
                     + (f"{diff * 100:6.1f}%" if model > 0 else "      -")
                     + (f"  {why.get(group, '')}" if abs(diff) > 0.02 else ""))
    return "\n".join(lines)


##### Solids, for the demo STEP


def _matrix_location(T):
    import cadquery as cq
    from OCP.gp import gp_Trsf

    tr = gp_Trsf()
    tr.SetValues(*[float(T[i, j]) for i in range(3) for j in range(4)])
    return cq.Location(tr)


def solid_of(part):
    """A CadQuery shape of a part of this module, in its frame [mm]."""
    from feather.cad import assembly

    if getattr(part, "cut_by", None) is not None:
        return solid_of(replace(part, cut_by=None)).cut(part.cut_by)
    if isinstance(part, FlatPart):
        if part.formed is not None:
            return formed_shape(part)
        return assembly.flat_shape(part)
    if isinstance(part, StockPart):
        path, up = np.asarray(part.path, float), np.asarray(part.up, float)
        if len(path) > 30:  # Enough for a solid model of a curved strip
            k = np.unique(np.r_[np.linspace(0, len(path) - 1, 30).astype(int)])
            path, up = path[k], up[k]
        tan = np.gradient(path, axis=0)
        tan /= np.linalg.norm(tan, axis=1)[:, None]
        side = np.cross(tan, up)
        side /= np.linalg.norm(side, axis=1)[:, None]
        upn = np.cross(side, tan)
        if len(part.section) == 1:
            a = np.linspace(0, 2 * np.pi, 17)[:-1]
            r = part.section[0] / 2
            secs = [p + r * (np.cos(a)[:, None] * s + np.sin(a)[:, None] * u) for p, s, u in zip(path, side, upn)]
        else:
            w, h = part.section
            h = np.full(len(path), h) if part.heights is None else np.interp(
                np.linspace(0, 1, len(path)) if len(path) == len(part.path) else k / (len(part.path) - 1),
                np.linspace(0, 1, len(part.path)), part.heights)
            secs = [np.array([p + s * sw * w / 2 + u * sh * hi / 2 for sw, sh in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    for p, s, u, hi in zip(path, side, upn, h)]
        return _loft(secs)
    return part.shape


def export_step(params, path, groups=None):
    """Writes the half's structure (this module's parts, the brace in the half's frame) to a STEP file."""
    import cadquery as cq

    colors = dict(rib="burlywood", riblet="burlywood", web="peru", dbox="wheat", le_strip="sienna", te_strip="black",
                  spar_cap="gray20", rib_cap="gray30", brace="gray80", film="lightblue")
    asm = cq.Assembly(name="builtup_half")
    g = _dihedral(params)
    for p in parts(params):
        if groups is not None and p.group not in groups:
            continue
        shape = solid_of(p)
        if p.frame == "airplane":  # Back to the half's frame: undo the dihedral
            R = np.eye(4)
            R[1:3, 1:3] = [[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]]
            shape = shape.moved(_matrix_location(R))
        asm.add(shape, name=p.name, color=cq.Color(colors.get(p.group, "gray50")))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    asm.export(str(path))
    return Path(path)


def main(argv=None):
    from feather import design as d

    argv = sys.argv[1:] if argv is None else argv
    params = d.load_params(argv[0])
    out = Path(argv[1]) if len(argv) > 1 else Path("build/cad_builtup")
    name = Path(argv[0]).stem
    print(mass_report(params))
    print(f"Wrote {export_step(params, out / f'{name}_structure.step')}")


if __name__ == "__main__":
    main()
