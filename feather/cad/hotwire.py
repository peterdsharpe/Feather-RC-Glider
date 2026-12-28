"""
Hot-wire templates and cut files of Feather's foam (`feather.cad.cores`): for each panel, its root and tip templates,
and one CSV per pass of the wire, its root and tip coordinates synchronized.

Each panel is cut from one block (`cores.foam_block`) whose end faces are the panel's root and tip planes. In the
block's frame, X runs aft along the chord and Y up, both from the block's lower forward corner (the datum: its x0,
z0 in the wing half's frame are in each file's header). The wire's path runs `kerf[foam]` outside the foam's faces
(half the width the wire burns; judged, Peter should calibrate it on his cutter and foam: cut a test block and
measure). Root and tip paths have equal point counts, matched point by point at the same chord fraction (one ruling
of the planform) and, between corners, at equal fractions of arc length: `cores.matched`.

Passes (`constructions.build` counts them): H, top and bottom (each also cuts half of the core's aft face, at the
web); B', B, top, bottom, then the slot of the caps and web, a loop the wire enters and leaves from above, which
splits the block's core into its front and aft cores and frees the slot's foam. After each pass the cut-off waste
goes back as the cradle. Where the web's gap is narrower than two kerfs the wire runs down its middle, and the gap
comes out one kerf wide.

The MIT AeroAstro CNC hot-wire cutter's file format is not known: the CSVs are plain columns X, Y (root face), U, V
(tip face) [mm], at the block's faces (the machine's own software projects them to its towers if it needs to).
"""

from pathlib import Path

import numpy as np

from feather import constructions as cs
from feather.cad import cores
from feather.cad.parts import FlatPart

kerf = {"EPS": 0.4, "XPS": 0.25}  # From the wire's path to the cut face [mm]: half the burned width (judged)
template_thickness = 1.5  # Birch ply or chipboard, Cricut-cut [mm] (judged)
template_density = 700.0  # [kg/m^3] (judged; not flown)
tick = 2.0  # Length of the synchronization ticks on a template [mm]
sync_fractions = np.linspace(0.1, 0.9, 9)  # Of each surface's arc, where the ticks are


def _kerf(params) -> float:
    return kerf[cs.settings_of(params).foam]


def _outline_name(params) -> str:
    return "core" if params["wing_construction"] == "H" else "envelope"


def _surface_names(params):
    """The (aft face, surface) segments of the outline that each of the top and bottom passes cuts."""
    aft = ("aft_upper", "aft_lower") if params["wing_construction"] == "H" else ("end_upper", "end_lower")
    return {"top": (aft[0], "upper"), "bottom": (aft[1], "lower")}


def _slot_path(params, panel, y, block, k):
    """The slot's pass at y, in the wing half's (x, z) [mm]: down the front of the caps' and the web's void, under
    the core, and up its aft side, `k` inside its faces."""
    c = cores._curves(params, y)
    s = cores.slot_at(params, panel, c)
    xs = c.x_spar
    z_top = block["z0"] + block["size"][2]
    xq = np.linspace(s.x_front, s.x_aft, 9)
    z_b = float(np.min(cores._z(c.lower_in, xq))) - 2 * k
    xwf, xwa = min(s.x_web_front + k, xs), max(s.x_web_aft - k, xs)
    if not s.caps:
        return np.array([[xwf, z_top], [xwf, z_b], [xwa, z_b], [xwa, z_top]])
    xf, xa = s.x_front + k, s.x_aft - k
    up, lo = (lambda x: s.floor_upper(x) + k), (lambda x: s.floor_lower(x) - k)
    return np.array([[xf, z_top], [xf, up(xf)], [xwf, up(xwf)], [xwf, lo(xwf)], [xf, lo(xf)], [xf, z_b],
                     [xa, z_b], [xa, lo(xa)], [xwa, lo(xwa)], [xwa, up(xwa)], [xa, up(xa)], [xa, z_top]])


def cuts(params: dict, panel: int) -> dict:
    """{pass: (root path, tip path)} of a panel, each (N, 2) in the block's frame (X, Y) [mm], with the block
    (`cores.foam_block`) under "block"."""
    block = cores.foam_block(params, panel)
    k = _kerf(params)
    polys, ranges = cores.matched(params, panel)[_outline_name(params)]
    datum = np.array([block["x0"], block["z0"]])
    X_end = block["size"][0]
    out = {}
    for name, (aft, surface) in _surface_names(params).items():
        ends = []
        for poly in polys:
            off = cores.offset(poly, k)
            path = np.vstack([cores.segment(off, ranges[aft]), cores.segment(off, ranges[surface])[1:]])
            if name == "bottom":  # Its segments run from the leading edge: turn them round
                path = np.vstack([cores.segment(off, ranges[aft])[::-1], cores.segment(off, ranges[surface])[::-1][1:]])
            path = path - datum
            ends.append(np.vstack([[X_end, path[0, 1]], path, [0.0, path[-1, 1]]]))
        out[name] = tuple(ends)
    if params["wing_construction"] in cs._MOLDED:
        out["slot"] = tuple(_slot_path(params, panel, y, block, k) - datum for y in cores.panels(params)[panel])
    out["block"] = block
    return out


def write_cuts(params: dict, out_dir) -> list[Path]:
    """Writes one CSV per panel and pass to `out_dir`: '#' header lines (the panel, its block, the kerf, the
    offsets), then columns X, Y (root face), U, V (tip face) [mm]. Returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    foam = cs.settings_of(params).foam
    paths = []
    order = ["top", "bottom", "slot"]
    for p, (y0, y1) in enumerate(cores.panels(params)):
        c = cuts(params, p)
        b = c["block"]
        for i, name in enumerate(n for n in order if n in c):
            root, tip = c[name]
            path = out_dir / f"panel{p + 1}_{i + 1}_{name}.csv"
            header = [
                f"Feather wing, {params['wing_construction']}, right half (the left half: the same cut, the root face on "
                f"the other tower): panel {p + 1} of {len(cores.panels(params))}, pass {i + 1} ({name})",
                f"Panel: root face y = {y0:.2f} mm, tip face y = {y1:.2f} mm from the wing root (along the span)",
                f"Block: {foam}, {b['size'][1]:.1f} (span, the panel's length: its end faces the root and tip faces) x "
                f"{b['size'][0]:.0f} (X, chord) x {b['size'][2]:.0f} (Y, depth) mm; its datum (X = 0, Y = 0, lower "
                f"forward corner) at x = {b['x0']:.1f}, z = {b['z0']:.1f} mm of the wing half's frame (x aft from the "
                f"root's leading edge, z up)",
                f"Kerf: the path runs {_kerf(params):.2f} mm outside the foam's faces (half the burned width; judged, "
                f"calibrate); no other offset",
                "Root (X, Y) and tip (U, V) points are synchronized row by row; the format of the MIT cutter is not "
                "known: plain columns, mm",
            ]
            rows = np.column_stack([root, tip])
            with open(path, "w") as f:
                f.writelines(f"# {h}\n" for h in header)
                f.write("X,Y,U,V\n")
                f.writelines(",".join(f"{v:.3f}" for v in r) + "\n" for r in rows)
            paths.append(path)
    return paths


def _ticks(poly, r, inward=True):
    """Short ticks normal to segment r of a counterclockwise polygon at `sync_fractions` of its arc length."""
    seg = cores.segment(poly, r)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
    out = []
    for f in sync_fractions:
        i = int(np.clip(np.searchsorted(s, f * s[-1]), 1, len(seg) - 1))
        t = (f * s[-1] - s[i - 1]) / max(s[i] - s[i - 1], 1e-12)
        point = seg[i - 1] + t * (seg[i] - seg[i - 1])
        d = (seg[i] - seg[i - 1]) / max(np.linalg.norm(seg[i] - seg[i - 1]), 1e-12)
        n = np.array([-d[1], d[0]])  # Left of the direction: inward
        out.append(np.array([point, point + tick * n]))
    return out


def templates(params: dict) -> list:
    """
    Each panel's root and tip templates, FlatParts in the block's frame (u, v) = (X, Y) [mm]: the foam's outline
    offset outward by the kerf (the wire rides its edge on the top and bottom passes), with marks: the chord line,
    the spar's slot, the leading and trailing edges, and synchronization ticks at the same fractions of each
    surface's arc length at both ends (the same rulings: `cores.matched`). `placement` sets the template on its block
    face, outside the block.
    """
    kind = params["wing_construction"]
    if kind not in cores.FOAMED:
        return []
    k = _kerf(params)
    foam = cs.settings_of(params).foam
    out = []
    for p, (y0, y1) in enumerate(cores.panels(params)):
        m = cores.matched(params, p)
        polys, ranges = m[_outline_name(params)]
        block = cores.foam_block(params, p)
        datum = np.array([block["x0"], block["z0"]])
        for end, y, poly, slot in zip(("root", "tip"), (y0, y1), polys, m["slot"][0]):
            outline = cores.offset(poly, k) - datum
            upper, lower = cores._outer(params, y)
            le, te = upper[0] - datum, (upper[-1] + lower[-1]) / 2 - datum
            # The chord line, as far as the template reaches (the molded core ends short of the trailing edge)
            x_end = outline[:, 0].max() - k
            chord_end = le + (te - le) * min(1.0, (x_end - le[0]) / (te[0] - le[0]))
            marks = [np.array([le, chord_end]),
                     np.vstack([slot - datum, (slot - datum)[:1]]),  # The slot, closed
                     np.array([le - [3 + k, 0], le - [k, 0]])]  # The leading edge
            if te[0] <= x_end + 1e-6:  # The trailing edge, where the template has it
                depth = float(np.max(upper[:, 1]) - np.min(lower[:, 1]))
                marks.append(np.array([te - [0, depth], te + [0, depth]]))
            for name in ("upper", "lower"):
                marks += _ticks(outline, ranges[name])
            # Placed on its block face, outside the block: (u, v) to (x, z), the sheet's normal -y
            placement = np.array([[1.0, 0, 0, block["x0"]], [0, 0, -1, y if end == "root" else y + template_thickness],
                                  [0, 1, 0, block["z0"]], [0, 0, 0, 1]])
            out.append(FlatPart(
                name=f"panel{p + 1}_{end}_template", group="template", material="template",
                thickness=template_thickness, density=template_density, outline=outline, grain=None, marks=marks,
                label=f"Panel {p + 1} {end} (y = {y:.1f} mm), {foam}, kerf {k} mm (judged): X, Y from the block's "
                      f"datum (x {block['x0']:.0f}, z {block['z0']:.0f} mm); ticks at 10% of each surface's arc",
                placement=placement))
    return out
