"""
Cricut cut files of Feather's flat parts: the balsa parts nested on 12 x 24 in mats, three 4 in sheets side by side
on each, the grain along the sheets' 24 in (`hw.cutting_mat`, `hw.balsa_sheet_width`); and full-size pattern sheets
of the flat parts cut by hand (Mylar, glass, carbon tissue, templates).

- `nest(parts)` groups the FlatParts that the Cricut cuts by (material, thickness), expands their quantities, turns
  each so that its grain runs along its sheet (0 or 180 deg), and places them by bottom-left fill on a raster
  (`CELL`): each part as far toward the sheet's start as it goes, then as far toward its side, with `GAP` between
  parts and `EDGE` to the sheet's edges (exact: the raster is conservative, see `_mask`). A part wider than a
  sheet less its edges is a whole-sheet part (D-box sheets, web pieces a sheet's width long): its sheet's two long
  edges are its own, and it shares the sheet only with whole-sheet parts.
- Mirror twins: a part with `mirrored_twin` has a twin in the left half, its mirror image. Balsa has no hand, so the
  twin is the same outline turned over; it is cut as the mirror image all the same, named "<name>_L", so that its
  marks and label come out on its top face, as they do on the right half's ("<name>").
- `write_svg(mat, path)`, `write_dxf(mat, path)`: millimeters, the mat's corner at the origin, the sheets along its
  long side. Cut lines, score lines and drawn text (labels and grain arrows, as outlines, which Cricut Design Space
  imports as shapes: set them to "draw" or "pen") in separate colors (SVG: red cut, blue score, black text) or
  layers (DXF: CUT, SCORE, TEXT).
- `pattern_sheets(parts)`: the hand-cut flat parts, one full-size sheet per material and thickness, written with
  the same writers.
- Labels: each copy carries its short `code` (R03N: rib 3's nose; RL007: riblet 7; W03L: web piece 3 of the left
  half), `TEXT_HEIGHTS` high, on the part; a part too small for it is nested with a box beside it, `LABEL_GAP` off,
  where the label goes with a leader to the part. The grain arrow goes on the part where it fits.
- `legend(mat)`: the codes' key, and every copy on a mat: its code, name, place, and where its label and arrow are.
- `summary(mats, params)`: mats per material and thickness and their utilization, against the model's
  `constructions.build(...)["cricut_mats"]` and `constructions.cricut_mats_packed`.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage
from scipy.signal import fftconvolve

from feather import hardware as hw
from feather.cad.parts import FlatPart

MM = 1e3
GAP = 1.5  # [mm] Between parts (judged)
EDGE = 3.0  # [mm] From a part to its sheet's edge (judged)
CELL = 0.5  # [mm] Of the placing raster
CRICUT_MATERIALS = ("balsa",)  # Cut on the Cricut; every other flat part is a hand-cut pattern
TEXT_HEIGHTS = (3.0, 2.5)  # [mm] Of a label, the largest that fits inside its part (judged: 2.5 mm reads at arm's length)
LABEL_GAP = 1.0  # [mm] From a part to its label beside it, where the label does not fit on it (judged)
# A part's short code (`code`): its name's words abbreviated, its numbers kept; L the left half's mirror twin
WORDS = dict(rib="R", riblet="RL", web="W", nose="N", tail="T", dbox="D", top="T", bottom="B", film="F", brace="BR",
             tab="TB", left="L")
ARROW = (20.0, 3.0)  # [mm] Longest and shortest grain arrow (judged; the shortest fits on a 4 mm jig tab)
ARROW_WIDTH = 1.0  # [mm] Across its head (judged: a Cricut pen's line is about 0.4 mm)
PATTERN_GAP = 10.0  # [mm] Between parts on a pattern sheet (judged)


@dataclass
class Placed:
    """A copy of a part on a mat: its outline, holes and marks in the mat's frame [mm]."""

    name: str  # The copy's: the part's, "_L" for the left half's mirror twin, "_2" ... for more copies
    part: FlatPart
    sheet: int  # Sheet of the mat, 0 from the mat's long edge at v = 0
    outline: np.ndarray
    holes: list
    marks: list
    grain: tuple | None  # In the mat's frame
    mirrored: bool
    transform: np.ndarray  # 3 x 3: the part's (u, v) to the mat's (x, y)
    code: str = ""  # Short code drawn on the part (`code`); the name if empty
    notes: dict | None = None  # Its label and arrow as laid out when nested (`_layout`), in the mat's frame


@dataclass
class Mat:
    """One Cricut mat (or pattern sheet) of one material and thickness [mm]."""

    material: str
    thickness: float
    index: int
    size: tuple  # (along the grain, across) [mm]
    sheet_width: float  # [mm]; the sheets run along the mat's length, side by side across it
    n_sheets: int
    placed: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.material}_{self.thickness:.2f}_{self.index + 1}"

    def sheets_used(self) -> int:
        return len({p.sheet for p in self.placed})

    def part_area(self) -> float:
        return sum(p.part.area() for p in self.placed)

    def utilization(self) -> float:
        """Of the sheets used, the share the parts cover."""
        return self.part_area() / (max(self.sheets_used(), 1) * self.sheet_width * self.size[0])


##### Geometry


def _apply(t, points):
    p = np.asarray(points, dtype=float)
    return p @ t[:2, :2].T + t[:2, 2]


def _rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _mask(polygon, holes, origin, shape, cell=CELL):
    """
    The raster cells [shape] from `origin` [mm] that a part touches: every cell whose center lies inside it, and
    every cell that a point of its boundary lies in (sampled at a fifth of a cell), so that every point of the
    part lies in a marked cell. Holes are left out of the part.
    """
    ny, nx = shape
    xs = origin[0] + (np.arange(nx) + 0.5) * cell
    ys = origin[1] + (np.arange(ny) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    inside = MplPath(polygon).contains_points(pts)
    for h in holes:
        inside &= ~MplPath(h).contains_points(pts)
    m = inside.reshape(shape)
    for ring in [polygon] + list(holes):
        ring = np.vstack([ring, ring[:1]])
        for a, b in zip(ring[:-1], ring[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / (cell / 5))) + 1)
            s = a + np.linspace(0, 1, n)[:, None] * (b - a)
            i = np.clip(((s[:, 1] - origin[1]) / cell).astype(int), 0, ny - 1)
            j = np.clip(((s[:, 0] - origin[0]) / cell).astype(int), 0, nx - 1)
            m[i, j] = True
    return m


def _disk(radius_cells):
    r = int(radius_cells)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx**2 + yy**2 <= radius_cells**2


def _segments_distance(a, b):
    """The least distance [mm] between two closed polygons that do not overlap (vertex to segment, both ways)."""
    def one_way(p, q):
        q2 = np.roll(q, -1, axis=0)
        d = q2 - q
        t = np.clip(np.einsum("ijk,jk->ij", p[:, None, :] - q[None], d) / np.maximum((d**2).sum(1), 1e-12), 0, 1)
        nearest = q[None] + t[..., None] * d[None]
        return np.sqrt(((p[:, None, :] - nearest) ** 2).sum(-1)).min()

    return min(one_way(a, b), one_way(b, a))


##### Codes, labels and grain arrows


def code(name: str) -> str:
    """The short code of a copy's name: each word by `WORDS` (else its first letter, capital), its numbers as they
    are (a dash between two numbers), "_L" (the left half's mirror twin) as L: rib_03_nose_L is R03NL."""
    out = ""
    for w in name.split("_"):
        if w.isdigit():
            out += ("-" if out[-1:].isdigit() else "") + w
        else:
            out += WORDS.get(w.lower(), w[:1].upper())
    return out


def _layout(pl, beside=True):
    """The label and the grain arrow of `pl` (anything with name, code, outline, holes, marks, grain in one frame):
    dict(lines (polylines [mm]), label "on the part" or "beside", box (x, y, w, h) of a label beside, arrow bool).
    The label goes on the part if it fits, with the longest arrow that leaves it room (else the longest arrow
    beside it); else beside the part (below it, along the mat, or right of a part as wide as its sheet, across), the
    longest arrow on the part alone. With `beside` False, a label that does not fit is left out."""
    text = pl.code or pl.name

    def label(avoid):
        for h in TEXT_HEIGHTS:  # Along the mat, else across it
            w, hh = _text_width(text, h)
            at = _fit_box(pl, w, hh, avoid)
            if at is not None:
                return [np.vstack([p, p[:1]]) for p in _text_outlines(text, h, at)], (at[0], at[1], w, hh)
            at = _fit_box(pl, hh, w, avoid)
            if at is not None:  # Turned 90 deg: reads upward, its baseline on the box's right side
                return [np.vstack([p, p[:1]]) for p in _text_outlines(text, h, at + [hh, 0], np.pi / 2)], (at[0], at[1], hh, w)
        return None

    def arrow(avoid=()):
        if pl.grain is None:
            return None, None
        g = np.asarray(pl.grain) / np.linalg.norm(pl.grain)
        horizontal = abs(g[0]) >= abs(g[1])
        for length in np.linspace(ARROW[0], ARROW[1], 8):
            size = (length, ARROW_WIDTH) if horizontal else (ARROW_WIDTH, length)
            at = _fit_box(pl, *size, avoid=avoid, clearance=0.3)
            if at is None:
                continue
            c = at + np.array(size) / 2
            a, b = c - g * length / 2, c + g * length / 2
            n = np.array([-g[1], g[0]])
            yield [np.array([a, b]), np.array([b - g * 1.2 + n * ARROW_WIDTH / 2, b, b - g * 1.2 - n * ARROW_WIDTH / 2])], (at[0], at[1], *size)

    for lines, box in (arrow() if pl.grain is not None else []):  # The longest arrow that leaves the label room
        text_on = label([box])
        if text_on is not None:
            return dict(lines=lines + text_on[0], label="on the part", box=None, arrow=True)
    text_on = label([])
    if text_on is not None:
        lines, _ = next(arrow([text_on[1]]), (None, None)) if pl.grain is not None else (None, None)
        return dict(lines=text_on[0] + (lines or []), label="on the part", box=None, arrow=lines is not None)
    lines, _ = next(arrow(), (None, None)) if pl.grain is not None else (None, None)
    out = dict(lines=lines or [], label="none", box=None, arrow=lines is not None)
    if not beside:
        return out
    # Beside the part: below it along the mat, or right of it across (a part as wide as its sheet)
    ring = np.asarray(pl.outline)
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    h = TEXT_HEIGHTS[-1]
    w, hh = _text_width(text, h)
    if getattr(pl, "across_room", np.inf) >= hi[1] - lo[1] + LABEL_GAP + hh:
        x = (lo[0] + hi[0]) / 2 - w / 2
        box = (x, lo[1] - LABEL_GAP - hh, w, hh)
        glyphs = _text_outlines(text, h, (box[0], box[1]))
        tip = np.array([box[0] + w / 2, box[1] + hh])
    else:
        box = (hi[0] + LABEL_GAP, (lo[1] + hi[1]) / 2 - w / 2, hh, w)
        glyphs = _text_outlines(text, h, (box[0] + hh, box[1]), np.pi / 2)
        tip = np.array([box[0], box[1] + w / 2])
    # The leader: from the box's edge to the part's nearest point
    seg = np.vstack([ring, ring[:1]])
    d = seg[1:] - seg[:-1]
    t = np.clip(np.einsum("ij,ij->i", tip - seg[:-1], d) / np.maximum((d**2).sum(1), 1e-12), 0, 1)
    near = seg[:-1] + t[:, None] * d
    target = near[np.argmin(np.hypot(*(near - tip).T))]
    out["lines"] = out["lines"] + [np.vstack([p, p[:1]]) for p in glyphs] + [np.array([tip, target])]
    out.update(label="beside", box=box)
    return out


@dataclass
class _Draft:
    """A copy turned onto its sheet but not yet placed: what `_layout` reads."""

    name: str
    code: str
    outline: np.ndarray
    holes: list
    marks: list
    grain: tuple | None
    across_room: float = np.inf


def _move(notes, t):
    """`notes` (`_layout`'s) moved by the 3 x 3 transform t."""
    box = notes["box"]
    if box is not None:
        a = _apply(t, [box[:2]])[0]
        box = (a[0], a[1], box[2], box[3])
    return dict(notes, lines=[_apply(t, p) for p in notes["lines"]], box=box)


##### Nesting


def _copies(parts):
    """Each copy to cut: (name, part, outline, holes, marks, grain, mirrored, transform from the part's (u, v))."""
    out = []
    for part in parts:
        for q in range(part.quantity):
            suffix = "" if q == 0 else f"_{q + 1}"
            for mirrored in ((False, True) if part.mirrored_twin else (False,)):
                t = np.diag([-1.0, 1.0, 1.0]) if mirrored else np.eye(3)
                out.append((part.name + suffix + ("_L" if mirrored else ""), part, mirrored, t))
    return out


def _oriented(part, t):
    """Turns that put the grain along +u, and its 180 deg flip (any two turns if isotropic): transforms."""
    g = part.grain
    if g is None:
        return [t, _rot(np.pi / 2) @ t]
    gx, gy = (t[:2, :2] @ np.asarray(g, dtype=float))
    a = -np.arctan2(gy, gx)
    return [_rot(a) @ t, _rot(a + np.pi) @ t]


def nest(parts, mat=hw.cutting_mat, sheet_width=hw.balsa_sheet_width, materials=CRICUT_MATERIALS) -> list:
    """
    The FlatParts of `materials` nested on mats (`mat` [m], (across, along), as `hw.cutting_mat`) of sheets
    `sheet_width` [m] wide: a list of `Mat`, by material and thickness, each holding its placed copies.
    Raises ValueError for a part that fits no sheet.
    """
    length, across = mat[1] * MM, mat[0] * MM
    width = sheet_width * MM
    n_sheets = int(np.floor(across / width + 1e-9))
    groups = {}
    for p in parts:
        if isinstance(p, FlatPart) and p.material in materials:
            groups.setdefault((p.material, round(p.thickness, 4)), []).append(p)
    mats = []
    for (material, thickness), group in sorted(groups.items()):
        mats += _nest_group(material, thickness, group, length, width, n_sheets)
    return mats


def _nest_group(material, thickness, parts, length, width, n_sheets):
    items = []
    copies = _copies(parts)
    codes = [code(name) for name, *_ in copies]
    for (name, part, mirrored, t), c in zip(copies, codes):
        options = []
        if codes.count(c) > 1:
            c = name
        for o in _oriented(part, t):
            ring = _apply(o, part.outline)
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            grain = None if part.grain is None else tuple(o[:2, :2] @ np.asarray(part.grain, dtype=float))
            notes = _layout(_Draft(name, c, ring, [_apply(o, h) for h in part.holes], [_apply(o, mk) for mk in part.marks],
                                   grain, width - 2 * EDGE))
            if notes["box"] is not None:  # The label's box beside the part is nested with it
                bx, by, bw, bh = notes["box"]
                lo, hi = np.minimum(lo, [bx, by]), np.maximum(hi, [bx + bw, by + bh])
            options.append((o, lo, hi, notes))
        size = options[0][2] - options[0][1]
        if size[0] > length - 2 * EDGE + 1e-6:
            raise ValueError(f"{name} is {size[0]:.1f} mm along its grain: longer than a {length:.0f} mm sheet")
        if size[1] > width + 1e-6:
            raise ValueError(f"{name} is {size[1]:.1f} mm across its grain: wider than a {width:.1f} mm sheet")
        items.append(dict(name=name, code=c, part=part, mirrored=mirrored, options=options, size=size,
                          whole=size[1] > width - 2 * EDGE + 1e-6))
    items.sort(key=lambda it: (not it["whole"], -it["size"][1], -it["size"][0]))
    ny, nx = int(np.floor(width / CELL)), int(np.floor(length / CELL))
    pad = int(np.ceil(GAP / CELL) + 1)  # Raster cells of clearance: exact gaps of at least GAP (see `_mask`)
    disk = _disk(pad)
    e = int(np.ceil(EDGE / CELL))  # Cells whose center is within EDGE + CELL / 2 of an edge are out of bounds
    sheets = []  # Each: dict(blocked: cells a new part may not touch, whole, placed)

    def new_sheet(whole):
        blocked = np.zeros((ny, nx), dtype=bool)
        blocked[:, :e] = blocked[:, -e:] = True
        if not whole:  # A whole-sheet part's long edges are the sheet's
            blocked[:e, :] = blocked[-e:, :] = True
        sheets.append(dict(blocked=blocked, whole=whole, placed=[]))

    def position(sheet, it, o, lo, hi, notes):
        """The bottom-left free cell (i across, j along) for the part turned by `o` (with its label's box beside it,
        if any), and its mask; None if none."""
        h_c, w_c = int(np.ceil((hi[1] - lo[1]) / CELL)) + 1, int(np.ceil((hi[0] - lo[0]) / CELL)) + 1
        if it["whole"]:
            h_c = min(h_c, ny)
        if h_c > ny or w_c > nx:
            return None
        m = _mask(_apply(o, it["part"].outline), [_apply(o, h) for h in it["part"].holes], lo, (h_c, w_c))
        if notes["box"] is not None:
            bx, by, bw, bh = notes["box"]
            m |= _mask(np.array([(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)]), [], lo, (h_c, w_c))
        hits = fftconvolve(sheet["blocked"].astype(float), m[::-1, ::-1].astype(float), mode="valid")
        free = np.argwhere(hits < 0.5)
        if it["whole"]:  # Centered across the sheet
            free = free[free[:, 0] == min(max(int(round((width - (hi[1] - lo[1])) / 2 / CELL)), 0), ny - h_c)]
        if not len(free):
            return None
        k = np.lexsort((free[:, 0], free[:, 1]))[0]
        return int(free[k][0]), int(free[k][1]), m

    for it in items:
        best = None
        for s_index, sheet in enumerate(sheets):
            if sheet["whole"] != it["whole"]:
                continue
            for o, lo, hi, notes in it["options"]:
                found = position(sheet, it, o, lo, hi, notes)
                if found is not None and (best is None or (found[1], found[0]) < (best[5][1], best[5][0])):
                    best = (s_index, o, lo, hi, notes, found)
            if best is not None:
                break
        if best is None:
            new_sheet(it["whole"])
            o, lo, hi, notes = it["options"][0]
            found = position(sheets[-1], it, o, lo, hi, notes)
            if found is None:
                raise ValueError(f"{it['name']} does not fit an empty sheet")
            best = (len(sheets) - 1, o, lo, hi, notes, found)
        s_index, o, lo, hi, notes, (i, j, m) = best
        sheet = sheets[s_index]
        grown = ndimage.binary_dilation(np.pad(m, pad), structure=disk)
        r0, c0 = i - pad, j - pad
        rr0, cc0 = max(r0, 0), max(c0, 0)
        rr1, cc1 = min(r0 + grown.shape[0], ny), min(c0 + grown.shape[1], nx)
        sheet["blocked"][rr0:rr1, cc0:cc1] |= grown[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0]
        t = np.eye(3)
        t[:2, 2] = [j * CELL - lo[0], i * CELL - lo[1]]
        sheet["placed"].append((it, t @ o, t, notes))

    mats = []
    for k, sheet in enumerate(sheets):
        mi, si = divmod(k, n_sheets)
        if si == 0:
            mats.append(Mat(material, thickness, mi, (length, n_sheets * width), width, n_sheets))
        for it, t, shift, notes in sheet["placed"]:
            tt = np.eye(3)
            tt[1, 2] = si * width
            notes = _move(notes, tt @ shift)
            tt = tt @ t
            part = it["part"]
            grain = None if part.grain is None else tuple(tt[:2, :2] @ np.asarray(part.grain, dtype=float))
            ring = _apply(tt, part.outline)
            holes = [_apply(tt, h) for h in part.holes]
            if np.linalg.det(tt[:2, :2]) < 0:  # A mirror image: keep the outline counterclockwise, holes clockwise
                ring, holes = ring[::-1], [h[::-1] for h in holes]
            mats[-1].placed.append(Placed(it["name"], part, si, ring, holes, [_apply(tt, mk) for mk in part.marks],
                                          grain, it["mirrored"], tt, it["code"], notes))
    return mats


##### Patterns of the hand-cut parts


def pattern_sheets(parts, materials_excluded=CRICUT_MATERIALS) -> list:
    """The flat parts not cut on the Cricut, full size: one sheet (a `Mat`) per material and thickness, the parts
    stacked across it `PATTERN_GAP` apart, each turned so its grain or fibres run along the sheet."""
    groups = {}
    for p in parts:
        if isinstance(p, FlatPart) and p.material not in materials_excluded:
            groups.setdefault((p.material, round(p.thickness, 4)), []).append(p)
    out = []
    for (material, thickness), group in sorted(groups.items()):
        placed, v = [], PATTERN_GAP
        for name, part, mirrored, t in _copies(group):
            o = _oriented(part, t)[0]
            ring = _apply(o, part.outline)
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            s = np.eye(3)
            s[:2, 2] = [PATTERN_GAP - lo[0], v - lo[1]]
            tt = s @ o
            placed.append((name, part, mirrored, tt))
            v += hi[1] - lo[1] + PATTERN_GAP
        length = max(_apply(tt, part.outline)[:, 0].max() for _, part, _, tt in placed) + PATTERN_GAP
        mat = Mat(material, thickness, 0, (length, v), v, 1)
        for name, part, mirrored, tt in placed:
            ring = _apply(tt, part.outline)
            holes = [_apply(tt, h) for h in part.holes]
            if np.linalg.det(tt[:2, :2]) < 0:
                ring, holes = ring[::-1], [h[::-1] for h in holes]
            grain = None if part.grain is None else tuple(tt[:2, :2] @ np.asarray(part.grain, dtype=float))
            mat.placed.append(Placed(name, part, 0, ring, holes, [_apply(tt, mk) for mk in part.marks], grain, mirrored, tt,
                                     code(name)))
        out.append(mat)
    return out


##### Labels and grain arrows, as outlines


def _text_outlines(text, height, at, angle=0.0):
    """Closed polylines [mm] of `text`, `height` tall (its capitals), its lower left at `at`, turned by `angle`."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    path = TextPath((0, 0), text, size=height / 0.73, prop=FontProperties(family="DejaVu Sans"))
    polys = path.to_polygons(closed_only=True)
    r = _rot(angle)
    return [_apply(r, p) + np.asarray(at) for p in polys if len(p) > 2]


def _text_width(text, height):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    ext = TextPath((0, 0), text, size=height / 0.73, prop=FontProperties(family="DejaVu Sans")).get_extents()
    return ext.width, ext.y1 - min(ext.y0, 0)


def _fit_box(placed, width, height, avoid=(), clearance=0.5):
    """The lower-left corner [mm] nearest the part's centroid of an axis-aligned box `width` x `height` that lies
    inside the part, `clearance` clear of its edges and marks and of the boxes `avoid`; None if none fits."""
    ring = placed.outline
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    cell = 0.25
    shape = (int(np.ceil((hi[1] - lo[1]) / cell)) + 1, int(np.ceil((hi[0] - lo[0]) / cell)) + 1)
    xs = lo[0] + (np.arange(shape[1]) + 0.5) * cell
    ys = lo[1] + (np.arange(shape[0]) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    inside = MplPath(ring).contains_points(pts)
    for h in placed.holes:
        inside &= ~MplPath(h).contains_points(pts)
    inside = inside.reshape(shape)
    edge = ~inside
    for mk in placed.marks:  # Keep text off the score lines
        mk = np.asarray(mk)
        for a, b in zip(mk[:-1], mk[1:]):
            n = max(2, int(np.linalg.norm(b - a) / (cell / 2)) + 1)
            s = a + np.linspace(0, 1, n)[:, None] * (b - a)
            i = np.clip(((s[:, 1] - lo[1]) / cell).astype(int), 0, shape[0] - 1)
            j = np.clip(((s[:, 0] - lo[0]) / cell).astype(int), 0, shape[1] - 1)
            edge[i, j] = True
    for (bx, by, bw, bh) in avoid:
        i0, i1 = int((by - lo[1]) / cell), int(np.ceil((by + bh - lo[1]) / cell))
        j0, j1 = int((bx - lo[0]) / cell), int(np.ceil((bx + bw - lo[0]) / cell))
        edge[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)] = True
    clear = int(np.ceil(clearance / cell))
    blocked = ndimage.binary_dilation(edge, structure=np.ones((2 * clear + 1, 2 * clear + 1)))
    bh, bw = int(np.ceil(height / cell)), int(np.ceil(width / cell))
    if bh > shape[0] or bw > shape[1]:
        return None
    hits = fftconvolve(blocked.astype(float), np.ones((bh, bw)), mode="valid")
    free = np.argwhere(hits < 0.5)
    if not len(free):
        return None
    centroid = ring.mean(axis=0)
    corners = np.column_stack([lo[0] + free[:, 1] * cell, lo[1] + free[:, 0] * cell])
    k = np.argmin(np.hypot(*(corners + [width / 2, height / 2] - centroid).T))
    return corners[k]


def annotations(placed: Placed):
    """
    The grain arrow (along the grain, `ARROW` long at most) and the label (the copy's `code`, the largest of
    `TEXT_HEIGHTS` that fits on the part beside the arrow, along the mat or else across it, or beside the part with a
    leader) as polylines [mm] in the mat's frame, as `nest` laid them out (`_layout`); returns (polylines, whether
    the label is drawn, whether the arrow is).
    """
    notes = placed.notes if placed.notes is not None else _layout(placed)
    return notes["lines"], notes["label"] != "none", notes["arrow"]


def key(mats) -> list:
    """Lines of the codes' key: each abbreviation used on `mats` (a Mat or a list) and the word it stands for."""
    mats = [mats] if isinstance(mats, Mat) else mats
    words = {w for m in mats for pl in m.placed if pl.code != pl.name for w in pl.name.split("_") if not w.isdigit()}
    rows = sorted({(WORDS.get(w.lower(), w[:1].upper()), "left half's mirror twin" if w == "L" else w) for w in words})
    return ["codes: " + ", ".join(f"{c} {w}" for c, w in rows) + "; numbers as in the part's name (R03N: rib_03_nose)"]


##### Writers


def write_svg(mat: Mat, path) -> Path:
    """The mat as SVG, millimeters, its long side along x: cut red, score blue, text (labels, grain arrows) black."""
    path = Path(path)
    L, W = mat.size

    def d(points, closed):
        p = np.asarray(points)
        s = " ".join(f"{x:.3f},{W - y:.3f}" for x, y in p)
        return f'<path d="M {s}{" Z" if closed else ""}"/>'

    cut, score, text = [], [], []
    for pl in mat.placed:
        cut.append(d(pl.outline, True))
        cut += [d(h, True) for h in pl.holes]
        score += [d(m, False) for m in pl.marks]
        text += [d(t, False) for t in annotations(pl)[0]]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{L:.3f}mm" height="{W:.3f}mm" viewBox="0 0 {L:.3f} {W:.3f}">',
           f"<title>{mat.name}: {mat.material} {mat.thickness:.2f} mm, {len(mat.placed)} parts, mm</title>",
           "<desc>" + _xml("\n".join(key(mat) + [f"{pl.code} = {pl.name}" for pl in mat.placed])) + "</desc>",
           '<g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">', *cut, "</g>",
           '<g id="score" fill="none" stroke="#0000ff" stroke-width="0.1">', *score, "</g>",
           '<g id="text" fill="none" stroke="#000000" stroke-width="0.1">', *text, "</g>", "</svg>"]
    path.write_text("\n".join(svg))
    return path


def _xml(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_dxf(mat: Mat, path) -> Path:
    """The mat as DXF (R2010), millimeters: layers CUT, SCORE and TEXT."""
    import ezdxf

    path = Path(path)
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # mm
    doc.header["$MEASUREMENT"] = 1
    for name, color in (("CUT", 1), ("SCORE", 5), ("TEXT", 7)):
        doc.layers.add(name, color=color)
    msp = doc.modelspace()
    for pl in mat.placed:
        msp.add_lwpolyline(pl.outline.tolist(), close=True, dxfattribs=dict(layer="CUT"))
        for h in pl.holes:
            msp.add_lwpolyline(np.asarray(h).tolist(), close=True, dxfattribs=dict(layer="CUT"))
        for m in pl.marks:
            msp.add_lwpolyline(np.asarray(m).tolist(), dxfattribs=dict(layer="SCORE"))
        for t in annotations(pl)[0]:
            msp.add_lwpolyline(np.asarray(t).tolist(), dxfattribs=dict(layer="TEXT"))
    doc.saveas(path)
    return path


def render_png(mat: Mat, path, dpi=150) -> Path:
    """A picture of the mat: its sheets, the parts (cut red, score blue, text black)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, W = mat.size
    rows = key(mat) + ["parts: see " + f"{mat.name}.txt (code, name, sheet, place)"]
    fig, ax = plt.subplots(figsize=(L / 25.4 * 0.6, W / 25.4 * 0.6 + 0.25 * len(rows)))
    for s in range(mat.n_sheets):
        ax.add_patch(plt.Rectangle((0, s * mat.sheet_width), L, mat.sheet_width, fc="#f3e3c3" if s < mat.sheets_used() else "w",
                                   ec="0.5", lw=0.5))
    for pl in mat.placed:
        ring = np.vstack([pl.outline, pl.outline[:1]])
        ax.plot(ring[:, 0], ring[:, 1], "r", lw=0.4)
        for h in pl.holes:
            h = np.vstack([h, h[:1]])
            ax.plot(h[:, 0], h[:, 1], "r", lw=0.4)
        for m in pl.marks:
            ax.plot(np.asarray(m)[:, 0], np.asarray(m)[:, 1], "b", lw=0.3)
        for t in annotations(pl)[0]:
            ax.plot(t[:, 0], t[:, 1], "k", lw=0.2)
    ax.set_xlim(0, L)
    ax.set_ylim(0, W)
    ax.set_aspect("equal")
    ax.set_title(f"{mat.name}: {len(mat.placed)} parts, {mat.utilization():.0%} of {mat.sheets_used()} sheets used [mm]", fontsize=8)
    fig.tight_layout(rect=(0, 0.25 * len(rows) / fig.get_size_inches()[1], 1, 1))
    fig.text(0.01, 0.01, "\n".join(rows), fontsize=7, va="bottom", wrap=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return Path(path)


def legend(mat: Mat) -> str:
    """The codes' key, then every copy on the mat: its code, name, sheet, its place [mm] and where its label and grain
    arrow are (on the part, beside it with a leader; an arrow left off a part too small for it)."""
    lines = [f"{mat.name}: {mat.material} {mat.thickness:.3f} mm, mat {mat.size[0]:.1f} x {mat.size[1]:.1f} mm, sheets "
             f"{mat.sheet_width:.1f} mm wide from y = 0; grain along x on every part (arrow 'no': too small to carry one)",
             *key(mat),
             "code  part  sheet  x_min  y_min  x_max  y_max [mm]  label  arrow"]
    for pl in mat.placed:
        lo, hi = pl.outline.min(axis=0), pl.outline.max(axis=0)
        notes = pl.notes if pl.notes is not None else _layout(pl)
        arrow = "yes" if notes["arrow"] else ("none" if pl.grain is None else "no")
        lines.append(f"{pl.code or pl.name}  {pl.name}  {pl.sheet + 1}  {lo[0]:.1f}  {lo[1]:.1f}  {hi[0]:.1f}  {hi[1]:.1f}  "
                     f"{notes['label'].replace(' ', '_')}  {arrow}")
    return "\n".join(lines)


##### Summary


def summary(mats, params=None) -> str:
    """
    Mats per material and thickness, with sheets used, parts and utilization, and the pieces by group; with `params`,
    for comparison, the hours model's estimate
    (`constructions.build`'s fractional 'cricut_mats', at its judged 70% nesting) and its shelf packing
    (`constructions.cricut_mats_packed`) of the same wing.
    """
    lines = ["material  thickness [mm]  mats  sheets  parts  utilization (of the sheets used)"]
    groups = {}
    for m in mats:
        groups.setdefault((m.material, m.thickness), []).append(m)
    for (material, t), ms in sorted(groups.items()):
        parts = sum(len(m.placed) for m in ms)
        sheets = sum(m.sheets_used() for m in ms)
        area = sum(m.part_area() for m in ms)
        util = area / (sheets * ms[0].sheet_width * ms[0].size[0])
        lines.append(f"{material:8s}  {t:14.3f}  {len(ms):4d}  {sheets:6d}  {parts:5d}  {util:.0%}")
    lines.append(f"nested here: {len(mats)} mats")
    for (material, t), ms in sorted(groups.items()):
        count = {}
        for m in ms:
            for pl in m.placed:
                count[pl.part.group] = count.get(pl.part.group, 0) + 1
        lines.append(f"  {t:.3f} mm, pieces by group (both halves): " + ", ".join(f"{g} {n}" for g, n in sorted(count.items())))
    if params is not None:
        from feather import constructions as con
        from feather import geometry as geo

        eta = geo.wing_stations(params)
        args = (eta, np.asarray(geo.wing_chords(params), dtype=float), params["span"] / 2, geo.wing_airfoil_at(params, eta),
                con.settings_of(params), con.variables_of(params), params["spar_x_over_c"])
        built = con.build(*args)
        packed = con.cricut_mats_packed(*args)
        lines.append(f"the hours model's estimates (feather.constructions), for comparison: {packed['total']} mats by its "
                     f"shelf packing (cricut_mats_packed), {float(built['cricut_mats']):.2f} by area (build's smooth "
                     "cricut_mats, 70% nesting judged)")
        lines += [f"  {k * MM:.3f} mm: {v[0]} pieces, {v[1]} sheets, {v[2]} mats" for k, v in packed.items() if k != "total"]
        lines += ["  Its pieces differ from the CAD's: it packs each part's bounding box in shelves (the CAD nests the",
                  "  outlines), counts a rib as one piece (the CAD cuts A and A' ribs into a nose and a tail at the web),",
                  "  floor(half span / spacing) + 1 ribs a half (the CAD: rib_stations, the tip a rib), ceil(s / a) - 1",
                  "  riblets a bay (the CAD: round(s / a) - 1), and one web piece per sheet width of span (the CAD: one",
                  "  per sheet width along the spar line)."]
    return "\n".join(lines)


def check(mats) -> list:
    """Problems with the nesting (empty if none): parts that overlap, come within `GAP` of each other, a label beside
    its part that lies on another, or parts that come within
    `EDGE` of their sheet's edges (a whole-sheet part's long edges excepted) or leave it."""
    problems = []
    for m in mats:
        for s in range(m.n_sheets):
            on = [p for p in m.placed if p.sheet == s]
            y0 = s * m.sheet_width
            for p in on:
                lo, hi = p.outline.min(axis=0), p.outline.max(axis=0)
                whole = hi[1] - lo[1] > m.sheet_width - 2 * EDGE + 1e-6
                if lo[0] < EDGE - 1e-6 or hi[0] > m.size[0] - EDGE + 1e-6:
                    problems.append(f"{m.name} {p.name}: within {EDGE} mm of the sheet's end")
                if not whole and (lo[1] < y0 + EDGE - 1e-6 or hi[1] > y0 + m.sheet_width - EDGE + 1e-6):
                    problems.append(f"{m.name} {p.name}: within {EDGE} mm of the sheet's side")
                if whole and (lo[1] < y0 - 1e-6 or hi[1] > y0 + m.sheet_width + 1e-6):
                    problems.append(f"{m.name} {p.name}: off its sheet")
            for p in on:  # A label beside its part lies clear of every other part
                box = None if p.notes is None else p.notes["box"]
                if box is None:
                    continue
                bx, by, bw, bh = box
                rect = np.array([(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)])
                for q in on:
                    if q is not p and (MplPath(rect).contains_points(q.outline).any()
                                       or MplPath(q.outline).contains_points(rect).any()):
                        problems.append(f"{m.name}: {p.name}'s label is on {q.name}")
            for a in range(len(on)):
                for b in range(a + 1, len(on)):
                    pa, pb = on[a], on[b]
                    la, ha = pa.outline.min(axis=0), pa.outline.max(axis=0)
                    lb, hb = pb.outline.min(axis=0), pb.outline.max(axis=0)
                    if np.any(la > hb + GAP) or np.any(lb > ha + GAP):
                        continue
                    inside = MplPath(pa.outline).contains_points(pb.outline).any() or MplPath(pb.outline).contains_points(pa.outline).any()
                    if inside or _segments_distance(pa.outline, pb.outline) < GAP - 1e-6:
                        problems.append(f"{m.name}: {pa.name} and {pb.name} closer than {GAP} mm")
    return problems


def main(argv=None):
    """`python -m feather.cad.nesting design.json [out_dir]`: the design's balsa mats as SVG, DXF and PNG, and its
    summary (the ribs synthesized by `feather.cad.jig` until `feather.cad.builtup` lands)."""
    import sys

    from feather import design as d
    from feather.cad import jig

    argv = sys.argv[1:] if argv is None else argv
    params = d.load_params(argv[0])
    out = Path(argv[1] if len(argv) > 1 else "build/cad/cut")
    out.mkdir(parents=True, exist_ok=True)
    b = jig._builtup()
    parts = b.parts(params) if b is not None else jig.synthesized_flat_parts(params)
    mats = nest(parts)
    for m in mats:
        write_svg(m, out / f"{m.name}.svg")
        write_dxf(m, out / f"{m.name}.dxf")
        render_png(m, out / f"{m.name}.png")
        (out / f"{m.name}.txt").write_text(legend(m) + "\n")
    for m in pattern_sheets(parts):
        write_svg(m, out / f"pattern_{m.name}.svg")
        write_dxf(m, out / f"pattern_{m.name}.dxf")
    text = summary(mats, params)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    for p in check(mats):
        print("PROBLEM:", p)


if __name__ == "__main__":
    main()
