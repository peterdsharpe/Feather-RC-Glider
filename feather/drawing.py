"""
A drawing sheet of Feather, generated from its design parameters: top, front and side views with
dimensions, callouts, an airfoil detail, and tables of its performance and mass breakdown.

It replaces the 2023 SolidWorks drawing (docs/history/feather-2023.png). Every number on the sheet comes from the
geometry (`feather.geometry`), the mass model (`feather.mass`), the hardware list (`feather.hardware`)
and the analysis (`feather.design.analyze`).

The sheet is letter size (8.5 x 11 in), portrait. Everything is drawn on one Matplotlib axes whose
units are inches on the sheet; each view maps the airplane's geometry axes (x aft, y right, z up,
meters, origin at the wing root leading edge) onto the sheet at one drafting scale:
    top view    sheet right = x, sheet up = y
    front view  sheet right = z, sheet up = y  (beside the top view, sharing its y)
    side view   sheet right = x, sheet up = z  (below the top view, sharing its x)

Run:
    uv run --no-sync python -m feather.drawing [path/to/design.json]
which writes build/drawing/<design name>.png and .pdf.
"""

import sys
from pathlib import Path


import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import aerosandbox.tools.pretty_plots as p  # noqa: F401 (sets the repository's plot style)
import aerosandbox.tools.units as u

from feather import blades
from feather import constructions
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import propulsion
from feather import transition

PAGE = (8.5, 11.0)  # Letter, portrait [in]
MARGIN = 0.45  # [in]
DPI = 200
FONT_SIZE = 7.0  # [pt]
LINE = FONT_SIZE * 1.3 / 72  # Height of one line of text [in]
CHAR = FONT_SIZE * 0.6 / 72  # Width of a character of a monospaced font [in]
INK = "k"
DIM = "0.35"  # Dimension and extension lines: gray, context
THIN = 0.4  # [pt]
OUTLINE = 0.8  # [pt]
SCALES = [2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20]  # Drafting scales 1:n to choose from
# The wing constructions of 2026-12-27 (feather.constructions), whose caps and web run to the tip
WING_2026 = {"A": "built up, bottom open", "A'": "built up, bottom covered", "H": "foam nose, built-up aft",
             "B'": "molded, carbon tissue", "B": "molded, glass"}
WING_NAMES = {"A": "built-up wing, open bottom", "A'": "built-up wing, covered bottom", "H": "foam-nosed wing, open bottom",
              "B'": "molded wing, carbon tissue", "B": "molded wing, glass"}


def plain_name(params: dict) -> str:
    """What to call a design on its drawings, e.g. "Feather: built-up wing, open bottom"."""
    kind = params["wing_construction"]
    return f"Feather: {WING_NAMES[kind]}" if kind in WING_NAMES else "Feather Motor-Glider"


def _monospace_font() -> str:
    """The first monospaced font installed, out of those like the 2023 sheet's (JetBrains Mono)."""
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in ["JetBrains Mono", "JetBrainsMono NFM", "DejaVu Sans Mono"]:
        if name in installed:
            return name
    return "monospace"


class View:
    """Maps geometry-axes points [m] to sheet points [in]: sheet = origin + scale * (p[i], p[j])."""

    def __init__(self, origin, axes, scale):
        self.origin = np.array(origin, dtype=float)
        self.axes = axes  # Indices of the geometry axes along sheet-right and sheet-up
        self.scale = scale  # [in/m]

    def __call__(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        return self.origin + self.scale * np.stack([xyz[..., self.axes[0]], xyz[..., self.axes[1]]], axis=-1)


class Sheet:
    """The axes of one sheet, in inches, with the drafting primitives the views need."""

    def __init__(self, page=PAGE):
        self.page = page
        self.fig = plt.figure(figsize=page, dpi=DPI)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, page[0])
        self.ax.set_ylim(0, page[1])
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.font = _monospace_font()

    def text(self, xy, s, size=FONT_SIZE, **kwargs):
        """Text at sheet point `xy` [in]; several lines are set one `LINE` apart, from the top down."""
        kwargs = dict(dict(ha="left", va="baseline", color=INK, family=self.font), **kwargs)
        lines = s.split("\n")
        if len(lines) > 1 and kwargs.get("rotation", 0) == 0:
            return [self.text((xy[0], xy[1] - i * LINE), line, size, **kwargs) for i, line in enumerate(lines)]
        return self.ax.text(xy[0], xy[1], s, size=size, **kwargs)

    def line(self, pts, color=INK, lw=OUTLINE, **kwargs):
        pts = np.asarray(pts)
        self.ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round", **kwargs)

    def polygon(self, pts, lw=OUTLINE, fill="w", zorder=2):
        self.ax.add_patch(
            mpatches.Polygon(np.asarray(pts), closed=True, fc=fill, ec=INK, lw=lw, zorder=zorder, joinstyle="round")
        )

    def arrowhead(self, tail, tip):
        self.ax.annotate(
            "", xy=tip, xytext=tail,
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.15", color=DIM, lw=THIN,
                            shrinkA=0, shrinkB=0),
        )

    def arrow(self, start, end):
        """A dimension line with arrowheads at both ends; on a short one, the arrows point in from outside."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = np.linalg.norm(end - start)
        if length > 0.2:
            self.ax.annotate(
                "", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.5,head_width=0.15", color=DIM, lw=THIN,
                                shrinkA=0, shrinkB=0),
            )
        else:
            t = (end - start) / length
            self.line([start, end], color=DIM, lw=THIN)
            self.arrowhead(start - 0.12 * t, start)
            self.arrowhead(end + 0.12 * t, end)

    def dimension(self, a, b, offset, label, text_side=1):
        """
        A linear dimension between sheet points a and b [in]: its line `offset` [in] to the left of a->b
        (to the right if negative), extension lines from the points, and `label` along the line, on the
        far side from the points (the near side if `text_side` is -1).
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([-t[1], t[0]])
        a2, b2 = a + offset * n, b + offset * n
        sign = np.sign(offset)
        for q, q2 in [(a, a2), (b, b2)]:
            self.line([q + 0.03 * sign * n, q2 + 0.04 * sign * n], color=DIM, lw=THIN)
        self.arrow(a2, b2)
        angle = np.degrees(np.arctan2(t[1], t[0]))
        if angle > 90.01 or angle < -89.99:
            angle -= 180 * np.sign(angle)
        up = np.array([-np.sin(np.radians(angle)), np.cos(np.radians(angle))])  # The text's "up"
        side = n * sign * text_side  # Where the text goes
        mid = (a2 + b2) / 2 + 0.035 * side
        self.text(mid, label, ha="center", va="bottom" if side @ up > 0 else "top", rotation=angle,
                  rotation_mode="anchor", zorder=9, bbox=dict(fc="w", ec="none", pad=0.3))  # Lines that pass stop at it

    def angle(self, center, radius, from_deg, to_deg, label):
        """An angular dimension: an arc of `radius` [in] about `center`, between two sheet directions."""
        th = np.radians(np.linspace(from_deg, to_deg, 40))
        pts = np.asarray(center) + radius * np.stack([np.cos(th), np.sin(th)], axis=-1)
        self.line(pts, color=DIM, lw=THIN)
        self.arrowhead(pts[2], pts[0])
        self.arrowhead(pts[-3], pts[-1])
        beyond = np.radians(to_deg + np.sign(to_deg - from_deg) * 4)  # Just past the arc's end
        q = np.asarray(center) + radius * np.array([np.cos(beyond), np.sin(beyond)])
        self.text(q, label, ha="left" if np.cos(beyond) > 0 else "right", va="center")

    def leader(self, point, xy_text, label, from_right=False):
        """
        A callout: `label` with its top left corner at `xy_text` [in], and a thin line from the left end of
        its first line (the right end, `from_right`) to a dot at `point`.
        """
        n = label.count("\n") + 1
        self.ax.annotate(
            label, xy=point, xytext=xy_text, family=self.font, size=FONT_SIZE, color=INK, va="top", zorder=7,
            bbox=dict(fc="w", ec="none", pad=0.3, alpha=0.85),  # Legible where a swept wing runs under it
            arrowprops=dict(arrowstyle="-", color=INK, lw=THIN, shrinkA=2, shrinkB=0, relpos=(float(from_right), 1 - 0.5 / n)),
        )
        self.ax.plot(*point, "o", ms=1.6, color=INK, zorder=5)

    def cg_symbol(self, xy, r=0.045):
        """The center-of-gravity symbol: a circle with opposite quarters filled."""
        for i in range(4):
            self.ax.add_patch(mpatches.Wedge(xy, r, 90 * i, 90 * (i + 1), fc=INK if i % 2 else "w", ec=INK,
                                             lw=THIN, zorder=6))

    def np_symbol(self, xy, r=0.035):
        """The neutral point: an open diamond."""
        self.ax.add_patch(mpatches.RegularPolygon(xy, 4, radius=r, fc="w", ec=INK, lw=THIN, zorder=6))


##### Geometry of the outlines, in geometry axes [m]

def _mirror(pts):
    return pts * np.array([1, -1, 1])


def _wing_planform(wing):
    """Leading- and trailing-edge points of the right half of a wing, root to tip, each (n, 3)."""
    le, te = (np.array(wing.mesh_line(x, 0, add_camber=False), dtype=float) for x in (0, 1))
    return le, te


def _wing_sections(wing):
    """The airfoil of each cross-section of the right half, in 3D, as a list of (m, 3) arrays."""
    sections = []
    for xsec, le, xg, zg in zip(wing.xsecs, *geo.xsec_frames(wing)):
        c = xsec.airfoil.coordinates * float(xsec.chord)
        sections.append(le + np.outer(c[:, 0], xg) + np.outer(c[:, 1], zg))
    return sections


def _front_outline(wing):
    """The outline of the right half of a wing seen from the front: polygon in (y, z) as (m, 3) [m]."""
    upper, lower = [], []
    for sec, zg in zip(_wing_sections(wing), geo.xsec_frames(wing)[2]):
        h = sec @ zg
        upper.append(sec[np.argmax(h)])
        lower.append(sec[np.argmin(h)])
    return np.array(upper + lower[::-1])


def vtail_root_section(params: dict):
    """The right V-tail panel's section where it leaves its socket in the tail adapter, in 3D, (m, 3) [m]: the
    panel as built starts there (the model's runs on to the boom's axis, inside the adapter)."""
    s = float(geo.vtail_adapter(params)["tab_tip"])
    c = float(geo.vtail_root_chord(params, s))
    h = geo.vtail_hinge_fraction(params, s / params["vtail_panel_span"])
    xz = np.asarray((geo.vtail_section(params, c) if transition.has_sheet_tail(params) else geo.vtail_airfoil).coordinates, dtype=float) * c
    return np.array([np.asarray(geo.vtail_point(params, s, x - h * c, z), dtype=float) for x, z in xz])


def vtail_adapter_side_outline(params: dict):
    """The tail adapter seen from the side, (m, 3) [m]: the hull of its sleeve and of the right socket (the left
    one hides behind it), a box across the sheet from the boom's axis to the tab's tip."""
    from scipy.spatial import ConvexHull

    a = {k: float(v) for k, v in geo.vtail_adapter(params).items()}
    c = float(geo.vtail_root_chord(params, a["tab_tip"]))
    h, w, half = geo.vtail_hinge_fraction(params, a["tab_tip"] / params["vtail_panel_span"]), a["wall"], a["socket_thickness"] / 2
    z_boom = geo.boom_z(params)
    corners = [
        np.asarray(geo.vtail_point(params, s, x, z), dtype=float)
        for s in (0.0, a["tab_tip"]) for x in (-h * c - w, -hw.ruddervator_gap / 2) for z in (-half, half)
    ]
    corners += [np.array([x, 0, z_boom + z]) for x in (a["x_front"], a["x_back"]) for z in (-a["outer_radius"], a["outer_radius"])]
    pts = np.array(corners)
    hull = ConvexHull(pts[:, [0, 2]])
    return pts[hull.vertices]


def _fuselage_sections(fuselage, n=36):
    """The cross-sections of a fuselage, in 3D, as a list of (n, 3) arrays."""
    th = np.linspace(0, 2 * np.pi, n)
    return [np.stack([np.asarray(c, dtype=float) * np.ones(n) for c in xsec.get_3D_coordinates(th)], axis=-1)
            for xsec in fuselage.xsecs]


def _fuselage_outline(fuselage, k):
    """The outline of a fuselage projected on (x, axis k): polygon of (m, 3) points [m]."""
    secs = _fuselage_sections(fuselage)
    hi = [s[np.argmax(s[:, k])] for s in secs]
    lo = [s[np.argmin(s[:, k])] for s in secs]
    return np.array(hi + lo[::-1])


def _airplane_points(dsn):
    """Every outline point of the airplane, (m, 3) [m], to size the views."""
    pts = []
    for wing in dsn.airplane.wings:
        for sec in _wing_sections(wing):
            pts += [sec, _mirror(sec)]
    pts += _fuselage_sections(dsn.airplane.fuselages[0])
    prop = _propeller(dsn)
    pts.append(prop["center"] + prop["radius"] * np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]))
    return np.concatenate(pts)


def _propeller(dsn):
    """The propeller disk: its center (from the mass model) and radius [m]."""
    m = dsn.mass_props["propeller"]
    diameter = propulsion.diameter_of(blades.of(dsn.params))
    return dict(center=np.array([m.x_cg, 0.0, m.z_cg], dtype=float), radius=diameter / 2)


def _choose_scale(extent_x, extent_y, extent_z, width, height):
    """The largest drafting scale 1:n (in in/m) at which the top and side views fit."""
    for n in SCALES:
        s = 1 / (n * u.inch)
        if extent_x * s <= width and (extent_y + extent_z) * s <= height:
            return n, s
    n = SCALES[-1]
    return n, 1 / (n * u.inch)


##### The sheet

def _fmt(x, digits=0):
    """A length [m] as mm."""
    return f"{x * 1e3:.{digits}f}"


def _table(sheet, xy, title, rows):
    """A table: a bold title, then 'name = value' rows aligned at the '=' (monospaced). Returns its bottom."""
    sheet.text(xy, title, weight="bold")
    w = max(len(k) for k, _ in rows)
    sheet.text((xy[0], xy[1] - LINE), "\n".join(f"{k.rjust(w)} = {v}" for k, v in rows))
    return xy[1] - LINE * (len(rows) + 1)


def mass_rows(dsn) -> list:
    """Rows of the mass breakdown: each part of the mass model [g and oz], and the total."""
    names = dict(
        wing_core="wing core (foam)", wing_spar="wing spar", vtail="V-tail", linkages="linkages",
        motor="motor", motor_bolts="motor bolts", propeller="propeller + band",
        brick="brick (RX, ESC, servos)", battery="battery", pod="pod (mounts, shell)", boom="boom",
        ballast="ballast", glue="glue + adapters", vtail_mount="tail adapter",
    )
    parts = {k: v.mass for k, v in dsn.mass_props.items() if k != "pod_shell"}
    parts["pod"] = parts["pod"] + dsn.mass_props["pod_shell"].mass  # One row, to fit the sheet
    rows = []
    for k, m in parts.items():
        if k == "ballast" and m < 1e-6:
            continue
        rows.append((names.get(k, k.replace("_", " ")), f"{m * 1e3:5.2f} g ({m / u.oz:.2f} oz)"))
    m = dsn.mass_props_TOGW.mass
    rows.append(("total", f"{m * 1e3:5.2f} g ({m / u.oz:.2f} oz)"))
    return rows


def performance_rows(perf: dict, settings: d.Settings = d.Settings()) -> list:
    """Rows of the overall properties, from the outputs of `feather.design.analyze`."""
    spiral = perf["spiral_eigenvalue"]
    spiral_text = (f"{-1 / spiral:.2f} s (stable)" if spiral < 0
                   else f"doubles in {np.log(2) / spiral:.1f} s")
    return [
        ("All-up mass", f"{perf['mass'] * 1e3:.1f} g ({perf['mass'] / u.oz:.2f} oz)"),
        ("Min-sink airspeed", f"{perf['speed']:.2f} m/s"),
        ("Sink rate", f"{perf['sink_rate']:.3f} m/s"),
        ("L/D", f"{perf['LD']:.1f}"),
        ("AoA", f"{perf['alpha']:.2f} deg"),
        ("CL", f"{perf['CL']:.2f}"),
        ("Elevator trim", f"{perf['elevator']:.1f} deg"),
        ("Wing Reynolds number", f"{perf['reynolds'] / 1e3:.0f}k"),
        ("Static margin", f"{perf['static_margin'] * 100:.1f}% MAC"),
        ("Cnb", f"{perf['Cnb']:.4f} /rad"),
        ("Clb", f"{perf['Clb']:.4f} /rad"),
        (f"{settings.turn_bank_angle:.0f} deg turn: sink", f"{perf['turn_sink_rate']:.3f} m/s, "
                                                       f"radius {perf['turn_radius']:.1f} m"),
        ("Phugoid damping", f"{perf['phugoid_damping']:.2f}"),
        ("Dutch roll freq.", f"{perf['dutch_roll_frequency']:.2f} Hz"),
        ("damping", f"{perf['dutch_roll_damping']:.2f}"),
        ("Spiral time const.", spiral_text),
        ("Roll time const.", f"{perf['roll_time_constant']:.3f} s"),
    ]


def _spar_params(params: dict) -> dict:
    """`params` for `geometry.spar_ends`: the caps and web of the constructions of 2026-12-27 run to the tip, whatever
    the old tube's diameters (params["spar_diameters"]) say."""
    if params["wing_construction"] not in WING_2026:
        return params
    return {**params, "spar_diameters": np.ones(len(geo.wing_stations(params))).tolist()}


def make_drawing(params: dict, path, title: str = "Feather Motor-Glider", perf: dict | None = None,
                 subtitle: str = "") -> list:
    """
    Draws the sheet for the design `params` and saves it as `path` with suffixes .png (200 dpi) and .pdf.

    `perf` is the output of `feather.design.analyze(params)`; it is computed (about 20 s) if not given.
    Returns the paths written.
    """
    if perf is None:
        _, perf = d.analyze(params)
    sheet, _ = general_arrangement(params, perf, title, subtitle)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = [path.with_suffix(".png"), path.with_suffix(".pdf")]
    for f in out:
        sheet.fig.savefig(f, dpi=DPI)
    plt.close(sheet.fig)
    return out


def general_arrangement(params: dict, perf: dict, title: str = "Feather Motor-Glider", subtitle: str = "",
                        mass_table: bool = True, parts=()):
    """
    The sheet of `make_drawing`, unsaved: returns (sheet, n) with its scale 1:n. Without `mass_table`, the bottom
    left corner is left free (for the drawing package's title block, which has the masses on a sheet of their own). `parts`: the CAD's, for what
    the printed ones are of.
    """
    dsn = d.make_design(params)
    wing, vtail = dsn.airplane.wings
    fuselage = dsn.airplane.fuselages[0]
    sheet = Sheet()

    ##### Layout: the scale that fits the views in their part of the sheet
    pts = _airplane_points(dsn)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    top_band = (4.55, 9.55)  # Sheet heights of the top view's span [in]
    side_height = 1.0  # Of the side view's geometry, at most [in]
    x_left = 2.55  # Sheet x of the front of the top and side views [in]
    x_right = PAGE[0] - MARGIN - 0.55  # Room for the V-tail's span dimension
    n_scale, s = _choose_scale(
        hi[0] - lo[0], hi[1] - lo[1], 0, x_right - x_left, top_band[1] - top_band[0]
    )
    if (hi[2] - lo[2]) * s > side_height:
        n_scale, s = _choose_scale(hi[0] - lo[0], 0, hi[2] - lo[2], x_right - x_left, side_height)
    X0 = x_left - s * lo[0]
    Y0 = (top_band[0] + top_band[1]) / 2
    top = View((X0, Y0), (0, 1), s)
    side_y0 = 3.15 - s * lo[2]  # The bottom of the side view at y = 3.15 in
    side = View((X0, side_y0), (0, 2), s)
    front_x0 = 1.15 - s * lo[2]
    front = View((front_x0, Y0), (2, 1), s)

    ##### Header
    y = PAGE[1] - MARGIN - 0.2
    sheet.text((MARGIN, y), title, size=min(18, 4.6 * 72 / (0.6 * len(title))), weight="bold")  # Clear of the performance table
    sheet.text((MARGIN, y - 0.28), "Peter Sharpe" + (f"  |  {subtitle}" if subtitle else ""), size=9)
    sheet.text((MARGIN, y - 0.5), f"Dimensions in mm; x from the wing\nroot leading edge. Scale 1:{n_scale:g}, letter.")

    ##### Top view
    le, te = _wing_planform(geo.make_wing(params))  # The parts' chords (the model's air may see a shorter one)
    for m in [lambda q: q, _mirror]:
        sheet.polygon(top(np.concatenate([m(le), m(te)[::-1]])), zorder=3)
        root, end = (np.array(q, dtype=float) for q in geo.spar_ends(_spar_params(params)))
        sheet.line(top(m(np.array([root, end]))), color=DIM, lw=THIN, ls=(0, (4, 2)), zorder=4)
    vle, vte = _wing_planform(vtail)
    # The hinge: one straight line from the ruddervator's root (the second section) to the tip
    hinge = np.array([np.asarray(geo.vtail_point(params, s, 0), dtype=float) for s in (float(geo.vtail_moving_root(params)), params["vtail_panel_span"])])
    for m in [lambda q: q, _mirror]:
        sheet.polygon(top(np.concatenate([m(vle), m(vte)[::-1]])), zorder=3)
        sheet.line(top(m(hinge)), color=DIM, lw=THIN, ls=(0, (4, 2)), zorder=4)
    sheet.polygon(top(_fuselage_outline(fuselage, 1)), lw=THIN * 1.5, zorder=4)
    prop = _propeller(dsn)
    c, r = prop["center"], prop["radius"]
    sheet.polygon(top(np.array([c + [-1e-3, -r, 0], c + [1e-3, -r, 0], c + [1e-3, r, 0], c + [-1e-3, r, 0]])),
                  lw=THIN * 1.5)
    x_cg = dsn.mass_props_TOGW.x_cg
    x_np = perf["x_np"]
    sheet.cg_symbol(top([x_cg, 0, 0]))

    ### Dimensions of the top view
    tip_y = le[-1, 1]
    sheet.dimension(top([le[0, 0], tip_y, 0]), top([te[0, 0], tip_y, 0]), 0.22, _fmt(te[0, 0] - le[0, 0], 1))
    for q in [le[0], te[0]]:  # Extension lines from the root chord up to the dimension
        sheet.line(top(np.array([q + [0, 0.004, 0], [q[0], tip_y, 0]])), color=DIM, lw=THIN, zorder=1)
    v_tip = max(vle[-1, 1], vte[-1, 1])
    x_v_right = max(vte[:, 0].max(), hi[0])
    sheet.dimension(top([x_v_right, -v_tip, 0]), top([x_v_right, v_tip, 0]), -0.2, _fmt(2 * v_tip))
    sheet.dimension(top([vle[0, 0], v_tip, 0]), top([vte[0, 0], v_tip, 0]), 0.15, _fmt(vte[0, 0] - vle[0, 0]))
    for q in [vle[0], vte[0]]:
        sheet.line(top(np.array([q + [0, 0.004, 0], [q[0], v_tip, 0]])), color=DIM, lw=THIN, zorder=1)
    sheet.dimension(top(c + [0, -r, 0]), top(c + [0, r, 0]), 0.15, "Ø" + _fmt(2 * r))
    sheet.text((top(c)[0], top([0, -tip_y, 0])[1]), "Top view", weight="bold")

    ### Callouts on the top view, in the free space right of the wing and below the V-tail. They are
    # ordered so that their leaders fan out without crossing: the first two point up, the rest up and left.
    te_x = top([te[0, 0], 0, 0])[0]
    free_x = te_x + 0.45
    y = top([0, -v_tip, 0])[1] - 0.3
    root, end = (np.array(q, dtype=float) for q in geo.spar_ends(_spar_params(params)))

    def on_wing(eta, x_over_c):  # A point on the left half of the wing [m]
        i = np.searchsorted(le[:, 1], eta * tip_y)  # The first section outboard of eta
        return _mirror(le[i] + x_over_c * (te[i] - le[i]))

    layers_at_root = (len(constructions.cap_ends_built(params)) if "cap_ends" in params else
                      float(np.ravel(params.get("cap_layers", 0))[0]))
    callouts = [
        (top(_mirror(vle[1] + 0.3 * (vte[1] - vle[1]))),
         f"V-tail: {geo.vtail_sheet_text(params)};\n"
         "tape hinge (dashed), straight"),
        ((te_x + 0.15, Y0 - 0.01),
         f"Boom: tapered carbon tube, {geo.boom_diameters(params, 0.0)[0] * 1e3:.1f} to "
         f"{geo.boom_diameters(params, 1.0)[0] * 1e3:.1f} mm OD"),
        (top([x_cg, 0, 0]) - [0, 0.05],
         f"CG {abs(x_np - x_cg) * 1e3:.1f} mm {'ahead of' if x_np >= x_cg else 'behind'} the neutral point:\n"
         f"static margin {perf['static_margin']:.1%} MAC"),
        (top(on_wing(0.35, 0.6)),
         f"Wing: S = {perf['wing_area']:.4f} m^2, AR = {perf['wing_aspect_ratio']:.2f}, "
         f"MAC = {perf['wing_mac'] * 1e3:.0f} mm;\n"
         + {
             "cast_foam": f"cast in rigid pour foam, {params['foam_density']:.0f} kg/m^3",
             "foam_core": f"hot-wire-cut EPS, {params['foam_density']:.0f} kg/m^3, tissue-covered",
             "xps_core": f"hot-wire-cut XPS (Foamular 150), {params['foam_density']:.0f} kg/m^3, tissue-covered",
             "built_up": f"balsa ribs every {hw.rib_spacing * 1e3:.0f} mm, Polyspan-covered",
             **WING_2026,
         }[params["wing_construction"]]),
        (top(_mirror(0.3 * root + 0.7 * end)),
         f"Spar (dashed): {(params.get('construction_settings') or {}).get('cap_stock', 'strip 0.3 x 3 mm')} carbon caps,\n"
         f"{layers_at_root:.0f} layer{'' if round(layers_at_root) == 1 else 's'} at the root, on a balsa web, at {params['spar_x_over_c']:.0%} chord"
         if params["wing_construction"] in WING_2026 else
         f"Spar (dashed): {params['spar_diameters'][0] * 1e3:.1f} mm OD carbon tube at the root,\n"
         f"to {geo.spar_end(params):.0%} of the half-span, at {params['spar_x_over_c']:.0%} chord"),
    ]
    for point, label in callouts:
        sheet.leader(point, (free_x, y), label)
        y -= LINE * (label.count("\n") + 1) + 0.08

    ##### Front view
    for w in [wing, vtail]:
        out = _front_outline(w)
        for m in [lambda q: q, _mirror]:
            sheet.polygon(front(m(out)), lw=THIN * 1.5, zorder=3)
    for sec in _fuselage_sections(fuselage):
        sheet.line(front(sec), lw=THIN)
    th = np.linspace(0, 2 * np.pi, 90)
    sheet.line(front(c + r * np.stack([0 * th, np.cos(th), np.sin(th)], axis=-1)), lw=THIN)

    ### Dimensions of the front view
    tip = le[-1]
    zl = lo[2]
    sheet.dimension(front([0, -tip[1], zl]), front([0, tip[1], zl]), 0.3, _fmt(2 * tip[1]))
    for sgn in [1, -1]:  # Extension lines from the tips to the projected-span dimension
        sheet.line(front(np.array([[0, sgn * tip[1], tip[2] - 0.004], [0, sgn * tip[1], zl]])),
                   color=DIM, lw=THIN, zorder=1)
    half_span = np.sum(np.linalg.norm(np.diff(le[:, 1:], axis=0), axis=1))  # Along the surface
    sheet.dimension(front([0, 0, 0]), front(tip), 0.25, _fmt(half_span))
    gamma = np.degrees(np.arctan2(tip[2] - le[0, 2], tip[1] - le[0, 1]))
    root_f = front(le[0])
    radius = 0.8 * s * tip[1]
    sheet.line([root_f, root_f - [0, radius + 0.05]], color=DIM, lw=THIN, ls=(0, (6, 2, 1, 2)))
    sheet.angle(root_f, radius, -90, -90 + gamma, f"{params['wing_dihedral']:.2f}°")
    v_root = vle[0]
    v_tip_pt = vle[-1]
    v_len = np.sum(np.linalg.norm(np.diff(vle[:, 1:], axis=0), axis=1))
    vgamma = np.degrees(np.arctan2(v_tip_pt[2] - v_root[2], v_tip_pt[1] - v_root[1]))
    sheet.dimension(front(v_root), front(v_tip_pt), -0.12, _fmt(v_len))
    vr_f = front(v_root)
    vradius = 0.75 * s * v_len
    sheet.line([vr_f, vr_f - [0, vradius + 0.05]], color=DIM, lw=THIN, ls=(0, (6, 2, 1, 2)))
    sheet.angle(vr_f, vradius, -90, -90 + vgamma, f"{params['vtail_dihedral']:.2f}°")
    sheet.text(front([0, -tip[1], 0.5 * (lo[2] + hi[2])]) - [0, 0.22], "Front view", weight="bold", ha="center")

    ##### Side view
    sheet.polygon(side(_fuselage_outline(fuselage, 2)), lw=THIN * 1.5, zorder=4)
    # The V-tail as built: its panels from where they leave the tail adapter's sockets, the adapter over the boom
    sheet.polygon(side(vtail_adapter_side_outline(params)), lw=THIN * 1.5, zorder=5)
    for w, root in [(wing, None), (vtail, vtail_root_section(params))]:
        secs = _wing_sections(w)
        sheet.polygon(side(secs[0] if root is None else root), lw=THIN * 1.5, zorder=3)
        sheet.line(side(secs[-1]), lw=THIN)
        wle, wte = _wing_planform(w)
        sheet.line(side(wle), lw=OUTLINE)
        sheet.line(side(wte), lw=OUTLINE)
    across = r * np.asarray(geo.motor_turn(params), dtype=float)[:, 2]  # The disk leans with the motor
    sheet.line(side(np.array([c - across, c + across])), lw=OUTLINE * 1.5)
    z_cg = dsn.mass_props_TOGW.z_cg
    sheet.cg_symbol(side([x_cg, 0, z_cg]))
    sheet.np_symbol(side([x_np, 0, 0]))
    sheet.text(side([x_cg, 0, z_cg]) + [-0.07, 0.06], "CG", ha="right", size=FONT_SIZE - 1, bbox=dict(fc="w", ec="none", pad=0.5))
    sheet.text(side([x_np, 0, 0]) + [0.06, -0.07], "NP", ha="left", va="top", size=FONT_SIZE - 1)

    ### Heights
    xr = te[:, 0].max()
    if (max(vte[:, 0].max(), hi[0]) - xr) * s > 0.6:  # Behind the wing, clear of the V-tail's height
        sheet.dimension(side([xr, 0, 0]), side([xr, 0, te[-1, 2]]), -0.3, _fmt(te[-1, 2]))
        sheet.line(side(np.array([[xr + 0.002, 0, 0], [xr + 0.3 / s + 0.005, 0, 0]])), color=DIM, lw=THIN)
    else:  # A swept wing's tip reaches the V-tail: dimension its height beyond the V-tail's
        x_far = max(vte[:, 0].max(), hi[0])
        sheet.dimension(side([x_far, 0, 0]), side([x_far, 0, te[-1, 2]]), -0.55, _fmt(te[-1, 2]))
        sheet.line(side(np.array([[te[-1, 0] + 0.002, 0, te[-1, 2]], [x_far + 0.55 / s + 0.005, 0, te[-1, 2]]])),
                   color=DIM, lw=THIN)
    v_top = vte[-1, 2]
    sheet.dimension(side([x_v_right, 0, v_root[2]]), side([x_v_right, 0, v_top]), -0.2,
                    _fmt(v_top - v_root[2]))

    ### Boom length, below the side view
    x_nose, x_tail = params["x_nose"], params["x_tail"]
    z_boom = geo.boom_z(params)
    below = max(side([0, 0, z_boom])[1] - side([0, 0, lo[2]])[1] + 0.05, 0.33)  # Its text clear of the neutral point's
    from feather.cad import pod as cad_pod  # The drawn boom's own front end

    x_cut = cad_pod.boom_front(params) / 1e3
    sheet.dimension(side([x_cut, 0, z_boom]), side([x_tail, 0, z_boom]), -below, f"boom, as cut, {_fmt(x_tail - x_cut, 1)}",
                    text_side=-1)

    ### Positions along x: ordinate dimensions below the side view
    features = [
        (c[0], c[2] - r),  # Propeller
        (le[0, 0], le[0, 2]),  # Wing leading edge
        (x_cg, z_cg),
        (x_np, 0),
        (te[0, 0], te[0, 2]),  # Wing trailing edge
        (hi[0], v_root[2]),  # Tail end
    ]
    y_base = side([0, 0, lo[2]])[1] - 0.25
    _ordinates(sheet, side, features, y_base)
    sheet.text((side([lo[0], 0, 0])[0], side([0, 0, hi[2]])[1] + 0.12), "Side view", weight="bold")

    ##### Pod callouts, left of the side view
    x = MARGIN
    y = side([0, 0, hi[2]])[1]
    T = hw.propeller_static_thrust_test
    if params["folding_propeller"]:
        size = {**blades.DEFAULTS, **{k: v for k, v in params.items() if k in blades.KEYS}}
        bought = "HyperFlight blades and spinner" if params.get("propeller_diameter") is None else "printed spinner and yoke"
        prop_text = f"{size['propeller_diameter'] / u.inch:.3g}x{size['propeller_pitch'] / u.inch:.3g} in folding prop\n({bought})"
    else:
        prop_text = (
            f"{hw.propeller_diameter / u.inch:g}x{hw.propeller_pitch / u.inch:g} in prop (rigid),\n"
            f"{T['thrust'] / hw.g * 1e3:.0f} gf static thrust"
        )
    of = {p.name: p.material for p in parts}
    printed = f"printed: pod of {of['pod_shell_top']},\nwing mount of {of['wing_mount']}" if {"pod_shell_top", "wing_mount"} <= set(of) else "printed pod\nand wing mount"
    pod = [
        (c + 0.6 * across, prop_text),
        ("brick", "brick: RX, ESC and\n2 linear servos"),  # Before the motor: their leaders would cross
        ("motor", f"{hw.motor_kv:.0f} kV motor"),
        ("battery", f"1S {hw.battery(params)['capacity'] / 3.6:.0f} mAh LiPo"),
        ("pod", printed),
    ]
    if params["wing_construction"] in WING_2026:  # The wing's mount, whose flat sides are where to hold it
        from feather.cad import wing_mount

        m = {k: np.asarray(v) / 1e3 for k, v in wing_mount.layout(params).items() if not isinstance(v, dict)}
        z0 = geo.boom_z(params) - m["r_out"]
        sheet.polygon(side(np.array([[x, 0, z] for x, z in ((m["x_nose"], z0), (m["x_tail"], z0), (m["x_tail"], m["z_tail"]), (m["x_aft"], m["z_tail"]), (m["x_nose"], geo.boom_z(params) + m["r_out"]))])), lw=THIN * 1.5, zorder=4)
        x0, x1, z0, z1 = m["hold"]
        sheet.polygon(side(np.array([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]])), lw=THIN, fill="none", zorder=5)
        pod.append(([(x0 + x1) / 2, 0, (z0 + z1) / 2], "HOLD HERE, by the mount;\nnot by pod, nose sheet,\ntrailing edge or film"))
    for point, label in pod:
        if isinstance(point, str):
            m = dsn.mass_props[point]
            point = [m.x_cg, 0, m.z_cg]
        sheet.leader(side(point), (x, y), label, from_right=True)
        y -= LINE * (label.count("\n") + 1) + 0.06

    ##### Tables and notes along the bottom
    rows = performance_rows(perf)
    w = max(len(k) for k, _ in rows) + 3 + max(len(v) for _, v in rows)
    _table(sheet, (PAGE[0] - MARGIN - w * CHAR, PAGE[1] - MARGIN - 0.1), "Overall properties (optimizer's model)", rows)
    y_tables = y_base - 0.6
    if mass_table:
        _table(sheet, (MARGIN, y_tables), "Mass breakdown", mass_rows(dsn))
    airfoil_x = 3.35
    _airfoil_detail(sheet, perf, wing, (airfoil_x, y_tables), 6.0 - airfoil_x, params)
    notes_x = 6.2
    sheet.text((notes_x, y_tables), "Control", weight="bold")
    sheet.text((notes_x, y_tables - LINE),
               "Tail-only: the ruddervators\n"
               "move together as elevators\n"
               "and apart as rudders.\n"
               "Each has a carbon pushrod\n"
               "from its servo in the\n"
               "brick.")
    sheet.text((notes_x, y_tables - 8 * LINE), "Analysis", weight="bold")
    sheet.text((notes_x, y_tables - 9 * LINE),
               "AeroSandbox AeroBuildup with\n"
               f"NeuralFoil '{d.Settings().model_size}': trimmed\n"
               "glide at min sink, the\n"
               "propeller " + ("folded." if params["folding_propeller"] else "stopped."))
    return sheet, n_scale


def _airfoil_detail(sheet, perf, wing, xy, width, params):
    """
    The wing's root airfoil at a scale that fits `width` [in], with its maximum thickness dimensioned,
    its top left corner at `xy`; of a design with a tip airfoil of its own (`geometry.wing_airfoil_at`), the
    tip's thickness and camber in the note.
    """
    xsec = wing.xsecs[0]
    chord = float(xsec.chord)
    airfoil = geo.wing_airfoil_at(params, 0.0)  # As built (the wing's sections are as the air sees them, their film sagged)
    for n in [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]:
        s = 1 / (n * u.inch)
        if chord * s <= width - 0.1:
            break
    x = np.linspace(0, 1, 201) ** 2  # The lower side as it is built: behind an open bottom's spar, the ribs' edge
    coords = np.vstack([airfoil.upper_coordinates() * chord, np.stack([x, constructions.wing_lower_side(params, 0.0, x)[0]], axis=1) * chord])
    t = float(airfoil.max_thickness())
    xs = np.linspace(0.01, 0.99, 197)
    x_t = xs[np.argmax(airfoil.local_thickness(xs))]
    sheet.text(xy, f"Wing airfoil, root (scale 1:{n:g})", weight="bold")
    origin = np.array([xy[0], xy[1] - 0.25 - s * coords[:, 1].max()])
    sheet.polygon(origin + s * coords, lw=OUTLINE, zorder=3)
    upper = np.interp(x_t, *airfoil.upper_coordinates()[::-1].T) * chord
    lower = np.interp(x_t, *airfoil.lower_coordinates().T) * chord
    a = origin + s * np.array([x_t * chord, lower])
    b = origin + s * np.array([x_t * chord, upper])
    sheet.arrow(a, b)
    sheet.text(b + [0.04, 0.06], _fmt(t * chord, 1), va="bottom")
    bottom = origin[1] + s * coords[:, 1].min() - 0.15 - LINE
    twist = float(wing.xsecs[-1].twist_deg) - float(xsec.twist_deg)  # Built in, about the spar
    if geo.has_tip_airfoil(params):  # The root's own figures, and the tip's
        root, tip = geo.make_wing_airfoil(params), geo.wing_airfoil_at(params, 1.0)
        sheet.text((xy[0], bottom),
                   f"Max thickness {t:.1%} at {x_t:.0%} chord,\n"
                   f"max camber {float(root.max_camber()):.1%}. Blended linearly\n"
                   f"to the tip's airfoil, {float(tip.max_thickness()):.1%} thick,\n"
                   f"{float(tip.max_camber()):.1%} camber"
                   + (", no twist." if abs(twist) < 0.05 else f"; tip twisted {twist:+.1f} deg."))
        return
    sheet.text((xy[0], bottom),
               f"Max thickness {t:.1%} at {x_t:.0%} chord,\n"
               f"max camber {perf['airfoil_max_camber']:.1%}. The same airfoil\n"
               + ("throughout, no twist." if abs(twist) < 0.05 else
                  f"throughout; tip twisted {twist:+.1f} deg."))


def _ordinates(sheet, view, features, y_base, gap=0.14):
    """
    Ordinate dimensions: for each (x, z) feature [m], an extension line down from its point in the side
    view to `y_base` [in], and its x [m] rotated below. Labels closer than `gap` [in] are spread apart,
    with a jog in their extension lines.
    """
    features = sorted(features)
    xs = np.array([view([x, 0, z])[0] for x, z in features])
    # Spread the labels: push right where crowded, then center each crowded group on its features
    lab = xs.copy()
    for _ in range(50):
        for i in range(1, len(lab)):
            if lab[i] - lab[i - 1] < gap:
                mid = (lab[i] + lab[i - 1]) / 2
                lab[i - 1], lab[i] = mid - gap / 2, mid + gap / 2
    for (x, z), x0, xl in zip(features, xs, lab):
        start = view([x, 0, z])
        sheet.line([start - [0, 0.04], [x0, y_base + 0.12], [xl, y_base + 0.03]], color=DIM, lw=THIN, zorder=1)
        sheet.text((xl, y_base), _fmt(x), rotation=90, ha="center", va="top")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("designs/design_2023.json")
    params = d.load_params(path)
    out = make_drawing(params, Path("build/drawing") / path.stem, subtitle=path.stem)
    for f in out:
        print(f)


if __name__ == "__main__":
    main()
