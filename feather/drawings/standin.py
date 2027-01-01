"""
Stand-in parts and sections for the drawing package, until the CAD lanes' modules land (feather.cad.builtup,
cores, jig, pod, tail): simple parts behind the same interface (`feather.cad.parts` types, mm), sized from the
model's own functions, so that integration swaps only the source (`feather.drawings.package_parts`).

They are not the parts to build from: the ribs have no notches or seats, the layers' bands are offset along z
rather than normal to the surface. The package says so on its sheets while it draws them.
"""

import numpy as np

from feather import constructions as con
from feather import geometry as geo
from feather import hardware as hw
from feather.cad import builtup, wing
from feather.cad.parts import FlatPart, SolidPart, StockPart

MM = 1e3
TAB_WIDTH = 6.0  # [mm] of each jig tab along the chord (judged, stand-in)
TAB_X = (0.12, 0.85)  # Chord fractions of the two jig tabs' centers (judged, stand-in); H: within its tail


def half_span(params: dict) -> float:
    """[mm]"""
    return params["span"] / 2 * MM


def rib_stations(params: dict) -> np.ndarray:
    """y [mm] of each rib of the half (the rule of lane cad-builtup): max(2, round(b/2 / s) + 1), evenly spaced."""
    n = max(2, int(round(half_span(params) / (params["rib_spacing"] * MM))) + 1)
    return np.linspace(0, half_span(params), n)


def _section(params, y):
    return wing.section(params, float(y) / half_span(params))


def board_z(params: dict) -> float:
    """[mm] the lowest point of any rib less the tab height (lane cad-builtup's rule)."""
    low = min(_section(params, y)[2].min() for y in rib_stations(params))
    return float(low - con.settings_of(params).rib_tab_height * MM)


def _model(params, y):
    """`constructions.section` at the chord at y [mm], one station."""
    eta = float(y) / half_span(params)
    c = np.atleast_1d(np.asarray(geo.wing_chords(params, eta), dtype=float))
    v = con.variables_of(params)
    if "cap_ends" in params:  # The layers there (`builtup.layers_at`)
        layers = float(builtup.layers_at(params, y))
    else:
        layers = np.interp(eta, geo.wing_stations(params), np.asarray(params["cap_layers"], dtype=float))
    v = {**v, "cap_layers": np.atleast_1d(layers)}
    return con.section(geo.wing_airfoil_at(params, eta), c, con.settings_of(params), v, params["spar_x_over_c"])


def _scalar(a):
    return float(np.ravel(a)[0])


def rib_outline(params, y, bz):
    """(N, 2) in (x, z) [mm], counterclockwise: the section (H: aft of the web) with two tabs down to `bz`."""
    x, zu, zl = _section(params, y)
    kind = params["wing_construction"]
    x0 = x[0]
    if kind == "H":
        x0 = float(geo.spar_x(params, y / half_span(params))) * MM + con.settings_of(params).web_sheet * MM / 2
    keep = x >= x0
    xs = np.concatenate([[x0], x[keep]])
    lo, hi = np.interp(xs, x, zl), np.interp(xs, x, zu)
    pts = []
    tabs = [x0 + f * (x[-1] - x0) for f in ((0.15, 0.85) if kind == "H" else TAB_X)]
    for xi, zi in zip(xs, lo):
        for t in tabs:
            a, b = t - TAB_WIDTH / 2, t + TAB_WIDTH / 2
            if pts and pts[-1][0] < a <= xi:
                za, zb = np.interp(a, x, zl), np.interp(b, x, zl)
                pts += [(a, za), (a, bz), (b, bz), (b, zb)]
        if not any(t - TAB_WIDTH / 2 <= xi <= t + TAB_WIDTH / 2 for t in tabs):
            pts.append((xi, zi))
    pts += list(zip(xs[::-1], hi[::-1]))
    out = np.array(pts, dtype=float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(out, axis=0), axis=1) > 1e-6])
    out = out[keep]
    if np.linalg.norm(out[0] - out[-1]) < 1e-6:
        out = out[:-1]
    return out


def _placement_rib(y):
    """(u, v, w) = (x, z, -y) about the rib's station y [mm]."""
    return np.array([[1, 0, 0, 0], [0, 0, -1, y], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)


def _placement_span(x0, v):
    """u along y, v along the axis `v` (x or z), from x = x0 [mm] (stand-in: rigid, at the root's x)."""
    v = np.asarray(v, dtype=float)
    u = np.array([0.0, 1.0, 0.0])
    w = np.cross(u, v)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[0, 3] = u, v, w, x0
    return out


def parts(params: dict) -> list:
    """Stand-in parts of the whole airplane (wing half, fuselage, tail)."""
    con.built_as_drawn(params)
    sv = con.settings_of(params)
    kind = sv.construction
    out = []
    eta = np.asarray(geo.wing_stations(params), dtype=float)
    b2 = half_span(params)
    spar = lambda e: float(geo.spar_x(params, e)) * MM  # noqa: E731
    if kind in ("A", "A'", "H"):
        bz = board_z(params)
        for i, y in enumerate(rib_stations(params)):
            out.append(FlatPart(name=f"rib_{i:02d}", group="rib", material="balsa", thickness=sv.rib_sheet * MM,
                                density=hw.balsa_density, outline=rib_outline(params, y, bz), grain=(1.0, 0.0),
                                label=f"R{i}", placement=_placement_rib(y)))
        te = hw.cap_stocks[sv.te_strip]
        path = np.array([[float(wing.x_trailing_edge(params, e)) - te["width"] * MM / 2, e * b2, 0] for e in eta])
        out.append(StockPart(name="te_strip", group="te_strip", material="carbon", stock=sv.te_strip,
                             section=(te["width"] * MM, te["height"] * MM), density=te["mass_per_length"] / te["area"], path=path))
        aft = [float(wing.x_trailing_edge(params, e)) - spar(e) for e in eta]
        out.append(FlatPart(name="film_top", group="film", material="mylar", thickness=sv.mylar * MM,
                            density=(hw.mylar_films[sv.mylar] + hw.mylar_adhesive_areal_density) / sv.mylar,
                            outline=np.array([[e * b2, 0] for e in eta] + [[e * b2, a] for e, a in zip(eta[::-1], aft[::-1])]),
                            grain=None, placement=_placement_span(spar(0), (0, 1, 0))))
    if kind in ("A", "A'"):
        side = (sv.le_strip_area ** 0.5) * MM
        out.append(StockPart(name="le_strip", group="le_strip", material="balsa", stock="1/16 in sq balsa",
                             section=(side, side), density=hw.balsa_density,
                             path=np.array([[float(wing.x_leading_edge(params, e)) + side / 2, e * b2, 0] for e in eta])))
        n = int(np.ceil(b2 / (hw.cutting_mat[1] * MM)))
        for k in range(n):
            y0, y1 = k * b2 / n, (k + 1) * b2 / n
            arc = lambda y: _scalar(_model(params, y)["profile"]["nose_upper"]["S0"]) * float(wing.chord(params, y / b2))  # noqa: E731
            for face in ("top", "bottom"):
                out.append(FlatPart(name=f"dbox_{face}_{k}", group="dbox", material="balsa", thickness=sv.dbox_sheet * MM,
                                    density=hw.balsa_density, grain=(1.0, 0.0),
                                    outline=np.array([[y0, 0], [y1, 0], [y1, arc(y1)], [y0, arc(y0)]]),
                                    placement=_placement_span(0, (0, 1, 0))))
    # Spar caps: layer k to the midpoint after the last station with >= k layers, or to its own end
    cap = hw.cap_stocks[sv.cap_stock]
    if "cap_ends" in params:
        ends = builtup.cap_layer_ends(params) / b2
    else:
        layers = np.asarray(params["cap_layers"], dtype=float)
        lasts = [np.nonzero(layers >= k - 1e-6)[0].max() for k in range(1, int(round(layers.max())) + 1)]
        ends = [eta[-1] if last == len(eta) - 1 else (eta[last] + eta[last + 1]) / 2 for last in lasts]
    for k, end in enumerate(ends, start=1):
        es = np.concatenate([eta[eta < end], [end]])
        for face, sign in (("top", 1), ("bottom", -1)):
            path = []
            for e in es:
                m = _model(params, e * b2)
                z = _scalar(m["z_cap_top"] if sign > 0 else m["z_cap_bottom"]) * MM - sign * (k - 1) * cap["height"] * MM
                path.append([spar(e), e * b2, z])
            out.append(StockPart(name=f"spar_cap_{face}_L{k}", group="spar_cap", material="carbon", stock=sv.cap_stock,
                                 section=(cap["width"] * MM, cap["height"] * MM), density=cap["mass_per_length"] / cap["area"],
                                 path=np.array(path), label=f"{face} layer {k}"))
    w = hw.balsa_sheet_width * MM
    n = int(np.ceil(b2 / w))
    for k in range(n):
        y0, y1 = k * w, min((k + 1) * w, b2)
        h0, h1 = (_scalar(_model(params, y)["h_web"]) * MM for y in (y0, y1))
        out.append(FlatPart(name=f"web_{k:02d}", group="web", material="balsa", thickness=sv.web_sheet * MM,
                            density=hw.balsa_density, grain=(0.0, 1.0),
                            outline=np.array([[y0, -h0 / 2], [y1, -h1 / 2], [y1, h1 / 2], [y0, h0 / 2]]),
                            placement=_placement_span(spar(0), (0, 0, 1))))
    if kind in ("H", "B'", "B"):
        sec = con.wing_structure(params)["section"]
        names = ("nose_core", "nose_skin") if kind == "H" else ("core", "skins")
        for name, group in zip(names, ("core", "skin")):
            mpl = np.asarray(sec["parts"][name][0], dtype=float)
            m = b2 / MM * float(np.sum((mpl[1:] + mpl[:-1]) / 2 * np.diff(eta)))
            skin = "carbon_tissue" if kind == "B'" else "glass"
            out.append(SolidPart(name=name, group=group, material="foam" if group == "core" else skin,
                                 density=0, shape=None, mass_override=m))
    # The fuselage and tail: bought parts with the model's masses, and the boom
    dsn_masses = _fuselage_masses(params)
    for name, m in dsn_masses.items():
        out.append(SolidPart(name=name, group=name, material="bought" if name in ("motor", "battery", "brick", "propeller")
                             else "LW-ASA" if name == "vtail_mount" else "LW-PLA" if name == "pod" else "various",
                             density=0, shape=None, mass_override=m, mirrored_twin=False, frame="airplane"))
    return out


def _fuselage_masses(params):
    from feather import design as d

    mp = d.make_design(params).mass_props
    keys = ("vtail", "vtail_mount", "linkages", "motor", "motor_bolts", "propeller", "brick", "battery", "pod", "pod_shell", "boom")
    return {k: float(mp[k].mass) for k in keys if k in mp}


def _band(x, z, t, x0, x1, inward):
    """A polygon between a surface (x, z) over [x0, x1] and its copy moved `t` [mm] inward along z."""
    xs = np.concatenate([[x0], x[(x > x0) & (x < x1)], [x1]])
    zs = np.interp(xs, x, z)
    return np.concatenate([np.stack([xs, zs], 1), np.stack([xs[::-1], zs[::-1] + inward * t], 1)])


def _rect(xc, zc, w, h):
    return np.array([[xc - w / 2, zc - h / 2], [xc + w / 2, zc - h / 2], [xc + w / 2, zc + h / 2], [xc - w / 2, zc + h / 2]])


def section_layers(params: dict, y: float) -> list:
    """(group, material, polygon (x, z) [mm]) of each layer at span y [mm]: a stand-in for builtup/cores'."""
    sv = con.settings_of(params)
    kind = sv.construction
    x, zu, zl = _section(params, y)
    m = _model(params, y)
    xs = float(geo.spar_x(params, y / half_span(params))) * MM
    out = []
    t_skin = _scalar(m["t_skin"]) * MM
    cw, st = _scalar(m["cap_width"]) * MM, _scalar(m["stack"]) * MM
    zt, zb = _scalar(m["z_cap_top"]) * MM, _scalar(m["z_cap_bottom"]) * MM
    # The section's z are about the chord line at the spar; the caps' in `constructions` too (z of the airfoil)
    out.append(("spar_cap", "carbon", _rect(xs, zt, cw, st)))
    out.append(("spar_cap", "carbon", _rect(xs, zb, cw, st)))
    hw_ = _scalar(m["h_web"]) * MM
    out.append(("web", "balsa", _rect(xs, (zt + zb) / 2, sv.web_sheet * MM, hw_)))
    x_te = x[-1]
    if kind in ("A", "A'"):
        out.append(("dbox", "balsa", _band(x, zu, t_skin, x[0], xs + cw / 2, -1)))
        out.append(("dbox", "balsa", _band(x, zl, t_skin, x[0], xs + cw / 2, 1)))
        side = sv.le_strip_area ** 0.5 * MM
        out.append(("le_strip", "balsa", _rect(x[0] + side / 2, (zu[0] + zl[0]) / 2, side, side)))
    if kind == "H":
        out.append(("skin", "glass", _band(x, zu, t_skin, x[0], xs - sv.web_sheet * MM / 2, -1)))
        out.append(("skin", "glass", _band(x, zl, t_skin, x[0], xs - sv.web_sheet * MM / 2, 1)))
        keep = x < xs - sv.web_sheet * MM / 2
        core = np.concatenate([np.stack([x[keep], zu[keep] - t_skin], 1)[::-1], np.stack([x[keep], zl[keep] + t_skin], 1)])
        out.append(("core", "foam", core))
    if kind in ("B'", "B"):
        skin = "carbon_tissue" if kind == "B'" else "glass"
        out.append(("skin", skin, _band(x, zu, t_skin, x[0], x_te, -1)))
        out.append(("skin", skin, _band(x, zl, t_skin, x[0], x_te, 1)))
        for keep in (x < xs - cw / 2, x > xs + cw / 2):
            core = np.concatenate([np.stack([x[keep], zu[keep] - t_skin], 1)[::-1], np.stack([x[keep], zl[keep] + t_skin], 1)])
            out.append(("core", "foam", core))
    if kind in ("A", "A'", "H"):
        te = hw.cap_stocks[sv.te_strip]
        tw, th = te["width"] * MM, te["height"] * MM
        out.append(("te_strip", "carbon", _rect(x_te - tw / 2, np.interp(x_te - tw / 2, x, (zu + zl) / 2), tw, th)))
        x0 = xs + sv.web_sheet * MM / 2 if kind == "H" else xs + cw / 2
        film = sv.mylar * MM
        out.append(("film", "mylar", _band(x, zu, film, x0, x_te, 1)))
        if kind == "A'":
            out.append(("film", "mylar", _band(x, zl, film, x0, x_te, -1)))
    return out
