"""The built-up structure and every construction's spar (feather.cad.builtup): geometry and the mass check."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cadquery")

from matplotlib.path import Path as MplPath  # noqa: E402

from feather import constructions as C  # noqa: E402
from feather import design as d  # noqa: E402
from feather import geometry as geo  # noqa: E402
from feather.cad import builtup as b  # noqa: E402
from feather.cad import wing  # noqa: E402
from feather.cad.parts import FlatPart, StockPart  # noqa: E402

STANDINS = Path(__file__).parent / "data/standins"  # Each construction at napkin sizes, before any was optimized
NAMES = ["A_strip", "A1_strip", "A_rod", "H_strip", "B1_xps", "B_xps"]


def load(name):
    return d.load_params(STANDINS / f"{name}.json")


def changed():
    """A design unlike the stand-ins: swept 20 deg, ribs 120 mm apart, the bottom covered, three cap layers."""
    p = dict(load("A1_strip"))
    p.update(wing_sweep=20.0, rib_spacing=0.12)
    n = len(geo.wing_stations(p))
    p["cap_layers"] = [3.0] * 3 + [2.0] * 4 + [1.0] * (n - 7)
    return p


def tip(name="A_strip"):
    """A stand-in with a thicker tip airfoil of its own (`geometry.wing_airfoil_at`): its upper weights 1.3 times the
    root's, its lower weights 0.7 times."""
    p = dict(load(name))
    p["wing_tip_airfoil_upper_weights"] = (1.3 * np.asarray(p["wing_airfoil_upper_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_lower_weights"] = (0.7 * np.asarray(p["wing_airfoil_lower_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_leading_edge_weight"] = p["wing_airfoil_leading_edge_weight"]
    p["wing_tip_airfoil_TE_thickness"] = p["wing_airfoil_TE_thickness"]
    return p


def thin():
    """Wing A as last solved (2026-12-30): 196 mm of chord, 3.5% thick at its root."""
    return d.load_params(Path(__file__).parents[1] / "designs/feather.json")


def stock(name="A_strip_h5_b"):
    """Attempt 12's A_strip_h5_b, 3% thick at its root, built of stock: 4 rib bays of 6 riblets, caps 0.4 mm on the
    ribs, a second cap layer to half the half-span."""
    p = json.loads((Path(__file__).parent / "data/round12_attempt12.json").read_text())[name]["params"]
    spacing = p["span"] / 2 / 4
    p.pop("cap_layers", None)
    return dict(p, cap_ends=[0.5], rib_spacing=spacing, riblet_spacing=spacing / 7, rib_cap_thickness=0.4e-3, boom_scale=1.0)


def glassed(face="both", bays=6):
    """Wing A with a ply of glass on its D-box's sheets, from the root to a rib."""
    p = thin()
    return {**p, "dbox_skin_end": bays / (len(b.rib_stations(p)) - 1), "construction_settings": {**p["construction_settings"], "dbox_glass": face}}


DESIGNS = {name: (lambda name=name: load(name)) for name in NAMES} | {"changed": changed, "tip": tip, "stock": stock, "thin": thin, "glassed": glassed}


@pytest.fixture(scope="module", params=list(DESIGNS))
def design(request):
    p = DESIGNS[request.param]()
    return request.param, p, b.parts(p)


def _inside(points, contour, tol):
    """Each point inside the closed contour, or within tol [mm] of it."""
    inside = MplPath(np.vstack([contour, contour[:1]])).contains_points(points)
    return inside | (_distance_to_polyline(points, np.vstack([contour, contour[:1]])) < tol)


def _distance_to_polyline(points, line):
    a, c = line[:-1][None], line[1:][None]
    p = points[:, None]
    t = np.clip(np.sum((p - a) * (c - a), axis=2) / np.sum((c - a) ** 2, axis=2), 0, 1)
    return np.min(np.linalg.norm(p - a - t[..., None] * (c - a), axis=2), axis=1)


def q_section(parts):
    """The rib caps' width and thickness [mm]."""
    return next(q.section for q in parts if q.group == "rib_cap")


def test_builds_every_design(design):
    name, p, parts = design
    groups = {q.group for q in parts}
    assert {"spar_cap", "web", "brace"} <= groups
    kind = p["wing_construction"]
    if kind in ("A", "A'"):
        assert {"rib", "riblet", "rib_cap", "dbox", "le_strip", "te_strip", "film"} <= groups
    if kind == "H":
        assert {"rib", "rib_cap", "te_strip", "film"} <= groups and "dbox" not in groups
    if kind in ("B'", "B"):
        assert groups == {"spar_cap", "web", "brace"}
    assert len({q.name for q in parts}) == len(parts)
    for q in parts:
        assert q.mass() > 0, q.name
        if isinstance(q, FlatPart):
            assert q.thickness > 0 and b._area(q.outline) > 0, q.name  # Counterclockwise
            assert b._simple(q.outline), f"{name}: {q.name}'s outline crosses itself"
            if q.placement is not None:
                R = q.placement[:3, :3]
                assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0, q.name
        if isinstance(q, StockPart):
            assert all(s > 0 for s in q.section) and q.length() > 0, q.name


def test_section_matches_the_loft():
    """The dense outer surface is `wing.section`'s (te_thickness_min 0), turned about the spar alike."""
    p = changed()
    p["wing_twists"] = list(np.linspace(0, -3, len(p["wing_twists"])))
    for eta in (0.0, 0.43, 1.0):
        st = b.Station(p, eta * p["span"] / 2 * 1e3)
        x, zu, zl = wing.section(p, eta, 0.0)
        up, lo = st.to_half(st.outer_upper), st.to_half(st.outer_lower)
        k = slice(1, -1)
        assert np.allclose(np.interp(x[k], up[:, 0], up[:, 1]), zu[k], atol=0.01)  # wing.section resamples its 60
        assert np.allclose(np.interp(x[k], lo[:, 0], lo[:, 1]), zl[k], atol=0.01)


@pytest.mark.parametrize("name", ["A_strip", "H_strip", "gentle"])
def test_open_ribs_are_cut_to_the_models_depth(name):
    """Behind the spar of an open bottom each rib's tail is as deep as the model has it (`constructions.rib_edge`), less its two caps'
    thickness, falling all the way to the trailing-edge strip, where the balsa is as deep as a cut tail needs at least."""
    p = d.load_params(Path(__file__).parent / "data/A_gentle_small.json") if name == "gentle" else DESIGNS[name]()
    sv, var = C.settings_of(p), C.variables_of(p)
    for r in b._build(p)["extra"]["ribs"]:
        st, tail = r["station"], r["body"]["tail"]
        x = np.linspace(r["body"]["x_rib_caps"] + b.JOINT_RAMP + 1, r["body"]["x_tail_end"] - 0.05, 60)
        q = np.vstack([tail, tail[:1]])
        cut = []
        for x_ in x:
            k = np.flatnonzero((q[:-1, 0] - x_) * (q[1:, 0] - x_) <= 0)
            z = [np.interp(x_, *q[j : j + 2][np.argsort(q[j : j + 2, 0])].T) for j in k]
            cut.append(max(z) - min(z))
        airfoil = geo.wing_airfoil_at(p, st.eta)
        model = (airfoil.upper_coordinates(x / st.c)[:, 1] - C.rib_edge(airfoil, x / st.c, st.c / 1e3, sv, var, p["spar_x_over_c"])) * st.c
        assert np.allclose(cut, model - 2 * st.t_rc, atol=0.03), (r["y"], np.abs(cut - model + 2 * st.t_rc).max())
        assert np.all(np.diff(cut) < 0.005) and cut[-1] > b.hw.rib_tail_depth_min * 1e3 - 0.02
        assert r["body"]["x_tail_end"] == pytest.approx(st.x_te)


def test_insets_of_a_cornered_nose():
    """The insets of a nose with a corner at its leading edge (`stock`'s, at the root) by the D-box's sheet, by half of it
    and by the rib caps lie that far inside the surface, each branch running aft from one leading edge."""
    p = stock()
    for y in np.linspace(0, p["span"] / 2e-3, 9):
        st = b.Station(p, y)
        for depth in (st.t_skin / 2, st.t_skin, st.t_rc):
            up, lo = st.inset(depth)
            assert np.array_equal(up[0], lo[0])
            for branch in (up, lo):
                assert np.all(np.diff(branch[:, 0]) > 0), (y, depth)
                ahead = branch[branch[:, 0] < st.xs]
                assert np.allclose(_distance_to_polyline(ahead, st.contour), depth, atol=0.01), (y, depth)


def test_each_station_its_own_airfoil():
    """Each section, and so each rib, is its station's airfoil at its chord (`geometry.wing_airfoil_at`); without a tip
    airfoil, the root's everywhere, exactly as before."""
    for p in (tip(), tip("H_strip")):
        hs = p["span"] / 2 * 1e3
        for r in b._build(p)["extra"]["ribs"]:
            st = r["station"]
            af = geo.wing_airfoil_at(p, st.eta)
            assert np.allclose(st.outer_upper[:, 1], af.upper_coordinates(st.x_over_c)[:, 1] * st.c, atol=1e-9)
            assert np.allclose(st.outer_lower[:, 1], C.wing_lower_side(p, st.eta, st.x_over_c)[0] * st.c, atol=1e-9)
            for piece in r["pieces"].values():  # Every rib piece inside its own station's section
                assert _inside(b._unturn(piece, st.t, st.x_spar, st.xs), st.contour, 1e-3).all(), r["y"]
        # The tip's section is the tip airfoil's, thicker than the root airfoil would make it there
        st = b.station(p, hs)
        root = geo.make_wing_airfoil(p).upper_coordinates(st.x_over_c)[:, 1] * st.c
        assert np.max(st.outer_upper[:, 1] - root) > 0.1
    p = load("A_strip")
    st = b.Station(p, 0.7 * p["span"] / 2 * 1e3)
    af = geo.make_wing_airfoil(p)
    assert np.array_equal(st.outer_upper[:, 1], af.upper_coordinates(st.x_over_c)[:, 1] * st.c)


def test_rib_count_rule():
    p = load("A_strip")
    hs = p["span"] / 2 * 1e3
    for s in (0.01, 0.05, 0.12, 0.5, 2.0):
        y = b.rib_stations(dict(p, rib_spacing=s))
        assert len(y) == max(2, round(hs / (s * 1e3)) + 1)
        assert y[0] == 0 and np.isclose(y[-1], hs) and np.allclose(np.diff(y), np.diff(y)[0])


def test_layer_end_rule_and_cap_mass():
    p = changed()
    y = np.asarray(geo.wing_stations(p)) * p["span"] / 2 * 1e3
    ends = b.cap_layer_ends(p)
    assert np.allclose(ends, [(y[2] + y[3]) / 2, (y[6] + y[7]) / 2, y[-1]][::-1])
    p0 = dict(p, cap_layers=[2.0] * (len(y) - 1) + [0.0])
    ends0 = b.cap_layer_ends(p0)  # Layer 2 ends sooner, where it would leave the web DEPTH_MIN: it cannot reach the tip
    assert np.isclose(ends0[0], (y[-2] + y[-1]) / 2) and ends0[1] < ends0[0]
    assert b.Station(p0, ends0[1] + 0.01, n_layers=0).room(2) <= b.DEPTH_MIN < b.Station(p0, ends0[1], n_layers=0).room(2)
    # Where the design says where each layer ends, there; a layer ended within a strip's width of the root is not built
    own = {k: v for k, v in p.items() if k != "cap_layers"} | dict(cap_ends=[0.72, 0.31, 0.001])
    assert np.allclose(b.cap_layer_ends(own), np.array([1.0, 0.72, 0.31]) * y[-1])
    assert [b.layers_at(own, f * y[-1]) for f in (0, 0.30, 0.32, 0.71, 0.73, 1)] == [3, 3, 2, 2, 1, 1]
    caps = [q for q in b.parts(own) if q.group == "spar_cap"]
    assert sorted({round(float(q.path[-1, 1]), 6) for q in caps}) == sorted(np.round(b.cap_layer_ends(own), 6)) and len(caps) == 6
    for p_ in (dict(p, wing_sweep=0.0), dict(own, wing_sweep=0.0, cap_ends=[0.72, 0.31]), load("A_rod"), load("H_strip")):
        rows = {g: (c, m) for g, c, m in b.mass_check(p_)}
        cad, model = rows["spar_cap"]
        assert abs(cad / model - 1) < 0.01  # Exact but for the root's cant and the path's sweep


@pytest.mark.parametrize("name", ["A_strip", "changed", "H_strip", "tip"])
def test_web_covers_the_caps_whole_span(name):
    """The brace, the web pieces and the wedge abut from the root to the caps' end; no web is shallower than
    `WEB_DEPTH_MIN`, nor a piece longer than `WEB_PIECE_MAX`, which snaps, nor the wedge thinner than `WEDGE_MIN`; and no layer runs where its stacks would cross: a layer
    above the first ends where it would leave the web less than DEPTH_MIN (A_strip's second layer, at the midpoint
    rule, crossed from y = 919 to 934.6 mm)."""
    p = DESIGNS[name]()
    hs = p["span"] / 2 * 1e3
    root, tip = b.station(p, 0.0), b.station(p, hs)
    along = np.hypot(tip.x_spar - root.x_spar, hs)
    web_from, web_to, _ = b.web_span(p)
    web = [q for q in b.parts(p) if q.group == "web"]
    pieces = [q for q in web if isinstance(q, FlatPart)]
    lengths = [np.ptp(q.outline[:, 0]) for q in pieces]
    assert max(lengths) <= b.WEB_PIECE_MAX + 1e-6 and np.ptp(lengths) < 1e-3  # All as long
    assert np.isclose(sum(lengths), (web_to - web_from) * along / hs, atol=1e-3) and 0 <= web_from - b._brace(p)["y1"] < 0.5
    ends = b.cap_layer_ends(p)
    (wedge,) = [q for q in web if isinstance(q, StockPart)]  # Every one of these designs has one
    assert np.isclose(wedge.path[0, 1], web_to, atol=1e-3)
    # No higher than its stock, though the gap widens by a layer's two strips where one ends
    assert wedge.heights[0] <= b.WEB_DEPTH_MIN + 1e-3 and wedge.heights.max() <= wedge.section[1]
    for y in np.linspace(web_from, wedge.path[0, 1] - 1e-3, 30):
        assert b.Station(p, y).h_web >= b.WEB_DEPTH_MIN - 0.01, y
    assert wedge.path[-1, 1] >= ends.max() - 1e-6 or b.station(p, wedge.path[-1, 1] + 0.5).h_web <= b.WEDGE_MIN + 0.02
    filler = b.web_filler(p)  # Epoxy from there on
    assert filler[0] == pytest.approx(wedge.path[-1, 1], abs=1.0) and 0 <= filler[2] < 0.1e-3 and (filler[2] > 0) == (filler[1] > filler[0])
    for k, y_end in enumerate(ends):
        for y in np.linspace(0, y_end, 60):
            assert b.Station(p, y, n_layers=0).room(k + 1) > (b.DEPTH_MIN if k else 0.0) - 1e-9, (k + 1, y)


def _depth(outline, x):
    p, q = outline, np.roll(outline, -1, axis=0)
    k = (p[:, 0] <= x) != (q[:, 0] <= x)
    return np.ptp(p[k, 1] + (x - p[k, 0]) / (q[k, 0] - p[k, 0]) * (q[k, 1] - p[k, 1]))


@pytest.mark.parametrize("name", ["A_strip", "changed", "thin", "tip"])
def test_no_rib_piece_ends_in_a_spur(name):
    """Beside the spar a rib's nose and tail end square, as deep as can be cut: where the caps all but meet, neither goes in
    between them (the small wing A's tip rib ended there in a spur 1.1 mm long and 0.01 mm deep, 2026-12-30)."""
    p = DESIGNS[name]()
    for r in b._build(p)["extra"]["ribs"]:
        for piece, at in (("nose", r["pieces"]["nose"][:, 0].max() - 0.05), ("tail", r["pieces"]["tail"][:, 0].min() + 0.05)):
            assert _depth(r["pieces"][piece], at) >= 0.5, (r["index"], piece)


@pytest.mark.parametrize("name", ["A_strip", "changed", "thin", "tip", "H_strip"])
def test_rib_tails_without_a_web_have_gussets(name):
    """Every rib outboard of the web, whose tail only butts on the caps' edges, has a gusset in each corner of tail and caps:
    against the tail's face, against the wedge or the caps' aft edges, clear of the caps and inside the section."""
    p = DESIGNS[name]()
    _, web_to, fill_to = b.web_span(p)
    gussets = {q.name: q for q in b.parts(p) if q.name.startswith("gusset_")}
    ys, end = b.rib_stations(p), b.cap_layer_ends(p)[0]
    wanted = {(i, side) for i, y in enumerate(ys) for side, reach in (("inner", y), ("outer", y + b.TAIL_GUSSET + 1))
              if web_to < y <= end and reach <= min(end, ys[-1])}
    assert (wanted or name == "thin") and set(gussets) == {f"gusset_{i:02d}_{side}" for i, side in wanted}
    for name_, q in gussets.items():
        i, inner = int(name_[7:9]), name_.endswith("inner")
        ends = np.array([[(q.placement @ np.array([*uv, w, 1.0]))[:3] for uv in q.outline] for w in (0.0, q.thickness)])
        t = b.station(p, ys[i]).t_rib
        face = ys[i] - (t if i == len(ys) - 1 else t / 2) if inner else ys[i] + t / 2
        near = (ends[..., 1].max() if inner else ends[..., 1].min())
        assert abs(near - face) < 0.15, name_
        for k in range(3):
            y = float(np.clip(ends[:, k, 1].mean(), 0, ys[-1]))
            st = b.station(p, y)
            x = float(b._unturn(ends[:, k][:, [0, 2]].mean(axis=0), st.t, st.x_spar, st.xs)[0])  # In the chord's frame, which a rib's twist turns
            lo, hi = sorted(ends[:, k, 2])
            top, low = (float(st.to_half(np.array([[x, f(0.0, x)]]))[0, 1]) for f in (st.z_upper, st.z_lower))
            sheets = (st.sv.riblet_sheet, st.sv.dbox_sheet) if st.kind in ("A", "A'") else (st.sv.riblet_sheet,)
            thinnest = q.thickness <= min(sheets) * 1e3 + 1e-9  # There is nothing thinner to cut
            assert thinnest or low - 0.05 < lo and hi < top + 0.05, (name_, k, lo - low, top - hi)
            if x < st.x_cap_aft - 0.1:  # Between the caps; at a tip whose caps are closer than the sheet, on their aft edges
                assert q.thickness <= st.h_web + 0.02, name_
                assert x == pytest.approx(st.xs + np.sqrt(st.sv.le_strip_area) * 1e3 / 2, abs=0.05)


def test_notches_are_the_models_stack():
    for name in ("A_strip", "A_rod", "H_strip", "tip"):
        p = DESIGNS[name]()
        sv, v = C.settings_of(p), C.variables_of(p)
        for y in b.rib_stations(p)[::4]:
            st = b.station(p, y)
            sec = C.section(geo.wing_airfoil_at(p, st.eta), np.array([st.c / 1e3]), sv,
                            dict(v, cap_layers=float(st.n_layers)), p["spar_x_over_c"])
            if not st.bundled or st.n_layers >= 2:  # The model's rods are one high, smoothly, only from 2 up
                assert np.isclose(st.stack, sec["stack"] * 1e3, atol=1e-4)
                assert np.isclose(st.cap_width, sec["cap_width"] * 1e3, atol=1e-4)
            notch = st.cap_notch(True, 0.0)
            P, T, N = st.cap_frame(True)
            depth = np.ptp((notch - P) @ N)
            width = np.ptp((notch - P) @ T)
            assert np.isclose(depth, st.stack) and np.isclose(width, st.cap_width)
            # The skin's inside at the spar is the model's, to the slope's second order
            assert np.isclose(P[1], (sec["z_cap_top"] + sec["stack"] / 2) * 1e3, atol=0.01)


def test_web_has_no_sliver_of_a_piece():
    """At any span: with joints at set places, some webs ended a rounding error past one, which made a last piece of no length, and the drawing of its heights failed (the small wing A, 2026-12-30)."""
    p0 = load("A_strip")
    for shorter in (0.086, 0.088, 0.090):
        p = dict(p0, span=p0["span"] * (1 - shorter))
        lengths = [np.ptp(q.outline[:, 0]) for q in b.parts(p) if q.group == "web" and isinstance(q, FlatPart)]
        assert min(lengths) > b.WEB_PIECE_MAX / 2, (shorter, lengths)


def test_nose_is_the_outer_section_less_the_sheet():
    """The rib nose's top and bottom edges lie the D-box sheet inside the outer section (within 0.01 mm), and the carbon on them deeper
    where that lies in them; and every rib piece lies inside the section."""
    for name in ("A_strip", "A1_strip"):
        p = load(name)
        for r in b._build(p)["extra"]["ribs"][::3]:
            st = r["station"]
            nose = b._unturn(r["pieces"]["nose"], st.t, st.x_spar, st.xs)
            _, x_seat = st.le_square()
            edge = nose[(nose[:, 0] > x_seat + 0.2) & (nose[:, 0] < st.xs - st.cap_width / 2 - 0.2)]
            dist = _distance_to_polyline(edge, st.contour)
            assert len(edge) > 20 and dist.min() > st.t_skin - 0.01 and dist.max() < st.t_skin + st.t_rc + 0.01, (name, r["y"], dist.min(), dist.max())
            for piece in r["pieces"].values():
                assert _inside(b._unturn(piece, st.t, st.x_spar, st.xs), st.contour, 1e-3).all()


def _overlap(a, c):
    f = b._bool("intersect", b._face(a), b._face(c))
    return sum(abs(b._area(o)) for o in b._outlines(f)) if f.Faces() else 0.0


def test_section_layers_do_not_cross(design):
    name, p, parts = design
    known = b.conflicts(p)
    ys = b.rib_stations(p) if p["wing_construction"] in ("A", "A'", "H") else np.linspace(0, p["span"] / 2e-3, 5)
    for y in (ys[0], ys[len(ys) // 2], ys[-1]):
        if any(abs(y - yc) < 60 and what == "spar caps overlap" for yc, what, _ in known):
            continue
        layers = b.section_layers(p, y)
        st = b.station(p, y)
        outer = st.to_half(st.contour)
        for i, (g, _, poly) in enumerate(layers):
            assert b._simple(poly) and abs(b._area(poly)) > 0, (name, y, g)
            if g in ("spar_cap", "web", "rib", "riblet", "rib_cap", "le_strip", "dbox", "brace"):
                assert _inside(poly, outer, 0.01).all(), (name, y, g)
            for g2, _, poly2 in layers[i + 1:]:
                if "film" in (g, g2):
                    continue
                assert _overlap(poly, poly2) < 0.01, (name, y, g, g2)


def test_known_conflicts():
    """The A_strip stand-in's tilted caps cross near the tip, where its model leaves them 0.05 mm (see conflicts)."""
    found = b.conflicts(load("A_strip"))
    assert found and all(y > 800 for y, what, _ in found if what == "spar caps overlap")
    assert not [c for c in b.conflicts(load("H_strip")) if c[1] == "spar caps overlap"]


def test_mass_check(design):
    name, p, parts = design
    rows = {g: (c, m) for g, c, m in b.mass_check(p)}
    # Both weigh a swept member by its own length (`constructions.wing_structure`)
    for g in ("spar_cap", "web", "le_strip", "te_strip", "film"):
        if g in rows:
            cad, model = rows[g]  # The web's: the brace in its place at the root, a wider wedge in its place outboard
            assert abs(cad / model - 1) < (0.15 if g == "web" else 0.02), (name, g, cad, model)
    if "dbox" in rows:  # The model's D-box ends at the spar line, the sheet at the caps' aft edge
        cad, model = rows["dbox"]
        assert 0 < cad / model - 1 < 0.05, (name, cad, model)
    # Discrete against continuous, the ribs counted as the CAD has them, the root and the tip both: within 35% (the
    # model's ribs are solid out to the surface, where the sheet and the caps lie over a thin one's)
    half = p["span"] / 2
    for g in ("rib", "riblet", "rib_cap"):
        if g in rows:
            cad, model = rows[g]
            if g == "rib_cap" and p["wing_construction"] != "H":  # What carries them past the spar is not in the model
                past = sum(np.ptp(seg[:, 0]) for r in b._build(p)["extra"]["ribs"] for seg, _, _ in [(s[s[:, 0] < r["body"]["x_rib_caps"]], t, n) for s, t, n in r["body"]["joint"]])
                cad -= past * 2 * np.prod(q_section(parts)) * 1e-9 * b.hw.carbon_density
            ribs = len(b.rib_stations(p)) / (half / p["rib_spacing"]) if g != "riblet" else 1
            assert abs(cad / (model * ribs) - 1) < 0.35, (name, g, cad, model)  # The root rib is open over the brace too


@pytest.mark.parametrize("name", ["A_strip", "A1_strip", "tip", "stock", "thin"])
def test_riblets_hold_both_sheets(name):
    """At each riblet station one riblet, in one piece from the D-box's top sheet to its bottom sheet and from the leading-edge strip to the web, or to the caps where there is none;
    clear of the spar caps, its grain along the chord; its hole, where the nose is deep enough for one, leaves `riblet_depth` of balsa above and below, and twice that ahead and behind."""
    p = DESIGNS[name]()
    riblets = [q for q in b.parts(p) if q.group == "riblet"]
    n = b.riblets_per_bay(p) * (len(b.rib_stations(p)) - 1)
    assert n > 0 and [q.name for q in riblets] == [f"riblet_{k:03d}" for k in range(n)]
    web_to, brace = b.web_span(p)[1], b._brace(p)
    for q, y in list(zip(riblets, b.riblet_stations(p)))[::-3]:
        assert np.isclose(q.placement[1, 3] - q.thickness / 2, y)
        st = b.station(p, y)
        rim = st.sv.riblet_depth * 1e3
        pts, seat = b._unturn(q.outline, st.t, st.x_spar, st.xs), st.le_square()[1]
        assert pts[:, 0].min() == pytest.approx(seat, abs=0.02)
        behind = b._brace_way(p, brace, y)[0] if y < brace["y1"] else -st.t_web / 2
        assert pts[:, 0].max() == pytest.approx(st.x_cap_front if y > web_to else st.xs + behind, abs=0.02)
        x = np.linspace(seat + 0.3, st.x_cap_front - 0.3, 25)
        ring = np.vstack([pts, pts[:1]])
        for surface in (st.z_upper, st.z_lower):  # Its edges on the insides of both sheets
            assert _distance_to_polyline(np.stack([x, surface(st.t_skin, x)], axis=1), ring).max() < 0.02, q.name
        assert _inside(pts, st.contour, 1e-3).all() and b._simple(q.outline)
        for cap in (*st.cap_layer_polygons(True), *st.cap_layer_polygons(False)):
            assert _overlap(pts, cap) < 0.01, q.name
        assert q.grain == pytest.approx((np.cos(st.t), -np.sin(st.t)))
        deep = (st.z_upper(st.t_skin, x) - st.z_lower(st.t_skin, x)).max()
        assert not q.holes or deep > 2 * rim
        for hole in q.holes:
            h = b._unturn(hole, st.t, st.x_spar, st.xs)
            assert b._area(h) < 0 and _inside(h, pts, 1e-6).all() and _distance_to_polyline(h, ring).min() > rim - 0.03, q.name
            assert h[:, 0].min() >= seat + 2 * rim - 0.01 and h[:, 0].max() <= st.x_cap_front - 2 * rim + 0.01 and np.ptp(h[:, 0]) >= b.RIBLET_HOLE
        assert b.solid_of(q).Volume() == pytest.approx(q.area() * q.thickness) and len(b.solid_of(q).Solids()) == 1
    if name == "thin":  # The final design: holes inboard, none near the tip
        assert riblets[0].holes and not riblets[-1].holes


@pytest.mark.parametrize("name", ["A_strip", "A1_strip", "H_strip", "stock", "thin"])
def test_root_ribs_edges_strips_and_film_lie_flat_on_each_other(name):
    """The root rib stands in the plane of symmetry, and the wing's surface leans against it by the dihedral: its edges are beveled by that, top and bottom, so that at
    both of its faces they are as far under the surface as its strip is thick, and the strip and the film lie flat on them, all within 0.03 mm."""
    from feather.cad import assembly, jig

    p = DESIGNS[name]()
    parts, st, g = {q.name: q for q in b.parts(p)}, b.station(p, 0.0), np.radians(p["wing_dihedral"])
    rib = parts["rib_00_tail"]
    out = np.array([0.0, np.cos(g), -np.sin(g)])  # Square to the rib, outboard
    solid = assembly.part_shape(rib)
    assert solid.isValid() and solid.Volume() == pytest.approx(rib.area() * rib.thickness)
    corners = np.array([v.toTuple() for v in solid.Vertices()])
    off = corners @ out
    assert np.all((np.abs(off) < 1e-6) | (np.abs(off - st.t_rib) < 1e-6)) and np.ptp(off) > 1
    low, high = b._build(p)["extra"]["ribs"][0]["body"]["x_rib_caps"] + b.JOINT_RAMP + 1, st.x_te - b.RIB_CAP_SCARF - 1

    def under(points, side):  # How far under the surface, square to it [mm]: as the half's sections have it, whatever their y
        q = b._unturn(points[:, [0, 2]], st.t, st.x_spar, st.xs)
        on = np.stack([q[:, 0], np.interp(q[:, 0], *st.inset(0.0)[0 if side == "top" else 1].T)], axis=1)
        return (on - q)[:, 1] * (1 if side == "top" else -1) * np.cos(np.arctan([st.slope(0.0, x, side == "top") for x in q[:, 0]])), q[:, 0]

    for face in (0.0, st.t_rib):
        d_top, x = under(corners[np.abs(off - face) < 1e-6], "top")
        k = (d_top < 1.0) & (x > low) & (x < high)
        assert k.sum() > 3 and np.abs(d_top[k] - st.t_rc).max() < 0.03
    for side in ("top", "bottom"):  # The strips: four corners across, the outer two in the surface, the inner two on the rib
        rings, _ = assembly.stock_rings(parts[f"rib_cap_00_{side}"])
        for a in range(4):
            depth, x = under(rings[:, a], side)
            k = (x > low) & (x < high)
            assert k.sum() > 2 and np.minimum(np.abs(depth[k]), np.abs(depth[k] - st.t_rc)).max() < 0.03, side
        middle = (rings.mean(axis=1) @ out)[1:-1]
        assert np.abs(middle - st.t_rib / 2).max() < 0.05  # Along the middle of the edge
        strip = assembly.part_shape(parts[f"rib_cap_00_{side}"])
        assert strip.intersect(assembly.part_shape(rib)).Volume() < 0.02 * strip.Volume()
    film = np.array(parts["film_top"].formed[0])  # From the plane of symmetry
    assert np.abs(under(film, "top")[0]).max() < 0.03 and np.abs(film @ out).max() < 1e-6
    # Cut square with room for both faces, and nothing to spare
    cut = rib.as_cut()
    lower = np.asarray(rib.outline) + rib.slant
    for outline in (rib.outline, lower):
        assert _inside(np.asarray(outline), cut.outline, 1e-6).all()
    assert b._simple(cut.outline) and cut.area() - rib.area() == pytest.approx(rib.slant[1] * np.ptp(rib.outline[:, 0]), rel=0.02)
    bend = b.root_strip(p)
    assert bend["bow"] < 1.5 and b.hw.ultimate_factor * bend["stress"] < 0.2 * b.hw.carbon_compressive_strength and bend["force"] < 0.05
    # The guide's face touches the hollow of the lower edge all along
    x = np.linspace(low, high, 30)
    z = np.polynomial.Polynomial.fit(x, st.z_lower(0.0, x), 4)
    assert 1 / np.abs(z.deriv(2)(x)).max() > jig.BEVEL_CROWN


def test_the_other_ribs_need_no_bevel():
    """Away from the root the surface leans against the ribs, and they against the strips along the span, by the taper and the sweep alone: cut square, they are off by less than the glue fills."""
    p, t = thin(), b.station(thin(), 0.0).t_rib
    y = b.rib_stations(p)
    for a, c in zip(y[:-1], y[1:]):
        one, two = b.station(p, a), b.station(p, c)
        for side in (0, 1):
            u = np.linspace(0.02, 0.97, 80)
            f = (one.z_upper, two.z_upper) if side == 0 else (one.z_lower, two.z_lower)
            q, r = one.to_half(np.stack([u * one.c, f[0](0.0, u * one.c)], 1)), two.to_half(np.stack([u * two.c, f[1](0.0, u * two.c)], 1))
            lean = ((r - q)[:, 1] - np.gradient(q[:, 1], q[:, 0]) * (r - q)[:, 0]) / (c - a)
            assert np.abs(lean).max() * t < 0.15
        ends = [(s.to_half([0.0, 0.0])[0], s.x_spar, s.to_half([s.c, 0.0])[0]) for s in (one, two)]
        assert np.abs(np.subtract(*ends) / (c - a)).max() * t / 2 < 0.2  # Either side of a rib's middle, at the leading edge, the web and the trailing edge


def test_whole_riblets_and_bays():
    """A design of whole bays and riblets (`design.Settings.rib_bays`, `riblets_per_bay`) is built with that many, and
    the model's mats count as many of each."""
    p = load("A_strip")
    half = p["span"] / 2
    for bays in range(1, 25):
        for n in range(12):
            q = dict(p, rib_spacing=half / bays, riblet_spacing=half / bays / (n + 1))
            assert (len(b.rib_stations(q)) - 1, b.riblets_per_bay(q)) == (bays, n)

    def pieces(bays, n):  # Of the ribs' sheet, and of the riblets', the web's too
        q = dict(p, rib_spacing=half / bays, riblet_spacing=half / bays / (n + 1))
        eta = geo.wing_stations(q)
        packed = C.cricut_mats_packed(eta, geo.wing_chords(q), half, geo.wing_airfoil_at(q, eta), C.settings_of(q), C.variables_of(q))
        return packed[C.settings_of(q).rib_sheet][0] + packed[C.settings_of(q).riblet_sheet][0]

    for bays, n in ((3, 6), (4, 6), (7, 4)):  # Both halves
        assert pieces(bays, n) - pieces(1, 0) == 2 * (bays - 1) + 2 * n * bays


@pytest.mark.parametrize("name", ["thin", "A_strip"])
def test_sheets_patterns_are_true(name):
    """A D-box sheet's flat pattern has the surface's own size in every direction, its planform's bends and its twist included: the lengths of its edges, across it from corner to corner, and its area,
    which a pattern sheared out of true has not (one of a half in one length was 0.5% off, and 6 mm at its tip, 2027-01-02). Each sheet is in one length where a sheet as sold is long enough, its grain along the spar."""
    p = DESIGNS[name]()
    half = p["span"] / 2 * 1e3
    for side in ("upper", "lower"):
        ys = b._sheet_stations(p, 0.0, half)
        rows, _ = b._sheet_rows(p, ys, side, "dbox")
        flat = b._settle(rows, b._unfold(rows))
        for (i, j), (k, m) in (((0, 0), (-1, 0)), ((0, -1), (-1, -1)), ((0, 0), (len(ys) // 2, -1)), ((len(ys) // 2, 0), (-1, -1)), ((0, -1), (len(ys) // 2, 0))):
            # By the straight lines on the pattern, which are the shortest ways on the surface: no shorter than the chord in space, and of a sheet so little curved along them hardly longer
            d3, d2 = np.linalg.norm(rows[i][j] - rows[k][m]), np.linalg.norm(flat[i][j] - flat[k][m])
            assert -0.1 < d2 - d3 < (0.5 if j == m else 3.0), (side, i, j, k, m)
        quads = [(a[:-1], a[1:], c[1:], c[:-1]) for a, c in zip(rows[:-1], rows[1:])]
        area = sum(np.linalg.norm(np.cross(s - q, t - r_), axis=1).sum() / 2 for q, r_, s, t in quads)
        outline, _, _ = b._develop(p, 0.0, half, side, "dbox")
        assert b._area(outline) == pytest.approx(area, rel=3e-4)
    sheets = [q for q in b.parts(p) if q.group == "dbox"]
    assert len(sheets) == 2 * int(np.ceil(half / 900)) and all(np.all(np.ptp(q.outline, axis=0) < [914, 101.6]) and q.grain == (1.0, 0.0) for q in sheets)


def test_glass_on_the_sheets():
    """The glass covers its sheet from the root to its rib, outside the airfoil by its thickness, its threads at 45 deg to the sheet's grain; its pattern is the sheet's own with a margin to trim off, but for the
    outer end, which is cut to length. What the build weighs follows from those areas; no dope goes under it; and without it nothing is drawn."""
    p, bare = glassed(), {q.name: q for q in b.parts(thin())}
    parts, y_end = {q.name: q for q in b.parts(p)}, b.rib_stations(p)[6]
    for k, (face, side) in enumerate((("top", "upper"), ("bottom", "lower"))):
        ply, sheet = parts[f"dbox_ply_{face}"], parts[f"dbox_{face}_0"]
        assert abs(b._area(sheet.outline) - b._area(bare[sheet.name].outline)) < (10 if face == "top" else 1e-3) and ply.grain[0] == ply.grain[1]  # (The brace, and the tongue over it, are a little longer)
        solid = b.solid_of(replace(ply, cut_by=None))
        net = ply.marks[0][:-1]
        assert solid.isValid() and solid.Volume() == pytest.approx(ply.area() * ply.mean_thickness, rel=0.01) and solid.Volume() == pytest.approx(b._area(net) * ply.thickness, rel=0.01)
        for at in (10.0, 300.0):  # On it, not in it
            on, glass = ([q for g, _, q in b.section_layers(p, at) if g == group][k] for group in ("dbox", "dbox_ply"))
            assert _overlap(on, glass) < 0.02 and np.all(_distance_to_polyline(glass, np.vstack([on, on[:1]])) < 1.2 * ply.thickness)
        y = [v.Y for v in solid.Vertices()]
        assert max(y) == pytest.approx(y_end) and min(y) < 2.5  # (Canted at the root)
        rows, _ = b._sheet_rows(p, b._sheet_stations(p, 0.0, y_end), side, "dbox")
        quads = [(a[:-1], a[1:], c[1:], c[:-1]) for a, c in zip(rows[:-1], rows[1:])]
        assert b._area(net) == pytest.approx(sum(np.linalg.norm(np.cross(s - q, t - r), axis=1).sum() / 2 for q, r, s, t in quads), rel=3e-4)
        off = _distance_to_polyline(ply.outline, ply.marks[0])
        assert off.max() < 1.8 * b.GLASS_MARGIN and np.sum(off < 0.01) == 0 and np.ptp(ply.outline[:, 0]) - np.ptp(net[:, 0]) < 2.5 * b.GLASS_MARGIN
        # Seen from inside the wing, root on the left: the spar's edge, the straight one, is above on the top sheet's and below on the bottom one's
        ends = [net[np.abs(net[:, 0] - u) < 25, 1] for u in (100.0, 500.0)]
        straight, slanted = ((v.max(), v.min()) if face == "top" else (v.min(), v.max()) for v in ends)
        assert abs(ends[0].max() - ends[1].max() if face == "top" else ends[0].min() - ends[1].min()) < 0.3 < abs(straight[1] - slanted[1])
        far = net[np.argsort(net[:, 0])[-1]]
        assert ply.outline[:, 0].max() - far[0] < 3.0  # No cloth beyond the rib but for the slant of its end
        assert _inside(net, ply.outline, 0.02).all()
    budget = b.glass_budget(p)
    assert [q["face"] for q in budget] == ["top", "bottom"] and all(q["end"] == 6 and q["cloth"] < q["gain"] < q["most"] < q["wet"] * 1.05 and q["resin"] > q["wet"] - q["cloth"] for q in budget)
    grown = 2 * sum(q["gain"] for q in budget)
    dbox, was = (next(row for row in b.mass_check(q) if row[0] == "dbox") for q in (p, thin()))
    assert 1e3 * (dbox[1] - was[1]) == pytest.approx(grown - 1e3 * (b.sealer_mass(thin()) - b.sealer_mass(p)), rel=0.01) and 1e3 * (dbox[2] - was[2]) == pytest.approx(grown, rel=0.12)
    assert {q.name for q in b.parts(glassed("top"))} - set(bare) == {"dbox_ply_top"} and {q.name for q in b.parts(glassed("both", 0))} == set(bare)
    assert [sum(g == "dbox_ply" for g, _, _ in b.section_layers(p, y)) for y in (50.0, y_end + 20)] == [2, 0]


def test_the_board_is_clear_of_every_rib():
    p = changed()
    low = min(q.outline[:, 1].min() * q.placement[2, 1] for q in b.parts(p) if q.group == "rib")  # (The root's v is z / cos(dihedral))
    assert low - b.board_z(p) == pytest.approx(b.BOARD_ROOM, abs=0.3)  # (The root's nose, lower, is not cut)


@pytest.mark.parametrize("name", ["A_strip", "H_strip", "stock", "changed", "tip"])
def test_rib_caps_reach_the_trailing_edge_strip(name):
    """Each rib's caps run on to the trailing-edge strip and lap it where the section has room over it (else they butt
    on its edge, as the bottom one does ahead of a splice, and every bottom one of an open bottom, whose rib ends deeper than the strip), touching it (0.03 mm) without cutting into it, their ends no thicker than the section leaves; and the balsa between them ends where they meet, or at the strip."""
    p = DESIGNS[name]()
    te_w = b.hw.cap_stocks[C.settings_of(p).te_strip]["width"] * 1e3
    for r in b._build(p)["extra"]["ribs"]:
        st, body = r["station"], r["body"]
        strip = st.te_strip_polygon()
        for upper in (True, False):
            laps = upper or st.sv.bottom_covered and not r["spliced"]
            assert r["spliced"] == (r["index"] in [q["rib"] for q in b.te_splices(p)])
            seg, t, n = st.rib_cap(upper, body["x_rib_caps"], body["x_tail_end"], laps)
            inner = seg - n * t[:, None]
            x = st.x_te + 0.2 * te_w
            (m, e, _), z = st.te_strip(), (st.z_upper if upper else st.z_lower)(0.0, x)
            over = abs(z - (m[1] + (x - m[0]) * e[1] / e[0])) * e[0] - st.te_h / 2  # The section's room over the strip there
            assert seg[-1, 0] >= (x - 0.01 if over > 0.03 and laps else st.x_te - 1e-6), (r["y"], upper, over)  # Lapped on it, or to it
            assert np.isclose(t[seg[:, 0] <= body["x_rib_caps"] + 1.0].max(), st.t_rc)
            lap = seg[:, 0] >= st.x_te + 0.2  # Past the strip's front corners, which its slope moves
            over = inner[lap]
            gap = _distance_to_polyline(over, strip[[2, 3]] if upper else strip[[0, 1]])
            room = st.t_rc - t[lap]  # A cap thinner than the room over the strip leaves glue there
            assert np.all((gap < 0.03) | (room < 1e-9)), (r["y"], upper, gap.max())
            assert _overlap(np.vstack([seg, inner[::-1]]), strip) < 0.01
    ribs = {q.name: q for q in b.parts(p) if q.group == "rib_cap"}
    assert all(q.heights is not None and np.isclose(q.heights.max(), q.section[1]) for q in ribs.values())


@pytest.mark.parametrize("name", ["A_strip", "A1_strip", "changed", "stock", "gentle"])
def test_rib_caps_run_on_past_the_spar(name):
    """Carbon from each tail to its nose, top and bottom: the top cap in one length from the trailing-edge strip nearly to the leading-edge
    strip, and the bottom one as far; both against the outside of the spar
    cap all across it, inside the section, no steeper than 1:20 to the surface, and clear of the balsa."""
    p = d.load_params(Path(__file__).parent / "data/A_gentle_small.json") if name == "gentle" else DESIGNS[name]()
    parts = {q.name: q for q in b.parts(p)}
    for r in b._build(p)["extra"]["ribs"]:
        i, st = r["index"], r["station"]
        strips = {side: carbon for side, carbon in b._carbon(r)}
        for side, (seg, _, _) in strips.items():
            assert np.isclose(seg[-1, 0], st.rib_cap(side == "top", r["body"]["x_rib_caps"], r["body"]["x_tail_end"], side == "top" or not r["spliced"])[0][-1, 0])
        for side, (seg, t, n) in strips.items():
            inner = seg - n * t[:, None]
            ahead = st.le_square()[1] + 4 if i else st.x_cap_front - b.ROOT_STRIP + 0.1  # The root's end on the wing mount's block
            assert seg[0, 0] < ahead and np.all(np.diff(seg[:, 0]) > 0) and np.diff(seg[:, 0]).max() < 6
            assert _inside(seg, st.contour, 0.01).all()
            P, T, N = st.cap_frame(side == "top")
            on = (inner[:, 0] > st.x_cap_front) & (inner[:, 0] < st.x_cap_aft)
            assert on.sum() > 1 and np.abs((inner[on] - P) @ N).max() < 0.03  # The surface's curve over a flat cap
            x = np.arange(seg[0, 0], min(seg[-1, 0], st.x_te - 4), 1.0)
            depth = _distance_to_polyline(np.stack([x, np.interp(x, seg[:, 0], seg[:, 1])], axis=1), st.contour)
            assert np.abs(np.diff(depth)).max() < 0.05
            for piece in r["pieces"].values():
                assert _overlap(st.to_half(np.vstack([seg, inner[::-1]])), piece) < 0.02, (i, side)
        assert {n for n in parts if n.startswith(f"rib_cap_{i:02d}")} == {f"rib_cap_{i:02d}_top", f"rib_cap_{i:02d}_bottom"}  # Each in one length


@pytest.mark.parametrize("name", ["A_strip", "A_rod", "H_strip", "B_xps", "stock", "thin"])
def test_brace_carries_the_root_by_its_bond_and_its_bending(name):
    """The dihedral brace: at the root's ultimate moment its plate and its glue to each cap hold, by areas and moments
    counted here afresh; or, where no flat plate can, its label says so. Its outline lies on both caps."""
    p = DESIGNS[name]()
    brace = b._brace(p)
    (part,) = [q for q in b.parts(p) if q.name == "dihedral_brace"]
    root = b.station(p, 0.0)
    lever = (root.h_web + root.stack) * 1e-3
    force = brace["moment"] / lever
    # The overlap in plan of the plate's edge and a cap, as polygons
    y = np.array([brace["y0"], brace["y1"]])
    x = np.array([b.station(p, v).x_spar for v in y])
    w, t = root.cap_width / 2, brace["thickness"] / 2
    cap = b._ccw(np.array([[y[0], x[0] - w], [y[1], x[1] - w], [y[1], x[1] + w], [y[0], x[0] + w]]))
    x_b = brace["x"] - brace["forward"] * y  # It leans forward, so that where the dihedral takes it higher it stands further ahead
    plate = b._ccw(np.array([[y[0], x_b[0] - t], [y[1], x_b[1] - t], [y[1], x_b[1] + t], [y[0], x_b[0] + t]]))
    area = _overlap(cap, plate)
    assert area == pytest.approx(brace["bond_area"], rel=0.02)
    margin = b.BRACE_BOND_STRENGTH * area * 1e-6 / (b.FITTING_FACTOR * force)
    assert margin == pytest.approx(brace["bond_margin"], rel=0.02)
    # Its section at the middle, between the caps there, as a rectangle square to its lean: its deeper corners touch
    xs = np.array([brace["x"] - t, brace["x"] + t]) - root.x_spar + root.xs
    across = brace["lean"] * np.array([-t, t])
    depth = (np.min(root.stack_inner(True, xs) - across) - np.max(root.stack_inner(False, xs) - across) - 2 * b.BRACE_GLUE) / np.hypot(1, brace["lean"])
    assert depth == pytest.approx(brace["height"], abs=0.08)  # What its top and bottom stand ahead and behind takes a little more
    assert np.ptp(np.degrees([np.arctan(brace["lean"]), *(np.arctan(np.diff(root.stack_inner(up, xs)) / (2 * t))[0] for up in (True, False))])) < 12
    assert brace["plate_margin"] == pytest.approx(b.BRACE_STRENGTH / (b.FITTING_FACTOR * brace["stress"]))  # The fitting's factor on the plate as on the glue
    gap = (root.stack_inner(True, xs.mean()) - root.stack_inner(False, xs.mean()) - brace["height"] * np.hypot(1, brace["lean"])) / 2
    assert b.brace_gap(p) == pytest.approx(gap, abs=0.05) and b.brace_gap(p) > b.BRACE_GLUE  # The glue, on the mean of each edge
    trial = b.brace_trial_depth(p) * 1e-3  # A trial joint's plate, square-edged, is as deep
    assert 6 * brace["moment"] / (brace["thickness"] * 1e-3 * trial**2) == pytest.approx(brace["stress"])
    lower, higher = sorted([brace["plate_margin"], brace["bond_margin"]])
    assert part.label.index(f"margin {lower:.2f}") <= part.label.index(f"margin {higher:.2f}")
    if margin >= b.BRACE_BOND_MARGIN - 0.02 and brace["plate_margin"] >= b.BRACE_MARGIN:
        assert "TOO WEAK" not in part.label
    else:
        assert "TOO WEAK" in part.label
    assert f"margin {brace['bond_margin']:.2f}" in part.label
    assert part.mass() < b.hw.wing_joint_mass[p["wing_construction"]]  # With the glue and the tips' to come
    if name in ("A_strip", "stock"):
        assert margin > 1.48


@pytest.mark.parametrize("name, bays, span", [("A_h1_b4_x", None, None), ("A1_h1_b5_thincaps", None, None), ("H_h1_b5_x", None, None),
                                              ("A_h1_b4_x", 6, 1.35), ("feather", None, None), ("A_gentle_small", None, None), ("H_h1_b5_x", 5, 1.55)])
def test_each_half_slides_onto_the_brace(name, bays, span):
    """The filed brace enters each half along its spar caps, all the way home, past the caps, web, root rib, sheets and rib
    caps; square to the root, a swept wing's would jam. Its bond has its margin, and the joint's mass its allowance."""
    cq = pytest.importorskip("cadquery")
    from feather.cad import assembly

    p = thin() if name == "feather" else d.load_params(Path(__file__).resolve().parent / "data" / f"{name}.json")
    if bays is not None:
        p.update(span=span, rib_spacing=span / 2 / bays)
        p["riblet_spacing"] = p["rib_spacing"] / max(1, round(p["rib_spacing"] / 0.04))
    brace = b._brace(p)
    (part,) = [q for q in b.parts(p) if q.name == "dihedral_brace"]
    assert brace["bond_margin"] >= 1.5 and brace["plate_margin"] >= 1.25 and "TOO WEAK" not in part.label
    assert part.mass() + 4 * brace["bond_area"] * 0.2 * 1.2e-9 < (0.7 if name == "feather" else 1.0) * b.hw.wing_joint_mass[p["wing_construction"]]  # 0.2 mm of epoxy; the rest for the tips (the older wings', planned with lighter carbon, nearly fill it)
    plate = assembly.part_shape(part)
    assert plate.isValid() and plate.Volume() == pytest.approx(part.area() * part.thickness)  # Its edges square
    near = [q for q in b.parts(p) if q.group in ("spar_cap", "web", "dbox", "rib", "rib_cap", "riblet", "le_strip") or q.name == "root_gusset"]
    obstacles = {n: s for q in near for n, s in assembly.placed(p, q) if s.BoundingBox().ymin < 60 and s.BoundingBox().ymax > -60}
    g = np.radians(p["wing_dihedral"])

    def worst(way, side):
        x, y, z = way
        way = np.array([x, side * (y * np.cos(g) - z * np.sin(g)), y * np.sin(g) + z * np.cos(g)])
        half = [s for n, s in obstacles.items() if n.endswith("_mirror") == (side < 0)]
        return max(plate.translate(cq.Vector(*(-way * k))).intersect(s).Volume() for k in (0.0, 0.5, 2.0, 5.0, 10.0, 15.0, brace["y1"]) for s in half)

    for side in (1, -1):
        assert worst(b.slide_direction(p), side) < 0.05  # mm^3
    if name == "A1_h1_b5_thincaps" and bays is None:
        assert worst((0.0, 1.0, 0.0), -1) > 0.5  # As it was drawn before


def _varied(name, bays, span):
    p = d.load_params(Path(__file__).resolve().parent / "data" / f"{name}.json")
    p.update(span=span, rib_spacing=span / 2 / bays)
    return dict(p, riblet_spacing=p["rib_spacing"] / max(1, round(p["rib_spacing"] / 0.04)))


def _feather(shape):
    """The final design, or that with a planform straight from root to tip, or one that turns at every rib."""
    p = d.load_params(Path(__file__).resolve().parents[1] / "designs" / "feather.json")
    eta, chords = np.asarray(p["wing_station_eta"]), np.asarray(p["wing_chords"])
    if shape == "straight":
        p.update(wing_chords=np.interp(eta, [0, 1], chords[[0, -1]]), wing_twists=np.interp(eta, [0, 1], np.asarray(p["wing_twists"])[[0, -1]]))
    elif shape == "round":
        p.update(wing_chords=chords[0] * np.sqrt(1 - 0.75 * eta**2))
    return p


@pytest.mark.parametrize("shape, lasts", [("saved", None), ("straight", "tip"), ("round", "every")])
def test_trailing_edge_strip_runs_on_where_it_springs_into_place(shape, lasts):
    """No joint where the edge runs straight on, one where it turns; what springing a strip through one rib asks of it, by the beam of two spans; no length
    longer than it is sold, and no more of them than that takes."""
    from feather.cad import bom, jig

    p = _feather(shape)
    runs = b.te_runs(p)
    path, ups = b._te_path(p)
    assert [q["first"] for q in runs] == [0] + [q["last"] for q in runs[:-1]] and runs[-1]["last"] == len(path) - 1
    turn = lambda i: np.degrees(np.arccos(np.clip(np.dot(*(v[:2] / np.linalg.norm(v[:2]) for v in np.diff(path[i - 1:i + 2], axis=0))), -1, 1)))  # noqa: E731
    joints = [q["last"] for q in runs[:-1]]
    if lasts is None:  # (The saved design's shape moves with each solve)
        assert all(i in joints for i in range(1, len(path) - 1) if turn(i) > 1.5) and not any(i in joints for i in range(1, len(path) - 1) if turn(i) < 0.1)
    else:
        assert [q["last"] for q in runs] == list(range(1, len(path)) if lasts == "every" else [len(path) - 1])
    assert [q["rib"] for q in b.te_splices(p)] == joints
    spring, te = b._te_spring(p), b.hw.cap_stocks[C.settings_of(p).te_strip]
    w, h, E = te["width"] * 1e3, te["height"] * 1e3, b.hw.carbon_youngs_modulus / 1e6
    for i in range(1, len(path) - 1):
        got = spring(i - 1, i + 1)
        bays = np.linalg.norm(np.diff(path[i - 1:i + 2], axis=0), axis=1)
        off = path[i] - (path[i - 1] * bays[1] + path[i + 1] * bays[0]) / sum(bays)
        edge = np.linalg.norm(off - ups[i] * (off @ ups[i]))
        moment = 3 * E * h * w**3 / 12 * edge / (bays[0] * bays[1])  # Of a beam of two spans whose middle support stands off by `edge`
        pops = np.pi / max(bays) * np.sqrt(E * w * h**3 / 12 * b.hw.spar_shear_modulus / 1e6 * w * h**3 / 3 * (1 - 0.63 * h / w))
        assert 0.5 * moment / pops < got["sideways"] <= 1.001 * moment / pops  # Less: the ribs' tails give way
        assert got["twist"] * jig.TWIST[0] <= np.degrees(np.linalg.norm(off) / (0.3 * path[i, 0])) * 3  # No tail moves farther than the strip is off
        assert (max(got["sideways"], got["twist"], got["strength"]) <= 1) or i in joints
    p = dict(p, span=2.9, rib_spacing=1.45 / 5)
    assert all(q["length"] <= bom.CARBON_LENGTH for q in b.te_runs(p))
    if shape == "straight":
        assert len(b.te_runs(p)) == 2


@pytest.mark.parametrize("shape", ["saved", "straight"])
def test_a_length_through_ribs_is_one_solid(shape):
    """A length that runs on through a rib is one piece with no gap in it; the bottom cap ends with the rib there, under the length's front edge, clear of it."""
    pytest.importorskip("cadquery")
    from feather.cad import assembly

    p = _feather(shape)
    parts = {q.name: q for q in b.parts(p)}
    te = b.hw.cap_stocks[C.settings_of(p).te_strip]
    for k, run in enumerate(b.te_runs(p)):
        part = parts[f"te_strip_{k + 1}"]
        solid = assembly.part_shape(part)
        assert solid.isValid() and len(solid.Solids()) == 1 and solid.Volume() == pytest.approx(run["length"] * te["area"] * 1e6, rel=2e-3)
        assert part.length() == pytest.approx(run["length"])
        for i in range(run["first"] + 1, run["last"]):
            assert solid.isInside(tuple(part.path[i - run["first"]]), 1e-4)
            cap = parts[f"rib_cap_{i:02d}_bottom"]
            assert cap.path[-1, 0] == pytest.approx(part.path[i - run["first"], 0] - te["width"] * 5e2, abs=0.15) and f"te_splice_{i:02d}" not in parts
            assert solid.distance(assembly.part_shape(cap)) < 1.0 and solid.intersect(assembly.part_shape(cap)).Volume() < 1e-6
            top = assembly.part_shape(parts[f"rib_cap_{i:02d}_top"])
            assert solid.distance(top) < 0.05 and solid.intersect(top).Volume() < 0.05  # Which the top one laps
    assert sum(q.group == "te_strip" for q in parts.values()) == len(b.te_runs(p))


@pytest.mark.parametrize("name, bays, span", [("A_h1_b4_x", 4, 1.75), ("A_h1_b4_x", 5, 1.55), ("A_h1_b4_x", 6, 1.35), ("A1_h1_b5_thincaps", 5, 1.75), ("H_h1_b5_x", 5, 1.55)])
def test_trailing_edge_strip_is_straight_lengths_spliced_at_the_ribs(name, bays, span):
    """Straight lengths between the joints, meeting on the ribs along one mitre, with no gap and no overlap;
    a splice lies under each such joint, against both, and holds the moment there with its margins, counted here afresh."""
    pytest.importorskip("cadquery")
    from feather.cad import assembly

    p = _varied(name, bays, span)
    parts = {q.name: q for q in b.parts(p)}
    runs, path = b.te_runs(p), b._te_path(p)[0]
    strips, joints = [parts[f"te_strip_{k + 1}"] for k in range(len(runs))], [q["last"] for q in runs[:-1]]
    assert sum(q.group == "te_strip" for q in parts.values()) == len(runs) and len(joints) >= bays - 2
    assert all(np.allclose(q.path, path[run["first"]:run["last"] + 1]) for q, run in zip(strips, runs)) and np.allclose(path[1:, 1], b.rib_stations(p)[1:])
    shapes = {q.name: assembly.part_shape(q) for q in parts.values() if q.name.startswith("te_")}
    for a, c in zip(strips[:-1], strips[1:]):
        assert np.allclose(a.path[-1], c.path[0]) and np.allclose(a.ends[1], c.ends[0])
        assert shapes[a.name].isValid() and shapes[a.name].intersect(shapes[c.name]).Volume() < 1e-3
        ends = [np.array([v.toTuple() for v in shapes[q.name].Vertices()]) for q in (a, c)]
        near = [e[np.argsort(np.linalg.norm(e - a.path[-1], axis=1))[:4]] for e in ends]
        assert max(np.min(np.linalg.norm(near[1] - v, axis=1)) for v in near[0]) < 0.03  # The same cut, corner on corner
    te, section = b.hw.cap_stocks[C.settings_of(p).te_strip], C.wing_structure(p)["section"]
    modulus = te["height"] * te["width"] ** 2 / 6
    moment = section["films"] * section["film_tension"] * p["rib_spacing"] ** 2 / 12  # The model's pull, on a bay
    splices = b.te_splices(p)
    assert [q["rib"] for q in splices] == joints
    for n, q in enumerate(splices):
        lengths = np.linalg.norm(np.diff(path[q["rib"] - 1:q["rib"] + 2], axis=0), axis=1) / 1e3
        assert q["moment"] == pytest.approx(moment * (max(lengths) / p["rib_spacing"]) ** 2)
        load = q["moment"] * 1.5 * b.FITTING_FACTOR
        assert q["stress"] == pytest.approx(load / modulus) and q["margin"] > 2.0
        # The glue on one side: where the splice's half lies on the strip, a couple of shear about its middle
        w, half, arm = te["width"] * 1e3, np.radians(abs(q["turn"])) / 2, q["arm"]
        side = np.array([[0, -w / 2], [arm, -w / 2], [arm, w / 2], [0, w / 2]])
        turn = np.array([[np.cos(half), np.sin(half)], [-np.sin(half), np.cos(half)]])
        lap = _overlap(side, np.array([[-w, -w / 2], [2 * arm, -w / 2], [2 * arm, w / 2], [-w, w / 2]]) @ turn)
        assert lap > 0.6 * w * arm and q["bond_margin"] >= b.BRACE_BOND_MARGIN
        rough = load * 1e3 * np.hypot(arm, lap / arm) / 2 / (lap * (arm**2 + (lap / arm) ** 2) / 12)  # [MPa], of a rectangle as long and as large
        assert q["bond_stress"] / 1e6 == pytest.approx(rough, rel=0.25)
        splice = shapes[f"te_splice_{q['rib']:02d}"]
        for k in (n + 1, n + 2):  # Against both
            assert splice.distance(shapes[f"te_strip_{k}"]) < 0.02 and splice.intersect(shapes[f"te_strip_{k}"]).Volume() < 0.3
    assert "TOO WEAK" not in b.splice_note(p)


@pytest.mark.parametrize("name, bays, span", [("A_h1_b4_x", 4, 1.75), ("A_h1_b4_x", 6, 1.35), ("H_h1_b5_x", 5, 1.55)])
def test_root_ribs_tail_is_joined_to_the_spar(name, bays, span):
    """The root rib's tail reaches no cap, for the brace's way in; its gusset reaches the rib, the web and both caps (a glue line, 0.1 mm), keeps clear
    of the brace, and stays inside the wing's section."""
    pytest.importorskip("cadquery")
    from feather.cad import assembly

    p = _varied(name, bays, span)
    shapes = {n: s for q in b.parts(p) if q.name in ("root_gusset", "rib_00_tail", "web_00", "spar_cap_top_1", "spar_cap_bottom_1", "dihedral_brace")
              for n, s in assembly.placed(p, q)}
    gusset = shapes["root_gusset"]
    assert gusset.isValid()
    for other in ("rib_00_tail", "web_00", "spar_cap_top_1", "spar_cap_bottom_1"):
        assert gusset.distance(shapes[other]) < 0.1 and gusset.intersect(shapes[other]).Volume() < 0.1, other
    assert gusset.distance(shapes["dihedral_brace"]) > 0.03
    (part,) = [q for q in b.parts(p) if q.name == "root_gusset"]
    for u, v in part.outline:
        x, y, z = (part.placement @ [u, v, part.thickness / 2, 1.0])[:3]
        st = b.station(p, max(y, 0.0))
        assert _inside(b._unturn(np.array([[x, z]]), st.t, st.x_spar, st.xs), st.contour, 0.05).all()


def test_leading_edge_strip_says_where_to_crack_it():
    p = _varied("A_h1_b4_x", 4, 1.55)
    (strip,) = [q for q in b.parts(p) if q.name == "le_strip"]
    found = b.turns(strip)
    sharp = np.sqrt(16 * b.LE_GLUE * b.hw.balsa_bending_strength / 1.5 / (b.hw.balsa_youngs_modulus * strip.section[0]))
    steps = np.diff(strip.path, axis=0)
    turns = np.diff(np.arctan2(steps[:, 0], steps[:, 1]))
    radius = 8 * b.LE_GLUE / np.abs(turns).max() ** 2  # At its sharpest turn it would break: the outer fibres' strain over the balsa's
    assert strip.section[0] / 2 / radius > b.hw.balsa_bending_strength / 1.5 / b.hw.balsa_youngs_modulus and len(found) == np.sum(np.abs(turns) > sharp)
    assert found and all(f"{u:.1f} ({abs(a):.1f} deg" in strip.label for _, u, a in found)
    assert np.allclose([strip.path[k, 1] for k, _, _ in found], [y for y in b.rib_stations(p) if np.any(np.isclose(strip.path[[k for k, _, _ in found], 1], y))])


@pytest.mark.parametrize("name, bays, span", [("A_h1_b4_x", 5, 1.55), ("A1_h1_b5_thincaps", 5, 1.75)])
def test_what_hands_and_grass_meet_is_closed(name, bays, span):
    """The splices end within the trailing edge's own outline; a rod lies flush in the leading edge; the tip has a gusset in its rear corner; the
    corner over the brace is closed, flush; the top sheet is open over the screws' heads."""
    cq = pytest.importorskip("cadquery")
    from feather.cad import assembly, wing_mount

    p = _varied(name, bays, span)
    parts = {q.name: q for q in b.parts(p)}
    joints = [q["rib"] for q in b.te_splices(p)]
    new = ("le_rod", "tip_corner_gusset", "dbox_top_0", *(f"te_splice_{k:02d}" for k in joints))
    shapes = {n: assembly.part_shape(parts[n]) for n in new}
    assert all(s.isValid() and s.Volume() > 0 for s in shapes.values())
    te = b.hw.cap_stocks[C.settings_of(p).te_strip]["width"] * 1e3
    path = b._te_path(p)[0]
    for k in joints:
        for v in shapes[f"te_splice_{k:02d}"].tessellate(0.05)[0]:
            q = np.array([v.x, v.y])
            off = [abs(b._cross(a[:2] - c[:2], q - c[:2])) / np.linalg.norm(a[:2] - c[:2]) for c, a in ((path[k - 1], path[k]), (path[k], path[k + 1]))]
            assert off[0 if v.y < path[k, 1] - 1 else 1] < te / 2 + 0.05 or abs(v.y - path[k, 1]) < 1
    rod, r = parts["le_rod"], parts["le_rod"].section[0] / 2
    for y in (0.3, 0.6, 1.0):
        st = b.station(p, y * p["span"] / 2e-3)
        middle = st.to_3d(st.le_rod()[0][None, :])[0]
        assert abs(middle[0] - np.interp(middle[1], rod.path[:, 1], rod.path[:, 0])) < 0.3
        assert -1e-6 < st.le_rod()[0][0] - r - st.contour[:, 0].min() < 0.1  # Flush in front, or as near as a sharp nose lets it
    # The top sheet's tongue covers the corner, flush: from the sheet's aft edge to the root gusset's, clear of the root rib and its cap
    y0, y1, aft = b._root_tongue(p, b._brace(p))
    assert y1 - y0 > 8 and "root_fillet" not in parts
    for y in np.linspace(y0 + 0.2, y1 - 2, 5):
        st = b.station(p, y)
        for x in (aft(y) - 0.3, (aft(y) + st.x_spar) / 2):  # (The drawn sheet's edge is chamfered: 0.1 thick at the first)
            xc = st.xs + x - st.x_spar
            z = float(st.to_half(np.array([[xc, st.z_upper(0.0, xc)]]))[0, 1])
            assert shapes["dbox_top_0"].isInside(cq.Vector(x, y, z - 0.05), 1e-4) and not shapes["dbox_top_0"].isInside(cq.Vector(x, y, z + 0.1), 1e-4), (x, y)
    for n in ("rib_00_tail", "rib_cap_00_top", "root_gusset"):
        assert assembly.part_shape(parts[n]).intersect(shapes["dbox_top_0"]).Volume() < (0.6 if "cap" in n else 0.1), n  # (The cap is pressed into it over the spar cap)
    heads = sum(np.pi * (s["head"][0] / 2) ** 2 for s in wing_mount.screws.values()) / 2 * parts["dbox_top_0"].thickness
    whole = b.formed_shape(parts["dbox_top_0"]).Volume()
    assert 0.8 * heads < whole - shapes["dbox_top_0"].Volume() < 1.8 * heads
