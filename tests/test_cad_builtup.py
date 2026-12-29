"""The built-up structure and every construction's spar (feather.cad.builtup): geometry and the mass check."""

import json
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

STANDINS = Path("/home/psharpe/gh/Feather-RC-Glider/.scratch/cad-2026-12-28/standins")
NAMES = ["A_strip", "A1_strip", "A_rod", "H_strip", "B1_xps", "B_xps"]


def load(name):
    path = STANDINS / f"{name}_standin.json"
    if not path.exists():
        pytest.skip(f"no stand-in {path}")
    return d.load_params(path)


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
    """Attempt 12's A1_strip_h2, 190 mm of chord 3.5% thick at mid-span, with 4 rib bays of 6 riblets."""
    return stock("A1_strip_h2")


def stock(name="A_strip_h5_b"):
    """Attempt 12's A_strip_h5_b, 3% thick at its root, built of stock: 4 rib bays of 6 riblets, caps 0.4 mm on the
    ribs, a second cap layer to half the half-span."""
    p = json.loads((Path(__file__).parent / "data/round12_attempt12.json").read_text())[name]["params"]
    spacing = p["span"] / 2 / 4
    p.pop("cap_layers", None)
    return dict(p, cap_ends=[0.5], rib_spacing=spacing, riblet_spacing=spacing / 7, rib_cap_thickness=0.4e-3, boom_scale=1.0)


DESIGNS = {name: (lambda name=name: load(name)) for name in NAMES} | {"changed": changed, "tip": tip, "stock": stock, "thin": thin}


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
            assert np.allclose(st.outer_lower[:, 1], af.lower_coordinates(st.x_over_c)[:, 1] * st.c, atol=1e-9)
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
    """The web pieces abut from the root to the caps' end, and no layer runs where its stacks would cross: a layer
    above the first ends where it would leave the web less than DEPTH_MIN (A_strip's second layer, at the midpoint
    rule, crossed from y = 919 to 934.6 mm)."""
    p = DESIGNS[name]()
    hs = p["span"] / 2 * 1e3
    root, tip = b.station(p, 0.0), b.station(p, hs)
    along = np.hypot(tip.x_spar - root.x_spar, hs)
    width = b.hw.balsa_sheet_width * 1e3
    spans = sorted((int(q.name.split("_")[1]) * width + q.outline[:, 0].min(), int(q.name.split("_")[1]) * width + q.outline[:, 0].max())
                   for q in b.parts(p) if q.group == "web")
    assert spans[0][0] < 1.0
    for (_, end), (start, _) in zip(spans[:-1], spans[1:]):
        assert start <= end + 1e-6, (end, start)
    ends = b.cap_layer_ends(p)
    assert spans[-1][1] >= ends.max() * along / hs - 1e-6
    for k, y_end in enumerate(ends):
        for y in np.linspace(0, y_end, 60):
            assert b.Station(p, y, n_layers=0).room(k + 1) > (b.DEPTH_MIN if k else 0.0) - 1e-9, (k + 1, y)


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


def test_nose_is_the_outer_section_less_the_sheet():
    """The rib nose's top and bottom edges lie the D-box sheet inside the outer section (within 0.01 mm), and every
    rib piece lies inside the section."""
    for name in ("A_strip", "A1_strip"):
        p = load(name)
        for r in b._build(p)["extra"]["ribs"][::3]:
            st = r["station"]
            nose = b._unturn(r["pieces"]["nose"], st.t, st.x_spar, st.xs)
            _, x_seat = st.le_square()
            edge = nose[(nose[:, 0] > x_seat + 0.2) & (nose[:, 0] < st.xs - st.cap_width / 2 - 0.2)]
            dist = _distance_to_polyline(edge, st.contour)
            assert len(edge) > 20 and np.allclose(dist, st.t_skin, atol=0.01), (name, r["y"], dist.min(), dist.max())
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
            cad, model = rows[g]
            assert abs(cad / model - 1) < 0.02, (name, g, cad, model)
    if "dbox" in rows:  # The model's D-box ends at the spar line, the sheet at the caps' aft edge
        cad, model = rows["dbox"]
        assert 0 < cad / model - 1 < 0.05, (name, cad, model)
    # Discrete against continuous, the ribs counted as the CAD has them, the root and the tip both: within a quarter (the
    # model's ribs are solid out to the surface, where the sheet and the caps lie over a thin one's)
    half = p["span"] / 2
    for g in ("rib", "riblet", "rib_cap"):
        if g in rows:
            cad, model = rows[g]
            ribs = len(b.rib_stations(p)) / (half / p["rib_spacing"]) if g != "riblet" else 1
            assert abs(cad / (model * ribs) - 1) < 0.25, (name, g, cad, model)


@pytest.mark.parametrize("name", ["A_strip", "A1_strip", "tip", "stock", "thin"])
def test_riblets_under_both_sheets(name):
    """At each riblet station one riblet on the D-box's top sheet and one on its bottom sheet: each `riblet_depth`
    deep (or to the middle of a nose shallower than two), its outer edge on the inside of its sheet, clear of the
    leading-edge strip and of the caps; the two never cross."""
    p = DESIGNS[name]()
    riblets = [q for q in b.parts(p) if q.group == "riblet"]
    n = b.riblets_per_bay(p) * (len(b.rib_stations(p)) - 1)
    assert n > 0 and sorted(q.name for q in riblets) == sorted(f"riblet_{k:03d}_{s}" for k in range(n) for s in ("top", "bottom"))
    by = {q.name: q for q in riblets}
    for k in range(0, n, 4):
        pair = [by[f"riblet_{k:03d}_{s}"] for s in ("top", "bottom")]
        y = pair[0].placement[1, 3] - pair[0].thickness / 2
        assert np.allclose(pair[0].placement, pair[1].placement)
        st = b.station(p, y)
        depth = st.sv.riblet_depth * 1e3
        for i, q in enumerate(pair):
            pts = b._unturn(q.outline, st.t, st.x_spar, st.xs)
            assert pts[:, 0].min() >= st.le_square()[1] - 1e-6 and pts[:, 0].max() <= st.x_cap_front + 1e-6
            off = _distance_to_polyline(pts, st.inset(st.t_skin)[i])
            on = off < 1e-6
            assert on.sum() > 20 and np.isclose(on.mean(), 0.5, atol=0.05), q.name  # One edge of the two
            assert _inside(pts, st.contour, 1e-3).all()
            assert off.max() < depth + 0.02, q.name
        assert _overlap(*(q.outline for q in pair)) < 1e-6


def test_whole_riblets_and_bays():
    """A design of whole bays and riblets (`design.Settings.rib_bays`, `riblets_per_bay`) is built with that many, and
    the model's mats count as many of each."""
    p = load("A_strip")
    half = p["span"] / 2
    for bays in range(1, 25):
        for n in range(12):
            q = dict(p, rib_spacing=half / bays, riblet_spacing=half / bays / (n + 1))
            assert (len(b.rib_stations(q)) - 1, b.riblets_per_bay(q)) == (bays, n)

    def pieces(bays, n):  # Of the ribs' sheet, the web's too
        q = dict(p, rib_spacing=half / bays, riblet_spacing=half / bays / (n + 1))
        eta = geo.wing_stations(q)
        packed = C.cricut_mats_packed(eta, geo.wing_chords(q), half, geo.wing_airfoil_at(q, eta), C.settings_of(q), C.variables_of(q))
        return packed[C.settings_of(q).rib_sheet][0]

    for bays, n in ((3, 6), (4, 6), (7, 4)):  # Both halves, and under both sheets
        assert pieces(bays, n) - pieces(1, 0) == 2 * (bays - 1) + 2 * 2 * n * bays


def test_board_and_tabs():
    p = changed()
    z = b.board_z(p)
    ribs = [q for q in b.parts(p) if q.group == "rib"]
    tabs = b.tabs(p)
    for y in b.rib_stations(p):  # Two a rib
        assert sum(np.isclose(t["y"], y) for t in tabs) == 2
    for t in tabs:
        assert t["z_board"] == z and t["z_top"] - z >= C.settings_of(p).rib_tab_height * 1e3 - 1e-9
    for q in ribs:  # Every rib's lowest edge is the board, flat
        v = q.outline[:, 1]
        stretch = q.placement[2, 1]  # The root's v is z / cos(dihedral)
        assert np.isclose(v.min() * stretch, z, atol=1e-6)
        assert np.sum(np.isclose(v * stretch, z, atol=1e-6)) >= 2
