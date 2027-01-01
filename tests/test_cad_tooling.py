"""Tests of the building jig (feather/cad/jig.py) and the Cricut nesting (feather/cad/nesting.py), on stand-in designs."""

import copy
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest

from feather import design as d
from feather import hardware as hw
from feather.cad import jig, nesting
from feather.cad.parts import FlatPart

STANDINS = Path(__file__).parent / "data/standins"


def _load(name):
    return d.load_params(STANDINS / f"{name}.json")


@pytest.fixture(scope="module")
def a_strip():
    return _load("A_strip")


@pytest.fixture(scope="module")
def a_parts(a_strip):
    return jig.parts(a_strip)


@pytest.fixture(scope="module")
def swept(a_strip):
    """A changed design: swept back 20 deg, ribs 120 mm apart."""
    p = copy.deepcopy(a_strip)
    p.update(wing_sweep=20.0, rib_spacing=0.12)
    return p


def _inside(shape, point):
    return shape.isInside(cq.Vector(*map(float, point)), 1e-4)


##### The jig


def test_rails_hold_every_tab_without_play_or_forcing(a_strip):
    """Each tab's pocket is the rib sheet plus FIT wide, across the rib's plane (canted at the root), and the tab's
    length plus FIT_LENGTH long; the walls round it are solid, but the root's is open inboard, where the fence closes it."""
    rails = jig._rails(a_strip)
    zb = jig.board_z(a_strip)
    t = jig.rib_sheet(a_strip)
    solids = [r.solid() for r in rails]
    for k, rail in enumerate(solids):
        tabs = jig.rib_tabs(a_strip)
        for i in sorted({0, 1, len(tabs) // 2, len(tabs) - 1}):  # The canted root, its neighbour, mid-span, the tip
            x0, x1 = tabs[i][k]
            for z in (zb + 0.5, zb + 2.0):
                y = jig.rib_y_at(a_strip, i, z)
                xm = (x0 + x1) / 2
                assert not _inside(rail, (xm, y, z)), (k, i)  # The tab's place is open
                assert not _inside(rail, (xm, y + t / 2 + jig.FIT / 2 - 0.02, z))
                assert _inside(rail, (xm, y + t / 2 + jig.FIT / 2 + 0.02, z)), (k, i)  # Walls: no more play than FIT
                assert _inside(rail, (xm, y - t / 2 - jig.FIT / 2 - 0.02, z)) == (i > 0)
                assert not _inside(rail, (x1 + jig.FIT_LENGTH / 2 - 0.02, y, z))
                assert _inside(rail, (x1 + jig.FIT_LENGTH / 2 + 0.02, y, z))


def test_rails_and_rests_clear_the_ribs(a_strip):
    """No rail or rest touches a rib away from the tabs: each stays below the rib's lower edge, or is slotted."""
    rails = jig._rails(a_strip)
    zb = jig.board_z(a_strip)
    for i, y in enumerate(jig.rib_stations(a_strip)):
        x0, x1 = jig.rib_x_range(a_strip, y)
        for r in rails:
            lo, hi = np.interp(y, r.y, r.x_extent()[:, 0]), np.interp(y, r.y, r.x_extent()[:, 1])
            under = jig.lower_edge(a_strip, y, np.linspace(lo, hi, 50)).min()
            assert r.top(y) <= under - 3.0 + 1e-9
    for r in jig._rests(a_strip, rails):
        solid = r.solid()
        ys = jig.rib_stations(a_strip)
        last = int(np.searchsorted(ys, r.y[-1] + 1e-9)) - 1
        for i in sorted({0, 1, last}):  # The canted root, its neighbour, the rest's last rib
            y = ys[i]
            x = np.linspace(*r.x_extent()[i + 1], 6)[1:-1]
            for xi in x:  # Along the rib's plane, from the rib's lower edge up, nothing of the rest
                z_edge = float(jig.lower_edge(a_strip, y, xi))
                for z in np.linspace(z_edge - 0.9, z_edge + 3, 3):
                    assert not _inside(solid, (xi, jig.rib_y_at(a_strip, i, z), z)), (r.name, i, xi, z)
        assert solid.BoundingBox().zmin == pytest.approx(zb, abs=1e-6)


def test_rest_carries_the_trailing_edge_strip(a_strip):
    """The TE rest's top is the strip's lower face, which lies close under the top rib cap; there is no rest under the LE strip or the
    spar cap, which lie on the D-box's bottom sheet in its cradle."""
    rests = {r.name: r for r in jig._rests(a_strip, jig._rails(a_strip))}
    assert set(rests) == {"jig_rest_te"}
    te = hw.cap_stocks[jig.settings(a_strip).te_strip]
    for i, y in enumerate(jig.rib_stations(a_strip)[:3]):
        x, zu, zl = jig.outer_section(a_strip, y)
        front = np.interp(x[-1] - te["width"] * 1e3, x, zu) - (a_strip["rib_cap_thickness"] + te["height"] / 2) * 1e3
        z = (front + (zu[-1] + zl[-1]) / 2) / 2 - te["height"] * 1e3 / 2
        assert np.sort(rests["jig_rest_te"].sections[i + 1][:, 1])[2] == pytest.approx(z, abs=0.05)  # (Its middle a little further up its slope)


def test_the_rest_holds_the_tails_while_the_splices_cure(a_strip):
    """Under each rib the rest has a pocket: the splice fits in it over its slip of foam, pressed to half, and on both sides of it the strip lies on the rest; where there is no splice, the rib's end does."""
    from feather.cad import assembly, builtup

    rails = jig._rails(a_strip)
    (rest,) = jig._rests(a_strip, rails)
    solid = rest.solid()
    assert solid.isValid() and len(solid.Solids()) == 1 and len(rest.y) == len(jig.rib_stations(a_strip)) + 1  # As far as the tip
    parts = {p.name: p for p in builtup.parts(a_strip)}
    for s in builtup.te_splices(a_strip):
        splice = assembly.part_shape(parts[f"te_splice_{s['rib']:02d}"])
        assert splice.translate(cq.Vector(0, 0, -0.5 * jig.SPLICE_ROOM)).intersect(solid).Volume() < 1e-3
        for y in (s["y"] - s["arm"] - jig.CLEAR - 1, s["y"] + s["arm"] + jig.CLEAR + 1):
            top = float(np.interp(y, rest.y, [np.sort(q[:, 1])[2] for q in rest.sections]))
            assert _inside(solid, (float(rest.x_center(y)), y, top - 0.05)) and not _inside(solid, (float(rest.x_center(y)), y, top + 0.05))


def test_the_cradle_shows_the_riblets_places(a_strip):
    """A notch across the shelf, ahead of the sheet, at each riblet's y."""
    from feather.cad import builtup

    cradle = jig._cradle(a_strip, jig._rails(a_strip))
    solid, ys = cradle.solid(), builtup.riblet_stations(a_strip)
    drawn = sorted({round(float(p.placement[1, 3]) - p.thickness / 2, 3) for p in builtup.parts(a_strip) if p.group == "riblet"})
    assert ys == pytest.approx(drawn, abs=2e-3)
    for y in ys[[0, len(ys) // 2, -1]]:
        x, z = (float(np.interp(y, cradle.y, [s[-1, k] for s in cradle.sections])) for k in (0, 1))
        for ahead in (3.0, jig.CRADLE_MARGIN - 1.5):
            assert not _inside(solid, (x + ahead, y, z - 0.3)) and _inside(solid, (x + ahead, y + 1.0, z - 0.3))


def _packed(p):
    """The design built of stock, as `test_cad_builtup.stock`: 3 or so bays, its planform's breaks at the ribs."""
    from feather import geometry as geo

    p = geo.resample_wing(p, [0, 1 / 3, 2 / 3, 1])
    p.pop("cap_layers", None)
    return dict(p, cap_ends=[0.5], rib_spacing=p["span"] / 6, riblet_spacing=p["span"] / 42)


@pytest.mark.parametrize("make", [lambda p: p, _packed], ids=["a_strip", "three_bays"])
def test_the_d_box_closes_in_its_cradle(a_strip, make):
    """The jig holds the D-box while it is closed (the build sequence): a cradle whose top is the outer lower surface, from
    the leading edge to the caps' aft edge, at every rib, riblet and between them, twist included; on the board; nothing of
    it, of the rails or of the rest above what they carry, so that the half lifts straight up; no tab through the sheet."""
    from feather.cad import builtup

    p = make(a_strip)
    rails = jig._rails(p)
    cradle = jig._cradle(p, rails)
    solid = cradle.solid()
    assert solid.isValid() and solid.BoundingBox().zmin == pytest.approx(jig.board_z(p), abs=1e-6)
    hs = jig.half_span(p)
    for y in (3.0, 0.21 * hs, 0.5 * hs, 0.83 * hs, hs - 1.0):
        st = builtup.station(p, y)
        lower = st.to_half(st.outer_lower)
        aft = float(st.to_half(np.array([st.x_cap_aft, 0.0]))[0])
        for f in (0.03, 0.3, 0.6, 0.95):  # From the leading edge to the caps' aft edge
            x = lower[0, 0] + f * (aft - lower[0, 0])
            z = float(np.interp(x, lower[:, 0], lower[:, 1]))
            assert _inside(solid, (x, y, z - 0.06)) and not _inside(solid, (x, y, z + 0.06)), (y, f)  # 0.06 mm: 0.05 deg
        front = lower[0, 0] - 5.0  # The shelf, at the leading edge's height, but for the riblets' notches
        assert np.min(np.abs(builtup.riblet_stations(p) - y)) < jig.TICK[0] / 2 or _inside(solid, (front, y, lower[0, 1] - 0.05)) and not _inside(solid, (front, y, lower[0, 1] + 0.05))
        # The cradle ends short of the front rail
        rail = float(np.interp(y, rails[0].y, rails[0].x_extent()[:, 0]))
        assert aft - 2.0 <= float(np.interp(y, cradle.y, cradle.x_extent()[:, 1])) <= rail - jig.CLEAR + 1e-6
    for i, y in enumerate(jig.rib_stations(p)):  # Every tab stands aft of the D-box
        aft = float(jig.geo.spar_x(p, y / hs)) * 1e3 + jig.spar_member_width(p, y) / 2
        assert jig.rib_tabs(p)[i][0][0] > aft + jig.RAIL_WALL


def test_the_half_lifts_off_the_jig(a_strip):
    """Once the fence is away, the half's ribs clear the rails all the way up: the root's leaning tabs out of their open
    pockets, which would have held them had they been closed."""
    from feather.cad import assembly, builtup

    rails = [r.solid() for r in jig._rails(a_strip)]
    ribs = [q for q in builtup.parts(a_strip) if q.name in ("rib_00_tail", "rib_01_tail")]
    for q in ribs:
        shape = assembly.part_shape(q)
        for dz in (0.0, 1.0, 3.0, 5.5):
            up = shape.translate(cq.Vector(0, 0, dz))
            assert sum(up.intersect(r).Volume() for r in rails) < 1e-3, (q.name, dz)


def test_every_printed_part_fits_the_bed(a_parts):
    printed = [p for p in a_parts if getattr(p, "printed", False)]
    assert {p.group for p in printed} >= {"jig_rail", "jig_rest", "jig_cradle", "jig_incidence_gauge", "jig_root_fence",
                                          "jig_fit_coupon", "jig_bevel_guide", "jig_web_square", "jig_joining", "jig_nose_gauge"}
    for p in printed:
        shape = p.shape
        assert shape.isValid(), p.name
        assert p.volume() > 0, p.name
        jig._check_on_bed(shape, p.print_placement)
    assert all(p.group.startswith("jig_") for p in a_parts)


def test_left_half_prints_are_mirror_images_on_the_bed(a_parts):
    for p in a_parts:
        if getattr(p, "printed", False) and p.mirrored_twin and (p.name.endswith("_1") or p.name.endswith("gauge_00")
                                                                 or p.name == "jig_tip_stand"):
            shapes = jig.bed_shapes(p)
            left = shapes[p.name + "_L"]
            assert left.isValid()
            assert left.Volume() == pytest.approx(shapes[p.name].Volume(), rel=1e-6)
            bb = left.BoundingBox()
            assert bb.zmin == pytest.approx(0, abs=1e-6) and bb.xmin >= 0 and bb.ymin >= 0
            assert bb.xmax <= jig.BED[0] and bb.ymax <= jig.BED[1] and bb.zmax <= jig.BED[2]
            assert bb.zlen == pytest.approx(shapes[p.name].BoundingBox().zlen, abs=1e-6)  # The same face down


def test_rail_pieces_rejoin_the_whole_rail(a_strip, a_parts):
    """The keyed pieces of a rail add up to the whole rail (less the keys' clearance) and each is one solid."""
    rails = jig._rails(a_strip)
    for r in rails:
        whole = r.solid().Volume()
        pieces = [p for p in a_parts if p.name.startswith(r.name + "_")]
        assert len(pieces) >= 2
        total = sum(p.volume() for p in pieces)
        assert total == pytest.approx(whole, rel=0.01)
        assert total < whole  # The sockets' clearance
        for p in pieces:
            assert len(p.shape.Solids()) == 1


@pytest.mark.parametrize("half", [650.0, 700.0, 780.0, 800.0, 810.0])
def test_strips_are_cut_into_near_equal_pieces(half):
    """However long the half, no strip ends in a sliver: a wing of 780 mm had a last cradle piece of 12 mm."""
    ribs = np.linspace(0, half, 6)
    strip = jig.Strip("s", np.r_[-10.0, ribs], [np.array([(0, 0), (30, 0), (30, 8), (0, 8)], dtype=float) + [0.2 * y, 0] for y in np.r_[-10.0, ribs]], [])
    lengths = np.diff([-10.0, *jig._split_points(strip, ribs, 7.5), half]) * np.hypot(1, 0.2)
    assert lengths.max() <= jig.BED[0] - 2 * jig.BED_MARGIN and len(lengths) == int(np.ceil(lengths.sum() / 198))
    assert lengths.min() > 0.8 * lengths.max()


def test_incidence_gauge_reads_a_quarter_degree(a_strip, a_parts):
    """Each gauge's top edge is its rib's lower edge, over most of the chord, so that 0.25 deg of error opens a gap
    of at least 0.1 mm at its end."""
    for i, y in enumerate(jig.rib_stations(a_strip)):
        g = next(p for p in a_parts if p.name == f"jig_incidence_gauge_{i:02d}").shape
        _gauge_is_the_ribs_lower_edge(a_strip, i, y, g)


def _gauge_is_the_ribs_lower_edge(a_strip, i, y, g):
    """The gauge `g` of rib i, at y: its top edge the rib's lower edge, long enough to read 0.25 deg."""
    v = np.array([p.toTuple() for p in g.Vertices()])
    face = v[:, 1] - v[:, 2] * jig.rib_plane(a_strip, i)[1]  # Its face beside the rib, parallel to it
    v = v[np.isclose(face, face.min(), atol=1e-6)]
    x_spar = float(jig.geo.spar_x(a_strip, y / jig.half_span(a_strip))) * 1e3
    top = v[(v[:, 2] > jig.board_z(a_strip) + jig.RAIL_HEIGHT_MAX + 1.5)
            & (np.abs(v[:, 0] - x_spar) > jig.spar_member_width(a_strip, y) / 2 + 1.6)]
    x0, x1 = jig.tail_x_range(a_strip, y)
    top = top[(top[:, 0] > x0) & (top[:, 0] < x1)]  # Not the feet's ends
    expected = jig.lower_edge(a_strip, y, top[:, 0])
    assert np.abs(top[:, 2] - expected).max() < 0.01, i
    length = top[:, 0].max() - top[:, 0].min()
    assert length > 0.7 * (x1 - x0)
    assert length * np.tan(np.radians(0.25)) > 0.1


def test_tip_airfoil_gauges_and_rails_follow_each_station(a_strip):
    """With a tip airfoil of its own (`geometry.wing_airfoil_at`), each rib's lower edge, and so its gauge and the
    rails under it, is its station's airfoil's lower surface to the spar, and its rib's own lower edge behind it."""
    p = copy.deepcopy(a_strip)
    p["wing_tip_airfoil_upper_weights"] = (1.3 * np.asarray(p["wing_airfoil_upper_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_lower_weights"] = (0.7 * np.asarray(p["wing_airfoil_lower_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_leading_edge_weight"] = p["wing_airfoil_leading_edge_weight"]
    p["wing_tip_airfoil_TE_thickness"] = p["wing_airfoil_TE_thickness"]
    p["wing_twists"] = [0.0] * len(p["wing_twists"])  # Untwisted: the lower edge is the airfoil's, scaled and moved
    hs = jig.half_span(p)
    ys = jig.rib_stations(p)
    rails = jig._rails(p)
    for i in (1, len(ys) // 2, len(ys) - 1):
        y = ys[i]
        af = jig.geo.wing_airfoil_at(p, y / hs)
        c = float(jig.geo.wing_chords(p, y / hs)[0]) * 1e3
        x_le = float(jig.geo.wing_leading_edge_x(p, c / 1e3, y / hs)) * 1e3
        u = (1 - np.cos(np.linspace(0, np.pi, jig.wing.n_points))) / 2  # `wing.section`'s points
        u = u[u < 0.5]  # Ahead of its trailing-edge thickening
        expected = jig.con.wing_lower_side(p, y / hs, u)[0] * c
        nose = u < p["spar_x_over_c"]
        assert np.allclose(expected[nose], af.lower_coordinates(u[nose])[:, 1] * c)
        assert np.allclose(jig.lower_edge(p, y, x_le + u * c), expected, atol=1e-6), i
        root = jig.geo.make_wing_airfoil(p).lower_coordinates(u)[:, 1] * c
        assert i < len(ys) - 1 or np.abs(expected - root).max() > 0.05  # At the tip, not the root's airfoil
        _gauge_is_the_ribs_lower_edge(p, i, y, jig._incidence_gauge(p, i, rails))


@pytest.mark.parametrize("bays, span", [(None, None), (4, 1.35), (6, 1.75)])
def test_nose_gauges_are_each_rib_s_nose(bays, span):
    """One a rib, with one notch more than its number: the outer section's nose slides home in its slot, and one 0.1 mm bigger
    all round does not. The slot's bottom takes the design's own radius, no sharper than the build holds."""
    from feather.cad import builtup

    p = d.load_params(Path(__file__).resolve().parent / "data" / "A_h1_b4_x.json")
    if bays:
        p.update(span=span, rib_spacing=span / 2 / bays)
        p["riblet_spacing"] = p["rib_spacing"] / max(1, round(p["rib_spacing"] / 0.04))
    ys = jig.rib_stations(p)
    gauges = [jig._nose_gauge(p, i) for i in range(len(ys))]
    for i, (y, g) in enumerate(zip(ys, gauges)):
        assert g.isValid() and len(g.Solids()) == 1 and jig.nose_radius(p, y) > 0.9e3 * hw.leading_edge_radius_min  # (The design holds the root's and the tip's)
        contour = builtup.station(p, y).contour
        contour = contour[contour[:, 0] < jig.NOSE_REACH - 0.1]
        nrm = np.gradient(contour, axis=0)
        nrm = np.stack([nrm[:, 1], -nrm[:, 0]], axis=1) / np.linalg.norm(nrm, axis=1)[:, None]
        for off, inside in ((-0.03, False), (0.1, True)):
            q = builtup.station(p, y).to_half(contour + off * nrm)
            assert all(_inside(g, (x, y + 1.0, z)) == inside for x, z in q[::9])
        front = [f for f in g.Faces() if f.BoundingBox().xmax < builtup.station(p, y).to_half(np.array([[1.05 - jig.NOSE_WALL, 0.0]]))[0, 0] + 0.2]
        assert len(front) == 3 * i + 4  # Two slants a notch and the edge's pieces between them


def test_dihedral_gauge_and_joining_jig_set_the_dihedral(a_strip, a_parts):
    g = np.radians(a_strip["wing_dihedral"])
    zb = jig.datum_z(a_strip)
    # The dihedral gauge's face is the root rib's inboard face: canted by the dihedral
    gauge = next(p for p in a_parts if p.name == "jig_root_fence").shape
    bb = gauge.BoundingBox()
    for z in (zb + 1, zb + 10):
        y_face = jig.rib_y_at(a_strip, 0, z) - jig.rib_sheet(a_strip) / 2 / np.cos(g)
        x = (bb.xmin + bb.xmax) / 2
        assert _inside(gauge, (x, y_face - 0.02, z)) and not _inside(gauge, (x, y_face + 0.02, z))
    # The joining jig stands both halves on their tabs, at the dihedral: each tab of the root ribs in a pocket of the root
    # block, and those of the tip stand's rib on its top; both on one board
    ribs = jig.rib_tabs(a_strip)
    block, stand = (next(p for p in a_parts if p.name == n).shape for n in ("jig_joining_root", "jig_tip_stand"))
    assert block.BoundingBox().zmin == pytest.approx(stand.BoundingBox().zmin, abs=1e-6)
    t, k = jig.rib_sheet(a_strip), jig.joining_rib(a_strip)
    for x0, x1 in ribs[0]:
        for y_air in (-t / 2, t / 2):  # Both halves' tabs, side by side in the plane of symmetry
            z = zb / np.cos(g) + abs(y_air) * np.tan(g)  # Their feet are beveled to the halves' datum planes
            for x in (x0 + 0.1, x1 - 0.1):
                assert _inside(block, (x, y_air, z - 0.02)) and not _inside(block, (x, y_air, z + 0.02))
            assert _inside(block, (x0 - 0.3, y_air, z + 1)) and _inside(block, (x1 + 0.3, y_air, z + 1))  # Its walls
        assert _inside(block, ((x0 + x1) / 2, t + 0.3, z + 1)) and _inside(block, ((x0 + x1) / 2, -t - 0.3, z + 1))
    y = float(jig.rib_stations(a_strip)[k])
    for x in np.ravel(ribs[k]):
        y_air, z_air = jig.to_airplane(a_strip, y, zb)
        assert _inside(stand, (x, y_air, z_air - 0.02)) and not _inside(stand, (x, y_air, z_air + 0.02))
    assert k == len(ribs) - 1  # The tip's, on these spans


def test_changed_design_builds(swept):
    parts = jig.parts(swept)
    ribs = jig.rib_stations(swept)
    assert len(ribs) == round(swept["span"] / 2 / 0.12) + 1
    rails = [p for p in parts if p.group == "jig_rail"]
    assert rails and all(p.shape.isValid() for p in rails)
    gauges = [p for p in parts if p.group == "jig_incidence_gauge"]
    assert len(gauges) == len(ribs)


def test_tight_ribs_twisted_and_swept_forward(a_strip):
    """Ribs 12 mm apart, swept forward 20 deg and washed out 2.5 deg: the rails' pockets and the gauges follow."""
    p = copy.deepcopy(a_strip)
    p.update(wing_sweep=-20.0, rib_spacing=0.012, wing_twists=[0, -0.5, -1, -1.5, -2, -2.5])
    rails = jig._rails(p)
    assert len(rails[0].slots) == len(jig.rib_stations(p)) + 1  # And the root's open end
    tip = len(jig.rib_stations(p)) - 1
    g = jig._incidence_gauge(p, tip, rails)
    assert g.isValid()


@pytest.mark.parametrize("name", ["H_strip", "B_xps"])
def test_foam_cradles_lie_on_the_datum_under_the_wing(name):
    p = _load(name)
    z0 = jig.datum_z(p)
    cradles = jig._cradles(p)
    assert len(cradles) == len(p["wing_station_eta"]) - 1
    for k, c in enumerate(cradles):
        assert c.isValid()
        assert c.BoundingBox().zmin == pytest.approx(z0, abs=1e-6)
        eta = np.mean(p["wing_station_eta"][k:k + 2])
        y = eta * jig.half_span(p)
        x, zu, zl = jig.wing.section(p, eta)
        xm = x[len(x) // 4]
        z_lower = float(np.interp(xm, x, zl))
        assert _inside(c, (xm, y, z_lower - 0.3))  # The panel's lower surface is its top
        assert not _inside(c, (xm, y, z_lower + 0.3))
    assert jig._joining_v(p).isValid() and jig._tip_stand(p).isValid()


def test_board_plan(a_strip, tmp_path):
    plan = jig.board_plan(a_strip)
    assert plan.area() > 0 and plan.group == "jig_board_plan"
    lines = jig.plan_lines(a_strip)
    assert len(lines["ribs"]) == len(jig.rib_stations(a_strip))
    assert len(lines["tabs"]) == 2 * len(jig.rib_stations(a_strip))
    path = tmp_path / "plan.pdf"
    pages = jig.write_board_plan(a_strip, path, "test")
    assert len(pages) >= 2 and {h for h, _, _ in pages} == {"right", "left"}
    data = path.read_bytes()
    assert data.count(b"/MediaBox [ 0 0 612 792 ]") + data.count(b"/MediaBox [0 0 612 792]") == len(pages)


##### Nesting


@pytest.fixture(scope="module")
def flat_parts(a_strip):
    return jig.synthesized_flat_parts(a_strip)


@pytest.fixture(scope="module")
def mats(flat_parts):
    return nesting.nest(flat_parts)


def test_nesting_places_every_copy_once_with_its_grain_along_the_sheet(flat_parts, mats):
    expected = sum(p.quantity * (2 if p.mirrored_twin else 1) for p in flat_parts if p.material == "balsa")
    placed = [pl for m in mats for pl in m.placed]
    assert len(placed) == expected
    assert len({(pl.part.name, pl.name) for pl in placed}) == expected
    for pl in placed:
        g = np.asarray(pl.grain)
        assert abs(g[1]) < 1e-9 and abs(abs(g[0]) - 1) < 1e-9, pl.name  # Along the sheet: 0 or 180 deg
        assert abs(pl.part.area() - abs(jig._signed_area(pl.outline))) < 1e-6 * pl.part.area() + 1e-9
        assert (np.linalg.det(pl.transform[:2, :2]) < 0) == pl.mirrored
        assert jig._signed_area(pl.outline) > 0
    for m in mats:
        assert m.size == pytest.approx((23.5 * 25.4, 11 * 25.4))
        assert m.sheet_widths == pytest.approx((101.6, 101.6, 76.2))
        assert 0 < m.utilization() <= 1


def test_nesting_keeps_its_gaps(mats):
    assert nesting.check(mats) == []


def test_nesting_gaps_are_exact_on_a_crowded_sheet():
    """Small squares fill a sheet: every pair at least GAP apart, all EDGE inside, and as dense as the raster allows."""
    square = np.array([(0, 0), (20, 0), (20, 20), (0, 20)], dtype=float)
    parts = [FlatPart(name=f"sq{k}", group="test", material="balsa", thickness=1.0, density=100.0, outline=square,
                      mirrored_twin=False) for k in range(130)]
    mats = nesting.nest(parts)
    assert nesting.check(mats) == []
    first = [pl for pl in mats[0].placed if pl.sheet == 0]
    pitch = 20 + nesting.GAP + 2 * nesting.CELL  # The raster's worst case
    per_row = int((101.6 - 2 * nesting.EDGE + nesting.GAP) // pitch)
    assert len(first) >= per_row * int((596.9 - 2 * nesting.EDGE + nesting.GAP) // pitch)


def test_nesting_refuses_a_part_longer_than_a_sheet():
    long = np.array([(0, 0), (700, 0), (700, 10), (0, 10)], dtype=float)
    with pytest.raises(ValueError, match="longer than"):
        nesting.nest([FlatPart(name="long", group="test", material="balsa", thickness=1.0, density=100.0, outline=long)])


def test_mats_fit_the_cricut(a_strip):
    """Of the real wing's mats (the reviewed ones held 12 in of sheets, and web pieces cut to their edges): the wood at most
    11 in wide, every cut inside the 10.5 x 23.5 in that the knife blade cuts and 1/4 in inside its own sheet; a web piece short
    enough to come off the mat whole; and the sheets that are too thin for Cricut's list also full size, to cut by hand."""
    from feather.cad import builtup

    parts = builtup.parts(a_strip)
    mats = nesting.nest(parts)
    for m in mats:
        assert m.size[1] <= 279.4 + 1e-6
        cuts = np.vstack([pl.outline for pl in m.placed])
        assert np.all(np.ptp(cuts, axis=0) <= np.array([23.5, 10.5]) * 25.4)
        for pl in m.placed:
            y0 = sum(m.sheet_widths[: pl.sheet])
            assert pl.outline[:, 1].min() >= y0 + 6.35 - 1e-6 and pl.outline[:, 1].max() <= y0 + m.sheet_widths[pl.sheet] - 6.35 + 1e-6, pl.name
            assert pl.outline[:, 0].min() >= 6.35 - 1e-6 and pl.outline[:, 0].max() <= m.size[0] - 6.35 + 1e-6, pl.name
    webs = [np.ptp(p.outline[:, 0]) for p in parts if p.group == "web" and isinstance(p, FlatPart)]
    assert max(webs) <= builtup.WEB_PIECE_MAX + 1e-6 and nesting.ROOM[1] == 88.0
    for m in mats:  # The sheets to lay on it, as the bill counts them
        n = m.sheets_used()
        assert f"{n} sheet{'s' if n > 1 else ''} of wood on the mat" in nesting.legend(m)
    dbox = [p for p in parts if p.group == "dbox"]
    assert dbox and not nesting.on_cricuts_list(dbox[0].thickness)
    by_hand = {pl.part.name for m in nesting.pattern_sheets(parts) for pl in m.placed}
    assert {p.name for p in dbox} <= by_hand and not any(p.name in by_hand for p in parts if p.group in ("rib", "riblet", "web"))
    assert "not on Cricut's list" in nesting.legend(next(m for m in mats if m.placed[0].part.group == "dbox"))


def test_cut_files(mats, tmp_path):
    import xml.etree.ElementTree as ET

    import ezdxf

    m = mats[0]
    svg = nesting.write_svg(m, tmp_path / "m.svg")
    root = ET.parse(svg).getroot()
    assert root.get("width").endswith("mm")
    groups = {g.get("id"): g for g in root.iter("{http://www.w3.org/2000/svg}g")}
    assert set(groups) == {"cut", "score", "text"}
    assert len(groups["cut"]) == len(m.placed) + sum(len(pl.holes) for pl in m.placed)
    assert len(groups["text"]) > len(m.placed)
    dxf = ezdxf.readfile(nesting.write_dxf(m, tmp_path / "m.dxf"))
    assert dxf.header["$INSUNITS"] == 4
    layers = {e.dxf.layer for e in dxf.modelspace()}
    assert {"CUT", "TEXT"} <= layers
    cut = [e for e in dxf.modelspace() if e.dxf.layer == "CUT"]
    assert len(cut) == len(m.placed)
    # Every label lies inside its part, or (with its leader) in its box beside it
    from matplotlib.path import Path as MplPath

    for pl in m.placed[:40]:
        lines, label_ok, _ = nesting.annotations(pl)
        assert label_ok
        if pl.notes["box"] is None:
            for line in lines:
                assert MplPath(pl.outline).contains_points(line).all(), pl.name


def test_every_part_has_a_legible_code(a_strip):
    """On the real wing's mats (feather.cad.builtup), every copy carries its short code at least TEXT_HEIGHTS[-1]
    high, on it or beside it with a leader; every part with a grain whose arrow is left off says so in the legend.
    (The reviewed package had 37 of 138 parts unlabeled and labels 1 mm high.)"""
    from feather.cad import builtup

    mats = nesting.nest(builtup.parts(a_strip))
    assert nesting.check(mats) == []
    assert nesting.code("rib_03_nose_L") == "R03NL" and nesting.code("riblet_007") == "RL007"
    for m in mats:
        codes = [pl.code for pl in m.placed]
        assert len(set(codes)) == len(codes)
        text = nesting.legend(m).splitlines()
        assert text[-len(m.placed) - 1].startswith("code  part")
        for pl, row in zip(m.placed, text[-len(m.placed):]):
            lines, label_ok, arrow_ok = nesting.annotations(pl)
            assert label_ok, pl.name
            glyphs = np.vstack([ln for ln in lines if len(ln) > 3])  # Not the arrow's or the leader's lines
            assert min(np.ptp(glyphs[:, 0]), np.ptp(glyphs[:, 1])) >= 0.95 * nesting.TEXT_HEIGHTS[-1], pl.name
            assert row.split()[:2] == [pl.code, pl.name]
            assert row.split()[-1] == ("yes" if arrow_ok else "no")


def test_labels_fit_on_ribs(mats):
    """Most ribs carry both their label and grain arrow; the thinnest tip pieces may not (their mat's legend lists
    every part)."""
    ribs = [pl for m in mats for pl in m.placed if pl.part.group == "rib"]
    ok = [nesting.annotations(pl)[1:] for pl in ribs]
    assert np.mean([label and arrow for label, arrow in ok]) > 0.9
    assert np.mean([arrow for _, arrow in ok]) > 0.95


def test_pattern_sheets_of_hand_cut_parts():
    film = np.array([(0, 0), (300, 0), (300, 80), (0, 60)], dtype=float)
    parts = [FlatPart(name=f"film_{k}", group="film", material="mylar", thickness=0.0075, density=1390.0,
                      outline=film * (1 - 0.1 * k), grain=(0.0, 1.0)) for k in range(3)]
    sheets = nesting.pattern_sheets(parts)
    assert len(sheets) == 1
    assert len(sheets[0].placed) == 6  # Both halves
    assert nesting.check(sheets) == []
    for pl in sheets[0].placed:
        assert abs(pl.grain[1]) < 1e-9


def test_summary_against_the_model(a_strip, mats):
    text = nesting.summary(mats, a_strip)
    assert "cricut_mats_packed" in text and f"nested here: {len(mats)} mats" in text and "hours model" in text
