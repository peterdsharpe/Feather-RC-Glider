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


@pytest.mark.parametrize("name", ["A_strip", "H_strip"])
def test_seats_hold_every_rib_without_play_or_forcing(name):
    """Each rib's tail lies on its bottom cap in two seats: their floors are the cap's outer face, their cheeks the rib sheet plus FIT apart, across the rib's plane (canted at the
    root), and lower than its top edge, and the root's are open inboard, where the fence closes them. Nothing else of the jig touches the rib, its caps, or its gussets."""
    from feather.cad import assembly, builtup

    p = _load(name)
    strips = jig._strips(p)
    assert [s.name for s in strips] == [{"A": "jig_cradle", "H": "jig_rail"}[p["wing_construction"]], "jig_rest_te"]
    solids, t, seats = [s.solid() for s in strips], jig.rib_sheet(p), jig.seats(p)
    assert all(q.isValid() and len(q.Solids()) == 1 and q.BoundingBox().zmin == pytest.approx(jig.board_z(p), abs=1e-6) for q in solids)
    for i in sorted({0, 1, len(seats) // 2, len(seats) - 1}):  # The canted root, its neighbour, mid-span, the tip
        st, under = builtup._build(p)["extra"]["ribs"][i]["station"], jig.rib_under(p, i)
        for solid, (x0, x1) in zip(solids, seats[i]):
            a, b, high = jig._cheeks(p, i, x0, x1)
            for x in np.linspace(x0 + 0.1, x1 - 0.1, 7):
                z = float(np.interp(x, *under.T))
                y = jig.rib_y_at(p, i, z)
                assert _inside(solid, (x, y, z - 0.03)) and not _inside(solid, (x, y, z + 0.03)), (i, x)  # 0.03 mm in 45: 0.04 deg
                top = float(st.to_half(np.array([[c := builtup._unturn(np.array([x, z]), st.t, st.x_spar, st.xs)[0], st.z_upper(0.0, c)]]))[0, 1])
                for up in (0.1, high - 0.05):
                    y, held = jig.rib_y_at(p, i, z + up), a < x < b
                    assert z + up < top - 0.3
                    for side in (1, -1):  # Cheeks: no more play than FIT
                        assert not _inside(solid, (x, y + side * (t + jig.FIT - 0.04) / 2, z + up))
                        assert _inside(solid, (x, y + side * (t + jig.FIT + 0.04) / 2, z + up)) == (held and (i > 0 or side > 0)), (i, x, side)
            assert x0 - st.to_half(np.array([st.x_cap_aft, 0.0]))[0] >= jig.SEAT_OFF - 1e-6 and st.to_half(np.array([st.x_te, 0.0]))[0] - x1 >= jig.SEAT_OFF - 1e-6  # Clear of the glue
    for q in builtup.parts(p):
        if q.group == "rib" or q.name.startswith(("rib_cap", "te_strip", "gusset", "tip_corner", "root_gusset")):
            shape = assembly.part_shape(q)
            assert sum(shape.intersect(s).Volume() for s in solids) < (0.1 if q.group == "rib_cap" else 0.005 * q.length() if q.group == "te_strip" else 1e-3), q.name  # mm^3 (Their paths are polylines)


def test_rest_carries_the_trailing_edge_strip(a_strip):
    """The TE rest's top is the strip's lower face, which lies close under the top rib cap; there is no rest under the LE strip or the
    spar cap, which lie on the D-box's bottom sheet in its cradle."""
    rest = jig._rest(a_strip)
    te = hw.cap_stocks[jig.settings(a_strip).te_strip]
    for i, y in enumerate(jig.rib_stations(a_strip)[:3]):
        x, zu, zl = jig.outer_section(a_strip, y)
        front = np.interp(x[-1] - te["width"] * 1e3, x, zu) - (a_strip["rib_cap_thickness"] + te["height"] / 2) * 1e3
        z = (front + (zu[-1] + zl[-1]) / 2) / 2 - te["height"] * 1e3 / 2
        assert np.interp(rest.x_center(y), *rest.sections[i + 1][[5, 4]].T) == pytest.approx(z, abs=0.05)  # (Its middle a little further up its slope)


def test_the_rest_has_room_for_the_splices(a_strip):
    """Under each rib the rest has a pocket: the splice fits in it over its slip of foam, pressed to half, and on both sides of it the strip lies on the rest."""
    from feather.cad import assembly, builtup

    rest = jig._rest(a_strip)
    solid = rest.solid()
    assert len(rest.y) == len(jig.rib_stations(a_strip)) + 1  # As far as the tip
    parts = {p.name: p for p in builtup.parts(a_strip)}
    for s in builtup.te_splices(a_strip):
        splice = assembly.part_shape(parts[f"te_splice_{s['rib']:02d}"])
        assert splice.translate(cq.Vector(0, 0, -0.5 * jig.SPLICE_ROOM)).intersect(solid).Volume() < 1e-3
        for y in (s["y"] - s["arm"] - jig.CLEAR - 1, s["y"] + s["arm"] + jig.CLEAR + 1):
            top = float(np.interp(y, rest.y, [np.interp(c, *q[[5, 4]].T) for c, q in zip(rest.x_center(rest.y), rest.sections)]))
            assert _inside(solid, (float(rest.x_center(y)), y, top - 0.05)) and not _inside(solid, (float(rest.x_center(y)), y, top + 0.05))


def test_the_cradle_shows_the_riblets_places(a_strip):
    """A notch across the shelf, ahead of the sheet, at each riblet's y."""
    from feather.cad import builtup

    cradle = jig._cradle(a_strip)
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
    it above what it carries, so that the half lifts straight up; and behind it a flat ledge, under the ribs."""
    from feather.cad import builtup

    p = make(a_strip)
    cradle = jig._cradle(p)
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
        ys, ends, tops = jig._ledge(p)
        x, z = (aft + float(np.interp(y, ys, ends))) / 2, float(np.interp(y, ys, tops))
        near = np.abs(ys - y).min() < jig.rib_sheet(p) / 2 + jig.FIT + jig.CHEEK[0]
        assert near or _inside(solid, (x, y, z - 0.02)) and not _inside(solid, (x, y, z + 0.02)) and z < float(lower[:, 1][lower[:, 0] >= aft][0]) - 0.5


def test_the_half_lifts_off_the_jig(a_strip):
    """Once the fence is away, the half's ribs clear the jig all the way up: the root's, which lean, out of their open
    seats, which would have held them had they been closed."""
    from feather.cad import assembly, builtup

    strips = [r.solid() for r in jig._strips(a_strip)]
    ribs = [q for q in builtup.parts(a_strip) if q.name in ("rib_00_tail", "rib_01_tail")]
    for q in ribs:
        shape = assembly.part_shape(q)
        for dz in (0.0, 1.0, 3.0, 5.5):
            up = shape.translate(cq.Vector(0, 0, dz))
            assert sum(up.intersect(r).Volume() for r in strips) < 1e-3, (q.name, dz)


def test_every_printed_part_fits_the_bed(a_parts):
    printed = [p for p in a_parts if getattr(p, "printed", False)]
    assert {p.group for p in printed} >= {"jig_rest", "jig_cradle", "jig_root_fence",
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


def test_strips_pieces_rejoin_the_whole_strip(a_strip, a_parts):
    """The keyed pieces of a strip add up to the whole strip (less the keys' clearance) and each is one solid."""
    for r in jig._strips(a_strip):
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


def test_seats_show_a_quarter_degree(a_strip):
    """The two seats are far enough apart that a rib 0.25 deg off lifts from one by what shows (0.07 mm on this wing's tip chord of 48 mm), and are over half of the tail apart."""
    light = jig.twist_light(a_strip)
    assert min(light) > 0.07 and len(light) == len(jig.rib_stations(a_strip))
    for i, ((a, b), (c, d_)) in enumerate(jig.seats(a_strip)):
        x = jig.rib_under(a_strip, i)[:, 0]
        assert light[i] == pytest.approx((c + d_ - a - b) / 2 * np.tan(np.radians(0.25))) and (c + d_ - a - b) / 2 > 0.5 * np.ptp(x), i


def test_tip_airfoil_seats_follow_each_station(a_strip):
    """With a tip airfoil of its own (`geometry.wing_airfoil_at`), each rib's lower edge, and so its seats, is its station's airfoil's lower surface to the spar, and its rib's own lower edge behind it."""
    p = copy.deepcopy(a_strip)
    p["wing_tip_airfoil_upper_weights"] = (1.3 * np.asarray(p["wing_airfoil_upper_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_lower_weights"] = (0.7 * np.asarray(p["wing_airfoil_lower_weights"], dtype=float)).tolist()
    p["wing_tip_airfoil_leading_edge_weight"] = p["wing_airfoil_leading_edge_weight"]
    p["wing_tip_airfoil_TE_thickness"] = p["wing_airfoil_TE_thickness"]
    p["wing_twists"] = [0.0] * len(p["wing_twists"])  # Untwisted: the lower edge is the airfoil's, scaled and moved
    hs = jig.half_span(p)
    ys = jig.rib_stations(p)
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
        for x0, x1 in jig.seats(p)[i]:
            x = np.linspace(x0, x1, 9)
            x = x[x > jig.seats(p)[i][0][0] + 8]  # Behind the ramp up from the sheet
            assert np.all(np.abs(np.interp(x, *jig._floor(p, i, x0, x1).T) - jig.lower_edge(p, y, x)) < 0.03), i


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
    # The joining jig holds both halves by their ribs, at the dihedral, as the building jig does: the root ribs side by side, and the tip stand's rib; both stands on one surface
    from feather.cad import assembly, builtup

    block, stand = (next(p for p in a_parts if p.name == n).shape for n in ("jig_joining_root", "jig_tip_stand"))
    assert block.BoundingBox().zmin == pytest.approx(stand.BoundingBox().zmin, abs=1e-6)
    parts, k = {p.name: p for p in builtup.parts(a_strip)}, jig.joining_rib(a_strip)
    assert k == len(jig.rib_stations(a_strip)) - 1  # The tip's, on these spans
    for name, shape, both in (("rib_00", block, 2), (f"rib_{k:02d}", stand, 1)):
        for _, rib in assembly.placed(a_strip, parts[f"{name}_tail"])[:both]:
            assert rib.intersect(shape).Volume() < 1e-3
        for _, cap in assembly.placed(a_strip, parts[name.replace("rib", "rib_cap") + "_bottom"])[:both]:
            assert cap.intersect(shape).Volume() < 0.05 and cap.moved(cq.Location(cq.Vector(0, 0, -0.1))).intersect(shape).Volume() > 0.5  # On both seats
    for q in assembly.placed(a_strip, parts["rib_00_tail"]):
        assert q[1].moved(cq.Location(cq.Vector(0, (1 if "mirror" not in q[0] else -1) * 0.3, 0))).intersect(block).Volume() > 0.1  # Its cheeks


def test_changed_design_builds(swept):
    parts = jig.parts(swept)
    ribs = jig.rib_stations(swept)
    assert len(ribs) == round(swept["span"] / 2 / 0.12) + 1
    strips = [p for p in parts if p.group in ("jig_cradle", "jig_rest")]
    assert strips and all(p.shape.isValid() for p in strips) and len(jig.seats(swept)) == len(ribs)


def test_tight_ribs_twisted_and_swept_forward(a_strip):
    """Ribs 12 mm apart, swept forward 20 deg and washed out 2.5 deg: the seats follow, each rib's apart from the next's."""
    p = copy.deepcopy(a_strip)
    p.update(wing_sweep=-20.0, rib_spacing=0.012, wing_twists=[0, -0.5, -1, -1.5, -2, -2.5])
    rest = jig._rest(p)
    assert len(rest.seats) == len(jig.rib_stations(p)) and all(s.isValid() for s in rest.seats)
    assert rest.seats[-2].intersect(rest.seats[-1]).Volume() < 1e-6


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
    assert len(lines["seats"]) == 2 * len(jig.rib_stations(a_strip))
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
    expected = sum(p.quantity * (2 if p.mirrored_twin else 1) for p in flat_parts if p.material == "balsa" and p.group not in nesting.BY_HAND)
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
    11 in wide, every cut inside the 10.5 x 23.5 in that the knife blade cuts and 1/4 in inside its own sheet; a web piece no
    longer than a sheet is wide; the D-box's sheets, each in one length of a sheet as sold, full size, to cut by hand."""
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
    assert max(webs) <= nesting.ROOM[1] + 1e-6 and nesting.ROOM[1] == 88.0
    for m in mats:  # The sheets to lay on it, as the bill counts them
        n = m.sheets_used()
        assert f"{n} sheet{'s' if n > 1 else ''} of wood on the mat" in nesting.legend(m)
    dbox = [p for p in parts if p.group == "dbox"]
    assert all(np.all(np.ptp(p.outline, axis=0) <= [914, 101.6]) for p in dbox) and len(dbox) == (2 if a_strip["span"] < 1.75 else 4)
    by_hand = {pl.part.name for m in nesting.pattern_sheets(parts) for pl in m.placed}
    assert {p.name for p in dbox} <= by_hand and not any(p.name in by_hand for p in parts if p.group in ("rib", "riblet", "web"))
    assert not any(pl.part.group == "dbox" for m in mats for pl in m.placed)
    assert all("not on Cricut's list" in nesting.legend(m) for m in mats if m.thickness < 0.5)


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
    """Every rib has its label, on it or beside it, and most their grain arrow; the thinnest tip pieces may not (their mat's legend lists
    every part)."""
    ribs = [pl for m in mats for pl in m.placed if pl.part.group == "rib"]
    ok = [nesting.annotations(pl)[1:] for pl in ribs]
    assert np.mean([arrow for _, arrow in ok]) > 0.85 and all(label for label, _ in ok)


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
