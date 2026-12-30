"""The design package (make_package.py): the 3D view's meshes, the folder, and the analyses at a design's own speeds."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

import make_explorer
import make_package
from feather import design as d
from feather.analysis import structures

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "designs" / "design_2026.json"


@pytest.fixture(scope="module")
def saved():
    return d.load_params(DESIGN), json.loads(DESIGN.with_suffix(".performance.json").read_text())


def test_simplified_outline_keeps_its_shape():
    circle = 20 * np.stack([np.cos(a := np.linspace(0, 2 * np.pi, 400, endpoint=False)), np.sin(a)], axis=1)
    thin = make_package._simplified(circle, 0.05)
    assert 20 < len(thin) < 80
    assert np.ptp(thin, axis=0) == pytest.approx([40, 40], abs=0.1)
    square = np.array([(0, 0), (5, 0), (10, 0), (10, 10), (0, 10), (0, 5)], dtype=float)
    assert {tuple(q) for q in make_package._simplified(square, 0.05)} >= {(0, 0), (10, 0), (10, 10), (0, 10)}


def test_part_mesh_sits_where_the_cad_puts_it():
    pytest.importorskip("cadquery")
    from feather.cad import assembly
    from feather.cad.parts import FlatPart, StockPart

    params = dict(wing_dihedral=11.0)
    cap = StockPart(name="cap", group="spar_cap", material="carbon", stock="strip", section=(3.0, 0.3), density=1500.0,
                    path=np.array([(80.0, 0, 5), (78, 400, 5), (70, 800, 3)]))
    rib = FlatPart(name="rib", group="rib", material="balsa", thickness=0.8, density=100.0,
                   outline=np.array([(0, 0), (150, 0), (150, 6), (0, 8)], dtype=float),
                   placement=np.array([(1, 0, 0, 0), (0, 0, 1, 200), (0, 1, 0, 0), (0, 0, 0, 1)], dtype=float))
    band = StockPart(name="band", group="fastening", material="rubber", stock="loop", section=(1.1, 0.8), density=1e3,
                     path=np.array([(0.0, 0, 0), (0, 0, 20), (30, 0, 20), (30, 0, 20)]), mirrored_twin=False, frame="airplane")
    (points, _), = make_package.part_mesh(params, band)  # Up its own section's axis, and a point twice
    assert np.all(np.isfinite(points)) and np.ptp(points[:, 2]) == pytest.approx(20, abs=1.2)
    for part in (cap, rib):
        meshes = make_package.part_mesh(params, part)
        shapes = assembly.placed(params, part)
        assert len(meshes) == len(shapes) == 2  # The right half's and its twin
        for (points, faces), (_, shape) in zip(meshes, shapes):
            box = shape.BoundingBox()
            assert points.min(axis=0) == pytest.approx([box.xmin, box.ymin, box.zmin], abs=0.3)
            assert points.max(axis=0) == pytest.approx([box.xmax, box.ymax, box.zmax], abs=0.3)
            assert faces.max() < len(points)
    view = make_package.cad_mesh(params, [cap, rib])
    assert [g["name"] for g in view] == ["Ribs and riblets", "Spar, leading and trailing edge"]
    assert all(max(g["i"]) < len(g["x"]) and max(np.abs(g["y"])) < 0.81 for g in view)  # In meters


def test_page_is_one_offline_file(tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / "mat 1.svg").write_text("<svg/>")
    data = dict(order=["x"], designs=dict(x=dict(name="x", note="</script>", package={})), trades=None, built="")
    (tmp_path / "analysis" / "page.json").write_text(json.dumps(data))
    pytest.importorskip("plotly")
    html = make_package.write_page(tmp_path).read_text()
    assert not re.search(r"/\*(PLOTLY|THREE|VIEWER|DATA|APP|PACKAGE)\*/", html)
    assert not re.search(r"<(script|link|img)[^>]*(src|href)=[\"']?https?:", html)
    assert html.count("<main>") == html.count("</main>") == 1 and "Feather design explorer</h1>" not in html
    shown = json.loads(re.search(r"window\.FEATHER = (\{.*?\});</script>", html, re.S)[1])
    assert shown["designs"]["x"]["note"] == "</script>"
    assert shown["designs"]["x"]["package"]["files"]["cut"] == ["cut/mat 1.svg"]


def test_other_wings_come_from_their_files(tmp_path):
    numbers = dict(sink_rate=0.17, turn_sink_rate=0.25, mass=0.064, build_hours=10.7)
    for name, kind in (("own", "A"), ("other", "H")):
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(wing_construction=kind)))
        (tmp_path / f"{name}.performance.json").write_text(json.dumps(dict(numbers, span=1.5)))
    others = make_package.other_wings([tmp_path / "own.json", tmp_path / "other.json"], "of the round before")
    assert others["designs"] == [dict(numbers, name="own", construction="A"), dict(numbers, name="other", construction="H")]
    assert others["note"] == "of the round before"


def test_a_folder_of_other_things_is_kept(tmp_path):
    pytest.importorskip("plotly")
    pytest.importorskip("cadquery")
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit):
        make_package.make(DESIGN, tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "mine"


def test_analyses_follow_the_design_s_own_speeds(saved):
    """A design trimmed at a fourth speed: the boom's angle of attack at 2 V0 and the stall from the slowest speed, which
    took `Settings().speed_ratios`' three speeds before, whatever the design flew."""
    params, perf = saved
    dsn = d.make_design(params)
    more = dict(perf)
    n = len(np.ravel(perf["envelope_twists"])) // len(perf["envelope_speeds"])
    twists = np.reshape(np.ravel(perf["envelope_twists"]), (-1, n))
    for key in ("envelope_speeds", "envelope_alphas"):  # The third speed again, a little slower
        v = np.ravel(perf[key])
        more[key] = [v[0], v[1], (v[1] + v[2]) / 2, v[2]]
    more["envelope_twists"] = np.vstack([twists[:2], twists[1:2], twists[2:]]).tolist()
    assert structures.tail_boom(dsn, more)["alpha"] == pytest.approx(structures.tail_boom(dsn, perf)["alpha"], abs=1e-6)
    more.setdefault("turn_speed", 1.05 * perf["speed"])  # Not saved with this design
    if "turn_twist" in perf:
        assert make_explorer._stall(dsn, more)["straight"]["speed"] == pytest.approx(min(perf["envelope_speeds"]))


def test_full_elevator_reaches_the_limit_load_at_the_maneuvering_speed():
    dsn = d.make_design(d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json"))
    coarse = structures.full_elevator(dsn, speeds=[3.0, 4.0, 5.0, 6.0])
    assert np.all(np.diff(coarse["load_factor"]) > 0)
    speed = coarse["maneuvering_speed"]
    assert 4 < speed < 5  # Between the two speeds whose loads stand on either side of the limit
    assert structures.full_elevator(dsn, speeds=[speed])["load_factor"][0] == pytest.approx(structures.N_LIMIT_MIN, rel=0.01)
    assert np.isnan(structures.full_elevator(dsn, speeds=[2.0, 3.0])["maneuvering_speed"])  # Never past it


def test_dive_twist_is_each_dive_s_own():
    """At the dive speed and each dive's angle of attack: the first at no lift, the second at 1 g; far more than in a glide."""
    dsn = d.make_design(d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json"))
    twist = structures.dive_twist(dsn, dict(dive_speed=10.0, dive_alphas=[-2.8, -2.6]))
    ws = d.wing_structure_of(dsn.params)
    glide = d.elastic_twist(dsn, ws, 2.3, 6.7, 1.0)
    for name, alpha, n in (("no_lift", -2.8, 0.0), ("one_g", -2.6, 1.0)):
        assert twist[name] == pytest.approx(d.elastic_twist(dsn, ws, 10.0, alpha, n))
        assert twist[name][0] == 0 and twist[name][-1] < -5 * abs(glide[-1])


def test_the_page_s_joint_and_springs():
    """The root joint's two margins, both with the fitting factor, and the return springs', as the page quotes them."""
    pytest.importorskip("cadquery")
    params = d.load_params(ROOT / "tests" / "data" / "A_h1_b4_x.json")
    j = make_package.joint(params)
    assert j["plate_margin"] == pytest.approx(j["plate_strength"] / (j["fitting_factor"] * j["stress"])) and j["plate_margin"] >= 1.25
    assert j["bond_margin"] >= 1.5
    s = make_package.springs(params, dict(elevator=5.0, envelope_speeds=[2.0, 4.5], dive_speed=10.0))
    assert s["spring_trim"] == pytest.approx(s["margin_trim"] * s["air_trim"]) and s["spring_full"] == pytest.approx(s["margin_full"] * s["air_full"])
    json.dumps(s)


@pytest.fixture(scope="module")
def gentle():
    data = ROOT / "tests" / "data"
    return d.load_params(data / "A_gentle_small.json"), json.loads((data / "A_gentle_small.performance.json").read_text())


def test_the_turn_s_stall_speed(gentle):
    """Where the inner wing's first section stalls with just the lift the turn needs: faster than by the lift going with
    the speed squared, as a slower turn is a tighter one, and slower than the turn itself."""
    params, perf = gentle
    stall = make_explorer._stall(d.make_design(params), perf)["turn_stall"]
    squared = perf["turn_speed"] * min(perf["envelope_speeds"]) / perf["speed"] / (1 + perf["turn_stall_lift_margin"]) ** 0.5
    assert squared < stall["speed"] < perf["turn_speed"]
    assert stall["half"] == "inner" and 0.7 < stall["eta"] < 0.95


def test_slow_modes_say_what_the_eigenvalues_do():
    perf = dict(speed=2.3, envelope_speeds=[2.1, 4.6])
    air = dict(speed=[2.0, 2.1, 2.3, 2.5, 2.7, 9.0], spiral_eigenvalue=[1.4, 0.3, -0.5, 0.01, -0.2, 5.0],
               phugoid_eigenvalue=[-0.4, -0.2, -0.3, 0.9, -0.3, None], phugoid_damping=[0.2, 0.1, 0.4, None, 0.5, None],
               static_margin=[0.3, 0.1, 0.08, 0.05, 0.06, 0.1])
    least = dict(speed=[2.3], spiral_eigenvalue=[-0.01], phugoid_eigenvalue=[-0.3], phugoid_damping=[0.4])
    found = make_package.slow_modes(dict(performance=perf, stability_over_speed=dict(polar=air), stability_at_min_sink=dict(polar=least)))
    grows = {(q["mode"], q["below"]): q for q in found["air"]["polar"]["grows"]}
    assert set(grows) == {("spiral", False), ("divergence", False), ("spiral", True)}  # 0.01 1/s is neutral; past the charts, nothing
    assert grows["spiral", False]["speeds"] == [2.1]
    assert grows["divergence", False]["speeds"] == [2.5]  # A real root is no swoop
    assert grows["divergence", False]["static_margin"] == 0.05
    assert grows["spiral", True]["time_to_double"] == pytest.approx(np.log(2) / 1.4)
    assert found["air"]["polar"]["at_min_sink"]["modes"] == dict(spiral="neutral", phugoid="dies out")


def test_sizes_take_one_source_for_the_least_sink(tmp_path, monkeypatch):
    from feather.analysis import performance

    keys = dict(turn_sink_rate=0.25, mass=0.064, total_ascent=400, build_hours=11, sink_rate=0.2)
    for name, span in (("large", 1.6), ("small", 1.4)):
        (tmp_path / f"{name}.json").write_text("{}")
        (tmp_path / f"{name}.performance.json").write_text(json.dumps(dict(keys, span=span)))
    monkeypatch.setattr(performance, "speed_polar", lambda params: dict(min_sink=dict(sink_rate=0.170)))
    own = dict(name="large", performance=dict(keys, span=1.6), polar=dict(min_sink=dict(sink_rate=0.169)))
    paths = [tmp_path / "large.json", tmp_path / "small.json"]
    rows = make_package.sizes(paths, own, log=lambda _: None)
    assert [(r["name"], r["own"], r["sink_rate"]) for r in rows] == [("small", False, 0.170), ("large", True, 0.169)]
    with pytest.raises(SystemExit):
        make_package.sizes(paths[1:], own, log=lambda _: None)


def test_more_current_costs_time_and_height(gentle):
    _, perf = gentle
    costs = make_package.more_current(perf, dict(cheapest=dict(climb_rate=0.75, battery_current=1.12)))
    assert costs["minutes"] > 0 and 0 < costs["height"] < perf["total_ascent"]
    assert make_package.more_current(perf, dict(cheapest=dict(climb_rate=0.75, battery_current=1.12)), extra=0.0)["height"] == 0


def test_build_twist_asks_for_rudder(gentle):
    from feather.analysis import performance

    params, _ = gentle
    twist = make_package.build_twist(params, performance.optimum(params, "min_sink"))
    assert 0.3 < twist["rudder"] < 3 and 0.3 < twist["sideslip"] < 3
    assert abs(twist["sink_more"]) < 0.01 and abs(twist["sink_more_up"]) < 0.01


def test_hours_left_out_are_counted_from_the_parts():
    minutes = dict(rib=[4, ""], tab_removal=[1, ""], rib_cap=[2, ""])
    bom = [dict(group="rib", parts=f"rib_0{k}_{end}", quantity=2.0) for k in range(6) for end in ("nose", "tail")]
    bom.append(dict(group="brace", parts="te_splice_01 .. te_splice_04 (4)", quantity=8.0))
    bom.append(dict(group="rib_cap", parts="rib_joint_00", quantity=2.0))
    rows = make_package.hours_left_out(dict(construction="A", hours=dict(counts=dict(rib=11.0), minutes=minutes)), bom)
    counts = {what.split(":")[0]: (n, each) for what, n, each in rows}
    assert counts["A rib"] == (1, 9) and counts["A splice under a joint of the trailing-edge strip"][0] == 8
    assert counts["A joint strip under the bottom spar cap, at each rib"][0] == 2
    assert make_package.hours_left_out(dict(construction="H"), bom) == []
