"""The Design tab's data (feather/review/decisions.py): complete, and true to the optimizer's own problem."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import optimize
from feather import design as d
from feather import review
from feather.review import decisions

ROOT = Path(__file__).parents[1]
DESIGN = ROOT / "designs" / "feather.json"


@pytest.fixture(scope="module")
def built():
    return d.load_params(DESIGN), json.loads(DESIGN.with_suffix(".performance.json").read_text())


@pytest.fixture(scope="module")
def page(built):
    return decisions.data(*built, {}, review.saved("decisions", built[0]))


def test_every_decision_has_its_words_and_its_inside(built):
    words, ids = decisions.short(*built), [k for cards in decisions.CARDS.values() for k in cards]
    assert sorted(ids) == sorted(words) and len(set(ids)) == len(ids)
    for title, value, sentence in words.values():
        assert title and value and not value.endswith(".") and sentence.endswith(".") and "nan" not in value + sentence
        assert "<" not in title + value + sentence  # The drawings print them too
    script = (ROOT / "explorer" / "review" / "decisions.js").read_text()
    inside = {a or b for a, b in re.findall(r"INSIDE(?:\.(\w+)|\['([\w-]+)'\]) = ", script)}
    assert inside == set(ids)


def test_every_requirement_of_the_optimizer_is_in_the_table(page):
    _, solved, _ = decisions.optimum()
    assert set(page["requirements"]) == {k.removeprefix("multiplier_") for k in solved if k.startswith("multiplier_")}


def test_prices_are_the_multipliers_times_their_steps(page):
    _, solved, _ = decisions.optimum()
    assert page["requirements"]["roll_control"]["price"] == pytest.approx(1e3 * 0.01 * solved["multiplier_roll_control"])
    assert page["requirements"]["static_margin"]["price"] == pytest.approx(1e3 * 0.01 * sum(solved["multiplier_static_margin"]))


def test_the_objective_s_words_and_weights(page):
    """Each term of the optimizer's has its words; the weights are its settings'; and an airplane solved for an earlier objective is given no points of today's."""
    o = page["objective"]
    assert o["count"] == 61 and all(t["what"] and t["why"].endswith(".") and t["basis"] for t in o["terms"])
    assert o["earlier"] == (not decisions.in_points(decisions.optimum()[1])) and all((t["points"] is None) == o["earlier"] for t in o["terms"])
    costs = {t["key"]: t["costs"] for t in o["terms"]}
    assert costs["hours"] == optimize.POINTS["points_per_hour"] and costs["span"] == pytest.approx(0.1 * optimize.POINTS["points_per_span"])
    assert o["point"] * (costs["straight"] + costs["turn"]) == pytest.approx(1)  # [points for 1 mm/s in both]
    # Calm air and wind, as `optimize` has them
    for k, flown in (("calm", optimize.CALM), ("windy", optimize.WINDY)):
        assert [q[k] for q in o["speeds"]] == pytest.approx((flown / 2).tolist(), abs=2e-3) and o["spread"][k][2] == pytest.approx(0.5, abs=2e-3)


def test_the_objective_of_a_design_solved_in_points(built, monkeypatch):
    """Its terms are the optimizer's own, and its multipliers, in points, are priced by what a point is worth there."""
    perf = dict(built[1], objective_sink_rate=0.25, turn_sink_rate=0.25, objective=5.0, **{f"points_{k}": 1.0 for k in decisions.TERMS})
    params, solved, _ = decisions.optimum()
    monkeypatch.setattr(decisions, "optimum", lambda: (params, {**perf, **{k: v for k, v in solved.items() if k.startswith("multiplier_")}}, optimize.WING_A))
    o = decisions.objective(perf)
    assert not o["earlier"] and o["total"] == 5.0 and all(t["points"] == 1.0 for t in o["terms"])
    assert decisions.point(perf) == pytest.approx(0.0025)
    q = decisions.requirements(built[0], perf)["roll_control"]
    assert q["points"] == pytest.approx(0.01 * solved["multiplier_roll_control"]) and q["price"] == pytest.approx(2.5 * q["points"])


def test_saved_settings_of_an_earlier_problem():
    """Settings that are gone are left out; and every term of the optimizer's objective has a name on the page."""
    assert d.saved_settings(dict(hours_weight=0.001, speed_ratios=[0.9, 2.0])) == d.Settings(speed_ratios=(0.9, 2.0))
    source = (ROOT / "feather" / "design.py").read_text()
    terms = re.findall(r"^        (\w+)=", source[source.index("    points = dict("):source.index("    if foam_wing:\n        points[")], re.M)
    assert set(terms) | {"smoothing"} == set(decisions.TERMS)


def test_what_the_built_design_misses(page):
    """The optimum meets every limit; its body moved forward, three are missed."""
    assert min(min(v) for v in page["optimum"]["spare"].values()) > -1e-3
    assert {k for k, q in page["requirements"].items() if q["missed"]} == {"spiral", "confidence", "roll_control"}


def test_the_optimum_stands_where_the_tail_limits_cross(page):
    """Its own angle and size, in the map computed by other functions than the optimizer's: each limit just met."""
    m = page["tail"]
    i, j = m["angles"].index(pytest.approx(page["solved"]["vtail_dihedral"])), m["sizes"].index(1.0)
    assert m["static_margin"][i][j] == pytest.approx(0.16, abs=1e-3)
    assert m["roll_control"][i][j] == pytest.approx(0.15, abs=1e-3)
    assert m["boom_twist"][i][j] == pytest.approx(5.0, abs=0.01)
    spirals = np.array(page["dihedral"]["spiral"])[page["dihedral"]["angles"].index(pytest.approx(decisions.optimum()[0]["wing_dihedral"]))]
    assert spirals.max() == pytest.approx(-np.log(2) / 4, abs=1e-3)


def test_the_boom_twists_more_at_full_travel(page):
    b = page["boom_twist"]
    assert b["twist"] <= b["at_travel"] <= b["twist"] * b["travel"] / b["rudder"]  # Equal where the optimizer asked at the full travel


def test_the_pylons_tail(built):
    """Upright, it has no more drag than with a slope, by either method, and weighs little more, and takes more twist to the rear ring of glue; and its figure's outlines are as high as the strut and as wide as its plan."""
    tails = decisions.pylon_tails(*built)
    up, slope = tails["upright"], tails["sloping"]
    assert up["mass"] < slope["mass"] + 0.15 and tails["rear"][0] > 1.3 * tails["rear"][1] and up["glide"] < 1.03 * slope["glide"] and up["hoerner"] < slope["hoerner"] and up["turn"] < slope["turn"]
    low, x1 = tails["boom"][1], tails["x_tail"]
    assert all(x == x1 for x, _ in up["end"]) and slope["end"][0] == [x1, low] and slope["end"][-1][1] == tails["top"]
    width, z = np.array(slope["rear"]).T
    assert slope["blunt"] == pytest.approx(2 * np.trapezoid(width, z) / 100, rel=1e-6)
    from feather import hardware as hw

    # In the turn the model counts less than the sections, which stall as the low strut does not; and the sleeve of one line, for a third of a gram, would take a quarter of the margin
    assert 1e4 * hw.exposed_drag_areas["wing_mount"] + 0.2 < tails["modeled"] < 0.7 * up["turn"]
    assert tails["thinner"] < 0.4 and 1 < tails["twisted"][1] < 0.8 * tails["twisted"][0]
    assert up["hoerner"] < 1e4 * hw.exposed_drag_areas["wing_mount"] + 0.05 and up["glide"] == pytest.approx(1e4 * hw.exposed_drag_areas["wing_mount"], abs=0.1)
