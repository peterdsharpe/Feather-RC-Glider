"""The Design tab's data (feather/review/decisions.py): complete, and true to the optimizer's own problem."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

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


def test_the_objective_is_the_sum_of_its_terms(page):
    o = page["objective"]
    assert sum(v for _, v in o["terms"]) == pytest.approx(o["total"])
    assert 0 <= dict(o["terms"])["smoothing"] < 1  # [mm/s] What is left once the named terms are taken
    assert o["count"] == 61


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
