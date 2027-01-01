"""The sweeps of feather/review/sweeps.py: each choice is held where it says, the optimum keeps its own, and the page has words for all of them."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from feather import design as d
from feather.review import saved, sweeps

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def optimum():
    import optimize

    params, perf = d.load_params(sweeps.OPTIMUM), json.loads(sweeps.OPTIMUM.with_suffix(".performance.json").read_text())
    return *optimize.of_stock(params, optimize.WING_A), perf


@pytest.mark.parametrize("name", [q for q in sweeps.VALUES if q not in ("divergence", "drive", "tail_weight")])  # (Those change the models)
def test_the_optimum_s_own_value_changes_nothing(optimum, name):
    params, settings, perf = optimum
    p, s, hold = sweeps.setup(name, sweeps.own(name, params, perf, settings), params, settings)
    for k, v in params.items():
        if k != "x_tail" and not isinstance(v, (str, dict, type(None))):
            assert np.allclose(p[k], v, rtol=2e-3), k
    assert s.rib_bays == settings.rib_bays and s.riblets_per_bay == settings.riblets_per_bay
    for k, v in hold.items():
        if k in perf:
            assert v == pytest.approx(perf[k])


def test_points_start_next_to_the_optimum(optimum):
    params, settings, perf = optimum
    found = {name: near for name, _, near in sweeps.points(["span"], params, perf, settings)}
    assert found["span-1.4"] is None and found["span-1.3"] == "span-1.4" and found["span-1.75"] == "span-1.6"
    grid = {name: near for name, _, near in sweeps.points(["map"], params, perf, settings)}
    assert len(grid) == 25 and all(near is None or near in grid for near in grid.values())


def test_the_shares_of_a_campaign_are_all_of_it(optimum):
    params, settings, perf = optimum
    shares = [sweeps.share(k, 8, params, perf, settings) for k in range(1, 9)]
    assert sorted(sum(shares, [])) == sorted(["map", *sweeps.VALUES])


def test_a_point_under_the_optimum_is_told():
    row = lambda value, objective, **more: dict(value=value, objective=objective, met=True, **more)  # noqa: E731
    optimum = row(1.0, 0.26, optimum=True)
    assert sweeps.least(dict(LD_min=[row(0.5, 0.25), optimum]), [], optimum) is None  # Easier limits may well give less
    assert sweeps.least(dict(LD_min=[optimum, row(1.5, 0.25)]), [], optimum)["value"] == 1.5
    assert sweeps.least(dict(span=[row(0.5, 0.25), optimum], rib_bays=[row(0.5, 0.2), optimum]), [], optimum)["sweep"] == "span"


def test_points_that_stopped_short_are_marked():
    row = lambda value, objective, **more: dict(value=value, objective=objective, met=True, **more)  # noqa: E731
    rows = [row(0.8, 0.25), row(1.0, 0.26, optimum=True), row(1.2, 0.27)]  # A longer boom may not cost anything
    sweeps.mark_short("boom_length", rows, 5e-4)
    assert [q.get("short") for q in rows] == [False, None, True]


def test_the_page_has_words_for_each_sweep():
    script = (ROOT / "explorer" / "review" / "sweeps.js").read_text()
    named = re.findall(r"^    (\w+): \{ title:", script, re.M)
    assert set(named) == set(sweeps.VALUES)
    groups = script[script.index("const GROUPS"):script.index("const GRID")]
    assert all(f"'{name}'" in groups for name in sweeps.VALUES)


def test_what_is_saved_is_whole():
    data = saved("sweeps", d.load_params(ROOT / "designs" / "feather.json"))
    if data is None:
        pytest.skip("not computed")
    for name, rows in data["sweeps"].items():
        assert sum(bool(q.get("optimum")) for q in rows) == 1, name
        assert [q["value"] for q in rows] == sorted(q["value"] for q in rows), name
    assert sum(data["drag"]["shares"].values()) == pytest.approx(1)
    # At the speed of least sink, where the sink does not change with the speed, a drag's part of it is its share of the drag
    for change, share in (("wing_drag", "wing_profile"), ("induced_drag", "induced"), ("tail_drag", "tail"), ("small_parts", "small_parts")):
        c = data["changes"][change]
        assert (c["more"]["sink_rate"] - c["less"]["sink_rate"]) / (2 * c["by"]) / data["base"]["sink_rate"] == pytest.approx(data["drag"]["shares"][share], abs=0.025)
