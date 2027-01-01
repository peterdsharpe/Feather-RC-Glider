"""The Aerodynamics tab's data (feather/review/aero.py)."""
import json
from pathlib import Path

import pytest

from feather import design as d
from feather.review import aero

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"


@pytest.fixture(scope="module")
def design():
    return d.make_design(d.load_params(DESIGN))


@pytest.fixture(scope="module")
def perf():
    return json.loads(DESIGN.with_suffix(".performance.json").read_text())


def glide(perf, prefix=""):
    return {k: perf[prefix + k] for k in ("speed", "alpha", "elevator", "gamma", "sink_rate", "rudder", "sideslip") if prefix + k in perf}


def test_the_parts_of_the_drag_add_up_to_the_sink_rate(design, perf):
    """In the straight glide and in the turn, where the speed differs along the span."""
    for bank, prefix in ((0.0, ""), (d.Settings().turn_bank_angle, "turn_")):
        r = aero.build_up(design, glide(perf, prefix), bank)
        assert r["total"] == pytest.approx(perf[prefix + "sink_rate"], rel=2e-4)
        assert set(r["sink"]) == set(aero.PARTS)
        assert r["e"] == pytest.approx(perf[prefix + "span_efficiency"], rel=1e-3)


def test_the_open_bottom_s_drag_area_is_split_whole(design):
    step, ribs = aero.rib_and_step_areas(design.params, 2.3)
    assert step + ribs == pytest.approx(d.rib_drag_area(design.params, 2.3))
    assert step > ribs > 0
