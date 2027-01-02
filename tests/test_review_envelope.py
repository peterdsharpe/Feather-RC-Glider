"""The speeds, load factors and dives that the page's envelope shows (feather/review/envelope.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import review
from feather.review import envelope

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"


def test_a_dive_by_hand():
    """Without drag a fall of V^2 / 2g gives the speed; with a drag of the weight at 10 m/s it never gets past that."""
    weight, V = 0.657, np.linspace(1, 9, 30)
    glides = lambda k: dict(speed=list(V), LD=[1.0] * len(V), gamma=list(-np.degrees(np.arcsin(k * V**2))))  # noqa: E731
    assert envelope.dive(glides(1e-9), weight, 0.0, 6.9, 90)["height"] == pytest.approx(6.9**2 / 2 / hw.g, rel=0.01)
    assert envelope.dive(glides(0.01), weight, 2.0, 10.1, 90) is None
    assert envelope.steepest_speed(glides(0.01), weight) == pytest.approx(10.0)


def test_a_gust_is_relieved_by_the_airplane_that_rises_with_it():
    heavy, light = (envelope.gust_relief(m, 0.0, 0.254, 0.178, 5.0) for m in (1e4, 0.067))
    assert heavy == pytest.approx(1.0, abs=0.01)  # It stays where it is, and the lift builds up in full
    assert 0.1 < light < 0.4


def test_what_was_computed():
    """Full up elevator: less than the wing's stall at every speed, for the pitch rate relieves it; by about the hand formula's n - 1 = V^2 tau delta / (g l), and under it, as the airplane is stable."""
    params = d.load_params(DESIGN)
    saved, hand = review.saved("envelope", params), envelope.by_hand(params)
    stall = json.loads(DESIGN.with_name("feather.performance.json").read_text())["stall_CL"]
    for V, n in zip(saved["speed"], saved["pull"]):
        if n is not None and V > 3:
            assert 1 < n < V**2 * 0.5 * 1.225 * 0.254 * stall / (0.0669 * hw.g) + 0.2
            assert n < 1 + V**2 * hand["effectiveness"] * np.radians(geo.ruddervator_travel(params) + saved["sudden"]["trim"]) / (hw.g * hand["arm"])
    assert saved["sudden"]["n"][0] == pytest.approx(1, abs=0.02)
    at = np.interp(saved["sudden"]["speed"], saved["speed"], [np.nan if n is None else n for n in saved["pull"]])
    assert max(saved["sudden"]["n"]) == pytest.approx(at, rel=0.05)
