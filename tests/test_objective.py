"""The objective in points (`feather.design.Settings`, `optimize.POINTS`): what Peter took and refused must come out as he chose."""
import numpy as np
import pytest

import optimize
from feather import design as d

P = optimize.POINTS


def points(straight=0.211, turn=0.264, hours=10.9, span=1.489, height=374.0, divergence=1.0):
    """The terms of `_problem`'s objective that a trade moves; `divergence`: that speed over the one required."""
    enough = d.Settings().divergence_enough
    return (50 * np.log(straight) + 50 * np.log(turn) + P["points_per_hour"] * hours + P["points_per_span"] * span - P["points_for_height"] * np.log(height)
            - P["points_for_divergence"] * enough * (1 - divergence ** (-1 / enough)))


def test_airspeed_weights():
    w = d.airspeed_weights(optimize.RATIOS, 1.28, 0.27)
    assert w.sum() == pytest.approx(1) and (w > 0).all() and np.dot(w, optimize.RATIOS) == pytest.approx(1.29, abs=0.02)
    assert d.airspeed_weights((1.0, 2.0), 1.0, 1e-3) == pytest.approx([1, 0], abs=2e-3)
    assert d.airspeed_weights(optimize.RATIOS[::-1], 1.28, 0.27) == pytest.approx(w[::-1])
    total = sum(P["objective_weights"]) + sum(P["extra_objective_weights"])
    assert total == pytest.approx(1, abs=5e-3) and np.count_nonzero(P["extra_objective_weights"]) == 5  # The smooth air's glides, as held to L/D


@pytest.mark.parametrize("taken, refused", [
    (dict(), dict(straight=0.2076, turn=0.2606, height=209.0)),  # He left 100 mAh in, for 165 m, though it costs 3.4 mm/s
    (dict(straight=0.2116, turn=0.2646, divergence=1.208), dict()),  # He gave 0.6 mm/s for a divergence speed 20% higher
    (dict(straight=1.044 * 0.211, turn=1.008 * 0.264, hours=10.4), dict(hours=16.4)),  # Wing A, not H with its foam nose
    (dict(height=500.0), dict(height=374.0)),  # More height is better, if nothing else moves
])
def test_his_choices(taken, refused):
    assert points(**taken) < points(**refused)


def test_a_point_is_one_percent_of_sink():
    assert points(straight=0.211 * 1.01, turn=0.264 * 1.01) - points() == pytest.approx(1, abs=0.01)
