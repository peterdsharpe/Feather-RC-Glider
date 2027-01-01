"""The Aerodynamics tab's data (feather/review/aero.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from feather import design as d
from feather.review import aero, evidence

DESIGN = Path(__file__).parents[1] / "designs" / "feather.json"


@pytest.fixture(scope="module")
def design():
    return d.make_design(d.load_params(DESIGN))


@pytest.fixture(scope="module")
def perf():
    return json.loads(DESIGN.with_suffix(".performance.json").read_text())


def test_the_parts_of_the_drag_add_up_to_the_sink_rate(design, perf):
    """In the straight glide and in the turn, where the speed differs along the span."""
    for bank, prefix in ((0.0, ""), (d.Settings().turn_bank_angle, "turn_")):
        r = aero.build_up(design, aero.design_glide(perf, prefix), bank)
        assert r["total"] == pytest.approx(perf[prefix + "sink_rate"], rel=2e-4)
        assert set(r["sink"]) == set(aero.PARTS)
        assert r["e"] == pytest.approx(perf[prefix + "span_efficiency"], rel=1e-3)


def test_the_open_bottom_s_drag_area_is_split_whole(design):
    step, ribs = aero.rib_and_step_areas(design.params, 2.3)
    assert step + ribs == pytest.approx(d.rib_drag_area(design.params, 2.3))
    assert step > ribs > 0


def test_the_drag_at_a_lift_is_read_near_the_angle_flown():
    """Where the lift passes the same value again past the stall, or only there."""
    polar = dict(alpha=[0, 1, 2, 3, 4], CL=[0.0, 0.5, 1.0, 0.5, 0.25], CD=[0.01, 0.02, 0.03, 0.10, 0.12])
    assert evidence.drag_at(polar, [0.75, 0.75, 1.1], [1.0, 3.0, 2.0])[:2] == pytest.approx([0.025, 0.065])
    assert np.isnan(evidence.drag_at(polar, 1.1, 2.0)[0]) and np.isnan(evidence.drag_at(polar, 0.1, 3.0, within=2)[0])
    assert evidence.to_stall(polar["CL"]) == slice(0, 3)


def test_each_strip_s_drag_adds_up_to_the_wing_s(design, perf):
    """NeuralFoil's answers for the strips, as AeroBuildup asked for them, make the build-up's drag of the wing's and the tail's sections."""
    for bank, prefix in ((0.0, ""), (d.Settings().turn_bank_angle, "turn_")):
        glide = aero.design_glide(perf, prefix)
        sink = aero.build_up(design, glide, bank)["sink"]
        wing, tail = evidence.strips_of(design, glide, bank)
        assert wing["sink"].sum() == pytest.approx(sink["wing_profile"], rel=0.02)  # The flow along the span, 1% in the turn, left out
        assert tail["sink"].sum() == pytest.approx(sink["tail_profile"], rel=0.03)


def test_the_load_along_the_span_carries_the_lift(design, perf):
    for bank, prefix in ((0.0, ""), (d.Settings().turn_bank_angle, "turn_")):
        r = aero.loading(design, aero.design_glide(perf, prefix), bank)
        assert np.all(np.diff(r["eta"]) > 0) and np.all(r["cl"] < r["cl_max"])
        eta, speed = r["eta"], r["Re"] / r["chord"]  # (In some unit)
        width = np.diff(np.concatenate([[-1], (eta[1:] + eta[:-1]) / 2, [1]]))
        along = np.sum(width) / 2 * np.interp(0, eta, speed)  # The airplane's, at the middle
        assert np.sum(r["load"] * speed / along * width) == pytest.approx(np.pi / 2, rel=0.02)  # As the ellipse's
