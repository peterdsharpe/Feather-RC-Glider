"""Smoke tests of feather.analysis.mission on the 2023 design."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from feather import design as d
from feather import hardware as hw
from feather.analysis import mission as m


def test_static_test_consistent():
    """The motor model's resistance agrees with Buzzard's static test within 10%."""
    check = m.static_test_check()
    for key in ["resistance_from_thrust", "resistance_from_current"]:
        assert check[key] == pytest.approx(hw.motor_resistance, rel=0.1)
    assert 0.4 < check["thrust_at_current"] < 0.6  # [N], against 0.59 N measured


def test_powertrain():
    r = m.powertrain([1.0, 0.5], [0.0, 5.0])
    assert np.all(r["battery_current"] < hw.esc_current_max)
    assert r["thrust"][0] > r["thrust"][1] > 0
    assert 0 < r["total_efficiency"][1] < r["propeller_efficiency"][1] < 1
    ### The motor and propeller torques balance: the current gives the propeller's shaft power
    kv = hw.motor_kv * np.pi / 30
    torque = (r["motor_current"] - hw.motor_no_load_current) / kv
    assert np.allclose(torque * r["rpm"] * np.pi / 30, r["shaft_power"], rtol=1e-6)


@pytest.fixture(scope="module")
def result():
    return m.analyze_mission(
        d.load_params(ROOT / "designs" / "design_2023.json"),
        n_speeds=8,
        throttles=[1.0, 0.85, 0.7],
    )


def test_climb_and_mission(result, tmp_path):
    fastest, cheapest = result["fastest"], result["cheapest"]
    assert 1.5 < fastest["climb_rate"] < 3.5  # [m/s]
    assert fastest["airspeed"] > result["perf"]["speed"]
    assert cheapest["energy_per_height"] <= fastest["energy_per_height"]
    ### Energy balance: the propulsive power covers the drag and the gain in height
    c = result["climb"]
    weight = result["design"].mass_props_TOGW.mass * hw.g
    trimmed = np.isfinite(c.climb_rate)  # NaN where the ruddervators cannot trim the climb
    assert np.mean(trimmed) > 0.5
    assert np.allclose(
        (c.power["thrust"] * c.airspeed)[trimmed], (c.drag * c.airspeed + weight * c.climb_rate)[trimmed], rtol=2e-3
    )
    mission = result["mission_cheapest"]
    assert np.all(np.diff(mission["climbs"]) < 0)
    assert np.all((mission["flight_time"] > 10 * 60) & (mission["flight_time"] < 60 * 60))
    m.plot_climb_performance(result, tmp_path / "climb_performance.png")
    m.plot_mission(result, tmp_path / "mission.png")
    assert "Min sink" in m.summary({"2023": result})


def test_climb_keeps_the_points_that_trim(result):
    """A speed too slow to fly is NaN, and the speeds beside it keep their climbs."""
    alone = m.climb(result["design"], [4.0], [1.0])
    c = m.climb(result["design"], [0.8, 4.0], [1.0])
    assert np.isnan(c.climb_rate[0, 0]) and np.isnan(c.elevator[0, 0])
    assert c.climb_rate[0, 1] == pytest.approx(alone.climb_rate[0, 0], abs=1e-4)


def test_the_climb_is_on_the_design_s_own_propeller():
    """The folding propeller's data and diameter for a design that has it: at full throttle at the optimizer's climb speed, its
    current, shaft speed and (within the wing's twist) climb rate."""
    data = ROOT / "tests" / "data"
    params, perf = d.load_params(data / "A_gentle_small.json"), json.loads((data / "A_gentle_small.performance.json").read_text())
    c = m.climb(d.make_design(params), [0.97 * perf["climb_speed"]], [1.0])
    assert c.power["battery_current"][0, 0] == pytest.approx(perf["climb_current"], rel=0.01)
    assert c.power["rpm"][0, 0] == pytest.approx(perf["climb_rpm"], rel=0.01)
    assert c.climb_rate[0, 0] == pytest.approx(perf["climb_rate"], rel=0.05)
    rigid = m.powertrain(1.0, 4.0)
    assert m.powertrain(1.0, 4.0, folding=True)["battery_current"] > 1.05 * rigid["battery_current"]
