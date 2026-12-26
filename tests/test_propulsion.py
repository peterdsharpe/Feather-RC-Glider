"""The CasADi powertrain and climb of feather.propulsion, against the numpy ones of feather.analysis.mission."""

import functools
from pathlib import Path

import aerosandbox as asb
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from feather import design as d
from feather import hardware as hw
from feather import propulsion as pr
from feather.analysis import mission as m

analysis = functools.partial(asb.AeroBuildup, model_size="medium")


@pytest.fixture(scope="module")
def design_2023():
    return d.make_design(d.load_params(ROOT / "designs" / "design_2023.json"))


def mission_climb_rate(dsn, airspeed, climb_rate):
    """`mission.climb`'s climb rate less the effect of the drag of the motor and brick, which it leaves out."""
    q = 0.5 * pr.rho * np.asarray(airspeed) ** 2
    weight = dsn.mass_props_TOGW.mass * hw.g
    return climb_rate - airspeed * q * hw.pod_excrescence_drag_area / weight


@pytest.mark.parametrize("folding", [False, True])
def test_fit_matches_data(folding):
    """The smoothed interpolation passes within 0.0005 of each CT and CP point."""
    _, data, _ = pr.propellers[folding]
    for key in ["CT", "CP"]:
        fit = pr.smooth_interp(data["J"], data["J"], data[key])
        assert np.max(np.abs(fit - data[key])) < 5e-4


def test_powertrain_matches_mission():
    airspeed, throttle = (x.ravel() for x in np.meshgrid(np.linspace(0, 8, 9), [0.5, 0.75, 1.0]))
    expected = m.powertrain(throttle, airspeed)
    opti = asb.Opti()
    power = pr.powertrain(opti, airspeed, throttle)
    sol = opti.solve(verbose=False)
    for key in ["thrust", "battery_current", "motor_current"]:
        assert sol(power[key]) == pytest.approx(expected[key], rel=0.01)


def test_folding_powertrain():
    opti = asb.Opti()
    power = pr.powertrain(opti, np.array([0.0, 6.0]), folding=True)
    sol = opti.solve(verbose=False)
    assert np.all(sol(power["thrust"]) > 0)
    assert np.all(sol(power["battery_current"]) < hw.esc_current_max)
    ### The motor and propeller torques balance: the current gives the propeller's shaft power
    kv = hw.motor_kv * np.pi / 30
    torque = (sol(power["motor_current"]) - hw.motor_no_load_current) / kv
    assert torque * sol(power["rpm"]) * np.pi / 30 == pytest.approx(sol(power["shaft_power"]), rel=1e-6)


def test_climb_matches_mission(design_2023):
    speeds = [4.0, 5.5, 7.0]
    expected = mission_climb_rate(design_2023, np.array(speeds), m.climb(design_2023, speeds).climb_rate[0])
    for speed, rate in zip(speeds, expected):
        opti = asb.Opti()
        trim, climb_rate, _ = pr.climb(opti, design_2023, analysis, init_speed=speed)
        opti.subject_to(trim.op_point.velocity == speed)
        sol = opti.solve(verbose=False)
        assert sol(climb_rate) == pytest.approx(rate, rel=0.02)


def test_best_climb_matches_mission(design_2023):
    c = m.climb(design_2023, np.arange(4.5, 7.51, 0.25))
    best = m.best_climb_rate(c)
    expected = mission_climb_rate(design_2023, best["airspeed"], best["climb_rate"])
    opti = asb.Opti()
    trim, climb_rate, power = pr.climb(opti, design_2023, analysis)
    opti.maximize(climb_rate)
    sol = opti.solve(verbose=False)
    assert opti.stats()["success"]
    assert sol(climb_rate) == pytest.approx(expected, rel=0.03)
    assert sol(trim.op_point.velocity) == pytest.approx(best["airspeed"], abs=0.5)
    assert sol(power["battery_current"]) < hw.esc_current_max
