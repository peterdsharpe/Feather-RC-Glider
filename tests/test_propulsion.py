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
    expected = m.climb(design_2023, speeds).climb_rate[0]
    for speed, rate in zip(speeds, expected):
        opti = asb.Opti()
        trim, climb_rate, _ = pr.climb(opti, design_2023, analysis, init_speed=speed)
        opti.subject_to(trim.op_point.velocity == speed)
        sol = opti.solve(verbose=False)
        assert sol(climb_rate) == pytest.approx(rate, rel=0.02)


def test_the_thrust_line_in_the_climb():
    """A design that says how its motor stands is trimmed under the pull along its shaft, and the optimizer's climb agrees with the mission's; one that does not is trimmed as before, through the CG.
    By hand: the elevator takes the thrust's moment about the CG."""
    plain = {k: v for k, v in d.load_params(ROOT / "designs" / "feather_A.json").items() if k not in ("motor_down", "motor_right")}
    speed, found = 4.0, {}
    for down in (None, 0.0, 9.0):
        params = plain if down is None else {**plain, "motor_down": down, "motor_right": 0.0}
        dsn = d.make_design(params)
        found[down] = c = m.climb(dsn, [speed], [1.0])
        if down is not None:
            opti = asb.Opti()
            from feather import transition
            trim, rate, _ = pr.climb(opti, dsn, transition.wing_analysis(params, model_size="medium"), init_speed=speed, folding=True, extra_drag_area=d.exposed_drag_area(params) + d.rib_drag_area(params, speed))
            opti.subject_to(trim.op_point.velocity == speed)
            sol = opti.solve(verbose=False)
            assert sol(rate) == pytest.approx(c.climb_rate[0, 0], abs=0.01) and sol(trim.deflections_deg["Elevator"]) == pytest.approx(c.elevator[0, 0], abs=0.05)
    cg, thrust = dsn.mass_props_TOGW, float(found[9.0].power["thrust"][0, 0])
    arm = lambda down: (cg.z_cg - -8e-3) * np.cos(np.radians(down)) - (cg.x_cg - params["x_nose"]) * np.sin(np.radians(down))  # Of the CG above the thrust line [m]  # noqa: E731
    op = asb.OperatingPoint(velocity=speed, alpha=float(found[9.0].alpha[0, 0]))
    air = lambda e: transition.wing_analysis(params, model_size="medium")(airplane=_at(dsn, e), op_point=op).run()["m_b"]  # noqa: E731
    e = float(found[9.0].elevator[0, 0])
    per_deg = (air(e + 0.5) - air(e - 0.5))
    expected = -thrust * (arm(0.0) - arm(9.0)) / per_deg
    assert arm(0.0) > 0.02 and abs(arm(9.0)) < 0.015
    assert float(found[0.0].elevator[0, 0]) - e == pytest.approx(expected, rel=0.35) and expected > 2  # (Its own angle of attack differs a little)
    assert found[0.0].elevator[0, 0] > found[None].elevator[0, 0] + 1


def _at(dsn, elevator):
    out = dsn.airplane.with_control_deflections({"Elevator": elevator})
    out.xyz_ref = list(dsn.mass_props_TOGW.xyz_cg)
    return out


def test_best_climb_matches_mission(design_2023):
    c = m.climb(design_2023, np.arange(4.5, 7.51, 0.25))
    best = m.best_climb_rate(c)
    expected = best["climb_rate"]
    opti = asb.Opti()
    trim, climb_rate, power = pr.climb(opti, design_2023, analysis)
    opti.maximize(climb_rate)
    sol = opti.solve(verbose=False)
    assert sol.stats()["success"]
    assert sol(climb_rate) == pytest.approx(expected, rel=0.03)
    assert sol(trim.op_point.velocity) == pytest.approx(best["airspeed"], abs=0.5)
    assert sol(power["battery_current"]) < hw.esc_current_max
