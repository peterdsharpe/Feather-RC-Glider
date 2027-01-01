"""What the page says of the drive (feather/review/propulsion.py): its powers add up, it agrees with the page's own climb, and other drives follow from the same motor model."""
import json
from pathlib import Path

import numpy as np
import pytest

from feather import blades
from feather import design as d
from feather import hardware as hw
from feather.analysis import mission
from feather.review import propulsion as review

DESIGNS = Path(__file__).parents[1] / "designs"


@pytest.fixture(scope="module")
def given():
    """The design, and a page of it whose climbs have a plain drag, not AeroBuildup's: quick, and as consistent."""
    small = dict(propeller_diameter=4.7 * 0.0254, propeller_pitch=2.4 * 0.0254, propeller_chord=13e-3)
    params, perf = {**d.load_params(DESIGNS / "feather.json"), **small}, json.loads((DESIGNS / "feather.performance.json").read_text())
    mass, throttle, speed = perf["mass"], [1.0, 0.8, 0.6, 0.4], np.linspace(2.2, 6.0, 20)
    power = mission.powertrain(np.array(throttle)[:, None], speed[None, :], battery_resistance=hw.battery(params)["resistance"], folding=blades.of(params))
    drag = np.broadcast_to(0.006 * speed**2, power["thrust"].shape)
    rate = (power["thrust"] - drag) * speed / (mass * hw.g)

    def condition(i):
        j = int(np.argmax(rate[i]))
        return dict(throttle=throttle[i], airspeed=float(speed[j]), climb_rate=float(rate[i, j]), rpm=float(power["rpm"][i, j]), thrust=float(power["thrust"][i, j]), battery_current=float(power["battery_current"][i, j]) + hw.avionics_current)

    climb = dict(throttle=throttle, airspeed=speed.tolist(), climb_rate=rate.tolist(), drag=drag.tolist(), power={k: v.tolist() for k, v in power.items()})
    page = dict(power=dict(climb=climb, fastest=condition(0), cheapest=condition(2)), mass=dict(total=mass, cg=[0.1, 0.0, 0.0235]), polar=dict(min_sink=dict(sink_rate=perf["sink_rate"])), package={})
    return params, perf, page


@pytest.fixture(scope="module")
def data(given):
    pytest.importorskip("cadquery")
    return review.data(*given)


def test_the_cells_power_is_all_accounted_for(data):
    for b in data["budget"].values():
        losses = sum(v for k, v in b.items() if k.startswith("lost_"))
        assert all(v > 0 for v in b.values())
        assert b["cell"] == pytest.approx(losses + b["drag"] + b["height"], rel=1e-6)


def test_the_designs_own_drive_is_the_pages_climb(given, data):
    now, page = data["drives"][0], given[2]["power"]["fastest"]
    for key in ("climb_rate", "rpm", "thrust"):
        assert now[key] == pytest.approx(page[key], rel=1e-6)
    assert now["motor_efficiency"] < now["back_emf"] / now["motor_voltage"]  # No motor does better than its back-EMF's share


def test_motor_and_propeller_meet_where_the_climb_is(data):
    for k, flight in (("fastest", "climb"),):
        run = data["climbs"][k]
        for torque in (data["motors"][k]["torque"], data["flights"][flight]["torque"]):
            assert np.interp(run["rpm"], data["rpm"], torque) == pytest.approx(run["torque"], rel=5e-3)


def test_the_chosen_blades_are_on_the_chart_as_the_design_flies_them(data):
    """The design's own blades among those on sale climb as the design does; 4.7 in at a low pitch beats 5.5 in, and molded blades beat printed ones at every diameter."""
    q, now = {b["key"]: b for b in data["choices"]["blades"]}, data["drives"][0]
    assert q["cam"]["full"]["ascent"] == pytest.approx(now["ascent"], rel=1e-6) and q["cam"]["full"]["climb_rate"] == pytest.approx(now["climb_rate"], rel=1e-6)
    assert q["cam"]["full"]["ascent"] > 1.1 * q["hyperflight"]["full"]["ascent"] and q["flatter"]["full"]["ascent"] > q["haoye"]["full"]["ascent"]
    assert all(b["high"]["ascent"] >= b["full"]["ascent"] for b in q.values())
    for molded, printed in zip(*(data["choices"]["lines"][k] for k in ("molded", "printed"))):
        assert molded["ascent"] > printed["ascent"] and molded["climb_rate"] > printed["climb_rate"] - 0.02
    assert review.flatter(4.5, 3.0, 0.0) == pytest.approx(3.0) and 2.3 < review.flatter(4.5, 3.0, 3.0) < 2.5
    assert data["propeller"]["sold"][0]["shops"][0]["url"].startswith("https://")


def test_a_gear_is_a_motor_of_a_lower_kv():
    """With nothing lost in it, 2 : 1 gives the shaft twice the torque for the same current; the motor's own speed is twice the propeller's."""
    speed = np.array([3.0, 4.0])
    geared = mission.powertrain(1.0, speed, folding=True, motor_kv=hw.motor_kv / 2)
    motor_torque = (geared["motor_current"] - hw.motor_no_load_current) / (hw.motor_kv * np.pi / 30)
    assert np.allclose(geared["shaft_power"], motor_torque * 2 * geared["rpm"] * np.pi / 30, rtol=1e-6)


def test_rewinding_keeps_the_windings_heat_at_a_torque():
    for kv in (3000, 6000, 9000):
        q = review.rewound(kv)
        assert q["winding"] * (kv / hw.motor_kv) ** 2 == pytest.approx(review.WINDING)


def test_the_thrust_line_is_the_models(given):
    """As `propulsion.with_thrust_line` has the moment, and by hand: 0.25 m ahead of the CG and 31 mm under it, 9 deg take the line some 8 mm over it."""
    params, _, page = given
    t = review.thrust_line(params, page["mass"]["cg"], 0.36, page["mass"]["total"])
    by_hand = (page["mass"]["cg"][0] - params["x_nose"]) * np.sin(np.radians(9)) - (page["mass"]["cg"][2] - t["motor_z"]) * np.cos(np.radians(9))
    assert t["over"][9] == pytest.approx(by_hand, abs=1e-9)
    assert t["moment"][0] > 0 > t["moment"][9]


def test_the_motors_warming_is_between_its_bounds():
    h = review.warming(dict(full=(3.1, 6000.0, 7.8)))
    least, most = h["cases"]["full"]
    assert np.all(np.diff(least["rise"]) > 0) and np.all(most["rise"][1:] > least["rise"][1:])
    assert most["rise"][1] < most["watts"] * h["seconds"][1] / h["heat_capacity"]  # Never faster than with no cooling
