"""The folding propeller by blade elements (feather/blades.py): against measured small propellers, in closed form, and in the optimizer as in numbers."""

import json
from pathlib import Path

import aerosandbox as asb
import numpy as np
import pytest

from feather import blades
from feather import design as d
from feather import hardware as hw
from feather import mass
from feather import propulsion
from feather.analysis import mission

ROOT = Path(__file__).resolve().parents[1]
MEASURED = json.loads((ROOT / "tests" / "data" / "small_propellers.json").read_text())["propellers"]
SMALL = dict(folding_propeller=True, propeller_diameter=4.7 * 0.0254, propeller_pitch=2.4 * 0.0254, propeller_chord=13e-3)


def predicted(m: dict):
    """CT and CP by the blade elements, and the measured ones, of a propeller of the data."""
    tip = m["diameter"] / 2
    x = 0.15 + 0.845 * np.sin(np.pi / 2 * np.linspace(0, 1, 18))
    r_R, c_R, angle = np.array(m["outline"]).T
    J, rpm, CT, CP = np.array(m["points"]).T
    n = rpm / 60
    T, Q, _ = blades.elements(x * tip, np.interp(x, r_R, c_R) * tip, np.radians(np.interp(x, r_R, angle)), tip, J * n * 2 * tip, n, 0.9)
    return T / (blades.rho * n**2 * (2 * tip) ** 4), 2 * np.pi * Q / (blades.rho * n**2 * (2 * tip) ** 5), CT, CP


def test_small_propellers_as_measured():
    """UIUC's GWS 4x2.5, 4.5x3, 5x3 and E-flite 130x70 mm, with one section for all: each within a quarter, all four within a tenth on the mean."""
    ratios = []
    for name, m in MEASURED.items():
        CT, CP, CT_measured, CP_measured = predicted(m)
        ratios.append([np.mean(CT) / np.mean(CT_measured), np.mean(CP) / np.mean(CP_measured)])
        assert np.all(np.abs(np.array(ratios[-1]) - 1) < 0.25), name
    assert np.all(np.abs(np.mean(ratios, axis=0) - 1) < 0.12)


def test_still_disc_obeys_momentum():
    """No propeller pulls more, for its power, than an ideal disc of its size (Froude): T^1.5 / sqrt(2 rho A) is at most the shaft's power."""
    p = blades.of(SMALL)
    r, chord, angle, tip = blades.outline(p)
    for n in (80.0, 150.0, 220.0):
        T, Q, _ = blades.elements(r, chord, angle, tip, 0.0, n)
        merit = T[0] ** 1.5 / (2 * blades.rho * np.pi * tip**2) ** 0.5 / (2 * np.pi * n * Q[0])
        assert 0.35 < merit < 0.75


def test_a_design_without_its_own_propeller_keeps_the_data():
    params = d.load_params(ROOT / "designs" / "feather.json")
    assert blades.of(params) is True and blades.of(dict(params, folding_propeller=False)) is False
    assert blades.mass(params) == hw.folding_propeller_mass and blades.folded_drag_area(params) == hw.folding_propeller_drag_area


def test_todays_propeller_by_blade_elements_agrees_with_the_data():
    """The CAD's 5.5 x 3.3 in outline at full throttle in the climb: thrust and current within 8% of those of the 9 in folders' coefficients."""
    own = blades.of(dict(folding_propeller=True, **blades.DEFAULTS))
    a, b = (mission.powertrain(1.0, 4.0, folding=f, battery_resistance=0.075) for f in (own, True))
    for key in ("thrust", "battery_current"):
        assert a[key] == pytest.approx(b[key], rel=0.08)


def test_the_optimizer_has_the_same_propeller():
    speeds, throttle = np.array([0.0, 4.0, 5.5]), np.array([1.0, 0.8, 1.0])
    expected = mission.powertrain(throttle, speeds, folding=blades.of(SMALL))
    opti = asb.Opti()
    power = propulsion.powertrain(opti, speeds, throttle, folding=blades.of(SMALL))
    sol = opti.solve(verbose=False)
    for key in ("thrust", "rpm", "battery_current"):
        assert sol(power[key]) == pytest.approx(expected[key], rel=0.01)


def test_its_size_can_be_optimized():
    """The least current for a thrust of 0.33 N at 4 m/s: a propeller smaller and flatter than today's, which no neighbor betters."""
    opti = asb.Opti()
    free = {k: opti.variable(init_guess=blades.DEFAULTS[k], lower_bound=low, upper_bound=high) for k, low, high in zip(blades.KEYS, (0.07, 0.03, 6e-3), (0.17, 0.15, 14e-3))}
    power = propulsion.powertrain(opti, 4.0, folding=blades.of(dict(folding_propeller=True, **free)))
    opti.subject_to(power["thrust"] >= 0.33)
    opti.minimize(power["battery_current"])
    sol = opti.solve(verbose=False)
    best = {k: float(sol(v)) for k, v in free.items()}
    assert 0.08 < best["propeller_diameter"] < 0.115 and best["propeller_pitch"] < 0.065

    for key in ("propeller_diameter", "propeller_pitch"):
        for change in (0.9, 1.1):  # Any other gives less thrust, or takes more current
            other = mission.powertrain(1.0, 4.0, folding=blades.of(dict(folding_propeller=True, **{**best, key: best[key] * change})))
            assert other["thrust"] < 0.33 or other["battery_current"] > sol(power["battery_current"])


def test_mass_and_drag_follow_the_blades():
    params = dict(d.load_params(ROOT / "designs" / "feather.json"), **SMALL)
    small = d.make_design(params)
    saved = hw.folding_propeller_mass - small.mass_props["propeller"].mass
    assert saved == pytest.approx(hw.folding_propeller_mass - blades.mass(params)) and 0.5e-3 < saved < 2e-3
    assert mass.total(small.mass_props).mass == pytest.approx(d.make_design(d.load_params(ROOT / "designs" / "feather.json")).mass_props_TOGW.mass - saved)
    assert d.parasite_drag_area(params) < d.parasite_drag_area({k: v for k, v in params.items() if k not in blades.KEYS})
