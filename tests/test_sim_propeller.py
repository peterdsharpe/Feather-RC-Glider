"""A propeller's disc in air that crosses it (sim/tables/propeller.py), against closed forms."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("propeller", Path(__file__).parents[1] / "sim/tables/propeller.py")
propeller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(propeller)

### HyperFlight's 5.5 x 3.3 in folding blades, as `feather.cad.pod.blade_outline` has them: radius and chord [m]
TIP, PITCH, TURNS = 0.06985, 0.08382, 99.3
AT = np.array([15.6, 17.5, 20.0, 22.5, 25.5, 31.0, 40.0, 49.0, 57.0, 63.0, 67.0, 69.3]) * 1e-3
CHORD = np.array([3.8, 6.4, 10.8, 12.7, 13.3, 12.7, 10.9, 9.7, 8.6, 7.1, 4.9, 2.4]) * 1e-3
R = np.linspace(AT[0], AT[-1], 40)
C = np.interp(R, AT, CHORD)


def straight(slope, drag=0.0):
    return lambda alpha, k: (slope * alpha, drag)


def test_blades_of_a_helix_pull_more_on_one_side_as_the_closed_form_has_it():
    """Without inflow and for small angles, B/4 rho c a (Omega p / pi - V) (R1^2 - R0^2) / 2 a m/s across: a constant chord, straight lift."""
    chord, slope, along = 0.01, 5.0, 4.0
    r = np.linspace(0.02, TIP, 200)
    *_, moment = propeller.cross_flow(r, np.full_like(r, chord), PITCH / 3, straight(slope), TIP, along, TURNS, induced=False)
    known = 2 / 4 * propeller.RHO * chord * slope * (2 * TURNS * PITCH / 3 - along) * (TIP**2 - 0.02**2) / 2
    assert abs(moment / known - 1) < 0.05


def test_the_moment_is_what_the_thrust_gains_by_turning_faster():
    """w/2 dT/dOmega, whatever the blades, the inflow with it: what the simulator takes from the propeller's data (`Motor::across`)."""
    for along in (1.8, 3.0, 4.6):
        def flown(n):
            return propeller.cross_flow(R, C, PITCH, straight(5.0, 0.03), TIP, along, n, more=0.03)

        gained, torque = (flown(1.01 * TURNS) - flown(0.99 * TURNS))[:2] / (0.02 * 2 * np.pi * TURNS)
        _, _, force, moment = flown(TURNS)
        assert abs(moment / (gained / 2) - 1) < 0.06
        assert abs(np.sqrt(torque / 2 / force) / (2 * TIP) - 0.29) < 0.015  # SIDE_RADIUS in sim/flight/src/airplane/power.rs


def test_the_force_is_that_of_a_fin_as_large_as_the_blades_from_the_side():
    """Ribner (NACA Rep. 819 and 820, 1945): of their side's projected area, an aspect ratio of 8, in the flow at the disc."""
    for along in (3.0, 4.0, 6.0):
        thrust, _, force, _ = propeller.cross_flow(R, C, PITCH, straight(5.7, 0.03), TIP, along, TURNS)
        inflow = (np.sqrt(along**2 / 4 + thrust / (2 * propeller.RHO * np.pi * TIP**2)) - along / 2) / along
        swifter = (1 + inflow) * ((1 + inflow) + (1 + 2 * inflow) ** 2) / (1 + (1 + 2 * inflow) ** 2)
        side = propeller.BLADES / 2 * np.trapezoid(C * np.sin(np.arctan2(PITCH / (2 * np.pi), R)), R)
        fin = 0.5 * propeller.RHO * along * swifter * side * 2 * np.pi * 8 / 10
        assert 0.75 < force / fin < 1.3, (along, force / fin)


def test_the_designs_own_blades_cross_the_air_as_the_simulator_has_it():
    """The chosen 4.7 x 2.4 in blades, with the section fitted to small propellers (`feather.blades`): the same two laws, and the same place of the torque's change, so the simulator's constants hold for them."""
    from feather import blades

    r, chord, beta, tip = blades.outline(blades.sizes(dict(propeller_diameter=4.7 * 0.0254, propeller_pitch=2.4 * 0.0254, propeller_chord=13e-3)))
    n = 10000 / 60
    polar = lambda alpha, k: blades.section(alpha, 2 * np.pi * n * r[k] * chord[k] / blades.nu, chord[k] / r[k], 0.9)  # noqa: E731
    for along in (3.0, 4.0):
        thrust, torque, force, moment = propeller.cross_flow(r, chord, 2.4 * 0.0254, polar, tip, along, n)
        own = np.array([blades.elements(r, chord, beta, tip, along, k * n, 0.9)[:2] for k in (1.0, 1.01, 0.99)])[:, :, 0]
        gained, torque_gained = (own[1] - own[2]) / (0.02 * 2 * np.pi * n)
        assert abs(thrust / own[0, 0] - 1) < 0.03 and abs(torque / own[0, 1] - 1) < 0.03
        assert abs(moment / (gained / 2) - 1) < 0.06 and abs(np.sqrt(torque_gained / 2 / force) / (2 * tip) - 0.29) < 0.015
