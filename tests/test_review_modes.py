"""The eigenmodes of the design review: the mass of the air, the equations of motion, and the names of the roots."""

import aerosandbox as asb
import numpy as np
import pytest

from feather import review
from feather.analysis import stability as st
from feather.review import modes

DERIVATIVES = dict(CL=0.77, CD=0.063, CLa=5.2, CDa=0.53, Cma=-1.2, CLq=2.9, CDq=-0.4, Cmq=-8.2, CYb=-0.43, Clb=-0.27, Cnb=0.065, CYp=-0.5, Clp=-0.65, Cnp=-0.075, CYr=0.28, Clr=0.1, Cnr=-0.096)


@pytest.fixture(scope="module")
def plank():
    """A flat wing of 1.4 x 0.2 m, its moments about the middle of its chord."""
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[-0.1, y, 0], chord=0.2, airfoil=asb.Airfoil("naca0010")) for y in (0, 0.7)])
    return asb.Airplane(wings=[wing], xyz_ref=[0, 0, 0])


MASS = asb.MassProperties(mass=0.067, Ixx=3.2e-3, Iyy=4.3e-3, Izz=7.1e-3, Ixz=-3.8e-4)
AT = asb.OperatingPoint(velocity=2.33, alpha_deg=7.0)


def test_the_air_of_a_flat_plate(plank):
    air, share = st.apparent_mass(plank), st._plate(1.4 / 0.2)
    assert 0.9 < share < 1  # Nearly an endless plate's
    strip = share * np.pi * 0.2**2 / 4
    assert air[2, 2] == pytest.approx(strip * 1.4)
    assert air[3, 3] == pytest.approx(strip * 1.4**3 / 12, rel=0.01)  # As a rod's
    assert air[4, 4] == pytest.approx(share * np.pi * 0.2**4 / 128 * 1.4)
    assert abs(air - np.diag(np.diag(air))).max() < 1e-12 and air[0, 0] == pytest.approx(0) and air[1, 1] == pytest.approx(0) and air[5, 5] == pytest.approx(0)


def test_whole_system_without_air_is_aerosandbox_s(plank):
    """In level flight; `asb.get_modes` takes the same matrices. And with air, rigid mass and air's add up."""
    aero, own = DERIVATIVES, asb.get_linearized_dynamics(plank, AT, MASS, DERIVATIVES, g=9.81)
    for air in (None, np.zeros((6, 6))):
        along, across = st.linear_system(plank, AT, MASS, aero, air=air)
        np.testing.assert_allclose(along, own["A_longitudinal"], atol=1e-9)
        np.testing.assert_allclose(across, own["A_lateral"], atol=1e-9)
    air = np.diag([0, 0, 0, MASS.Ixx, 0, 0]) / AT.atmosphere.density()
    flat = asb.OperatingPoint(velocity=2.33, alpha_deg=0.0)
    alone = asb.MassProperties(mass=0.067, Ixx=MASS.Ixx, Iyy=MASS.Iyy, Izz=MASS.Izz)
    double = asb.MassProperties(mass=0.067, Ixx=2 * MASS.Ixx, Iyy=MASS.Iyy, Izz=MASS.Izz)
    np.testing.assert_allclose(st.linear_system(plank, flat, alone, aero, air=air)[1], st.linear_system(plank, flat, double, aero)[1], atol=1e-9)


def test_roots_by_name(plank):
    found, named = st.roots(*st.linear_system(plank, AT, MASS, DERIVATIVES)), asb.get_modes(plank, AT, MASS, DERIVATIVES, g=9.81)
    for mode, pair in found.items():
        slower = max(pair, key=lambda v: (v.real, v.imag))
        assert slower == pytest.approx(complex(named[mode]["eigenvalue_real"], named[mode]["eigenvalue_imag"]), rel=1e-6), mode
        if len(pair) == 2:
            assert st.damping_ratio(pair) == pytest.approx(named[mode]["damping_ratio"])
    assert np.isnan(st.damping_ratio([complex(0.3), complex(-1)]))  # One grows, one does not


def test_the_climb_s_spiral(plank):
    """Feather at full power, 4.05 m/s and 25 deg up: another program's whole equations of motion, nonlinear and differenced, have a spiral that doubles in 2.56 s,
    where level flight's have one that halves in 1.05. `linear_system` has the same, `design.modes_on_path` within a tenth, in a glide too."""
    from feather import design as d

    aero = dict(CL=0.2574, CD=0.0305, CLa=5.1315, CDa=-0.0715, Cma=-0.7251, CLq=6.3224, CDq=-0.4084, Cmq=-4.5915, CYb=-0.2723, Clb=-0.2356, Cnb=0.0555,
                CYp=-0.3623, Clp=-0.5294, Cnp=-0.0375, CYr=0.1584, Clr=0.0990, Cnr=-0.0742)
    feather = plank.copy()
    feather.s_ref, feather.c_ref, feather.b_ref = 0.25389, 0.17819, 1.48906
    mass = asb.MassProperties(mass=0.068146, Ixx=3.3291e-3, Iyy=4.6042e-3, Izz=7.5729e-3, Ixz=-3.9746e-4)
    at = asb.OperatingPoint(velocity=4.05, alpha_deg=0.424)
    spiral = lambda gamma: d.modes_on_path(feather, at, mass, aero, gamma)["spiral"]["eigenvalue_real"]  # noqa: E731
    whole = lambda gamma: st.roots(*st.linear_system(feather, at, mass, aero, gamma))["spiral"][0].real  # noqa: E731
    assert spiral(0.0) == pytest.approx(-0.658, rel=0.01) and whole(0.0) == pytest.approx(spiral(0.0))
    assert whole(25.27) == pytest.approx(0.2707, rel=0.03) and spiral(25.27) == pytest.approx(0.2707, rel=0.1)
    assert spiral(-4.5) == pytest.approx(whole(-4.5), rel=0.1) and spiral(-4.5) < spiral(0.0)


def test_a_roll_dies_out_later_with_the_wake(plank):
    now, late = (modes.roll_dies_out(-0.5, 8e-3, plank, AT, late) for late in (False, True))
    rate = AT.dynamic_pressure() * plank.s_ref * plank.b_ref**2 / (2 * AT.velocity) * 0.5 / 8e-3
    assert now == pytest.approx(1 / rate) and now < late < 2.5 * now  # Half of the lift comes at once


def test_saved_numbers_are_of_the_final_design():
    from feather import design as d

    data = review.saved("modes", d.load_params("designs/feather.json"))
    assert len(data["glides"]) == 6 and all("avl" in g["other"] for g in data["glides"])
    for g in data["glides"]:
        assert 0.4 < g["tail"]["alpha"] / g["tail"]["own"] < 1  # The downwash takes from the tail, and does not add
