"""Smoke tests of feather.analysis.performance and feather.analysis.stability, on the 2023 design."""

import json
from pathlib import Path

import aerosandbox as asb
import numpy as np
import pytest

from feather import design as d
from feather.analysis import performance as pf
from feather.analysis import stability as st


@pytest.fixture(scope="module")
def params():
    return d.load_params(pf.DESIGN_2023)


@pytest.fixture(scope="module")
def min_sink(params):
    return pf.optimum(params, "min_sink")


def test_min_sink_matches_design_model(min_sink):
    # feather.design.analyze, as optimize.py saved it
    expected = json.loads(Path(pf.DESIGN_2023).with_suffix(".performance.json").read_text())
    assert min_sink["sink_rate"] == pytest.approx(expected["sink_rate"], abs=0.002)
    assert min_sink["speed"] == pytest.approx(expected["speed"], abs=0.05)  # Flat: 0.04 m/s of speed changes the sink by under 0.1%
    assert min_sink["CL"] == pytest.approx(expected["CL"], abs=0.02)  # The minimum is flat: CL ~ 1/V^2


def test_speed_polar(params):
    polar = pf.speed_polar(params, speeds=np.linspace(3.2, 8, 5))
    assert polar["stall"]["speed"] < polar["min_sink"]["speed"] < polar["best_glide"]["speed"]
    assert np.all(polar["sink_rate"] >= polar["min_sink"]["sink_rate"] - 1e-4)
    assert np.all(polar["LD"] <= polar["best_glide"]["LD"] + 1e-3)
    assert np.all(np.diff(polar["CL"]) < 0)


def test_speed_polar_in_smooth_air_and_its_stability(params):
    """Every glide from the stall up trims, outward from minimum sink, and none is a trim beyond the stall; the stability
    over speed is there at each, and the margin near minimum sink is the design's."""
    slowest = 1.05 * pf.stall(params, n_crit=11)["speed"]
    polar = pf.speed_polar(params, speeds=np.linspace(slowest, 6.0, 5), n_crit=11)
    assert polar["n_crit"] == 11
    assert np.all(np.isfinite(polar["sink_rate"]))
    assert np.all(polar["alpha"] <= polar["stall"]["alpha"] + 1)
    ordinary = pf.speed_polar(params, speeds=[3.4])
    result = st.over_speed(params, ordinary)
    expected = json.loads(Path(pf.DESIGN_2023).with_suffix(".performance.json").read_text())
    assert result["static_margin"][0] == pytest.approx(expected["static_margin"], abs=0.03)
    assert result["short_period_damping"][0] > 0.3
    # The speed margin is what the elevator's slope along the trimmed glides says
    slow, fast = (pf.speed_polar(params, speeds=[V]) for V in (3.27, 3.53))
    design = pf._design(params)
    airplane, op_point = design.airplane, asb.OperatingPoint(velocity=3.4, alpha_deg=float(ordinary["alpha"][0]))
    airplane.xyz_ref = list(design.mass_props_TOGW.xyz_cg)
    Cm = [float(np.ravel(pf.analysis(params)(airplane=airplane.with_control_deflections(deflections_deg={"Elevator": float(ordinary["elevator"][0]) + e}),
                                             op_point=op_point).run()["Cm"])[0]) for e in (-0.5, 0.5)]
    slope = (fast["elevator"][0] - slow["elevator"][0]) / (slow["CL"][0] - fast["CL"][0])
    assert result["speed_margin"][0] == pytest.approx((Cm[0] - Cm[1]) * slope, abs=0.02)
    assert result["phugoid_eigenvalue"][0] * result["phugoid_damping"][0] < 0  # A mode that grows has a negative damping ratio
    missing = st.over_speed(params, dict(speed=[2.0], alpha=[np.nan], elevator=[np.nan]))
    assert np.isnan(missing["static_margin"][0])


def test_allen_thermal():
    # The calm morning of the brief: r2 ~ 20 m, r1 ~ 3 m, mean ~ 0.37 m/s, peak ~ 0.9 m/s
    thermal = pf.allen_thermal(z=30, zi=500, w_star=1)
    assert thermal["r2"] == pytest.approx(20, abs=0.5)
    assert thermal["r1"] == pytest.approx(3.2, abs=0.2)
    assert thermal["w_mean"] == pytest.approx(0.37, abs=0.01)
    assert thermal["w_peak"] == pytest.approx(0.92, abs=0.02)
    r = np.linspace(0, thermal["r2"], 2001)
    w = pf.allen_updraft(r, thermal)
    area_mean = np.trapezoid(w * 2 * r, r) / thermal["r2"] ** 2
    assert area_mean == pytest.approx(thermal["w_mean"], rel=0.05)  # Allen's shape fit is approximate


def test_circling_polar(params, min_sink):
    # Up to the 25 deg that feather.design asks the designs to turn at
    circle = pf.circling_polar(params, bank_angles=[15, 20, 25], min_sink=min_sink)
    assert np.all(np.diff(circle["radius"]) < 0)
    assert np.all(np.diff(circle["sink_rate"]) > 0)
    assert circle["sink_rate"][0] > min_sink["sink_rate"]
    assert 15 <= circle["best"]["bank_angle"] <= 25
    assert circle["best"]["climb_rate"] > 0


def test_modes(params, min_sink):
    table = st.modes(params, min_sink)
    names = {row["mode"] for row in table}
    assert names == {"phugoid", "short_period", "roll_subsidence", "dutch_roll", "spiral"}
    rows = {row["mode"]: row for row in table}
    assert rows["short_period"]["eigenvalue"].real < 0
    assert rows["roll_subsidence"]["time_constant"] > 0
    assert len(st.format_modes(table).splitlines()) == 6


def test_neutral_point_by_method(params, min_sink):
    result = st.neutral_point_by_method(params, min_sink)
    for name in st.METHODS:
        entry = result[name]
        assert entry["x_np"] == pytest.approx(result["x_cg"] + entry["static_margin"] * result["mac"])
        assert entry["wing"]["CLa"] > 0 and entry["tail"]["CLa"] > 0


def test_cg_range(params, min_sink):
    r = st.cg_range(params, min_sink=min_sink, x_cgs=None)
    assert np.all(np.diff(r["static_margin"]) < 0)  # Moving the CG aft destabilizes
    sm0 = np.interp(r["x_cg_design"], r["x_cg"], r["static_margin"])
    expected = json.loads(Path(pf.DESIGN_2023).with_suffix(".performance.json").read_text())
    assert sm0 == pytest.approx(expected["static_margin"], abs=0.01)  # As feather.design has it


def test_least_sink_is_the_polar_s_least():
    """Wing A in very smooth air has a second, poorer minimum of sink: from a start of 0.184 m/s at 2.17 m/s the solver
    went to it (0.190 m/s at 2.52 m/s, while the polar had 0.185 at 2.19)."""
    design = d.make_design(d.load_params(Path(__file__).parent / "data" / "A_gentle_small.json"))
    polar = pf.speed_polar(design, speeds=[2.19, 2.25, 2.3, 2.5, 2.8], n_crit=11)
    assert polar["min_sink"]["sink_rate"] <= np.nanmin(polar["sink_rate"]) + 1e-6
    assert polar["min_sink"]["speed"] == pytest.approx(polar["speed"][np.nanargmin(polar["sink_rate"])], abs=0.06)
    assert polar["best_glide"]["LD"] >= np.nanmax(polar["LD"]) - 1e-3


def test_airfoil_error_is_the_wing_s_own():
    """More drag of the wing's sections costs that share of theirs; less maximum lift is that much less trimmed lift at the
    stall, and hardly any at low lift; and afterwards the glides are NeuralFoil's again."""
    design = d.make_design(d.load_params(pf.ROOT / "tests" / "data" / "A_gentle_small.json"))
    alphas = np.arange(0.0, 12.01, 0.5)
    asis = pf.trimmed_sweep(design, alphas)
    with pf.airfoil_error(design.params, drag=1.2):
        draggy = pf.trimmed_sweep(design, alphas)
    with pf.airfoil_error(design.params, max_lift=0.9):
        weak = pf.trimmed_sweep(design, alphas)
    ratio = draggy["CD"] / asis["CD"]
    assert np.all((1.05 < ratio) & (ratio < 1.2))  # The induced drag and the tail's stay
    assert draggy["CL"] == pytest.approx(asis["CL"], rel=0.01)
    assert pf._stall_of(weak)["CL"] == pytest.approx(0.9 * pf._stall_of(asis)["CL"], rel=0.02)
    assert weak["CL"][:4] == pytest.approx(asis["CL"][:4], rel=0.01)
    assert pf.trimmed_sweep(design, alphas)["CL"] == pytest.approx(asis["CL"])


def test_pitch_wander_finds_the_next_balance():
    """A moment that pushes the nose away from its trim and holds it 0.4 deg above and 0.3 below; and one that never turns back."""
    import types

    def method(moment):
        return lambda airplane, op_point: types.SimpleNamespace(run=lambda: {"Cm": moment(op_point.alpha_deg - 3.0)})

    trim = types.SimpleNamespace(alpha_deg=3.0)
    assert st.pitch_wander(method(lambda a: a * (0.4 - a) * (a + 0.3)), None, trim) == pytest.approx(0.4, abs=0.02)
    assert st.pitch_wander(method(lambda a: a), None, trim) == np.inf
    assert st.pitch_wander(method(lambda a: -a), None, trim) == 0.0  # Stable: it stays
