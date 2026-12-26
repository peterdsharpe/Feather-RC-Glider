"""Smoke tests of feather.analysis.validation and feather.analysis.structures on the 2023 design."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from feather import design as d
from feather import geometry as geo
from feather.analysis import structures as st
from feather.analysis import validation as val


@pytest.fixture(scope="module")
def flight():
    params = d.load_params(ROOT / "designs" / "design_2023.json")
    return val.flight_conditions(params)


@pytest.fixture(scope="module")
def loads(flight):
    dsn, perf, conditions = flight
    return val.spanwise_loads(dsn, conditions["min_sink"])


def test_airfoil(flight, tmp_path):
    dsn, perf, _ = flight
    results = val.compare_airfoil(
        geo.make_wing_airfoil(dsn.params),
        perf["reynolds"],
        re_factors=(1.0,),
        n_crits=(9.0,),
        alphas=np.arange(0, 8.01, 1.0),
    )
    xf, nf = results[0]["xfoil"], results[0]["neuralfoil_medium"]
    assert len(xf["alpha"]) >= 6  # XFoil converges at most angles
    assert np.max(np.abs(nf["cd_optimism"])) < 0.2
    assert len(val.summarize_airfoil(results)) == 2
    val.plot_airfoil_validation(results, tmp_path / "airfoil.png")
    assert (tmp_path / "airfoil.png").exists()


def test_3d(flight):
    dsn, perf, conditions = flight
    out = val.compare_3d(dsn, conditions["min_sink"])
    assert out["AeroBuildup"]["CL"] == pytest.approx(perf["CL"], rel=0.02)
    for name in ("LiftingLine", "VortexLatticeMethod"):
        assert out[name]["CL"] == pytest.approx(perf["CL"], rel=0.1)
        # Without the drag that AeroBuildup leaves out too (the stopped propeller), which perf["LD"] has
        assert out[name]["LD"] == pytest.approx(out["AeroBuildup"]["LD"], rel=0.15)


def test_spanwise_loads(flight, loads, tmp_path):
    dsn, _, conditions = flight
    slow = val.spanwise_loads(dsn, conditions["slow"])
    assert np.min(loads["stall_margin"]) > np.min(slow["stall_margin"]) > 0
    val.plot_spanwise_loads(dict(min_sink=loads, slow=slow), dsn, tmp_path / "loads.png")


def test_wing_structure(flight, loads, tmp_path):
    dsn, perf, _ = flight
    n = st.limit_load_factor(perf, loads)
    assert 3 < n["n_limit"] < 10
    spar = st.spar_options(dsn.params)[0]
    one = st.wing_bending(dsn, loads, 1.0, spar)
    # Net load on a half wing: half the lift less its weight, at the centroid of the lift
    assert 0.02 < one["bending_moment"][0] < 0.08
    assert 0 < one["tip_deflection"] < 0.025
    spars = st.compare_spars(dsn, loads, n["n_limit"])
    assert spars[0]["spar_margin"] > 0 and spars[0]["wing_margin"] > 0
    ult = st.wing_bending(dsn, loads, 8.0, spar)
    st.plot_wing_bending(dict(one=("n = 1", one), ultimate=("n = 8", ult)), tmp_path / "bending.png", spar.name)


def test_tail_boom(flight):
    dsn, perf, _ = flight
    boom = st.tail_boom(dsn, perf)
    assert boom["lift"] > 0
    assert 0 < boom["heave"] < 0.02
    assert 0 < boom["twist"] < 10
    assert max(boom["failure_indices"].values()) < 1


def test_wing_aeroelasticity(flight):
    dsn, _, conditions = flight
    ae = st.wing_aeroelasticity(dsn, conditions["min_sink"])
    assert ae["flutter_speed"] > 8  # Faster than level flight
    assert ae["divergence_speed"] > 0
