"""The constructions of 2026-12-27 inside the optimization (`feather.design._problem`): the problem builds and its
constraints' Jacobian is finite at the start, for the built-up wing with rod caps, whose stacks do not fit at the
tip (there the formulas must stay finite) (about 70 s)."""

import dataclasses
import json
from pathlib import Path

import casadi as cas
import numpy as onp

import optimize
from feather import constructions as cs
from feather import design as d
from feather import geometry as geo

DESIGNS = Path(__file__).parent.parent / "designs"


def test_problem_builds_with_a_finite_jacobian():
    params = {k: v for k, v in d.load_params(DESIGNS / "design_2026.json").items() if k != "wing_line_x_over_c"}
    params.update(wing_construction="A", construction_settings=dict(cap_stock="rod 0.5 mm"))
    params.update(cs.initial_variables(len(geo.wing_stations(params))))
    guess = json.loads((DESIGNS / "design_2026.performance.json").read_text())
    opti, design, outputs = d._problem(optimize.settings_for(optimize.SETTINGS, params), params, free=True, guess=guess)
    # AeroSandbox 5's unknowns are its own arrays: CasADi differentiates their translation (`opti.casadi`), and
    # `opti.array` brings the result back, to evaluate at the start
    jacobian = onp.asarray(opti.value(opti.array(cas.jacobian(opti.casadi(opti.g), opti.casadi(opti.x))), opti.initial()),
                           dtype=float)
    assert onp.isfinite(jacobian).all()
    assert 5 < float(opti.value(outputs["build_hours"], opti.initial())) < 40


def test_page_margins_are_the_optimizers():
    """The explorer's members' margins (`analysis.structures.construction_margins`) are the optimizer's constraints at
    the same loads: H's, with its foam nose, at the start of an analysis."""
    from feather.analysis import structures

    params = {k: v for k, v in d.load_params(DESIGNS / "design_2026.json").items() if k != "wing_line_x_over_c"}
    params.update(wing_construction="H", construction_settings=dict(cap_stock="strip 0.3 x 3 mm"))
    params.update(cs.initial_variables(len(geo.wing_stations(params))))
    # As design.analyze sets them: the span and foam that an analysis holds
    settings = dataclasses.replace(optimize.SETTINGS, span=params["span"], foam_density=params["foam_density"])
    opti, design, outputs = d._problem(settings, params, free=False)
    value = lambda e: onp.asarray(opti.value(e, opti.initial()), dtype=float)  # noqa: E731
    page = structures.construction_margins(d.make_design(params), {"aft_moment_ultimate": value(outputs["aft_moment_ultimate"])})
    assert "nose_skin_wrinkling" in page["margins"]
    for name, margin in page["margins"].items():
        assert onp.allclose(onp.asarray(margin, dtype=float) * onp.ones(len(page["eta"])), value(outputs[f"wing_{name}"]), rtol=1e-6, atol=1e-9), name
