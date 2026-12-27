"""The constructions of 2026-12-27 inside the optimization (`feather.design._problem`): the problem builds and its
constraints' Jacobian is finite at the start, for the built-up wing with rod caps, whose stacks do not fit at the
tip (there the formulas must stay finite) (about 70 s)."""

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
    x0 = opti.debug.value(opti.x, opti.initial())
    jacobian = onp.array(cas.DM(cas.Function("J", [opti.x], [cas.jacobian(opti.g, opti.x)])(x0)))
    assert onp.isfinite(jacobian).all()
    assert 5 < float(opti.value(outputs["build_hours"], opti.initial())) < 40
