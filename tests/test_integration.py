"""The constructions of 2026-12-27 inside the optimization (`feather.design._problem`): the problem builds and its
constraints' Jacobian is finite at the start, for the built-up wing with rod caps, whose stacks do not fit at the
tip (there the formulas must stay finite) (about 70 s)."""

import dataclasses
import json
from pathlib import Path

import casadi as cas
import numpy as onp
import pytest

import optimize
from feather import constructions as cs
from feather import design as d
from feather import geometry as geo

DATA = Path(__file__).parent / "data"
DESIGNS = Path(__file__).parent.parent / "designs"


def test_problem_builds_with_a_finite_jacobian():
    params = {k: v for k, v in d.load_params(DATA / "design_2026.json").items() if k != "wing_line_x_over_c"}
    params.update(wing_construction="A", construction_settings=dict(cap_stock="rod 0.5 mm"))
    params.update(cs.initial_variables(len(geo.wing_stations(params))))
    guess = json.loads((DATA / "design_2026.performance.json").read_text())
    opti, design, outputs = d._problem(optimize.SETTINGS, params, free=True, guess=guess)
    # AeroSandbox 5's unknowns are its own arrays: CasADi differentiates their translation (`opti.casadi`), and
    # `opti.array` brings the result back, to evaluate at the start
    jacobian = onp.asarray(opti.value(opti.array(cas.jacobian(opti.casadi(opti.g), opti.casadi(opti.x))), opti.initial()),
                           dtype=float)
    assert onp.isfinite(jacobian).all()
    assert 5 < float(opti.value(outputs["build_hours"], opti.initial())) < 40


def test_cap_ends_are_unknowns():
    """A design that says where its cap layers end has those as unknowns in place of the layers at the stations, unless
    held by either name. A layer ended at the root still moves the constraints: no direction is left in which nothing
    changes (as a free ballast's position without ballast was)."""
    params = {k: v for k, v in d.load_params(DATA / "design_2026.json").items() if k != "wing_line_x_over_c"}
    params.update(wing_construction="A", construction_settings={})
    params.update(cs.initial_variables(len(geo.wing_stations(params))), cap_ends=[0.5, 0.0])
    guess = json.loads((DATA / "design_2026.performance.json").read_text())
    settings = optimize.SETTINGS
    for name in ("cap_ends", "cap_layers"):
        opti, design, outputs = d._problem(dataclasses.replace(settings, held=(name,)), params, free=True, guess=guess)
        assert design.params["cap_ends"] == [0.5, 0.0] and "cap_ends_in_order" not in outputs["_requirements"]
        n_held = opti.nx
    opti, design, outputs = d._problem(settings, params, free=True, guess=guess)
    assert "cap_layers" not in design.params and opti.nx == n_held + 2
    assert {"cap_ends_in_order", "wing_cap_compressive_strength_at_cap_ends"} <= set(outputs["_requirements"])
    x, ends, g = opti.casadi(opti.x), opti.casadi(design.params["cap_ends"]), opti.casadi(opti.g)
    value = lambda e: onp.asarray(opti.value(opti.array(e), opti.initial()), dtype=float)  # noqa: E731
    columns = onp.argmax(onp.abs(value(cas.jacobian(ends, x))), axis=1)
    slopes = value(cas.jacobian(g, x))[:, columns]
    assert onp.allclose(value(ends).ravel(), [0.5, 0.0]) and onp.isfinite(slopes).all()
    order = 3  # Rows of cap_ends_in_order, which move with the ends whatever the wing does
    assert onp.all((onp.abs(slopes) > 1e-6).sum(axis=0) > order + 20)


@pytest.mark.parametrize("ends", [{}, {"cap_ends": [0.6, 0.2]}])
def test_page_margins_are_the_optimizers(ends):
    """The explorer's members' margins (`analysis.structures.construction_margins`) are the optimizer's constraints at
    the same loads: H's, with its foam nose, at the start of an analysis; also where each cap layer ends."""
    from feather.analysis import structures

    params = {k: v for k, v in d.load_params(DATA / "design_2026.json").items() if k != "wing_line_x_over_c"}
    params.update(wing_construction="H", construction_settings=dict(cap_stock="strip 0.3 x 3 mm"))
    params.update(cs.initial_variables(len(geo.wing_stations(params))), **ends)
    # As design.analyze sets them: the span and foam that an analysis holds
    settings = dataclasses.replace(optimize.SETTINGS, span=params["span"], foam_density=params["foam_density"])
    opti, design, outputs = d._problem(settings, params, free=False)
    value = lambda e: onp.asarray(opti.value(e, opti.initial()), dtype=float)  # noqa: E731
    page = structures.construction_margins(d.make_design(params), {"aft_moment_ultimate": value(outputs["aft_moment_ultimate"])})
    assert "nose_skin_wrinkling" in page["margins"]
    tipping = page["margins"].pop("te_strip_tipping", None)  # Not the optimizer's: the count of ribs decides it (`Settings.rib_bays`)
    assert tipping is None or len(tipping) == len(page["eta"])
    for name, margin in page["margins"].items():
        assert onp.allclose(onp.asarray(margin, dtype=float) * onp.ones(len(page["eta"])), value(outputs[f"wing_{name}"]), rtol=1e-6, atol=1e-9), name
    assert ("margins_at_cap_ends" in page) == bool(ends)
    for name, margin in page.get("margins_at_cap_ends", {}).items():
        assert len(margin) == len(page["y_cap_ends"]) == 2
        assert onp.allclose(margin, value(outputs[f"wing_{name}_at_cap_ends"]), rtol=1e-6, atol=1e-9), name


def test_wing_a_starts_from_the_saved_design():
    """What optimize.py solves first, `WING_A` with the riblets' spacing free, starts from the saved optimum as it was saved, its requirements
    met; and the settings of its last stage are those the saved optimum was solved with. The design to build is that one, its body moved."""
    start = DESIGNS / "feather_solved.json"
    params, guess = d.load_params(start), json.loads(start.with_suffix(".performance.json").read_text())
    stocked, settings = optimize.of_stock(params, optimize.WING_A)
    assert stocked == params  # Already of whole riblets and a core that is sold
    built = d.load_params(DESIGNS / "feather.json")
    for key, value in optimize.body_forward(params, optimize.BODY_FORWARD).items():
        assert value == built[key] if isinstance(value, (str, bool, dict)) or value is None else onp.allclose(value, built[key]), key
    saved = json.loads(start.with_suffix(".settings.json").read_text())
    assert d.Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()}) == settings
    opti, design, outputs = d._problem(optimize.WING_A, params, free=True, guess=guess)
    x0 = opti.initial()
    g, low, high = (onp.ravel(onp.asarray(opti.value(e, x0), dtype=float)) for e in (opti.g, opti.lbg, opti.ubg))
    assert onp.isfinite(g).all() and max((low - g).max(), (g - high).max()) < 0.01
    for key in ("span", "sink_rate", "turn_sink_rate", "mass", "build_hours", "objective"):
        assert float(opti.value(outputs[key], x0)) == pytest.approx(guess[key], rel=2e-3), key


def test_the_span_is_a_preference_not_a_constraint():
    """Wing A's settings leave the span free (Peter, 2026-12-30): 1.50 m is where the objective's weights put it with today's models, and it moves
    when they change. A span held for a sweep stays in that sweep's own settings."""
    settings = optimize.WING_A
    assert settings.free_span and "span" not in settings.held
    low, high = settings.span_bounds
    assert low < 0.5 * 1.5 and high > 2 * 1.5
