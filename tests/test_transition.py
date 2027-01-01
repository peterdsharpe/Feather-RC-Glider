"""feather.transition: under an open-bottomed wing the flow is turbulent from the spar on, in every analysis; the tail's is
free. Two earlier patches forced nothing, silently, so these compare drags."""

from pathlib import Path

import aerosandbox as asb
import casadi as cas
import numpy as np
import pytest

from feather import constructions as cs
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import handling
from feather import transition

DESIGN = Path(__file__).parent / "data" / "design_2026.json"
OP = asb.OperatingPoint(velocity=3.3, alpha_deg=4.0)


def built_as(construction: str) -> dict:
    params = {k: v for k, v in d.load_params(DESIGN).items() if k != "wing_line_x_over_c"}
    params.update(wing_construction=construction, construction_settings={}, **cs.initial_variables(len(geo.wing_stations(params))))
    return params


def drags(aero) -> np.ndarray:  # Of the wing and of the tail [N]
    return np.array([float(np.ravel(component.D)[0]) for component in aero["wing_aero_components"]])


@pytest.mark.parametrize("construction", ["A", "H"])
@pytest.mark.parametrize("op_point", [OP, asb.OperatingPoint(velocity=3.3, alpha_deg=4.0, beta_deg=3.0, r=0.5)], ids=["straight", "turn"])
def test_wing_forced_and_tail_free(construction, op_point, monkeypatch):
    for name, value in dict(n_crit=9.0, lift=1.0, drag=1.0).items():  # NeuralFoil's own, as AeroSandbox's analyses have it
        monkeypatch.setattr(hw, f"vtail_section_{name}", value)
    params = built_as(construction)
    airplane = d.make_design(params).airplane.with_control_deflections(deflections_deg={"Elevator": -5.0, "Rudder": 3.0})
    x_spar = params["spar_x_over_c"]
    assert transition.lower_transition(params) == x_spar < 0.5
    aero = drags(transition.wing_analysis(params, model_size="medium")(airplane, op_point).run())
    # AeroSandbox's own, with the tail's plain airfoil: nothing forced, and everything
    plain, wings = airplane.copy(), [wing.copy() for wing in airplane.wings]
    for xsec in wings[1].xsecs:
        xsec.airfoil = geo.vtail_section(params, xsec.chord)
    plain.wings = wings
    free, forced = (drags(asb.AeroBuildup(plain, op_point, model_size="medium", xtr_lower=x).run()) for x in (1.0, x_spar))
    assert forced[0] > 1.01 * free[0]
    assert aero[0] == pytest.approx(forced[0], rel=2e-3)  # The tail's upwash moves a little
    # The tail alone, without the wing's downwash, which its transition moves
    tails = [asb.Airplane(wings=[a.wings[1]], s_ref=1, c_ref=1, b_ref=1) for a in (airplane, plain)]
    tail = drags(transition.wing_analysis(params, model_size="medium")(tails[0], op_point).run())
    free_tail, forced_tail = (drags(asb.AeroBuildup(tails[1], op_point, model_size="medium", xtr_lower=x).run()) for x in (1.0, x_spar))
    assert tail == pytest.approx(free_tail, rel=1e-9) and abs(forced_tail / free_tail - 1) > 0.003
    # The tail's own method, which the other analyses call, gives nearly the same: at the panel's mean chord all along
    assert aero == pytest.approx(drags(asb.AeroBuildup(airplane, op_point, model_size="medium", xtr_lower=x_spar).run()), rel=0.03)
    # An analysis that leaves the wing free is an error, not a silence
    for method in (asb.AeroBuildup, asb.LiftingLine):
        with pytest.raises(ValueError, match="laminar"):
            method(airplane, op_point, model_size="medium").run()


def test_wing_sections_forced():
    params = built_as("A")
    design = d.make_design(params)
    mac = design.wing.mean_aerodynamic_chord()
    x_spar = params["spar_x_over_c"]
    section, stations = d.mean_chord_airfoil(params, mac), d.mean_chord_airfoils(params, mac)
    free = asb.KulfanAirfoil(name="free", **section.kulfan_parameters)
    flow = dict(alpha_deg=4.0, Re=3e4, model_size="medium")
    assert section.get_aero_from_neuralfoil(**flow) == free.get_aero_from_neuralfoil(**flow, xtr_lower=x_spar)
    assert free.get_aero_from_neuralfoil(**flow)["Bot_Xtr"] > 0.9 > x_spar + 0.02 > d.section_aero(design, 3.3, 4.0, 1.0)[1]["Bot_Xtr"]
    # The lifting line's lift laws and the stall's c_l,max
    Re = np.full(len(stations), 3e4)
    for law, key in ((handling._linear_law, "zero_lift_alpha"), (handling.section_cl_max, "cl_max")):
        assert np.max(np.abs(law(stations, Re, "medium")[key] - law(free, Re, "medium")[key])) > 1e-4


def test_other_constructions_stay_free():
    params = built_as("A'")
    analysis = transition.wing_analysis(params, model_size="medium")
    assert analysis.func is transition.OpenBottomBuildup and analysis.keywords["xtr_lower"] == 1
    airplane = d.make_design(params).airplane  # Its tail's own method, in AeroSandbox's analysis, gives nearly the same (at its mean chord), and asks for no transition
    assert drags(analysis(airplane, OP).run()) == pytest.approx(drags(asb.AeroBuildup(airplane, OP, model_size="medium").run()), rel=0.03)
    printed = d.load_params(DESIGN.parent.parent.parent / "designs" / "design_2023.json")
    assert transition.wing_analysis(printed).func is transition.SharedDragBuildup and type(d.make_design(printed).vtail.xsecs[0].airfoil) is asb.Airfoil
    assert type(d.mean_chord_airfoil(params, 0.15)) is asb.KulfanAirfoil


def test_spar_as_a_design_variable():
    """The transition moves with the spar: values and the slope of the wing's drag as with numbers, all else held."""
    params = built_as("A")
    airplane = d.make_design(params).airplane
    drag = lambda x: transition.wing_analysis({**params, "spar_x_over_c": x}, model_size="medium")(airplane, OP).run()["D"]  # noqa: E731
    opti = asb.Opti()
    x0, h = params["spar_x_over_c"], 1e-3
    x = opti.variable(init_guess=x0)
    symbolic = opti.casadi(drag(x))
    (symbol,) = cas.symvar(symbolic)  # The variable, scaled
    values = [opti.array(v) for v in (symbolic, cas.jacobian(symbolic, symbol) / cas.jacobian(opti.casadi(x), symbol))]
    value, slope = (float(np.ravel(opti.value(v, opti.initial()))[0]) for v in values)
    assert value == pytest.approx(float(drag(x0)), rel=1e-6)
    assert slope < 0 and slope == pytest.approx((float(drag(x0 + h)) - float(drag(x0 - h))) / (2 * h), rel=1e-3)


def test_the_wing_s_share_of_what_wing_and_tail_cause_each_other():
    """Equal shares (Munk), and each about L_wing L_tail / (pi q b^2): half of a small tail's vertical lift times the wake's downwash far behind
    an elliptic wing. A tail that pushes down is a gain; alone, a wing has none."""
    params = d.load_params(DESIGN.parent.parent.parent / "designs" / "feather.json")
    design = d.make_design(params)
    for deflection in (8.0, -12.0):
        airplane = design.airplane.with_control_deflections(deflections_deg={"Elevator": deflection})
        wing, tail = transition.wing_analysis(params, model_size="medium")(airplane, OP).run()["wing_aero_components"]
        assert wing.shared_induced_drag == pytest.approx(tail.shared_induced_drag, rel=1e-6)
        expected = wing.L * tail.L / (np.pi * OP.dynamic_pressure() * params["span"] ** 2)
        assert wing.shared_induced_drag == pytest.approx(expected, rel=0.25) and wing.shared_induced_drag * tail.L > 0
    alone = asb.Airplane(wings=[design.wing], xyz_ref=design.airplane.xyz_ref)
    assert not hasattr(transition.wing_analysis(params, model_size="medium")(alone, OP).run()["wing_aero_components"][0], "shared_induced_drag")
