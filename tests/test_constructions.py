"""The wing constructions (feather.constructions) on design_2026: napkin.py's numbers, their physics, and that they
evaluate with numbers and inside an asb.Opti problem alike."""

import json
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest

from feather import constructions as cs
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import structure as st

ROOT = Path(__file__).parent.parent
P = d.load_params(ROOT / "designs/design_2026.json")
PERF = json.loads((ROOT / "designs/design_2026.performance.json").read_text())
ETA = onp.asarray(geo.wing_stations(P), dtype=float)
HALF = P["span"] / 2
CHORD = onp.asarray(geo.wing_chords(P, ETA), dtype=float)
AIRFOIL = geo.make_wing_airfoil(P)
N_ULT = 6.6 * 1.5  # napkin.py's: the stall-limited load at the envelope's top speed, times 1.5
Q2 = 0.5 * 1.225 * (2 * PERF["speed"]) ** 2  # At twice the min-sink speed


def variables(layers=1.0):
    var = cs.initial_variables(len(ETA))
    var["cap_layers"] = layers * onp.ones(len(ETA))
    return var


def loads(sec, chord=CHORD):
    """1 g and ultimate moments and shear on the stations, Schrenk's lift less the section's own weight."""
    ws = dict(eta=ETA, chord=chord, half_span=HALF)
    load = st.lift_per_length(ws, PERF["mass"] * hw.g) - hw.g * sec["mass_per_length"]
    M1 = st.bending_moment(ws, load)
    from_tip, _ = st._cumulative_matrices(ETA)
    V = HALF * np.dot(from_tip, load)
    return dict(moment_1g=M1, moment_ultimate=N_ULT * M1, shear_ultimate=N_ULT * V,
                aft_moment_ultimate=1.5 * 0.0525 * Q2 * chord**2)


def total_mass(sec):
    return 2 * HALF * onp.trapezoid(sec["mass_per_length"], ETA)


def test_built_up_root_matches_napkin():
    """napkin.py, at the root with one layer of 0.3 x 3 mm strip: D-box alone EI 2.63 N m^2, caps 3.16, together
    5.79; the caps 7.09 mm apart; 0.16 GPa in the caps at 0.99 N m."""
    sec = cs.section(AIRFOIL, CHORD, cs.Settings("A"), variables(1.0))
    assert sec["z_cap_top"][0] - sec["z_cap_bottom"][0] == pytest.approx(7.09e-3, abs=0.02e-3)
    assert sec["EI_ultimate"][0] == pytest.approx(3.16, rel=0.01)
    assert sec["EI"][0] - sec["EI_ultimate"][0] == pytest.approx(2.63, rel=0.03)  # Off-centre D-box, about its own axis
    con = cs.constraints(sec, variables(1.0), **{**loads(sec), "moment_ultimate": 0.99 * onp.ones(len(ETA))})
    g = con["cap_compressive_strength"][0]  # (C - D) / (C + D): demand over capacity is (1 - g) / (1 + g)
    sigma = (1 - g) / (1 + g) * hw.carbon_compressive_strength
    assert sigma == pytest.approx(0.16e9, rel=0.05)


def test_dbox_buckling():
    """The long-panel limit is structure.sheet_buckling_stress; riblets 25 mm apart, about 4 times it (napkin.py)."""
    t, b, R = 1 / 64 * 0.0254, 0.3 * CHORD[0], 0.614 * CHORD[0]
    assert cs._dbox_buckling_stress(t, b, R, 1e3) == pytest.approx(float(st.sheet_buckling_stress(t, b, R)), rel=1e-6)
    E_L, E_T, G = hw.balsa_youngs_modulus, 0.015 * hw.balsa_youngs_modulus, hw.balsa_shear_modulus
    for a in (0.0125, 0.025, 0.05, 0.3, 1.0):  # Against the least over whole numbers of half-waves
        exact = min(onp.pi**2 * t**2 / 12 * (E_L * (m / a) ** 2 + 4 * G / b**2 + E_T * (a / m) ** 2 / b**4)
                    for m in range(1, 200)) + 0.3 * t / R * (E_L * E_T / 3) ** 0.5
        assert cs._dbox_buckling_stress(t, b, R, a) == pytest.approx(exact, rel=0.05)
        assert cs._dbox_buckling_stress(t, b, R, a) <= exact * (1 + 1e-9)


def test_aft_compliance_uniform_is_napkins():
    """With a uniform stiffness under the linear load, the chord line turns M0 L / (5 D): 0.8 of the trailing edge's
    rotation M0 L / (4 D), napkin.py's rib-tail formula. All of the moment at the end instead: M0 L / (3 D)."""
    D = 0.067 / 0.05
    theta = cs._aft_load_integral([D] * len(cs._XI), 0.167)
    assert theta == pytest.approx(0.8 * 0.167 / (4 * D), rel=3e-3)  # The trapezoidal rule on 25 points
    assert cs._aft_load_integral([D] * len(cs._XI), 0.167, tip_share=1.0) == pytest.approx(0.167 / (3 * D), rel=3e-3)


@pytest.mark.parametrize("kind", cs.CONSTRUCTIONS)
def test_sections_are_sane(kind):
    """Masses in grams and their order, stiffnesses positive, centroids on the chord, constraints finite."""
    var = variables(1.0)
    sv = cs.Settings(kind, foam="XPS" if kind in ("B'", "B") else "EPS")
    sec = cs.section(AIRFOIL, CHORD, sv, var)
    m = total_mass(sec)
    assert 0.012 < m < 0.06
    assert onp.all(onp.asarray(sec["EI"]) > 0) and onp.all(onp.asarray(sec["GJ"]) > 0)
    assert onp.all((sec["x_centroid"] > 0.1) & (sec["x_centroid"] < 0.6))
    assert onp.all(onp.asarray(sec["aft_compliance"]) > 0)
    for name, g in cs.constraints(sec, var, **loads(sec)).items():
        assert onp.all(onp.isfinite(onp.asarray(g, dtype=float))), name


def test_mass_order():
    """napkin.py's order: A < A' < H < B' < B; A' adds the bottom film."""
    masses = {k: total_mass(cs.section(AIRFOIL, CHORD, cs.Settings(k), variables(1.0))) for k in cs.CONSTRUCTIONS}
    assert masses["A"] < masses["A'"] < masses["H"] < masses["B'"] < masses["B"]
    film = (hw.mylar_films[7.5e-6] + hw.mylar_adhesive_areal_density)
    assert masses["A'"] - masses["A"] == pytest.approx(film * 2 * HALF * onp.trapezoid(
        cs.profile(AIRFOIL)["aft_lower"]["S0"] * CHORD, ETA), rel=1e-6)


def test_air_sections():
    """Molded: the airfoil. Built up: the airfoil comes back from the refit exactly; ribs close together keep the
    rib's shape; the open bottom does not cross (within 0.02% of the chord) and rises to the film aft."""
    var = variables()
    assert cs.air_section(AIRFOIL, CHORD[0], cs.Settings("B"), var) is AIRFOIL
    same = cs._refit(AIRFOIL, AIRFOIL.upper_coordinates(cs._X_FIT)[:, 1], AIRFOIL.lower_coordinates(cs._X_FIT)[:, 1], "x")
    assert onp.allclose(same.lower_weights, AIRFOIL.lower_weights, atol=1e-12)
    var["rib_spacing"] = 1e-4
    close = cs.air_section(AIRFOIL, CHORD[0], cs.Settings("A'"), var)
    assert onp.allclose(close.lower_weights, AIRFOIL.lower_weights, atol=1e-5)
    var["rib_spacing"] = 0.05
    assert cs.membrane_kept_fraction(0.05, CHORD[0]) == pytest.approx(0.93, abs=0.005)
    x = onp.linspace(0.01, 0.99, 197)
    for c in CHORD:
        open_bottom = cs.air_section(AIRFOIL, c, cs.Settings("A"), var)
        assert open_bottom.local_thickness(x).min() > -2e-4
        assert open_bottom.local_thickness(onp.array([0.8]))[0] < 0.3 * AIRFOIL.local_thickness(onp.array([0.8]))[0]
    assert cs.rib_drag_coefficient(AIRFOIL, CHORD, 3.0, cs.Settings("A'"), var)[0] == 0
    step = hw.step_drag_coefficient * cs.profile(AIRFOIL, cs.X_SPAR)["depth"]  # The spar's step, beside the rib tails' friction
    assert 0 < cs.rib_drag_coefficient(AIRFOIL, CHORD, 3.0, cs.Settings("A"), var)[0] - step < 0.003


def test_build_hours():
    """Hours fall as the ribs spread out; the smooth Cricut estimate is within the whole mats packing gives."""
    var = variables(2.0)
    hours = {}
    for s in (0.04, 0.08):
        var["rib_spacing"] = s
        hours[s] = cs.build(ETA, CHORD, HALF, AIRFOIL, cs.Settings("A"), var)
    assert hours[0.04]["hours"] > hours[0.08]["hours"]
    assert hours[0.04]["breakdown"]["rib"] > hours[0.08]["breakdown"]["rib"]
    for kind in cs.CONSTRUCTIONS:
        b = cs.build(ETA, CHORD, HALF, AIRFOIL, cs.Settings(kind), variables())
        assert 5 < b["hours"] < 60
        packed = cs.cricut_mats_packed(ETA, CHORD, HALF, AIRFOIL, cs.Settings(kind), variables())
        assert b["cricut_mats"] <= packed["total"] + 1e-9
        assert b["cricut_mats"] > packed["total"] - len(packed) + 1  # Each stock rounds up by less than one mat


@pytest.mark.parametrize("kind", ["A", "H", "B'"])
def test_in_opti(kind):
    """With the design variables, the chords and the airfoil's weights all CasADi variables, every function
    evaluates as with numbers, and a small sizing problem (least mass plus hours, the constraints held) solves."""
    opti = asb.Opti()
    n = len(ETA)
    var = dict(
        rib_spacing=opti.variable(init_guess=0.05, lower_bound=0.01, upper_bound=0.1),
        riblet_spacing=opti.variable(init_guess=0.025, lower_bound=0.005),
        cap_layers=opti.variable(init_guess=onp.ones(n), lower_bound=0.05),
        rib_cap_thickness=opti.variable(init_guess=0.1e-3, lower_bound=1e-6),
    )
    chord = opti.parameter(CHORD)
    airfoil = asb.KulfanAirfoil(
        upper_weights=opti.parameter(onp.array(AIRFOIL.upper_weights)),
        lower_weights=opti.parameter(onp.array(AIRFOIL.lower_weights)),
        leading_edge_weight=AIRFOIL.leading_edge_weight,
        TE_thickness=AIRFOIL.TE_thickness,
    )
    sv = cs.Settings(kind, foam="XPS")
    sec = cs.section(airfoil, chord, sv, var)
    con = cs.constraints(sec, var, **loads(sec, chord))
    hours = cs.build(ETA, chord, HALF, airfoil, sv, var)
    air = cs.air_section(airfoil, chord[0], sv, var)
    drag = cs.rib_drag_coefficient(airfoil, chord, 3.0, sv, var)

    # The same numbers as with floats, at the initial guess
    float_var = variables(1.0)
    ref = cs.section(AIRFOIL, CHORD, sv, float_var)
    ref_con = cs.constraints(ref, float_var, **loads(ref))
    ref_hours = cs.build(ETA, CHORD, HALF, AIRFOIL, sv, float_var)
    for name, value in [("EI", sec["EI"]), ("GJ", sec["GJ"]), ("mass", sec["mass_per_length"]),
                        ("x", sec["x_centroid"]), ("aft", sec["aft_compliance"])]:
        ref_value = ref[{"mass": "mass_per_length", "x": "x_centroid", "aft": "aft_compliance"}.get(name, name)]
        assert onp.allclose(opti.debug.value(value, opti.initial()), ref_value, rtol=1e-9), name
    for name in ref_con:
        assert onp.allclose(opti.debug.value(con[name], opti.initial()).ravel(), ref_con[name], rtol=1e-8, atol=1e-12), name
    assert opti.debug.value(hours["hours"], opti.initial()) == pytest.approx(ref_hours["hours"], rel=1e-9)
    assert onp.allclose(opti.debug.value(air.lower_weights, opti.initial()).ravel(),
                        onp.asarray(cs.air_section(AIRFOIL, CHORD[0], sv, float_var).lower_weights), atol=1e-10)
    assert onp.allclose(opti.debug.value(drag, opti.initial()).ravel(), cs.rib_drag_coefficient(AIRFOIL, CHORD, 3.0, sv, float_var))

    # Size it: least mass, plus 0.5 g an hour of Peter's time. Stand-ins for the integration: the bound on the rib
    # spacing for the film sag's aero cost (air_section), and the stiffness for the aeroelastic requirements;
    # the core's thickness is the airfoil's, not sized here
    mass = 2 * HALF * np.sum((sec["mass_per_length"][1:] + sec["mass_per_length"][:-1]) / 2 * onp.diff(ETA))
    opti.minimize(mass / 1e-3 + 0.5 * hours["hours"])
    # (Not the rib tails' depth: the airfoil and the chords, which alone set it, are parameters here)
    for name, g in con.items():
        if name not in ("core_cells_across", "rib_tail_depth"):
            opti.subject_to(g >= 0)
    opti.subject_to(sec["EI"] >= ref["EI"])  # Stand-in for the integration's stiffness requirements
    sol = opti.solve(verbose=False)
    assert 0.01 < sol(mass) < 0.06
    for name, g in con.items():
        if name not in ("core_cells_across", "rib_tail_depth"):
            assert onp.all(sol(g) > -1e-6), name


def test_design_saves_with_its_stock(tmp_path):
    """A design of these constructions saves and loads with its stock choices (params["construction_settings"])."""
    params = {**P, "wing_construction": "B'", "construction_settings": dict(cap_stock="rod 0.5 mm", foam="XPS")}
    params.update(cs.initial_variables(len(ETA)))
    d.save_params(params, tmp_path / "design.json")
    loaded = d.load_params(tmp_path / "design.json")
    assert loaded["construction_settings"] == params["construction_settings"]
    assert cs.settings_of(loaded) == cs.settings_of(params)
    # And it builds as it was: its variables come back as lists
    assert float(d.make_design(loaded).mass_props_TOGW.mass) == pytest.approx(float(d.make_design(params).mass_props_TOGW.mass), rel=1e-12)


@pytest.mark.parametrize("kind", cs.CONSTRUCTIONS)
def test_margins_give_demand_over_capacity(kind):
    """Every member's margin but caps_fit (geometric: the web's room over 5% of the chord) is (C - D) / (C + D + floor),
    as the explorer reads it: demand over capacity (1 - g) / (1 + g) lies in [0, inf) at any load, even 100 times the
    ultimate (where 1 - D / C would run below -1; far beyond it the smooth minimum of the rib tails undershoots -1), and near 0 without one."""
    sec = cs.section(AIRFOIL, CHORD, cs.Settings(kind), variables(1.0))
    for scale in (0.0, 1.0, 100.0):
        con = cs.constraints(sec, variables(1.0), **{k: scale * v for k, v in loads(sec).items()})
        for name, g in con.items():
            if name in ("caps_fit", "rib_tail_depth"):  # Geometric: no load in them
                continue
            g = onp.asarray(g, dtype=float) * onp.ones(len(ETA))
            assert onp.all((g > -1) & (g <= 1)), (name, scale, g)
            ratio = (1 - g) / (1 + g)
            assert onp.all(ratio >= 0), (name, scale)
            if scale == 0.0:
                assert onp.all(ratio < 0.05), name  # Give or take the floors and the smooth minima
