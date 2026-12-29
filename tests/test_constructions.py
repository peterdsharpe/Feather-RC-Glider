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
Q_DIVE = 0.5 * 1.225 * PERF["dive_speed"] ** 2
ROUND_12 = json.loads((ROOT / "tests/data/round12_attempt12.json").read_text())  # Attempt 12's relaxed A_strip_h5_b, A1_strip_h2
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
                aft_moment_ultimate=1.5 * 0.0525 * Q2 * chord**2,
                torque_dive=HALF * np.dot(from_tip, -0.05 * Q_DIVE * chord**2))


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


def shear_buckling_by_series(t, a, b, radius=onp.inf, modes=30):
    """The shear flow [N/m] at which a simply supported orthotropic panel a x b (grain along a), curved to `radius` across
    b, buckles: a double sine series (Donnell's equations for the curvature)."""
    E_L, E_T, G = hw.balsa_youngs_modulus, hw.balsa_transverse_ratio * hw.balsa_youngs_modulus, hw.balsa_shear_modulus
    m, n = (i.ravel() for i in onp.meshgrid(onp.arange(1, modes + 1), onp.arange(1, modes + 1), indexing="ij"))
    al, be = m * onp.pi / a, n * onp.pi / b
    bending = t**3 / 12 * (E_L * al**4 + 4 * G * al**2 * be**2 + E_T * be**4)
    shell = al**4 / radius**2 * t / (al**4 / E_T + al**2 * be**2 / G + be**4 / E_L)
    K = (bending + shell) * a * b / 4

    def cos_sin(i, j, length):  # The integral of cos(i pi x / L) sin(j pi x / L)
        return onp.where((i + j) % 2 == 1, 2 * length / onp.pi * j / onp.where(i == j, 1, j**2 - i**2), 0.0)

    W = al[:, None] * be[None, :] * cos_sin(m[:, None], m[None, :], a) * cos_sin(n[None, :], n[:, None], b)
    return 1 / onp.abs(onp.linalg.eigvalsh((W + W.T) / onp.sqrt(K[:, None] * K[None, :]))).max()


def test_dbox_shear_buckling():
    """The closed form against the series, flat, over the riblet spacings, widths and sheets the optimizer can visit; and
    the curvature it leaves out only adds."""
    sheet = hw.balsa_sheet_stocks[0]
    for t in hw.balsa_sheet_stocks[:3]:
        for a in (0.01, 0.028, 0.05, 0.1, 0.2, 0.5):
            for b in (0.02, 0.04, 0.07, 0.1):
                ratio = cs._dbox_shear_buckling_flow(t, b, a) / shear_buckling_by_series(t, a, b)
                assert 0.92 < ratio < 1.04, (t, a, b, ratio)
    for a, b, radius, most in ((0.028, 0.076, 0.134, 1.05), (0.279, 0.076, 0.134, 5.0)):
        curved = shear_buckling_by_series(sheet, a, b, radius)
        assert 1 < curved / cs._dbox_shear_buckling_flow(sheet, b, a) < most


def round_12_margins(name, **changes):
    """The least of each margin along the span of a design of round 12, at no load but the dive speed's torque and the
    films' pull; and its wing's structure."""
    saved = ROUND_12[name]
    params = {**saved["params"], **changes}
    design, ws = d.make_design(params), cs.wing_structure(params)
    _, aero = d.section_aero(design, saved["fastest_speed"], saved["fastest_alpha"], 1.0)
    torque = st.torque(ws, 0.5 * st.RHO * saved["dive_speed"] ** 2, aero["CM"], design.mass_props_TOGW.mass * hw.g, 1.0)
    none = onp.zeros(len(ws["eta"]))
    margins = cs.constraints(ws["section"], cs.variables_of(params), none, none, none, none, torque)
    return {k: float(onp.min(onp.asarray(v, dtype=float))) for k, v in margins.items()}, ws


def test_dbox_needs_riblets():
    """Round 12's A_strip_h5_b has none, and its sheet, 279 mm between ribs, buckles under 5% of the dive speed's shear;
    with riblets 28 mm apart it holds."""
    assert round_12_margins("A_strip_h5_b")[0]["dbox_shear_buckling"] < -0.9
    assert round_12_margins("A_strip_h5_b", riblet_spacing=0.028)[0]["dbox_shear_buckling"] > 0


def te_strip_buckling_by_differences(EI, s, T, L, nx=16, ny=32):
    """The uniform compression [N] at which the strip buckles over one bay s wide: a beam pinned at the ribs on the edge of
    a membrane under tension T, L deep and fixed at the spar and the ribs, by finite differences."""
    hx, hy = L / nx, s / ny
    m = ny - 1
    second = (2 * onp.eye(m) - onp.eye(m, k=1) - onp.eye(m, k=-1)) / hy**2  # -d^2/dy^2, zero at the ribs
    # The membrane's energy: rows 1 (next to the spar) to nx (the strip, whose row has half a cell)
    along = onp.diag([1.0] * (nx - 1) + [0.5])
    across = onp.diag([2.0] * (nx - 1) + [1.0]) - onp.eye(nx, k=1) - onp.eye(nx, k=-1)
    K = T * (onp.kron(across, onp.eye(m)) / hx**2 + onp.kron(along, second)) * hx * hy
    K[-m:, -m:] += EI * second @ second * hy
    held = onp.linalg.inv(onp.linalg.inv(K)[-m:, -m:])  # The strip's stiffness, the membrane following it
    return onp.linalg.eigvals(onp.linalg.solve(second * hy, held)).real.min()


def test_te_strip_buckling():
    """The closed form against a membrane by finite differences: short bays (one half-wave) and long (several). Round 12's
    A1_strip_h2 misses: its strip would buckle at 0.8 of its largest compression, by both, over a whole bay (as it falls
    off inboard, over all three bays, at 1.05 of it), and the 0.5 mm strip holds."""
    te = hw.cap_stocks["strip 0.3 x 3 mm"]
    EI = hw.carbon_youngs_modulus * te["width"] * te["height"] ** 3 / 12
    for s in (0.03, 0.05, 0.1, 0.15, 0.25, 0.38):
        for T in (22.5, 45.0):
            for L in (0.06, 0.1, 0.17):
                ratio = cs._te_strip_buckling_load(EI, s, T, L) / te_strip_buckling_by_differences(EI, s, T, L)
                assert 0.88 < ratio < 1.03, (s, T, L, ratio)
    margins, ws = round_12_margins("A1_strip_h2")
    assert -0.15 < margins["te_strip_buckling"] < 0
    sec, s = ws["section"], ROUND_12["A1_strip_h2"]["params"]["rib_spacing"]
    reference = te_strip_buckling_by_differences(EI, s, sec["films"] * sec["film_tension"], sec["L_aft"][-1])
    assert 0.75 < reference / sec["te_compression"][-1] < 0.9
    thicker = {**ROUND_12["A1_strip_h2"]["params"]["construction_settings"], "te_strip": "strip 0.5 x 3 mm"}
    assert round_12_margins("A1_strip_h2", construction_settings=thicker)[0]["te_strip_buckling"] > 0


def test_te_scallop_shortens_the_chord():
    """The air sees the chord less the mean scallop, on the airplane and in the lifting line alike, and always some chord;
    molded wings, and the earlier constructions, all of it."""
    params = ROUND_12["A_strip_h5_b"]["params"]
    chord, air = onp.asarray(geo.wing_chords(params), dtype=float), onp.asarray(d.air_chords(params), dtype=float)
    scallop = 8 / 15 * float(cs.wing_structure(params)["section"]["te_scallop"])
    assert chord - air == pytest.approx(scallop * onp.ones(len(chord)), rel=0.03)
    assert 1.5e-3 < scallop < 3e-3
    wing, planform = d.make_design(params).wing, geo.make_wing(params)
    assert float(planform.area() - wing.area()) == pytest.approx(scallop * params["span"], rel=0.03)
    assert wing.xsecs[3].xyz_le[0] == pytest.approx(planform.xsecs[3].xyz_le[0], abs=1e-12)
    assert onp.all(cs.air_chords(onp.array([1e-3, 0.2]), cs.Settings("A"), {**variables(), "rib_spacing": 0.5}) > 0)
    assert cs.air_chords(CHORD, cs.Settings("B"), variables()) is CHORD
    assert onp.array_equal(d.air_chords(P), CHORD)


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
    assert 0 < cs.rib_drag_coefficient(AIRFOIL, CHORD, 3.0, cs.Settings("A"), var)[0] < 0.003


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
            if scale == 0.0 and name != "te_strip_buckling":  # (Its load is the films' pull, whatever the flight's)
                assert onp.all(ratio < 0.05), name  # Give or take the floors and the smooth minima
