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
from feather.analysis import structures

ROOT = Path(__file__).parent.parent
P = d.load_params(ROOT / "tests/data/design_2026.json")
PERF = json.loads((ROOT / "tests/data/design_2026.performance.json").read_text())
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


def level_EI(sec):
    """Of the caps and the sheets [N m^2], these on the airfoil itself, about a level axis."""
    caps = [(EA := hw.carbon_youngs_modulus * sec["A_cap"], EA * sec[k], EA * sec[k] ** 2) for k in ("z_cap_top", "z_cap_bottom")]
    sheets = cs._sheet(hw.balsa_youngs_modulus, sec["t_skin"], [sec["profile"][k] for k in ("nose_upper", "nose_lower")], sec["chord"])
    return cs._sum_bending([*caps, sheets])[1]


def test_built_up_root_matches_napkin():
    """napkin.py, at the root with one layer of 0.3 x 3 mm strip: D-box alone EI 2.63 N m^2, caps 3.16, together
    5.79; the caps 7.09 mm apart; 0.16 GPa in the caps at 0.99 N m."""
    sec = cs.section(AIRFOIL, CHORD, cs.Settings("A"), variables(1.0))
    assert sec["z_cap_top"][0] - sec["z_cap_bottom"][0] == pytest.approx(7.09e-3, abs=0.02e-3)
    assert sec["EI_ultimate"][0] == pytest.approx(3.16, rel=0.01)
    level = level_EI(sec)[0]
    assert level - sec["EI_ultimate"][0] == pytest.approx(2.63, rel=0.03)  # Off-centre D-box, about its own axis
    assert 0.5 * level < sec["EI"][0] < level  # As the axis leans with the sheets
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


def shear_buckling_by_series(t, a, b, radius=onp.inf, modes=30, plate=None):
    """The shear flow [N/m] at which a simply supported orthotropic panel a x b (grain along a), curved to `radius` across
    b, buckles: a double sine series (Donnell's equations for the curvature). `plate`: its stiffnesses in bending (`constructions._plate`), if not the sheet's."""
    E_L, E_T, G = hw.balsa_youngs_modulus, hw.balsa_transverse_ratio * hw.balsa_youngs_modulus, hw.balsa_shear_modulus
    m, n = (i.ravel() for i in onp.meshgrid(onp.arange(1, modes + 1), onp.arange(1, modes + 1), indexing="ij"))
    al, be = m * onp.pi / a, n * onp.pi / b
    bending = t**3 / 12 * (E_L * al**4 + 4 * G * al**2 * be**2 + E_T * be**4)
    if plate is not None:
        bending = plate["along"] * al**4 + 2 * plate["D3"] * al**2 * be**2 + plate["across"] * be**4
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
                glass = cs._dbox_shear_buckling_flow(t, b, a, 1.0) / shear_buckling_by_series(t, a, b, plate=cs._plate(t, 1.0))
                assert 0.92 < glass < 1.06, (t, a, b, glass)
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
    torque = st.torque(ws, 0.5 * st.RHO * saved["dive_speed"] ** 2, aero["CM"], design.mass_props_TOGW.mass * hw.g, 1.0,
                       st.helmbold(design.wing.aspect_ratio()))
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


##### The ribs as beams (`constructions.constraints`, `analysis.structures.rib_beams`)


def test_rib_tail_beam():
    """Of one depth, the cap's force is M y A E / EI and the balsa's shear flow Jourawski's V Q / EI, worked out here; of a
    wedge under a linear load, whose sloping caps carry a third of the shear at the spar, the flow is 2 M0 / (L d)."""
    sv, t_c, L, d = cs.Settings("A", rib_sheet=hw.balsa_sheet_stocks[1]), 0.13e-3, 0.14, 4e-3
    M0, xi = 0.05, cs._XI[:22]
    of = lambda depths: cs._rib_tail_beam(sv, {"rib_cap_thickness": t_c}, dict(aft_length=0.7, thickness_aft=depths), 0.2, cs._rib_tail_EI(  # noqa: E731
        sv, {"rib_cap_thickness": t_c}, dict(thickness_aft=depths), 0.2), [M0 * float(cs._aft_moment_shape(i, 1.0 if of_end else 0.0)) for i in range(22)])
    of_end = True  # A load at the end: the shear is M0 / L all along
    cap, flow = of([d / 0.2] * 25)
    E_c, E_b, b = 140e9, hw.balsa_youngs_modulus, d - 2 * t_c
    EI = 2 * E_c * 1e-3 * t_c * ((d - t_c) ** 2 / 4 + t_c**2 / 12) + E_b * sv.rib_sheet * b**3 / 12
    assert cap[0] == pytest.approx(M0 * E_c * 1e-3 * t_c * (d - t_c) / 2 / EI, rel=1e-6)
    assert cap[0] == pytest.approx(M0 / (d - t_c), rel=0.06)  # The balsa carries the rest
    Q = E_c * 1e-3 * t_c * (d - t_c) / 2 + E_b * sv.rib_sheet * b**2 / 8
    assert onp.allclose(flow, M0 / L * Q / EI, rtol=1e-6)
    of_end = False
    flow = of([d * (1 - x) / 0.2 for x in cs._XI])[1]
    assert flow[0] == pytest.approx(2 * M0 / (L * d), rel=0.05)


def edge_stiffness_by_elements(m, depth, n=200):
    """K / m of a balsa layer `depth` deep, free below, whose top edge ripples as w sin(m x) without shear there (linear elements
    in depth of u(y) cos(m x), v(y) sin(m x), plane stress)."""
    E_L, E_T, G, nu = hw.balsa_youngs_modulus, hw.balsa_transverse_ratio * hw.balsa_youngs_modulus, hw.balsa_shear_modulus, 0.3
    D = onp.array([[E_L, nu * E_T, 0], [nu * E_T, E_T, 0], [0, 0, 0]]) / (1 - nu**2 * E_T / E_L) + onp.diag([0, 0, G])
    y = depth * onp.linspace(0, 1, n + 1) ** 1.5
    K = onp.zeros((2 * n + 2, 2 * n + 2))
    for e in range(n):
        h = y[e + 1] - y[e]
        for r in (0.5 - 3**-0.5 / 2, 0.5 + 3**-0.5 / 2):
            N, dN = [1 - r, r], [-1 / h, 1 / h]  # Strains over sin, sin and cos: u,x; v,y; u,y + v,x
            B = onp.array([[-m * N[0], 0, -m * N[1], 0], [0, dN[0], 0, dN[1]], [dN[0], m * N[0], dN[1], m * N[1]]])
            K[2 * e:2 * e + 4, 2 * e:2 * e + 4] += h / 2 * B.T @ D @ B
    return 1 / onp.linalg.inv(K)[1, 1] / m


def test_rib_cap_wrinkling(monkeypatch):
    """The edge's stiffness against elements in depth, on deep and on shallow balsa; the closed form is the least over the
    ripples, less the allowance; and of an isotropic sheet the stiffness is E / 2."""
    EI, t = 140e9 * 1e-3 * 0.13e-3**3 / 12, hw.balsa_sheet_stocks[1]
    m = onp.linspace(100, 3000, 5000)
    energy = EI * m**2 + cs._balsa_edge_stiffness() * t / m
    m_least = m[onp.argmin(energy)]
    assert cs._cap_wrinkling_load(EI, t) == pytest.approx(0.5 / 0.91 * energy.min(), rel=1e-5)
    assert onp.pi / m_least == pytest.approx(3.7e-3, rel=0.02)
    assert cs._cap_wrinkling_load(EI, 2e-3) == cs._cap_wrinkling_load(EI, hw.rib_cap_width)  # Balsa beside the cap does not count
    assert edge_stiffness_by_elements(m_least, 10e-3) == pytest.approx(cs._balsa_edge_stiffness(), rel=0.01)
    assert edge_stiffness_by_elements(m_least, 1.7e-3) == pytest.approx(cs._balsa_edge_stiffness(), rel=0.1)
    monkeypatch.setattr(hw, "balsa_transverse_ratio", 1.0)
    monkeypatch.setattr(hw, "balsa_shear_modulus", hw.balsa_youngs_modulus / 2.6)
    assert cs._balsa_edge_stiffness() == pytest.approx(hw.balsa_youngs_modulus / 2, rel=1e-9)


def test_rib_requirements_by_hand():
    """At design_2026's root under ten times its aft load (its ribs stand close: far from their limits, the smooth minimum
    along the tail shows), the three requirements' demand over capacity from the peak cap force and shear flow."""
    var = variables()
    sec = cs.section(AIRFOIL, CHORD, cs.Settings("A"), var)
    load = loads(sec)
    load["aft_moment_ultimate"] = 10 * load["aft_moment_ultimate"]
    ratio = {k: (1 - g[0]) / (1 + g[0]) for k, g in cs.constraints(sec, var, **load).items() if k.startswith("rib_")}
    moments = [load["aft_moment_ultimate"] * 0.05 * cs._aft_moment_shape(i, sec["tip_share"]) for i in range(22)]
    cap, flow = cs._rib_tail_beam(sec["settings"], var, sec["profile"], CHORD, sec["EI_rib_tail"], moments)
    force = onp.max(onp.abs(cap), axis=0)[0] + 22.5 * 0.05  # 7.5 um of film at 3 MPa, over a bay
    assert ratio["rib_tail_shear"] == pytest.approx(onp.max(onp.abs(flow), axis=0)[0] / (1.26e6 * sec["settings"].rib_sheet), abs=0.02)  # (Nearly even along the tail: the smooth minimum is the lower)
    assert ratio["rib_tail_sideways"] == pytest.approx(force / (2 * (2 * 4e9 * 7.5e-6 / 0.05 * 140e9 * 0.1e-3 * 1e-9 / 12) ** 0.5), rel=0.05)
    assert ratio["rib_cap_wrinkling"] == pytest.approx(force / cs._cap_wrinkling_load(140e9 * 1e-3 * 0.1e-3**3 / 12, sec["settings"].rib_sheet), rel=0.05)


def test_sideways_folding():
    """Timoshenko and Gere's cantilevers, 4.013 and 12.85 sqrt(EI GJ) / L^2 under a load at the end and spread along it; one
    whose top edge is held folds under a moment that compresses the bottom at (GJ + (pi / 2 L)^2 EI d^2 / 2) / d (of two
    flanges d apart, turning about the top one), and under the opposite one never."""
    x, EI, GJ = onp.linspace(0, 2, 41), 2.0, 3.0
    assert structures.sideways_folding_factor(x, EI, GJ, 2 - x) == pytest.approx(4.013 * 6**0.5 / 4, rel=0.01)
    assert structures.sideways_folding_factor(x, EI, GJ, (2 - x) ** 2 / 2) * 2 == pytest.approx(12.85 * 6**0.5 / 4, rel=0.015)
    d_ = 0.3
    held = dict(EI_warping=EI * d_**2 / 4, supports=[(d_ / 2, 1e9)])
    by_hand = (GJ + (onp.pi / 4) ** 2 * EI * d_**2 / 2) / d_
    assert structures.sideways_folding_factor(x, EI, GJ, -1 + 0 * x, **held) == pytest.approx(by_hand, rel=1e-3)
    assert structures.sideways_folding_factor(x, EI, GJ, 1 + 0 * x, **held) > 1e3 * by_hand
    # A load that pulls up on the top edge steadies it
    assert structures.sideways_folding_factor(x, EI, GJ, (2 - x) ** 2 / 2, lift=1.0, lift_height=0.1) > structures.sideways_folding_factor(x, EI, GJ, (2 - x) ** 2 / 2)


def test_slack_film_stiffness():
    """Against the two bays' pulls p s / (8 r), r from each one's slack, as the rib between them moves."""
    p_, slack, s, u = 50.0, 3e-3, 0.14, 1e-7
    pull = lambda strain: p_ * s / (8 * (3 * strain / 8) ** 0.5)  # noqa: E731
    assert structures.slack_film_stiffness(p_, slack) == pytest.approx((pull(slack - u / s) - pull(slack + u / s)) / u, rel=1e-4)


@pytest.mark.parametrize("kind", ["A", "A'"])
def test_rib_beams(kind):
    """On design_2026: at the ribs, the shares of the ultimate aft load are the optimizer's margins' (half at the root's, which
    carries half a bay); a push down on an open-bottomed tail, whose compressed edge nothing holds, folds it sooner than one held at both edges breaks."""
    params = {**P, "wing_construction": kind, "construction_settings": dict(rib_sheet=hw.balsa_sheet_stocks[1]), **cs.initial_variables(len(ETA)), "rib_spacing": HALF / 8}
    perf = {**PERF, "stall_alpha": 9.0, "stall_CL": 1.0, "aft_moment_ultimate": 10 * 1.5 * 0.0525 * Q2 * CHORD**2}  # Ten times, as above
    dsn = d.make_design(params)
    ribs, margins = structures.rib_beams(dsn, perf), structures.construction_margins(dsn, perf)["margins"]
    share = ribs["shares"]["dive"]
    for ours, theirs in (("bending", "rib_tail_strength"), ("shear", "rib_tail_shear"), ("cap_wrinkling", "rib_cap_wrinkling")):
        g = onp.asarray(margins[theirs], dtype=float)
        expected = onp.interp(ribs["eta"], ETA, (1 - g) / (1 + g))
        assert onp.allclose(share[ours][1:-1], expected[1:-1], rtol=0.05, atol=0.02), ours
        assert share[ours][0] == pytest.approx(expected[0] / 2, rel=0.1, abs=0.02), ours
    assert onp.all(share["glue"] <= 1.1 * share["shear"])
    assert onp.all(share["sideways"][1:-1] < onp.interp(ribs["eta"], ETA, (1 - margins["rib_tail_sideways"]) / (1 + margins["rib_tail_sideways"]))[1:-1])
    assert onp.all(ribs["grams"]["edge_down"] > 0) and onp.all(ribs["shares"]["stall"]["sideways"] <= ribs["shares"]["stall"]["sideways_alone"])
    n = ribs["breaking"]["spar"]
    assert n["speed"] == pytest.approx(PERF["speed"] * (n["load_factor"] * PERF["CL"] / 1.0) ** 0.5, rel=1e-9)
    if kind == "A":
        other = structures.rib_beams(d.make_design({**params, "wing_construction": "A'"}), perf)["grams"]["edge_down"]
        assert ribs["broken_by"]["edge_down"][1] == "sideways" and ribs["grams"]["edge_down"][1] < other[1]


def test_rib_tails_joint_at_the_spar():
    """The joint of every rib carries the ultimate load with a margin of 1.5 (the rib caps ended at the spar's edge once: 5 to 9 times too weak);
    the D-box's glue and the tail's shear by hand."""
    from feather.cad import builtup

    data = Path(__file__).parent / "data"
    params, perf = d.load_params(data / "A_gentle_small.json"), json.loads((data / "A_gentle_small.performance.json").read_text())
    ribs = structures.rib_beams(d.make_design(params), perf)
    for case, share in ribs["shares"].items():
        assert onp.all(share["joint"] <= 1 / 1.5), case
    # The optimizer's requirement on the bottom cap's pull at the ribs' bend is nearly that of the strip as it is drawn, a little low
    dsn = d.make_design(params)
    bend = (1 - structures.construction_margins(dsn, perf)["margins"]["rib_joint_bend"])
    bend = bend / (2 - bend) / hw.joint_margin
    of = onp.interp(ribs["eta"], onp.asarray(geo.wing_stations(params), dtype=float), bend)
    assert ribs["joints"]["dive"]["kink"][1:-1] == pytest.approx(of[1:-1], rel=0.15)
    i, s = 2, params["span"] / 2 / (len(ribs["eta"]) - 1)
    r = builtup._build(params)["extra"]["ribs"][i]
    M, st = ribs["aft_moments"]["dive"][i] * s, r["station"]
    assert "lap" not in ribs["joints"]["dive"]  # Each cap is one strip
    area = onp.trapezoid(st.z_upper(0.2, x := onp.linspace(0.2, st.xs, 300)) - st.z_lower(0.2, x), x)  # Ahead of the spar [mm^2]
    assert ribs["joints"]["dive"]["sheet"][i] == pytest.approx(M * 1e3 / (2 * area) / 0.252, rel=0.03)
    V = 3 * M / ribs["length"][i]
    assert ribs["joints"]["dive"]["shear"][i] < V / (st.t_rib * (st.h_web + 0.6) * 1.26) < 0.6
    thin = structures.rib_beams(d.make_design({**params, "construction_settings": {**params["construction_settings"], "rib_sheet": hw.balsa_sheet_stocks[1]}}), perf)["grams"]
    assert onp.all(ribs["grams"]["edge_down"] > 1.15 * thin["edge_down"]) and ribs["grams"]["edge_down"].min() > 1.7 * thin["edge_down"].min()  # What the sheet of 1/16 in is for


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
    ribs = {k: 2 * HALF * onp.trapezoid(cs.section(AIRFOIL, CHORD, cs.Settings(k), variables(1.0))["parts"]["ribs"][0], ETA) for k in ("A", "A'")}
    assert masses["A'"] - masses["A"] - ribs["A'"] + ribs["A"] == pytest.approx(film * 2 * HALF * onp.trapezoid(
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


def test_ribs_of_an_open_bottom_have_a_depth_of_their_own():
    """Behind the D-box the rib leaves the airfoil's lower side without a corner, and its depth under the film falls, never grows, to
    a cut tail's least between its two caps at the trailing-edge strip; in the sections' depths, areas and masses too. What the
    airfoil's lower side does behind there changes neither the rib nor what the air sees. A covered bottom keeps the airfoil's."""
    var, sv, x = variables(), cs.Settings("A"), onp.linspace(0.02, 1, 2000)
    end = hw.rib_tail_depth_min + 2 * var["rib_cap_thickness"]

    class Hollow(asb.KulfanAirfoil):
        def lower_coordinates(self, x_over_c, **kwargs):
            return super().lower_coordinates(x_over_c, **kwargs) + onp.stack([0 * x_over_c, 0.02 * (onp.asarray(x_over_c) > x_aft + 1e-3)], axis=1)

    hollow = Hollow(**{k: getattr(AIRFOIL, k) for k in ("name", "upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness")})
    for c in CHORD:
        x_aft, x_end = cs.X_SPAR + 1.5e-3 / c, 1 - 3e-3 / c
        edge = cs.rib_edge(AIRFOIL, x, c, sv, var)
        depth = AIRFOIL.upper_coordinates(x)[:, 1] - edge
        assert onp.allclose(edge[x <= x_aft], AIRFOIL.lower_coordinates(x[x <= x_aft])[:, 1])
        assert onp.all(onp.diff(depth[x >= x_aft]) < 1e-9)
        assert onp.interp(x_end, x, depth) * c == pytest.approx(end, rel=0.01)
        on = (x > x_aft - 0.01) & (x < 0.9)
        steps = onp.abs(onp.diff(onp.diff(edge[on]) / onp.diff(x[on]))).max()  # Of its slope
        assert steps < 0.01 or c < 0.055, (c, steps)  # The narrowest tips reach the least depth within the bend, at a small corner
        straight = (x > x_aft + hw.rib_edge_bend / c) & (x < x_end)
        assert onp.abs(onp.diff(depth[straight], 2)).max() < 1e-9 or depth[straight].min() * c == pytest.approx(end, rel=1e-6)
        assert onp.allclose(cs.rib_edge(hollow, x, c, sv, var), edge, atol=1e-9)
        assert onp.allclose(cs.air_section(hollow, c, sv, var).lower_weights, cs.air_section(AIRFOIL, c, sv, var).lower_weights, atol=1e-7)
    of = cs.profile(AIRFOIL, cs.X_SPAR, CHORD, sv, var)
    for i, c in enumerate(CHORD):
        xa = cs.X_SPAR + (1 - cs.X_SPAR) * cs._XI
        assert onp.allclose([t[i] for t in of["thickness_aft"]], AIRFOIL.upper_coordinates(xa)[:, 1] - cs.rib_edge(AIRFOIL, xa, c, sv, var))
    own = cs.profile(AIRFOIL)
    assert onp.allclose(cs.profile(AIRFOIL, cs.X_SPAR, CHORD, cs.Settings("A'"), var)["thickness_aft"], own["thickness_aft"])
    assert cs.section(AIRFOIL, CHORD, sv, var)["parts"]["ribs"][0] == pytest.approx(
        hw.balsa_density * sv.rib_sheet * (own["nose"]["A"] + of["aft"]["A"]) * CHORD**2 / var["rib_spacing"])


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
        rib_spacing=opti.variable(init_guess=0.05, lower=0.01, upper=0.1),
        riblet_spacing=opti.variable(init_guess=0.025, lower=0.005),
        cap_layers=opti.variable(init_guess=onp.ones(n), lower=0.05),
        rib_cap_thickness=opti.variable(init_guess=0.1e-3, lower=1e-6),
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
        assert onp.allclose(opti.value(value, opti.initial()), ref_value, rtol=1e-9), name
    for name in ref_con:
        assert onp.allclose(opti.value(con[name], opti.initial()).ravel(), ref_con[name], rtol=1e-8, atol=1e-12), name
    assert opti.value(hours["hours"], opti.initial()) == pytest.approx(ref_hours["hours"], rel=1e-9)
    assert onp.allclose(opti.value(air.lower_weights, opti.initial()).ravel(),
                        onp.asarray(cs.air_section(AIRFOIL, CHORD[0], sv, float_var).lower_weights), atol=1e-10)
    assert onp.allclose(opti.value(drag, opti.initial()).ravel(), cs.rib_drag_coefficient(AIRFOIL, CHORD, 3.0, sv, float_var))

    # Size it: least mass, plus 0.5 g an hour of Peter's time. Stand-ins for the integration: the bound on the rib
    # spacing for the film sag's aero cost (air_section), and the stiffness for the aeroelastic requirements;
    # the core's thickness is the airfoil's, not sized here
    mass = 2 * HALF * np.sum((sec["mass_per_length"][1:] + sec["mass_per_length"][:-1]) / 2 * onp.diff(ETA))
    opti.minimize(mass / 1e-3 + 0.5 * hours["hours"])
    # (Not the rib tails' depth: the airfoil and the chords, which alone set it, are parameters here)
    for name, g in con.items():
        if name != "rib_tail_depth":
            opti.subject_to(g >= 0)
    opti.subject_to(sec["EI"] >= ref["EI"])  # Stand-in for the integration's stiffness requirements
    sol = opti.solve(verbose=False)
    assert 0.01 < sol(mass) < 0.06
    for name, g in con.items():
        if name != "rib_tail_depth":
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
            if scale == 0.0 and name not in ("te_strip_buckling", "rib_cap_wrinkling", "rib_tail_sideways"):  # (The films' pull stays)
                assert onp.all(ratio < 0.05), name  # Give or take the floors and the smooth minima


##### Where each cap layer ends (params["cap_ends"])


def ended(ends, **changes):
    """design_2026 as construction A, its cap layers above the first ending at `ends`."""
    params = {**P, "wing_construction": "A", "construction_settings": {}, **cs.initial_variables(len(ETA)), **changes}
    del params["cap_layers"]
    return {**params, "cap_ends": ends}


def under_load(ws, load_factor):
    """The wing's moment and shear at its stations under `load_factor` times its 1 g load."""
    load = load_factor * (st.lift_per_length(ws, PERF["mass"] * hw.g) - hw.g * st.mass_per_length(ws)[0])
    return st.bending_moment(ws, load), ws["half_span"] * st._cumulative_matrices(ws["eta"])[0] @ load


def test_cap_ends_in_the_stations_layers():
    """The caps weigh what strips of those lengths do, wherever they end; ends at the tip give whole layers, and one
    midway between two stations differs from them ([2]*5 + [1]*6) at those two stations only, in the share of a layer
    that moves between them. The layers' slope over an end is continuous, and does not vanish at the root."""
    for ends in ([0.0], [0.05], [ETA[4]], [0.7, 0.33], [1.0, 1.0, 0.0]):
        n = cs.cap_layers_of_ends(ends, ETA)
        assert onp.trapezoid(n, ETA) == pytest.approx(1 + sum(ends), rel=1e-14)
        assert onp.all((n >= 1) & (n <= 1 + len(ends)))
    assert onp.array_equal(cs.cap_layers_of_ends([], ETA), onp.ones(len(ETA)))
    assert onp.array_equal(cs.cap_layers_of_ends([0.0], ETA), onp.ones(len(ETA)))
    assert onp.allclose(cs.cap_layers_of_ends([1.0], ETA), 2.0, rtol=1e-14)
    off = cs.cap_layers_of_ends([(ETA[4] + ETA[5]) / 2], ETA) - onp.array([2.0] * 5 + [1.0] * 6)
    assert onp.allclose(off[[0, 1, 2, 3, 6, 7, 8, 9, 10]], 0, atol=1e-14) and 0 < -off[4] < 0.15 and 0 < off[5] < 0.15
    d_ = 1e-6
    slope = lambda e: (cs.cap_layers_of_ends([e + d_], ETA) - cs.cap_layers_of_ends([e - d_], ETA)) / (2 * d_)  # noqa: E731
    for e in ETA:
        assert onp.allclose(slope(e - 2 * d_), slope(e + 2 * d_), rtol=1e-3, atol=0.05), e  # Against slopes of 5-160 a half-span
        assert onp.trapezoid(slope(e), ETA) == pytest.approx(1, rel=1e-6)


def test_cap_ends_weigh_and_cost_as_layers():
    """At the midpoints and at the tip, the mass, the hours and the 1 g bend of the layers' [2]*5 + [1]*6 and [2]*11."""
    for ends, layers in (([(ETA[4] + ETA[5]) / 2], [2.0] * 5 + [1.0] * 6), ([1.0], [2.0] * 11)):
        a = {k: v for k, v in ended(ends).items() if k != "cap_ends"} | {"cap_layers": layers}
        b = {**ended(ends), "cap_layers": [9.0] * 11}  # The ends say it, whatever layers a design still lists
        of = [d.make_design(p) for p in (a, b)]
        assert float(of[1].mass_props_TOGW.mass) == pytest.approx(float(of[0].mass_props_TOGW.mass), rel=1e-12)
        hours = [cs.build(ETA, CHORD, HALF, AIRFOIL, cs.settings_of(p), cs.variables_of(p))["hours"] for p in (a, b)]
        assert hours[1] == pytest.approx(hours[0], rel=1e-12)
        bends = [d.bend(d.wing_structure_of(p), PERF["mass"] * hw.g) for p in (a, b)]
        assert onp.allclose(bends[1], bends[0], rtol=2e-3)


def test_cap_ends_requirements_hold_between_the_stations():
    """With the requirements at a layer's end, the wing's least margin is at most that of the wing with whole layers on a
    fine grid, wherever the layer ends; from the stations alone, whose layers are shares, it is optimistic. (The two that
    a layer hurts, by its thickness, are up to 0.05 optimistic where it ends in the first panel, as it fades there.)"""
    fine = onp.linspace(0, 0.995, 300)
    optimistic = 0
    for end in onp.linspace(0.02, 0.85, 25):  # Where a second layer fits: design_2026 is a tube's wing, thin at the tip
        params = ended([end], spar_x_over_c=0.3)
        ws, var = d.wing_structure_of(params), cs.variables_of(params)
        M, V = under_load(ws, 1.5)
        integrals, hats = (onp.array(x) for x in zip(*(cs._covered(e, ETA) for e in fine)))
        M_fine, V_fine = M[0] - ws["spar_length_factor"] * HALF * integrals @ V, hats @ V
        whole = {**var, "cap_layers": 1.0 + (fine <= end)}
        sec = cs.section(AIRFOIL, geo.wing_chords(params, fine), ws["settings"], whole, 0.3)
        truth = cs.constraints(sec, whole, M_fine, N_ULT * M_fine, N_ULT * V_fine, 0 * M_fine)
        stations = cs.constraints(ws["section"], var, M, N_ULT * M, N_ULT * V, 0 * M)
        ends = cs.cap_end_constraints(params, ws, M, V, N_ULT)
        assert set(ends) == {f"{k}_at_cap_ends" for k in truth if not k.startswith(("rib_", "te_strip"))}
        for name, g in ends.items():
            name = name.removesuffix("_at_cap_ends")
            room = 0.05 if name in cs._HURT_BY_LAYERS and end < ETA[1] else 2e-3
            assert min(onp.min(stations[name]), onp.min(g)) <= onp.min(truth[name]) + room, (name, end)
            optimistic = max(optimistic, onp.min(stations[name]) - onp.min(truth[name]))
    assert optimistic > 0.02


def test_layer_that_is_gone_asks_for_no_room():
    """Two layers more, both ended at the root, where the stacks of three would leave the web no room: neither asks for
    any, and the root's own requirements are the first layer's alone."""
    params = ended([0.0, 0.0], construction_settings=dict(cap_stock="strip 0.5 x 3 mm"),
                   wing_chords=[0.45 * c for c in P["wing_chords"]])
    ws = d.wing_structure_of(params)
    M, V = under_load(ws, 1.0)
    ends = cs.cap_end_constraints(params, ws, M, V, N_ULT)
    assert onp.array_equal(ends["caps_fit_at_cap_ends"], [1, 1]) and onp.array_equal(ends["web_shear_strength_at_cap_ends"], [1, 1])
    three = {**cs.variables_of(params), "cap_layers": 3.0 * onp.ones(len(ETA))}
    full = cs.section(AIRFOIL, 0.45 * CHORD, ws["settings"], three, P["spar_x_over_c"])
    assert full["h_web"][0] < 0 < ws["section"]["h_web"][0]


def test_cap_ends_solve():
    """A least-mass sizing with two ends as the unknowns, by the exact Hessian: the numbers are the floats', the second
    layer ends where the D-box and the caps need it and no further (a requirement binds), the third, which
    nothing needs, goes to the root, and the solve converges there, quickly: no direction is left in which nothing changes."""
    opti = asb.Opti()
    start = onp.array([0.6, 0.4])
    ends = opti.variable(init_guess=start)
    params = ended(ends)

    def problem(params, load_factor=3.0, n=0.6 * N_ULT):  # At 3 g the D-box buckles on one layer; the web's shear holds
        ws = d.wing_structure_of(params)
        M, V = under_load(ws, load_factor)
        g = cs.constraints(ws["section"], cs.variables_of(params), M, n * M, n * V, 0 * M)
        g.update(cs.cap_end_constraints(params, ws, M, V, n))
        mass, _ = st.mass_per_length(ws)
        caps = {k: v for k, v in g.items() if k.startswith(("cap_", "dbox")) or k.endswith("_at_cap_ends")}
        return 2 * HALF * np.sum((mass[1:] + mass[:-1]) / 2 * onp.diff(ETA)), caps

    mass, g = problem(params)
    ref_mass, ref_g = problem(ended(start.tolist()))
    assert opti.value(mass, opti.initial()) == pytest.approx(ref_mass, rel=1e-12)
    for name in ref_g:
        assert onp.allclose(onp.ravel(opti.value(g[name], opti.initial())), ref_g[name], rtol=1e-8, atol=1e-11), name
    opti.minimize(mass / 1e-3)
    opti.subject_to(-np.diff(np.concatenate([onp.ones(1), ends, onp.zeros(1)])) >= 0)
    for value in g.values():
        opti.subject_to(value >= 0)
    sol = opti.solve(verbose=False)
    second, third = sol(ends)
    assert sol.stats()["success"] and sol.stats()["iter_count"] < 60
    assert 0.01 < second < 0.9 and abs(third) < 1e-4, (second, third)
    assert min(float(onp.min(sol(value))) for value in g.values()) == pytest.approx(0, abs=1e-5)
    assert len(cs.cap_ends_built(ended([second, third]))) == 2  # The third is not built


##### The wing's torsion (feather.structure): divergence, and the lift that its twist moves


def uniform_wing(n=14, **changes):
    o = onp.ones(n)
    return {**dict(eta=onp.sin(onp.linspace(0, onp.pi / 2, n)), half_span=0.8, chord=0.2 * o, GJ=0.1 * o, EI=3.0 * o,
                   spar_x_over_c=0.35, wing_sweep=0.0, twists=0.0 * o, parts=dict(spar=(0.02 * o, 0.35 * o))), **changes}


# Round 14's A_h1_b4_x, whose GJ falls to a fortieth of the root's at the tip
ROUND_14 = uniform_wing(
    eta=onp.array([0, 0.156, 0.25, 0.309, 0.454, 0.5, 0.588, 0.707, 0.75, 0.809, 0.891, 0.951, 0.988, 1]),
    chord=onp.array([243, 227, 216, 206, 180, 172, 143, 105, 90.9, 87, 81.6, 77.7, 75.3, 74.5]) * 1e-3,
    GJ=onp.array([231, 180, 154, 131, 85.3, 73.5, 41.9, 15.9, 10.3, 8.94, 7.25, 6.17, 5.57, 5.38]) * 1e-3,
    EI=onp.array([4.43, 3.6, 3.16, 2.75, 1.89, 1.66, 0.992, 0.393, 0.253, 0.224, 0.186, 0.161, 0.147, 0.142]),
    spar_x_over_c=0.32106,
)


def divergence_speed(ws, lift_slope):
    return (2 * float(st.divergence_dynamic_pressure(ws, lift_slope)) / st.RHO) ** 0.5


def test_divergence_of_a_uniform_wing():
    """The exact dynamic pressure of an unswept one, pi^2 GJ / (4 L^2 e c a) [Bisplinghoff, Ashley and Halfman, Sec. 8-1]."""
    ws, a = uniform_wing(), 5.0
    exact = onp.pi**2 * 0.1 / (4 * 0.8**2 * (0.1 * 0.2) * 0.2 * a)
    assert float(st.divergence_dynamic_pressure(ws, a)) == pytest.approx(exact, rel=0.01)
    assert float(st.divergence_margin(ws, a, exact)) == pytest.approx(0, abs=0.01)
    assert float(st.divergence_margin(ws, a, exact / 2)) == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("sweep, speed", [(-10, 9.80), (0, 10.88), (5.271, 11.77), (10, 12.95)])
def test_divergence_of_a_tapered_wing(sweep, speed):
    """The coupled strip equations' speed on 201 stations or more, by their eigenvalues, the swept spar's bending with
    them (the whole equation, by finite differences). A twist shaped as sin(pi eta / 2) gave 12.2 m/s unswept."""
    assert divergence_speed({**ROUND_14, "wing_sweep": sweep}, 5.158) == pytest.approx(speed, rel=0.02)


def test_no_divergence_with_the_spar_ahead():
    """With the spar at the quarter chord or ahead of it, unswept or swept back, the margin is 1 or more, finite with
    its derivatives through the quarter chord; swept forward, the spar's bending alone diverges."""
    opti = asb.Opti()
    x, sweep = opti.variable(init_guess=0.25), opti.variable(init_guess=0.0)
    margin = st.divergence_margin({**ROUND_14, "spar_x_over_c": x, "wing_sweep": sweep}, 5.158, 91.0)
    slopes = np.stack([opti.jacobian(margin, v) for v in (x, sweep)])
    assert np.size(slopes) == 2
    for x_spar in (0.15, 0.25, 0.3):
        for degrees in (-20.0, 0.0, 10.0):
            opti.set_initial(x, x_spar), opti.set_initial(sweep, degrees)
            value, slope = (onp.asarray(opti.value(e, opti.initial()), dtype=float) for e in (margin, slopes))
            assert onp.isfinite(value).all() and onp.isfinite(slope).all()
            assert float(value) == pytest.approx(
                float(st.divergence_margin({**ROUND_14, "spar_x_over_c": x_spar, "wing_sweep": degrees}, 5.158, 91.0)), rel=1e-9)
            if x_spar <= 0.25 and degrees >= 0:
                assert float(value) >= 1 - 1e-9
    assert float(st.divergence_margin({**ROUND_14, "spar_x_over_c": 0.25, "wing_sweep": -20.0}, 5.158, 400.0)) < 0


def test_twist_moves_the_lift():
    """The torque and the twist are the coupled strip equations' (a linear solve), at V0 and at 0.55 of the dynamic
    pressure where they grow without end; the moved lift adds up to nothing, so that a built-in twist alone, at no lift
    and no moment, washes the wing out further; and the torque without it is the planform's."""
    ws = {**ROUND_14, "twists": -4.0 * ROUND_14["eta"]}
    eta, c, half, a, n = ws["eta"], ws["chord"], ws["half_span"], 5.158, len(ws["eta"])
    from_tip, from_root = st._cumulative_matrices(eta)
    weights = onp.diff(onp.concatenate([[0], (eta[1:] + eta[:-1]) / 2, [1]])) * c
    to_mean = onp.eye(n) - onp.outer(onp.ones(n), weights / weights.sum())
    per_twist = half * from_tip @ onp.diag((ws["spar_x_over_c"] - 0.25) * c**2 * a) @ to_mean  # Torque per Pa and rad
    compliance = half * from_root @ onp.diag(1 / ws["GJ"])
    free = 1 / onp.max(onp.linalg.eigvals(compliance @ per_twist).real)
    for q in (3.4, 0.55 * free):
        planform = onp.asarray(st.torque(ws, q, -0.08, 0.6, 1.0, 0.0), dtype=float)
        exact = onp.linalg.solve(onp.eye(n) - q * compliance @ per_twist, compliance @ (planform + q * per_twist @ onp.radians(ws["twists"])))
        torque = planform + q * per_twist @ (onp.radians(ws["twists"]) + exact)
        assert onp.allclose(st.twist(ws, q, -0.08, 0.6, 1.0, a), onp.degrees(exact), atol=0.01 * onp.degrees(abs(exact).max()))
        assert onp.allclose(st.torque(ws, q, -0.08, 0.6, 1.0, a), torque, atol=0.01 * abs(torque).max())
    assert st.twist(ws, 3.4, 0.0, 0.0, 0.0, a)[-1] < -0.01


A_GENTLE = d.load_params(Path(__file__).parent / "data" / "A_gentle_small.json")


def test_the_cell_against_shear_flows():
    """The D-box's shear center, found from its warping, is that of the shear flows of a load that bends it without a twist (`review.sizing.shear_centre`, another
    sum over the same walls), and with limp sheets it lies within a few hundredths of the chord of the web. Its lean takes some four tenths off its stiffness in bending."""
    from feather.review import sizing

    sv, x_spar = cs.settings_of(A_GENTLE), A_GENTLE["spar_x_over_c"]
    ws = cs.wing_structure(A_GENTLE)
    for i in (0, 7):
        airfoil, c, t = geo.wing_airfoil_at(A_GENTLE, ws["eta"])[i], float(ws["chord"][i]), sv.dbox_sheet
        cell = cs.nose_cell(airfoil, c, x_spar, sv, 0.3e-3, 0.9e-6, 3e-3)
        x = x_spar * (1 - onp.cos(onp.linspace(0, onp.pi / 2, 101)))
        wall = c * onp.vstack([airfoil.upper_coordinates(x)[::-1], airfoil.lower_coordinates(x)[1:]])
        along = onp.gradient(wall, axis=0)
        wall = wall + onp.c_[along[:, 1], -along[:, 0]] / onp.hypot(*along.T)[:, None] * t / 2 * onp.r_[0, onp.ones(len(wall) - 2), 0][:, None] * -1
        wall[[0, -1], 1] += [-t - 0.15e-3, t + 0.15e-3]  # At the caps, which carry the most there
        length = onp.hypot(*onp.diff(wall, axis=0).T)
        slip = length / (hw.balsa_shear_modulus * t)
        slip[[0, -1]] = 0  # About as long as the cap's half backs
        cap = hw.carbon_youngs_modulus * 0.9e-6
        web = cell["h_web"] / (hw.balsa_shear_modulus * sv.web_sheet)
        sheets = hw.balsa_youngs_modulus * t * length
        sheets[[99, 100]] += (hw.cap_stocks[hw.leading_edge_rod]["area"] * hw.carbon_youngs_modulus + hw.balsa_youngs_modulus * sv.le_strip_area) / 2
        ahead = sizing.shear_centre(wall, [cap, *sheets, cap], slip, web) / c
        assert x_spar - cell["shear_center"] == pytest.approx(ahead, abs=0.01) and 0.05 < ahead < 0.2
        limp = sizing.shear_centre(wall, [cap, *(1e-9 * length), cap], slip, web) / c
        assert 0 < limp < 0.04
    assert 0.5 < (ws["EI"] / level_EI(ws["section"]))[0] < 0.7


@pytest.mark.parametrize("name, lift, couple, rise", [
    ("A_gentle_small", (0.105, 0.343, 0.624, 1.037), (1.067, 2.233, 3.329, 4.496), 3.747),
    ("A_h1_b4_x", (0.048, 0.329, 1.090, 2.530), (0.749, 1.485, 2.557, 4.045), 3.452)])
def test_twist_against_walls(name, lift, couple, rise):
    """
    The wing's twist [deg] at a quarter, a half, three quarters and the whole of the half-span, under 0.6 N of lift at the quarter chord, and under a couple of 1 N/m^2 times the
    chord squared; and how far the lift raises its tip [mm]. Against finite elements of the same walls, film and strips, every point of each section free along
    the span, its shape kept, with the wing's taper, sweep and airfoils (75 bays, 60 walls). Without the strip the lift washes the wing out.
    """
    p = d.load_params(Path(__file__).parent / "data" / f"{name}.json")
    ws = cs.wing_structure(p)
    at, load = [0.25, 0.5, 0.75, 1.0], st.lift_per_length(ws, 0.6)
    twist = lambda t: onp.interp(at, ws["eta"], onp.degrees(t))  # noqa: E731
    onp.testing.assert_allclose(twist(st._twist_per_lift(ws) @ load), lift, atol=0.1 * max(lift))
    onp.testing.assert_allclose(twist(st._flexibility_of(ws)["twist_torque"] @ ws["chord"]**2), couple, atol=0.1 * max(couple))
    assert 1e3 * st.deflection(ws, st.bending_moment(ws, load), st.strip_force(ws, load))[-1] == pytest.approx(rise, rel=0.05)
    cell = ws["section"]["cell"]
    limp = {**ws, "section": {**ws["section"], "cell": {**cell, "strip_slip": 1e6 * cell["strip_slip"]}}}  # A film that carries no shear
    assert twist(st._twist_per_lift(limp) @ load)[-1] < twist(st._twist_per_lift(ws) @ load)[-1] - 1


def skinned(p, end, **settings):
    """The design `p` with other settings of its D-box's skin, which ends at the fraction `end` of the half-span."""
    return {**p, "dbox_skin_end": end, "construction_settings": {**p["construction_settings"], **settings}}


@pytest.mark.parametrize("name, settings, lift, couple, rise, speed", [
    ("A_gentle_small", dict(dbox_glass="both"), (-0.018, 0.022, 0.161, 0.486), (0.279, 0.552, 1.084, 1.954), 3.257, 15.7),
    ("A_gentle_small", dict(dbox_glass="top"), (-0.012, 0.042, 0.197, 0.524), (0.735, 1.568, 2.425, 3.421), 3.426, 14.58),
    ("A_h1_b4_x", dict(dbox_glass="top"), (-0.054, 0.062, 0.622, 1.864), (0.524, 1.051, 1.886, 3.136), 3.194, 7.16),
    ("A_h1_b4_x", dict(dbox_sheet_inboard=hw.balsa_sheet_stocks[1]), (-0.011, 0.132, 0.706, 1.966), (0.464, 0.925, 1.756, 3.051), 2.802, 7.07)])
def test_stronger_skins_against_walls(name, settings, lift, couple, rise, speed):
    """As `test_twist_against_walls`, of wings whose D-box has a ply of glass, or a sheet twice as thick, to 0.6 of the half-span; and the speed at which they
    diverge [m/s]. The glass, or the thickness, ends there at once in the walls, and over a station in the beam."""
    p = skinned(d.load_params(Path(__file__).parent / "data" / f"{name}.json"), 0.6, **settings)
    ws = cs.wing_structure(p)
    at, load = [0.25, 0.5, 0.75, 1.0], st.lift_per_length(ws, 0.6)
    twist = lambda t: onp.interp(at, ws["eta"], onp.degrees(t))  # noqa: E731
    onp.testing.assert_allclose(twist(st._twist_per_lift(ws) @ load), lift, atol=0.3)
    onp.testing.assert_allclose(twist(st._flexibility_of(ws)["twist_torque"] @ ws["chord"]**2), couple, atol=0.1 * max(couple))
    assert 1e3 * st.deflection(ws, st.bending_moment(ws, load), st.strip_force(ws, load))[-1] == pytest.approx(rise, rel=0.05)
    assert divergence_speed(ws, 5.0) == pytest.approx(speed, rel=0.11)


def test_halves_apart_wash_out():
    """With the trailing-edge strip's force nothing at the center, lift washes the wing out and bends it twice as far. Against walls whose strip and film end free there; the
    beam, whose D-box does not warp on its own, makes too much of the washout at the root."""
    p = skinned(A_GENTLE, 1.0, te_joined=False)
    ws = cs.wing_structure(p)
    load = st.lift_per_length(ws, 0.6)
    twist = onp.interp([0.25, 0.5, 0.75, 1.0], ws["eta"], onp.degrees(st._twist_per_lift(ws) @ load))
    onp.testing.assert_allclose(twist, (-0.484, -0.618, -0.585, -0.429), atol=0.3)
    force = st.strip_force(ws, load)
    assert force[0] == 0 and max(force) > 0
    assert 1e3 * st.deflection(ws, st.bending_moment(ws, load), force)[-1] == pytest.approx(8.282, rel=0.1)


def test_stronger_skin_ends():
    """Where the stronger skin ends at the tip it is the whole D-box's; where it ends at the root it is none, for stiffness, mass and hours but those of its joints; and between,
    its mass is that of its area. The sheet just outboard of its end is held to the bare one's buckling."""
    thick = hw.balsa_sheet_stocks[1]
    whole, all_over = (cs.wing_structure(q) for q in (skinned(A_GENTLE, 1.0, dbox_sheet_inboard=thick), skinned(A_GENTLE, 1.0, dbox_sheet=thick)))
    bare, none = cs.wing_structure(A_GENTLE), cs.wing_structure(skinned(A_GENTLE, 0.0, dbox_glass="both"))
    for a, b in ((whole, all_over), (bare, none)):
        for k in ("EI", "GJ", "shear_center_x_over_c"):
            onp.testing.assert_allclose(a[k], b[k], rtol=1e-9)
        onp.testing.assert_allclose(st.mass_per_length(a)[0], st.mass_per_length(b)[0], rtol=0.01)  # The model's riblets are cut for the bare sheet
    half = skinned(A_GENTLE, 0.5, dbox_glass="top")
    ws = cs.wing_structure(half)
    grown = 2 * ws["half_span"] * onp.trapezoid(st.mass_per_length(ws)[0] - st.mass_per_length(bare)[0], ws["eta"])
    eta = onp.linspace(0, 0.5, 201)
    arc = onp.interp(eta, ws["eta"], ws["section"]["profile"]["nose_upper"]["S0"] * ws["chord"])
    area = 2 * ws["half_span"] * onp.trapezoid(arc, eta)
    assert grown == pytest.approx(area * (hw.dbox_ply_areal_density - hw.dbox_sealer_areal_density), rel=0.02)
    hours = [cs.build(w["eta"], w["chord"], w["half_span"], geo.wing_airfoil_at(q, w["eta"]), w["settings"], cs.variables_of(q), q["spar_x_over_c"])["hours"] for q, w in ((A_GENTLE, bare), (half, ws))]
    ply, per_area, trial = (cs.TASK_MINUTES[k][0] / 60 for k in ("dbox_ply", "dbox_ply_m2", "dbox_ply_trial"))
    assert hours[1] - hours[0] == pytest.approx(2 * ply + per_area * area + trial, rel=0.01)

    load = st.lift_per_length(ws, 0.6)
    moment, torque = st.bending_moment(ws, load), 0.05 * (1 - ws["eta"])
    strip = st.strip_force(ws, load)
    ends = cs.skin_end_constraints(half, ws, moment, torque, strip)
    bare_margins = cs.constraints(bare["section"], cs.variables_of(A_GENTLE), moment, moment, moment, 0 * moment, torque, strip)
    for k, v in ends.items():
        assert v[0] == pytest.approx(onp.interp(0.5, ws["eta"], bare_margins[k.removesuffix("_at_skin_end")]), abs=0.02)
    assert cs.skin_end_constraints(A_GENTLE, bare, moment, torque, strip) == {}
    to_tip = skinned(A_GENTLE, 1.0, dbox_glass="both")
    assert all(v[0] == pytest.approx(1) for v in cs.skin_end_constraints(to_tip, cs.wing_structure(to_tip), moment, torque, strip).values())


def test_glass_at_other_stations():
    """What looks at the section between the wing's stations, at a cap layer's end or at the ribs, sees the glass there: all of it well inboard of its end, none outboard."""
    layered = {k: v for k, v in A_GENTLE.items() if k != "cap_layers"} | {"cap_ends": [0.5, 0.3]}
    moment, shear = (v * onp.linspace(1, 0, len(geo.wing_stations(A_GENTLE))) for v in (0.3, 0.8))
    ends = {end: cs.cap_end_constraints(q, cs.wing_structure(q), moment, shear, 3.0) for end, q in ((e, skinned(layered, e, dbox_glass="top")) for e in (0.0, 0.1, 0.9, 1.0))}
    for k, v in ends[1.0].items():
        assert onp.shape(v) == (2,), k
        onp.testing.assert_allclose(ends[0.9][k], v, atol=1e-9)
        onp.testing.assert_allclose(ends[0.1][k], ends[0.0][k], atol=1e-9)
    assert onp.all(ends[1.0]["dbox_buckling_1g_at_cap_ends"] > ends[0.0]["dbox_buckling_1g_at_cap_ends"])
    perf = json.loads((Path(__file__).parent / "data/A_gentle_small.performance.json").read_text())
    grams = [structures.rib_beams(d.make_design(q), perf)["grams"] for q in (A_GENTLE, skinned(A_GENTLE, 0.4, dbox_glass="both"))]
    assert set(grams[0]) == set(grams[1]) and all(onp.shape(grams[0][k]) == onp.shape(grams[1][k]) for k in grams[0])


def test_choices_that_no_part_has():
    """What only the sizing knows stops the CAD, rather than going missing there; and glass that ends between two ribs."""
    from feather.drawings import standin

    for settings in (dict(dbox_sheet_inboard=hw.balsa_sheet_stocks[1]), dict(te_joined=False)):
        with pytest.raises(NotImplementedError, match="thicker sheet"):
            standin.parts(skinned(A_GENTLE, 0.5, **settings))
    bays = round(A_GENTLE["span"] / 2 / A_GENTLE["rib_spacing"])
    assert cs.glass_end(A_GENTLE) is None and cs.glass_end(skinned(A_GENTLE, 2 / bays, dbox_glass="both")) == 2 and cs.glass_end(skinned(A_GENTLE, 0.0, dbox_glass="top")) == 0
    with pytest.raises(ValueError, match=f"end at a rib.*2/{bays}"):
        cs.built_as_drawn(skinned(A_GENTLE, 2.3 / bays, dbox_glass="top"))
    with pytest.raises(ValueError, match="'top', 'bottom' and 'both'"):
        cs.wing_structure(skinned(A_GENTLE, 0.5, dbox_glass="inside"))


def test_one_axis_for_the_analyses_that_know_no_other():
    ws = cs.wing_structure(A_GENTLE)
    beam = st.on_one_axis(ws, 5.0)
    assert divergence_speed(beam, 5.0) == pytest.approx(divergence_speed(ws, 5.0), rel=1e-3)
    load = st.lift_per_length(ws, 0.6)
    assert st.deflection(beam, st.bending_moment(ws, load))[-1] == pytest.approx(st.deflection(ws, st.bending_moment(ws, load), st.strip_force(ws, load))[-1])
    assert st.on_one_axis(ROUND_14, 5.0) is ROUND_14


def test_te_strip_tipping():
    """By Ritz: with no hold of the film and no steadying it is the textbook's lateral buckling (tested by its scaling: a strip's own stiffness only, h^3 at a
    pull so small that the film's hold is nothing); more terms change nothing; a shorter bay, a thicker strip or a weaker film each hold more."""
    from feather.analysis import structures

    strip, pull = hw.cap_stocks["strip 0.3 x 3 mm"], 7.5e-6 * 3e6
    factor = lambda s=0.149, T=pull, q=strip, n=10: structures.te_strip_tipping_factor(s, T, 0.135, q, n)  # noqa: E731
    assert factor(n=16) == pytest.approx(factor(), rel=0.01)
    assert factor(T=2 * pull) == pytest.approx(factor() / 2)  # All but the strip's own grows with the pull
    assert 0.5 < factor() < 0.9 and factor(0.106) > 1.7 and factor(q=hw.cap_stocks["strip 0.5 x 3 mm"]) > 2.5
    # Pi / s sqrt(EI GJ) of a uniform moment, against the most of the strip's, T s^2 / 12, whose sign changes along the bay: the strip holds a few times more
    EI, GJ = (hw.carbon_youngs_modulus * 3e-3 * 0.3e-3**3 / 12, hw.spar_shear_modulus * 3e-3 * 0.3e-3**3 / 3)
    assert factor() * pull * 0.149**2 / 12 > np.pi / 0.149 * (EI * GJ) ** 0.5


@pytest.mark.parametrize("name", ["A_h1_b4_x", "A_gentle_small"])
def test_root_joint_depth(name):
    """The optimizer's plate between the wing's halves is the CAD's: with the depth it finds spare, the CAD's has it too, within a tenth of a millimetre."""
    pytest.importorskip("cadquery")
    from feather.cad import builtup

    p = d.load_params(Path(__file__).parent / "data" / f"{name}.json")
    ws, brace = cs.wing_structure(p), builtup._brace(p)
    eta = onp.asarray(ws["eta"], dtype=float)
    chords = geo.wing_chords(p, eta)
    line = geo.wing_leading_edge_x(p, chords, eta) + p["spar_x_over_c"] * chords
    spare = float(cs.root_joint_depth(geo.wing_airfoil_at(p, 0.0), ws["section"], brace["moment"], (line[-1] - line[0]) / (p["span"] / 2), p["wing_dihedral"], p["spar_x_over_c"]))
    root = builtup.station(p, 0.0)
    # The same plate in the CAD: 5 mm thick, its arms as long as the glue asks
    needed = (6 * hw.brace_margin * hw.fitting_factor * brace["moment"] / (hw.brace_strength * hw.brace_plate_max)) ** 0.5
    if brace["thickness"] <= hw.brace_plate_max * 1e3 and brace["plate_margin"] >= hw.brace_margin and brace["bond_margin"] >= hw.joint_margin:
        assert spare > -1e-4
    assert spare + needed == pytest.approx(brace["height"] * 1e-3, abs=2e-4) and spare + needed < root.h_web * 1e-3


def test_curvature_of_both_sides():
    """What holds the top, and the nose's bottom, free of hollows is the second derivative of the sides as they are drawn."""
    airfoil = geo.wing_airfoil_at(d.load_params(ROOT / "designs/feather.json"), 0.0)
    x, h = onp.array([0.1, 0.2, 0.5]), 5e-3
    upper, lower = (lambda c: (c[: len(c) // 2 + 1][::-1], c[len(c) // 2 :]))(airfoil.to_airfoil(n_coordinates_per_side=4001).coordinates)
    for side, is_lower in ((upper, False), (lower, True)):
        y = lambda q: onp.interp(q, side[:, 0], side[:, 1])  # noqa: B023, E731
        assert onp.ravel(geo.upper_curvature(airfoil, x, lower=is_lower)) == pytest.approx((y(x + h) - 2 * y(x) + y(x - h)) / h**2, rel=0.03, abs=0.01)


def test_bad_case_divergence():
    """A wing of softer balsa whose lift acts farther ahead twists off sooner, each by itself and more so together; and nothing is left changed."""
    ws, slope = cs.wing_structure(A_GENTLE), 5.0
    speed = lambda w, ahead=0.0: float(1 - st.divergence_margin(w, slope, 1.0, ahead)) ** -0.5  # noqa: E731
    modulus = hw.balsa_shear_modulus
    with st.balsa_moduli(st.BAD_CASE["balsa"]):
        soft = cs.wing_structure(A_GENTLE)
    assert hw.balsa_shear_modulus == modulus
    ahead = st.BAD_CASE["lift_ahead"]
    assert speed(soft, ahead) < min(speed(soft), speed(ws, ahead)) and max(speed(soft), speed(ws, ahead)) < speed(ws)
