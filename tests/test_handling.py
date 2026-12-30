"""Tests of feather.handling: the lifting line, the sections' maximum lift, and TN 713's stall criterion."""
import json

import aerosandbox as asb
import numpy as onp
import pytest

from feather import design as d, geometry as geo, handling as h

DESIGN = "tests/data/design_2026.json"


def ideal_slope(n):  # 2 pi per radian, in 1/deg, at n stations of both halves
    return [onp.full(n, 2 * onp.pi * onp.pi / 180)] * 2


@pytest.fixture(scope="module")
def wing():
    """design_2026's wing, at its stations, and its saved straight glide and design turn."""
    p = d.load_params(DESIGN)
    perf = json.loads(open(DESIGN.replace(".json", ".performance.json")).read())
    xsecs = geo.make_wing(p).xsecs
    chord = onp.array([float(x.chord) for x in xsecs])
    cg = [float(v) for v in d.make_design(p).mass_props_TOGW.xyz_cg]
    turn_speed = perf["speed"] / onp.cos(onp.radians(25.0)) ** 0.5
    return dict(
        p=p,
        perf=perf,
        eta=onp.asarray(geo.wing_stations(p)),
        half_span=p["span"] / 2,
        chord=chord,
        x=onp.array([float(x.xyz_le[0]) for x in xsecs]) + chord / 4,
        dihedral=p["wing_dihedral"],
        airfoil=geo.make_wing_airfoil(p),
        cg=cg,
        straight=(asb.OperatingPoint(velocity=perf["speed"], alpha_deg=perf["alpha"]), onp.array(perf["twist"])),
        turn=(
            h.steady_turn(turn_speed, perf["turn_alpha"], perf["turn_sideslip"], 25.0, perf["turn_gamma"]),
            onp.array(perf["turn_twist"]),
        ),
    )


def args(w, case):
    op, twist = w[case]
    return (op, w["eta"], w["half_span"], w["chord"], twist, w["dihedral"])


def reshaped(w, shape, washout=0.0, op=None, **kwargs):
    """`stall_margins` in design_2026's glide (or `op`), with its chords' shape `shape` at its area and `washout` [deg]
    of linear washout added."""
    chord = shape * onp.trapezoid(w["chord"], w["eta"]) / onp.trapezoid(shape, w["eta"])
    return h.stall_margins(op or w["straight"][0], w["eta"], w["half_span"], chord, w["straight"][1] - washout * w["eta"],
                           w["dihedral"], w["airfoil"], x=w["x"] - w["chord"] / 4 + chord / 4, xyz_ref=w["cg"], **kwargs)


def test_rectangular_wing_lift_slope():
    """Prandtl's lifting line of a flat rectangular wing of aspect ratio 6 has a lift slope of about
    2 pi / (1 + 2 (1 + tau) / AR), tau = 0.17 [Glauert]: 4.52 per radian."""
    eta = onp.linspace(0, 1, 11)
    ll = h.lifting_line(
        asb.OperatingPoint(velocity=10, alpha_deg=4), eta, 1.0, onp.full(11, 1 / 3), onp.zeros(11), 0.0,
        ideal_slope(11), [onp.zeros(11)] * 2, strips_per_panel=3,
    )
    CL_alpha = 180 / onp.pi * onp.sum(ll["right"]["cl_per_alpha"] * ll["width"]) / 1.0
    assert CL_alpha == pytest.approx(2 * onp.pi / (1 + 2 * 1.17 / 6), rel=0.03)
    assert onp.allclose(ll["right"]["cl"], ll["left"]["cl"])
    assert onp.allclose(ll["right"]["cl"], 4 * ll["right"]["cl_per_alpha"])  # Affine, through zero lift at 0


def test_sideslip_turn_and_rates(wing):
    """Sideslip from the right raises the right half's lift on a dihedral wing; in a right turn the right
    (inner) half is slower; the lift agrees with a vortex lattice of the same wing within 15% (a lifting
    line's lift runs up to about 10% above a vortex lattice's: AeroSandbox's LiftingLine docs)."""
    n = len(wing["eta"])
    op = asb.OperatingPoint(velocity=3.1, alpha_deg=4.5, beta_deg=10)
    ll = h.lifting_line(op, wing["eta"], wing["half_span"], wing["chord"], onp.zeros(n), wing["dihedral"],
                        ideal_slope(n), [onp.zeros(n)] * 2, x=wing["x"], xyz_ref=wing["cg"])
    assert onp.all(ll["right"]["cl"] > ll["left"]["cl"])
    turn, _ = wing["turn"]
    flow = h.local_flow(turn, wing["eta"], wing["half_span"], onp.zeros(n), wing["dihedral"], wing["x"], wing["cg"])
    assert flow["right"]["speed"][-1] < 0.65 * turn.velocity < flow["right"]["speed"][0]  # R = 2.1 m, b/2 = 0.96 m
    assert flow["left"]["speed"][-1] > 1.3 * turn.velocity

    w = geo.make_wing(wing["p"])
    for xsec in w.xsecs:
        xsec.airfoil = asb.Airfoil("naca0002")
    plane = asb.Airplane(wings=[w], s_ref=w.area(), xyz_ref=wing["cg"])
    vlm = asb.VortexLatticeMethod(plane, turn, spanwise_resolution=4, chordwise_resolution=6, xyz_ref=wing["cg"])
    vlm.run()
    ll = h.lifting_line(turn, wing["eta"], wing["half_span"], wing["chord"], onp.zeros(n), wing["dihedral"],
                        ideal_slope(n), [onp.zeros(n)] * 2, x=wing["x"], xyz_ref=wing["cg"])
    for side in h.SIDES:
        loads = vlm.get_spanwise_loads(wing=0, side=side)
        y = loads["distance_from_root"] / wing["half_span"]
        inner = (y > 0.05) & (y < 0.9)
        mine = onp.interp(y[inner], ll["eta"], ll[side]["cl"])
        assert mine == pytest.approx(loads["CL"][inner], rel=0.15)


def test_section_cl_max_is_the_first_peak(wing):
    """The smooth maximum finds NeuralFoil's c_l peak before the lift first falls 5% below its running
    maximum (as `performance.stall` does for the airplane), not the deep-stall branch beyond."""
    af = wing["airfoil"]
    Re = onp.array([15e3, 30e3, 50e3])
    sections = h.section_cl_max(af, Re)
    alphas = onp.arange(0, 20.01, 0.05)
    for i, r in enumerate(Re):
        cl = af.get_aero_from_neuralfoil(alpha_deg=alphas, Re=r * onp.ones_like(alphas), model_size="medium")["CL"]
        running = onp.fmax.accumulate(cl)
        past = onp.flatnonzero(cl < 0.95 * running)
        k = int(onp.argmax(cl[: past[0]]))
        assert sections["cl_max"][i] == pytest.approx(cl[k], abs=0.02)
        assert sections["alpha_cl_max"][i] == pytest.approx(alphas[k], abs=0.5)
        assert cl.max() >= cl[k] + (0.1 if r < 20e3 else 0.0)  # The deep-stall branch, left out, lies higher at 15k
    assert onp.all(sections["lift_slope"] > 0)


@pytest.mark.parametrize("case, rms", [("straight", 0.04), ("turn", None)])
def test_section_cl_against_liftingline(wing, case, rms):
    """Section c_l along the span against AeroSandbox's nonlinear LiftingLine with NeuralFoil. In the turn
    the inner wing's sections at eta 0.55-0.8 sit at the laminar bubble's jump in c_l, where the nonlinear
    problem has more than one solution, so only the outer wing is compared there."""
    op, twist = wing[case]
    sc = h.section_cl(*args(wing, case), wing["airfoil"], x=wing["x"], xyz_ref=wing["cg"], method="secant")
    w = geo.make_wing(wing["p"], twist=twist)
    plane = asb.Airplane(wings=[w], s_ref=w.area(), xyz_ref=wing["cg"])
    ll = asb.LiftingLine(plane, op, model_size="medium", spanwise_resolution=4, xyz_ref=wing["cg"])
    ll.run()
    for side in h.SIDES if case == "straight" else ("left",):
        loads = ll.get_spanwise_loads(wing=0, side=side)
        y = loads["distance_from_root"] / wing["half_span"]
        inner = y < 0.95
        diff = onp.interp(y[inner], sc["eta"], sc[side]["cl"]) - loads["CL"][inner]
        assert onp.sqrt(onp.mean(diff**2)) < (rms or 0.05)


def test_tn713_on_design_2026(wing):
    """design_2026 fails TN 713: in straight flight the stall starts near eta 0.9 (AeroSandbox's nonlinear
    LiftingLine, swept in alpha with these c_l,max, has it at eta 0.74-0.87 near alpha 7.5 deg), and in
    the design turn on the inner (right) wing near eta 0.7 (LiftingLine: eta 0.7 near alpha 3.5 deg)."""
    straight = h.stall_margins(*args(wing, "straight"), wing["airfoil"], x=wing["x"], xyz_ref=wing["cg"], method="secant")
    assert 0.8 < straight["eta_stall"] < 0.95
    assert 5.5 < straight["alpha_stall"] < 8
    assert straight["margin_07"]["right"] == pytest.approx(straight["margin_07"]["left"])
    assert straight["required_07"] == pytest.approx(0.1 * straight["eta_stall"] / 0.7, abs=0.003)
    assert straight["criterion"]["right"] < 0
    assert straight["margin_outboard"]["right"] < 0.02  # The stall starts outboard of 0.7 b/2
    turn = h.stall_margins(*args(wing, "turn"), wing["airfoil"], x=wing["x"], xyz_ref=wing["cg"], method="secant")
    assert turn["right_stall"] > 0.95
    assert 0.6 < turn["eta_stall"] < 0.75
    assert turn["alpha_stall"] < straight["alpha_stall"]
    assert turn["margin_07"]["right"] < 0.05 < 0.3 < turn["margin_07"]["left"]


def test_casadi(wing):
    """Inside an asb.Opti problem, with the chords and twists as variables, the criterion is the same as
    with numbers, and its gradient is finite."""
    import casadi as cas

    op, twist = wing["straight"]
    opti = asb.Opti()
    chord = opti.variable(init_guess=wing["chord"])
    twists = opti.variable(init_guess=twist)
    x = wing["x"] - wing["chord"] / 4 + chord / 4
    common = dict(xyz_ref=wing["cg"])
    sym = h.stall_margins(op, wing["eta"], wing["half_span"], chord, twists, wing["dihedral"], wing["airfoil"], x=x, **common)
    num = h.stall_margins(*args(wing, "straight"), wing["airfoil"], x=wing["x"], **common)
    for key in ("alpha_stall", "eta_stall", "CL_stall", "required_07"):
        assert float(opti.debug.value(sym[key], opti.initial())) == pytest.approx(float(num[key]), rel=1e-6)
    for key in ("margin_07", "criterion", "margin_outboard"):
        assert float(opti.debug.value(sym[key]["right"], opti.initial())) == pytest.approx(float(num[key]["right"]), abs=1e-6)
    assert float(opti.debug.value(sym["criterion_damping"], opti.initial())) == pytest.approx(float(num["criterion_damping"]), abs=1e-6)
    for expression in (sym["criterion"]["right"], sym["criterion_damping"]):
        gradient = opti.debug.value(cas.gradient(expression, cas.vertcat(*cas.symvar(expression))), opti.initial())
        assert onp.all(onp.isfinite(gradient))


def test_linear_method_agrees_and_stays_finite(wing):
    """The linear method (the optimizer's) on design_2026: the stall starts outboard as with the secant method,
    within a degree of its onset; and on wild planforms (chords scaled 0.2-3 times, 10 deg of wash-in or washout,
    0-30 deg of dihedral), where the secant method's passes ran away, every output stays finite and in range."""
    straight = h.stall_margins(*args(wing, "straight"), wing["airfoil"], x=wing["x"], xyz_ref=wing["cg"])
    secant = h.stall_margins(*args(wing, "straight"), wing["airfoil"], x=wing["x"], xyz_ref=wing["cg"], method="secant")
    assert straight["eta_stall"] > 0.7 and abs(straight["alpha_stall"] - secant["alpha_stall"]) < 1.0
    op, twist = wing["straight"]
    rng = onp.random.default_rng(0)
    for _ in range(6):
        scale = onp.exp(rng.uniform(onp.log(0.2), onp.log(3.0), len(wing["chord"])))
        twists = twist + onp.linspace(0, rng.uniform(-10, 10), len(wing["chord"]))
        chord = wing["chord"] * scale
        r = h.stall_margins(op, wing["eta"], wing["half_span"], chord, twists, rng.uniform(0, 30), wing["airfoil"],
                            x=wing["x"] - wing["chord"] / 4 + chord / 4, xyz_ref=wing["cg"])
        assert -30 < float(r["alpha_stall"]) < 40 and 0 <= float(r["eta_stall"]) <= 1
        assert all(-3 < float(v) < 3 for v in r["criterion_outboard"].values())
        assert -1 < float(r["criterion_damping"]) < 1


def test_damping_criterion(wing):
    """The optimizer's criterion, the damping in roll that TN 713's roll disturbance loses to the stall against a
    center-stalling wing (`criterion_damping`): design_2026 fails it, as it fails TN 713; its wing made rectangular
    at the same area passes it untwisted, and by the optimizer's margin with 2 deg of linear washout; tapered 0.5, it needs
    about 3.5 deg to pass and 6 deg to pass by the margin.
    """
    assert float(reshaped(wing, wing["chord"])["criterion_damping"]) < -0.2
    rectangle, tapered = onp.ones_like(wing["eta"]), 1 - 0.5 * wing["eta"]
    enough = d.Settings().stall_progression_min
    assert 0 < float(reshaped(wing, rectangle)["criterion_damping"]) < enough
    assert float(reshaped(wing, rectangle, washout=2.5)["criterion_damping"]) > enough
    assert float(reshaped(wing, tapered, washout=3.0)["criterion_damping"]) < -0.02
    assert 0.02 < float(reshaped(wing, tapered, washout=4.0)["criterion_damping"]) < enough
    assert float(reshaped(wing, tapered, washout=6.5)["criterion_damping"]) > enough


def test_damping_criterion_does_not_level_off(wing):
    """Past zero the criterion still tells a gentler stall: each further 1.5 deg of washout on a rectangle adds to it. With
    the state of stall at 20% of the lift slope gone it stopped near +0.1 (wing A, 2026-12-30), and the optimizer met any
    margin on it with wings that lost most of their damping in roll near C_L,max."""
    rectangle = onp.ones_like(wing["eta"])
    scores = [float(reshaped(wing, rectangle, washout=w)["criterion_damping"]) for w in (0.0, 1.5, 3.0)]
    assert onp.diff(scores).min() > 0.02 and scores[-1] > 0.15, scores


def test_a_pinched_chord_does_not_pass(wing):
    """A narrow strip that stalls early does not decide the damping criterion: pinching the chord at 80% of the
    half-span by 30% moves the stall onset out to there on wings that stall outboard already, and raises the criterion
    neither on them nor on a wing that passes. Judged at the stall onset, until round 14, it rose from -0.40 to -0.09 on
    the first of these, and from -0.42 to -0.26 on the second."""
    pinch = 1 - 0.3 * onp.fmax(0, 1 - abs(wing["eta"] - 0.8) / 0.2)
    for tip, washout, passes in ((0.5, 0.0, False), (0.35, 2.0, False), (0.5, 6.0, True)):
        chord = 1 - (1 - tip) * wing["eta"]
        plain, pinched = reshaped(wing, chord, washout), reshaped(wing, chord * pinch, washout)
        assert passes or float(pinched["eta_stall"]) > float(plain["eta_stall"]) + 0.15
        assert (float(plain["criterion_damping"]) > 0) == passes
        assert float(pinched["criterion_damping"]) < float(plain["criterion_damping"]) + 0.005


def test_damping_criterion_in_the_turn(wing):
    """In the design turn the inner half stalls first on any planform: against the marginal wing in the same turn, a
    washed-out rectangle passes, and a wing without a turn (the straight result against itself) gets its straight value."""
    op, twist = wing["turn"]
    rectangle, washout = onp.ones_like(wing["eta"]), 2.0
    straight = reshaped(wing, rectangle, washout)
    turn = reshaped(wing, rectangle, washout, op=op, straight=straight)
    assert float(turn["right_stall"]) > 0.95 and float(turn["criterion_damping"]) > 0.01
    same = reshaped(wing, rectangle, washout, straight=straight)
    assert float(same["criterion_damping"]) == pytest.approx(float(straight["criterion_damping"]), abs=1e-9)


def test_damping_criterion_with_a_vanishing_tip(wing):
    """The damping criterion and its gradient by the chords stay finite as the tip chord goes to zero, and the criterion
    moves smoothly with it."""
    import casadi as cas

    x_le = wing["x"] - wing["chord"] / 4
    values = []
    for tip in (1e-2, 1e-3, 1e-4, 1e-5):
        opti = asb.Opti()
        chord = opti.variable(init_guess=wing["chord"][0] * (1 - wing["eta"]) + tip)
        r = h.stall_margins(wing["straight"][0], wing["eta"], wing["half_span"], chord, wing["straight"][1],
                            wing["dihedral"], wing["airfoil"], x=x_le + chord / 4, xyz_ref=wing["cg"])["criterion_damping"]
        values.append(float(opti.debug.value(r, opti.initial())))
        gradient = opti.debug.value(cas.gradient(r, cas.vertcat(*cas.symvar(r))), opti.initial())
        assert onp.all(onp.isfinite(gradient)) and onp.abs(gradient).max() < 100  # [1/m]
    assert -1 < min(values) and max(values) < 1 and abs(values[-1] - values[-2]) < 0.01


def test_induced_drag():
    """The lifting line's induced drag (`induced_drag`): an elliptic wing has a span efficiency of 1 (within the strips'
    discretization); a rectangular flat plate of aspect ratio 6, the converged vortex lattice's 0.982; 5 deg of linear washout lowers the elliptic wing's at the same lift; and with a lift target the drag
    goes as its square."""
    eta = onp.asarray(geo.np.sinspace(0, 1, 21, reverse_spacing=True), dtype=float)
    airfoil = asb.Airfoil("naca0008")
    op = asb.OperatingPoint(velocity=10, alpha_deg=4)
    elliptic = 0.4 * onp.sqrt(onp.fmax(1 - eta**2, 1e-4))
    flat = h.induced_drag(op, eta, 1.0, elliptic, onp.zeros(21), 0.0, airfoil, x=0.1, strips_per_panel=4)
    assert flat["e"] == pytest.approx(1.0, abs=0.03)
    rectangular = h.induced_drag(op, onp.linspace(0, 1, 21), 1.0, onp.full(21, 1 / 3), onp.zeros(21), 0.0, airfoil, x=0.1,
                                 strips_per_panel=4)
    assert rectangular["e"] == pytest.approx(0.982, rel=0.015)  # The converged vortex lattice's, AR 6 flat plate
    # A rolling moment on the same lift costs drag; none leaves it as it was
    rolled = h.induced_drag(op, eta, 1.0, elliptic, onp.zeros(21), 0.0, airfoil, x=0.1, strips_per_panel=4,
                            lift=float(flat["L"]), rolling_moment=0.1 * float(flat["L"]))
    level = h.induced_drag(op, eta, 1.0, elliptic, onp.zeros(21), 0.0, airfoil, x=0.1, strips_per_panel=4,
                           lift=float(flat["L"]), rolling_moment=0.0)
    assert float(level["D"]) == pytest.approx(float(flat["D"]), rel=1e-6) and float(rolled["D"]) > 1.02 * float(flat["D"])
    washed = h.induced_drag(op, eta, 1.0, elliptic, -5 * eta, 0.0, airfoil, x=0.1, strips_per_panel=4, lift=float(flat["L"]))
    assert washed["L"] == pytest.approx(flat["L"], rel=1e-9) and washed["e"] < 0.97 * flat["e"]
    double = h.induced_drag(op, eta, 1.0, elliptic, onp.zeros(21), 0.0, airfoil, x=0.1, strips_per_panel=4,
                            lift=2 * float(flat["L"]))
    assert double["D"] == pytest.approx(4 * flat["D"], rel=0.02)

