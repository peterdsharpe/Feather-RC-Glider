"""
A folding propeller of any diameter, pitch and blade width: its thrust and torque by blade elements, for numbers (`coefficients`) and for an asb.Opti problem
(`loads`), its blades' mass and their drag when folded.

The vortex formulation is QPROP's [Drela]: each ring's circulation from the swirl it leaves behind, with Prandtl's loss at the tip, one unknown angle `psi` at each radius.

The section is not computed: at Reynolds numbers of 8,000 to 40,000 XFoil and NeuralFoil miss small propellers by 20 to 40% in drag. Its lift and drag (`section`) are
instead the one set of curves that, in these same blade elements, best gives the measured thrust and torque of 26 propellers of 2.2 to 5.5 in [UIUC], most at 5,000 to 15,000 rpm, static
and in flight. With each propeller's own angle of no lift and drag, which its drawing does not give, the curves return its CT and CP within 3 to 4% (rms) in flight and 6 to 7% static; with the
same two numbers for all, as for blades never tested, within 12 to 16%. Two static tests of this airplane's motor [Buzzard] pull 13% more than the tunnel's coefficients give at their current.

What the fit says of blades: molded ones of 0.8 to 1 mm (GWS, E-flite) have 0.77 to 0.93 of the mean drag, UIUC's printed 9% thick ones (DA4002) 1.06 to 1.22.

Parameters of a design (the first three or none; without them the propeller is the 5.5 x 3.3 in one, as `propulsion.folding_propeller_data` has it):
    propeller_diameter  [m]
    propeller_pitch     [m] Of the helix that the blades' chords lie on, at every radius
    propeller_chord     [m] The widest
    propeller_blades    "molded" (the default) or "printed": the section's drag
    propeller_pins      [m] Of each blade's pin from the axis (`PIN`, if it is not given): what sets the diameter that a bought blade, of its own length, comes to

Sources:
    [Drela] M. Drela, "QPROP Formulation", MIT, 2006: http://web.mit.edu/drela/Public/web/qprop/qprop_theory.pdf
    [UIUC]  UIUC Propeller Data Site, vol. 2: APC, E-flite, GWS, KP, Micro Invent, Plantraco, Union, Vapor and UIUC's own printed ones, with their digitized outlines
            (https://m-selig.ae.illinois.edu/props/volume-2/propDB-volume-2.html); R. W. Deters, Ph.D. thesis, 2014. Left out: the two "mit" ones, whose drawn pitch is a third
            less than they pull with.
    [Buzzard] The EX1103 6000 at 3.5 V: GWS 4025 49 g at 2.1 A, GWS 5030 60 g at 2.8 A (buzzardmodels.com/ex1103-6000kv)
"""

import functools

import aerosandbox.numpy as np
import numpy as onp

from feather import hardware as hw

rho, nu = 1.225, 1.46e-5
COUNT = 2
KEYS = ("propeller_diameter", "propeller_pitch", "propeller_chord")
DEFAULTS = dict(propeller_diameter=5.5 * 0.0254, propeller_pitch=3.3 * 0.0254, propeller_chord=13.3e-3)  # HyperFlight's [hardware: HF; feather/cad/pod.py]

### The section, by the fit: the angle of no lift and the slope [rad], the greatest lift and how it grows with (chord / radius)^2 in the turning flow, and the drag, all at Re 20,000
NO_LIFT, SLOPE = onp.radians(-1.95), 5.22
LIFT_MAX, LIFT_MAX_TURNING, LIFT_MAX_EXPONENT = 0.919, 4.0, 0.108
DRAG, DRAG_EXPONENT, DRAG_LIFT, LIFT_OF_LEAST_DRAG, DRAG_STALL = 0.038, 0.021, 0.106, 0.325, 1.41
QUALITY = dict(molded=0.9, printed=1.15)  # On DRAG: the fit's, between GWS's and the folding E-flite's; and DA4002's
# A narrower blade is not thinner: 0.9 mm outboard is what molds, and two lines of a 0.4 mm nozzle, give. So it is thicker for its chord, from 9% at today's 13.3 mm, and DRAG grows as
# exp(7 (t / c - 0.09)): a quarter more at 10 mm. NeuralFoil's trend for cambered plates of one thickness at Re 15,000, between its 15% and 30% for 12% thick
THICK, THICK_GROWTH = 0.09, 7.0

# The fit's errors (rms) in CT and CP, static and in flight, over its 26 propellers: with each one's own angle of no lift and drag, and blind, as for blades that nobody has tested
FIT = dict(propellers=26, own=(0.07, 0.06, 0.04, 0.03), blind=(0.12, 0.14, 0.15, 0.16), motor_tests=0.13)  # And how much more the motor's two static tests pull

### The blade: HyperFlight's outline (feather/cad/pod.py, `blade_outline`), over the widest chord, along the blade from its pin (0) to its tip (1)
PIN = 13e-3  # [m] Of each pin from the axis
ALONG, WIDTH = (0.045, 0.08, 0.12, 0.17, 0.22, 0.32, 0.475, 0.63, 0.77, 0.88, 0.95, 0.99), (0.29, 0.48, 0.81, 0.95, 1.0, 0.95, 0.82, 0.73, 0.65, 0.53, 0.37, 0.18)
_at = 0.045 + 0.945 * onp.sin(onp.pi / 2 * onp.linspace(0, 1, 14))  # The stations, closer together towards the tip
_width = onp.interp(_at, ALONG, WIDTH)


def sizes(params: dict) -> dict:
    """The size of a design's folding propeller: its own, or that of the one of data."""
    own = {k: params[k] for k in (*KEYS, "propeller_blades", "propeller_pins") if params.get(k) is not None}
    return {**DEFAULTS, "propeller_blades": "molded", "propeller_pins": PIN, **own}


def of(params: dict):
    """What the powertrain is to turn (`propulsion`'s and `mission`'s argument `folding`): the rigid propeller (False), the folding one of data (True), or a dict of the design's own."""
    if not params["folding_propeller"] or params.get("propeller_diameter") is None:
        return bool(params["folding_propeller"])
    return sizes(params)


def section(alpha, reynolds, chord_over_radius, quality=1.0):
    """CL and CD of a blade's section at `alpha` [rad] from its chord; `quality`: on `DRAG`."""
    x = reynolds / 2e4
    line = SLOPE * (alpha - NO_LIFT)
    top = LIFT_MAX * x**LIFT_MAX_EXPONENT * (1 + LIFT_MAX_TURNING * chord_over_radius**2)
    CL = top - np.softplus(top - line, beta=10)
    CL = -0.6 + np.softplus(CL + 0.6, beta=10)
    past = ((line - CL) ** 2 / SLOPE**2 + 1e-8) ** 0.5  # [rad] Past the angle at which it would give this lift unstalled
    CD = DRAG * quality * x**-DRAG_EXPONENT + DRAG_LIFT * (CL - LIFT_OF_LEAST_DRAG) ** 2 + DRAG_STALL * past * (CL**2 + 1e-4) ** 0.5
    return CL, CD


def quality(propeller: dict):
    """What `DRAG` is times for a propeller's blades: as they are made, and as thick for their chord as it lets them be."""
    return QUALITY[propeller["propeller_blades"]] * np.exp(THICK_GROWTH * THICK * (DEFAULTS["propeller_chord"] / propeller["propeller_chord"] - 1))


def outline(propeller: dict):
    """(radius, chord, angle to the disc [rad], tip's radius) at the stations of the blade."""
    tip, pin = propeller["propeller_diameter"] / 2, propeller.get("propeller_pins", PIN)
    r = pin + (tip - pin) * _at
    return r, propeller["propeller_chord"] * _width, np.arctan(propeller["propeller_pitch"] / (2 * np.pi * r)), tip


def _elements(psi, along, n, r, chord, beta, tip, quality):
    """At QPROP's angles `psi`: what the circulation lacks of the section's lift [m^2/s] (zero at the solution), and thrust and torque per radius."""
    round_ = 2 * np.pi * n * r
    U = (along**2 + round_**2) ** 0.5
    Wa, Wt = (along + U * np.sin(psi)) / 2, (round_ + U * np.cos(psi)) / 2
    W = (Wa**2 + Wt**2) ** 0.5
    helix = np.fmax(r / tip * Wa / Wt, 1e-3)
    loss = 2 / np.pi * np.arccos(np.exp(-COUNT / 2 * (1 - r / tip) / helix))
    circulation = (round_ - Wt) * 4 * np.pi * r / COUNT * loss * (1 + (4 * helix * tip / (np.pi * COUNT * r)) ** 2) ** 0.5
    CL, CD = section(beta - np.arctan2(Wa, Wt), W * chord / nu, chord / r, quality)
    lift, drag = W * chord * CL / 2, W * chord * CD / 2
    return circulation - lift, rho * COUNT * (lift * Wt - drag * Wa), rho * COUNT * (lift * Wa + drag * Wt) * r


def elements(r, chord, beta, tip, along, n, quality=1.0):
    """Thrust [N], torque [N m] and the angles `psi` of blades of numbers, at airspeeds `along` [m/s] and shaft speeds `n` [1/s] (arrays of one length)."""
    along, n = (onp.atleast_1d(onp.asarray(x, dtype=float))[:, None] for x in (along, n))
    low, high = onp.zeros((len(n), len(r))), onp.full((len(n), len(r)), onp.pi / 2 - 1e-3)
    for _ in range(40):
        psi = (low + high) / 2
        over = _elements(psi, along, n, r, chord, beta, tip, quality)[0] > 0
        low, high = onp.where(over, low, psi), onp.where(over, psi, high)
    _, thrust, torque = _elements(psi, along, n, r, chord, beta, tip, quality)
    return onp.trapezoid(thrust, r, axis=1), onp.trapezoid(torque, r, axis=1), psi


@functools.lru_cache(maxsize=256)
def _table(diameter, pitch, chord, blades, pins):
    J, n = onp.linspace(0, 1.4, 57), onp.geomspace(15, 420, 9)
    JJ, N = onp.meshgrid(J, n, indexing="ij")
    propeller = dict(propeller_diameter=diameter, propeller_pitch=pitch, propeller_chord=chord, propeller_blades=blades, propeller_pins=pins)
    T, Q, _ = elements(*outline(propeller), (JJ * N * diameter).ravel(), N.ravel(), quality(propeller))
    return J, onp.log(n), (T / (rho * N.ravel() ** 2 * diameter**4)).reshape(JJ.shape), (2 * onp.pi * Q / (rho * N.ravel() ** 2 * diameter**5)).reshape(JJ.shape)


def coefficients(J, rpm, propeller: dict):
    """CT and CP of a propeller (`of`), interpolated in a table of the blade elements over J = V / (n D) up to 1.4 and 900 to 25,000 rpm."""
    J_at, n_at, *tables = _table(*(float(propeller[k]) for k in KEYS), propeller["propeller_blades"], float(propeller.get("propeller_pins", PIN)))
    J, n = onp.broadcast_arrays(onp.clip(J, 0, J_at[-1]), onp.clip(onp.log(onp.maximum(rpm, 1e-3) / 60), n_at[0], n_at[-1]))
    i, k = (onp.clip(onp.searchsorted(at, x) - 1, 0, len(at) - 2) for at, x in ((J_at, J), (n_at, n)))
    a, b = (J - J_at[i]) / (J_at[i + 1] - J_at[i]), (n - n_at[k]) / (n_at[k + 1] - n_at[k])
    return tuple((1 - a) * ((1 - b) * t[i, k] + b * t[i, k + 1]) + a * ((1 - b) * t[i + 1, k] + b * t[i + 1, k + 1]) for t in tables)


def loads(opti, along, n, propeller: dict):
    """Thrust [N] and torque [N m] as expressions of `opti`, at one airspeed and shaft speed [1/s], any of them and of the propeller's sizes variables: the angles `psi` are variables too."""
    (r, chord, beta, tip), drag = outline(propeller), quality(propeller)
    start = lambda x: onp.ravel(opti.value(x, opti.initial())).astype(float)  # noqa: E731
    _, _, psi0 = elements(*(start(x + onp.zeros(len(_at))) for x in (r, chord, beta)), start(tip)[0], start(along), start(n), start(drag)[0])
    psi = opti.variable(init_guess=psi0[0], lower_bound=0, upper_bound=np.pi / 2)
    lacks, thrust, torque = _elements(psi, along, n, r, chord, beta, tip, drag)
    opti.subject_to(lacks / 0.05 == 0)  # [m^2/s] About the circulation in the climb
    return np.trapezoid(thrust, r), np.trapezoid(torque, r)


def size(params: dict):
    """The folded blades' area over that of today's: their widest chord times their length from the pins."""
    p = of(params)
    if not isinstance(p, dict):
        return 1.0
    return p["propeller_chord"] * (p["propeller_diameter"] / 2 - p["propeller_pins"]) / (DEFAULTS["propeller_chord"] * (DEFAULTS["propeller_diameter"] / 2 - PIN))


def mass(params: dict):
    """Of a folding propeller with its spinner, hub and pins [kg]: the blades as thick as today's, so by their area."""
    if not isinstance(of(params), dict):
        return hw.folding_propeller_mass
    return hw.folding_yoke_mass + hw.folding_blades_mass * size(params)


def center_x(params: dict):
    """Of the mass of the folding propeller, its blades folded [m] behind the motor's face, along the shaft."""
    p = of(params)
    if not isinstance(p, dict):
        return hw.folding_propeller_x
    hinged = hw.folding_blades_mass * size(params)  # Each blade's own center is 0.34 of its length behind its pin (feather/cad/pod.py)
    return (hw.folding_yoke_mass * hw.folding_yoke_x + hinged * (hw.folding_pin_x + 0.34 * (p["propeller_diameter"] / 2 - p["propeller_pins"]))) / (hw.folding_yoke_mass + hinged)


def folded_drag_area(params: dict):
    """[m^2] Of the folded blades on the pod, by their area."""
    return hw.folding_propeller_drag_area * size(params)
