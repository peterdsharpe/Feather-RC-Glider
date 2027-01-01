"""
Glide performance of a Feather design: the speed polar, the circling polar, and the climb rate in a
thermal.

Every glide here is a trim by `asb.Trim`, with `asb.AeroBuildup(model_size="medium")` as in
`feather.design`, at sea level (ISA), unpowered, with the drag of the stopped propeller and the pod
(`feather.design.parasite_drag_area`) as a negative thrust. Straight glides are
trimmed by the ruddervators as elevators; banked glides by elevator and rudder together, with the
sideslip as an extra unknown. As in `feather.design`, the wing is bent by its 1 g load and twisted as
each glide twists it (`feather.design.elastic_twist`), except in `stall`, at speeds where the twist is
small.

Run as `python -m feather.analysis.performance [design.json ...]` to write the figures and a summary
under build/performance/, for the 2023 design and the designs given.
"""

import contextlib
import functools
import json
import sys
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np

from feather import design as dsn_module
from feather import handling
from feather import hardware as hw
from feather import transition

ROOT = Path(__file__).resolve().parents[2]
DESIGN_2023 = ROOT / "designs" / "design_2023.json"
BUILD = ROOT / "build" / "performance"

analysis = functools.partial(transition.wing_analysis, model_size="medium")  # Of a design's params


class _ErringStack(transition._TransitionStack):
    """`stack`, the airfoils of an airplane's strips, with the errors of `airfoil_error` at those that have a `cl_max` (NaN: none)."""

    def __init__(self, stack, cl_max, drag, max_lift):
        self.__dict__.update(stack.__dict__)
        self._cl_max, self._drag, self._max_lift = cl_max, drag, max_lift

    def _get_lift_with_derivatives(self, *args, **kwargs):
        return None  # AeroSandbox's shortcut round the method below, which it then calls

    def get_aero_from_neuralfoil(self, **kwargs):
        aero = dict(super().get_aero_from_neuralfoil(**kwargs))
        cl_max = self._cl_max[self._indices]
        errs = ~np.isnan(cl_max)
        near_stall = 1 / (1 + np.exp(-(aero["CL"] / np.where(errs, cl_max, 1.0) - 0.85) / 0.04))
        aero["CD"] = aero["CD"] * (1 + errs * (self._drag - 1))
        aero["CL"] = aero["CL"] * (1 + errs * (self._max_lift - 1) * near_stall)
        return aero


@contextlib.contextmanager
def airfoil_error(params, drag: float = 1.0, max_lift: float = 1.0):
    """
    While it is open, this module's glides of the design `params` have wing sections with `drag` times the drag that NeuralFoil
    gives, and `max_lift` times its maximum lift: what an error of NeuralFoil's would do. The lift is left as it is far below
    the stall, and falls short by half of the error at 85% of each section's maximum. The V-tail's sections, and the moments
    that twist the wing, stay as they are.
    """
    global analysis
    sections = _design(params).wing.xsecs
    chords = np.array([float(section.chord) for section in sections])
    reynolds = asb.OperatingPoint(velocity=stall(params)["speed"]).reynolds(1.0) * chords
    cl_max = np.array([float(np.ravel(handling.section_cl_max(dsn_module._with_transition(params, section.airfoil), np.array([Re]))["cl_max"])[0])
                       for section, Re in zip(sections, reynolds)])
    order = np.argsort(chords)

    class ErringBuildup(transition.OpenBottomBuildup):
        def _get_wing_strips(self, wings):
            strips = super()._get_wing_strips(wings)
            wing = np.arange(strips.n_strips) < strips.slices[0].stop  # The first of the airplane's
            strips.airfoils = _ErringStack(strips.airfoils, np.where(wing, np.interp(strips.chord, chords[order], cl_max[order]), np.nan), drag, max_lift)
            return strips

    kept = analysis
    analysis = functools.partial(transition.wing_analysis, method=ErringBuildup, model_size="medium")
    try:
        yield
    finally:
        analysis = kept


### Two thermals of Allen's model, 30 m above ground. Allen fit it to soundings at Desert Rock, Nevada, where
# the convective velocity scale w* is zero at sunrise and largest near noon:
# - EARLY_MORNING: a boundary layer 100 m deep and w* = 0.5 m/s, toward the weakest of his soundings (w* 0.46
#   m/s, zi 25-100 m): the calm early morning Feather is meant for;
# - MIDDAY: 500 m and w* = 1 m/s, about his January monthly mean: a weak midday thermal.
EARLY_MORNING = dict(z=30.0, zi=100.0, w_star=0.5)
MIDDAY = dict(z=30.0, zi=500.0, w_star=1.0)
THERMALS = {"early morning": EARLY_MORNING, "midday": MIDDAY}


def _design(params):
    return params if isinstance(params, dsn_module.Design) else dsn_module.make_design(params)


def _flexible_trim(opti, design, speed, mass_props, controls, bank_angle, gamma, init_alpha=3.0, n_crit=9.0) -> asb.Trim:
    """An `asb.Trim` in `opti`, at one airspeed, of `design` with its wing as it deforms there: the angle of
    attack is an unknown of its own, from which the twist follows, and equals the trim's. `n_crit` is NeuralFoil's in
    the trim; the wing's shape keeps that of n_crit 9, as in `feather.design`."""
    wing_structure = dsn_module.wing_structure_of(design.params)
    weight = mass_props.mass * hw.g
    alpha = opti.variable(init_guess=init_alpha, lower_bound=-20, upper_bound=30)
    load_factor = 1 / np.cosd(bank_angle)
    twist, camber = dsn_module.flight_shape(design, wing_structure, speed, alpha, load_factor, weight=weight)
    trim = asb.Trim(
        airplane=dsn_module.deformed_airplane(design, twist, dsn_module.bend(wing_structure, weight), camber),
        op_point=asb.OperatingPoint(velocity=speed),
        mass_props=mass_props,
        controls=list(controls),
        bank_angle_deg=bank_angle,
        flight_path_angle_deg=gamma,
        analysis=analysis(design.params, n_crit=n_crit),
        opti=opti,
    )
    opti.subject_to(trim.op_point.alpha_deg == alpha)
    # The wing's induced drag by the lifting line, as in the optimization (`design.induced_drag_correction`)
    trim.induced_correction = dsn_module.induced_drag_correction(design, trim, twist, camber)[0]
    return trim


def _solve_glides(design, speeds, controls, bank_angle, mass_props, guess: dict = None, alpha_max: float = None,
                  n_crit: float = 9.0) -> dict:
    """One glide, at one airspeed, as a small `asb.Opti` problem, started from `guess` (a result of this
    function, of a glide nearby) if given. With `alpha_max` [deg], the airspeed is free instead (`speeds`
    its first guess): the glide of least sink below that angle of attack."""
    n = 1
    opti = asb.Opti()
    if alpha_max is not None:
        speeds = opti.variable(init_guess=float(speeds), lower_bound=0.5, upper_bound=30)
    gamma = opti.variable(init_guess=guess["gamma"] if guess else -4.0, lower_bound=-45, upper_bound=0)
    trim = _flexible_trim(
        opti, design, speeds, mass_props, controls, bank_angle, gamma, init_alpha=guess["alpha"] if guess else 3.0, n_crit=n_crit
    )
    if guess:  # The trim's own unknowns too
        opti.set_initial(trim.op_point.alpha_deg, guess["alpha"])
        if len(controls) >= 2:
            opti.set_initial(trim.op_point.beta_deg, guess.get("sideslip", 0.0))
        for control in controls:
            opti.set_initial(trim.deflections_deg[control], guess.get(control, 0.0))
    drag_area = dsn_module.parasite_drag_area(design.params, speeds)
    correction = trim.induced_correction
    opti.subject_to(trim.thrust == -trim.op_point.dynamic_pressure() * drag_area - correction)
    if alpha_max is not None:
        opti.subject_to(trim.op_point.alpha_deg <= alpha_max)
        opti.minimize(-speeds * np.sind(gamma))
    sol = opti.solve(verbose=False, max_iter=500)
    correction = sol(correction)
    trim, gamma = sol(trim), sol(gamma)
    drag_area = sol(drag_area) if np.is_symbolic(drag_area) else drag_area
    if alpha_max is not None:
        speeds = float(sol(speeds))
    speeds = np.broadcast_to(speeds, (n,)) if n > 1 else speeds
    return dict(
        speed=speeds,
        gamma=gamma,
        sink_rate=-speeds * np.sind(gamma),
        LD=trim.aero["L"] / (trim.aero["D"] + trim.op_point.dynamic_pressure() * drag_area + correction),
        CL=trim.aero["CL"],
        alpha=trim.op_point.alpha_deg,
        sideslip=trim.op_point.beta_deg,
        **trim.deflections_deg,
        confidence=trim.aero["analysis_confidence"],
    )


def _iterate_glides(design, speeds, controls, bank_angle, mass_props) -> dict:
    """
    The glides, by fixed-point iteration on the flight path angle, gamma = -asin(D / W), and on the
    wing's twist, from each trim's angle of attack: all at once first on the undeformed wing, then
    each on its own deformed one (AeroSandbox's analyses take one geometry at a time).
    """
    weight = mass_props.mass * hw.g
    drag_area = dsn_module.parasite_drag_area(design.params, speeds)
    n = max(np.length(speeds), np.length(bank_angle), len(mass_props))
    gamma = np.full(n, -4.0) if n > 1 else -4.0
    airplane = design.airplane
    for _ in range(10):
        trim = asb.Trim(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=speeds),
            mass_props=mass_props,
            controls=list(controls),
            bank_angle_deg=bank_angle,
            flight_path_angle_deg=gamma,
            analysis=analysis(design.params),
        )
        drag = trim.aero["D"] + trim.op_point.dynamic_pressure() * drag_area
        new_gamma = -np.degrees(np.arcsin(drag / weight))
        if np.max(np.abs(new_gamma - gamma)) < 1e-3:  # [deg]
            break
        gamma = new_gamma
    if n > 1:
        def item(x, i):
            return np.ravel(x)[i] if np.length(x) > 1 else x

        def mass_item(i):
            if len(mass_props) == 1:
                return mass_props
            return mass_props[i]

        points = [
            _deformed_glide(design, item(speeds, i), controls, item(bank_angle, i), mass_item(i), item(gamma, i), item(trim.op_point.alpha_deg, i))
            for i in range(n)
        ]
        return {k: np.array([float(np.ravel(point[k])[0]) for point in points]) for k in points[0]}
    return _deformed_glide(design, speeds, controls, bank_angle, mass_props, gamma, trim.op_point.alpha_deg)


def _deformed_glide(design, speed, controls, bank_angle, mass_props, gamma, alpha) -> dict:
    """One glide on the deformed wing, iterated from the flight path angle and angle of attack [deg]
    of the undeformed one."""
    weight = mass_props.mass * hw.g
    drag_area = dsn_module.parasite_drag_area(design.params, speed)
    wing_structure = dsn_module.wing_structure_of(design.params)
    deflection = dsn_module.bend(wing_structure, weight)
    for _ in range(10):
        twist, camber = dsn_module.flight_shape(design, wing_structure, speed, alpha, 1 / np.cosd(bank_angle), weight=weight)
        trim = asb.Trim(
            airplane=dsn_module.deformed_airplane(design, twist, deflection, camber),
            op_point=asb.OperatingPoint(velocity=speed),
            mass_props=mass_props,
            controls=list(controls),
            bank_angle_deg=bank_angle,
            flight_path_angle_deg=gamma,
            analysis=analysis(design.params),
        )
        correction = dsn_module.induced_drag_correction(design, trim, twist, camber)[0]  # As in the optimization
        drag = trim.aero["D"] + trim.op_point.dynamic_pressure() * drag_area + correction
        new_gamma = -np.degrees(np.arcsin(drag / weight))
        new_alpha = trim.op_point.alpha_deg
        converged = abs(new_gamma - gamma) < 1e-3 and abs(new_alpha - alpha) < 1e-3  # [deg]
        gamma, alpha = new_gamma, new_alpha
        if converged:
            break
    speeds = speed
    n = 1
    return dict(
        speed=np.broadcast_to(speeds, (n,)) if n > 1 else speeds,
        gamma=gamma,
        sink_rate=-speeds * np.sind(gamma),
        LD=trim.aero["L"] / drag,
        CL=trim.aero["CL"],
        alpha=trim.op_point.alpha_deg,
        sideslip=trim.op_point.beta_deg,
        **trim.deflections_deg,
        confidence=trim.aero["analysis_confidence"],
    )


def glide(design, speeds, controls=("Elevator",), bank_angle=0.0, mass_props=None, one_by_one=False, guess=None) -> dict:
    """
    Trims `design` (a `feather.design.Design`) in unpowered glides at the airspeeds `speeds` [m/s],
    banked by `bank_angle` [deg] (scalars or arrays), trimmed by `controls`, with the CG and the
    mass of `mass_props` (default: the design's; may be an array of them).

    A glide has no thrust, so the flight path angle gamma is an unknown too. All glides are first
    solved at once, by fixed-point iteration on gamma = -asin(D / W) with `asb.Trim`'s own solver
    (the drag hardly depends on gamma, so it converges in 3 or 4 steps, to 0.001 deg). If that
    fails, or with `one_by_one`, each glide is solved alone as a small `asb.Opti` problem with the
    thrust constrained to zero, as in `feather.design`: slower (about 2 s each), but robust where
    `asb.Trim`'s Levenberg-Marquardt steps stall, as in banked glides near a jump in the
    ruddervators' effectiveness. Those start in turn from the last that trimmed (the first from
    `guess`, a dict of gamma, alpha, sideslip and each control's deflection [deg], if given), so give
    the conditions in an order in which each is near the one before, as bank angles in order.

    Returns a dict of arrays: speed [m/s], gamma [deg], sink_rate [m/s], LD, CL, alpha [deg],
    sideslip [deg], the deflection of each control [deg], and confidence (NeuralFoil's).
    Glides that cannot be trimmed (below stall, or beyond the controls' throw) are NaN; if none
    can, this raises RuntimeError.
    """
    mass_props = design.mass_props_TOGW if mass_props is None else mass_props
    n = max(np.length(speeds), np.length(bank_angle), len(mass_props))
    if not one_by_one or n == 1:
        try:
            return _iterate_glides(design, speeds, controls, bank_angle, mass_props)
        except RuntimeError:
            pass

    def item(x, i):
        return x[i] if np.length(x) > 1 else x

    def mass_item(i):
        if len(mass_props) == 1:
            return mass_props
        return mass_props[i]

    results = []
    for i in range(n):
        try:
            result = _solve_glides(design, item(speeds, i), controls, item(bank_angle, i), mass_item(i), guess)
        except RuntimeError:
            result = None
        results.append(result)
        guess = result or guess
    found = [r for r in results if r is not None]
    if not found:
        raise RuntimeError("Found no trimmed glide at any of the given conditions")
    return {
        k: np.array([np.nan if r is None else float(r[k]) for r in results]) for k in found[0]
    }


def trimmed_sweep(params, alphas=np.arange(-2.0, 20.01, 0.25), n_crit: float = 9.0) -> dict:
    """
    The trimmed airplane in straight glides over the angles of attack `alphas` [deg], on its undeformed
    wing, at NeuralFoil's `n_crit`: at each, the elevator is found for zero pitching moment about the CG (by the secant method:
    the moment is nearly linear in the deflection), then the speed at which that lift carries the
    weight. The Reynolds number depends on that speed, so this is done twice. Shows where the trimmed
    lift curve flattens or dips, as where a laminar bubble moves, which few glides would miss.

    Returns a dict of arrays: alpha [deg], CL, CD, speed [m/s], sink_rate [m/s], elevator [deg],
    confidence (NeuralFoil's); NaN where the trim fails.
    """
    design = _design(params)
    mass_props = design.mass_props_TOGW
    weight = mass_props.mass * hw.g
    airplane = design.airplane
    s_ref = airplane.s_ref
    rho = asb.Atmosphere().density()
    alphas = np.array(alphas, dtype=float)
    speeds = np.full_like(alphas, 3.0)

    def moment_and_aero(deflections):
        trimmed = airplane.with_control_deflections(deflections_deg={"Elevator": deflections})
        trimmed.xyz_ref = list(mass_props.xyz_cg)
        aero = analysis(design.params, n_crit=n_crit)(
            airplane=trimmed, op_point=asb.OperatingPoint(velocity=speeds, alpha_deg=alphas)
        ).run()
        return aero["Cm"], aero

    for _ in range(2):
        d0, d1 = np.zeros_like(alphas), np.full_like(alphas, 5.0)
        m0, _ = moment_and_aero(d0)
        m1, aero = moment_and_aero(d1)
        for _ in range(2):  # Secant steps
            d0, m0, d1 = d1, m1, d1 - m1 * (d1 - d0) / (m1 - m0)
            m1, aero = moment_and_aero(d1)
        CL, CD = aero["CL"], aero["CD"]
        gamma = np.arctan2(CD, CL)
        speeds = np.sqrt(2 * weight * np.cos(gamma) / (rho * s_ref * np.maximum(CL, 1e-3)))
    flying = CL > 1e-3
    nan = np.full_like(alphas, np.nan)
    return dict(
        alpha=alphas,
        CL=np.where(flying, CL, nan),
        CD=np.where(flying, CD, nan),
        speed=np.where(flying, speeds, nan),
        sink_rate=np.where(flying, speeds * np.sin(gamma), nan),
        elevator=np.where(flying, d1, nan),
        confidence=np.where(flying, aero["analysis_confidence"], nan),
    )


def stall(params, alphas=np.arange(0.0, 20.01, 0.25), n_crit: float = 9.0) -> dict:
    """
    The stall of the trimmed airplane in a straight glide (`trimmed_sweep`): the maximum of the trimmed
    lift coefficient over the angle of attack before the lift first falls 5% below its running maximum,
    and the airspeed there [m/s]. At these Reynolds numbers the trimmed lift can flatten, or dip by a
    few percent, where the laminar bubble moves (on Feather's EPS option, near 1 degree); a pilot flies
    through such a dip. Beyond the stall NeuralFoil's lift can rise again in deep stall; that branch is
    ignored, since a pilot cannot fly there.

    Returns a dict: speed [m/s], CL, alpha [deg], elevator [deg].
    """
    return _stall_of(trimmed_sweep(params, alphas, n_crit))


def _stall_of(sweep: dict) -> dict:
    """`stall`'s rule on a `trimmed_sweep`."""
    CL = sweep["CL"]
    running_max = np.fmax.accumulate(np.where(np.isnan(CL), -np.inf, CL))
    past = np.flatnonzero(CL < 0.95 * running_max)
    i = int(np.nanargmax(CL[: past[0] if len(past) else len(CL)]))
    return dict(speed=float(sweep["speed"][i]), CL=float(CL[i]), alpha=float(sweep["alpha"][i]), elevator=float(sweep["elevator"][i]))


def optimum(params, kind="min_sink", alpha_max=None, start: dict = None, n_crit: float = 9.0) -> dict:
    """
    The straight, trimmed glide of minimum sink rate (`kind="min_sink"`) or of best glide ratio
    (`kind="best_glide"`), solved as a small `asb.Opti` problem, as `feather.design` does: the
    speed and the flight path angle are unknowns, and the thrust is zero.

    `alpha_max` [deg] keeps the solution below stall (default: the stall angle from `stall`). `n_crit` is NeuralFoil's:
    9 for ordinary air, 11 for very smooth air and a clean wing.
    `start` (a dict of speed [m/s], alpha, gamma and, if known, elevator [deg]) is where the solution starts: by
    default the best glide of that kind in a `trimmed_sweep` below the stall. Where the laminar bubble makes
    the trimmed lift jump, the polar can have a second, poorer minimum at higher speed, at which a
    fixed start stopped (an EPS core: 0.249 m/s at 3.70 m/s against 0.183 at 2.96). The solver can still leave a
    good start for such a dip, so its barrier starts low; and `speed_polar`, which has the glides to tell, starts
    again from the best of them if one is better. (With IPOPT's own barrier, wing A in very smooth air went from a start
    of 0.184 m/s at 2.17 m/s to 0.190 at 2.52, against the 0.185 at 2.21 that this finds.)

    Returns a dict: speed [m/s], sink_rate [m/s], LD, CL, alpha [deg], elevator [deg], gamma [deg],
    reynolds (of the wing's mean aerodynamic chord), and trim (the solved `asb.Trim`).
    """
    design = _design(params)
    if alpha_max is None or start is None:
        sweep = trimmed_sweep(design, n_crit=n_crit)
        if alpha_max is None:
            alpha_max = _stall_of(sweep)["alpha"]
        if start is None:
            below = np.isfinite(sweep["sink_rate"]) & (sweep["alpha"] <= alpha_max)
            merit = sweep["sink_rate"] if kind == "min_sink" else sweep["CD"] / sweep["CL"]
            i = int(np.flatnonzero(below)[np.argmin(merit[below])])
            start = dict(
                speed=float(sweep["speed"][i]),
                alpha=float(sweep["alpha"][i]),
                gamma=-float(np.degrees(np.arctan2(sweep["CD"][i], sweep["CL"][i]))),
                elevator=float(sweep["elevator"][i]),
            )
    opti = asb.Opti()
    speed = opti.variable(init_guess=start["speed"], lower_bound=0.5, upper_bound=30)
    gamma = opti.variable(init_guess=start["gamma"], lower_bound=-45, upper_bound=0)
    trim = _flexible_trim(
        opti, design, speed, design.mass_props_TOGW, ["Elevator"], 0.0, gamma, init_alpha=start["alpha"], n_crit=n_crit
    )
    opti.set_initial(trim.op_point.alpha_deg, start["alpha"])
    opti.set_initial(trim.deflections_deg["Elevator"], start.get("elevator", 0.0))
    drag_area = dsn_module.parasite_drag_area(design.params, speed)
    opti.subject_to(
        [
            trim.thrust == -trim.op_point.dynamic_pressure() * drag_area - trim.induced_correction,
            trim.op_point.alpha_deg <= alpha_max,
        ]
    )
    if kind == "min_sink":
        opti.minimize(-speed * np.sind(gamma))
    elif kind == "best_glide":
        opti.maximize(gamma)
    else:
        raise ValueError(f"Unknown kind {kind!r}")
    correction = trim.induced_correction
    sol = opti.solve(verbose=False, max_iter=500, options={"ipopt.mu_strategy": "monotone", "ipopt.mu_init": 1e-4})
    correction = float(sol(correction))
    trim = sol(trim)
    drag_area = float(sol(drag_area)) if np.is_symbolic(drag_area) else drag_area
    speed, gamma = float(sol(speed)), float(sol(gamma))
    return dict(
        speed=speed,
        sink_rate=-speed * np.sind(gamma),
        LD=float(trim.aero["L"] / (trim.aero["D"] + trim.op_point.dynamic_pressure() * drag_area + correction)),
        CL=float(trim.aero["CL"]),
        alpha=float(trim.op_point.alpha_deg),
        elevator=float(trim.deflections_deg["Elevator"]),
        gamma=gamma,
        reynolds=float(trim.op_point.reynolds(design.wing.mean_aerodynamic_chord())),
        alpha_max=float(alpha_max),
        trim=trim,
    )


POLAR_REACH = 3.0  # The fastest glide of `speed_polar`, in minimum-sink speeds (judged)


def speed_polar(params, speeds=None, n_crit: float = 9.0) -> dict:
    """
    Trimmed straight glides over airspeed: the speed polar, at NeuralFoil's `n_crit` (`optimum`).

    `speeds` [m/s] default to 30 speeds from 2% above stall to 3 times the minimum-sink speed. Each glide starts from the
    last that trimmed on its side of minimum sink, outward from there: started from the slowest, one trim beyond the
    stall (alpha 22 deg) was the next one's guess, and 13 of 30 glides of a design were lost. A trim beyond the stall is NaN.
    Where a glide beats `optimum`'s min_sink or best_glide, which then stopped in a local dip, that is solved again from
    the glide.

    Returns a dict of arrays over speed: speed [m/s], sink_rate [m/s], LD, CL, alpha [deg],
    elevator [deg] (positive trailing edge down), gamma [deg], confidence (NeuralFoil's, of the
    worst airfoil); and of points: stall, min_sink and best_glide (dicts from `stall` and
    `optimum`, without the trim objects).
    """
    design = _design(params)
    stall_point = stall(design, n_crit=n_crit)
    points = {
        kind: optimum(design, kind, alpha_max=stall_point["alpha"], n_crit=n_crit)
        for kind in ("min_sink", "best_glide")
    }
    for point in points.values():
        point.pop("trim")
    if speeds is None:
        speeds = np.geomspace(1.02 * stall_point["speed"], POLAR_REACH * points["min_sink"]["speed"], 30)
    speeds = np.array(speeds, dtype=float)
    found = {}
    middle = int(np.searchsorted(speeds, points["min_sink"]["speed"]))
    for side in (range(middle, len(speeds)), range(middle - 1, -1, -1)):
        guess = {**points["min_sink"], "Elevator": points["min_sink"]["elevator"]}
        for i in side:
            try:
                result = _solve_glides(design, speeds[i], ("Elevator",), 0.0, design.mass_props_TOGW, guess, n_crit=n_crit)
            except RuntimeError:
                continue
            if result["alpha"] <= stall_point["alpha"] + 1.0:  # The stall is the undeformed wing's
                found[i] = guess = {k: float(v) for k, v in result.items()}
    for kind, merit in (("min_sink", lambda q: -q["sink_rate"]), ("best_glide", lambda q: q["LD"])):
        best = max((q for q in found.values() if q["alpha"] <= stall_point["alpha"]), key=merit, default=None)
        if best is not None and merit(best) > merit(points[kind]):
            start = {**best, "elevator": best["Elevator"]}
            again = optimum(design, kind, alpha_max=stall_point["alpha"], start=start, n_crit=n_crit)
            again.pop("trim")
            points[kind] = max(points[kind], again, key=merit)
    glides = {k: np.array([found[i][k] if i in found else np.nan for i in range(len(speeds))])
              for k in ("sink_rate", "LD", "CL", "alpha", "Elevator", "gamma", "confidence")}
    return dict(
        n_crit=n_crit,
        speed=speeds,
        sink_rate=glides["sink_rate"],
        LD=glides["LD"],
        CL=glides["CL"],
        alpha=glides["alpha"],
        elevator=glides["Elevator"],
        gamma=glides["gamma"],
        confidence=glides["confidence"],
        stall=stall_point,
        **points,
    )


def allen_thermal(z=MIDDAY["z"], zi=MIDDAY["zi"], w_star=MIDDAY["w_star"]) -> dict:
    """
    The size and strength of an updraft in Allen's model, at height z [m] above ground in a
    convective boundary layer of depth zi [m] with the convective velocity scale w_star [m/s].

    Source: M. J. Allen, "Updraft Model for Development of Autonomous Soaring Uninhabited Air
    Vehicles", AIAA 2006-1510 (NTRS 20060004052), eqs. 11-15: the mean updraft, the outer radius r2
    (at least 10 m), the core radius r1 and the peak updraft. The shape constants k1-k4 are those of
    his MATLAB code (appendix B); his Table 3 prints another column as k4.

    Returns a dict: r1, r2 [m], w_mean, w_peak [m/s], and the shape constants k (of the profile).
    """
    zzi = z / zi
    w_mean = w_star * zzi ** (1 / 3) * (1 - 1.1 * zzi)
    r2 = max(0.102 * zzi ** (1 / 3) * (1 - 0.25 * zzi) * zi, 10.0)
    r1_over_r2 = 0.0011 * r2 + 0.14 if r2 < 600 else 0.8
    r1 = r1_over_r2 * r2
    w_peak = 3 * w_mean * (r2**3 - r2**2 * r1) / (r2**3 - r1**3)
    ### Allen's table of the profile's shape constants k1..k4, by r1/r2; the nearest row is used.
    r1_over_r2_table = np.array([0.14, 0.25, 0.36, 0.47, 0.58, 0.69, 0.80])
    k_table = np.array(
        [
            [1.5352, 2.5826, -0.0113, -0.1950],
            [1.5265, 3.6054, -0.0176, -0.1265],
            [1.4866, 4.8356, -0.0320, -0.0818],
            [1.2042, 7.7904, 0.0848, -0.0445],
            [0.8816, 13.9720, 0.3404, -0.0216],
            [0.7067, 23.9940, 0.5689, -0.0099],
            [0.6189, 42.7965, 0.7157, -0.0033],
        ]
    )
    k = k_table[int(np.argmin(np.abs(r1_over_r2_table - r1_over_r2)))]
    return dict(r1=r1, r2=r2, w_mean=w_mean, w_peak=w_peak, k=k, z=z, zi=zi, w_star=w_star)


def allen_updraft(r, thermal: dict = None):
    """
    The updraft [m/s] at the distance r [m] from the center of an Allen thermal (see
    `allen_thermal`; default: `MIDDAY`): w = w_peak * (1 / (1 + |k1 r/r2 + k3|^k2) + k4 r/r2),
    and no less than zero.

    Allen's model also has a downdraft ring at the edge, but only above z = 0.5 zi, and a sink of the
    surrounding air, which depends on how far apart the thermals are; neither is modeled here, so
    this raises ValueError above 0.5 zi.
    """
    thermal = allen_thermal(**MIDDAY) if thermal is None else thermal
    if thermal["z"] > 0.5 * thermal["zi"]:
        raise ValueError("Allen's downdraft ring, above z = 0.5 zi, is not modeled")
    k1, k2, k3, k4 = thermal["k"]
    rr = np.abs(r) / thermal["r2"]
    shape = 1 / (1 + np.abs(k1 * rr + k3) ** k2) + k4 * rr
    return thermal["w_peak"] * np.maximum(shape, 0)


def circling_polar(params, bank_angles=None, thermal: dict = None, min_sink: dict = None, turn: dict = None) -> dict:
    """
    Steady banked glides, trimmed by elevator and rudder (the V-tail's ruddervators; Feather has no
    ailerons), at the bank angles `bank_angles` [deg] (default 5 to 50 deg), each at its own speed of
    least sink, below the stall angle of `min_sink` (from `optimum`), bank by bank from the one before: up from
    `min_sink`; and, given `turn`, a trimmed turn (bank_angle, and `_solve_glides`' keys: the optimizer's own), outward
    from that too, keeping the lesser sink at each bank. (Marched up only, wing A's turns stuck at 15 and 20 deg on a
    trim that sank 0.273 m/s at 20 deg, more than at 25.)
    (At the minimum-sink lift coefficient throughout, the 2026 design's turns trimmed to 15 deg of bank,
    and 10% faster to 27.5: the steeper the bank, the faster the turn must fly to stay trimmed.)

    The turn radius is R = V^2 cos(gamma) / (g tan(bank)), and the climb rate in a thermal (see
    `allen_updraft`; default `MIDDAY`) circled about its center is the updraft at R minus the
    sink rate; `in_thermal` gives it for another thermal from the same glides.

    Returns a dict of arrays over bank angle: bank_angle [deg], speed [m/s], sink_rate [m/s],
    radius [m], updraft [m/s], climb_rate [m/s], LD, elevator, rudder, sideslip [deg]; and
    best (the dict of these at the bank angle of the best climb, refined by a parabola through the
    three best points) and thermal.
    """
    design = _design(params)
    if bank_angles is None:
        bank_angles = np.arange(5.0, 50.01, 5.0)
    bank_angles = np.array(bank_angles, dtype=float)
    if min_sink is None:
        min_sink = optimum(design, "min_sink")
    alpha_max = min_sink["alpha_max"] if "alpha_max" in min_sink else stall(design)["alpha"]
    results = [None] * len(bank_angles)

    def march(order, guess):
        for i in order:
            try:
                result = _solve_glides(
                    design, guess["speed"], ("Elevator", "Rudder"), bank_angles[i], design.mass_props_TOGW, guess, alpha_max=alpha_max
                )
            except RuntimeError:
                continue
            if float(result["sink_rate"]) < min_sink["sink_rate"]:  # No turn sinks less than the best straight glide: no solution
                continue
            guess = {k: float(v) for k, v in result.items()}
            if results[i] is None or guess["sink_rate"] < float(results[i]["sink_rate"]):
                results[i] = result

    march(range(len(bank_angles)),
          dict(speed=min_sink["speed"], gamma=min_sink["gamma"], alpha=min_sink["alpha"], Elevator=min_sink["elevator"]))
    if turn is not None:
        order = np.argsort(bank_angles)
        march([i for i in order if bank_angles[i] >= turn["bank_angle"]], turn)
        march([i for i in order[::-1] if bank_angles[i] <= turn["bank_angle"]], turn)
    found = [r for r in results if r is not None]
    if not found:
        raise RuntimeError("Found no trimmed turn at any of the given bank angles")
    glides = {k: np.array([np.nan if r is None else float(r[k]) for r in results]) for k in found[0]}
    speeds = glides["speed"]
    circle = dict(
        bank_angle=bank_angles,
        speed=speeds,
        sink_rate=glides["sink_rate"],
        radius=speeds**2 * np.cosd(glides["gamma"]) / (hw.g * np.tand(bank_angles)),
        LD=glides["LD"],
        elevator=glides["Elevator"],
        rudder=glides["Rudder"],
        sideslip=glides["sideslip"],
    )
    return in_thermal(circle, allen_thermal(**MIDDAY) if thermal is None else thermal)


def in_thermal(circle: dict, thermal: dict) -> dict:
    """The circling polar `circle` (from `circling_polar`) in the thermal `thermal` (from `allen_thermal`)."""
    keys = ("bank_angle", "speed", "sink_rate", "radius", "LD", "elevator", "rudder", "sideslip")
    result = {k: circle[k] for k in keys}
    result["updraft"] = allen_updraft(result["radius"], thermal)
    result["climb_rate"] = result["updraft"] - result["sink_rate"]
    banks = result["bank_angle"]
    ok = np.isfinite(result["climb_rate"])  # Banked glides that could not be trimmed are NaN
    banks, climbs = banks[ok], result["climb_rate"][ok]
    if len(banks) < 3:  # Too few trimmed to refine: the best of them, if any
        best = {k: float(v[ok][np.argmax(climbs)]) if len(banks) else np.nan for k, v in result.items()}
        return dict(**result, best=best, thermal=thermal)
    i = int(np.clip(np.argmax(climbs), 1, len(banks) - 2))
    a, b, _ = np.polyfit(banks[i - 1 : i + 2], climbs[i - 1 : i + 2], 2)
    best_bank = float(np.clip(-b / (2 * a), banks[i - 1], banks[i + 1])) if a < 0 else float(banks[i])
    best = {k: float(np.interp(best_bank, banks, v[ok])) for k, v in result.items()}
    return dict(**result, best=best, thermal=thermal)


##### Figures

GRAY = "0.6"
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def design_colors(labels) -> dict:
    """The colour of each design, the same in every figure: the first (the 2023 design, as context) is
    gray; the others take saturated colours in order."""
    return {
        label: GRAY if i == 0 else PALETTE[(i - 1) % len(PALETTE)]
        for i, label in enumerate(labels)
    }


def plot_speed_polar(designs: dict, path, polars: dict = None) -> dict:
    """
    Speed polars of `designs` ({label: params}), in three panels over airspeed: sink rate, glide
    ratio and elevator trim, with the stall, minimum sink and best glide marked and labeled
    directly. Saves to `path`. Returns the polars ({label: `speed_polar` result}).
    """
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    polars = polars or {label: speed_polar(params) for label, params in designs.items()}
    colors = design_colors(polars)
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    for j, (label, polar) in enumerate(polars.items()):
        c = colors[label]
        lw = 1.5 if c == GRAY else 2.2
        dy = 26 * j  # Labels of later designs stack above those of earlier ones
        for ax, key in zip(axes, ["sink_rate", "LD", "elevator"]):
            ax.plot(polar["speed"], polar[key], color=c, lw=lw)
        ms, bg = polar["min_sink"], polar["best_glide"]
        axes[0].plot(ms["speed"], ms["sink_rate"], "o", color=c)
        axes[0].annotate(
            f"min sink {ms['sink_rate']:.3f} m/s\nat {ms['speed']:.2f} m/s",
            (ms["speed"], ms["sink_rate"]), xytext=(6, 8 + dy), textcoords="offset points",
            ha="left", va="bottom", color=c, fontsize=9,
        )
        axes[2].plot([ms["speed"], bg["speed"]], [ms["elevator"], bg["elevator"]], "o", color=c)
        axes[1].plot(bg["speed"], bg["LD"], "o", color=c)
        axes[1].annotate(
            f"best glide {bg['LD']:.1f}\nat {bg['speed']:.2f} m/s",
            (bg["speed"], bg["LD"]), xytext=(6, 4 + dy), textcoords="offset points",
            ha="left", va="bottom", color=c, fontsize=9,
        )
        axes[1].annotate(
            label, (polar["speed"][-1], polar["LD"][-1]), xytext=(-4, 8 + 14 * j),
            textcoords="offset points", ha="right", va="bottom", color=c, fontsize=10,
        )
        axes[2].annotate(
            "stall", (polar["speed"][0], polar["elevator"][0]), xytext=(4, 0),
            textcoords="offset points", ha="left", va="center", color=c, fontsize=9,
        )
    axes[0].set_ylabel("Sink rate [m/s]")
    axes[1].set_ylabel("Glide ratio L/D [-]")
    axes[2].set_ylabel("Elevator trim [deg]\n(+: trailing edge down)")
    sink_max = max(polar["min_sink"]["sink_rate"] for polar in polars.values())
    axes[0].set_ylim(0, 4 * sink_max)  # The fast end is clipped, to show the region of min sink
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.margins(x=0.12)
    plt.sca(axes[2])
    p.show_plot(
        "Trimmed straight glides, sea level", "Airspeed [m/s]", None,
        savefig=str(path), show=False, label_current_axes_only=True,
    )
    plt.close(fig)
    return polars


def plot_circling(designs: dict, path, circles: dict = None) -> dict:
    """
    Circling polars of `designs` ({label: params}) in the two thermals of `THERMALS`, in three panels
    over turn radius: the sink rate, with the thermals' updrafts for context; and the climb rate in
    each thermal, with the best bank angle marked and labeled. Saves to `path`. Returns the circling
    polars ({label: `circling_polar` result}, in the midday thermal).
    """
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    circles = circles or {label: circling_polar(params) for label, params in designs.items()}
    colors = design_colors(circles)
    thermals = {name: allen_thermal(**t) for name, t in THERMALS.items()}
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
    r_max = 1.1 * max(t["r2"] for t in thermals.values())
    r = np.linspace(0, r_max, 300)
    for (name, thermal), shade in zip(thermals.items(), ["0.55", "0.8"]):
        w = allen_updraft(r, thermal)
        axes[0].plot(r, w, color=shade, lw=3, zorder=0)
        i = int(np.argmin(np.abs(w - 0.5 * thermal["w_peak"])))
        axes[0].annotate(
            f"{name} updraft: $z_i$ = {thermal['zi']:.0f} m, $w^*$ = {thermal['w_star']:g} m/s",
            (r[i], w[i]), xytext=(6, 4), textcoords="offset points", color="0.45", fontsize=8.5,
        )
    labels = list(circles)
    for j, (label, circle) in enumerate(circles.items()):
        c = colors[label]
        lw = 1.5 if c == GRAY else 2.2
        axes[0].plot(circle["radius"], circle["sink_rate"], color=c, lw=lw)
        axes[0].annotate(
            f"{label} sink rate", (circle["radius"][0], circle["sink_rate"][0]), xytext=(-4, -6 - 14 * j),
            textcoords="offset points", ha="right", va="top", color=c, fontsize=9.5,
        )
        for bank in (15, 25, 35) if label == labels[-1] else ():  # Bank angles named once
            if circle["bank_angle"][0] <= bank <= circle["bank_angle"][-1]:
                axes[0].annotate(
                    f"{bank}°", (np.interp(bank, circle["bank_angle"], circle["radius"]),
                                 np.interp(bank, circle["bank_angle"], circle["sink_rate"])),
                    xytext=(-2, 4), textcoords="offset points", ha="right", va="bottom",
                    color=c, fontsize=8,
                )
        for ax, thermal in zip(axes[1:], thermals.values()):
            climb = in_thermal(circle, thermal)
            ax.plot(climb["radius"], climb["climb_rate"], color=c, lw=lw)
            best = climb["best"]
            ax.plot(best["radius"], best["climb_rate"], "o", color=c)
            ax.annotate(
                f"{label}: {best['climb_rate']:+.2f} m/s at {best['bank_angle']:.0f}° bank, R = {best['radius']:.1f} m",
                (best["radius"], best["climb_rate"]), xytext=(10, 2 + 16 * j), textcoords="offset points",
                ha="left", va="bottom", color=c, fontsize=9,
            )
    for ax, name in zip(axes[1:], thermals):
        ax.axhline(0, color="0.8", lw=1, zorder=0)
        ax.set_ylabel(f"Climb rate, {name}\nthermal [m/s]")
    axes[0].set_ylabel("Vertical speed [m/s]\n(sink rate; updraft)")
    axes[0].set_ylim(bottom=0)
    axes[-1].set_xlim(0, r_max)
    plt.sca(axes[-1])
    p.show_plot(
        "Circling at the lift coefficient of minimum sink, 30 m up", "Turn radius [m]", None,
        savefig=str(path), show=False, label_current_axes_only=True,
    )
    plt.close(fig)
    return circles


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    a = np.asarray(x, dtype=float)
    return float(a) if a.ndim == 0 else a.tolist()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    paths = [DESIGN_2023] + [Path(a) for a in argv]
    designs = {
        ("2023" if path == DESIGN_2023 else path.stem): dsn_module.load_params(path)
        for path in paths
    }
    BUILD.mkdir(parents=True, exist_ok=True)
    polars = plot_speed_polar(designs, BUILD / "speed_polar.png")
    circles = plot_circling(designs, BUILD / "circling.png")
    summary = {
        label: dict(
            stall=polars[label]["stall"],
            min_sink=polars[label]["min_sink"],
            best_glide=polars[label]["best_glide"],
            circling_best=circles[label]["best"],
        )
        for label in designs
    }
    (BUILD / "summary.json").write_text(json.dumps(_jsonable(summary), indent=4) + "\n")
    print(json.dumps(_jsonable(summary), indent=4))


if __name__ == "__main__":
    main()
