"""
The design problem of Feather: minimum still-air sink rate, for an airplane that still flies well.

`optimize()` finds the design; `analyze()` finds the performance of a given design. Both solve the
same equations: the airplane glides, trimmed by its ruddervators, at its minimum-sink speed, at
off-design speeds, and in a banked turn.

The design must, besides (see `Settings` for the numbers):
- glide with L/D >= 6 from just below its minimum-sink speed to twice that speed, trimmed by the
  ruddervators alone, within a part of their throw that leaves the rest for maneuvering;
- turn at a thermalling bank angle with the ruddervators alone (it has no ailerons);
- be stable: a static margin, more up-elevator the slower it flies, a damped Dutch roll, and a
  spiral mode that diverges slowly if at all;
- be castable: the spar fits inside the foam, and the tip is not too thin;
- stay where NeuralFoil is trustworthy.

A small penalty on ballast and on thin wing tips expresses a minor preference for ease of build.
"""

import copy
import functools
import json
from dataclasses import dataclass
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np

from feather import geometry as geo
from feather import hardware as hw
from feather import mass as mass_model


def kulfan_parameters(airfoil_name: str) -> dict:
    """The Kulfan parameters of a known airfoil, keyed as in `feather.geometry`."""
    airfoil = asb.KulfanAirfoil(airfoil_name)
    return dict(
        wing_airfoil_upper_weights=[float(w) for w in airfoil.upper_weights],
        wing_airfoil_lower_weights=[float(w) for w in airfoil.lower_weights],
        wing_airfoil_leading_edge_weight=float(airfoil.leading_edge_weight),
        wing_airfoil_TE_thickness=float(airfoil.TE_thickness),
    )


### The 2023 design: the solution of the 2023 optimization, exported to XFLR5 then, and moved
# to this datum (the root leading edge of the wing).
DESIGN_2023 = dict(
    span=1.0,
    wing_root_chord=0.19622,
    wing_taper=0.4,
    wing_rounding=0.47,
    wing_dihedral=11.0,
    **kulfan_parameters("ag13"),
    vtail_scale=1.0,
    vtail_aspect_ratio=geo.vtail_aspect_ratio_2023,
    vtail_areal_density=hw.vtail_areal_density_2023,
    vtail_dihedral=37.0,
    vtail_incidence=-4.667,
    x_nose=-0.1496,
    x_tail=0.6765,
    foam_density=hw.foam_density,
    ballast_mass=0.0,
    ballast_x=0.0,
    folding_propeller=False,
    wing_construction="cast_foam",
    spar_diameter=3e-3,  # The 2023 design's 3 x 2 mm tube
)


@dataclass
class Design:
    params: dict
    airplane: asb.Airplane
    mass_props: dict  # Of each part
    mass_props_TOGW: asb.MassProperties  # Of the whole airplane

    @property
    def wing(self) -> asb.Wing:
        return self.airplane.wings[0]

    @property
    def vtail(self) -> asb.Wing:
        return self.airplane.wings[1]


def make_design(params: dict) -> Design:
    airplane = geo.make_airplane(params)
    mass_props = mass_model.make_mass_props(params, airplane)
    return Design(
        params=params,
        airplane=airplane,
        mass_props=mass_props,
        mass_props_TOGW=mass_model.total(mass_props),
    )


def save_params(params: dict, path: Path) -> None:
    def to_json(v):
        if isinstance(v, (bool, str)):
            return v
        v = np.array(v, dtype=float)
        return float(v) if v.ndim == 0 else v.tolist()

    Path(path).write_text(
        json.dumps({k: to_json(v) for k, v in params.items()}, indent=4) + "\n"
    )


def parasite_drag_area(params: dict):
    """
    The drag area [m^2] that AeroBuildup leaves out: the propeller, stopped or folded, and the motor and
    brick standing in the flow (see `feather.hardware`).
    """
    if params["folding_propeller"]:
        return hw.folding_propeller_drag_area + hw.pod_excrescence_drag_area
    return hw.propeller_drag_area + hw.pod_excrescence_drag_area


def load_params(path: Path) -> dict:
    return json.loads(Path(path).read_text())


@dataclass
class Settings:
    variant: str = "new_wing"  # "new_wing": keep the 2023 V-tail panels; "clean_sheet": size and stretch them too
    free_airfoil: bool = True
    free_planform: bool = True
    # The span: fixed at `span`, or free between these bounds. In this model a larger airplane always sinks
    # slower (the fixed parts weigh less per unit of wing area, and the Reynolds number rises), so a free
    # span runs to its upper bound: the span is a choice of size (see optimize.py's span trade).
    span: float = 1.0
    free_span: bool = False
    span_bounds: tuple = (0.5, 3.0)
    foam_density: float = hw.foam_density
    model_size: str = "medium"  # Of NeuralFoil; AeroSandbox recommends "medium" below Re = 200k

    ### What makes it an airplane
    LD_min: float = 6.0  # At every speed in the envelope and in the turn
    speed_ratios: tuple = (0.9, 1.4, 2.0)  # Off-design speeds, over the minimum-sink speed
    trim_deflection_max: float = 10.0  # Of the ruddervators as elevators [deg], of about 20 available
    # A thermalling turn, at the lift coefficient of minimum sink. In a morning thermal 30 m up, the 2023
    # design climbs best at 22 degrees of bank. Beyond about 26 degrees, its ruddervators reach angles at
    # which NeuralFoil separates the flow behind their hinges.
    turn_bank_angle: float = 25.0  # [deg]
    turn_deflection_max: float = 15.0  # Of each ruddervator in the turn: elevator plus rudder [deg]
    turn_sideslip_max: float = 10.0  # [deg]
    # The static margin, -dCm/dCL about the CG at fixed controls, at the design point. At these Reynolds
    # numbers, lift curves have kinks where the local derivative can take almost any value (an optimum
    # had a local margin of +8% where that over +-1 deg was 0), so it is taken over +-stability_alpha_step.
    static_margin_min: float = 0.08
    stability_alpha_step: float = 1.0  # [deg]
    spiral_time_to_double_min: float = 20.0  # [s]; a slow spiral divergence is acceptable
    dutch_roll_damping_min: float = 0.1
    roll_control_min: float = 0.15  # Drela's Vv * B for rudder-only roll control: 0.1 marginal, 0.2 very effective
    # NeuralFoil's analysis confidence: above 0.9 it very likely agrees with XFoil, at 0.8-0.9 "be careful"
    # (AeroSandbox's accuracy page). The minimum-sink point, on which the objective rests, must be above 0.9;
    # the other speeds and the turn above 0.8.
    confidence_min: float = 0.8
    design_confidence_min: float = 0.9


    ### What makes it buildable
    boom_length_max: float = hw.boom_length_max
    # The spar: strong enough for the ultimate load, the root bending moment of the lift (elliptic) at this
    # load factor (1.5 times a limit of about 6: feather/analysis/structures.py has the stall limit at twice
    # the min-sink speed, at least 5.3), and stiff enough that the tip rises at most this fraction of the
    # half-span at 1 g (more costs lift as the dihedral grows; no source sets a number):
    spar_load_factor: float = 9.0
    tip_deflection_max: float = 0.05
    tip_thickness_preferred: float = 3e-3  # Of a foam wing at 90% of the half-span, to cast or cut well [m]
    # A foam wing's airfoil, so that the foam casts or cuts, is stiff enough in torsion, and survives
    # handling (a built-up wing needs only room for the spar, and the edges):
    airfoil_thickness_min: float = 0.05  # Drela's HLG airfoils are 5-7% thick; the 2023 AG13 is 5.8%
    airfoil_relative_thickness_min: float = 0.35  # Over 5-70% of the chord, as a fraction of the maximum
    airfoil_TE_thickness_min: float = 0.006  # At 90% of the chord; AG13 has 0.0077
    airfoil_LE_radius_min: float = 0.004  # AG13 has 0.0045

    ### A minor preference for ease of build: relative increases of the objective (the sink rate)
    ballast_penalty: float = 0.01  # Per gram of ballast
    tip_thickness_penalty: float = 0.01  # Per (mm of thickness below tip_thickness_preferred)^2


def _problem(
    settings: Settings,
    start: dict,
    free: bool,
    guess: dict | None = None,
    init_speed: float = 3.3,
):
    """
    Set up the equations. With `free`, the design is optimized, subject to the requirements; without
    it, the design is `start`, and only the flight conditions are solved for.

    `guess`, the outputs of an earlier solve (of `start`, ideally), sets the initial guesses of the
    flight conditions. Without it, they start untrimmed at `init_speed`, which can end in a poor local
    optimum: at these Reynolds numbers, the lift curves of airfoils have kinks, so the sink rate can have
    more than one minimum over speed.

    Returns (opti, design, outputs), where `outputs` is a dict of the quantities to report.
    """
    opti = asb.Opti()
    p = dict(start)
    p["span"] = settings.span
    p["foam_density"] = settings.foam_density

    def variable(name, lower_bound=None, upper_bound=None, **kwargs):
        p[name] = opti.variable(
            init_guess=np.array(start[name]),
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            **kwargs,
        )

    if free:
        if settings.free_span:
            variable("span", *settings.span_bounds)
        variable("wing_root_chord", 0.05, 0.4)
        variable("wing_dihedral", 0, 30)
        if settings.free_planform:
            variable("wing_taper", 0, 1)
            variable("wing_rounding", 0, 1)
        if settings.free_airfoil:
            variable("wing_airfoil_upper_weights", -0.25, 0.75)
            variable("wing_airfoil_lower_weights", -0.5, 0.5)
            variable("wing_airfoil_leading_edge_weight", -1, 1)
        variable("vtail_dihedral", 15, 60)
        variable("vtail_incidence", -15, 15)
        if settings.variant == "clean_sheet":
            variable("vtail_scale", 0.5, 2)
            variable("vtail_aspect_ratio", geo.vtail_aspect_ratio_2023 / 2, geo.vtail_aspect_ratio_2023 * 2)
        elif settings.variant != "new_wing":
            raise ValueError(f"Unknown variant {settings.variant!r}")
        variable("spar_diameter", 1.5e-3, 6e-3)
        variable("x_nose", upper_bound=0)
        variable("x_tail", lower_bound=0.1)
        variable("ballast_mass", lower_bound=0)
        variable("ballast_x")

    design = make_design(p)
    airplane = design.airplane
    mass_props = design.mass_props_TOGW
    analysis = functools.partial(asb.AeroBuildup, model_size=settings.model_size)

    drag_area = parasite_drag_area(p)

    def lift_to_drag(trim):
        return trim.aero["L"] / (trim.aero["D"] + trim.op_point.dynamic_pressure() * drag_area)

    def glide(velocity, init_gamma, **kwargs):
        gamma = opti.variable(init_guess=init_gamma, lower_bound=-45, upper_bound=0)
        trim = asb.Trim(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=mass_props,
            flight_path_angle=gamma,
            analysis=analysis,
            opti=opti,
            **kwargs,
        )
        # No power: the thrust is the drag that AeroBuildup leaves out, as along the body axis
        opti.subject_to(trim.thrust == -trim.op_point.dynamic_pressure() * drag_area)
        return trim, gamma

    ### The design point: minimum sink, in a straight glide
    speed = opti.variable(init_guess=init_speed, lower_bound=1, upper_bound=20)
    design_point, gamma = glide(speed, -4.0, controls=["Elevator"])
    sink_rate = -speed * np.sind(gamma)

    ### Off-design speeds
    ratios = np.array(settings.speed_ratios)
    envelope, envelope_gammas = glide(
        speed * ratios, -5 * np.ones(len(ratios)), controls=["Elevator"]
    )

    ### A thermalling turn, at the lift coefficient of minimum sink
    load_factor = 1 / np.cosd(settings.turn_bank_angle)
    turn, turn_gamma = glide(
        speed * load_factor**0.5,
        -5.0,
        controls=["Elevator", "Rudder"],
        bank_angle=settings.turn_bank_angle,
    )
    turn_sink_rate = -speed * load_factor**0.5 * np.sind(turn_gamma)

    if guess is not None:
        for expression, key in [
            (speed, "speed"),
            (gamma, "gamma"),
            (design_point.op_point.alpha, "alpha"),
            (design_point.deflections["Elevator"], "elevator"),
            (envelope_gammas, "envelope_gammas"),
            (envelope.op_point.alpha, "envelope_alphas"),
            (envelope.deflections["Elevator"], "envelope_elevators"),
            (turn_gamma, "turn_gamma"),
            (turn.op_point.alpha, "turn_alpha"),
            (turn.op_point.beta, "turn_sideslip"),
            (turn.deflections["Elevator"], "turn_elevator"),
            (turn.deflections["Rudder"], "turn_rudder"),
        ]:
            opti.set_initial(expression, np.array(guess[key]))

    ### Stability, at the design point
    aero = analysis(
        airplane=design_point.airplane, op_point=design_point.op_point
    ).run_with_stability_derivatives()
    mac = design.wing.mean_aerodynamic_chord()
    static_margin_local = (aero["x_np"] - mass_props.x_cg) / mac
    secant = []
    for sign in (-1, 1):
        op_point = copy.copy(design_point.op_point)
        op_point.alpha = design_point.op_point.alpha + sign * settings.stability_alpha_step
        secant.append(analysis(airplane=design_point.airplane, op_point=op_point).run())
    # Moments are about the CG (asb.Trim puts xyz_ref there) and c_ref is the MAC:
    static_margin = -(secant[1]["Cm"] - secant[0]["Cm"]) / (secant[1]["CL"] - secant[0]["CL"])
    modes = asb.get_modes(
        design_point.airplane, design_point.op_point, mass_props, aero, g=hw.g
    )

    ### Tail volumes and Drela's spiral parameter B, for rudder-only roll control
    wing_area = design.wing.area()
    vtail_area = design.vtail.area()
    tail_arm = design.vtail.aerodynamic_center()[0] - mass_props.x_cg
    horizontal_tail_volume = (
        vtail_area * np.cosd(p["vtail_dihedral"]) ** 2 * tail_arm / (wing_area * mac)
    )
    vertical_tail_volume = (
        vtail_area * np.sind(p["vtail_dihedral"]) ** 2 * tail_arm / (wing_area * p["span"])
    )
    spiral_parameter = (
        tail_arm * p["wing_dihedral"] / (p["span"] * design_point.aero["CL"])
    )
    roll_control = vertical_tail_volume * spiral_parameter

    ### Manufacturing
    airfoil = geo.make_wing_airfoil(p)
    root_chord = p["wing_root_chord"]

    def chord(eta):
        return root_chord * geo.wing_chord_fraction(
            eta, p["wing_taper"], p["wing_rounding"]
        )

    spar_end_thickness = (
        airfoil.local_thickness(geo.spar_x_over_c) * chord(geo.spar_span_fraction)
    )
    tip_thickness = airfoil.max_thickness() * chord(0.9)
    boom_length = p["x_tail"] - p["x_nose"]

    ### The spar, as a cantilever from the root: its stress at the ultimate load, and the tip's deflection at
    # 1 g under a uniform load (an elliptic one deflects it a little less)
    half_span = p["span"] / 2
    half_weight = mass_props.mass * hw.g / 2
    spar_I = hw.spar_second_moment(p["spar_diameter"])
    root_moment = settings.spar_load_factor * half_weight * 4 / (3 * np.pi) * half_span
    spar_stress = root_moment * p["spar_diameter"] / 2 / spar_I
    tip_deflection = half_weight * half_span**3 / (8 * hw.spar_youngs_modulus * spar_I)
    foam_wing = p["wing_construction"] in ("cast_foam", "foam_core")  # Cast or cut to the airfoil's shape

    ### Objective: the sink rate, plus the preference for ease of build
    build_penalty = settings.ballast_penalty * p["ballast_mass"] / 1e-3
    if foam_wing:
        build_penalty = build_penalty + settings.tip_thickness_penalty * np.softmax(
            0, (settings.tip_thickness_preferred - tip_thickness) / 1e-3, softness=0.1
        ) ** 2
    opti.minimize(sink_rate * (1 + build_penalty))

    trims = [design_point, envelope, turn]
    if free:
        opti.subject_to(
            [
                boom_length <= settings.boom_length_max,
                # The pod, with the brick on top of the boom, ends ahead of the wing:
                p["x_nose"] + geo.pod_length + geo.pod_clearance <= 0,
                p["ballast_x"] >= p["x_nose"],
                p["ballast_x"] <= p["x_tail"],
                spar_end_thickness >= p["spar_diameter"] + 2 * hw.spar_foam_cover,
                spar_stress <= hw.spar_flexural_strength,
                tip_deflection <= settings.tip_deflection_max * half_span,
                airfoil.local_thickness(0.9) >= settings.airfoil_TE_thickness_min,
                airfoil.LE_radius() >= settings.airfoil_LE_radius_min,
                static_margin >= settings.static_margin_min,
                modes["spiral"]["eigenvalue_real"]
                <= np.log(2) / settings.spiral_time_to_double_min,
                modes["dutch_roll"]["damping_ratio"]
                >= settings.dutch_roll_damping_min,
                roll_control >= settings.roll_control_min,
                np.abs(turn.op_point.beta) <= settings.turn_sideslip_max,
            ]
        )
        if foam_wing:
            opti.subject_to(
                [
                    airfoil.max_thickness() >= settings.airfoil_thickness_min,
                    airfoil.local_thickness(np.linspace(0.05, 0.7, 27))
                    >= settings.airfoil_relative_thickness_min * airfoil.max_thickness(),
                    # No bulges behind the thickest point, which cast foam would not fill:
                    np.diff(airfoil.local_thickness(np.linspace(0.3, 0.95, 27))) <= 0,
                ]
            )
        for trim in trims:
            opti.subject_to(
                [
                    lift_to_drag(trim) >= settings.LD_min,
                    trim.aero["analysis_confidence"] >= settings.confidence_min,
                ]
            )
        opti.subject_to(
            design_point.aero["analysis_confidence"] >= settings.design_confidence_min
        )
        for trim in [design_point, envelope]:
            opti.subject_to(
                np.abs(trim.deflections["Elevator"]) <= settings.trim_deflection_max
            )
        # More up-elevator (negative) the slower it flies: stable, with the stick fixed, between the speeds
        elevators = [envelope.deflections["Elevator"][i] for i in range(len(ratios))]
        elevators.append(design_point.deflections["Elevator"])
        by_speed = [elevators[i] for i in np.argsort(list(ratios) + [1.0])]
        opti.subject_to([faster >= slower for slower, faster in zip(by_speed[:-1], by_speed[1:])])
        for sign in [1, -1]:
            opti.subject_to(
                np.abs(turn.deflections["Elevator"] + sign * turn.deflections["Rudder"])
                <= settings.turn_deflection_max
            )

    outputs = dict(
        mass=mass_props.mass,
        x_cg=mass_props.x_cg,
        sink_rate=sink_rate,
        speed=speed,
        gamma=gamma,
        CL=design_point.aero["CL"],
        LD=lift_to_drag(design_point),
        alpha=design_point.op_point.alpha,
        elevator=design_point.deflections["Elevator"],
        reynolds=design_point.op_point.reynolds(mac),
        envelope_speeds=speed * ratios,
        envelope_LD=lift_to_drag(envelope),
        envelope_sink_rates=-speed * ratios * np.sind(envelope_gammas),
        envelope_gammas=envelope_gammas,
        envelope_alphas=envelope.op_point.alpha,
        envelope_elevators=envelope.deflections["Elevator"],
        envelope_confidence=envelope.aero["analysis_confidence"],
        turn_sink_rate=turn_sink_rate,
        turn_radius=(speed**2 * load_factor) / (hw.g * np.tand(settings.turn_bank_angle)),
        turn_LD=lift_to_drag(turn),
        turn_elevator=turn.deflections["Elevator"],
        turn_rudder=turn.deflections["Rudder"],
        turn_sideslip=turn.op_point.beta,
        turn_gamma=turn_gamma,
        turn_alpha=turn.op_point.alpha,
        static_margin=static_margin,
        static_margin_local=static_margin_local,
        horizontal_tail_volume=horizontal_tail_volume,
        vertical_tail_volume=vertical_tail_volume,
        spiral_parameter=spiral_parameter,
        roll_control=roll_control,
        x_np=mass_props.x_cg + static_margin * mac,
        Cnb=aero["Cnb"],
        Clb=aero["Clb"],
        spiral_eigenvalue=modes["spiral"]["eigenvalue_real"],
        dutch_roll_damping=modes["dutch_roll"]["damping_ratio"],
        dutch_roll_frequency=modes["dutch_roll"]["eigenvalue_imag"] / (2 * np.pi),
        phugoid_damping=modes["phugoid"]["damping_ratio"],
        roll_time_constant=-1 / modes["roll_subsidence"]["eigenvalue_real"],
        confidence=design_point.aero["analysis_confidence"],
        spar_end_thickness=spar_end_thickness,
        spar_stress=spar_stress,
        tip_deflection=tip_deflection,
        tip_thickness=tip_thickness,
        airfoil_max_thickness=airfoil.max_thickness(),
        airfoil_max_camber=airfoil.max_camber(),
        airfoil_LE_radius=airfoil.LE_radius(),
        airfoil_TE_thickness=airfoil.local_thickness(0.9),
        boom_length=boom_length,
        wing_area=wing_area,
        wing_mac=mac,
        wing_aspect_ratio=design.wing.aspect_ratio(),
        build_penalty=build_penalty,
    )
    return opti, design, outputs


def _solve(opti, design, outputs, verbose, raise_on_failure=False, options=None):
    sol = opti.solve(
        verbose=verbose,
        max_iter=1000,
        behavior_on_failure="raise" if raise_on_failure else "return_last",
        options=options,
    )
    params = {k: sol(v) for k, v in design.params.items()}
    performance = {k: sol(v) for k, v in outputs.items()}
    performance["converged"] = float(opti.stats()["success"])
    performance["iterations"] = float(opti.stats()["iter_count"])
    return make_design(params), performance


def optimize(
    settings: Settings = Settings(),
    start: dict = DESIGN_2023,
    guess: dict | None = None,
    verbose: bool = False,
):
    """
    Returns the optimized design and its performance (see `_problem` for the keys).

    Starts from the design `start`. Pass its performance as `guess` (from `analyze` or an earlier
    `optimize`) to start from its trimmed flight conditions; otherwise this analyzes it first.

    Solves twice: with IPOPT's limited-memory (L-BFGS) Hessian, which gets close quickly but stops
    short, then with the exact Hessian from there, which then converges in a few dozen iterations.
    The exact Hessian alone, from the 2023 design, had not converged after 100 minutes.
    """
    if guess is None:
        _, guess = analyze(start, settings)
    design, guess = _solve(
        *_problem(settings, start, free=True, guess=guess),
        verbose,
        options={"ipopt.hessian_approximation": "limited-memory"},
    )
    return _solve(*_problem(settings, design.params, free=True, guess=guess), verbose)


def analyze(
    params: dict,
    settings: Settings = Settings(),
    verbose: bool = False,
    init_speeds: tuple = (2.5, 3.0, 3.5, 4.0),
):
    """
    Returns the design and its performance, as `optimize` does, without changing the design.

    Solves from each of `init_speeds` [m/s] and keeps the lowest minimum sink rate, since the sink rate
    can have more than one minimum over speed.
    """
    settings = copy.copy(settings)
    settings.span = params["span"]
    settings.foam_density = params["foam_density"]
    best = None
    for init_speed in init_speeds:
        opti, design, outputs = _problem(settings, params, free=False, init_speed=init_speed)
        try:
            result = _solve(opti, design, outputs, verbose, raise_on_failure=True)
        except RuntimeError:
            continue
        if best is None or result[1]["sink_rate"] < best[1]["sink_rate"]:
            best = result
    if best is None:
        raise RuntimeError("No flight condition converged for this design.")
    return best
