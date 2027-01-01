"""
What the airplane may do: its critical speeds, the load factors that wing and elevator can make at each, how much height a dive to the fastest of them
takes, and how far the wing's twist is from running away.

`compute` has what takes AeroBuildup a minute: the load factors with the airplane's own pitching, which relieves them, and without.
"""

import numpy as np

from feather import blades
from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import structure, transition
from feather.analysis.structures import BAD_CASE as BAD

FASTEST = 11.0  # [m/s] of the charts: past the dive speed
GUSTS = (1.0, 2.0, 3.0)  # [m/s], up or down; the last is `structures.limit_load_factor`'s
SERVO_TIME = 0.1  # [s] to full throw (judged: a fast one; a slower one pulls less)


def _aero(dsn, elevator):
    """A function of (speed, alphas [deg], pitch rates [rad/s]): lift over weight, and the pitching moment about the CG [N m]; on the undeformed wing."""
    import aerosandbox as asb

    props = dsn.mass_props_TOGW
    airplane = dsn.airplane.with_control_deflections(deflections_deg={"Elevator": elevator})
    airplane.xyz_ref = list(props.xyz_cg)

    def run(speed, alpha, q):
        aero = transition.wing_analysis(dsn.params)(airplane, asb.OperatingPoint(velocity=speed, alpha_deg=alpha, q=q)).run()
        return np.array(aero["L"]) / (float(props.mass) * hw.g), np.array(aero["m_b"])

    return run


def _falling(x, y):
    """Where y first goes through zero downward over x, straight between its points; None if nowhere."""
    for k in range(len(x) - 1):
        if y[k] > 0 >= y[k + 1]:
            return float(x[k] + (x[k + 1] - x[k]) * y[k] / (y[k] - y[k + 1]))
    return None


def steady_pull(dsn, speed, elevator) -> float | None:
    """The load factor of the steady loop that `elevator` [deg] holds at `speed`: where the moment about the CG is zero with the pitch rate g (n - 1) / V that the
    load factor itself turns the airplane by. The tail then meets the air from below (pulling) at q l / V more, against the elevator."""
    alpha, run = np.arange(-5.0, 18.0, 0.5), _aero(dsn, elevator)
    n = run(speed, alpha, 0 * alpha)[0]
    for _ in range(6):
        n, moment = run(speed, alpha, hw.g * (n - 1) / speed)
    at = _falling(alpha, moment)
    return None if at is None else float(np.interp(at, alpha, n))


def sudden_pull(dsn, speed, apparent_mass) -> dict:
    """Full up elevator within `SERVO_TIME` from a steady 1 g at `speed`, which is kept: the load factor over time 't' [s], 'n', by the two equations of pitch and heave,
    with the air's `apparent_mass` [kg] in heave. AeroBuildup's forces, between tables of angle of attack, pitch rate and elevator."""
    from scipy.integrate import solve_ivp
    from scipy.interpolate import RegularGridInterpolator

    alpha, rate, up = np.arange(-8.0, 20.0, 1.0), np.linspace(-4, 16, 6), np.array([-hw.ruddervator_travel, -12.0, 0.0, 12.0])
    A, Q = (v.ravel() for v in np.meshgrid(alpha, rate, indexing="ij"))
    tables = [_aero(dsn, e)(speed, A, Q) for e in up]
    lift, moment = (RegularGridInterpolator((up, alpha, rate), np.array([t[k].reshape(len(alpha), len(rate)) for t in tables])) for k in (0, 1))
    trim, a = 0.0, np.arange(-3, 8, 0.25)
    for _ in range(8):  # The elevator and angle of attack of 1 g, of the undeformed wing
        start_alpha = np.interp(1.0, lift(np.c_[0 * a + trim, a, 0 * a]), a)
        trim = float(np.interp(0, moment(np.c_[up, 0 * up + start_alpha, 0 * up])[::-1], up[::-1]))
    props = dsn.mass_props_TOGW
    slow, inertia = float(props.mass) / (float(props.mass) + apparent_mass), float(props.Iyy)
    stick = lambda t: max(trim - (hw.ruddervator_travel + trim) * t / SERVO_TIME, -hw.ruddervator_travel)  # noqa: E731

    def motion(t, x):
        at = (stick(t), np.degrees(x[0]), x[1])
        return [slow * (x[1] - hw.g * (float(lift(at)) - 1) / speed), float(moment(at)) / inertia]

    t = np.linspace(0, 0.6, 121)
    x = solve_ivp(motion, (0, 0.6), [np.radians(start_alpha), 0.0], t_eval=t, max_step=0.004).y
    n = [float(lift((stick(a), np.degrees(b), c))) for a, b, c in zip(t, *x)]
    return dict(t=t, n=n, trim=trim)


def compute(params: dict, perf: dict) -> dict:
    from feather.analysis import flutter
    from feather.drawings import sequence

    dsn, travel = d.make_design(params), hw.ruddervator_travel
    never = sequence.flight_limits(params, perf)["never"]
    speeds = np.arange(2.0, FASTEST + 0.01, 0.5)
    frame = flutter.Airplane(params)
    heave = sum(np.pi * structure.RHO * s["b"] ** 2 * s["ds"] * s["normal"][2] ** 2 for s in frame.strips)
    least, negative = [], np.arange(-12.0, 2.0, 0.5)
    for V in speeds:  # Down to the negative stall: the first place, going down, where the lift stops falling
        n = _aero(dsn, 0.0)(V, negative, 0 * negative)[0][::-1]
        stop = np.flatnonzero(np.diff(n) > 0)
        least.append(float(n[stop[0]] if len(stop) else n[-1]))
    return dict(
        speed=speeds, pull=[steady_pull(dsn, V, -travel) for V in speeds], push=[steady_pull(dsn, V, travel) for V in speeds], least=least,
        sudden=dict(sudden_pull(dsn, never, heave), speed=never), apparent_mass=heave,
    )


##### From the page's own analyses


def gust_relief(mass: float, apparent_mass: float, area: float, chord: float, lift_slope: float) -> float:
    """The peak of the load that a sharp-edged vertical gust adds, over rho U V a / (2 W/S), which has all its lift at once on an airplane that stays where it is. Here the lift
    builds up as the wing flies into the gust (Kussner) and the airplane rises with it (Wagner, by R. T. Jones's approximations), in heave alone. It is the same at every speed."""
    k = structure.RHO * area * lift_slope * chord / 4  # Over a mass: how much of the gust's speed the airplane takes up per semichord flown
    y, lag, best, ds = 0.0, [0.0, 0.0], 0.0, 0.005
    for s in np.arange(0, 40, ds):
        gust = 1 - 0.5 * np.exp(-0.13 * s) - 0.5 * np.exp(-s)
        rise = k / (mass + apparent_mass) * (gust - 0.5 * y - sum(a * b * z for (a, b), z in zip(((0.165, 0.0455), (0.335, 0.3)), lag)))
        lag = [z + ds * (y - b * z) for (_, b), z in zip(((0.165, 0.0455), (0.335, 0.3)), lag)]
        y, best = y + ds * rise, max(best, rise)
    return best * mass / k


def dive(polar: dict, weight: float, start: float, to: float, angle: float) -> dict | None:
    """Height lost [m] and time [s] from `start` to `to` [m/s] on a path `angle` [deg] down, by the drag of the trimmed glides at each speed (past the last, its drag coefficient);
    None if it stops short of `to`. The push that bends the path down is left out."""
    V, LD, gamma = (np.array([np.nan if v is None else v for v in polar[k]], dtype=float) for k in ("speed", "LD", "gamma"))
    good = np.isfinite(LD)
    over_q = weight * np.sin(np.radians(-gamma[good])) / V[good] ** 2  # Drag over the square of the speed
    v, h, t, dt = start, 0.0, 0.0, 1e-3
    while v < to:
        a = hw.g * (np.sin(np.radians(angle)) - float(np.interp(v, V[good], over_q)) * v**2 / weight)
        if a < 1e-3 or t > 60:
            return None
        h, t, v = h + v * np.sin(np.radians(angle)) * dt, t + dt, v + a * dt
    return dict(height=h, time=t)


def steepest_speed(polar: dict, weight: float) -> float:
    """The speed [m/s] straight down at which the drag of the trimmed glides, at the last one's drag coefficient, is the weight."""
    last = max(k for k, v in enumerate(polar["LD"]) if v is not None)
    return float(polar["speed"][last] * np.sin(np.radians(-polar["gamma"][last])) ** -0.5)


def sheet_below(params: dict, moment_1g) -> float:
    """The load factor, downward, at which the D-box's lower sheet buckles in bending: as `constructions.constraints`' dbox_buckling_1g has the upper one, but flat, as the lower nearly is."""
    from feather import constructions

    section = d.wing_structure_of(params)["section"]
    x, chord = np.linspace(0.02, params["spar_x_over_c"], 40), np.ravel(section["chord"])
    low = np.array([a.lower_coordinates(x)[:, 1].min() for a in geo.wing_airfoil_at(params, geo.wing_stations(params))]) * chord
    stress = np.array(moment_1g) * hw.balsa_youngs_modulus * (np.ravel(section["z_na"]) - low) / np.ravel(section["EI"])  # At 1 g
    holds = constructions._dbox_buckling_stress(section["t_skin"], params["spar_x_over_c"] * chord, 1e3, min(params["riblet_spacing"], params["rib_spacing"]))
    return float(np.min(np.ravel(holds)[:-1] / stress[:-1]))


def share(margins: dict, *names) -> float:
    """The highest demand over capacity along the span of a wing member (`constructions._margin`'s form)."""
    return max((1 - g) / (1 + g) for n in names for g in np.ravel(margins[n]))


def _speeds(perf: dict, page: dict, maneuvering: float) -> list:
    pk, polar = page["package"], page["polar"]
    ae, never, limits = page["structure"]["aeroelastic"], pk["never"], pk["limits"]
    VD, turn = perf["dive_speed"], page["stall"]["turn_stall"]["speed"]
    bank = f"{limits['turn_bank_angle']:.0f}°"
    rows = [  # key, kind, speed, name, short, what it is, where it comes from
        ("stall", "flight", polar["stall"]["speed"], "Stall, straight", "stall", "The slowest trimmed glide, at 1 g", "AeroBuildup with NeuralFoil, trimmed"),
        ("sink", "flight", polar["min_sink"]["speed"], "Least sink", "least sink", "The trimmed glide that sinks slowest", "the same"),
        ("turn_stall", "flight", turn, f"Stall in a {bank} turn", "stall, turning", "One wing’s strip reaches its highest lift", "lifting line on each half of the wing, section lift from NeuralFoil"),
        ("glide", "flight", polar["best_glide"]["speed"], "Best glide", "best glide", "The trimmed glide with the highest L/D", "AeroBuildup with NeuralFoil, trimmed"),
        ("turn", "flight", perf["turn_speed"], f"Design turn, {bank} of bank", "design turn", "The turn the airplane was optimized for, at its own best speed", "the optimizer"),
        ("gentle", "limit", never["gentle"], "Full up elevator, until the wing has flown", "full elevator, at first", "Faster, full up elevator could buckle the D-box’s sheet", "full-elevator load factor, without pitching relief, against the sheet’s buckling"),
        ("climb", "flight", page["power"]["fastest"]["airspeed"], "Climb, full power", "full-power climb", "The fastest climb", "the climb model of Performance"),
        ("maneuvering", "limit", maneuvering, "Maneuvering speed", "maneuvering", f"Faster, full up elevator could pass the limit load of {limits['n_limit']:.1f} g. It is also about the fastest glide that the optimizer trimmed ({max(perf['envelope_speeds']):.2f} m/s)", "full-elevator load factor, without pitching relief"),
        ("never", "limit", never["speed"], "Never exceed, before the D-box’s test", "never exceed", f"The divergence speed of the bad case over {limits['aeroelastic_margin']:.1f}; no faster than the glides computed", "vortex lattice and beam, with two pessimistic assumptions at once"),
        ("bad", "aeroelastic", never["divergence"], "Divergence in the bad case", "divergence, bad case", f"Balsa {100 * (1 - BAD['balsa']):.0f}% softer and the lift {100 * BAD['lift_ahead']:.0f}% of the chord farther forward: the wing twists off", "vortex lattice and beam"),
        ("dive", "requirement", VD, "Dive speed V<sub>D</sub>", "dive speed", "The speed that stiffness and tail were sized for. Not a speed to fly", "CS 22.335(f): 18 (W/S / C<sub>D,min</sub>)<sup>1/3</sup> km/h, W/S in daN/m²"),
        ("required", "requirement", limits["aeroelastic_margin"] * VD, f"{limits['aeroelastic_margin']:.1f} V<sub>D</sub>", f"{limits['aeroelastic_margin']:.1f} × dive speed", "What divergence, flutter and control reversal must stay above", "CS 22.629"),
        ("divergence", "aeroelastic", ae["divergence_speed"], "Divergence, nominal", "divergence", "The wing’s twist grows without end", "vortex lattice and beam, balsa as in the handbook"),
        ("flutter", "aeroelastic", ae["flutter_speed"], "Flutter of the wing, on a rigid tail", "wing flutter", "A vibration of the wing that grows", "vortex lattice and beam"),
    ]
    return [dict(zip(("key", "kind", "speed", "name", "short", "what", "how"), q)) for q in rows]


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict | None:
    if saved is None:
        return None
    from feather.analysis import mission
    from feather.drawings import sequence
    from make_package import pull_up

    maneuvering = pull_up(page)["speed"]
    pk, polar, lf = page["package"], page["polar"], page["structure"]["load_factor"]
    margins, limits = page["construction"]["members"]["margins"], pk["limits"]
    weight, VD, never = perf["mass"] * hw.g, perf["dive_speed"], pk["never"]["speed"]
    fit, ultimate = pk["joint"]["fitting_factor"], limits["n_ultimate"]
    bad = pk["never"]["divergence"]
    # The load factor at which each part gives way, no factor in it: [name, g]
    gives = [
        ("the D-box’s sheet buckles (the spar holds on)", 1 / share(margins, "dbox_buckling_1g")),
        ("the spar’s web", ultimate / share(margins, "web_shear_strength", "web_shear_buckling")),
        ("the root joint’s plate", ultimate * fit * pk["joint"]["plate_margin"]),
        ("the root joint’s glue", ultimate * fit * pk["joint"]["bond_margin"]),
        ("the spar’s caps", ultimate / share(margins, "cap_compressive_strength", "cap_buckling_on_web")),
        ("the wing’s mount", ultimate * fit * pk["mount"]["lift"]["margin"]),
    ]
    V = np.linspace(0, FASTEST, 45)
    amplified = lambda divergence: [float(1 / (1 - (v / divergence) ** 2)) if v < 0.95 * divergence else None for v in V]  # noqa: E731
    speeds, gamma = np.array([[v, g] for v, g in zip(polar["speed"], polar["gamma"]) if g is not None]).T
    thrust = mission.powertrain(np.ones(len(speeds)), speeds, battery_resistance=hw.battery(params)["resistance"], folding=blades.of(params))["thrust"]
    chord, density = perf["wing_mac"], structure.RHO
    ratio = 2 * perf["mass"] / perf["wing_area"] / (density * chord * lf["lift_slope"])  # CS 22.341's mass ratio
    flight = sequence.flight_limits(params, perf)
    return dict(
        saved, speeds=_speeds(perf, page, maneuvering), stall_speed=polar["stall"]["speed"], full=page["structure"]["full_elevator"],
        gives=[dict(name=n, load_factor=float(x)) for n, x in gives], limit=limits["n_limit"], ultimate=ultimate, negative=-limits["n_limit"] / 2,
        gusts=[dict(speed=u, slope=0.5 * density * u * lf["lift_slope"] / (perf["mass"] * hw.g / perf["wing_area"])) for u in GUSTS],
        gust=dict(mass_ratio=ratio, alleviation=0.88 * ratio / (5.3 + ratio), relief=gust_relief(perf["mass"], saved["apparent_mass"], perf["wing_area"], chord, lf["lift_slope"]), lift_slope=lf["lift_slope"], wing_loading=weight / perf["wing_area"],
                  follows=2 * weight / perf["wing_area"] / (density * hw.g * lf["lift_slope"]), chord=chord),
        dives=[dict(angle=a, starts=[dict(start=s, **(dive(polar, weight, s, never, a) or dict(height=None, time=None))) for s in (polar["min_sink"]["speed"], 3.0)]) for a in (30, 45, 60, 90)],
        steady_path=float(-np.interp(never, speeds, gamma)),
        straight_down=steepest_speed(polar, weight), level_full_power=_falling(speeds, np.ravel(thrust) + weight * np.sin(np.radians(gamma))), sheet_below=sheet_below(params, page["construction"]["members"]["moment_1g"]),
        twist=dict(speed=V, nominal=amplified(page["structure"]["aeroelastic"]["divergence_speed"]), bad=amplified(bad)),
        at=[dict(name=n, speed=v, nominal=(v / page["structure"]["aeroelastic"]["divergence_speed"]) ** 2, bad=(v / bad) ** 2) for n, v in
            (("maneuvering", maneuvering), ("never", never), ("dive", VD))],
        bad_case=dict(softer=1 - BAD["balsa"], ahead=BAD["lift_ahead"]), measured=flight["measured"], hand=dict(by_hand(params), travel=hw.ruddervator_travel),
    )


def by_hand(params: dict) -> dict:
    """For the relief by hand: the distance [m] from the CG to the tail's hinge, and the share of an elevator's turn that the whole panel would have to make for the same lift (thin airfoil)."""
    h = np.arccos(1 - 2 * params["vtail_hinge_fraction"])
    return dict(arm=float(params["x_tail"] - d.make_design(params).mass_props_TOGW.x_cg), effectiveness=float((np.pi - h + np.sin(h)) / np.pi))
