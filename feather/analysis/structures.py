"""
Structural checks of a Feather design, after the optimization (`feather.structure` sizes the structure
inside it): the wing's bending on a fine grid, the tail boom under the largest tail loads, and the wing's
aeroelastic stability (divergence and flutter).

Loads come from `feather.analysis.validation`: the trimmed flight conditions of `design.analyze`, and
the spanwise lift of LiftingLine at minimum sink, scaled to a load factor. The beams follow
Euler-Bernoulli bending and St. Venant torsion (`aerosandbox.structures.CantileverBeam`), with the
stiffness and mass of `feather.structure.wing` at its stations, interpolated.

`asb.AeroelasticAnalysis` gives the divergence and flutter speeds. It takes its loads from the inviscid
vortex lattice, which at these Reynolds numbers about doubles the sections' nose-down pitching moment
(Cm -0.22 against NeuralFoil's and XFoil's -0.115 at Re 30k for the 2026 airfoil): its static twist is
2-2.5 times `feather.structure`'s, which uses NeuralFoil's moment and is the one the optimization flies.

Run as `python -m feather.analysis.structures [path/to/design.json]`; the figure and a text report,
with the table of margins, go to build/structures/.

Numbers that hardware.py does not give, all estimates:
    BOOM_SHEAR_MODULUS   G12 of the boom's carbon, as the spar's (hardware.boom_shear_modulus).
    BOOM_STRENGTH        Axial strength allowed in the wrapped high-modulus boom: 0.6 GPa, about half of
                         a pultruded tube's, since high-modulus fibre is weaker and wrapping adds seams.
    BOND_STRENGTH        Of a glued butt on a carbon strip's edge, in tension: 10 MPa (judged; a third of CA's or
                         epoxy's own on a good fit).
"""

import sys
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
import numpy as onp
import aerosandbox.tools.pretty_plots as p
from aerosandbox.structures import CantileverBeam, Material, TubeSection

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import structure
from feather import transition
from feather.analysis import validation as val

BOOM_SHEAR_MODULUS = hw.boom_shear_modulus
BOOM_STRENGTH = 0.6e9
BOND_STRENGTH = 10e6
FACTOR_OF_SAFETY = structure.FACTOR_OF_SAFETY
N_LIMIT_MIN = structure.N_LIMIT
OUTPUT_DIR = Path("build") / "structures"
STRUCTURE_NAMES = dict(cast_foam="foam", foam_core="foam", xps_core="foam", built_up="D-tube")


##### Load factor


def limit_load_factor(perf: dict, loads: dict, speed_ratio: float = 2.0, gust_velocity: float = 3.0) -> dict:
    """
    The limit load factor of the wing, at the fastest speed of the envelope (`speed_ratio` times the
    min-sink speed, 7 m/s for the 2023 design).

    - Stall: the most the wing can lift at that speed, n = (CL_max / CL_min_sink) * speed_ratio^2. A
      gust, a pull-up or a hard hand launch at this speed cannot load the wing more. CL_max is the
      wing's CL when its first section reaches NeuralFoil's CL_max, scaling the min-sink lift
      distribution linearly (LiftingLine; `loads` at min sink).
    - Gust: a sharp-edged vertical gust of `gust_velocity` [m/s] (a strong thermal edge or a gusty
      day near the ground), without alleviation: n = 1 + rho U V a / (2 W/S), with a from Helmbold's
      equation; and no more than the stall's, for past it the wing makes no more lift.
    - The motor climb (thrust 0.59 N, below the weight) and the hand launch (about 5 m/s) load the
      wing less than either.

    The limit is the gust's, but at least `N_LIMIT_MIN`, as full-size sailplanes. Returns a
    dict with all of these.
    """
    CL = perf["CL"]
    inner = loads["distance_from_root"] < 0.95 * loads["distance_from_root"][-1]
    CL_max = CL * float(np.min(loads["CL_max"][inner] / loads["CL"][inner]))
    V = speed_ratio * perf["speed"]
    AR = perf["wing_aspect_ratio"]
    lift_slope = 2 * np.pi * AR / (2 + (AR**2 + 4) ** 0.5)  # Helmbold, per radian
    wing_loading = perf["mass"] * hw.g / perf["wing_area"]
    n_stall = CL_max / CL * speed_ratio**2
    n_gust = min(n_stall, 1 + 1.225 * gust_velocity * V * lift_slope / (2 * wing_loading))
    return dict(
        speed=V,
        CL_max=CL_max,
        n_stall=n_stall,
        n_gust=n_gust,
        gust_velocity=gust_velocity,
        n_limit=max(n_gust, N_LIMIT_MIN),
        lift_slope=lift_slope,
        wing_loading=wing_loading,
    )


def full_elevator(dsn: d.Design, speeds=None) -> dict:
    """
    The load factor that full up elevator (`geometry.ruddervator_travel`) can pull, by airspeed, and the maneuvering speed: the
    fastest [m/s] at which it stays within the spar's limit, `N_LIMIT_MIN`. Below that speed the wing stalls first.

    Quasi-steady: the airplane pitches up as long as its moment about the CG is nose-up, so the load is the most lift on the way to the angle of attack where it
    balances, or to the stall if it balances nowhere before it. A load factor n bends the path up at (n - 1) g / V, and the tail of so light and slow an airplane meets the air
    from below by that rate times its arm over the speed: that pitch rate, which each angle's own lift gives, takes half to two thirds off the load. The simulator's pull-ups, with
    the servo's speed and the flexing wing, peak lower still. AeroBuildup on the undeformed wing. `speeds` [m/s]: where to compute it (default 2 to 12). Returns 'speed' and 'load_factor' (arrays), and 'maneuvering_speed' (NaN if none of the speeds is past it).
    """
    speeds = np.arange(2.0, 12.01, 0.5) if speeds is None else np.array(speeds, dtype=float)
    mass_props = dsn.mass_props_TOGW
    airplane = dsn.airplane.with_control_deflections(deflections_deg={"Elevator": -geo.ruddervator_travel(dsn.params)})
    airplane.xyz_ref = list(mass_props.xyz_cg)
    alpha, loads = np.arange(-6.0, 21.0, 0.5), np.linspace(0.0, 16.0, 81)  # [g] The rate's, close together: where a faster pitching balances the airplane just before the stall, the load jumps
    A, N = np.meshgrid(alpha, loads)
    load_factor = []
    for speed in speeds:
        aero = transition.wing_analysis(dsn.params)(airplane, asb.OperatingPoint(velocity=speed, alpha_deg=A.ravel(), q=(N.ravel() - 1) * hw.g / speed)).run()
        lift, moment = (np.reshape(np.array(aero[k]), A.shape) for k in ("L", "Cm"))
        pulled = []
        for row, m in zip(lift, moment):
            over = np.flatnonzero(m <= 0)
            k = over[0] if len(over) else len(alpha)
            at = [] if k in (0, len(alpha)) else [np.interp(0.0, -m[k - 1 : k + 1], row[k - 1 : k + 1])]  # Where it balances, between two angles
            pulled.append(max([*row[: max(k, 1)], *at]))
        pulled = np.array(pulled) / (float(mass_props.mass) * hw.g)
        k = np.flatnonzero(pulled <= loads)[0]  # The first rate that leaves no more load than makes it, and the one before
        load_factor.append(float(np.interp(0.0, (loads - pulled)[k - 1 : k + 1], loads[k - 1 : k + 1])) if k else 0.0)
    load_factor = np.array(load_factor)
    return dict(speed=speeds, load_factor=load_factor, maneuvering_speed=maneuvering_speed(speeds, load_factor))


def maneuvering_speed(speeds, load_factor, limit: float = N_LIMIT_MIN) -> float:
    """The fastest [m/s] of `speeds` at which full up elevator pulls no more than `limit` [g], by its `load_factor` there (`full_elevator`); NaN if none is past it."""
    speeds, load_factor = np.array(speeds, dtype=float), np.array(load_factor, dtype=float)
    over = np.flatnonzero(load_factor > limit)
    k = over[0] if len(over) else 0  # Between k - 1 and k, by the square of the speed
    return np.nan if k == 0 else float(np.interp(limit, load_factor[k - 1 : k + 1], speeds[k - 1 : k + 1] ** 2)) ** 0.5


##### Wing bending


def wing_bending(dsn: d.Design, loads: dict, load_factor: float, n_stations: int = 201) -> dict:
    """
    Bending of the right half of the wing at `load_factor`, from the min-sink lift distribution
    (`loads`, LiftingLine) times the load factor, less the weight of the wing's structure times the load
    factor, on a fine grid with the stiffness, mass and strength of `structure.wing` interpolated.

    Returns arrays along the span 'y' (distance from the root along the surface) [m]: 'shear' [N],
    'bending_moment' [Nm], 'heave' [m]; for the constructions of 2026-12-27 (`design.wing_structure_of`) only
    these, 'tip_deflection' and 'spar_end' (None), as their members' margins are `construction_margins`'.
    For the earlier constructions also 'spar_stress' and 'wing_stress' (in the wing's own structure,
    where it shares the moment) [Pa], 'wing_strength' [Pa], and scalars 'tip_deflection' [m],
    'spar_stress_max', 'wing_stress_ratio_max' (stress over strength), 'spar_end' [m] and, for the
    built-up wing, 'sheet_buckling_load_factor': the least load factor at which the D-tube's sheet
    buckles where the spar runs, intact and sharing the moment with it by EI, as at 1 g (else None).
    """
    params = dsn.params
    ws = d.wing_structure_of(params)
    half_span = params["span"] / 2
    eta_s = np.array(ws["eta"], dtype=float)
    new = d.is_2026_construction(params)  # Caps and web to the tip: no tube spar, no shell that shares its moment
    spar_end = half_span if new else float(np.max(eta_s[np.array(ws["has_spar"]) > 0])) * half_span
    y = np.unique(np.concatenate([np.linspace(0, half_span, n_stations), [spar_end]]))
    eta = y / half_span

    def at(values):
        return np.interp(eta, eta_s, np.array(values, dtype=float) * np.ones_like(eta_s))

    lift = np.interp(
        y,
        np.concatenate([[0], loads["distance_from_root"], [half_span]]),
        np.concatenate([[loads["lift_per_span"][0]], loads["lift_per_span"], [0]]),
    )
    mass, _ = structure.mass_per_length(ws)
    EI = at(ws["EI"])
    beam = CantileverBeam(
        y=y, EI=EI, force_per_length=load_factor * lift, mass_per_length=at(mass), load_factor=load_factor, g=hw.g
    )
    if new:  # The construction's members and their margins: `construction_margins`
        return dict(y=y, shear=beam.shear, bending_moment=beam.bending_moment, heave=beam.heave,
                    structure=params["wing_construction"], tip_deflection=float(beam.heave[-1]), spar_end=None)
    M = np.abs(beam.bending_moment)
    EI_spar = at(ws["spar"]["EI"])
    sharing = EI_spar + at(ws["EI_shared"]) + 1e-12
    spar_stress = M * hw.spar_youngs_modulus * at(ws["spar_diameters"]) / 2 / sharing
    shares = at(ws["shares"]) > 0.5
    wing_stress = np.where(shares, M * ws["E"] * at(ws["z_max"]) / sharing, 0)
    strength = at(ws["strength"])
    intact = M * ws["E"] * at(ws["z_max"]) / at(ws["EI"])
    inner = (y <= spar_end) & (intact > 0)
    sheet_buckling = None
    if params["wing_construction"] == "built_up" and inner.any():
        sheet_buckling = float(np.min(load_factor * strength[inner] / intact[inner]))
    return dict(
        y=y,
        shear=beam.shear,
        bending_moment=beam.bending_moment,
        heave=beam.heave,
        spar_stress=spar_stress,
        wing_stress=wing_stress,
        wing_strength=strength,
        structure=STRUCTURE_NAMES[params["wing_construction"]],
        tip_deflection=float(beam.heave[-1]),
        spar_stress_max=float(np.max(spar_stress)),
        wing_stress_ratio_max=float(np.max((wing_stress / strength)[y < 0.999 * half_span])),
        spar_end=spar_end,
        sheet_buckling_load_factor=sheet_buckling,
    )


TE_TIPPING_FACTOR = 1.5  # On the film's pull, which is assumed, before the trailing-edge strip tips over between two ribs


def te_strip_tipping_factor(rib_spacing, film_pull, L_aft, strip: dict, terms: int = 10) -> float:
    """
    How many times the film's pull [N/m] the trailing-edge strip carries before it tips over and warps between two ribs
    (lateral-torsional buckling), by Ritz with `terms` sines each of its rise w and its twist phi, both held at the ribs.

    Laid flat, it carries the pull in the chord's plane, where it is stiff, as a continuous beam: M = T (s y / 2 - y^2 / 2 -
    s^2 / 12). Twisted by phi, it would have to bend that way by -phi w'', so the pull works by the integral of M phi w''.
    Against it: its own weak bending and twist; the film, which leaves its front edge, half its width ahead of its middle, and holds
    that edge's rise down (T k coth(k L) per length for a wave of k: `constructions._te_strip_buckling_load`); and the pull at
    that edge, which steadies the twist as a weight hung below a beam does. All of these but the strip's own grow with the film's tension.
    Added 2026-12-31: at 3 MPa a strip of 0.3 x 3 mm carbon holds 0.7 times the pull over a bay of 149 mm, twice it over 106.
    """
    from scipy.linalg import eigh

    s, e, h, b = float(rib_spacing), strip["width"] / 2, strip["height"], strip["width"]
    EI, GJ = hw.carbon_youngs_modulus * b * h**3 / 12, hw.spar_shear_modulus * b * h**3 / 3 * (1 - 0.63 * h / b)
    y, k = onp.linspace(0, s, 801), onp.pi * onp.arange(1, terms + 1) / s
    sines, over = onp.sin(onp.outer(k, y)), lambda f: onp.trapezoid(f, y, axis=-1)
    M = s * y / 2 - y**2 / 2 - s**2 / 12  # For a pull of 1
    own = onp.diag(onp.concatenate([EI * k**4, GJ * k**2]) * s / 2)
    hold = onp.diag(k / onp.tanh(k * L_aft)) * s / 2
    work = onp.array([[over(-M * ki**2 * si * sj) for sj in sines] for ki, si in zip(k, sines)]) - e * hold
    pull = onp.block([[-hold, work], [work.T, -(e**2) * hold - e * onp.eye(terms) * s / 2]])
    most = eigh(pull, own, eigvals_only=True)[-1]
    return float(1 / (most * film_pull)) if most > 0 else onp.inf


def construction_margins(dsn: d.Design, perf: dict) -> dict:
    """
    The members of a wing of the constructions of 2026-12-27 and their margins, at the loads that `design._problem`
    sizes them for: the 1 g moment and shear of the wing's lift less its weight (`feather.structure`), times
    `structure.N_ULTIMATE` for the ultimate load, and the aft section's ultimate moment about the spar that the
    optimizer found (perf['aft_moment_ultimate']), and its torque at the dive speed (perf['torque_dive']; a performance saved
    before it was, without the D-box's shear margin). Returns, at the wing's stations: 'eta', 'y' [m], 'moment_1g'
    [N m], 'shear_1g' [N], 'strip_force_1g' [N] (of a wing whose trailing-edge strip bends with it, `structure.flexibility`), 'n_ultimate', 'aft_moment_ultimate' [N m/m], and 'margins' {constraint: 1 - demand /
    capacity} (`constructions.constraints`, >= 0 where the member holds); and of a design that says where its cap layers
    end (params["cap_ends"]), 'y_cap_ends' [m] and 'margins_at_cap_ends' (`constructions.cap_end_constraints`) there; of one whose D-box has a stronger
    skin inboard, 'margins_at_skin_end' (`constructions.skin_end_constraints`).
    """
    from feather import constructions

    params = dsn.params
    ws = d.wing_structure_of(params)
    weight = dsn.mass_props_TOGW.mass * hw.g
    mass_per_length, _ = structure.mass_per_length(ws)
    load_1g = structure.lift_per_length(ws, weight) - hw.g * mass_per_length
    moment_1g = structure.bending_moment(ws, load_1g)
    from_tip, _ = structure._cumulative_matrices(ws["eta"])
    shear_1g, strip_force_1g = ws["half_span"] * np.dot(from_tip, load_1g), structure.strip_force(ws, load_1g)
    aft = np.array(perf["aft_moment_ultimate"], dtype=float)
    margins = constructions.constraints(ws["section"], constructions.variables_of(params), moment_1g,
                                        structure.N_ULTIMATE * moment_1g, structure.N_ULTIMATE * shear_1g, aft,
                                        np.array(perf["torque_dive"], dtype=float) if "torque_dive" in perf else None, strip_force_1g)
    sec = ws["section"]
    if "te_strip" in sec:  # By each station's length of film; the count of ribs decides it (`design.Settings.rib_bays`), so not the optimizer's
        factors = [te_strip_tipping_factor(params["rib_spacing"], sec["films"] * sec["film_tension"], float(L), sec["te_strip"])
                   for L in onp.ravel(sec["L_aft"])]
        margins["te_strip_tipping"] = constructions._margin(onp.array(factors), TE_TIPPING_FACTOR, 0.0)  # In the others' form
    at_ends = {}
    if "cap_ends" in params:
        at_ends = dict(y_cap_ends=np.array(params["cap_ends"], dtype=float) * ws["half_span"],
                       margins_at_cap_ends={k.removesuffix("_at_cap_ends"): v for k, v in constructions.cap_end_constraints(
                           params, ws, moment_1g, shear_1g, structure.N_ULTIMATE, strip_force_1g).items()})
    if "torque_dive" in perf and constructions.has_stronger_skin(params):
        at_ends["margins_at_skin_end"] = {k.removesuffix("_at_skin_end"): v for k, v in constructions.skin_end_constraints(
            params, ws, moment_1g, np.array(perf["torque_dive"], dtype=float), strip_force_1g).items()}
    return dict(eta=ws["eta"], y=ws["y"], moment_1g=moment_1g, shear_1g=shear_1g, **({} if strip_force_1g is None else dict(strip_force_1g=strip_force_1g)), n_ultimate=structure.N_ULTIMATE,
                aft_moment_ultimate=aft, margins=margins, **at_ends)


##### Ribs, as beams


def sideways_folding_factor(x, EI, GJ, moment, EI_warping=0.0, supports=(), lift=0.0, lift_height=0.0, end_springs=(0.0, 0.0)) -> float:
    """
    How many times its load a deep, thin cantilever, clamped at x[0], carries before it folds sideways (lateral-torsional
    buckling): the least l > 0 at which its elastic energy less l times the load's work is no longer positive, by cubic
    finite elements in the sideways deflection u of its middle and its twist phi [Timoshenko and Gere, Ch. 6]. Infinity
    if no such load folds it.

    At the nodes `x` [m], numbers or arrays: `EI` [N m^2] sideways, `GJ` [N m^2], `EI_warping` [N m^4] (its flanges'
    sideways bending as it twists: E I z^2 each), the load's `moment` [N m] (positive: the top in compression), and its
    `lift` [N/m], pulling up at `lift_height` [m] above the middle, where it steadies the beam as a weight hung below it
    does. `supports`: pairs of a height above the middle [m] and the stiffness [N/m^2] that holds the beam sideways there.
    `end_springs`: at the end, sideways [N/m] and in twist [N m/rad].
    """
    from scipy.linalg import eigh

    x = onp.asarray(x, dtype=float)
    n = len(x)
    ones, moment = onp.ones(n), onp.asarray(moment, dtype=float)
    slope = onp.gradient(moment, x)
    elastic, work = onp.zeros((4 * n, 4 * n)), onp.zeros((4 * n, 4 * n))  # Of each node's u, u', phi, phi'
    points, weights = onp.polynomial.legendre.leggauss(4)
    for e in range(n - 1):
        h = x[e + 1] - x[e]
        dofs = 4 * e + onp.array([0, 1, 4, 5, 2, 3, 6, 7])
        for r, w in zip((points + 1) / 2, weights * h / 2):
            shapes = onp.array([
                [1 - 3 * r**2 + 2 * r**3, h * (r - 2 * r**2 + r**3), 3 * r**2 - 2 * r**3, h * (r**3 - r**2)],
                onp.array([-6 * r + 6 * r**2, h * (1 - 4 * r + 3 * r**2), 6 * r - 6 * r**2, h * (3 * r**2 - 2 * r)]) / h,
                onp.array([-6 + 12 * r, h * (-4 + 6 * r), 6 - 12 * r, h * (6 * r - 2)]) / h**2,
            ])
            u, du, ddu = onp.hstack([shapes, 0 * shapes])
            phi, dphi, ddphi = onp.hstack([0 * shapes, shapes])
            at = lambda v: onp.interp(x[e] + r * h, x, v * ones)  # noqa: E731
            K = at(EI) * onp.outer(ddu, ddu) + at(EI_warping) * onp.outer(ddphi, ddphi) + at(GJ) * onp.outer(dphi, dphi)
            for z, k in supports:
                K = K + at(k) * onp.outer(u + at(z) * phi, u + at(z) * phi)
            twisted = onp.outer(du, at(moment) * dphi + at(slope) * phi)  # u' (M phi)': of the bending and shear stresses
            elastic[onp.ix_(dofs, dofs)] += w * K
            work[onp.ix_(dofs, dofs)] += w * (twisted + twisted.T - at(lift) * at(lift_height) * onp.outer(phi, phi))
    elastic[4 * n - 4, 4 * n - 4] += end_springs[0]
    elastic[4 * n - 2, 4 * n - 2] += end_springs[1]
    largest = eigh(work[4:, 4:], elastic[4:, 4:], eigvals_only=True)[-1]  # The clamp holds the first node
    return 1 / float(largest) if largest > 0 else onp.inf


def slack_film_stiffness(pressure, slack):
    """
    How stiffly [N/m^2] a film that is slack between ribs, and bellies under `pressure` [Pa], holds a rib's edge sideways,
    both bays together, its neighbours standing still. In a bay s wide of slack strain `slack`, the belly is r = w / s =
    sqrt(3 slack / 8) deep and the pull p s / (8 r); the rib's shift by u tightens one bay and slackens the other, by
    3 p u / (128 r^3) each.
    """
    return 3 * pressure / (64 * (3 * slack / 8) ** 1.5)


def rib_joints(params, moments, shears) -> dict:
    """
    What the joint of each rib tail and the spar uses of its strength, on A and A' as the CAD has it (`cad.builtup`), under
    `moments` [N m] and `shears` [N] at the spar, by rib. The two rib caps carry the moment over the spar, as a
    couple; the nose rib between them hands it to the D-box's sheets, evenly round the nose (Bredt: M / 2A), so that what
    is left of it at a place is the share of the nose's area ahead of there:
    - 'kink': where a strip turns, as it sinks under the sheet and where the rib's lower edge leaves the airfoil's lower side
      (`constructions.rib_edge`), its force pulls off the balsa's edge, across the grain (judged strength); spread along the
      strip as a beam on that edge (Hetenyi).
    - 'nose': the balsa of the nose rib (at the root, the wing mount's printed block in its place, in bending): its shear between the strips, and at their front ends its bending alone and its shear
      as they hand their force to it, over a length of one depth (judged, Saint-Venant).
    - 'sheet': the strips' glue on the D-box's sheets, in rolling shear, over the strips' width and without the glue's fillets
      (at the root, in epoxy on the spar caps and the block).
    - 'shear': the tail's own, by its butt on the web and on the edges of the caps' stacks, along the balsa's grain; outboard
      of the web, on the edges and by the gussets, in rolling shear.
    """
    from feather import constructions as cs
    from feather.cad import builtup, wing_mount

    built = builtup._build(params)
    t, w, E_c, E_b = cs.settings_of(params).rib_sheet, hw.rib_cap_width, hw.carbon_youngs_modulus, hw.balsa_youngs_modulus
    out = {k: [] for k in ("kink", "nose", "sheet", "shear")}
    for r, M, V in zip(built["extra"]["ribs"], onp.abs(moments), onp.abs(shears)):
        st, ((top, _, _), (bottom, _, _)) = r["station"], r["body"]["joint"]
        t_c, stack = r["body"]["joint"][1][1][0] * 1e-3, st.stack * 1e-3
        z = lambda x: (onp.interp(x, top[:, 0], top[:, 1]) - onp.interp(x, bottom[:, 0], bottom[:, 1])) * 1e-3 - t_c  # noqa: E731
        force = M / z(st.x_cap_aft)
        stiff = (cs._balsa_edge_stiffness() * t / (4 * E_c * w * t_c**3 / 12)) ** (1 / 3)  # 1 / m, of the bent strip
        pull = 0
        for _, (path, _, _) in builtup._carbon(r):  # Each corner's pull, spread; those of a bend add up
            path = path[(path[:, 0] > st.x_cap_front - builtup.JOINT_STEP - 2) & (path[:, 0] < st.x_cap_aft + 2 * builtup.JOINT_RAMP)]
            path = path[onp.r_[True, onp.diff(path[:, 0]) > 1e-3]]
            turn = onp.diff(onp.arctan2(*onp.diff(path, axis=0).T[::-1]))
            u = stiff * 1e-3 * onp.abs(path[:, 0][:, None] - path[1:-1, 0])
            pull = max(pull, onp.max(onp.abs(onp.exp(-u) * (onp.cos(u) + onp.sin(u)) @ turn)))
        out["kink"].append(force * pull * stiff / 2 / (t * hw.balsa_cross_grain_strength))

        x = onp.linspace(0, st.xs, 400)
        height = onp.maximum(st.z_upper(st.t_skin / 2, x) - st.z_lower(st.t_skin / 2, x), 0) * 1e-3
        area = onp.r_[0, onp.cumsum((height[1:] + height[:-1]) / 2)] * (x[1] - x[0]) * 1e-3  # Ahead of x
        out["sheet"].append(M / (2 * area[-1] * w * hw.balsa_rolling_shear_strength))
        x_n = onp.linspace(top[0, 0], st.x_cap_front, 60)
        m, arm = M * onp.interp(x_n, x, area) / area[-1], z(x_n)
        balsa = arm - t_c  # Its depth, between the strips
        if r["y"] == 0:  # Not balsa there but the wing mount's block, as wide as a rib of balsa many times as strong: its half, bent alone
            out["sheet"][-1] = force / (builtup.BRACE_BOND_STRENGTH * w * (st.cap_width + builtup.ROOT_STRIP) * 1e-3)  # Their glue on spar cap and block
            out["nose"].append(M / (wing_mount.block_half[1] * 1e-3 * balsa[-1] ** 2 / 6) / hw.lw_pla_strength)
        EI = E_c * w * t_c * arm**2 / 2 + E_b * t * balsa**3 / 12
        cap = m * E_c * w * t_c * arm / 2 / EI
        flow = onp.abs(onp.gradient(cap + m * E_b * t * balsa**2 / 8 / EI, x_n * 1e-3))
        if r["y"] > 0:
            out["nose"].append(max(onp.max(flow) / t / hw.balsa_shear_strength, cap[0] / (t * balsa[0]) / hw.balsa_shear_strength,
                                   m[0] / (t * balsa[0] ** 2 / 6) / hw.balsa_bending_strength))
        gussets = [p for p in built["parts"] if p.name.startswith(f"gusset_{r['index']:02d}_")]
        holds = 2 * stack * t * hw.balsa_shear_strength + (
            sum(p.thickness * builtup.TAIL_GUSSET for p in gussets) * 1e-6 * hw.balsa_rolling_shear_strength if gussets
            else max(st.h_web, 0) * 1e-3 * t * hw.balsa_shear_strength if r["y"] <= built["extra"]["web_span"][1] else 0)
        out["shear"].append(V / holds)
    return {k: onp.array(v) for k, v in out.items()}


def rib_beams(dsn: d.Design, perf: dict) -> dict:
    """
    The ribs of A, A' and H as beams, each from the root (0) to the tip: their tails, cantilevers from the spar under a
    bay's load (the root's and the tip's under half a bay's), between their two caps; the tails' joint at the spar; and the
    noses. In each, the share of the strength that a load uses, or the load that breaks it.

    Loads from flight ('cases', ultimate, 1.5 times the limit; aft moments about the spar [N m/m], positive bending the tail up):
    - 'dive': the optimizer's (perf['aft_moment_ultimate']), which on the designs so far is the camber's aft load at the dive
      speed, about 1 g of lift: the wing is nearly unbent and its film taut.
    - 'stall': `structure.N_ULTIMATE` at the stall onset, each station's lift times the section's aft moment there. The
      spar's bend leaves the top film slack inboard.
    - 'inverted': CS 22.337's negative limit, half the positive one, at the negative stall: the most that bends the tails down.
    A hard hand launch, or the pull-out from a stall's drop, is 'stall' at another load factor: at most the highest lift
    at that speed. `breaking` has the load factor, and with it the least speed, at which the first rib tail and the first
    of the spar's members reach their strength, with no factor of safety.

    Loads by hand ('grams'; what each rib holds, for no requirement: a finger's force is anybody's guess, a judged
    case): on the trailing edge at a rib, pushing up as the ground does ('edge_up') or down ('edge_down'); on it
    midway between ribs, on the strip alone, clamped at the ribs and under the film's pull besides ('edge_between'); on
    the leading edge at a rib, on the balsa of the nose alone and on it with the D-box's sheets ('nose_rib', 'nose_sheets').

    Of a tail: 'bending' (the outer fibres' strain, as rib_tail_strength), 'shear' of the balsa and 'glue' of the caps on its edges
    (which fails in the balsa: the glue is stronger), 'cap_wrinkling', and 'sideways' (`sideways_folding_factor`, the
    top edge held by the film, in A' the bottom too; the tail's end by the trailing-edge strip). 'sideways_alone': the
    same without the film, the end free to sway, as when all the ribs fold one way together under a slack film. 'joint': the
    most that the joint at the spar uses, of all that `rib_joints` looks at ('joints' has each, by case). On H, whose rib caps end
    at the spar caps' edge: balsa butt-glued to the web's side (cross-grain tension, judged, the top edge bearing), the tongue
    between the spar caps, glued to them, and the butt on the caps' edges, added up as if all reached their strengths
    together, which is the most it can hold.

    Of a nose ('nose_share', at the stall's ultimate load): bending at the spar of the rib's balsa and of the D-box's
    sheets, across their grain, together; 'nose_rib_share', of the balsa alone.
    """
    from feather import constructions as cs

    params = dsn.params
    ws = d.wing_structure_of(params)
    sv, var, x_spar = ws["settings"], cs.variables_of(params), params["spar_x_over_c"]
    n = max(2, round(ws["half_span"] / params["rib_spacing"]) + 1)  # As cad.builtup.rib_stations
    s, eta = ws["half_span"] / (n - 1), onp.linspace(0, 1, n)
    bays = onp.where((eta == 0) | (eta == 1), 1, 2)  # Beside each rib, in its half

    def at_ribs(v):
        return onp.interp(eta, onp.asarray(ws["eta"], dtype=float), onp.asarray(v, dtype=float) * onp.ones(len(ws["eta"])))

    chord = onp.asarray(geo.wing_chords(params, eta), dtype=float)
    var = {**var, "rib_spacing": s, "cap_layers": at_ribs(var["cap_layers"]), **({"skin_share": at_ribs(var["skin_share"])} if "skin_share" in var else {})}
    sec = cs.section(geo.wing_airfoil_at(params, eta), chord, sv, var, x_spar)
    prof, L, t, t_c = sec["profile"], sec["L_aft"], sv.rib_sheet, float(var["rib_cap_thickness"])
    n_x = len(cs._XI) - 3  # To where rib_tail_strength looks
    x = cs._XI[:, None] * L
    depth = onp.array([thickness * chord for thickness in prof["thickness_aft"]])
    E_c, E_b, w_c = hw.carbon_youngs_modulus, hw.balsa_youngs_modulus, hw.rib_cap_width

    # Loads: the section's aft moment, and the nose's, at each angle of attack
    margins = construction_margins(dsn, perf)
    weight = dsn.mass_props_TOGW.mass * hw.g
    lift = at_ribs(structure.lift_per_length(ws, weight))
    mac = dsn.wing.mean_aerodynamic_chord()
    airfoil = d.mean_chord_airfoil(params, mac)
    speed = float(perf["envelope_speeds"][0])

    def section_moments(alpha):  # Aft of the spar and ahead of it, in chords per unit of lift coefficient; both up
        aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=asb.OperatingPoint(velocity=speed).reynolds(mac), model_size="medium")
        CL = float(onp.ravel(aero["CL"])[0])
        edge = [(float(onp.ravel(aero[f"lower_bl_ue/vinf_{i}"])[0]), float(onp.ravel(aero[f"upper_bl_ue/vinf_{i}"])[0]))
                for i in range(len(d.neuralfoil.bl_x_points))]
        nose = sum((up**2 - low**2) * max(x_spar - xi, 0) for (low, up), xi in zip(edge, d.neuralfoil.bl_x_points)) / len(edge)
        return float(onp.ravel(d.aft_moment_coefficient(aero, x_spar))[0]) / CL, nose / CL

    aft_stall, nose_stall = section_moments(float(perf["stall_alpha"]))
    negative = [a for a in range(-12, 0) if float(onp.ravel(airfoil.get_aero_from_neuralfoil(
        alpha_deg=a, Re=asb.OperatingPoint(velocity=speed).reynolds(mac), model_size="medium")["CL"])[0]) < -0.2]
    aft_inverted = max((section_moments(a)[0] for a in negative), default=0.0)
    cases = dict(
        dive=at_ribs(perf["aft_moment_ultimate"]),
        stall=structure.N_ULTIMATE * lift * chord * aft_stall,
        inverted=-structure.N_ULTIMATE / 2 * lift * chord * aft_inverted,
    )

    # How stiffly the films hold the tail's edges sideways, and the trailing-edge strip its end
    taut = bays * hw.mylar_youngs_modulus * sv.mylar / s
    bend = structure.N_ULTIMATE * at_ribs(margins["moment_1g"]) * (prof["z_aft_top"] * chord - sec["z_na_ultimate"]) / sec["EI_ultimate"]
    slack = onp.maximum(bend - hw.mylar_shrink_stress / hw.mylar_youngs_modulus, 1e-9)
    slack_held = 1 / (1 / taut + 2 / bays / slack_film_stiffness(3 * cases["stall"] / L**2, slack))
    te = sec["te_strip"]
    EI_te = E_c * te["width"] * te["height"] ** 3 / 12
    ends = onp.array([bays * E_c * te["area"] / s, bays * 4 * EI_te / s])

    def folding(i, moment, film, end, lift=0.0):
        d_i = depth[:, i]
        b = onp.maximum(d_i - 2 * t_c, 1e-5)
        EI_cap = E_c * t_c * w_c**3 / 12
        supports = [(d_i / 2, film)] + ([(-d_i / 2, film)] if sv.bottom_covered else [])
        return sideways_folding_factor(
            x[:, i], 2 * EI_cap + E_b * b * t**3 / 12, hw.balsa_shear_modulus * b * t**3 / 3, moment,
            2 * EI_cap * ((d_i - t_c) / 2) ** 2 + E_b * t**3 * b**3 / 144, supports, lift, d_i / 2, end)

    strain = min(hw.balsa_bending_strength / E_b, hw.carbon_compressive_strength / E_c)
    wrinkling = cs._cap_wrinkling_load(E_c * w_c * t_c**3 / 12, t)
    pull = sec["film_tension"] * s * bays / 2  # Of the film on each compressed cap (none on the bottom one, if it is open)

    def beam(moment):
        """Under a tail's moment (at `_XI` and the ribs): the greatest strain, balsa shear, cap shear and cap force, by rib."""
        EI = sec["EI_rib_tail"]
        cap, flow = cs._rib_tail_beam(sv, var, prof, chord, EI, moment[:n_x])
        glue = -onp.diff(onp.array(cap), axis=0) / onp.diff(x[:n_x], axis=0)
        return dict(bending=onp.max([onp.abs(moment[k]) * depth[k] / 2 / EI[k] for k in range(n_x)], axis=0) / strain,
                    shear=onp.max(onp.abs(flow), axis=0) / (hw.balsa_shear_strength * t),
                    glue=onp.max(onp.abs(glue), axis=0) / (hw.balsa_shear_strength * min(t, w_c)),
                    cap=onp.max(onp.abs(cap), axis=0) / wrinkling)

    # H's joint at the spar, at most: the butt on the web's side, about its top edge, the tongue between
    # the spar caps, and the bond on the edges of the caps' stacks, all at their strengths at once
    h = onp.maximum(sec["h_web"], 0)
    tongue = (hw.cap_stocks[sv.cap_stock]["width"] - sv.web_sheet) / 2 * t * hw.balsa_shear_strength
    joint = hw.balsa_cross_grain_strength * t * h**2 / 3 + tongue * h + BOND_STRENGTH * t * sec["stack"] * (h + sec["stack"])

    shares, joints = {}, {}
    for name, M0 in cases.items():
        moment = onp.array([M0 * s * bays / 2 * cs._aft_moment_shape(k, sec["tip_share"]) for k in range(len(cs._XI))])
        up, film = name != "inverted", slack_held if name == "stall" else taut
        share = beam(moment)
        cap = share.pop("cap") + (pull / wrinkling if up or sv.bottom_covered else 0)
        pressure = onp.array([(1 - sec["tip_share"]) * 6 * M0 * s * bays / 2 / L**2 * (1 - xi) for xi in cs._XI])
        joints[name] = {} if sv.construction == "H" else rib_joints(params, moment[0], moment[0] / L * (3 - 2 * sec["tip_share"]))
        shares[name] = dict(
            **share, cap_wrinkling=cap,
            sideways=onp.array([1 / folding(i, moment[:, i], film[i], ends[:, i], pressure[:, i]) for i in range(n)]),
            sideways_alone=onp.array([1 / folding(i, moment[:, i], 0.0, (0.0, ends[1, i]), pressure[:, i]) for i in range(n)]),
            joint=onp.max(list(joints[name].values()), axis=0) if joints[name] else onp.abs(moment[0]) / joint,
        )

    def grams(up):  # The load at the tail's end that breaks it, and how
        moment = (1 if up else -1) * (1 - cs._XI[:, None]) * L  # Of 1 N
        share = beam(moment)
        held = 1 - (pull / wrinkling if up or sv.bottom_covered else 0)
        share["cap_wrinkling"] = share.pop("cap") / held
        share["sideways"] = onp.array([1 / folding(i, moment[:, i], taut[i], ends[:, i]) for i in range(n)])
        most = onp.max(list(share.values()), axis=0)
        return 1e3 / hw.g / most, [list(share)[k] for k in onp.argmax(list(share.values()), axis=0)]

    up, up_by = grams(True)
    down, down_by = grams(False)
    films = sec["films"] * sec["film_tension"] * s**2 / 12 / (te["height"] * te["width"] ** 2 / 6)
    between = (hw.carbon_compressive_strength - films) * te["width"] * te["height"] ** 2 / 6 * 8 / s
    x_nose = x_spar * chord
    nose_depth = prof["depth"] * chord - 2 * sec["t_skin"]
    nose_rib = hw.balsa_bending_strength * t * nose_depth**2 / 6 / x_nose
    # With the D-box's sheets, across whose grain it pulls, over a width of the nose's length (45 deg either side: judged)
    nose_sheets = nose_rib + (hw.balsa_cross_grain_strength * sec["t_skin"] * nose_depth if sv.construction in ("A", "A'") else 0)
    nose_moment = structure.N_ULTIMATE * lift * chord * nose_stall * s * bays / 2
    nose_rib_share = nose_moment / (nose_rib * x_nose)
    sheets = hw.balsa_cross_grain_strength * sec["t_skin"] * s * bays / 2 * nose_depth if sv.construction in ("A", "A'") else 0
    nose_share = nose_moment / (nose_rib * x_nose + sheets)  # Of a load spread along the bay, by the sheets all along it

    # Speeds: the highest lift, at the stall onset, against the load factor
    spar = min(float(onp.min((1 + g) / (1 - g))) for g in (onp.asarray(margins["margins"][k], dtype=float) for k in (
        "cap_compressive_strength", "cap_buckling_on_web", "web_shear_strength", "web_shear_buckling")))
    tails = 1 / max(float(onp.max(v)) for k, v in shares["stall"].items() if k not in ("joint", "sideways_alone"))
    joint = 1 / float(onp.max(shares["stall"]["joint"]))
    one_g = perf["speed"] * (perf["CL"] / perf["stall_CL"]) ** 0.5
    breaking = {k: dict(load_factor=structure.N_ULTIMATE * v, speed=float(one_g * (structure.N_ULTIMATE * v) ** 0.5))
                for k, v in dict(spar=spar, rib_tail=tails, joint=joint).items()}
    return dict(
        eta=eta, y=eta * ws["half_span"], length=L, depth=depth, aft_moments=cases, shares=shares, joints=joints, nose_share=nose_share, nose_rib_share=nose_rib_share,
        breaking=breaking, stall_speed=float(one_g), sideways_film=dict(taut=taut, slack=slack_held),
        grams=dict(edge_up=up, edge_down=down, edge_between=1e3 / hw.g * between, nose_rib=1e3 / hw.g * nose_rib,
                   nose_sheets=1e3 / hw.g * nose_sheets),
        broken_by=dict(edge_up=up_by, edge_down=down_by),
    )


##### Tail boom


def tail_boom(dsn: d.Design, perf: dict, deflection: float = None, speed_ratio: float = 2.0, margin: float = FACTOR_OF_SAFETY) -> dict:
    """
    The tail boom under the largest tail loads: full ruddervator throw (`deflection` [deg], by default the design's travel) as elevator and as rudder, at `speed_ratio` times the min-sink speed and the trim
    angle of attack there. Tail forces from AeroBuildup on the V-tail alone (no downwash, which would
    lower them). The forces, moments, stresses and failure indices are times `margin`; the deflections
    and the twist are at the loads themselves, as `feather.design`'s boom_twist requirement takes them (a
    limit on stiffness takes no factor of safety).

    The boom is clamped at the end of the wing mount (`geometry.wing_mount_end`), and tapers
    linearly from the nose to the tail (geometry.boom_diameters). Returns the elevator case ('lift' [N], 'heave'
    at the tail [m], 'stress' at the clamp [Pa]), the rudder case ('side_force' [N], 'sideways'
    deflection [m], 'twist' of the tail [deg], 'torque' [Nm]), and the buckling and strength
    failure indices of `TubeSection` at the clamp.
    """
    params = dsn.params
    deflection = geo.ruddervator_travel(params) if deflection is None else deflection
    x_clamp = float(geo.wing_mount_end(params))
    x_tail = params["x_tail"]
    x_nose = params["x_nose"]
    ref = [x_clamp, 0, geo.boom_z(params)]
    V = speed_ratio * perf["speed"]
    speeds, alphas = np.array([perf["speed"], *perf["envelope_speeds"]]), np.array([perf["alpha"], *perf["envelope_alphas"]])
    order = np.argsort(speeds)  # The design's own envelope, whatever speeds its optimization flew
    alpha = float(np.interp(V, speeds[order], alphas[order]))
    op_point = asb.OperatingPoint(velocity=V, alpha_deg=alpha)

    def tail_aero(controls):
        tail = asb.Airplane(wings=[dsn.vtail], xyz_ref=ref, s_ref=1, c_ref=1, b_ref=1)
        tail = tail.with_control_deflections(deflections_deg=controls)
        return transition.wing_analysis(params, model_size="medium")(tail, op_point).run()

    elevator = tail_aero({"Elevator": deflection})
    rudder = tail_aero({"Rudder": deflection})
    Fz = margin * float(elevator["F_g"][2])  # Up: geometry axes have z up
    Fy = margin * float(rudder["F_g"][1])
    My = margin * float(elevator["M_g"][1])
    torque = margin * float(rudder["M_g"][0])
    arm = min(abs(My / Fz), x_tail - x_clamp) if Fz != 0 else x_tail - x_clamp

    x = np.linspace(x_clamp, x_tail, 101)
    s = (x - x_nose) / (x_tail - x_nose)
    D_out, D_in = geo.boom_diameters(params, s)
    I = np.pi / 64 * (D_out**4 - D_in**4)
    EI = hw.boom_youngs_modulus * I
    GJ = BOOM_SHEAR_MODULUS * 2 * I
    L = x - x_clamp
    arm = float(np.clip(arm, L[1], L[-1]))
    up = CantileverBeam(y=L, EI=EI, GJ=GJ, point_forces={arm: abs(Fz)})
    side = CantileverBeam(y=L, EI=EI, GJ=GJ, point_forces={arm: abs(Fy)}, point_torques={arm: abs(torque)})
    tube = TubeSection(
        diameter=(D_out[0] + D_in[0]) / 2,
        wall_thickness=(D_out[0] - D_in[0]) / 2,
        material=Material(
            elastic_modulus=hw.boom_youngs_modulus,
            shear_modulus=BOOM_SHEAR_MODULUS,
            density=1.6e3,
            axial_strength=BOOM_STRENGTH,
            shear_strength=50e6,  # Of the matrix in shear, estimated
            transverse_modulus=8e9,  # Of a mostly 0-degree tube, estimated
        ),
    )
    M_root = max(abs(up.bending_moment[0]), abs(side.bending_moment[0]))
    failure = tube.get_failure_indices(bending_moment=M_root, torque=abs(torque))
    return dict(
        speed=V,
        alpha=alpha,
        arm=arm,
        lift=Fz,
        heave=float(up.heave[-1]) / margin,
        side_force=Fy,
        sideways=float(side.heave[-1]) / margin,
        torque=torque,
        twist=float(side.twist_deg[-1]) / margin,
        bending_moment=M_root,
        stress=float(tube.get_stresses(bending_moment=M_root)["axial"]),
        failure_indices={k: float(np.max(v, axis=-1)) for k, v in failure.items()},  # The worst of its cases (5.0)
        x=x,
        heave_line=up.heave / margin,
        sideways_line=side.heave / margin,
        twist_line=side.twist_deg / margin,
    )


##### Wing torsion


def wing_aeroelasticity(dsn: d.Design, condition: dict, lift_ahead: float = 0.0) -> dict:
    """
    Divergence and flutter speeds [m/s] of the wing from `asb.AeroelasticAnalysis` (vortex lattice; a
    beam on one straight axis, `structure.on_one_axis`'s; V-tail rigid), with the stiffness and mass of
    `structure.wing`, at the trimmed `condition`. Its static twist ('tip_twist_inviscid' [deg]) rests on
    inviscid moments, about twice the viscous ones here (see the module's docstring). `lift_ahead` [chords]: how much
    farther ahead of the axis the lift acts than the lattice has it, as the axis moved back by as much.
    """
    airplane, op_point = val.trimmed(dsn, condition)
    wing = airplane.wings[0].subdivide_sections(2)
    airplane = airplane.copy()
    airplane.wings = [wing, *airplane.wings[1:]]
    params = dsn.params
    ws = structure.on_one_axis(d.wing_structure_of(params), float(structure.helmbold(dsn.wing.aspect_ratio())))
    eta_s = np.array(ws["eta"], dtype=float)
    eta = np.array([xs.xyz_le[1] for xs in wing.xsecs], dtype=float) / (
        params["span"] / 2 * np.cosd(params["wing_dihedral"])
    )
    mass, x_cg = structure.mass_per_length(ws)
    mass = np.array(mass, dtype=float)
    analysis = transition.wing_analysis(params, asb.AeroelasticAnalysis)(
        airplane=airplane,
        op_point=op_point,
        EI=np.interp(eta, eta_s, np.array(ws["EI"], dtype=float)),
        GJ=np.interp(eta, eta_s, np.array(ws["GJ"], dtype=float)),
        axis_x_over_c=ws["spar_x_over_c"] + lift_ahead,
        mass_per_length=np.interp(eta, eta_s, mass),
        mass_x_over_c=float(np.sum(mass * np.array(x_cg, dtype=float)) / np.sum(mass)),
        spanwise_resolution=16,
        chordwise_resolution=6,
    )
    aero = analysis.run()
    return dict(
        divergence_speed=float(analysis.get_divergence_speed()),
        flutter_speed=float(analysis.get_flutter_speed()),
        tip_twist_inviscid=float(np.asarray(aero["twist_deg"])[-1]),
        GJ_root=float(ws["GJ"][0]),
        axis_x_over_c=float(ws["spar_x_over_c"]),
    )


BAD_CASE = structure.BAD_CASE


def divergence_speed(dsn: d.Design, condition: dict, balsa: float = 1.0, lift_ahead: float = 0.0) -> float:
    """The wing's divergence speed [m/s] (`wing_aeroelasticity`) with `balsa` times the moduli that the model takes, and its lift `lift_ahead` [chords] farther ahead."""
    with structure.balsa_moduli(balsa):
        return wing_aeroelasticity(dsn, condition, lift_ahead=lift_ahead)["divergence_speed"]


def dive_twist(dsn: d.Design, perf: dict) -> dict:
    """
    The wing's elastic twist [deg, nose-up] at its stations at the dive speed, in a dive at no lift ('no_lift') and at 1 g
    ('one_g'), each at the angle of attack the optimization found for it (perf['dive_alphas']).
    As `design.elastic_twist` in every glide: its lift grows with the twist without end (`structure.torque`), where the outer
    wing's sections would stall at such angles, so it overstates the twist at the tip.
    """
    ws = d.wing_structure_of(dsn.params)
    return {name: d.elastic_twist(dsn, ws, perf["dive_speed"], alpha, n)
            for name, n, alpha in zip(("no_lift", "one_g"), (0.0, 1.0), np.ravel(perf["dive_alphas"]))}


##### Report


def plot_wing_bending(cases: dict, path: Path, title: str, show: bool = False):
    """Stacked panels along the half-span: shear, bending moment, stress of the spar and of the wing's own
    structure over their strength, and deflection, at n = 1 (blue) and at the ultimate load (red)."""
    fig, ax = plt.subplots(4, 1, figsize=(7, 9), sharex=True)
    colors = dict(one=val.COLORS["min_sink"], ultimate=val.COLORS["limit"])
    for name, (label, r) in cases.items():
        c = colors[name]
        y = 1e3 * r["y"]
        ax[0].plot(y, r["shear"], color=c)
        ax[1].plot(y, 1e3 * r["bending_moment"], color=c)
        has_spar = r["y"] <= r["spar_end"]
        ax[2].plot(y[has_spar], r["spar_stress"][has_spar] / hw.spar_flexural_strength, color=c)
        ax[2].plot(y, r["wing_stress"] / r["wing_strength"], ":", color=c)
        ax[3].plot(y, 1e3 * r["heave"], color=c)
        ax[1].annotate(label, (y[5], 1e3 * r["bending_moment"][5]), xytext=(8, 4), textcoords="offset points", color=c, va="bottom")
    for a in ax:
        a.axvline(1e3 * r["spar_end"], color=val.COLORS["context"], linewidth=0.8, linestyle="--")
    ax[0].text(1e3 * r["spar_end"], 0.5 * ax[0].get_ylim()[1], " spar end", color=val.COLORS["context"], va="bottom", fontsize=9)
    ax[2].axhline(1, color=val.COLORS["context"], linewidth=1)
    ax[2].text(0.02, 0.85, f"solid: spar; dotted: {r['structure']}", color=val.COLORS["context"], transform=ax[2].transAxes)
    ax[0].set_ylabel("Shear [N]")
    ax[1].set_ylabel("Bending moment [N mm]")
    ax[2].set_ylabel("Stress / strength [-]")
    ax[3].set_ylabel("Deflection [mm]")
    ax[3].set_xlabel("Distance from the root along the span [mm]")
    ax[3].set_xlim(0, y[-1])
    fig.suptitle(title)
    p.show_plot(None, savefig=str(path), show=show, rotate_axis_labels=False)
    plt.close(fig)


def main(path: str = "designs/design_2023.json"):  # A wing on a tube spar: its text names no other
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    params = d.load_params(path)
    dsn, perf, conditions = val.flight_conditions(params)
    loads = val.spanwise_loads(dsn, conditions["min_sink"])
    n = limit_load_factor(perf, loads)
    n_ult = n["n_limit"] * FACTOR_OF_SAFETY
    one = wing_bending(dsn, loads, 1.0)
    ult = wing_bending(dsn, loads, n_ult)
    spar = 1e3 * np.array(params["spar_diameters"])
    plot_wing_bending(
        dict(one=("n = 1", one), ultimate=(f"n = {n_ult:.1f} (ultimate)", ult)),
        OUTPUT_DIR / "wing_bending.png",
        f"Wing bending: spar {spar[0]:.1f} to {spar[spar > 0][-1]:.1f} mm across",
    )
    boom = tail_boom(dsn, perf)
    ae = wing_aeroelasticity(dsn, conditions["min_sink"])
    required = structure.AEROELASTIC_MARGIN * perf["dive_speed"]
    structure_name = ult["structure"]
    q_dive = 0.5 * structure.RHO * perf["dive_speed"] ** 2
    sheet = max(float(np.max(v)) for v in structure.vtail_sheet_loads(params, q_dive).values())
    tail_divergence = structure.tail_panel_divergence_margin(
        params, params["vtail_sheet_thickness"], structure.AEROELASTIC_MARGIN**2 * q_dive)

    r = [f"Design {path}: {1e3 * perf['mass']:.1f} g, min sink at {perf['speed']:.2f} m/s, CL {perf['CL']:.3f}"]
    r += [
        "",
        f"Load factor at {n['speed']:.1f} m/s (2x min sink): stall limit {n['n_stall']:.2f} (wing CL_max {n['CL_max']:.2f}), "
        f"3 m/s sharp gust {n['n_gust']:.2f}; limit n = {n['n_limit']:.2f}, ultimate (x{FACTOR_OF_SAFETY}) {n_ult:.2f} "
        f"(the optimization sizes for {structure.N_ULTIMATE:.2f})",
        f"Wing loading {n['wing_loading']:.2f} N/m^2, lift slope {n['lift_slope']:.2f} /rad",
        "",
        f"Wing, spar {', '.join(f'{x:.2f}' for x in spar[spar > 0])} mm at its stations: root bending moment "
        f"{1e3 * one['bending_moment'][0]:.1f} N mm at n = 1; tip deflection {1e3 * one['tip_deflection']:.1f} mm "
        f"at n = 1, {1e3 * ult['tip_deflection']:.0f} mm at ultimate",
        f"  spar stress at ultimate {ult['spar_stress_max'] / 1e6:.0f} MPa of {hw.spar_flexural_strength / 1e6:.0f}; "
        f"{structure_name}, where it carries bending: stress {ult['wing_stress_ratio_max']:.2f} of its strength",
        "",
        f"Tail boom at {boom['speed']:.1f} m/s, full {geo.ruddervator_travel(params):.3g} deg ruddervator, x{FACTOR_OF_SAFETY}: elevator lift {boom['lift']:.3f} N, "
        f"tail moves {1e3 * boom['heave']:.1f} mm; rudder side force {boom['side_force']:.3f} N, sideways {1e3 * boom['sideways']:.1f} mm, "
        f"torque {1e3 * boom['torque']:.2f} N mm, twist {boom['twist']:.2f} deg",
        f"  root stress {boom['stress'] / 1e6:.0f} MPa; failure indices "
        + ", ".join(f"{k} {v:.3f}" for k, v in boom["failure_indices"].items()),
        "",
        f"Wing torsion: GJ root {ae['GJ_root']:.3f} N m^2; tip twist at min sink {perf['twist'][-1]:+.2f} deg "
        f"(the vortex lattice's inviscid moments: {ae['tip_twist_inviscid']:+.2f})",
        f"  divergence {ae['divergence_speed']:.1f} m/s, flutter {ae['flutter_speed']:.1f} m/s; dive speed V_D "
        f"{perf['dive_speed']:.1f} m/s (CS 22.335), so both must exceed {required:.1f} m/s",
        "",
        "Margins (strength / load - 1, or speed / required speed - 1):",
        f"  spar bending, ultimate n = {n_ult:.1f}       {hw.spar_flexural_strength / ult['spar_stress_max'] - 1:+.2f}",
        f"  {structure_name + ', ultimate':38s}  {1 / ult['wing_stress_ratio_max'] - 1:+.2f}",
        f"  boom strength                           {1 / boom['failure_indices']['axial_strength'] - 1:+.2f}",
        f"  boom buckling                           {1 / boom['failure_indices']['buckling'] - 1:+.2f}",
        f"  divergence vs 1.2 V_D                   {ae['divergence_speed'] / required - 1:+.2f}",
        f"  flutter vs 1.2 V_D                      {ae['flutter_speed'] / required - 1:+.2f}",
        f"  tail control reversal vs 1.2 V_D        {perf['tail_reversal_speed'] / required - 1:+.2f}",
        f"  tail panel's sheet, stalled at V_D      {1 / sheet - 1:+.2f}",
        f"  tail panel's divergence at 1.2 V_D      {float(tail_divergence):+.2f} (structure.tail_panel_divergence_margin)",
    ]
    text = "\n".join(r)
    (OUTPUT_DIR / "structures.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
