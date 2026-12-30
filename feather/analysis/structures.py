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
"""

import sys
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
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
      equation. This is conservative: so light an airplane rises with a gust.
    - The motor climb (thrust 0.59 N, below the weight) and the hand launch (about 5 m/s) load the
      wing less than either.

    The limit is the smaller of the two, but at least `N_LIMIT_MIN`, as full-size sailplanes. Returns a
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
    n_gust = 1 + 1.225 * gust_velocity * V * lift_slope / (2 * wing_loading)
    return dict(
        speed=V,
        CL_max=CL_max,
        n_stall=n_stall,
        n_gust=n_gust,
        n_limit=max(min(n_stall, n_gust), N_LIMIT_MIN),
        lift_slope=lift_slope,
        wing_loading=wing_loading,
    )


def full_elevator(dsn: d.Design, speeds=None) -> dict:
    """
    The load factor that full up elevator (`hw.ruddervator_travel`) can pull, by airspeed, and the maneuvering speed: the
    fastest [m/s] at which it stays within the spar's limit, `N_LIMIT_MIN`. Below that speed the wing stalls first.

    Quasi-steady, without the pitch rate's relief: the airplane pitches up as long as its moment about the CG is nose-up, so
    the load is the most lift on the way to the angle of attack where it balances, or to the stall if it balances nowhere
    before it. AeroBuildup on the undeformed wing. `speeds` [m/s]: where to compute it (default 2 to 12). Returns 'speed' and 'load_factor' (arrays), and 'maneuvering_speed' (NaN if none of the speeds is past it).
    """
    speeds = np.arange(2.0, 12.01, 0.5) if speeds is None else np.array(speeds, dtype=float)
    mass_props = dsn.mass_props_TOGW
    airplane = dsn.airplane.with_control_deflections(deflections_deg={"Elevator": -hw.ruddervator_travel})
    airplane.xyz_ref = list(mass_props.xyz_cg)
    alpha = np.arange(-6.0, 21.0, 0.5)
    load_factor = []
    for speed in speeds:
        aero = transition.wing_analysis(dsn.params)(airplane, asb.OperatingPoint(velocity=speed, alpha_deg=alpha)).run()
        balanced = np.flatnonzero(np.array(aero["Cm"]) <= 0)
        end = balanced[0] + 1 if len(balanced) else len(alpha)
        load_factor.append(float(np.max(np.array(aero["L"])[:end])) / (float(mass_props.mass) * hw.g))
    load_factor = np.array(load_factor)
    over = np.flatnonzero(load_factor > N_LIMIT_MIN)
    k = over[0] if len(over) else 0  # Between k - 1 and k, by the square of the speed
    limit = np.nan if k == 0 else float(np.interp(N_LIMIT_MIN, load_factor[k - 1 : k + 1], speeds[k - 1 : k + 1] ** 2)) ** 0.5
    return dict(speed=speeds, load_factor=load_factor, maneuvering_speed=limit)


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


def construction_margins(dsn: d.Design, perf: dict) -> dict:
    """
    The members of a wing of the constructions of 2026-12-27 and their margins, at the loads that `design._problem`
    sizes them for: the 1 g moment and shear of the wing's lift less its weight (`feather.structure`), times
    `structure.N_ULTIMATE` for the ultimate load, and the aft section's ultimate moment about the spar that the
    optimizer found (perf['aft_moment_ultimate']), and its torque at the dive speed (perf['torque_dive']; a performance saved
    before it was, without the D-box's shear margin). Returns, at the wing's stations: 'eta', 'y' [m], 'moment_1g'
    [N m], 'shear_1g' [N], 'n_ultimate', 'aft_moment_ultimate' [N m/m], and 'margins' {constraint: 1 - demand /
    capacity} (`constructions.constraints`, >= 0 where the member holds); and of a design that says where its cap layers
    end (params["cap_ends"]), 'y_cap_ends' [m] and 'margins_at_cap_ends' (`constructions.cap_end_constraints`) there.
    """
    from feather import constructions

    params = dsn.params
    ws = d.wing_structure_of(params)
    weight = dsn.mass_props_TOGW.mass * hw.g
    mass_per_length, _ = structure.mass_per_length(ws)
    load_1g = structure.lift_per_length(ws, weight) - hw.g * mass_per_length
    moment_1g = structure.bending_moment(ws, load_1g)
    from_tip, _ = structure._cumulative_matrices(ws["eta"])
    shear_1g = ws["half_span"] * np.dot(from_tip, load_1g)
    aft = np.array(perf["aft_moment_ultimate"], dtype=float)
    margins = constructions.constraints(ws["section"], constructions.variables_of(params), moment_1g,
                                        structure.N_ULTIMATE * moment_1g, structure.N_ULTIMATE * shear_1g, aft,
                                        np.array(perf["torque_dive"], dtype=float) if "torque_dive" in perf else None)
    at_ends = {}
    if "cap_ends" in params:
        at_ends = dict(y_cap_ends=np.array(params["cap_ends"], dtype=float) * ws["half_span"],
                       margins_at_cap_ends={k.removesuffix("_at_cap_ends"): v for k, v in constructions.cap_end_constraints(
                           params, ws, moment_1g, shear_1g, structure.N_ULTIMATE).items()})
    return dict(eta=ws["eta"], y=ws["y"], moment_1g=moment_1g, shear_1g=shear_1g, n_ultimate=structure.N_ULTIMATE,
                aft_moment_ultimate=aft, margins=margins, **at_ends)


##### Tail boom


def tail_boom(dsn: d.Design, perf: dict, deflection: float = 20.0, speed_ratio: float = 2.0, margin: float = FACTOR_OF_SAFETY) -> dict:
    """
    The tail boom under the largest tail loads: full ruddervator throw (`deflection` [deg], of about
    20 available) as elevator and as rudder, at `speed_ratio` times the min-sink speed and the trim
    angle of attack there. Tail forces from AeroBuildup on the V-tail alone (no downwash, which would
    lower them). The forces, moments, stresses and failure indices are times `margin`; the deflections
    and the twist are at the loads themselves, as `feather.design`'s boom_twist requirement takes them (a
    limit on stiffness takes no factor of safety).

    The boom is clamped at the trailing edge of the wing's root (the end of the wing mount), and tapers
    linearly from the nose to the tail (geometry.boom_diameters). Returns the elevator case ('lift' [N], 'heave'
    at the tail [m], 'stress' at the clamp [Pa]), the rudder case ('side_force' [N], 'sideways'
    deflection [m], 'twist' of the tail [deg], 'torque' [Nm]), and the buckling and strength
    failure indices of `TubeSection` at the clamp.
    """
    params = dsn.params
    x_clamp = params["wing_chords"][0]  # The root's trailing edge
    x_tail = params["x_tail"]
    x_nose = params["x_nose"]
    ref = [x_clamp, 0, geo.boom_z]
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


def wing_aeroelasticity(dsn: d.Design, condition: dict) -> dict:
    """
    Divergence and flutter speeds [m/s] of the wing from `asb.AeroelasticAnalysis` (vortex lattice;
    beam on the spar axis, at params["spar_x_over_c"]; V-tail rigid), with the stiffness and mass of
    `structure.wing`, at the trimmed `condition`. Its static twist ('tip_twist_inviscid' [deg]) rests on
    inviscid moments, about twice the viscous ones here (see the module's docstring).
    """
    airplane, op_point = val.trimmed(dsn, condition)
    wing = airplane.wings[0].subdivide_sections(2)
    airplane = airplane.copy()
    airplane.wings = [wing, *airplane.wings[1:]]
    params = dsn.params
    ws = d.wing_structure_of(params)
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
        axis_x_over_c=params["spar_x_over_c"],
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
    )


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


def main(path: str = "designs/design_2026.json"):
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
        f"Tail boom at {boom['speed']:.1f} m/s, full 20 deg ruddervator, x{FACTOR_OF_SAFETY}: elevator lift {boom['lift']:.3f} N, "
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
