"""
Structural checks of Feather: the wing spar and its foam, the choice of spar, the tail boom, and the
wing's torsional aeroelasticity (divergence and flutter).

Loads come from `feather.analysis.validation`: the trimmed flight conditions of `design.analyze`, and
the spanwise lift of LiftingLine at minimum sink, scaled to a load factor. The beams follow
Euler-Bernoulli bending and St. Venant torsion (`aerosandbox.structures.CantileverBeam`).

The wing is a composite beam: foam everywhere, plus the carbon spar from the root to
`geometry.spar_span_fraction` of the half-span. Each carries bending in proportion to its EI; outboard
of the spar the foam carries all of it.

Run as `python -m feather.analysis.structures [path/to/design.json]`; the figure and a text report,
with the table of margins, go to build/structures/.

Numbers that hardware.py does not give, all estimates:
    FOAM_YOUNGS_MODULUS  E = 2 G (1 + nu) of an isotropic foam, with hw.foam_shear_modulus and nu = 0.3.
                         Gibson and Ashby, "Cellular Solids", 2nd ed., 1997, Ch. 5, give E ~ 6 MPa at
                         32 kg/m^3 for rigid polyurethane.
    CARBON_STRIP         Pultruded unidirectional carbon strip: 1.55 g/cm^3, E 130 GPa, strength 1.4 GPa.
    BOOM_SHEAR_MODULUS   In-plane shear modulus of a mostly 0-degree wrapped carbon tube, G12 ~ 5 GPa
                         (e.g., Daniel and Ishai, "Engineering Mechanics of Composite Materials", 2006,
                         Table 2.1, for AS4/3501-6).
    BOOM_STRENGTH        Axial strength allowed in the wrapped high-modulus boom: 0.6 GPa, about half of
                         a pultruded tube's, since high-modulus fibre is weaker and wrapping adds seams.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
import aerosandbox.tools.pretty_plots as p
from aerosandbox.structures import CantileverBeam, Material, TubeSection

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather.analysis import validation as val

FOAM_YOUNGS_MODULUS = 2 * hw.foam_shear_modulus * (1 + 0.3)
CARBON_STRIP = dict(density=1.55e3, youngs_modulus=130e9, strength=1.4e9)
BOOM_SHEAR_MODULUS = 5e9
BOOM_STRENGTH = 0.6e9
FACTOR_OF_SAFETY = 1.5  # As CS 22.303 for full-size sailplanes
N_LIMIT_MIN = 5.3  # CS 22.337, Utility category: +5.3 up to the maneuvering speed (full-size rules, by analogy)
DEFLECTION_LIMIT = 0.05  # Of the half-span, at n = 1: more than this costs lift (dihedral grows) and looks wrong
OUTPUT_DIR = Path("build") / "structures"


##### Sections


@dataclass
class Spar:
    """A spar: its mass per length [kg/m], bending stiffness EI [N m^2], section modulus I / z_max
    [m^3], strength [Pa], and height [m] (what must fit in the foam)."""

    name: str
    mass_per_length: float
    EI: float
    section_modulus: float
    strength: float
    height: float


def tube_spar(outer_diameter, inner_diameter, mass_per_length=None) -> Spar:
    """A pultruded carbon tube. Mass from `CARBON_STRIP` density unless given; E and strength from
    hardware.py [PP]."""
    I = np.pi / 64 * (outer_diameter**4 - inner_diameter**4)
    area = np.pi / 4 * (outer_diameter**2 - inner_diameter**2)
    return Spar(
        name=f"tube {1e3 * outer_diameter:g}x{1e3 * inner_diameter:g} mm",
        mass_per_length=mass_per_length or CARBON_STRIP["density"] * area,
        EI=hw.spar_youngs_modulus * I,
        section_modulus=I / (outer_diameter / 2),
        strength=hw.spar_flexural_strength,
        height=outer_diameter,
    )


def strip_spar(height, thickness) -> Spar:
    """A pultruded carbon strip, standing on edge in the foam (its `height` vertical), so that it bends
    about its stiff axis; the foam keeps it from buckling sideways."""
    I = thickness * height**3 / 12
    return Spar(
        name=f"strip {1e3 * height:g}x{1e3 * thickness:g} mm",
        mass_per_length=CARBON_STRIP["density"] * height * thickness,
        EI=CARBON_STRIP["youngs_modulus"] * I,
        section_modulus=I / (height / 2),
        strength=CARBON_STRIP["strength"],
        height=height,
    )


def spar_options(params: dict) -> list:
    """The spars to compare: the design's (hardware.py) first, then the 2023 one (with its mass from
    [DPP]) and other stock carbon tubes and strips."""
    return [
        tube_spar(
            params["spar_diameter"],
            hw.spar_inner_diameter(params["spar_diameter"]),
            hw.spar_linear_density(params["spar_diameter"]),
        ),
        tube_spar(3e-3, 2e-3, 5.6e-3),
        tube_spar(3e-3, 1.5e-3),
        strip_spar(3e-3, 0.5e-3),
        strip_spar(5e-3, 0.5e-3),
    ]


def airfoil_section(airfoil: asb.Airfoil, n_points: int = 200) -> dict:
    """
    Section properties of a solid airfoil of unit chord (scale lengths by the chord c): 'area' (c^2),
    'I' (second moment about the horizontal axis through the centroid, c^4), 'z_max' (farthest fibre
    from that axis, c), 'x_centroid' (c), and 'J' (St. Venant torsion constant, c^4, of a thin solid
    section: (1/3) integral of t^3 dx, Roark's Formulas, 8th ed., Table 10.1).
    """
    x = np.cosspace(0, 1, n_points)
    if hasattr(airfoil, "to_airfoil"):
        airfoil = airfoil.to_airfoil()
    upper = np.interp(x, *airfoil.upper_coordinates()[::-1].T)
    lower = np.interp(x, *airfoil.lower_coordinates().T)
    t = np.maximum(upper - lower, 0)
    area = np.trapezoid(t, x)
    x_c = np.trapezoid(t * x, x) / area
    z_c = np.trapezoid((upper**2 - lower**2) / 2, x) / area
    I = np.trapezoid(((upper - z_c) ** 3 - (lower - z_c) ** 3) / 3, x)
    return dict(
        area=area,
        I=I,
        z_max=float(np.max(np.maximum(upper - z_c, z_c - lower))),
        x_centroid=x_c,
        J=np.trapezoid(t**3, x) / 3,
    )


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


##### Wing bending


def wing_bending(dsn: d.Design, loads: dict, load_factor: float, spar: Spar, n_stations: int = 201) -> dict:
    """
    Bending of the right half of the wing at `load_factor`, from the min-sink lift distribution
    (`loads`, LiftingLine at the spar axis) times the load factor, less the weight of the foam and the
    spar times the load factor.

    Returns arrays along the span 'y' (distance from the root along the surface) [m]: 'shear' [N],
    'bending_moment' [Nm], 'heave' [m], 'spar_stress' and 'foam_stress' [Pa], and scalars
    'tip_deflection' [m], 'spar_stress_max' and 'foam_stress_max' [Pa] (the foam's is highest just outboard of the spar end),
    'spar_end' [m], 'mass' of the spar in the whole wing [kg].
    """
    params = dsn.params
    half_span = params["span"] / 2
    spar_end = geo.spar_span_fraction * half_span
    y = np.unique(np.concatenate([np.linspace(0, half_span, n_stations), [spar_end]]))
    chord = params["wing_root_chord"] * geo.wing_chord_fraction(
        y / half_span, params["wing_taper"], params["wing_rounding"]
    )
    section = airfoil_section(geo.make_wing_airfoil(params))
    lift = np.interp(
        y,
        np.concatenate([[0], loads["distance_from_root"], [half_span]]),
        np.concatenate([[loads["lift_per_span"][0]], loads["lift_per_span"], [0]]),
    )
    has_spar = y <= spar_end
    EI_foam = FOAM_YOUNGS_MODULUS * section["I"] * chord**4
    EI_spar = np.where(has_spar, spar.EI, 0)
    EI = EI_foam + EI_spar
    beam = CantileverBeam(
        y=y,
        EI=EI,
        force_per_length=load_factor * lift,
        mass_per_length=params["foam_density"] * section["area"] * chord**2
        + np.where(has_spar, spar.mass_per_length, 0),
        load_factor=load_factor,
        g=hw.g,
    )
    M = np.abs(beam.bending_moment)
    spar_stress = M * EI_spar / EI / spar.section_modulus
    foam_stress = M * EI_foam / EI * section["z_max"] * chord / (section["I"] * chord**4)
    return dict(
        y=y,
        chord=chord,
        shear=beam.shear,
        bending_moment=beam.bending_moment,
        heave=beam.heave,
        spar_stress=spar_stress,
        foam_stress=foam_stress,
        tip_deflection=float(beam.heave[-1]),
        spar_stress_max=float(np.max(spar_stress)),
        foam_stress_max=float(np.max(foam_stress)),
        spar_end=spar_end,
        mass=2 * spar.mass_per_length * spar_end,
    )


def compare_spars(dsn: d.Design, loads: dict, n_limit: float) -> list:
    """
    For each of `spar_options(params)`: its mass in the whole wing [kg], tip deflection at n = 1 [m], spar
    and foam (outboard) stress margins at the ultimate load (n_limit times `FACTOR_OF_SAFETY`), as
    strength / stress - 1, and whether it fits at the spar end inside the foam cover of hardware.py.
    """
    params = dsn.params
    airfoil = geo.make_wing_airfoil(params)
    end_chord = params["wing_root_chord"] * geo.wing_chord_fraction(
        geo.spar_span_fraction, params["wing_taper"], params["wing_rounding"]
    )
    room = float(airfoil.local_thickness(geo.spar_x_over_c)) * end_chord - 2 * hw.spar_foam_cover
    out = []
    for spar in spar_options(params):
        one = wing_bending(dsn, loads, 1.0, spar)
        ult = wing_bending(dsn, loads, n_limit * FACTOR_OF_SAFETY, spar)
        out.append(
            dict(
                name=spar.name,
                mass=one["mass"],
                tip_deflection=one["tip_deflection"],
                tip_deflection_fraction=one["tip_deflection"] / (params["span"] / 2),
                spar_margin=spar.strength / ult["spar_stress_max"] - 1,
                foam_margin=hw.foam_compressive_strength / ult["foam_stress_max"] - 1,
                fits=spar.height <= room,
                room=room,
            )
        )
    return out


##### Tail boom


def tail_boom(dsn: d.Design, perf: dict, deflection: float = 20.0, speed_ratio: float = 2.0, margin: float = FACTOR_OF_SAFETY) -> dict:
    """
    The tail boom under the largest tail loads: full ruddervator throw (`deflection` [deg], of about
    20 available) as elevator and as rudder, at `speed_ratio` times the min-sink speed and the trim
    angle of attack there, times `margin`. Tail forces from AeroBuildup on the V-tail alone (no
    downwash, which would lower them).

    The boom is clamped at the trailing edge of the wing's root (the end of the wing mount), and tapers
    linearly from the nose to the tail (hardware.py). Returns the elevator case ('lift' [N], 'heave'
    at the tail [m], 'stress' at the clamp [Pa]), the rudder case ('side_force' [N], 'sideways'
    deflection [m], 'twist' of the tail [deg], 'torque' [Nm]), and the buckling and strength
    failure indices of `TubeSection` at the clamp.
    """
    params = dsn.params
    x_clamp = params["wing_root_chord"]
    x_tail = params["x_tail"]
    x_nose = params["x_nose"]
    ref = [x_clamp, 0, geo.boom_z]
    V = speed_ratio * perf["speed"]
    alpha = float(np.interp(speed_ratio, [1, *d.Settings().speed_ratios], [perf["alpha"], *perf["envelope_alphas"]]))
    op_point = asb.OperatingPoint(velocity=V, alpha=alpha)

    def tail_aero(controls):
        tail = asb.Airplane(wings=[dsn.vtail], xyz_ref=ref, s_ref=1, c_ref=1, b_ref=1)
        tail = tail.with_control_deflections(controls)
        return asb.AeroBuildup(tail, op_point, model_size="medium").run()

    elevator = tail_aero({"Elevator": deflection})
    rudder = tail_aero({"Rudder": deflection})
    Fz = margin * float(elevator["F_g"][2])  # Up: geometry axes have z up
    Fy = margin * float(rudder["F_g"][1])
    My = margin * float(elevator["M_g"][1])
    torque = margin * float(rudder["M_g"][0])
    arm = min(abs(My / Fz), x_tail - x_clamp) if Fz != 0 else x_tail - x_clamp

    x = np.linspace(x_clamp, x_tail, 101)
    s = (x - x_nose) / (x_tail - x_nose)
    D_out = hw.boom_outer_diameter_front + s * (hw.boom_outer_diameter_rear - hw.boom_outer_diameter_front)
    D_in = hw.boom_inner_diameter_front + s * (hw.boom_inner_diameter_rear - hw.boom_inner_diameter_front)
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
        heave=float(up.heave[-1]),
        side_force=Fy,
        sideways=float(side.heave[-1]),
        torque=torque,
        twist=float(side.twist[-1]),
        bending_moment=M_root,
        stress=float(tube.get_stresses(bending_moment=M_root)["axial"]),
        failure_indices={k: float(v) for k, v in failure.items()},
        x=x,
        heave_line=up.heave,
        sideways_line=side.heave,
        twist_line=side.twist,
    )


##### Wing torsion


def wing_stiffness(dsn: d.Design, wing: asb.Wing, spar: Spar = None) -> dict:
    """
    Stiffness and mass of `wing` (a subdivision of the design's wing) at each of its cross-sections:
    'EI', 'GJ' [N m^2], 'mass_per_length' [kg/m], and 'mass_x_over_c', the chordwise center of mass
    of the whole half-wing [-]. GJ is the foam's (hw.foam_shear_modulus times the thin-section J of
    `airfoil_section`) plus the spar tube's (2 I times `BOOM_SHEAR_MODULUS`, since it is also
    unidirectional carbon).
    """
    params = dsn.params
    spar = spar or spar_options(params)[0]
    section = airfoil_section(geo.make_wing_airfoil(params))
    half_span = params["span"] / 2
    eta = np.array([xs.xyz_le[1] for xs in wing.xsecs]) / (half_span * np.cosd(params["wing_dihedral"]))
    chord = np.array([xs.chord for xs in wing.xsecs])
    has_spar = eta <= geo.spar_span_fraction + 1e-9
    spar_GJ = BOOM_SHEAR_MODULUS * 2 * spar.EI / hw.spar_youngs_modulus
    foam_m = params["foam_density"] * section["area"] * chord**2
    spar_m = np.where(has_spar, spar.mass_per_length, 0)
    mass = foam_m + spar_m
    return dict(
        eta=eta,
        EI=FOAM_YOUNGS_MODULUS * section["I"] * chord**4 + np.where(has_spar, spar.EI, 0),
        GJ=hw.foam_shear_modulus * section["J"] * chord**4 + np.where(has_spar, spar_GJ, 0),
        mass_per_length=mass,
        mass_x_over_c=float(
            np.sum(foam_m * section["x_centroid"] + spar_m * geo.spar_x_over_c) / np.sum(mass)
        ),
    )


def wing_aeroelasticity(dsn: d.Design, condition: dict) -> dict:
    """
    Divergence and flutter speeds [m/s] of the wing from `asb.AeroelasticAnalysis` (vortex lattice;
    beam on the spar axis at `geometry.spar_x_over_c`; V-tail rigid), and a strip-theory check of
    divergence for a uniform wing with the mean GJ: q_D = pi^2 GJ / (4 L^2 e c a), with e the distance
    from the quarter chord to the elastic axis (Bisplinghoff, Ashley and Halfman, 1955, Sec. 8-1).
    """
    airplane, op_point = val.trimmed(dsn, condition)
    wing = airplane.wings[0].subdivide_sections(2)
    airplane = airplane.copy()
    airplane.wings = [wing, *airplane.wings[1:]]
    k = wing_stiffness(dsn, wing)
    analysis = asb.AeroelasticAnalysis(
        airplane=airplane,
        op_point=op_point,
        EI=k["EI"],
        GJ=k["GJ"],
        axis_x_over_c=geo.spar_x_over_c,
        mass_per_length=k["mass_per_length"],
        mass_x_over_c=k["mass_x_over_c"],
        spanwise_resolution=16,
        chordwise_resolution=6,
    )
    aero = analysis.run()
    divergence = analysis.get_divergence_speed()
    flutter = analysis.get_flutter_speed()

    params = dsn.params
    L = params["span"] / 2
    c = dsn.wing.mean_aerodynamic_chord()
    e = (geo.spar_x_over_c - 0.25) * c
    a = 2 * np.pi * dsn.wing.aspect_ratio() / (2 + (dsn.wing.aspect_ratio() ** 2 + 4) ** 0.5)
    GJ_mean = float(np.mean(k["GJ"]))
    q_D = np.pi**2 * GJ_mean / (4 * L**2 * e * c * a)
    return dict(
        divergence_speed=float(divergence),
        flutter_speed=float(flutter),
        divergence_speed_strip=float((2 * q_D / 1.225) ** 0.5),
        tip_twist=float(np.asarray(aero["twist"])[-1]),
        GJ_root=float(k["GJ"][0]),
        GJ_mean=GJ_mean,
        mass_x_over_c=k["mass_x_over_c"],
    )


##### Report


def plot_wing_bending(cases: dict, path: Path, spar_name: str, show: bool = False):
    """Stacked panels along the half-span: shear, bending moment, stress of spar and foam over their
    strength, and deflection, at n = 1 (blue) and at the ultimate load (red)."""
    fig, ax = plt.subplots(4, 1, figsize=(7, 9), sharex=True)
    colors = dict(one=val.COLORS["min_sink"], ultimate=val.COLORS["limit"])
    for name, (label, r) in cases.items():
        c = colors[name]
        y = 1e3 * r["y"]
        ax[0].plot(y, r["shear"], color=c)
        ax[1].plot(y, 1e3 * r["bending_moment"], color=c)
        has_spar = r["y"] <= r["spar_end"]
        ax[2].plot(y[has_spar], r["spar_stress"][has_spar] / hw.spar_flexural_strength, color=c)
        ax[2].plot(y, r["foam_stress"] / hw.foam_compressive_strength, ":", color=c)
        ax[3].plot(y, 1e3 * r["heave"], color=c)
        ax[1].annotate(label, (y[5], 1e3 * r["bending_moment"][5]), xytext=(8, 4), textcoords="offset points", color=c, va="bottom")
    for a in ax:
        a.axvline(1e3 * r["spar_end"], color=val.COLORS["context"], linewidth=0.8, linestyle="--")
    ax[0].text(1e3 * r["spar_end"], 0.5 * ax[0].get_ylim()[1], " spar end", color=val.COLORS["context"], va="bottom", fontsize=9)
    ax[2].axhline(1, color=val.COLORS["context"], linewidth=1)
    ax[2].text(0.02, 0.85, "solid: spar; dotted: foam", color=val.COLORS["context"], transform=ax[2].transAxes)
    ax[0].set_ylabel("Shear [N]")
    ax[1].set_ylabel("Bending moment [N mm]")
    ax[2].set_ylabel("Stress / strength [-]")
    ax[3].set_ylabel("Deflection [mm]")
    ax[3].set_xlabel("Distance from the root along the span [mm]")
    ax[3].set_xlim(0, y[-1])
    fig.suptitle(f"Wing bending, {spar_name} spar")
    p.show_plot(None, savefig=str(path), show=show, rotate_axis_labels=False)
    plt.close(fig)


def main(path: str = "designs/design_2023.json"):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    params = d.load_params(path)
    dsn, perf, conditions = val.flight_conditions(params)
    loads = val.spanwise_loads(dsn, conditions["min_sink"])
    n = limit_load_factor(perf, loads)
    n_ult = n["n_limit"] * FACTOR_OF_SAFETY
    spar = spar_options(params)[0]
    one = wing_bending(dsn, loads, 1.0, spar)
    ult = wing_bending(dsn, loads, n_ult, spar)
    plot_wing_bending(
        dict(one=("n = 1", one), ultimate=(f"n = {n_ult:.1f} (ultimate)", ult)), OUTPUT_DIR / "wing_bending.png", spar.name
    )
    spars = compare_spars(dsn, loads, n["n_limit"])
    boom = tail_boom(dsn, perf)
    ae = wing_aeroelasticity(dsn, conditions["min_sink"])

    # The fastest speed at which a full-stall pull-up stays within the ultimate load of spar and foam
    n_spar = n_ult * (1 + min(spars[0]["spar_margin"], spars[0]["foam_margin"]))
    maneuvering_speed = perf["speed"] * (n_spar / (n["CL_max"] / perf["CL"])) ** 0.5

    r = [f"Design {path}: {1e3 * perf['mass']:.1f} g, min sink at {perf['speed']:.2f} m/s, CL {perf['CL']:.3f}"]
    r += [
        "",
        f"Load factor at {n['speed']:.1f} m/s (2x min sink): stall limit {n['n_stall']:.2f} (wing CL_max {n['CL_max']:.2f}), "
        f"3 m/s sharp gust {n['n_gust']:.2f}; limit n = {n['n_limit']:.2f}, ultimate (x{FACTOR_OF_SAFETY}) {n_ult:.2f}",
        f"Wing loading {n['wing_loading']:.2f} N/m^2, lift slope {n['lift_slope']:.2f} /rad",
        "",
        f"Wing, {spar.name} spar: root bending moment {1e3 * one['bending_moment'][0]:.1f} N mm at n = 1; tip deflection "
        f"{1e3 * one['tip_deflection']:.1f} mm at n = 1, {1e3 * ult['tip_deflection']:.0f} mm at ultimate",
        f"  spar stress at ultimate {ult['spar_stress_max'] / 1e6:.0f} MPa of {spar.strength / 1e6:.0f}; foam stress (highest just outboard of the spar) "
        f"{ult['foam_stress_max'] / 1e6:.3f} MPa of {hw.foam_compressive_strength / 1e6:.2f}",
        f"  Full-stall pull-up within the wing's ultimate strength up to {maneuvering_speed:.1f} m/s",
        "",
        f"Spar options (deflection limit {100 * DEFLECTION_LIMIT:.0f}% of the half-span at n = 1; room at the spar end {1e3 * spars[0]['room']:.2f} mm):",
        f"{'':22s}{'mass [g]':>9s}{'tip @n=1':>10s}{'spar margin':>13s}{'foam margin':>13s}{'fits':>6s}",
    ]
    for s in spars:
        r.append(
            f"{s['name']:22s}{1e3 * s['mass']:9.2f}{100 * s['tip_deflection_fraction']:9.1f}%{s['spar_margin']:+13.2f}{s['foam_margin']:+13.2f}{'yes' if s['fits'] else 'no':>6s}"
        )
    ok = [s for s in spars if s["spar_margin"] > 0 and s["foam_margin"] > 0 and s["tip_deflection_fraction"] < DEFLECTION_LIMIT and s["fits"]]
    r.append(f"Lightest with margin, stiff enough, and fitting: {min(ok, key=lambda s: s['mass'])['name'] if ok else 'none'}")
    r += [
        "",
        f"Tail boom at {boom['speed']:.1f} m/s, full 20 deg ruddervator, x{FACTOR_OF_SAFETY}: elevator lift {boom['lift']:.3f} N, "
        f"tail moves {1e3 * boom['heave']:.1f} mm; rudder side force {boom['side_force']:.3f} N, sideways {1e3 * boom['sideways']:.1f} mm, "
        f"torque {1e3 * boom['torque']:.2f} N mm, twist {boom['twist']:.2f} deg",
        f"  root stress {boom['stress'] / 1e6:.0f} MPa; failure indices "
        + ", ".join(f"{k} {v:.3f}" for k, v in boom["failure_indices"].items()),
        "",
        f"Wing torsion: GJ root {ae['GJ_root']:.3f}, mean {ae['GJ_mean']:.3f} N m^2; mass centre at {ae['mass_x_over_c']:.2f} c",
        f"  divergence {ae['divergence_speed']:.1f} m/s (unswept uniform strip theory, without the bend-twist relief of the aft-swept spar axis: {ae['divergence_speed_strip']:.1f}), flutter {ae['flutter_speed']:.1f} m/s, "
        f"tip twist at min sink {ae['tip_twist']:+.3f} deg",
        "",
        "Margins (strength / load - 1, or speed / fastest flight - 1):",
        f"  spar bending, ultimate n = {n_ult:.1f}       {spars[0]['spar_margin']:+.2f}",
        f"  foam, ultimate                          {spars[0]['foam_margin']:+.2f}",
        f"  tip deflection at n = 1, limit 5%       {DEFLECTION_LIMIT / spars[0]['tip_deflection_fraction'] - 1:+.2f}",
        f"  boom strength                           {1 / boom['failure_indices']['axial_strength'] - 1:+.2f}",
        f"  boom buckling                           {1 / boom['failure_indices']['buckling'] - 1:+.2f}",
        f"  divergence vs 15 m/s dive               {ae['divergence_speed'] / 15 - 1:+.2f}",
        f"  flutter vs 15 m/s dive                  {ae['flutter_speed'] / 15 - 1:+.2f}",
    ]
    text = "\n".join(r)
    (OUTPUT_DIR / "structures.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
