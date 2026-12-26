"""
Structural checks of Feather: the wing spar and its foam, the choice of spar, the tail boom, and the
wing's torsional aeroelasticity (divergence and flutter).

Loads come from `feather.analysis.validation`: the trimmed flight conditions of `design.analyze`, and
the spanwise lift of LiftingLine at minimum sink, scaled to a load factor. The beams follow
Euler-Bernoulli bending and St. Venant torsion (`aerosandbox.structures.CantileverBeam`).

The wing is a composite beam: the carbon spar from the root to `geometry.spar_span_fraction` of the
half-span, and the wing's own structure, as `params["wing_construction"]` says (`wing_sections`): a foam
core everywhere, or a built-up wing's D-tube of balsa sheet. Each carries bending in proportion to its EI,
except the D-tube, whose thin sheet buckles between the ribs long before the ultimate load: there the spar
carries it all. Outboard of the spar, the wing's own structure carries all of it.

Run as `python -m feather.analysis.structures [path/to/design.json]`; the figure and a text report,
with the table of margins, go to build/structures/.

Numbers that hardware.py does not give, all estimates:
    Foam's E             E = 2 G (1 + nu) of an isotropic foam, with nu = 0.3, for cast foam and EPS alike.
                         Gibson and Ashby, "Cellular Solids", 2nd ed., 1997, Ch. 5, give E ~ 6 MPa at
                         32 kg/m^3 for rigid polyurethane.
    CARBON_STRIP         Pultruded unidirectional carbon strip: 1.55 g/cm^3, E 130 GPa, strength 1.4 GPa.
    BOOM_SHEAR_MODULUS   In-plane shear modulus of unidirectional or mostly 0-degree carbon, G12: 4.47 GPa
                         for T300/QY8911 (Polymers 16, 2918, 2024, Table 1; PMC11511394), as for the
                         pultruded spar tube; Daniel and Ishai (2006, Table 2.1) give about 5 for AS4.
    eps_shear_modulus    Of EPS: 1.82, 2.27 and 2.73 MPa at 15, 17.5 and 20 kg/m^3 (EN 13163
                         characteristic values; EOTA TR019, Annex E.3.1.1, p. 57), fitted by a power law.
                         Its compressive strength is the class number (EPS60 is 60 kPa at 10% strain).
    BALSA_SHEAR_MODULUS  In-plane shear modulus of the D-tube's 1/32 in sheet: the Wood Handbook's ratios
                         G_LT / E_L = 0.037 and G_LR / E_L = 0.054 with E_L = 2.65 GPa give 98 and 143 MPa
                         (Ramos, M.Sc. thesis, IST Lisbon, Table 5.2, after Wood Handbook Table 5-1);
                         lighter sheet is less stiff, so 80 MPa.
    The covering's stiffness is left out: no source gives tissue's or Polyspan's, and film on a frame
    carries shear only in tension (hardware [MMM]). So a foam core's GJ here is a lower bound.
    BOOM_STRENGTH        Axial strength allowed in the wrapped high-modulus boom: 0.6 GPa, about half of
                         a pultruded tube's, since high-modulus fibre is weaker and wrapping adds seams.
"""

import copy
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
from feather.analysis import performance as pf
from feather.analysis import validation as val

CARBON_STRIP = dict(density=1.55e3, youngs_modulus=130e9, strength=1.4e9)
BOOM_SHEAR_MODULUS = 4.5e9
BALSA_SHEAR_MODULUS = 80e6
BALSA_YOUNGS_MODULUS = BALSA_SHEAR_MODULUS / 0.037  # Along the grain, by the Wood Handbook's ratio


def eps_shear_modulus(density):
    return 1.82e6 * (density / 15) ** 1.4


def eps_compressive_strength(density):
    return 60e3 * (density / 15) ** 1.8
BOOM_STRENGTH = 0.6e9
FACTOR_OF_SAFETY = 1.5  # As CS 22.303 for full-size sailplanes
N_LIMIT_MIN = 5.3  # CS 22.337, Utility category: +5.3 up to the maneuvering speed (full-size rules, by analogy)
DEFLECTION_LIMIT = 0.05  # Of the half-span, at n = 1: more than this costs lift (dihedral grows) and looks wrong
OUTPUT_DIR = Path("build") / "structures"
STRUCTURE_NAMES = dict(cast_foam="foam", foam_core="foam", built_up="D-tube")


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
        z_centroid=z_c,
        J=np.trapezoid(t**3, x) / 3,
    )


def shell_section(airfoil: asb.Airfoil, x_end: float = 1.0, n_points: int = 200) -> dict:
    """
    A thin shell on both surfaces of an airfoil of unit chord, from the leading edge to `x_end`, closed
    there by a straight web (at the trailing edge, `x_end` = 1, by the surfaces themselves): 'perimeter'
    (the surfaces' arc, c), 'web' (its height, c), 'area' (enclosed, c^2), 'x_centroid' (of the arc and
    the web, c), and 'I' (the integral of z^2 over the arc and the web, about the solid section's
    centroid, c^3; times a sheet's thickness, its second moment). As a closed cell of sheet of thickness
    t, its torsional stiffness is Bredt and Batho's, GJ = 4 area^2 G t / (perimeter + web).
    """
    x = np.cosspace(0, x_end, n_points)
    if hasattr(airfoil, "to_airfoil"):
        airfoil = airfoil.to_airfoil()
    upper = np.interp(x, *airfoil.upper_coordinates()[::-1].T)
    lower = np.interp(x, *airfoil.lower_coordinates().T)
    z_c = airfoil_section(airfoil)["z_centroid"]
    ds_upper = np.hypot(np.diff(x), np.diff(upper))
    ds_lower = np.hypot(np.diff(x), np.diff(lower))
    x_mid = (x[1:] + x[:-1]) / 2
    z_upper = (upper[1:] + upper[:-1]) / 2 - z_c
    z_lower = (lower[1:] + lower[:-1]) / 2 - z_c
    perimeter = np.sum(ds_upper + ds_lower)
    web = float(upper[-1] - lower[-1]) if x_end < 1 else 0.0
    I_web = ((upper[-1] - z_c) ** 3 - (lower[-1] - z_c) ** 3) / 3 if x_end < 1 else 0.0
    return dict(
        perimeter=perimeter,
        web=web,
        area=np.trapezoid(upper - lower, x),
        x_centroid=(np.sum(x_mid * (ds_upper + ds_lower)) + x_end * web) / (perimeter + web),
        I=np.sum(z_upper**2 * ds_upper + z_lower**2 * ds_lower) + I_web,
    )


def wing_sections(params: dict, chord, has_spar, spar: Spar) -> dict:
    """
    The wing's cross-sections of chord `chord` [m] (an array along the span), as built
    (`params["wing_construction"]`, see `hardware.WING_CONSTRUCTIONS`), with the spar where `has_spar`:

    - cast_foam: a solid section of the cast foam (hardware.foam_shear_modulus);
    - foam_core: a solid section of EPS (`eps_shear_modulus`), with its covering and trailing-edge strip;
    - built_up: the D-tube, a closed cell of balsa sheet to the spar (`shell_section`), with the ribs,
      the strips and the film. In bending, its sheet (about 1 MPa to buckle, 0.8 mm over the 50 mm
      between ribs, as an orthotropic plate) gives way long before the ultimate load, so it shares none of
      it with the spar; outboard of the spar it carries all of it.

    Returns arrays 'EI' and 'GJ' [N m^2] of the whole section, 'EI_shared' [N m^2] (that of the wing's own
    structure, which shares the ultimate load with the spar), 'mass_per_length' [kg/m], and the chordwise
    mass centre of the whole half-wing, 'mass_x_over_c' [-]; and, for the stress in the wing's own
    structure, its 'E' and 'strength' [Pa] and its farthest fibre 'z_max' [m].
    """
    construction = params["wing_construction"]
    airfoil = geo.make_wing_airfoil(params)
    solid = airfoil_section(airfoil)
    skin = shell_section(airfoil)
    ones = np.ones_like(chord)
    spar_EI = np.where(has_spar, spar.EI, 0)
    spar_GJ = np.where(has_spar, BOOM_SHEAR_MODULUS * 2 * spar.EI / hw.spar_youngs_modulus, 0)
    parts = [(np.where(has_spar, spar.mass_per_length, 0), geo.spar_x_over_c)]  # Mass per length, x / c
    if construction in ("cast_foam", "foam_core"):
        rho = params["foam_density"]
        if construction == "cast_foam":
            G, strength = hw.foam_shear_modulus, hw.foam_compressive_strength
        else:
            G, strength = eps_shear_modulus(rho), eps_compressive_strength(rho)
            parts += [
                (hw.tissue_areal_density * skin["perimeter"] * chord, skin["x_centroid"]),
                (hw.balsa_density * hw.trailing_edge_strip_area * ones, 1.0),
            ]
        E = 2 * G * (1 + 0.3)
        EI = EI_shared = E * solid["I"] * chord**4
        GJ = G * solid["J"] * chord**4
        parts.append((rho * solid["area"] * chord**2, solid["x_centroid"]))
    elif construction == "built_up":
        E, strength = BALSA_YOUNGS_MODULUS, np.nan  # The sheet's strength: not checked (see above)
        dtube = shell_section(airfoil, geo.spar_x_over_c)
        t = hw.dtube_sheet_thickness
        EI = E * t * dtube["I"] * chord**3
        EI_shared = np.where(has_spar, 0, EI)
        GJ = 4 * (dtube["area"] * chord**2) ** 2 * BALSA_SHEAR_MODULUS * t / ((dtube["perimeter"] + dtube["web"]) * chord)
        parts += [
            (hw.balsa_density * t * (dtube["perimeter"] + dtube["web"]) * chord, dtube["x_centroid"]),
            (hw.balsa_density * hw.rib_thickness / hw.rib_spacing * solid["area"] * chord**2, solid["x_centroid"]),
            (hw.balsa_density * hw.leading_edge_strip_area * ones, 0.0),
            (hw.balsa_density * hw.trailing_edge_strip_area * ones, 1.0),
            (hw.film_areal_density * skin["perimeter"] * chord, skin["x_centroid"]),
        ]
    else:
        raise ValueError(f"Unknown wing construction {construction!r}")
    mass = sum(m for m, _ in parts)
    return dict(
        EI=EI + spar_EI,
        EI_shared=EI_shared,
        GJ=GJ + spar_GJ,
        mass_per_length=mass,
        mass_x_over_c=float(sum(np.sum(m * x) for m, x in parts) / np.sum(mass)),
        E=E,
        strength=strength,
        z_max=solid["z_max"] * chord,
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
    (`loads`, LiftingLine at the spar axis) times the load factor, less the weight of the wing's structure
    times the load factor (`wing_sections`).

    Returns arrays along the span 'y' (distance from the root along the surface) [m]: 'shear' [N],
    'bending_moment' [Nm], 'heave' [m], 'spar_stress' and 'wing_stress' (in the wing's own structure,
    `structure`) [Pa], and scalars 'tip_deflection' [m], 'spar_stress_max' and 'wing_stress_max' [Pa]
    (a foam's is highest just outboard of the spar end), 'wing_strength' [Pa] (nan: not checked),
    'spar_end' [m], 'mass' of the spar in the whole wing [kg].
    """
    params = dsn.params
    half_span = params["span"] / 2
    spar_end = geo.spar_span_fraction * half_span
    y = np.unique(np.concatenate([np.linspace(0, half_span, n_stations), [spar_end]]))
    chord = params["wing_root_chord"] * geo.wing_chord_fraction(
        y / half_span, params["wing_taper"], params["wing_rounding"]
    )
    lift = np.interp(
        y,
        np.concatenate([[0], loads["distance_from_root"], [half_span]]),
        np.concatenate([[loads["lift_per_span"][0]], loads["lift_per_span"], [0]]),
    )
    has_spar = y <= spar_end
    s = wing_sections(params, chord, has_spar, spar)
    beam = CantileverBeam(
        y=y,
        EI=s["EI"],
        force_per_length=load_factor * lift,
        mass_per_length=s["mass_per_length"],
        load_factor=load_factor,
        g=hw.g,
    )
    M = np.abs(beam.bending_moment)
    EI_spar = np.where(has_spar, spar.EI, 0)
    shared = EI_spar + s["EI_shared"]  # What carries the bending moment
    spar_stress = M * EI_spar / shared / spar.section_modulus
    wing_stress = M * s["E"] * s["z_max"] / shared
    return dict(
        y=y,
        chord=chord,
        shear=beam.shear,
        bending_moment=beam.bending_moment,
        heave=beam.heave,
        spar_stress=spar_stress,
        wing_stress=wing_stress,
        structure=STRUCTURE_NAMES[params["wing_construction"]],
        tip_deflection=float(beam.heave[-1]),
        spar_stress_max=float(np.max(spar_stress)),
        wing_stress_max=float(np.max(wing_stress)),
        wing_strength=s["strength"],
        spar_end=spar_end,
        mass=2 * spar.mass_per_length * spar_end,
    )


def compare_spars(dsn: d.Design, loads: dict, n_limit: float) -> list:
    """
    For each of `spar_options(params)`: its mass in the whole wing [kg], tip deflection at n = 1 [m], the
    stress margins of the spar and of the wing's own structure at the ultimate load (n_limit times
    `FACTOR_OF_SAFETY`), as strength / stress - 1 (nan: not checked), and whether it fits at the spar end
    inside the foam cover of hardware.py.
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
                wing_margin=ult["wing_strength"] / ult["wing_stress_max"] - 1,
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
    Stiffness and mass of `wing` (a subdivision of the design's wing) at each of its cross-sections, from
    `wing_sections`: 'eta' (fraction of the half-span), 'EI', 'GJ' [N m^2], 'mass_per_length' [kg/m], and
    'mass_x_over_c', the chordwise center of mass of the whole half-wing [-].
    """
    params = dsn.params
    spar = spar or spar_options(params)[0]
    half_span = params["span"] / 2
    eta = np.array([xs.xyz_le[1] for xs in wing.xsecs]) / (half_span * np.cosd(params["wing_dihedral"]))
    chord = np.array([xs.chord for xs in wing.xsecs])
    has_spar = eta <= geo.spar_span_fraction + 1e-9
    s = wing_sections(params, chord, has_spar, spar)
    return dict(
        eta=eta,
        EI=s["EI"],
        GJ=s["GJ"],
        mass_per_length=s["mass_per_length"],
        mass_x_over_c=s["mass_x_over_c"],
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
        eta=k["eta"] / k["eta"][-1],
        twist=np.asarray(aero["twist"], dtype=float),
        GJ_root=float(k["GJ"][0]),
        GJ_mean=GJ_mean,
        mass_x_over_c=k["mass_x_over_c"],
    )


def twist_cost(dsn: d.Design, perf: dict, ae: dict) -> dict:
    """
    The min sink of `dsn` with its wing twisted as `wing_aeroelasticity` (`ae`) finds it at min sink,
    against the rigid wing's, both from `performance.glide` over speeds around `perf`'s min-sink speed
    (the twist grows with the dynamic pressure, but changes little over these). Returns 'rigid' and
    'flexible' min sink [m/s], and the 'cost' as a fraction of the rigid one.
    """
    speeds = perf["speed"] * np.linspace(0.8, 1.2, 9)
    twisted = copy.deepcopy(dsn)
    for eta, xs in zip(geo.wing_stations(dsn.params), twisted.wing.xsecs):
        xs.twist = xs.twist + float(np.interp(eta, ae["eta"], ae["twist"]))
    rigid = float(np.nanmin(pf.glide(dsn, speeds)["sink_rate"]))
    flexible = float(np.nanmin(pf.glide(twisted, speeds)["sink_rate"]))
    return dict(rigid=rigid, flexible=flexible, cost=flexible / rigid - 1)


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
        ax[2].plot(y, r["wing_stress"] / r["wing_strength"], ":", color=c)
        ax[3].plot(y, 1e3 * r["heave"], color=c)
        ax[1].annotate(label, (y[5], 1e3 * r["bending_moment"][5]), xytext=(8, 4), textcoords="offset points", color=c, va="bottom")
    for a in ax:
        a.axvline(1e3 * r["spar_end"], color=val.COLORS["context"], linewidth=0.8, linestyle="--")
    ax[0].text(1e3 * r["spar_end"], 0.5 * ax[0].get_ylim()[1], " spar end", color=val.COLORS["context"], va="bottom", fontsize=9)
    ax[2].axhline(1, color=val.COLORS["context"], linewidth=1)
    note = "solid: spar" + ("" if np.isnan(r["wing_strength"]) else f"; dotted: {r['structure']}")
    ax[2].text(0.02, 0.85, note, color=val.COLORS["context"], transform=ax[2].transAxes)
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
    twist = twist_cost(dsn, perf, ae)
    structure = ult["structure"]

    # The fastest speed at which a full-stall pull-up stays within the ultimate load of the wing
    n_spar = n_ult * (1 + np.nanmin([spars[0]["spar_margin"], spars[0]["wing_margin"]]))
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
        f"  spar stress at ultimate {ult['spar_stress_max'] / 1e6:.0f} MPa of {spar.strength / 1e6:.0f}; "
        + (
            f"{structure} stress (highest just outboard of the spar) {ult['wing_stress_max'] / 1e6:.3f} MPa "
            f"of {ult['wing_strength'] / 1e6:.2f}"
            if not np.isnan(ult["wing_strength"])
            else f"the {structure} is left to buckle: the spar carries it all"
        ),
        f"  Full-stall pull-up within the wing's ultimate strength up to {maneuvering_speed:.1f} m/s",
        "",
        f"Spar options (deflection limit {100 * DEFLECTION_LIMIT:.0f}% of the half-span at n = 1; room at the spar end {1e3 * spars[0]['room']:.2f} mm):",
        f"{'':22s}{'mass [g]':>9s}{'tip @n=1':>10s}{'spar margin':>13s}{structure + ' margin':>13s}{'fits':>6s}",
    ]
    for s in spars:
        r.append(
            f"{s['name']:22s}{1e3 * s['mass']:9.2f}{100 * s['tip_deflection_fraction']:9.1f}%{s['spar_margin']:+13.2f}{s['wing_margin']:+13.2f}{'yes' if s['fits'] else 'no':>6s}"
        )
    ok = [
        s
        for s in spars
        if s["spar_margin"] > 0
        and not s["wing_margin"] <= 0  # nan: not checked
        and s["tip_deflection_fraction"] < DEFLECTION_LIMIT
        and s["fits"]
    ]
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
        f"  min sink {twist['rigid']:.4f} m/s rigid, {twist['flexible']:.4f} m/s so twisted: the twist costs "
        f"{twist['cost']:+.1%}",
        "",
        "Margins (strength / load - 1, or speed / fastest flight - 1):",
        f"  spar bending, ultimate n = {n_ult:.1f}       {spars[0]['spar_margin']:+.2f}",
        f"  {structure + ', ultimate':38s}  {spars[0]['wing_margin']:+.2f}",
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
