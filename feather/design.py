"""
The design problem of Feather: minimum still-air sink rate, for an airplane that still flies well.

`optimize()` finds the design; `analyze()` finds the performance of a given design. Both solve the
same equations: the airplane glides, trimmed by its ruddervators, at its minimum-sink speed, at
off-design speeds, and in a banked turn.

The design must, besides (see `Settings` for the numbers):
- glide with L/D >= 6 from just below its minimum-sink speed to twice that speed, trimmed by the
  ruddervators alone, within a part of their throw that leaves the rest for maneuvering;
- turn at a thermalling bank angle with the ruddervators alone (it has no ailerons);
- climb on its motor, which is fixed (`feather.propulsion`), at least as fast as CS-22 asks of
  powered sailplanes;
- be stable: a static margin, more up-elevator the slower it flies, a damped Dutch roll, and a
  spiral mode that diverges slowly if at all; and statically stable up to its dive speed, with the
  boom's flex;
- be strong and stiff enough (`feather.structure`): the spar, the D-tube or the foam, the tail
  panels and the boom are sized inside the optimization, each no thinner than the thinnest stock;
- be buildable: the spar fits inside the wing, and a foam wing's tip is not too thin;
- stay where NeuralFoil is trustworthy.

Every flight condition sees the wing as it deforms there: bent by its 1 g load and twisted by its
pitching moment and lift (`feather.structure`).

A small penalty on ballast and on thin wing tips expresses a minor preference for ease of build.
"""

import copy
import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp

import neuralfoil

from feather import blades
from feather import constructions
from feather import geometry as geo
from feather import handling
from feather import hardware as hw
from feather import mass as mass_model
from feather import propulsion
from feather import structure
from feather import transition


def kulfan_parameters(airfoil_name: str) -> dict:
    """The Kulfan parameters of a known airfoil, keyed as in `feather.geometry`."""
    airfoil = asb.KulfanAirfoil(airfoil_name)
    return dict(
        wing_airfoil_upper_weights=[float(w) for w in airfoil.upper_weights],
        wing_airfoil_lower_weights=[float(w) for w in airfoil.lower_weights],
        wing_airfoil_leading_edge_weight=float(airfoil.leading_edge_weight),
        wing_airfoil_TE_thickness=float(airfoil.TE_thickness),
    )


# The 2023 design's tail adapter, sized as `structure.vtail_adapter_margins` asks at its dive speed (designs/
# design_2023.json)
VTAIL_ADAPTER_2023 = dict(vtail_adapter_wall=0.4e-3, vtail_tab_depth=5.1e-3)

### The 2023 design: the solution of the 2023 optimization, exported to XFLR5 then, and moved
# to this datum (the root leading edge of the wing). Its planform, as it was defined then and built: a straight
# trailing edge, the chord a straight taper plus an elliptic term that rounds the tip (`geometry.migrate_planform`
# gives it exactly, with the spar at 30% of every chord as the 2023 model had it).
DESIGN_2023 = geo.migrate_planform(dict(
    span=1.0,
    wing_root_chord=0.19622,
    wing_taper=0.4,
    wing_rounding=0.47,
    wing_dihedral=11.0,
    **kulfan_parameters("ag13"),
    **geo.vtail_from_2023_scaled(1.0, geo.vtail_aspect_ratio_2023),
    vtail_adapter_wall=VTAIL_ADAPTER_2023["vtail_adapter_wall"],
    vtail_tab_depth=VTAIL_ADAPTER_2023["vtail_tab_depth"],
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
    # The 2023 design's 3 x 2 mm tube, to 80% of the half-span
    # A 3 x 2 mm tube to 0.8 of the half-span, here to the station nearest it (0.809)
    spar_diameters=[3e-3 if eta <= 0.81 else 0.0 for eta in geo.wing_stations({})],
    dtube_thickness=hw.dtube_thickness_min,  # Not built up
    vtail_sheet_thickness=hw.vtail_sheet_thickness,  # Printed, so not used
    boom_scale=1.0,  # The tube on hand
))


@dataclass
class Design:
    params: dict
    airplane: asb.Airplane
    mass_props: dict  # Of each part
    mass_props_TOGW: asb.MassProperties  # Of the whole airplane
    air_sections: list | None = None  # The airfoil the air sees at each of the wing's stations (`air_sections`)

    @property
    def wing(self) -> asb.Wing:
        return self.airplane.wings[0]

    @property
    def vtail(self) -> asb.Wing:
        return self.airplane.wings[1]


def is_2026_construction(params: dict) -> bool:
    """Whether the wing is built as one of `feather.constructions`' (A, A', H, B', B), not an earlier one."""
    return params["wing_construction"] in constructions.CONSTRUCTIONS


def wing_structure_of(params: dict) -> dict:
    """The wing's structure: `constructions.wing_structure` for the constructions of 2026-12-27, else `structure.wing`."""
    return constructions.wing_structure(params) if is_2026_construction(params) else structure.wing(params)


def air_sections(params: dict, chords=None):
    """
    The airfoil the air sees at each of the wing's stations, of the station's airfoil (`geometry.wing_airfoil_at`) at
    its chord: as built, an open bottom or films sagging between ribs (`constructions.air_section`); None for the
    earlier constructions, whose air sees the airfoil itself. With `chords`, the mean chord's airfoil
    (`mean_chord_airfoil`) at each of them.
    """
    if not is_2026_construction(params):
        return None
    sv, cv = constructions.settings_of(params), constructions.variables_of(params)
    if chords is not None:
        airfoil = geo.wing_airfoil_at(params, geo.wing_centroid_eta(params))
        return [constructions.air_section(airfoil, c, sv, cv, params["spar_x_over_c"]) for c in chords]
    airfoils = geo.wing_airfoil_at(params, geo.wing_stations(params))
    chords = geo.wing_chords(params)
    return [constructions.air_section(airfoils[i], chords[i], sv, cv, params["spar_x_over_c"]) for i in range(len(airfoils))]


def air_chords(params: dict):
    """The chord the air sees at each of the wing's stations (`constructions.air_chords`: short of the planform's by the
    trailing edge's scallop between ribs); the planform's for the earlier constructions. The wing's area and mean chord
    in the aerodynamics (`Design.wing`) are of these."""
    chords = geo.wing_chords(params)
    if not is_2026_construction(params):
        return chords
    return constructions.air_chords(chords, constructions.settings_of(params), constructions.variables_of(params))


def mean_chord_airfoils(params: dict, mac):
    """
    The section at each of the wing's stations as the lifting line takes it (`handling`, at each station's Reynolds
    number): the station's airfoil (`geometry.wing_airfoil_at`) as the air sees it at the mean chord `mac`
    (`constructions.air_section`), or itself for the earlier constructions. The stations that share an airfoil share
    the section: one object for all the stations of a wing that has one airfoil.
    """
    airfoils = geo.wing_airfoil_at(params, geo.wing_stations(params))
    if not is_2026_construction(params):
        return airfoils
    sv, cv = constructions.settings_of(params), constructions.variables_of(params)
    built = {}
    return [built.setdefault(id(a), _with_transition(params, constructions.air_section(a, mac, sv, cv, params["spar_x_over_c"])))
            for a in airfoils]


def mean_chord_airfoil(params: dict, mac):
    """
    The wing's section at its mean chord `mac`, as the air sees it (`constructions.air_section`; the airfoil itself for
    the earlier constructions): of the airfoil at the planform's centroid of area (`geometry.wing_centroid_eta`), which
    is the area-weighted mean of the stations' airfoils, their parameters being linear in eta.
    """
    if not is_2026_construction(params):
        return geo.wing_airfoil_at(params, geo.wing_centroid_eta(params))
    return _with_transition(params, air_sections(params, [mac])[0])


def _with_transition(params: dict, section):
    """`section`, to be analyzed alone, with the flow under it turbulent behind an open bottom's step (`feather.transition`)."""
    return transition.OpenBottomAirfoil(section, transition.lower_transition(params)) if transition.has_open_bottom(params) else section


def make_design(params: dict, wing_structure: dict = None) -> Design:
    """The design of `params`; `wing_structure`, if given, is `wing_structure_of(params)`."""
    sections = air_sections(params)
    airplane = geo.make_airplane(params, wing_airfoils=sections, wing_air_chords=air_chords(params))
    wing_structure = wing_structure_of(params) if wing_structure is None else wing_structure
    mass_props = mass_model.make_mass_props(params, airplane, wing_structure)
    return Design(
        params=params,
        airplane=airplane,
        mass_props=mass_props,
        mass_props_TOGW=mass_model.total(mass_props),
        air_sections=sections,
    )


##### The wing's shape in flight (feather.structure)


def bend(wing_structure: dict, weight):
    """The wing's deflection at its stations [m] at 1 g, for an airplane of weight `weight` [N]."""
    mass, _ = structure.mass_per_length(wing_structure)
    load = structure.lift_per_length(wing_structure, weight) - hw.g * mass
    return structure.deflection(wing_structure, structure.bending_moment(wing_structure, load), structure.strip_force(wing_structure, load))


def section_aero(design: "Design", velocity, alpha, load_factor, model_size="medium", weight=None):
    """
    NeuralFoil's aerodynamics of the wing's section at this airspeed [m/s], angle of attack [deg] and load
    factor, for an airplane of `weight` [N] (default: the design's): at the angle of attack less the induced
    angle, at the mean chord's Reynolds number, of the section the air sees there (`mean_chord_airfoil`). Returns the
    dynamic pressure [Pa] and NeuralFoil's dict, with its boundary layer.
    """
    wing_area = design.wing.area()
    aspect_ratio = design.wing.aspect_ratio()
    weight = design.mass_props_TOGW.mass * hw.g if weight is None else weight
    q = 0.5 * structure.RHO * velocity**2
    CL = load_factor * weight / (q * wing_area)
    mac = design.wing.mean_aerodynamic_chord()
    airfoil = mean_chord_airfoil(design.params, mac)
    aero = airfoil.get_aero_from_neuralfoil(
        alpha_deg=alpha - 180 / np.pi * CL / (np.pi * aspect_ratio),
        Re=asb.OperatingPoint(velocity=velocity).reynolds(mac),
        model_size=model_size,
    )
    return q, aero


def aft_moment_coefficient(aero: dict, x_spar):
    """
    The moment about the spar, over q c^2, of the section's load aft of the spar, positive turning the trailing
    edge up: the integral of (Cp_lower - Cp_upper) (x - x_spar) from the spar to the trailing edge, from
    NeuralFoil's edge velocities (Cp = 1 - (u_e/V)^2) at its 32 stations along the chord.
    """
    x = np.array(neuralfoil.bl_x_points, dtype=float)
    width = 1 / len(x)  # Evenly spaced, each the middle of its strip
    total = 0
    for i, xi in enumerate(x):
        aft = 0.5 * (1 + np.tanh((xi - x_spar) / 0.02))  # Behind the spar, smoothly (x_spar may be a variable)
        load = aero[f"upper_bl_ue/vinf_{i}"] ** 2 - aero[f"lower_bl_ue/vinf_{i}"] ** 2
        total = total + aft * load * (xi - x_spar) * width
    return total


# The aft section's turn in flight, as a flap [deg]: at most this much either way, where the flap model of a camber
# line bent at the spar (AeroBuildup's) still stands for a flexed aft section
CAMBER_MAX = 10.0
CONVEX_TOP_X = (1 - onp.cos(onp.linspace(0, onp.pi, 62)[1:-1])) / 2  # Where the upper side is held convex, x/c


def saturated_camber(camber):
    """`camber` [deg] as the aerodynamics take it: itself within the flap model's range (1.5% less at half of
    `CAMBER_MAX`), and never past CAMBER_MAX, however flexible an iterate makes the aft section; its slope falls off as
    (camber / CAMBER_MAX)^-5 beyond, so that a wild iterate's camber carries no wild gradient. A requirement holds the
    camber itself within CAMBER_MAX (`_problem`'s aft_flex_in_range)."""
    return camber / (1 + (camber / CAMBER_MAX) ** 4) ** 0.25


def wing_induced(params: dict, wing, op_point) -> dict:
    """The wing's induced drag as AeroBuildup's wake has it, with what the tail causes it (D [N]); the lift that it carries, in each half's own plane (L [N]);
    and their span efficiency (e). `wing`: its results, the first of AeroBuildup's "wing_aero_components"."""
    D = np.sum(wing.strip_D_induced, axis=-1)
    L = wing.L / np.cosd(params["wing_dihedral"])
    return dict(D=D, L=L, e=L**2 / (op_point.dynamic_pressure() * np.pi * params["span"] ** 2 * D))


def flight_shape(design: "Design", wing_structure: dict, velocity, alpha, load_factor, model_size="medium", weight=None,
                 parts=False):
    """
    The wing's twist at its stations [deg, nose-up] at this airspeed [m/s], angle of attack [deg] and load
    factor, and its aft section's turn [deg, trailing edge down] (None for the earlier constructions), for an
    airplane of `weight` [N] (default: the design's). The twist: the sections' pitching moment
    (`section_aero`), lift and weight about the spar (`structure.twist`). The aft section's turn: its compliance
    times the moment of its load (`aft_moment_coefficient`), plus the covering's own pull
    (`constructions.section`), as a flap at the spar that turns as far as the trailing edge deflects over the aft
    length (`constructions.section`'s turn of the aft section's chord line; `geometry.make_wing`).
    With `parts`, also returns the aft section's moment [N m/m], the covering's turn [rad] and the compliance [rad per
    N m/m] at each station (None for the earlier constructions), from which the optimization holds the turn as
    stiffness times rotation equals moment, finite however flexible an iterate makes the aft section.
    """
    q, aero = section_aero(design, velocity, alpha, load_factor, model_size, weight)
    weight = design.mass_props_TOGW.mass * hw.g if weight is None else weight
    twist = structure.twist(wing_structure, q, aero["CM"], load_factor * weight, load_factor,
                            structure.helmbold(design.wing.aspect_ratio()))
    if not is_2026_construction(design.params):
        return (twist, None, None) if parts else (twist, None)
    sec = wing_structure["section"]
    moment = q * wing_structure["chord"] ** 2 * aft_moment_coefficient(aero, design.params["spar_x_over_c"])
    rotation = sec["covering_te_rotation"] + sec["aft_compliance"] * moment  # [rad, trailing edge up]
    camber = -180 / np.pi * rotation
    if not parts:
        return twist, camber
    return twist, camber, dict(moment=moment, covering=sec["covering_te_rotation"], compliance=sec["aft_compliance"])


def elastic_twist(design: "Design", wing_structure: dict, velocity, alpha, load_factor, model_size="medium", weight=None):
    """The wing's twist at its stations [deg] (`flight_shape`)."""
    return flight_shape(design, wing_structure, velocity, alpha, load_factor, model_size, weight)[0]


def deformed_airplane(design: "Design", twist, deflection, camber=None) -> asb.Airplane:
    """`design`'s airplane, its wing twisted [deg] and bent [m] at its stations, its aft section turned by `camber`
    [deg, trailing edge down] (`flight_shape`)."""
    shaped = copy.copy(design.airplane)
    wing = geo.make_wing(design.params, twist=twist, deflection=deflection, airfoils=design.air_sections, camber=camber,
                         air_chords=air_chords(design.params))
    shaped.wings = [wing, *design.airplane.wings[1:]]
    return shaped


def save_params(params: dict, path: Path) -> None:
    def to_json(v):
        if v is None or isinstance(v, (bool, str)):  # None (as a tail with no skins) stays null, not NaN
            return v
        if isinstance(v, dict):  # The construction's stock choices
            return {key: to_json(value) for key, value in v.items()}
        v = np.array(v, dtype=float)
        return float(v) if v.ndim == 0 else v.tolist()

    Path(path).write_text(
        json.dumps({k: to_json(v) for k, v in params.items()}, indent=4) + "\n"
    )


def parasite_drag_area(params: dict, speed=None, sideslip=0.0):
    """
    The drag area [m^2] that AeroBuildup leaves out: the propeller, stopped or folded, and the motor and
    brick standing in the flow (see `feather.hardware`); what holds and moves the wing and the tail, at `sideslip` [deg] (`exposed_drag_area`); and at `speed` [m/s], the faces of a built-up wing's
    rib tails under an open bottom (`constructions.rib_drag_area`), in laminar skin friction.
    """
    propeller = blades.folded_drag_area(params) if params["folding_propeller"] else hw.propeller_drag_area
    return propeller + hw.pod_excrescence_drag_area + exposed_drag_area(params, sideslip) + rib_drag_area(params, speed)


def exposed_drag_area(params: dict, sideslip=0.0):
    """The drag area [m^2] of the mounts, the horns, the pushrods and their guides (`exposed_drag_areas`)."""
    return sum(exposed_drag_areas(params, sideslip).values())


def exposed_drag_areas(params: dict, sideslip=0.0) -> dict:
    """`hardware.exposed_drag_areas` [m^2], the wing's pylon as high as the design has it and with what it adds at `sideslip` [deg], on the constructions of 2026-12-27, whose CAD they are; none on earlier designs."""
    if not is_2026_construction(params):
        return {}
    horns = hw.horn_drag_per_arm * (geo.horn_arm(params) - hw.horn_arm)  # What longer fins add
    high, strut, lift = geo.wing_pylon_height(params) / hw.wing_pylon_height, hw.wing_pylon_strut_share, hw.wing_pylon_lift_share
    return dict(hw.exposed_drag_areas, horns=hw.exposed_drag_areas["horns"] + horns, wing_mount=hw.exposed_drag_areas["wing_mount"] * (1 + strut * (high - 1)) + hw.wing_pylon_side_area * high * (1 + lift * (high - 1)) * np.sind(sideslip) ** 2)


def rib_drag_area(params: dict, speed=None):
    """
    The drag area [m^2] of the exposed rib tails and of the step behind the spar at `speed` [m/s, a number, an array or an
    expression] (`constructions.rib_drag_area`); 0 if none. The ribs' laminar (Blasius) skin friction goes as V^-1/2, so
    theirs is the area at 1 m/s over sqrt(speed); the step's coefficient does not change with the speed.
    """
    if speed is None or not is_2026_construction(params):
        return 0.0
    ribs, step = constructions.rib_drag_area(params, 1.0)
    return ribs / speed**0.5 + step


def load_params(path: Path) -> dict:
    return json.loads(Path(path).read_text())


# Where the objective's points are zero: a sink rate of 0.21 m/s straight and 0.26 m/s in the design turn [m/s], and 400 m of height on one
# charge. Only differences matter: another reference moves every design's points alike.
SINK_REFERENCE = (0.21, 0.26)
HEIGHT_REFERENCE = 400.0
POINT = 2.4e-3  # [m/s] What the solver minimizes is the points times this, a point's worth of sink, so that its tolerances (`ACCEPTABLE`) keep the size they were set for


def airspeed_weights(ratios, mean: float, spread: float) -> np.ndarray:
    """How much each of `ratios` counts, their sum 1, if the airspeed is normally distributed about `mean` with the standard deviation `spread`
    (all over the design point's speed) and what lies between two of them is interpolated linearly. What lies outside them is left out."""
    V = onp.linspace(min(ratios), max(ratios), 2001)
    density, order = onp.exp(-0.5 * ((V - mean) / spread) ** 2), onp.argsort(ratios)
    hats = [onp.sum(density * onp.interp(V, onp.array(ratios, dtype=float)[order], onp.eye(len(ratios))[k][order])) for k in range(len(ratios))]
    return onp.array(hats) / onp.sum(density)


@dataclass
class Settings:
    variant: str = "new_wing"  # "new_wing": keep the start's V-tail panels; "clean_sheet": shape and size them too
    free_airfoil: bool = True
    round_nose: bool = True  # The first Kulfan weights of a free airfoil's two sides opposite: a round leading edge
    # The chord never grows outward, and is concave along the span (`geometry.chord_bends`; Peter, 2026-12-30 and 31). Left free, it dipped
    # by 3 to 6 mm at the first rib, to score on the tip-stall rule, and the tip was 6 mm longer than the bay inboard of it led to
    chords_concave: bool = True
    convex_top: bool = True  # No hollow in the upper side, which the film spans (`geometry.upper_curvature`)
    convex_nose_bottom: bool = False  # Nor in the lower side ahead of the spar, whose sheet would lift off a hollow if its glue let go
    free_planform: bool = True
    # The span: free between these bounds, or fixed at `span`
    free_span: bool = True
    span: float = 1.0
    span_bounds: tuple = (0.4, 4.0)
    # The V-tail's aspect ratio (`geometry.vtail_aspect_ratio`), over the 2023 tail's: a judgment, since the flutter
    # of its panels on their tape hinges, which bounds it, is not modeled
    vtail_aspect_ratio_bounds: tuple = (0.5, 2.0)
    vtail_dihedral_bounds: tuple = (15.0, 60.0)  # [deg]
    foam_density: float = hw.foam_density
    model_size: str = "medium"  # Of NeuralFoil; AeroSandbox recommends "medium" below Re = 200k

    ### The objective, in points: one point is 1% of sink, and fewer are better (`_problem`, `points`). First the sink rate of the straight
    # glides, averaged over speeds around the design point, so that the glide is good over a range of trim rather than at one point.
    # (Drela, "Pros and Cons of Airfoil Optimization", 1998: at low Reynolds numbers a point optimum has a cusped polar, its airfoil tuned
    # to the laminar bubble at one lift coefficient.) The weights are how often the airplane flies at each speed (`airspeed_weights`).
    objective_speed_ratios: tuple = (1.0,)  # Over the design point's speed
    objective_weights: tuple = (1.0,)  # At n_crit 9
    extra_objective_weights: tuple = ()  # Of the same speeds at each of `extra_n_crits`; 0 leaves that glide out
    # Then the sink rate in the design turn, trimmed, at its own speed of least sink at `turn_bank_angle`: its share of the two
    objective_turn_weight: float = 0.5
    # Then what Peter would have more or less of, if it costs little sink (`optimize.POINTS` has each weight's reason). 0 leaves a term out
    points_per_hour: float = 0.0  # Of his hands-on work on the wing
    points_per_span: float = 0.0  # Per m: a smaller wing goes through doors and into a car
    points_for_height: float = 0.0  # Per unit of ln(height climbed on one charge): each doubling is worth the same, so more counts less and less
    points_for_divergence: float = 0.0  # Per unit of ln(the speed at which the wing twists off in the bad case, `structure.BAD_CASE`, over V_D), at first ...
    divergence_enough: float = 0.22  # ... and then less, over about this much of it: in all never more than the two's product
    points_for_trim: float = 0.0  # Per deg^2 of elevator between the straight glide and the design turn, at about the same speed

    ### What makes it an airplane
    LD_min: float = 6.0  # At every speed in the envelope and in the turn
    speed_ratios: tuple = (0.9, 1.4, 2.0)  # Off-design speeds, over the minimum-sink speed
    # The air's and the surface's quietness: NeuralFoil's n_crit, 9 throughout; and further values at which the glides at
    # the objective's speeds are trimmed too, held to the same L/D and confidence, and weighed alike in the objective. At 9
    # alone, round 14d's wings cruised at the foot of a jump in the section's lift (cl 0.7 to 0.9 within a degree, a
    # laminar bubble closing), which at 11 lies past the lift they need at 0.9 V0.
    extra_n_crits: tuple = ()
    trim_deflection_max: float = 10.0  # Of the ruddervators as elevators [deg], of about 20 available
    # A thermalling turn, at its own speed of least sink. In a morning thermal 30 m up, the 2023 design climbs
    # best at 22 degrees of bank. Beyond about 26 degrees, its ruddervators reach angles at which NeuralFoil
    # separates the flow behind their hinges.
    turn_bank_angle: float = 25.0  # [deg]
    turn_deflection_max: float = 15.0  # Of each ruddervator in the turn: elevator plus rudder [deg], of `hardware.ruddervator_travel`; a design with another travel keeps as much of it to steer with
    turn_sideslip_max: float = 10.0  # [deg]
    # The boom's twist under full rudder at the top of the envelope: twisted by theta, the tail turns its
    # force with it, so a rudder input pitches by sin(theta) of its side force (9% at 5 deg). The 2023
    # design twists 1.9 deg; unbounded, the 2026 design's thin boom and big tail twisted 50 deg.
    boom_twist_max: float = 5.0  # [deg]
    boom_twist_rudder: float = None  # [deg]; None: full throw, the design's own (`twisting_rudder`), as in analysis.structures.tail_boom
    # The least push on a tail panel's tip that breaks it (`structure.vtail_tip_push`) [N]: a hand, a door frame, a landing on its back. 0: not held
    vtail_tip_push_min: float = 0.0
    linkage_play_max: float = 0.5  # [deg] Of each ruddervator in its linkage (judged: within it nothing holds it against flutter)
    # The static margin, -dCm/dCL about the CG at fixed controls, at the design point. At these Reynolds
    # numbers, lift curves have kinks where the local derivative can take almost any value (an optimum
    # had a local margin of +8% where that over +-1 deg was 0), so it is taken over +-stability_alpha_step.
    static_margin_min: float = 0.08
    stability_alpha_step: float = 1.0  # [deg]
    # The same margin along the trim curve, the wing twisting as it does at each speed: how much more down-elevator each glide needs than
    # the next slower one, times what the elevator does, over the lift coefficients' difference. It is what brings the airplane back to its trimmed speed, and
    # `static_margin_min`, at one shape, does not hold it: at 0 (until 2026-12-31) the wing's nose-down twist took it to -1% between two glides at
    # 3.6 m/s, where the airplane let go drifts to another speed. 3%: what the methods differ by in the neutral point (3 mm, 1.7%), the CG's tolerance
    # (0.5%), and the dips between the glides (0.8%)
    speed_margin_min: float = 0.03
    spiral_time_to_double_min: float = 20.0  # [s]; a slow spiral divergence is acceptable (MIL-F-8785C, Level 1, category B). Negative: it must halve in that time
    # The spiral and the Dutch roll hold their limits at the design point and at these of `speed_ratios`: held at the design point only
    # (until 2026-12-31), a bank left alone doubled in 0.9 s at 0.9 times its speed. In pitch, every glide holds the static margin; the
    # short period's damping, 1.05 or more at every speed, is held at the design point (it has no value, NaN, where a start is unstable)
    mode_speed_ratios: tuple = (0.9, 2.0)
    dutch_roll_damping_min: float = 0.1
    # In the climb at full power, whose steep path turns yaw into bank: no quicker than this [s] (None: not held; Peter, 2026-12-31: it should fly with a
    # fixed stick, power on too). The climb's trim has the motor's lean (`motor_down`; `propulsion.with_thrust_line`)
    climb_spiral_time_to_double_min: float = None
    # What 10 deg of rudder does to the pitch in the glides up to 1.4 times the least-sink speed, as degrees of elevator, either way (None: not held). The nose rose with every rudder input where both
    # ruddervators stood 5 deg down in trim, on the bend of their lift curve (Peter in the simulator, 2026-12-31): the tail's incidence cures it. Against it stands `turn_deflection_max`: in a turn the tail meets the air some 7 deg from
    # below (its arm times the pitch rate over the speed), and wants 8 deg of up-elevator on top of the glide's trim, whatever the design
    rudder_pitch_max: float = None
    dutch_roll_decay_min: float = 0.0  # [1/s]: its damping ratio times its natural frequency, at the same speeds; it halves in ln 2 over this
    # The short period's damping: MIL-F-8785C, Level 1, category B (cruise and gentle manoeuvres), 0.3 to 2;
    # an overdamped short period (two real roots, damping 1 in asb.get_modes) meets it
    short_period_damping_min: float = 0.3
    roll_control_min: float = 0.15  # Drela's Vv * B for rudder-only roll control: 0.1 marginal, 0.2 very effective, the fin
    # counted by its side force (`structure.fin_effectiveness`)
    # At the slowest speed of the envelope, whose lift coefficient is the highest, so B the smallest: at the design
    # point it let the optimizer fly the design point fast and the airplane slower than it held (0.126 at its
    # true minimum sink, against 0.15).
    # A floor on the horizontal tail volume, for a trade (0: none). Gusts in pitch are not modeled; sailplanes
    # fly about 0.35-0.45.
    horizontal_tail_volume_min: float = 0.0
    # Stall progression and the margins to the stall (feather.handling), in straight flight and in the turn
    stall_requirements: bool = True
    # Of `handling.stall_margins`' criterion_damping in straight flight. At zero the wing is TN 713's marginal one, which is not
    # gentle: by the nonlinear lifting line, averaged over the last tenth of the wing's lift, wings near zero keep 42-60% of their
    # damping in roll, and those at 0.15 or more 63-72% (round 17)
    stall_progression_min: float = 0.15
    # The aft section's flex under its load and the covering's pull, in every trim (`flight_shape`), for the
    # constructions of 2026-12-27: on, or off (the section as cut, for a staged solve)
    aft_flex: bool = True
    # NeuralFoil's analysis confidence: above 0.9 it very likely agrees with XFoil, at 0.8-0.9 "be careful"
    # (AeroSandbox's accuracy page). The wing's at the minimum-sink point, where the objective rests on its polars,
    # must be above 0.9; every component's (the V-tail's too), at every speed and in the turn, above 0.8. The tail's
    # deflected thin plate held to 0.9 sized the tail: in round 12 (attempt 7) it set the design point's minimum,
    # 0.902 against the wing's 0.936, and the requirement had the largest multiplier.
    confidence_min: float = 0.8
    design_confidence_min: float = 0.9
    # At full throttle, at the best speed: CS 22.65 asks a powered sailplane to climb 360 m in 4 minutes
    climb_rate_min: float = 1.5  # [m/s]
    # The height that one charge climbs in still air: each climb at full throttle, followed by a glide at
    # minimum sink, the avionics on throughout. 200 m is four climbs to 50 m, about 20 minutes in still air.
    total_ascent_min: float = 200.0  # [m]
    # The folding propeller's diameter, pitch and widest chord (`feather.blades`): sized by the optimizer, unless `held` names them, from the start's or those of today's blades;
    # or the start's propeller as it is. What is sold is a blade: a diameter and a pitch, as its seller names them, and some 13 mm of chord
    propeller_free: bool = False
    # The battery's capacity: sized by the optimizer, over the cells sold (`hardware.battery`), or held at the
    # start's (or the pack on hand, for a start without one)
    battery_free: bool = True


    ### What makes it buildable
    boom_length_max: float = np.inf  # Any length of tube can be bought; the one on hand is 826 mm long
    tip_thickness_preferred: float = 3e-3  # Of a foam wing at 90% of the half-span, to cast or cut well [m]
    # A foam wing's airfoil, so that the foam casts or cuts, is stiff enough in torsion, and survives
    # handling (a built-up wing needs only room for the spar, and the edges, and no surfaces that cross):
    airfoil_thickness_min: float = 0.05  # Drela's HLG airfoils are 5-7% thick; the 2023 AG13 is 5.8%
    airfoil_relative_thickness_min: float = 0.35  # Over 5-70% of the chord, as a fraction of the maximum
    airfoil_TE_thickness_min: float = 0.006  # Anywhere from 5% to 90% of the chord; AG13 has 0.0077 at 90%
    airfoil_LE_radius_min: float = 0.004  # AG13 has 0.0045

    # What is bought or counted, at a value that exists: names of design variables held at the start's values (sheet and
    # strip thicknesses, the boom, the cell, whole "cap_layers" or their "cap_ends"), and the ribs as whole bays in each half,
    # with whole riblets in each (A, A'); None leaves a spacing free. A result with these free is a guide to which stock to
    # hold, not a design to build: rounded afterwards, round 12's designs each missed three to nine requirements.
    held: tuple = ()
    rib_bays: int | None = None
    riblets_per_bay: int | None = None
    # The planform's smoothing across its breaks (geometry.wing_roughness), in points: per unit of the chords' roughness
    # (squared second differences over the root chord) and per deg^2 of the twists'
    chord_roughness_weight: float = 4.0
    twist_roughness_weight: float = 4e-3
    # Behind the spar of an open bottom the airfoil's lower side is neither in the air nor in the ribs (`constructions.rib_edge`), so the
    # weights that shape it are nearly free. They follow the ribs' edge, so that the airfoil that is saved and drawn is the one built:
    # points per mean square, over the chord, of the distance between the two [chords]. The nearest that the weights can come,
    # some 0.15% of the chord, costs 0.01 points. (At a tenth of this, the airfoil strayed 0.7%, in waves behind the spar.)
    rib_edge_weight: float = 4000.0
    wing_sweep_bounds: tuple = (-20.0, 30.0)  # Of the planform's straight line [deg]: wide, so that never binds
    free_sweep: bool = True  # The sweep free between those bounds, or held at the start's
    free_wing_angle: bool = False  # The wing's angle on the boom (its root's twist) and its height over it (`boom_drop`) free, or held at the start's
    divergence_requirement: bool = True  # The wing's torsional divergence held to 1.2 V_D, and in the bad case to V_D

    ### A minor preference for ease of build, in points
    ballast_penalty: float = 1.0  # Per gram of ballast
    tip_thickness_penalty: float = 1.0  # Per (mm of thickness below tip_thickness_preferred)^2


def saved_settings(saved: dict) -> Settings:
    """The settings of a design's <name>.settings.json. One solved for an earlier problem may name settings that are gone: those are left out."""
    fields = Settings.__dataclass_fields__
    return Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items() if k in fields})


def twisting_rudder(params: dict, settings: Settings):
    """The rudder [deg] under which the boom's twist is limited."""
    return geo.ruddervator_travel(params) if settings.boom_twist_rudder is None else settings.boom_twist_rudder


def modes_on_path(airplane, op_point, mass_props, aero, flight_path_angle) -> dict:
    """
    `asb.get_modes` of the airplane on a path that climbs by `flight_path_angle` [deg], from its stability derivatives `aero`. asb.get_modes takes level flight, where
    the bank changes by the roll rate alone; on a slope it changes by p + r tan(the angle). In terms of that sum, which takes p's place, the moments that go with
    the yaw rate are Clr - Clp tan and Cnr - Cnp tan. In a glide it steadies the spiral a little; in the climb at full power it turns one that halves in about a second
    into one that doubles in 2.6 (the whole equations of motion, `analysis.stability.linear_system`; 2.8 by this: tests/test_review_modes.py).
    """
    slope = np.tand(flight_path_angle)
    return asb.get_modes(airplane, op_point, mass_props, {**aero, "Clr": aero["Clr"] - aero["Clp"] * slope, "Cnr": aero["Cnr"] - aero["Cnp"] * slope}, g=hw.g)


def _slow_lateral_margin(airplane, op_point, mass_props, aero, flight_path_angle, growth):
    """
    Above zero if no slow lateral motion (the spiral) grows faster than `growth` [1/s] on a path that climbs by `flight_path_angle` [deg], where asb.get_modes takes
    level flight: the characteristic polynomial of sideslip, roll, yaw and bank at s = growth, over 100 / s^4. In a climb the bank also changes by the yaw rate times
    the path's tangent, which makes the spiral grow the more, the more the fin turns the airplane into the wind.
    """
    A = asb.get_linearized_dynamics(airplane, op_point, mass_props, aero, g=hw.g)["A_lateral"]
    b = [[(growth if i == j else 0.0) - A[i][j] for j in range(3)] for i in range(3)]
    G, t = hw.g * np.cosd(flight_path_angle), np.tand(flight_path_angle)
    C1, C2, C3 = (b[1][1] * b[2][2] - b[1][2] * b[2][1], b[1][2] * b[2][0] - b[1][0] * b[2][2], b[1][0] * b[2][1] - b[1][1] * b[2][0])
    return (growth * (b[0][0] * C1 + b[0][1] * C2 + b[0][2] * C3) - G * (C2 + t * C3)) / 100


def _problem(
    settings: Settings,
    start: dict,
    free: bool,
    guess: dict | None = None,
    init_speed: float = 3.3,
    opti: asb.Opti | None = None,
):
    """
    Set up the equations. With `free`, the design is optimized, subject to the requirements; without
    it, the design is `start`, and only the flight conditions are solved for.

    `guess`, the outputs of an earlier solve (of `start`, ideally), sets the initial guesses of the
    flight conditions. Without it, they start untrimmed at `init_speed`, which can end in a poor local
    optimum: at these Reynolds numbers, the lift curves of airfoils have kinks, so the sink rate can have
    more than one minimum over speed.

    `opti`: the problem to add the equations to, such as one whose parameters a study sweeps (`asb.Opti.solve_sweep`),
    passed in the settings; by default a new one.

    Returns (opti, design, outputs), where `outputs` is a dict of the quantities to report.
    """
    opti = asb.Opti() if opti is None else opti
    p = dict(start)
    p["foam_density"] = settings.foam_density
    g = guess or {}
    if is_2026_construction(p):  # Napkin sizes where the start has none
        for key, value in constructions.initial_variables(len(geo.wing_stations(p))).items():
            p.setdefault(key, value)
        if "cap_ends" in p:  # In place of the layers at the stations, which follow from them (`constructions.variables_of`)
            p.pop("cap_layers")

    def variable(name, lower=None, upper=None, **kwargs):
        if name in settings.held:  # (p has the start's)
            return
        p[name] = opti.variable(
            init_guess=np.array(start[name]),
            lower=lower,
            upper=upper,
            **kwargs,
        )

    if free and settings.free_span:
        variable("span", *settings.span_bounds)
    else:
        p["span"] = settings.span
    if free:
        variable("wing_dihedral", 0, 30)
        if settings.free_planform:
            # The chord and the built-in twist at each of the planform's breaks, from the boom's axis. The root's twist is then the wing's angle on the boom,
            # by which pod and boom meet the air at least sink; held, it is the datum. The motor's tilt to the boom stays the start's: the simulator sets it
            variable("wing_chords")
            held = 0 if settings.free_wing_angle else 1
            p["wing_twists"] = np.concatenate([np.array(start["wing_twists"][:held], dtype=float), opti.variable(init_guess=np.array(start["wing_twists"][held:], dtype=float))])
        else:  # The start's planform, scaled
            p["wing_chords"] = opti.variable(init_guess=1.0) * np.array(start["wing_chords"], dtype=float)
        if settings.free_wing_angle:  # And how far the boom lies below the wing, which the root's trailing edge asks for (`constructions.root_over_boom`)
            start = {"boom_drop": hw.boom_drop, **start}
            variable("boom_drop", lower=0, scale=1e-2)
        variable("spar_x_over_c", 0, 1)  # Between the leading and the trailing edge
        if settings.free_planform and settings.free_sweep:
            p["wing_sweep"] = opti.variable(init_guess=start.get("wing_sweep", 0.0), lower=settings.wing_sweep_bounds[0],
                                            upper=settings.wing_sweep_bounds[1])
        if settings.free_airfoil:
            # The root's airfoil and the tip's (`geometry.wing_airfoil_at`), within the same bounds; the tip's starts as the
            # start's, or as its root's if it has none. Each keeps the start's trailing-edge thickness.
            start = {**{key: start[key.replace("wing_tip_", "wing_")] for key in geo.TIP_AIRFOIL_KEYS}, **start}
            p.update({key: start[key] for key in geo.TIP_AIRFOIL_KEYS})
            low = 0.5  # Of the lower sides' weights
            if p["wing_construction"] in ("A", "H"):
                low = 1.5  # To follow the bend from the nose's lower side to the ribs' (`rib_edge_weight`), which 0.5 is too little for
            for name in ("wing_airfoil", "wing_tip_airfoil"):
                variable(f"{name}_upper_weights", -0.25, 0.75)
                if settings.round_nose and f"{name}_lower_weights" not in settings.held:
                    # A round nose: near it a side is its first weight times sqrt(x), so that only opposite first weights join
                    # the sides in one parabola (Peter, 2026-12-30). With 0.144 above and 0.001 below, the nose was flat below
                    aft = opti.variable(init_guess=np.array(start[f"{name}_lower_weights"][1:]), lower=-low, upper=low)
                    p[f"{name}_lower_weights"] = np.concatenate([-p[f"{name}_upper_weights"][:1], aft])
                else:
                    variable(f"{name}_lower_weights", -low, low)
                variable(f"{name}_leading_edge_weight", -1, 1)
        variable("vtail_dihedral", *settings.vtail_dihedral_bounds)
        variable("vtail_incidence", -15, 15)
        if settings.variant == "clean_sheet":
            # The panel's chords, its span, and the tail adapter that holds it (`geometry.make_vtail`,
            # `geometry.vtail_adapter`), about its straight hinge line. The fixed part ahead of that and the ruddervator are each a trapezoid, by
            # their chords at the root and the tip, so that the two edges are independent lines; or, with "vtail_hinge_fraction" held, both by the
            # panel's, whose fraction stays the start's. With every station's chord free, the optimizer cut necks and zigzags into it (round
            # 14: 46, 124, 48, 83, 0 and 5 mm), whose aerodynamics AeroBuildup does not resolve (it gave a panel necked at
            # the root 2.2 times the lift of a vortex lattice)
            if "vtail_chords" not in settings.held and "vtail_hinge_fraction" not in settings.held:
                # Above zero at every iterate, as the one's share of the two divides
                share, chords = (onp.ones(geo.vtail_n_stations) * onp.asarray(v, dtype=float) for v in (start["vtail_hinge_fraction"], start["vtail_chords"]))
                parts = [opti.variable(init_guess=(part * chords)[[0, -1]], log_transform=True) for part in (share, 1 - share)]
                fixed, moving = (ends[0] + (ends[1] - ends[0]) * onp.asarray(geo.vtail_stations(p), dtype=float) for ends in parts)
                p["vtail_chords"] = fixed + moving
                p["vtail_hinge_fraction"] = fixed / (fixed + moving)
            elif "vtail_chords" not in settings.held:
                ends = opti.variable(init_guess=np.array(start["vtail_chords"], dtype=float)[np.array([0, -1])], lower=0, scale=0.05)
                p["vtail_chords"] = ends[0] + (ends[1] - ends[0]) * onp.asarray(geo.vtail_stations(p), dtype=float)
            variable("vtail_panel_span", lower=0, scale=0.2)
            variable("vtail_adapter_wall", lower=hw.print_wall_min, scale=1e-3)
            variable("vtail_tab_depth", lower=0, scale=1e-2)
            # The ruddervators' travel and the horns' arm: the turn and the rudder ask for the one, the servo's stroke and force for their product and the other
            start = {"vtail_travel": geo.ruddervator_travel(start), "horn_arm": geo.horn_arm(start), **start}
            variable("vtail_travel", lower=0, scale=10)
            variable("horn_arm", log_transform=True)
            core = hw.vtail_cores[p.get("vtail_core") or "balsa"]
            variable("vtail_sheet_thickness", core["thickness_min"], 6e-3)
            if settings.battery_free:  # From the start's cell, or the capacity of the pack on hand
                start = {"battery_capacity": hw.battery_capacity, **start}
                variable("battery_capacity", *hw.battery_capacity_bounds, scale=hw.battery_capacity)
            p["vtail_areal_density"] = structure.vtail_areal_density(p)
        elif settings.variant != "new_wing":
            raise ValueError(f"Unknown variant {settings.variant!r}")
        stations = geo.wing_stations(p)
        if is_2026_construction(p):
            # The construction's continuous variables (`constructions.VARIABLES`); its stock is in its settings. The
            # bounds on the spacings only keep the solver off nonsense: the films' sag, the rib tails' drag, the
            # D-box's buckling and Peter's hours set them.
            # Sizes are log-transformed, so that they stay positive at every iterate: AeroSandbox holds a variable's
            # bounds as constraints, which an iterate may violate, and these sizes divide (round 12 met a rib spacing
            # of 6.8 mm against its 10 mm bound, and masses of 140 kg).
            kind = constructions.settings_of(p).construction
            if kind in ("A", "A'", "H"):
                if settings.rib_bays:  # As the CAD lays them out (`builtup.rib_stations`)
                    p["rib_spacing"] = p["span"] / 2 / settings.rib_bays
                else:
                    p["rib_spacing"] = opti.variable(init_guess=float(np.clip(p["rib_spacing"], 0.011, 0.45)), log_transform=True,
                                                     lower=0.01, upper=0.5)
                if "rib_cap_thickness" not in settings.held:
                    p["rib_cap_thickness"] = opti.variable(
                        init_guess=float(np.clip(p["rib_cap_thickness"], 1.05 * hw.rib_cap_thickness_min, 0.9e-3)), log_transform=True,
                        lower=hw.rib_cap_thickness_min, upper=1e-3,
                    )
            if kind in ("A", "A'") and settings.riblets_per_bay is not None:
                p["riblet_spacing"] = p["rib_spacing"] / (settings.riblets_per_bay + 1)
            elif kind in ("A", "A'"):
                p["riblet_spacing"] = opti.variable(init_guess=float(np.clip(p["riblet_spacing"], 0.0055, 0.45)),
                                                    log_transform=True, lower=0.005, upper=0.5)
            # Layers of cap stock at each station, relaxed to a continuous number (rounded up after the solve): at least
            # one, the least a cap can be, as the CAD builds it (builtup.cap_layer_ends never shortens the first). With a
            # floor of a thousandth of a layer, the relaxed caps took 0.13-0.6 of one strip outboard; rounded up, they
            # added 2-3 g that the requirements, analyzed but not re-solved, then missed (round 12, attempt 10)
            # Or, where the design has them, where each layer above the first ends, each inboard of the one below it
            # (the requirement cap_ends_in_order holds their bounds, 0 and 1, too)
            if "cap_ends" in p:
                if np.length(p["cap_ends"]) and "cap_layers" not in settings.held:  # Held by either name
                    variable("cap_ends")
            elif "cap_layers" not in settings.held:
                p["cap_layers"] = opti.variable(init_guess=np.fmax(np.array(p["cap_layers"], dtype=float), 1.02),
                                                log_transform=True, lower=1.0)
            if constructions.has_stronger_skin(p):
                start = {"dbox_skin_end": 0.5, **start}
                variable("dbox_skin_end", 0.0, 1.0)
        else:
            # The spar's diameter at each station that it reaches (`structure.SPAR_END`); none beyond
            n_spar = int(np.sum(stations <= structure.SPAR_END + 1e-9))
            spar = opti.variable(
                init_guess=np.maximum(np.array(start["spar_diameters"][:n_spar]), hw.spar_diameter_min),
                lower=hw.spar_diameter_min,
                upper=12e-3,
            )
            p["spar_diameters"] = np.concatenate([spar, np.zeros(len(stations) - n_spar)])
            if p["wing_construction"] == "built_up":
                variable("dtube_thickness", hw.dtube_thickness_min, 4e-3)
        if settings.propeller_free:
            if not p["folding_propeller"]:
                raise ValueError("Only a folding propeller has a size to optimize")
            start = {**blades.DEFAULTS, **start}
            p.update({k: start[k] for k in blades.KEYS})
            # The diameter to where the motor, still, keeps under the ESC's current; the chord to what still folds beside the pod; the rest keep the solver off nonsense
            variable("propeller_diameter", 3 * 0.0254, 7 * 0.0254, scale=0.1)
            variable("propeller_pitch", 1 * 0.0254, 6 * 0.0254, scale=0.05)
            variable("propeller_chord", 6e-3, 14e-3, scale=0.01)
        variable("boom_scale", hw.boom_scale_min, 5)
        variable("x_nose", upper=0)
        variable("x_tail", lower=0.1)
        variable("ballast_mass", lower=0)
        # Ballast, if any, goes in the nose, where a gram moves the CG furthest; the free nose and tail set the CG
        # otherwise. (A free position would be a direction of zero curvature whenever there is no ballast, as at
        # every optimum so far.)
        p["ballast_x"] = p["x_nose"]

    wing_structure = wing_structure_of(p)
    design = make_design(p, wing_structure)
    mass_props = design.mass_props_TOGW
    analysis = transition.wing_analysis(p, model_size=settings.model_size)
    airfoil = geo.make_wing_airfoil(p)  # The root's
    # The airfoils on which the requirements on its shape hold: the root's and the tip's, between which every station's
    # is blended linearly (`geometry.wing_airfoil_at`), so that a requirement linear in the surfaces holds at every
    # station if it holds at both
    shape_airfoils = [airfoil, geo.wing_airfoil_at(p, 1.0)] if geo.has_tip_airfoil(p) else [airfoil]
    wing_area = design.wing.area()
    mac = design.wing.mean_aerodynamic_chord()
    wing_aspect_ratio = design.wing.aspect_ratio()
    weight = mass_props.mass * hw.g
    weight_ref = float(np.ravel(opti.value(weight, opti.initial()))[0])  # [N], a fixed scale for requirements in force

    def drag_area(op_point):  # [m^2], beyond AeroBuildup's (`parasite_drag_area`)
        return parasite_drag_area(p, op_point.velocity, op_point.beta_deg)

    ### The wing's shape in flight: bent by its 1 g load (the same in every condition), and twisted by
    # each condition's dynamic pressure, lift and pitching moment. Both are unknowns of their own, equal to
    # what `feather.structure` gives: the geometry then depends on a few symbols, not on the whole mass
    # model (AeroSandbox's wing geometry expands its positions to scalar expressions, at great cost).
    n_stations = len(geo.wing_stations(p))

    _lifted = []

    def lifted(expression, init_guess, scale):
        """An unknown equal to `expression`, which it stands for in the geometry; with no `init_guess`, it starts at
        the expression's own value at the start, so that the start does not violate it (a deflection of zero, against
        the 1 g bend of a 2 m wing, began round 12 with a violation of 13 in units of 10 mm)."""
        if init_guess is None:
            try:
                init_guess = np.ravel(opti.value(expression, opti.initial()))
            except Exception:
                init_guess = np.zeros(n_stations)
        init_guess = np.where(np.isfinite(init_guess), init_guess, 0.0)  # CasADi takes no NaN for a start
        unknown = opti.variable(init_guess=init_guess, scale=scale, equal_to=expression)
        _lifted.append((f"lifted_{len(_lifted)}", unknown / scale - expression / scale))
        return unknown

    saved_deflection = np.ravel(g["deflection"]) if "deflection" in g else np.zeros(0)
    deflection = lifted(bend(wing_structure, weight), saved_deflection if len(saved_deflection) == n_stations else None, 1e-2)
    ratios = np.array(settings.speed_ratios)
    envelope_init_twists = (
        np.reshape(g["envelope_twists"], (len(ratios), n_stations)) if "envelope_twists" in g else [None] * len(ratios)
    )

    cambers = []  # The aft section's turn [deg] in each condition, in the order flown below (`flight_shape`)
    raw_cambers = []  # And as the structure gives it, before the flap model's saturation

    def flexed(velocity, alpha, load_factor, init_twist=None):
        """The airplane with its wing as it deforms at this airspeed, angle of attack [deg] and load
        factor, and the wing's twist at its stations [deg] (initial guess `init_twist`)."""
        twist, camber, flex = flight_shape(design, wing_structure, velocity, alpha, load_factor, settings.model_size, parts=True)
        twist = lifted(twist, None if init_twist is None or np.size(init_twist) != n_stations else np.ravel(init_twist), 1.0)
        if flex is not None and not settings.aft_flex:
            camber = None
        elif flex is not None:  # A lifted unknown, as the twist, equal to the flex saturated at the flap model's range
            raw_cambers.append(camber)
            try:  # From the start's own flex
                init = np.ravel(opti.value(saturated_camber(camber), opti.initial()))
            except Exception:
                init = np.zeros(n_stations)
            camber = lifted(saturated_camber(camber), init, 1.0)
        cambers.append(camber)
        return deformed_airplane(design, twist, deflection, camber), twist

    def lift_to_drag(trim):
        drag = (trim.aero["D"] + trim.op_point.dynamic_pressure() * drag_area(trim.op_point))
        return trim.aero["L"] / drag

    def glide(velocity, init_gamma, init_alpha, load_factor=1.0, init_twist=None, n_crit=9.0, **kwargs):
        gamma = opti.variable(init_guess=init_gamma, lower=-45, upper=0)
        alpha = opti.variable(init_guess=init_alpha, lower=-20, upper=30)
        shaped, twist = flexed(velocity, alpha, load_factor, init_twist)
        trim = asb.Trim(
            airplane=shaped,
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=mass_props,
            flight_path_angle_deg=gamma,
            analysis=functools.partial(analysis, n_crit=n_crit),
            opti=opti,
            **kwargs,
        )
        trim.induced = wing_induced(p, trim.aero["wing_aero_components"][0], trim.op_point)
        opti.subject_to(
            [
                trim.op_point.alpha_deg == alpha,
                # No power: the thrust is the drag that AeroBuildup leaves out, as along the body axis
                trim.thrust == -trim.op_point.dynamic_pressure() * drag_area(trim.op_point)
            ]
        )
        return trim, gamma, twist

    ### The design point: minimum sink, in a straight glide
    speed = opti.variable(init_guess=g.get("speed", init_speed), lower=1, upper=20)
    design_point, gamma, design_twist = glide(
        speed, g.get("gamma", -4.0), g.get("alpha", 3.0), init_twist=g.get("twist"), controls=["Elevator"]
    )
    sink_rate = -speed * np.sind(gamma)

    ### Off-design speeds
    envelope, envelope_gammas, envelope_twists = [], [], []
    for i, ratio in enumerate(ratios):
        trim, envelope_gamma, envelope_twist = glide(
            speed * ratio,
            np.ravel(g.get("envelope_gammas", -5 * np.ones(len(ratios))))[i],
            np.ravel(g.get("envelope_alphas", 3 / ratios**2))[i],
            init_twist=envelope_init_twists[i],
            controls=["Elevator"],
        )
        envelope.append(trim)
        envelope_gammas.append(envelope_gamma)
        envelope_twists.append(envelope_twist)

    ### The objective's further speeds, those not already trimmed above
    extra_ratios = [r for r in settings.objective_speed_ratios if r != 1.0 and r not in settings.speed_ratios]

    def polar_guess(key, size, default):  # A guess saved for these speeds, if it is (a point design saves none)
        value = np.ravel(g[key]) if key in g else np.zeros(0)
        return value if len(value) == size else default

    polar_init_gammas = polar_guess("polar_gammas", len(extra_ratios), -4 * np.ones(len(extra_ratios)))
    polar_init_alphas = polar_guess("polar_alphas", len(extra_ratios), 3 / np.array(extra_ratios, dtype=float) ** 2)
    polar_init_twists = polar_guess("polar_twists", len(extra_ratios) * n_stations, None)
    polar, polar_gammas, polar_twists = [], [], []
    for k, ratio in enumerate(extra_ratios):
        trim, polar_gamma, polar_twist = glide(
            speed * ratio,
            polar_init_gammas[k],
            polar_init_alphas[k],
            init_twist=None if polar_init_twists is None else np.reshape(polar_init_twists, (len(extra_ratios), n_stations))[k],
            controls=["Elevator"],
        )
        polar.append(trim)
        polar_gammas.append(polar_gamma)
        polar_twists.append(polar_twist)

    def sink_at(ratio):
        if ratio == 1.0:
            return sink_rate
        if ratio in settings.speed_ratios:
            return -speed * ratio * np.sind(envelope_gammas[list(settings.speed_ratios).index(ratio)])
        return -speed * ratio * np.sind(polar_gammas[extra_ratios.index(ratio)])

    nominal_sink_rate = sum(w * sink_at(r) for r, w in zip(settings.objective_speed_ratios, settings.objective_weights)) / sum(settings.objective_weights)

    ### The same glides at the further values of n_crit, in the shape that n_crit 9's section moments give the wing
    def guess_at(ratio):  # Of the glide at this speed at n_crit 9: its path, angle of attack, elevator and twist
        if ratio == 1.0:
            return g.get("gamma", -4.0), g.get("alpha", 3.0), g.get("elevator", 0.0), g.get("twist")
        name, k = ("envelope", list(settings.speed_ratios).index(ratio)) if ratio in settings.speed_ratios else ("polar", extra_ratios.index(ratio))
        size = len(ratios) if name == "envelope" else len(extra_ratios)
        twists = polar_guess(f"{name}_twists", size * n_stations, None)
        return (polar_guess(f"{name}_gammas", size, -5 * np.ones(size))[k], polar_guess(f"{name}_alphas", size, 3 / ratio**2 * np.ones(size))[k],
                polar_guess(f"{name}_elevators", size, np.zeros(size))[k], None if twists is None else np.reshape(twists, (size, n_stations))[k])

    extra_weights = settings.extra_objective_weights or settings.objective_weights
    conditions = [(n_crit, ratio, w) for n_crit in settings.extra_n_crits for ratio, w in zip(settings.objective_speed_ratios, extra_weights) if w > 0]
    robust, robust_gammas, robust_twists = [], [], []
    for k, (n_crit, ratio, _) in enumerate(conditions):
        init_gamma, init_alpha, init_elevator, init_twist = guess_at(ratio)
        saved = [polar_guess(f"robust_{key}", len(conditions), None) for key in ("gammas", "alphas", "elevators")]
        if all(v is not None for v in saved):
            init_gamma, init_alpha, init_elevator = (float(v[k]) for v in saved)
        saved_twists = polar_guess("robust_twists", len(conditions) * n_stations, None)
        if saved_twists is not None:
            init_twist = np.reshape(saved_twists, (len(conditions), n_stations))[k]
        trim, robust_gamma, robust_twist = glide(speed * ratio, init_gamma, init_alpha, init_twist=init_twist, n_crit=n_crit, controls=["Elevator"])
        opti.set_initial(trim.op_point.alpha_deg, init_alpha)
        opti.set_initial(trim.deflections_deg["Elevator"], init_elevator)
        robust.append(trim)
        robust_gammas.append(robust_gamma)
        robust_twists.append(robust_twist)
    robust_sinks = [-speed * ratio * np.sind(gamma_) for (_, ratio, _), gamma_ in zip(conditions, robust_gammas)]
    objective_sink_rate = (nominal_sink_rate * sum(settings.objective_weights) + sum(w * v for (*_, w), v in zip(conditions, robust_sinks))) / (
        sum(settings.objective_weights) + sum(w for *_, w in conditions))

    ### A thermalling turn, at its own speed of least sink (the objective's circling part)
    load_factor = 1 / np.cosd(settings.turn_bank_angle)
    turn_speed = opti.variable(
        init_guess=g.get("turn_speed", g.get("speed", init_speed) * load_factor**0.5), lower=1, upper=20
    )
    turn, turn_gamma, turn_twist = glide(
        turn_speed,
        g.get("turn_gamma", -5.0),
        g.get("turn_alpha", 3.0),
        load_factor=load_factor,
        init_twist=g.get("turn_twist"),
        controls=["Elevator", "Rudder"],
        bank_angle_deg=settings.turn_bank_angle,
    )
    turn_sink_rate = -turn_speed * np.sind(turn_gamma)

    ### The climb on the motor, at full throttle, at the best speed (feather.propulsion)
    climb_speed = opti.variable(init_guess=g.get("climb_speed", 5.5), lower=1, upper=20)
    climb_alpha = opti.variable(init_guess=g.get("climb_alpha", 1.0), lower=-20, upper=30)
    climb_airplane, climb_twist = flexed(climb_speed, climb_alpha, 1.0, g.get("climb_twist"))
    climb, climb_rate, power = propulsion.climb(
        opti, design, analysis, folding=blades.of(p), airplane=climb_airplane, speed=climb_speed,
        extra_drag_area=rib_drag_area(p, climb_speed) + exposed_drag_area(p),
        # From the guess's climb: else its shaft speed starts at 60% of the motor's no-load speed and its path at 15
        # deg, the torque balance off by 13 A (round 12, every start since attempt 3)
        init_gamma=float(np.degrees(np.arcsin(np.clip(g["climb_rate"] / g["climb_speed"], -0.9, 0.9))))
        if "climb_rate" in g and "climb_speed" in g else 15.0,
        init_rpm=float(g["climb_rpm"]) if "climb_rpm" in g else None,
    )
    opti.subject_to(climb.op_point.alpha_deg == climb_alpha)
    battery = hw.battery(p)
    usable_charge = battery["capacity"] * hw.battery_usable_fraction
    climb_drain = power["battery_current"] + hw.avionics_current  # Of the battery, in the climb [A]

    for expression, key in [
        (design_point.op_point.alpha_deg, "alpha"),
        (design_point.deflections_deg["Elevator"], "elevator"),
        (turn.op_point.alpha_deg, "turn_alpha"),
        (turn.op_point.beta_deg, "turn_sideslip"),
        (turn.deflections_deg["Elevator"], "turn_elevator"),
        (turn.deflections_deg["Rudder"], "turn_rudder"),
        (climb.op_point.alpha_deg, "climb_alpha"),
        (climb.deflections_deg["Elevator"], "climb_elevator"),
    ]:
        if key in g:
            opti.set_initial(expression, np.array(g[key]))
    for i, trim in enumerate(envelope):
        for expression, key in [
            (trim.op_point.alpha_deg, "envelope_alphas"),
            (trim.deflections_deg["Elevator"], "envelope_elevators"),
        ]:
            if key in g:
                opti.set_initial(expression, np.ravel(g[key])[i])
    # The objective's further speeds too: their trims' own unknowns (asb.Trim's alpha and elevator) otherwise start at
    # zero, untrimmed, whatever the guess (since attempt 8 of round 12: violations of 13 at every start, and one
    # trim's L/D at -3 against 6)
    for i, trim in enumerate(polar):
        for expression, key in [
            (trim.op_point.alpha_deg, "polar_alphas"),
            (trim.deflections_deg["Elevator"], "polar_elevators"),
        ]:
            if key in g and np.size(g[key]) == len(polar):
                opti.set_initial(expression, np.ravel(g[key])[i])

    ### Stability, at the design point
    aero = analysis(
        airplane=design_point.airplane, op_point=design_point.op_point
    ).run_with_stability_derivatives()
    static_margin_local = (aero["x_np"] - mass_props.x_cg) / mac

    def static_margin_at(trim):
        """Over +-`stability_alpha_step` about a trimmed glide, in the wing's shape there, by the trim's own analysis. Moments
        are about the CG (asb.Trim puts xyz_ref there) and c_ref is the MAC."""
        return trim.get_static_margin(alpha_step_deg=settings.stability_alpha_step)

    static_margin = static_margin_at(design_point)
    # At every other glide too. Held at the design point only, the optimizer put that point on a kink of the wing's lift
    # curve: attempt 12's designs had +0.08 there and -0.14 to 0 at 0.9 and 1.1-1.4 times its speed
    if free:
        glides = [(1.0, design_point), *zip(settings.speed_ratios, envelope), *zip(extra_ratios, polar)]
        glides = sorted(glides, key=lambda pair: pair[0])  # Slowest first
        slow_glides = [trim for ratio, trim in glides if ratio <= 1.4]  # As one circles and searches
        glides = [trim for _, trim in glides]
        static_margins = np.array(  # And in the climb, faster than most of them (the propeller's own effects left out)
            [static_margin if trim is design_point else static_margin_at(trim) for trim in glides] + [static_margin_at(climb)]
        )
    modes = modes_on_path(design_point.airplane, design_point.op_point, mass_props, aero, gamma)
    all_modes = [modes]
    if free:
        for ratio, trim, path in zip(settings.speed_ratios, envelope, envelope_gammas):
            if ratio in settings.mode_speed_ratios:
                derivatives = analysis(airplane=trim.airplane, op_point=trim.op_point).run_with_stability_derivatives()
                all_modes.append(modes_on_path(trim.airplane, trim.op_point, mass_props, derivatives, path))

    climb_spiral = None
    if free and settings.climb_spiral_time_to_double_min is not None:
        derivatives = analysis(airplane=climb.airplane, op_point=climb.op_point).run_with_stability_derivatives()
        climb_spiral = _slow_lateral_margin(climb.airplane, climb.op_point, mass_props, derivatives, climb.flight_path_angle_deg,
                                            np.log(2) / settings.climb_spiral_time_to_double_min)

    ### Tail volumes and Drela's spiral parameter B, for rudder-only roll control
    vtail_area = design.vtail.area()
    tail_arm = design.vtail.aerodynamic_center()[0] - mass_props.x_cg
    horizontal_tail_volume = (
        vtail_area * np.cosd(p["vtail_dihedral"]) ** 2 * tail_arm / (wing_area * mac)
    )
    vertical_tail_volume = (
        vtail_area * np.sind(p["vtail_dihedral"]) ** 2 * tail_arm / (wing_area * p["span"])
    )
    slowest = envelope[int(np.argmin(np.array(settings.speed_ratios)))]  # The highest lift coefficient flown
    roll_control_CL = np.fmax(design_point.aero["CL"], slowest.aero["CL"])
    spiral_parameter = tail_arm * p["wing_dihedral"] / (p["span"] * roll_control_CL)
    roll_control = vertical_tail_volume * structure.fin_effectiveness(p) * spiral_parameter

    ### Manufacturing
    root_chord = p["wing_chords"][0]  # The root's trailing edge is at x = root_chord: its leading edge is the origin
    tip_thickness = geo.wing_airfoil_at(p, 0.9).max_thickness() * geo.wing_chords(p, 0.9)[0]
    boom_length = p["x_tail"] - p["x_nose"]
    foam_wing = p["wing_construction"] in ("cast_foam", "foam_core", "xps_core")  # Cast or cut to the airfoil's shape

    ### Structure (feather.structure): strength at the ultimate load, and aeroelastic stability and
    # static stability up to the dive speed, with V_D from the lowest drag coefficient in the envelope
    if not is_2026_construction(p):  # The tube spar and the shell or core that shares its moment
        stresses = structure.ultimate_stresses(wing_structure, weight)
        has_spar = np.flatnonzero(wing_structure["has_spar"]).tolist()
        shares = np.flatnonzero(wing_structure["shares"][:-1]).tolist()  # Not at the tip, where the moment is zero
        spar_room = wing_structure["depth"] - p["spar_diameters"] - 2 * wing_structure["cover"]
    CD_min = envelope[-1].aero["CD"] + parasite_drag_area(p, speed * ratios[-1]) / wing_area
    dive_speed = structure.dive_speed(mass_props.mass, wing_area, CD_min)
    aeroelastic_q = 0.5 * structure.RHO * (structure.AEROELASTIC_MARGIN * dive_speed) ** 2
    tail_reversal_q = structure.tail_panel_reversal_dynamic_pressure(p, p["vtail_sheet_thickness"])
    tail_divergence_margin = structure.tail_panel_divergence_margin(p, p["vtail_sheet_thickness"], aeroelastic_q)
    vtail_sheet_loads = np.concatenate(list(structure.vtail_sheet_loads(p, 0.5 * structure.RHO * dive_speed**2).values()))

    vtail_tip_push = structure.vtail_tip_push(p)

    # A rudder that is small, or moves little, turns the airplane less than the fin says (`roll_control`, a rule for rudders as usual): its force at full throw, at the turn's speed, over
    # that of one of 42% of the chord at 25 deg, which has flown in the simulator. Each with the panel 5 deg into the sideslip that the rudder makes, half of what that one holds, as the
    # mean over the way there. By the section itself, whose force stops growing where the flow leaves it: unslipped, at some 30 deg with the hinge at half of the chord, 20 to 25 at 35%,
    # 15 at 25% (NeuralFoil, and XFoil)
    travel = geo.ruddervator_travel(p)
    tail_chord = geo.vtail_panel_area(p) / p["vtail_panel_span"]
    thrown = geo.tail_airfoil(p).get_aero_from_neuralfoil(
        alpha_deg=-5 * np.ones(2), Re=turn.op_point.reynolds(tail_chord), model_size=settings.model_size,
        control_surfaces=[asb.ControlSurface(name="Rudder", hinge_point=np.array([geo.vtail_mean_hinge(p), 0.58]), deflection_deg=np.array([travel, hw.ruddervator_travel]))])["CL"]
    rudder_force = thrown[0] / thrown[1]
    # What holds a ruddervator, over what the servo gives (`structure.servo_load`), as the servos' bench test has it: at full travel at the fastest glide's speed, which
    # covers the glides and the climb there; at the turn's two throws; and at the dive speed with the elevator of each glide, where the flying limits allow no more
    held = [(speed * ratios.max(), travel), *[(turn_speed, turn.deflections_deg["Elevator"] + sign * turn.deflections_deg["Rudder"]) for sign in (1, -1)]]
    held += [(dive_speed, t.deflections_deg["Elevator"]) for t in [design_point, *envelope, *polar]]
    linkage_play = np.degrees(2 * hw.hole_play / geo.horn_arm(p))  # [deg] Of a ruddervator, the wire loose in its two holes
    servo_loads = np.array([hw.servo_margin * structure.servo_load(p, *at) / hw.servo_force for at in held])

    tail_lift_slope = structure.helmbold(geo.vtail_aspect_ratio(p))
    wing_lift_slope = structure.helmbold(wing_aspect_ratio)
    # The tail's part of the static margin, and the part of it that the flexible boom keeps at V_D
    tail_part = (
        horizontal_tail_volume
        * tail_lift_slope
        / wing_lift_slope
        * (1 - 2 * wing_lift_slope / (np.pi * wing_aspect_ratio))  # Downwash
    )
    boom_flex = structure.tail_flex_factor(
        p,
        0.5 * structure.RHO * dive_speed**2,
        tail_lift_slope * np.cosd(p["vtail_dihedral"]) ** 2,
        vtail_area,
        design.vtail.aerodynamic_center()[0] - geo.wing_mount_end(p),
    )
    static_margin_dive = static_margin - (1 - boom_flex) * tail_part
    # The tail rolling the boom over (structure.tail_roll_moment_per_q) at 1.2 V_D, where the wing flies near
    # its zero-lift angle and the flow meets the tail from above: its angle to the boom, from the design point's
    # along the wing's lift slope, less the downwash
    CL_aeroelastic = weight / (aeroelastic_q * wing_area)
    flow_angle_aeroelastic = (
        design_point.op_point.alpha_deg
        - 180 / np.pi * (design_point.aero["CL"] - CL_aeroelastic) / wing_lift_slope
        - 180 / np.pi * 2 * CL_aeroelastic / (np.pi * wing_aspect_ratio)
    )
    tail_roll = (
        aeroelastic_q
        * structure.tail_roll_moment_per_q(p, flow_angle_aeroelastic)
        * structure.boom_torsional_compliance(p)
    )  # Below 1, the boom holds the tail at 1.2 V_D
    # The boom's twist under full rudder at the top of the envelope: the V-tail's moment about the boom by
    # AeroBuildup on the tail alone, at the trim's angle of attack, without downwash (as
    # analysis.structures.tail_boom), times the boom's compliance
    tail_alone = asb.Airplane(
        wings=[design.vtail], xyz_ref=[root_chord, 0, geo.boom_z(p)], s_ref=1, c_ref=1, b_ref=1
    ).with_control_deflections(deflections_deg={"Rudder": twisting_rudder(p, settings)})
    rudder_moment = analysis(
        airplane=tail_alone,
        op_point=asb.OperatingPoint(velocity=speed * ratios[-1], alpha_deg=envelope[-1].op_point.alpha_deg),
    ).run()["M_g"][0]
    boom_twist = np.degrees(structure.boom_torsional_compliance(p) * np.abs(rudder_moment))

    ### Stall progression and the margins to the stall (feather.handling). The damping in roll the wing keeps as it
    # stalls, against NACA TN 713's marginal wing (`criterion_damping`): in straight flight, at the slowest speed of the
    # envelope, and in the design turn (its rates, sideslip and speed), against that wing in the same turn. And the
    # flight below the stall onset, in lift: the slowest speed of the envelope in straight flight, and the turn as far
    # above its own stall speed (10%).
    eta = geo.wing_stations(p)
    chords = geo.wing_chords(p)
    built_in_twist = geo.wing_twists(p)
    slow = int(np.argmin(ratios))
    if settings.stall_requirements:
        stall_airfoil = mean_chord_airfoils(p, mac)
        chords_air = air_chords(p)
        wing_args = dict(
            eta=eta, half_span=p["span"] / 2, chord=chords_air, dihedral=p["wing_dihedral"], airfoil=stall_airfoil,
            x=geo.wing_leading_edge_x(p, chords, eta) + chords_air / 4, xyz_ref=mass_props.xyz_cg, model_size=settings.model_size,
        )
        stall_straight = handling.stall_margins(
            asb.OperatingPoint(velocity=speed * ratios[slow], alpha_deg=envelope[slow].op_point.alpha_deg),
            twist=built_in_twist + envelope_twists[slow], **wing_args,
        )
        stall_turn = handling.stall_margins(
            handling.steady_turn(turn_speed, turn.op_point.alpha_deg, turn.op_point.beta_deg, settings.turn_bank_angle, turn_gamma),
            twist=built_in_twist + turn_twist, straight=stall_straight, **wing_args,
        )

    ### The wing's construction (feather.constructions): its members' strength and stability under their loads, and
    # Peter's hands-on hours to build it
    if is_2026_construction(p):
        construction_settings, construction_variables = constructions.settings_of(p), constructions.variables_of(p)
        mass_per_length, _ = structure.mass_per_length(wing_structure)
        load_1g = structure.lift_per_length(wing_structure, weight) - hw.g * mass_per_length
        moment_1g = structure.bending_moment(wing_structure, load_1g)
        from_tip, _ = structure._cumulative_matrices(wing_structure["eta"])
        shear_1g = wing_structure["half_span"] * np.dot(from_tip, load_1g)
        strip_force_1g = structure.strip_force(wing_structure, load_1g)
        # The aft section's load about the spar at the ultimate load, the worse of: the limit load factor at the stall
        # (each station's lift, times the aft section's share of a section's moment at the stall onset, by NeuralFoil
        # at the mean chord), and the dive speed's dynamic pressure on the aft load of the envelope's fastest speed
        # (where the lift is low, the camber's aft load stays)
        x_spar = p["spar_x_over_c"]
        stall_alpha = stall_straight["alpha_stall"] if settings.stall_requirements else envelope[slow].op_point.alpha_deg + 3
        mac_air = mean_chord_airfoil(p, mac)
        stall_aero = mac_air.get_aero_from_neuralfoil(
            alpha_deg=stall_alpha, Re=asb.OperatingPoint(velocity=speed * ratios[slow]).reynolds(mac), model_size=settings.model_size
        )
        aft_share_stall = aft_moment_coefficient(stall_aero, x_spar) / stall_aero["CL"]  # [m of moment per m of chord]
        aft_stall = structure.N_LIMIT * structure.lift_per_length(wing_structure, weight) * chords * aft_share_stall
        _, fast_aero = section_aero(design, speed * ratios[-1], envelope[-1].op_point.alpha_deg, 1.0, settings.model_size)
        aft_dive = 0.5 * structure.RHO * dive_speed**2 * chords**2 * aft_moment_coefficient(fast_aero, x_spar)
        aft_ultimate = structure.FACTOR_OF_SAFETY * np.softmax(aft_stall, aft_dive, softness=2e-3)
        # The torque at the dive speed, for the D-box's shear, the larger of a dive at no lift and of 1 g, each at the angle
        # of attack that carries it there: the section's moment changes fast with it at low lift. (With the moment at twice
        # the min-sink speed, the torque of A1_h5_b5, in round 14d, nearly cancelled at 1 g: 1.65 times the D-box's
        # capacity at the angle it flies.)
        q_dive = 0.5 * structure.RHO * dive_speed**2
        torques, dive_alphas = [], []
        for i, n in enumerate((0.0, 1.0)):
            CL_dive = n * weight / (q_dive * wing_area)
            start_alpha = envelope[-1].op_point.alpha_deg - 180 / np.pi * (envelope[-1].aero["CL"] - CL_dive) / wing_lift_slope
            saved = np.ravel(g.get("dive_alphas", []))
            alpha_dive = opti.variable(init_guess=float(saved[i]) if len(saved) == 2 else float(opti.value(start_alpha, opti.initial())),
                                       lower=-20, upper=20)
            dive_alphas.append(alpha_dive)
            _, dive_aero = section_aero(design, dive_speed, alpha_dive, n, settings.model_size)
            opti.subject_to(dive_aero["CL"] == CL_dive)
            torques.append(structure.torque(wing_structure, q_dive, dive_aero["CM"], n * weight, n, wing_lift_slope))
        torque_dive = np.softmax(*[(t**2 + 1e-4**2) ** 0.5 for t in torques], softness=1e-3)
        construction_constraints = constructions.constraints(
            wing_structure["section"], construction_variables, moment_1g, structure.N_ULTIMATE * moment_1g,
            structure.N_ULTIMATE * shear_1g, aft_ultimate, torque_dive, strip_force_1g,
        )
        x_spar_line = geo.wing_leading_edge_x(p, chords, eta) + x_spar * chords
        root_joint = constructions.root_joint_depth(
            geo.wing_airfoil_at(p, 0.0), wing_structure["section"], structure.N_ULTIMATE * moment_1g[0],
            (x_spar_line[-1] - x_spar_line[0]) / (p["span"] / 2), p["wing_dihedral"], x_spar)
        if "cap_ends" in p:
            construction_constraints.update(
                constructions.cap_end_constraints(p, wing_structure, moment_1g, shear_1g, structure.N_ULTIMATE, strip_force_1g)
            )
        construction_constraints.update(constructions.skin_end_constraints(p, wing_structure, moment_1g, torque_dive, strip_force_1g))
        build = constructions.build(eta, chords, p["span"] / 2, geo.wing_airfoil_at(p, eta), construction_settings,
                                    construction_variables, x_spar)
        build_hours = build["hours"]
    else:
        build_hours = 0.0

    ### The objective, in points (`Settings`): 100 times a logarithm, so that a point is 1%, whatever the airplane's size
    total_ascent = usable_charge / (climb_drain / climb_rate + hw.avionics_current / sink_rate)
    wing_divergence_margin = structure.divergence_margin(wing_structure, wing_lift_slope, aeroelastic_q)
    with structure.balsa_moduli(structure.BAD_CASE["balsa"]):
        soft_wing = wing_structure_of(p)
    # At V_D, the dynamic pressure over that at which the wing twists off in the bad case
    bad_case = 1 - structure.divergence_margin(soft_wing, wing_lift_slope, aeroelastic_q / structure.AEROELASTIC_MARGIN**2, structure.BAD_CASE["lift_ahead"])
    bad_case_ratio = np.softmax(bad_case, 1e-3, softness=1e-3)
    # The straight glide nearest in speed to the design turn's, about 1.25 times the design point's (the load factor, and the turn's own optimum)
    beside_turn = min([(1.0, design_point), *zip(settings.speed_ratios, envelope), *zip(extra_ratios, polar)], key=lambda q: abs(q[0] - 1.25))[1]
    points = dict(
        straight=100 * (1 - settings.objective_turn_weight) * np.log(objective_sink_rate / SINK_REFERENCE[0]),
        turn=100 * settings.objective_turn_weight * np.log(turn_sink_rate / SINK_REFERENCE[1]),
        hours=settings.points_per_hour * build_hours,
        span=settings.points_per_span * p["span"],
        height=-settings.points_for_height * np.log(np.softmax(total_ascent, 50.0, softness=5.0) / HEIGHT_REFERENCE),
        # The square root of the ratio is that of the speeds
        divergence=-settings.points_for_divergence * settings.divergence_enough * (1 - bad_case_ratio ** (0.5 / settings.divergence_enough)),
        trim=settings.points_for_trim * (turn.deflections_deg["Elevator"] - beside_turn.deflections_deg["Elevator"]) ** 2,
        ballast=settings.ballast_penalty * p["ballast_mass"] / 1e-3,
    )
    if foam_wing:
        points["tip_thickness"] = settings.tip_thickness_penalty * np.softmax(0, (settings.tip_thickness_preferred - tip_thickness) / 1e-3, softness=0.1) ** 2
    chord_roughness, twist_roughness = geo.wing_roughness(p)
    smoothing = settings.chord_roughness_weight * chord_roughness + settings.twist_roughness_weight * twist_roughness
    rib_edge_misfit = 0.0  # Root mean square over the chord, the root's airfoil and the tip's [chords]
    if is_2026_construction(p) and not constructions.settings_of(p).bottom_covered:
        x, ends = onp.linspace(0.01, 0.99, 99), [geo.wing_chords(p, eta_)[0] for eta_ in ([0.0, 1.0] if len(shape_airfoils) == 2 else [0.0])]
        apart = [a.lower_coordinates(x)[:, 1] - constructions.rib_edge(a, x, c, construction_settings, construction_variables, x_spar)
                 for a, c in zip(shape_airfoils, ends)]
        misfit = sum(np.sum(z**2) for z in apart) / sum(len(x) for _ in apart)
        smoothing = smoothing + settings.rib_edge_weight * misfit
        rib_edge_misfit = (misfit + 1e-12) ** 0.5
    points["smoothing"] = smoothing
    if free:
        opti.minimize(POINT * sum(points.values()))
    else:  # Analysis: the glides, the turn at its own best speed and the best climb, which share no unknowns
        opti.minimize(sink_rate + turn_sink_rate - 1e-3 * climb_rate)

    trims = [design_point, *envelope, turn, *polar, *robust]
    # The requirements, by name, so that their Lagrange multipliers can be reported: each is the rate at
    # which the objective would fall if the requirement were relaxed by one unit of its own measure.
    # In analysis too, the minimum sink is sought where NeuralFoil trusts itself, as in the optimization.
    requirements = dict(
        design_confidence=design_point.aero["wing_aero_components"][0].analysis_confidence >= settings.design_confidence_min
    )
    if free:
        # The elevator's moment by thin-airfoil theory: at the trims of three designs 0 to 30% more than AeroBuildup's, 46% at the worst (the hinge at 58% of the
        # chord, at 2 V0), whose sections, at these Reynolds numbers, lose the more to the flow behind the hinge the narrower the ruddervator is
        elevator_power = horizontal_tail_volume * tail_lift_slope * structure.ruddervator_effectiveness(p) * np.pi / 180  # [1/deg]
        speed_margins = np.array([
            elevator_power * (faster.deflections_deg["Elevator"] - slower.deflections_deg["Elevator"]) / (slower.aero["CL"] - faster.aero["CL"])
            for slower, faster in zip(glides[:-1], glides[1:])])
        if settings.rudder_pitch_max is not None:
            pitches = []
            for trim in slow_glides:
                turned = trim.airplane.with_control_deflections(deflections_deg={"Elevator": trim.deflections_deg["Elevator"], "Rudder": 10.0})
                turned.xyz_ref = trim.airplane.xyz_ref
                pitches.append((analysis(airplane=turned, op_point=trim.op_point).run()["Cm"] - trim.aero["Cm"]) / elevator_power)
            rudder_pitches = np.array(pitches)  # [deg]
            requirements.update(rudder_pitch=np.abs(rudder_pitches) <= settings.rudder_pitch_max)
        if settings.free_wing_angle:
            root_tail, root_seat = constructions.root_over_boom(p)
        requirements.update(
            wing_chords=p["wing_chords"] >= 0,
            **({"wing_chords_concave": geo.chord_bends(p) <= 0} if settings.chords_concave and settings.free_planform else {}),
            boom_length=boom_length <= settings.boom_length_max,
            # The pod's shell ends on the boom ahead of the wing's mount; under the wing's leading edge it is down to the boom:
            pod_clearance=p["x_nose"] + geo.pod_size(p)["end"] + 1e-3 + geo.wing_mount_slide - geo.wing_mount_front * p["wing_chords"][0] <= 0,
            # A nose-up root's trailing edge stands clear of what runs along the boom, and its front screw has its thread over the sleeve, each as a share of what it asks:
            **(dict(boom_clearance=root_tail / hw.wing_tail_room >= 1, mount_screw=root_seat / hw.wing_front_seat >= 1) if settings.free_wing_angle else {}),
            static_margin=static_margins >= settings.static_margin_min,  # At every glide
            static_margin_dive=static_margin_dive >= 0,
            spiral=np.array([m["spiral"]["eigenvalue_real"] for m in all_modes]) <= np.log(2) / settings.spiral_time_to_double_min,
            dutch_roll=np.array([m["dutch_roll"]["damping_ratio"] for m in all_modes]) >= settings.dutch_roll_damping_min,
            dutch_roll_decay=np.array([m["dutch_roll"]["damping_ratio"] * m["dutch_roll"]["natural_frequency"] for m in all_modes]) >= settings.dutch_roll_decay_min,
            short_period=modes["short_period"]["damping_ratio"] >= settings.short_period_damping_min,
            roll_control=roll_control >= settings.roll_control_min,
            rudder_force=roll_control * rudder_force >= settings.roll_control_min,
            horizontal_tail_volume=horizontal_tail_volume >= settings.horizontal_tail_volume_min,
            turn_sideslip=np.abs(turn.op_point.beta_deg) <= settings.turn_sideslip_max,
            climb_rate=climb_rate >= settings.climb_rate_min,
            climb_current=power["battery_current"] <= hw.esc_current_max,
            battery_current=climb_drain <= battery["current_max"],
            total_ascent=usable_charge * climb_rate * sink_rate
            >= settings.total_ascent_min * (climb_drain * sink_rate + hw.avionics_current * climb_rate),
            LD=np.array([lift_to_drag(trim) for trim in trims]) >= settings.LD_min,
            confidence=np.array([trim.aero["analysis_confidence"] for trim in trims]) >= settings.confidence_min,
            # The glides, and the climb on the motor (the thrust line's moment and the slipstream trim it too)
            trim_deflection=np.abs(np.array([t.deflections_deg["Elevator"] for t in [design_point, *envelope, climb]]))
            <= settings.trim_deflection_max,
            speed_margin=speed_margins >= settings.speed_margin_min,
            **({} if climb_spiral is None else dict(climb_spiral=climb_spiral >= 0)),
            turn_deflection=np.array(
                [
                    np.abs(turn.deflections_deg["Elevator"] + sign * turn.deflections_deg["Rudder"])
                    for sign in [1, -1]
                ]
            )
            <= settings.turn_deflection_max + travel - hw.ruddervator_travel,
        )
        if is_2026_construction(p):
            # Each member of the construction under its loads (`constructions.constraints`), and the airfoil's surfaces
            # apart everywhere, so that its ribs can be cut: every other limit on its shape comes from the structure it
            # holds and the air it meets. The surfaces as one smooth minimum (at most the least thickness, so none
            # crosses): pointwise, where the optimizer thins the aft section to nothing (the ribs of an open bottom are
            # structure only), dozens of the 99 were active at once with nearly parallel gradients, and the multipliers
            # ran to 1e11 (round 12). Likewise the caps' layers are not held stepped down here: the moment falls
            # outboard, so the relaxed layers do, and the rounding after the solve steps them (round12.py); the
            # constraint duplicated the bounds where the outer stations' layers reached zero.
            requirements.update({f"wing_{name}": value >= 0 for name, value in construction_constraints.items()})
            if p["wing_construction"] in ("A", "A'"):
                requirements.update(root_joint=root_joint * 1e3 >= 0)  # [mm]
            if np.is_symbolic(p.get("cap_ends")):  # 1 >= the second layer's end >= the third's ... >= 0
                requirements["cap_ends_in_order"] = -np.diff(np.concatenate([np.ones(1), p["cap_ends"], np.zeros(1)])) >= 0
            if raw_cambers:  # The flex within the flap model's range in every trim, as a bounded margin
                requirements["aft_flex_in_range"] = np.concatenate([
                    constructions._margin(CAMBER_MAX, raw, 0.1) for raw in raw_cambers
                ]) >= 0
            thickness = [a.local_thickness(np.linspace(0.01, 0.99, 99))[i] for a in shape_airfoils for i in range(99)]
            requirements["airfoil_surfaces_apart"] = np.softmin(*thickness, softness=1e-4) >= 0
            if settings.convex_top and settings.free_airfoil:
                # The film pulled over a hollow top bridges it, and the sheet of the nose bends one way only. At the root and the
                # tip: between them the sides are blended linearly, and so is this. Times x^1.5, as which it grows at the nose
                x = CONVEX_TOP_X
                requirements["airfoil_top_convex"] = np.concatenate([
                    geo.upper_curvature(a, x) * x**1.5 for a in shape_airfoils]) <= 0
            if settings.convex_nose_bottom and settings.free_airfoil:  # To where the start has its spar
                x = CONVEX_TOP_X[CONVEX_TOP_X < float(start["spar_x_over_c"]) + 0.01]
                requirements["airfoil_nose_bottom_convex"] = np.concatenate([
                    geo.upper_curvature(a, x, lower=True) * x**1.5 for a in shape_airfoils]) >= 0
            # The nose no sharper than the build holds (`hw.leading_edge_radius_min`), at the root and at the tip, each
            # at its own chord: round 12's optimum had 0.06% of the chord (0.12 mm at the root), riding a 2-degree spike
            # of NeuralFoil's polar at its confidence floor
            end_chords = [geo.wing_chords(p, 0.0)[0], geo.wing_chords(p, 1.0)[0]]
            requirements["leading_edge_radius"] = np.array(
                [a.LE_radius() * c for a, c in zip(shape_airfoils if len(shape_airfoils) == 2 else shape_airfoils * 2, end_chords)]
            ) / hw.leading_edge_radius_min >= 1  # (As a share: in metres, a nose of 7 um missed it by less than `FEASIBLE`)
        else:
            requirements.update(
                    spar_strength=stresses["spar"][has_spar] / hw.spar_flexural_strength <= 1,
                    wing_strength=stresses["shared"][shares] / wing_structure["strength"][shares] <= 1,
                    spar_fit=spar_room[has_spar] >= 0,
                    spar_stepped_down=p["spar_diameters"][has_spar[1:]] <= p["spar_diameters"][has_spar[:-1]],
                    # Nowhere thinner than the thinnest trailing edge that can be built: without it, a built-up
                    # wing's surfaces crossed (-2.8% of the chord at 70%), and NeuralFoil scored it all the same
                    airfoil_TE_thickness=np.concatenate([a.local_thickness(np.linspace(0.05, 0.9, 18)) for a in shape_airfoils])
                    >= settings.airfoil_TE_thickness_min,
                    airfoil_LE_radius=np.array([a.LE_radius() for a in shape_airfoils]) >= settings.airfoil_LE_radius_min,
            )
        if settings.stall_requirements:
            requirements.update(
                stall_progression=stall_straight["criterion_damping"] >= settings.stall_progression_min,
                stall_progression_turn=stall_turn["criterion_damping"] >= 0,
                # In lift, as Anderson's method states it (NACA R-572): the wing's lift at its stall onset at least
                # what it carries at the slowest speed of the envelope, and in the turn at least the turn's over that
                # speed's ratio squared, so that both fly as far above their own stall speed. Not in angle of
                # attack: near the stall AeroBuildup's lift curve bends and the lifting line's stays straight, 4.4 deg
                # apart at the same lift at 0.9 of min sink on round 12's B' start, which an angle margin counted
                # against the wing. As a difference over the start's weight, never over a trim's lift, which an
                # iterate can take through zero.
                stall_margin=(stall_straight["L_stall"] - envelope[slow].aero["wing_aero_components"][0].L) / weight_ref >= 0,
                stall_margin_turn=(stall_turn["L_stall"] * ratios[slow] ** 2 - turn.aero["wing_aero_components"][0].L) / weight_ref >= 0,
            )
        if settings.variant == "clean_sheet":  # A balsa tail (the 2023 one is printed)
            requirements["tail_reversal"] = tail_reversal_q / aeroelastic_q >= 1
            requirements["tail_divergence"] = tail_divergence_margin >= 0
            vtail_aspect_ratio = geo.vtail_aspect_ratio(p) / geo.vtail_aspect_ratio_2023
            requirements["vtail_aspect_ratio_min"] = vtail_aspect_ratio >= settings.vtail_aspect_ratio_bounds[0]
            requirements["vtail_aspect_ratio_max"] = vtail_aspect_ratio <= settings.vtail_aspect_ratio_bounds[1]
            # The tail adapter holds the panels at the ultimate tail load at the dive speed
            adapter = structure.vtail_adapter_margins(p, 0.5 * structure.RHO * dive_speed**2)
            requirements["vtail_adapter_bearing"] = adapter["bearing"] <= 1
            requirements["vtail_adapter_cheeks"] = adapter["cheeks"] <= 1
            # And so does the panels' sheet: load over strength at most 1, as a bounded margin, since a chord that an
            # iterate shrinks to nothing sends the ratio to infinity
            requirements["vtail_sheet_strength"] = constructions._margin(1, vtail_sheet_loads, 1e-6) >= 0
            # The ruddervator starts, and the adapter's tab ends, short of the panel's next station
            requirements["vtail_root"] = (geo.vtail_moving_root_limit(p) - geo.vtail_root_end(p)) / p["vtail_panel_span"] >= 0
            # From there out, the ruddervators clear each other at full throw (at the next station by `vtail_root`)
            # No wider at the tip than at the root: AeroBuildup does not resolve how the chord is spread along the panel, and the
            # lighter adapter of a narrow root (round 14: 76 mm at the root, 170 at the tip) is no reason to trust it there. The
            # rectangle that rides this bound is no artefact of it: by a vortex lattice with NeuralFoil's sections, the trims and the
            # tail's size solved again on feather, a straight taper is worth 0 to 0.2 mm/s of 236. It adds 4% to the panels' lift
            # slope in pitch (AeroBuildup: -1%), but takes 1 to 3% off that in yaw, which sizes the tail (`roll_control`)
            requirements["vtail_taper"] = p["vtail_chords"][-1] <= p["vtail_chords"][0]
            # At the tip the ruddervator still holds its half of the hinge's tape, the bevel and the sanded rear, and the fixed part its rounded front, with its half of the tape partly on that
            if geo.has_sheet_tail(p):
                rear, front = geo.vtail_least_chords(p)
                fixed = np.ones(geo.vtail_n_stations) * geo.vtail_hinge_fraction(p) * p["vtail_chords"]
                requirements["vtail_tip_ruddervator"] = p["vtail_chords"][-1] - fixed[-1] >= rear
                requirements["vtail_tip_fixed"] = fixed[-1] >= front
                requirements["vtail_horn_room"] = geo.vtail_horn_room(p) / p["vtail_panel_span"] >= 0
            if settings.vtail_tip_push_min:
                requirements["vtail_tip_push"] = vtail_tip_push / settings.vtail_tip_push_min >= 1
            requirements["servo_load"] = servo_loads <= 1
            requirements["servo_stroke"] = 2 * geo.horn_arm(p) * np.sind(travel) / hw.servo_stroke <= 1
            requirements["horn_clearance"] = geo.horn_clearance(p) / (hw.ruddervator_gap / 2) >= 1
            requirements["linkage_play"] = linkage_play <= settings.linkage_play_max
            requirements["vtail_ruddervators_clear"] = geo.vtail_ruddervator_clearance(p)[2:] / p["vtail_panel_span"] >= 0
        requirements["tail_roll"] = tail_roll <= 1
        # The wing's torsional divergence, up to 1.2 V_D (CS 22.629; feather.structure)
        if settings.divergence_requirement:
            requirements["wing_divergence"] = structure.divergence_margin(
                wing_structure, wing_lift_slope, structure.DIVERGENCE_SPEED_RATIO**2 * aeroelastic_q) >= 0
            requirements["wing_divergence_bad_case"] = bad_case <= 1
        requirements["boom_twist"] = boom_twist <= settings.boom_twist_max
        if foam_wing:
            # Of the root's airfoil and the tip's: between them, the bulge and the thickness, linear in the surfaces, hold
            # exactly; the spread, against the maximum thickness, nearly
            requirements.update(
                airfoil_thickness=np.array([a.max_thickness() for a in shape_airfoils]) >= settings.airfoil_thickness_min,
                airfoil_thickness_spread=np.concatenate([
                    a.local_thickness(np.linspace(0.05, 0.7, 27)) - settings.airfoil_relative_thickness_min * a.max_thickness()
                    for a in shape_airfoils]) >= 0,
                # No bulges behind the thickest point, which cast foam would not fill:
                airfoil_no_bulge=np.concatenate([np.diff(a.local_thickness(np.linspace(0.3, 0.95, 27))) for a in shape_airfoils]) <= 0,
            )
    multipliers = {f"multiplier_{name}": opti.subject_to(constraint, name=name) for name, constraint in requirements.items()}
    multipliers = {k: [v_ / POINT for v_ in v] if isinstance(v, list) else v / POINT for k, v in multipliers.items()}  # In points per unit
    lifted_residuals = dict(_lifted)

    outputs = dict(
        span=p["span"],
        mass=mass_props.mass,
        x_cg=mass_props.x_cg,
        sink_rate=sink_rate,
        speed=speed,
        gamma=gamma,
        CL=design_point.aero["CL"],
        LD=lift_to_drag(design_point),
        alpha=design_point.op_point.alpha_deg,
        elevator=design_point.deflections_deg["Elevator"],
        reynolds=design_point.op_point.reynolds(mac),
        envelope_speeds=speed * ratios,
        envelope_LD=np.array([lift_to_drag(trim) for trim in envelope]),
        envelope_sink_rates=np.array(
            [-speed * ratio * np.sind(gamma_i) for ratio, gamma_i in zip(ratios, envelope_gammas)]
        ),
        envelope_gammas=np.array(envelope_gammas),
        envelope_alphas=np.array([trim.op_point.alpha_deg for trim in envelope]),
        envelope_elevators=np.array([trim.deflections_deg["Elevator"] for trim in envelope]),
        envelope_confidence=np.array([trim.aero["analysis_confidence"] for trim in envelope]),
        objective_sink_rate=objective_sink_rate,
        objective=sum(points.values()),
        **{f"points_{k}": v for k, v in points.items()},
        turn_speed=turn_speed,
        short_period_damping=modes["short_period"]["damping_ratio"],
        polar_speeds=speed * np.array(extra_ratios) if extra_ratios else np.zeros(0),
        polar_sink_rates=np.array([-speed * r * np.sind(gm) for r, gm in zip(extra_ratios, polar_gammas)]) if extra_ratios else np.zeros(0),
        polar_gammas=np.array(polar_gammas) if extra_ratios else np.zeros(0),
        polar_alphas=np.array([t.op_point.alpha_deg for t in polar]) if extra_ratios else np.zeros(0),
        polar_elevators=np.array([t.deflections_deg["Elevator"] for t in polar]) if extra_ratios else np.zeros(0),
        polar_twists=np.concatenate(polar_twists) if extra_ratios else np.zeros(0),
        nominal_sink_rate=nominal_sink_rate,  # The band's at n_crit 9 (objective_sink_rate's mean is over extra_n_crits too)
        **(dict(
            robust_sinks=np.array(robust_sinks), robust_gammas=np.array(robust_gammas),  # n_crit by n_crit, by speed
            robust_alphas=np.array([t.op_point.alpha_deg for t in robust]),
            robust_elevators=np.array([t.deflections_deg["Elevator"] for t in robust]),
            robust_twists=np.concatenate(robust_twists),
        ) if conditions else {}),
        turn_sink_rate=turn_sink_rate,
        turn_radius=turn_speed**2 / (hw.g * np.tand(settings.turn_bank_angle)),
        turn_LD=lift_to_drag(turn),
        turn_elevator=turn.deflections_deg["Elevator"],
        turn_rudder=turn.deflections_deg["Rudder"],
        turn_sideslip=turn.op_point.beta_deg,
        turn_gamma=turn_gamma,
        turn_alpha=turn.op_point.alpha_deg,
        climb_rate=climb_rate,
        climb_speed=climb_speed,
        climb_alpha=climb.op_point.alpha_deg,
        climb_elevator=climb.deflections_deg["Elevator"],
        climb_current=power["battery_current"],
        battery_capacity=battery["capacity"],
        battery_mass=battery["mass"],
        total_ascent=total_ascent,
        climb_rpm=power["rpm"],
        static_margin=static_margin,
        **(dict(glide_static_margins=static_margins, speed_margins=speed_margins) if free else {}),
        **(dict(rudder_pitches=rudder_pitches) if free and settings.rudder_pitch_max is not None else {}),
        static_margin_local=static_margin_local,
        static_margin_dive=static_margin_dive,
        boom_flex_at_dive=boom_flex,
        horizontal_tail_volume=horizontal_tail_volume,
        vertical_tail_volume=vertical_tail_volume,
        spiral_parameter=spiral_parameter,
        roll_control_CL=roll_control_CL,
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
        wing_confidence=design_point.aero["wing_aero_components"][0].analysis_confidence,
        tail_confidence=design_point.aero["wing_aero_components"][1].analysis_confidence,
        dive_speed=dive_speed,
        wing_divergence_margin=wing_divergence_margin,
        never_exceed_speed=dive_speed / bad_case_ratio**0.5 / structure.AEROELASTIC_MARGIN,  # [m/s], by strip theory
        tail_reversal_speed=(2 * tail_reversal_q / structure.RHO) ** 0.5,
        tail_divergence_margin=tail_divergence_margin,
        vtail_sheet_loads=vtail_sheet_loads,
        vtail_tip_push=vtail_tip_push,
        servo_loads=servo_loads,
        rudder_force=rudder_force,
        linkage_play=linkage_play,
        vtail_aspect_ratio=geo.vtail_aspect_ratio(p),
        **{f"vtail_adapter_{k}": v for k, v in structure.vtail_adapter_margins(p, 0.5 * structure.RHO * dive_speed**2).items()},
        pod_length=geo.pod_size(p)["length"],
        pod_wetted_area=geo.pod_wetted_area(p),
        boom_twist=boom_twist,
        tail_roll_divergence_speed=structure.AEROELASTIC_MARGIN * dive_speed / np.fmax(tail_roll, 1e-6) ** 0.5,
        **(
            dict(root_joint_spare_depth=root_joint, **{f"wing_{k}": v for k, v in construction_constraints.items()}, aft_moment_ultimate=aft_ultimate, torque_dive=torque_dive,
                 dive_alphas=np.array(dive_alphas))
            if is_2026_construction(p)
            else dict(spar_stresses=stresses["spar"], wing_stresses=stresses["shared"],
                      wing_strength=wing_structure["strength"], spar_room=spar_room)
        ),
        **(
            dict(
                stall_alpha=stall_straight["alpha_stall"], stall_CL=stall_straight["CL_stall"], stall_eta=stall_straight["eta_stall"],
                stall_margin_07=stall_straight["margin_07"]["right"], stall_criterion=stall_straight["criterion_damping"],
                stall_criterion_outboard=stall_straight["criterion_outboard"]["right"],
                turn_stall_criterion_outboard=np.softmin(*stall_turn["criterion_outboard"].values(), softness=0.005),
                turn_stall_alpha=stall_turn["alpha_stall"], turn_stall_eta=stall_turn["eta_stall"],
                # The stall margins in lift (the requirements stall_margin and stall_margin_turn), >= 0 to pass
                stall_lift_margin=stall_straight["L_stall"] / envelope[slow].aero["wing_aero_components"][0].L - 1,
                turn_stall_lift_margin=stall_turn["L_stall"] * ratios[slow] ** 2 / turn.aero["wing_aero_components"][0].L - 1,
                turn_stall_right=stall_turn["right_stall"], turn_stall_criterion=stall_turn["criterion_damping"],
            )
            if settings.stall_requirements
            else {}
        ),
        build_hours=build_hours,
        span_efficiency=design_point.induced["e"],
        turn_span_efficiency=turn.induced["e"],
        wing_sweep=p.get("wing_sweep", 0.0),
        rib_drag_area=rib_drag_area(p, speed),
        camber=cambers[0] if cambers[0] is not None else np.zeros(n_stations),
        camber_fastest=cambers[len(ratios)] if cambers[0] is not None else np.zeros(n_stations),
        chord_roughness=chord_roughness,
        twist_roughness=twist_roughness,
        rib_edge_misfit=rib_edge_misfit,
        deflection=deflection,
        twist=design_twist,
        envelope_twists=np.concatenate([np.reshape(twist, (-1, 1)) for twist in envelope_twists]),
        turn_twist=turn_twist,
        climb_twist=climb_twist,
        tip_thickness=tip_thickness,
        airfoil_max_thickness=airfoil.max_thickness(),
        airfoil_max_camber=airfoil.max_camber(),
        airfoil_LE_radius=airfoil.LE_radius(),
        airfoil_TE_thickness=airfoil.local_thickness(0.9),
        airfoil_min_thickness=np.min(airfoil.local_thickness(np.linspace(0.05, 0.9, 18))),
        boom_length=boom_length,
        wing_area=wing_area,
        wing_mac=mac,
        wing_aspect_ratio=wing_aspect_ratio,
        **{f"mass_{name}": part.mass for name, part in design.mass_props.items()},
        **multipliers,
    )
    # For diagnosis (not solved for or saved): each requirement by name, and the lifted unknowns' residuals
    outputs["_requirements"] = requirements
    outputs["_lifted"] = lifted_residuals
    return opti, design, outputs


FEASIBLE = 1e-3  # The largest constraint violation of an iterate `_solve` may keep as its result [the constraints' units]


def _solve(opti, design, outputs, verbose, raise_on_failure=False, options=None, max_iter=1000, exact_hessian=True,
           acceptable=None):
    """
    Solves `opti` and returns the design and its performance there. Keeps the best iterate the solver passed: the one of
    least objective among those that met every constraint to `FEASIBLE`, if the solver's last is worse or infeasible
    (AeroSandbox's `on_failure="best"`). L-BFGS reaches the optimum in a few hundred iterations and wanders about it
    without meeting its tolerances; on round 12 two such runs sat within 1e-3 of feasible at 0.206 and 0.214 m/s for 200
    iterations, then raised the barrier parameter, left, and diverged (to a span of 27 mm). Its performance then says so:
    'converged' 0, 'acceptable' 1, 'best_iteration' the iterate's number; 'violation' is the result's largest violation
    and 'solver_objective' the objective the solver minimized, in points. With FEATHER_CHECKPOINT set to a file prefix, the iterate
    is saved every 25 iterations to `<prefix>_<number of unknowns>.npz` too, for diagnosis; FEATHER_RESUME_X (such
    files, newest first, os.pathsep apart) starts the next solve that one of them fits from the first such, once.
    """
    checkpoint = os.environ.get("FEATHER_CHECKPOINT")
    resume = os.environ.pop("FEATHER_RESUME_X", None)  # Saved iterates (FEATHER_CHECKPOINT's), newest first: the
    for path in (resume.split(os.pathsep) if resume else []):  # first that fits this problem starts the solve
        try:
            opti.set_initial(path)
        except (ValueError, KeyError):  # Another problem's
            continue
        print(f"  (design._solve: from the iterate saved in {path})", flush=True)
        break

    sol = opti.solve(
        verbose=verbose,
        max_iter=max_iter,
        exact_hessian=exact_hessian,
        acceptable=acceptable,
        options=options,
        checkpoint=f"{checkpoint}_{opti.nx}.npz" if checkpoint else None,
        **(dict(on_failure="raise") if raise_on_failure else dict(on_failure="best", feasibility_tolerance=FEASIBLE)),
    )
    stats = sol.stats()
    use_best = "best_iteration" in stats
    params = {k: sol(v) for k, v in design.params.items()}
    performance = {k: sol(v) for k, v in outputs.items() if not k.startswith("_")}
    performance["converged"] = float(stats["success"] and not use_best)
    performance["acceptable"] = float(stats["return_status"] == "Solved_To_Acceptable_Level" or use_best)
    performance["iterations"] = float(stats["iter_count"])
    performance["best_iteration"] = float(stats.get("best_iteration", stats["iter_count"]))
    performance["solver_objective"] = float(sol(opti.f)) / POINT
    performance["violation"] = float(sol.violation["scaled"])
    return make_design(params), performance


# IPOPT stops once the objective has changed by less than 1e-4 m/s an iteration over 15 iterations, with
# the constraints met to 1e-2 and the scaled optimality error below 0.05, as "solved to acceptable level":
# with NeuralFoil's slightly noisy derivatives, L-BFGS reaches the optimum's objective in a few hundred
# iterations and then sits on it without meeting the default tolerances (a 1000-iteration run held
# 0.1733 m/s to 1e-4 from its 250th iteration on, its dual infeasibility 0.01-0.02, its constraint
# violation now and then 4e-3).
ACCEPTABLE = dict(tolerance=5e-2, iterations=15, objective_change=1e-4, violation=1e-2)
# From a start near the optimum, IPOPT's adaptive barrier parameter otherwise jumps to about 1 within a few iterations
# and pushes the design off its active bounds: on A_strip_h5 from four starts, none came back in 32 min; with this cap,
# three did (AeroSandbox v5's convergence study, 2026-12-29). AeroSandbox has no argument for it: IPOPT's own option.
BARRIER_MAX = {"ipopt.mu_max": 1e-3}
# The exact-Hessian polish starts at a small barrier parameter, so that it stays at the point it is given
# (from the default, 0.1, it first moves off the active bounds and climbs back for an hour). It starts from a new
# problem's initial guess, not from a solution of the same `Opti`, so AeroSandbox's `warm_start=sol` does not apply.
WARM_START = {"ipopt.mu_init": 1e-6, "ipopt.warm_start_init_point": "yes", "ipopt.warm_start_bound_push": 1e-9}
POLISH_ITERATIONS = 200


def optimize(
    settings: Settings = Settings(),
    start: dict = DESIGN_2023,
    guess: dict | None = None,
    verbose: bool = False,
    polish: bool = False,
):
    """
    Returns the optimized design and its performance (see `_problem` for the keys).

    Starts from the design `start`. Pass its performance as `guess` (from `analyze` or an earlier
    `optimize`) to start from its trimmed flight conditions; otherwise this analyzes it first.

    Solves with IPOPT's limited-memory (L-BFGS) Hessian, to an acceptable level (`ACCEPTABLE`). With
    `polish`, solves again with the exact Hessian from there (`WARM_START`), about 30 s an iteration.
    """
    if guess is None:
        _, guess = analyze(start, settings)
    design, performance = _solve(
        *_problem(settings, start, free=True, guess=guess),
        verbose,
        exact_hessian=False,
        acceptable=ACCEPTABLE,
        options=BARRIER_MAX,
    )
    if not polish:
        return design, performance
    return polish_optimum(settings, design.params, performance, verbose)


def polish_optimum(settings: Settings, params: dict, guess: dict, verbose: bool = False):
    """
    Solves again from an optimum (`params`, and its performance `guess`), with the exact Hessian, for at
    most `POLISH_ITERATIONS` iterations: those that converge take about 100, and the iterations cost about
    6 s each on a fast core (one that had not converged after 1000 had run 100 min).
    """
    return _solve(
        *_problem(settings, params, free=True, guess=guess),
        verbose,
        acceptable=ACCEPTABLE,
        options={**BARRIER_MAX, **WARM_START},
        max_iter=POLISH_ITERATIONS,
    )


def analyze(
    params: dict,
    settings: Settings = Settings(),
    verbose: bool = False,
    init_speeds: tuple = (2.5, 3.0, 3.5, 4.0),
    guess: dict | None = None,
):
    """
    Returns the design and its performance, as `optimize` does, without changing the design.

    Solves from each of `init_speeds` [m/s] and keeps the lowest minimum sink rate, since the sink rate
    can have more than one minimum over speed. With a `guess` (`_problem`'s) that has a speed, all start there.
    """
    settings = copy.copy(settings)
    settings.span = params["span"]
    settings.foam_density = params["foam_density"]
    best = None
    for init_speed in init_speeds:
        opti, design, outputs = _problem(settings, params, free=False, init_speed=init_speed, guess=guess)
        try:
            result = _solve(opti, design, outputs, verbose, raise_on_failure=True)
        except RuntimeError:
            continue
        if best is None or result[1]["sink_rate"] < best[1]["sink_rate"]:
            best = result
    if best is None:
        raise RuntimeError("No flight condition converged for this design.")
    return best
