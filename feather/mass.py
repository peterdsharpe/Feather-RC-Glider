"""
The mass model of Feather: the mass, center of gravity and inertia of each part.

Parts with a shape get their inertia from it (the wing core, the spar, the V-tail, the boom). The
others are point masses. All mass properties are in geometry axes (see `feather.geometry`).

Extra parameters (keys of `params`, besides those of `feather.geometry`):
    foam_density        Of the wing core [kg/m^3], for a foam wing
    ballast_mass        [kg]
    ballast_x           [m]
    vtail_areal_density Of the V-tail panels, per unit of their area, all fittings included [kg/m^2]
    folding_propeller   True for a folding propeller instead of the rigid GWS 5 x 3 (see `feather.hardware`)
    wing_construction   One of `hardware.WING_CONSTRUCTIONS`
    spar_diameters      Outer diameter of the wing's spar at each station of the wing [m] (`feather.structure`)
    dtube_thickness     Of the balsa sheet of a built-up wing's D-tube [m]
    boom_scale          Diameter of the boom, relative to the tube on hand, its walls as thick (`geometry.boom_diameters`) [-]
"""

import aerosandbox as asb
import aerosandbox.numpy as np

from feather import constructions
from feather import geometry as geo
from feather import hardware as hw
from feather import structure


def rod(mass, start, end) -> asb.MassProperties:
    """A thin, straight rod of uniform density between two points [x, y, z]."""
    d = [end[i] - start[i] for i in range(3)]
    length_squared = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
    k = mass / 12

    def inertia(i, j):  # Of a rod about its center: m/12 * (L^2 * delta_ij - d_i * d_j)
        return k * ((length_squared if i == j else 0) - d[i] * d[j])

    return asb.MassProperties(
        mass=mass,
        x_cg=(start[0] + end[0]) / 2,
        y_cg=(start[1] + end[1]) / 2,
        z_cg=(start[2] + end[2]) / 2,
        Ixx=inertia(0, 0),
        Iyy=inertia(1, 1),
        Izz=inertia(2, 2),
        Ixy=inertia(0, 1),
        Iyz=inertia(1, 2),
        Ixz=inertia(0, 2),
    )


def point(mass, x, z=geo.boom_z, y=0.0) -> asb.MassProperties:
    return asb.MassProperties(mass=mass, x_cg=x, y_cg=y, z_cg=z)


def make_mass_props(params: dict, airplane: asb.Airplane, wing_structure: dict = None) -> dict:
    """
    Returns a dictionary of the mass properties of each part, with "glue" (the expected growth:
    `hardware`'s glue, joints and small parts that the parts leave out) last. Add them up for the
    whole airplane (see `total`). `wing_structure`, if given, is `structure.wing(params)`.
    """
    _, vtail = airplane.wings
    x_nose = params["x_nose"]
    x_tail = params["x_tail"]
    boom_front = geo.boom_diameters(params, 0.0)[0]
    boom_top = geo.boom_z + boom_front / 2
    boom_bottom = geo.boom_z - boom_front / 2

    ours = params["wing_construction"] in constructions.CONSTRUCTIONS
    x_mount = params["spar_x_over_c"] * params["wing_chords"][0] + hw.wing_mount_x_spar  # Of the pylon and its block
    mass_props = {}

    ### Wing: its structure, as `params["wing_construction"]` says, and its spar (`feather.structure`)
    mass_props.update(wing_parts(params, wing_structure))

    ### V-tail: flat panels, so their mass is proportional to their area (AeroSandbox's areal density is per
    # unit of wetted area, both faces)
    mass_props["vtail"] = vtail.mass_properties(areal_density=params["vtail_areal_density"] / 2)
    adapter = geo.vtail_adapter(params)
    mass_props["vtail_mount"] = point(adapter["mass"], (adapter["x_front"] + adapter["x_back"]) / 2)
    linkages = hw.pushrods_mass if ours else hw.linkages_mass
    # The rods from the brick to the horns, whose ends, guides and horns are toward the tail (feather/cad: 0.38 of the boom ahead of its end)
    mass_props["linkages"] = point(linkages, x_tail - (0.38 if ours else 0.5) * (x_tail - x_nose))

    ### Pod: motor, propeller, brick (receiver, ESC and servos), battery and the printed mounts
    ahead = geo.motor_turn(params)[:, 0]  # Along the shaft, which can lean, from where it meets the boom's axis at x_nose
    on_shaft = lambda x: dict(x=x_nose + ahead[0] * x, y=ahead[1] * x, z=geo.motor_z + ahead[2] * x)  # noqa: E731
    mass_props["motor"] = point(hw.motor_mass, **on_shaft(geo.motor_x))
    mass_props["motor_bolts"] = point(hw.motor_bolts_mass, x_nose)
    mass_props["propeller"] = point(
        hw.folding_propeller_mass
        if params["folding_propeller"]
        else hw.propeller_mass + hw.propeller_band_mass,
        **on_shaft(geo.folding_propeller_x if params["folding_propeller"] else geo.propeller_x),
    )
    mass_props["brick"] = point(
        hw.brick_mass, x_nose + geo.brick_x, z=boom_top + geo.pod_tray + geo.pod_brick_tape + hw.brick_size[2] / 2
    )
    battery = hw.battery(params)
    mass_props["battery"] = point(
        battery["mass"],
        x_nose + geo.battery_x(params),
        z=boom_bottom - geo.pod_tray - geo.pod_fit_clearance - battery["size"][2] / 2,
    )
    ### The printed mounts and wires (`hardware.pod_mass`), with a slot for the design's own cell in place of that
    # for the pack on hand, and the pod's shell, over its wetted area
    pod = geo.pod_size(params)
    slot_on_hand = geo.pod_size({**params, "battery_capacity": None})["slot_area"]
    mounts = hw.pod_mass + hw.lw_pla_density * hw.pod_slot_wall * (pod["slot_area"] - slot_on_hand)
    if ours:  # Those of the pod with it, the wing's with the wing
        mass_props["pod"] = point(mounts + hw.mounts_growth_mass - hw.wing_mount_mass, x_nose + hw.pod_mounts_x) + point(hw.wing_mount_mass, x_mount, z=-1.5e-3)
    else:
        mass_props["pod"] = point(mounts, (x_nose + params["wing_chords"][0]) / 2)
    mass_props["pod_shell"] = point(
        hw.lw_pla_density * hw.pod_shell_thickness * geo.pod_wetted_area(params) + (hw.pod_shell_fittings_mass if ours else 0.0),
        x_nose + 0.46 * pod["end"],  # Its centroid in the CAD, with its lips and tongues
        z=(pod["z_top"] + pod["z_bottom"]) / 2,
    )

    ### Boom: a tapered tube from the nose to the tail, balanced as its wall thickens
    along = np.linspace(0, 1, 11)
    outer, inner = geo.boom_diameters(params, along)
    section = np.pi / 4 * (outer**2 - inner**2)
    if ours:
        x = [x_nose + s * (x_tail - x_nose) for s in np.linspace(0, 1, 11)]
        mass_props["boom"] = total({k: rod(hw.boom_density * (x[k + 1] - x[k]) * (section[k] + section[k + 1]) / 2, [x[k], 0, geo.boom_z], [x[k + 1], 0, geo.boom_z]) for k in range(10)})
    else:
        mass_props["boom"] = rod(hw.boom_density * (x_tail - x_nose) * np.trapezoid(section, along), [x_nose, 0, geo.boom_z], [x_tail, 0, geo.boom_z])

    mass_props["ballast"] = point(params["ballast_mass"], params["ballast_x"])

    ### The expected growth: the wing's glue, joint and tips, and the small parts of the pod and tail
    construction = params["wing_construction"]
    wing = total({k: v for k, v in mass_props.items() if k.startswith("wing_")})
    mass_props["glue"] = (
        wing * hw.wing_glue_fraction[construction]
        + point(hw.wing_joint_mass[construction], params["wing_chords"][0] / 2, z=geo.boom_z + boom_front)
    )
    if not ours:
        mass_props["glue"] = mass_props["glue"] + point(hw.airframe_extras_mass, (x_nose + params["wing_chords"][0]) / 2)
    else:  # And the tape on what a landing wears
        for mass, x in ((hw.wing_screws_mass, x_mount), (hw.pod_fastenings_mass, x_nose + hw.pod_fastenings_x), *((hw.boom_glue_mass / 3, x) for x in (x_nose + hw.pod_mounts_x, x_mount, x_tail))):
            mass_props["glue"] = mass_props["glue"] + point(mass, x)
        tape = hw.wear_tape_masses
        tip = geo.wing_point(params, 1.0, geo.wing_leading_edge_x(params, params["wing_chords"][-1], 1.0) + params["wing_chords"][-1])
        mass_props["glue"] = mass_props["glue"] + point(tape["tail"], x_tail) + sum(
            (asb.MassProperties(mass=tape["tips"] / 2, x_cg=tip[0], y_cg=side * tip[1], z_cg=tip[2]) for side in (1, -1)), asb.MassProperties(mass=0))
    return mass_props


def wing_parts(params: dict, ws: dict = None) -> dict:
    """
    The mass properties of each part of the wing, both halves: each part's mass per length at the
    stations of `structure.wing` (`ws`), as rods between the stations along the part's chordwise
    centroid.
    """
    ws = structure.wing(params) if ws is None else ws
    eta, chord = ws["eta"], ws["chord"]
    out = {}
    for name, (mass_per_length, x_over_c) in ws["parts"].items():
        part = asb.MassProperties(mass=0)
        for k in range(len(eta) - 1):
            mass = (mass_per_length[k] + mass_per_length[k + 1]) / 2 * ws["half_span"] * (eta[k + 1] - eta[k])
            a, b = (
                geo.wing_point(params, eta[i], geo.wing_leading_edge_x(params, chord[i], eta[i]) + x_over_c[i] * chord[i]) for i in (k, k + 1)
            )
            part = part + rod(mass, a, b) + rod(mass, [a[0], -a[1], a[2]], [b[0], -b[1], b[2]])
        out[name] = part
    return out


def total(mass_props: dict) -> asb.MassProperties:
    result = asb.MassProperties(mass=0)
    for v in mass_props.values():
        result = result + v
    return result
