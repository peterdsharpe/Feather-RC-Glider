"""
The mass model of Feather: the mass, center of gravity and inertia of each part.

Parts with a shape get their inertia from it (the wing core, the spar, the V-tail, the boom). The
others are point masses. All mass properties are in geometry axes (see `feather.geometry`).

Extra parameters (keys of `params`, besides those of `feather.geometry`):
    foam_density        Of the wing core [kg/m^3]
    ballast_mass        [kg]
    ballast_x           [m]
    vtail_areal_density Of the V-tail panels, per unit of their area, all fittings included [kg/m^2]
    folding_propeller   True for a folding propeller instead of the rigid GWS 5 x 3 (see `feather.hardware`)
    wing_construction   One of `hardware.WING_CONSTRUCTIONS`
    spar_diameter       Outer diameter of the wing's spar tube [m] (see `hardware.spar_wall`)
"""

import aerosandbox as asb

from feather import geometry as geo
from feather import hardware as hw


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


def point(mass, x, z=geo.boom_z) -> asb.MassProperties:
    return asb.MassProperties(mass=mass, x_cg=x, z_cg=z)


def make_mass_props(params: dict, airplane: asb.Airplane) -> dict:
    """
    Returns a dictionary of the mass properties of each part, with "glue" last. Add them up for the
    whole airplane (see `total`).
    """
    wing, vtail = airplane.wings
    x_nose = params["x_nose"]
    x_tail = params["x_tail"]
    boom_top = geo.boom_z + hw.boom_outer_diameter_front / 2
    boom_bottom = geo.boom_z - hw.boom_outer_diameter_front / 2

    mass_props = {}

    ### Wing: its structure, as `params["wing_construction"]` says, and a carbon spar
    mass_props.update(wing_structure(params, wing))
    root, end = geo.spar_ends(params)
    half_length = sum((end[i] - root[i]) ** 2 for i in range(3)) ** 0.5
    mirrored_end = [end[0], -end[1], end[2]]
    spar_mass = hw.spar_linear_density(params["spar_diameter"]) * half_length
    mass_props["wing_spar"] = rod(spar_mass, root, end) + rod(spar_mass, root, mirrored_end)

    ### V-tail: flat panels, so their mass is proportional to their area (AeroSandbox's areal density is per
    # unit of wetted area, both faces)
    mass_props["vtail"] = vtail.mass_properties(areal_density=params["vtail_areal_density"] / 2)
    mass_props["vtail_mount"] = point(hw.vtail_mount_mass, x_tail)
    mass_props["linkages"] = point(hw.linkages_mass, (x_nose + x_tail) / 2)

    ### Pod: motor, propeller, brick (receiver, ESC and servos), battery and the printed mounts
    mass_props["motor"] = point(hw.motor_mass, x_nose + geo.motor_x, z=geo.motor_z)
    mass_props["motor_bolts"] = point(hw.motor_bolts_mass, x_nose)
    mass_props["propeller"] = point(
        hw.folding_propeller_mass
        if params["folding_propeller"]
        else hw.propeller_mass + hw.propeller_band_mass,
        x_nose + geo.propeller_x,
        z=geo.motor_z,
    )
    mass_props["brick"] = point(
        hw.brick_mass, x_nose + geo.brick_x, z=boom_top + 1e-3 + hw.brick_size[2] / 2
    )
    mass_props["battery"] = point(
        hw.battery_mass,
        x_nose + geo.battery_x,
        z=boom_bottom - 1e-3 - hw.battery_size[2] / 2,
    )
    mass_props["pod"] = point(hw.pod_mass, (x_nose + params["wing_root_chord"]) / 2)

    ### Boom: a tapered tube from the nose to the tail
    mass_props["boom"] = rod(
        hw.boom_mass_per_length * (x_tail - x_nose),
        [x_nose, 0, geo.boom_z],
        [x_tail, 0, geo.boom_z],
    )

    mass_props["ballast"] = point(params["ballast_mass"], params["ballast_x"])

    ### Glue and adapters, in proportion to everything else
    mass_props["glue"] = total(mass_props) * hw.glue_fraction
    return mass_props


def wing_structure(params: dict, wing: asb.Wing) -> dict:
    """
    The mass properties of the wing without its spar, by construction (see `hardware.WING_CONSTRUCTIONS`).
    Parts spread over the wing are given the wing's own shape: a density over its volume, or an areal
    density over its surface (AeroSandbox's is per unit of wetted area, both faces).
    """
    construction = params["wing_construction"]
    if construction == "cast_foam":
        return dict(wing_core=wing.mass_properties(density=params["foam_density"]))
    trailing_edge = hw.balsa_density * hw.trailing_edge_strip_area * params["span"]
    if construction == "foam_core":
        volume = wing.volume()
        return dict(
            wing_core=wing.mass_properties(density=params["foam_density"] + trailing_edge / volume),
            wing_covering=wing.mass_properties(areal_density=hw.tissue_areal_density),
        )
    if construction == "built_up":
        volume = wing.volume()
        ribs = hw.balsa_density * hw.rib_thickness / hw.rib_spacing * volume  # Each rib is a slice of the wing
        leading_edge = hw.balsa_density * hw.leading_edge_strip_area * params["span"]
        # The D-tube: the wing's surface from the leading edge to the spar (that of a wing of the chords
        # cut there), and the web at the spar, its height over the surface's arc, as more of the sheet
        dtube = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=xs.xyz_le, chord=xs.chord * geo.spar_x_over_c, twist=xs.twist, airfoil=xs.airfoil)
                for xs in wing.xsecs
            ],
            symmetric=wing.symmetric,
        )
        web = wing.xsecs[0].airfoil.local_thickness(geo.spar_x_over_c) / (2 * geo.spar_x_over_c)
        return dict(
            wing_frame=wing.mass_properties(density=(ribs + leading_edge + trailing_edge) / volume),
            wing_dtube=dtube.mass_properties(areal_density=hw.balsa_density * hw.dtube_sheet_thickness * (1 + web)),
            wing_covering=wing.mass_properties(areal_density=hw.film_areal_density),
        )
    raise ValueError(f"Unknown wing construction {construction!r}")


def total(mass_props: dict) -> asb.MassProperties:
    result = asb.MassProperties(mass=0)
    for v in mass_props.values():
        result = result + v
    return result
