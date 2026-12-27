"""
The geometry of Feather, built from a dictionary of design parameters.

Every function here works both with numbers and with optimization variables, so the same code
builds the airplane inside the optimization and for analysis and CAD afterwards.

Axes: AeroSandbox geometry axes. x points aft, y to the right, z up. The origin is the leading edge
of the wing's root chord. Lengths are in meters, angles in degrees.

Parameters (keys of `params`):
    span                         Wing span along its surface, tip to tip [m]
    wing_root_chord              [m]
    wing_taper                   Linear part of the chord distribution, see `wing_chord_fraction`
    wing_rounding                Elliptic part of the chord distribution, see `wing_chord_fraction`
    wing_dihedral                Of each half of the wing, which is flat (a "V") [deg]
    wing_airfoil_upper_weights   Kulfan (CST) weights of the wing airfoil, 8 per side
    wing_airfoil_lower_weights
    wing_airfoil_leading_edge_weight
    wing_airfoil_TE_thickness    Trailing-edge thickness over chord [-]
    vtail_scale                  Size of the V-tail panels relative to those of the 2023 design [-]
    vtail_aspect_ratio           Of the two V-tail panels together: span squared over area, both along the
                                 panels [-]
    vtail_dihedral               [deg]
    vtail_incidence              Of both panels, positive with the leading edge up [deg]
    x_nose                       Front face of the motor mount, where the boom starts [m]
    x_tail                       Rear end of the boom [m]
"""

import aerosandbox as asb
import aerosandbox.numpy as np

from feather import hardware as hw

wing_n_stations = 11  # Cross-sections of each half of the wing, closer together toward the tip
boom_z = -8e-3  # Height of the boom's axis below the wing's root chord line [m]
vtail_root_on_boom = 0.7  # The boom ends at this fraction of the V-tail's root chord [-]
# The panels are flat plates about 1% of their chord thick. At the tail's Reynolds number of about 10k, thin
# sections all have nearly the lift slope of a flat plate, and NeuralFoil agrees with XFoil on NACA 0003 (with
# NACA 0002, trims at large deflections fall onto a stalled branch).
vtail_airfoil = asb.Airfoil("naca0003")
# Of the 2023 V-tail, both panels together, along the panels (about 5.5)
vtail_aspect_ratio_2023 = float(
    (2 * hw.vtail_planform["y_le"][-1]) ** 2
    / (2 * np.trapezoid(hw.vtail_planform["chord"], hw.vtail_planform["y_le"]))
)
spar_x_over_c = 0.3  # The spar runs through this fraction of the chord, at the root and at its end
spar_span_fraction = 0.8  # The spar ends at this fraction of the half-span

### The pod, relative to x_nose: the motor sits in front of the mount, the brick on top of the boom and
# the battery below it, as in the 2023 design.
motor_x = -0.3 * 25.4e-3  # Center of the motor
motor_z = boom_z + 8.95e-3  # Axis of the motor, above the boom so that its bolts clear it (2023 mount)
propeller_x = -0.7 * 25.4e-3
battery_x = 2.0 * 25.4e-3  # Center of the battery
brick_x = 2.65 * 25.4e-3  # Center of the brick
pod_length = 88e-3  # From x_nose to the end of the brick
pod_width = hw.brick_size[1]
pod_height = 22e-3  # Brick, boom, battery and the printed mount between them
pod_clearance = 5e-3  # Between the end of the pod and the wing's leading edge, which the brick would hit


def wing_chord_fraction(eta, taper, rounding):
    """
    The chord over the root chord, at eta = y / half-span.

    A straight taper plus an elliptic term that rounds the tip. With the trailing edge straight (see
    `make_wing`), the leading edge is curved, as on Mark Drela's Apogee. The 2023 design had
    taper = 0.4 and rounding = 0.47: a tip chord of 13% of the root chord.
    """
    return 1 - taper * eta - rounding * (1 - (1 - eta**2 + 1e-16) ** 0.5)


def make_wing_airfoil(params: dict) -> asb.KulfanAirfoil:
    return asb.KulfanAirfoil(
        name="Feather wing",
        upper_weights=params["wing_airfoil_upper_weights"],
        lower_weights=params["wing_airfoil_lower_weights"],
        leading_edge_weight=params["wing_airfoil_leading_edge_weight"],
        TE_thickness=params["wing_airfoil_TE_thickness"],
    )


def wing_stations(params: dict):
    """Positions of the wing's cross-sections, as fractions of the half-span, root to tip."""
    return np.sinspace(0, 1, wing_n_stations, reverse_spacing=True)


def wing_point(params: dict, eta, x):
    """
    The point at fraction `eta` of the half-span (right half) and at `x` along the root chord's direction
    in the wing's own plane, before the dihedral. Returns [x, y, z].
    """
    y = eta * params["span"] / 2
    return [
        x,
        y * np.cosd(params["wing_dihedral"]),
        y * np.sind(params["wing_dihedral"]),
    ]


def make_wing(params: dict, twist=None, deflection=None) -> asb.Wing:
    """
    The wing: two flat halves with a straight trailing edge, one airfoil throughout, and no built-in twist.

    No twist keeps each half of a mold flat at its parting line. In flight the wing bends and twists under
    its loads: `twist` [deg, nose-up] and `deflection` [m, up, normal to the wing] at each station, from
    `feather.structure`, give its shape then.
    """
    airfoil = make_wing_airfoil(params)
    root_chord = params["wing_root_chord"]
    up = [0, -np.sind(params["wing_dihedral"]), np.cosd(params["wing_dihedral"])]
    xsecs = []
    for i, eta in enumerate(wing_stations(params)):
        chord = root_chord * wing_chord_fraction(
            eta, params["wing_taper"], params["wing_rounding"]
        )
        xyz_le = wing_point(params, eta, root_chord - chord)
        if deflection is not None:
            xyz_le = [xyz_le[j] + deflection[i] * up[j] for j in range(3)]
        xsecs.append(
            asb.WingXSec(
                xyz_le=xyz_le,
                chord=chord,
                twist=0.0 if twist is None else twist[i],
                airfoil=airfoil,
            )
        )
    return asb.Wing(name="Wing", symmetric=True, xsecs=xsecs)


def boom_diameters(params: dict, along):
    """
    The tail boom's outer and inner diameters [m] at `along` (0 at the nose, 1 at the tail): a tube like
    the one on hand (`hardware`), its diameters scaled by params["boom_scale"] and its walls as thick.
    """
    outer = params["boom_scale"] * (
        hw.boom_outer_diameter_front + along * (hw.boom_outer_diameter_rear - hw.boom_outer_diameter_front)
    )
    wall = hw.boom_wall_front + along * (hw.boom_wall_rear - hw.boom_wall_front)
    return outer, outer - 2 * wall


def vtail_scales(params: dict) -> tuple:
    """
    The chordwise and spanwise scale factors [-] of the V-tail panels, relative to the 2023 panels:
    `vtail_scale` sets their size and `vtail_aspect_ratio` stretches them along their span.
    """
    stretch = (params["vtail_aspect_ratio"] / vtail_aspect_ratio_2023) ** 0.5
    return params["vtail_scale"] / stretch, params["vtail_scale"] * stretch


def make_vtail(params: dict) -> asb.Wing:
    """
    The V-tail: panels of the 2023 shape, scaled as `vtail_scales` says, with ruddervators.

    Each panel has one control surface along its whole span, behind a tape hinge. Moving both
    the same way is "Elevator" and moving them opposite ways is "Rudder"; AeroBuildup adds the two.
    """
    sx, sy = vtail_scales(params)
    planform = hw.vtail_planform
    root_chord = sx * planform["chord"][0]
    x_le_root = params["x_tail"] - vtail_root_on_boom * root_chord
    n = len(planform["chord"])
    xsecs = []
    for i in range(n):
        y = sy * planform["y_le"][i]
        xsecs.append(
            asb.WingXSec(
                xyz_le=[
                    x_le_root + sx * planform["x_le"][i],
                    y * np.cosd(params["vtail_dihedral"]),
                    boom_z + y * np.sind(params["vtail_dihedral"]),
                ],
                chord=sx * planform["chord"][i],
                twist=params["vtail_incidence"],
                airfoil=vtail_airfoil,
                control_surfaces=[
                    asb.ControlSurface(
                        name="Elevator",
                        symmetric=True,
                        hinge_point=hw.vtail_hinge_x_over_c,
                    ),
                    asb.ControlSurface(
                        name="Rudder",
                        symmetric=False,
                        hinge_point=hw.vtail_hinge_x_over_c,
                    ),
                ]
                if i < n - 1
                else [],
            )
        )
    return asb.Wing(name="V-tail", symmetric=True, xsecs=xsecs)


def make_fuselage(params: dict) -> asb.Fuselage:
    """
    The pod and the tail boom, as one body: the motor, a rounded box around the brick and the battery,
    and the tapered boom behind it.
    """
    x_nose = params["x_nose"]
    x_tail = params["x_tail"]
    r_motor = hw.motor_diameter / 2

    def boom_radius(x):  # The boom tapers linearly from the nose to the tail
        return boom_diameters(params, (x - x_nose) / (x_tail - x_nose))[0] / 2

    def circle(x, r, z=boom_z):
        return asb.FuselageXSec(xyz_c=[x, 0, z], radius=r)

    def box(x):
        return asb.FuselageXSec(
            xyz_c=[x, 0, boom_z], width=pod_width, height=pod_height, shape=3
        )

    x_motor_front = x_nose + motor_x - hw.motor_length / 2
    x_pod_end = x_nose + pod_length
    return asb.Fuselage(
        name="Pod and boom",
        xsecs=[
            circle(x_motor_front, 0.6 * r_motor, motor_z),
            circle(x_motor_front + 3e-3, r_motor, motor_z),
            circle(x_nose, r_motor, motor_z),
            box(x_nose + 25e-3),
            box(x_pod_end),
            circle(x_pod_end + 20e-3, boom_radius(x_pod_end + 20e-3)),
            circle(x_tail, boom_radius(x_tail)),
        ],
    )


def make_airplane(params: dict) -> asb.Airplane:
    wing = make_wing(params)
    return asb.Airplane(
        name="Feather",
        wings=[wing, make_vtail(params)],
        fuselages=[make_fuselage(params)],
        s_ref=wing.area(),
        c_ref=wing.mean_aerodynamic_chord(),
        b_ref=wing.span(),
    )


def spar_ends(params: dict):
    """
    The two ends of the right half of the wing spar: a straight carbon tube from the root to
    `spar_span_fraction` of the half-span, on the airfoil's mean line at `spar_x_over_c` of the local
    chord at both ends. Returns (root, end), each [x, y, z].
    """
    root_chord = params["wing_root_chord"]
    chord_end = root_chord * wing_chord_fraction(
        spar_span_fraction, params["wing_taper"], params["wing_rounding"]
    )
    camber = make_wing_airfoil(params).local_camber(spar_x_over_c)
    up = [0, -np.sind(params["wing_dihedral"]), np.cosd(params["wing_dihedral"])]  # Normal to the wing

    def on_mean_line(eta, x, chord):
        point = wing_point(params, eta, x)
        return [point[i] + camber * chord * up[i] for i in range(3)]

    return (
        on_mean_line(0, spar_x_over_c * root_chord, root_chord),
        on_mean_line(
            spar_span_fraction,
            root_chord - chord_end + spar_x_over_c * chord_end,
            chord_end,
        ),
    )
