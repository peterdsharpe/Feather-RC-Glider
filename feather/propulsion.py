"""
The powertrain and the powered climb, as equations of an asb.Opti problem (CasADi).

The same physics as `feather.analysis.mission.powertrain` (see its assumptions), but with the shaft
speed as an optimization variable and the balance of motor and propeller torque as a constraint, so
that `feather.design` can require a climb rate of the design.

The propeller coefficients are the piecewise-linear interpolation of the data, as in `mission`, with
each corner rounded over about `corner_softness` in J (a sum of softplus hinges), so that IPOPT gets
smooth derivatives. Beyond the data, both ends extrapolate linearly, as `mission` does past the last
point. The rounding changes CT and CP by at most about `corner_softness * ln 2` times the change of
slope at a corner: under 0.0005 in CT for the GWS EP-5030.

A design with its own propeller (`params["propeller_diameter"]`) has its thrust and torque by blade elements instead (`feather.blades`).

Sources:
    [UIUC]  UIUC Propeller Data Site. Vol. 2: the GWS direct-drive 5x3 (see `feather.hardware`).
            Vol. 3: Aero-Naut CAM carbon folding 9x5 and 9x6, at 6010 and 5999 rpm and static
            (data/ancf_9x5_0887od_6010.txt, ancf_9x6_0880od_5999.txt, ancf_9x5_static_0882od.txt,
            ancf_9x6_static_0875od.txt): https://m-selig.ae.illinois.edu/props/volume-3/propDB-volume-3.html
            and Dantsker, Caccamo, Deters and Selig, AIAA 2020-2760.
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u

from feather import blades
from feather import geometry as geo
from feather import hardware as hw

rho = 1.225  # Sea-level standard air [kg/m^3], as in `mission`
propeller_reynolds_exponent = 0.1  # CT ~ rpm^0.1 below the data's Reynolds number, as in `mission`
corner_softness = 0.01  # Of the interpolation, in J

### The folding propeller: HyperFlight's 5.5 x 3.3 in blades (P/D = 0.6) on a printed yoke [HF]. UIUC has
# no data for them. Of its folding propellers, the KP 96 x 70 mm (vol. 2) is about the size but has wide,
# high-pitch blades (P/D = 0.73, CT0 = 0.20, CP0 = 0.14); the Aero-Naut CAM blades (vol. 3) are slender
# carbon folding blades like HyperFlight's, if larger. So: CAM 9x5 and 9x6 data, interpolated to P/D = 0.6
# (0.6 of the 9x5 plus 0.4 of the 9x6) at the J below, the static point at J = 0, at D = 5.5 in. At the
# same Reynolds number (n D^2 for similar blades) the 9 in data's 6000 rpm is 6000 (9 / 5.5)^2 rpm here.
folding_propeller_diameter = 5.5 * u.inch
folding_propeller_pitch = 3.3 * u.inch
folding_propeller_data = dict(
    J=np.array([0.0, 0.129, 0.183, 0.237, 0.290, 0.342, 0.394, 0.447, 0.500, 0.527]),
    CT=np.array([0.1114, 0.1039, 0.0985, 0.0920, 0.0858, 0.0786, 0.0711, 0.0622, 0.0532, 0.0481]),
    CP=np.array([0.0446, 0.0464, 0.0467, 0.0465, 0.0461, 0.0451, 0.0435, 0.0413, 0.0387, 0.0369]),
)
folding_propeller_data_rpm = 6000 * (9 / 5.5) ** 2

propellers = {  # By `folding`: diameter [m], data, and the rpm of the data's Reynolds number
    False: (hw.propeller_diameter, hw.propeller_data, 9047),  # GWS EP-5030, at 9047 rpm [UIUC]
    True: (folding_propeller_diameter, folding_propeller_data, folding_propeller_data_rpm),
}


def diameter_of(folding):
    """[m] Of the propeller that `folding` names: False the rigid one, True the folding one of data, or a design's own (`blades.of`)."""
    return folding["propeller_diameter"] if isinstance(folding, dict) else propellers[bool(folding)][0]


def smooth_interp(x, xp, fp, softness=corner_softness):
    """
    The piecewise-linear interpolation of the points (xp, fp), extrapolated linearly at both ends,
    with its corners rounded over about `softness` in x. For floats, arrays and CasADi expressions.
    """
    slopes = np.diff(fp) / np.diff(xp)
    y = fp[0] + slopes[0] * (x - xp[0])
    for k in range(1, len(slopes)):
        y = y + (slopes[k] - slopes[k - 1]) * np.softplus(x - xp[k], beta=1 / softness)
    return y


def propeller_coefficients(J, rpm, folding=False):
    """CT and CP at advance ratio J = V / (n D) and speed `rpm`, as `mission.propeller_coefficients`."""
    _, data, data_rpm = propellers[folding]
    # min(rpm / data_rpm, 1), its corner rounded over 1% of the data's rpm
    reynolds_factor = np.softmin(rpm / data_rpm, 1, softness=0.01) ** propeller_reynolds_exponent
    return (
        smooth_interp(J, data["J"], data["CT"]) * reynolds_factor,
        smooth_interp(J, data["J"], data["CP"]),
    )


def powertrain(
    opti: asb.Opti,
    airspeed,
    throttle=1.0,
    battery_voltage=hw.battery_voltage_nominal,
    folding=False,
    battery_resistance=hw.battery_resistance,
    init_rpm=None,
):
    """
    The steady operating point of battery, ESC, motor and propeller at a throttle (ESC duty cycle, 0 to
    1) and an airspeed [m/s], which may be arrays of one length, or optimization variables. `init_rpm`, the
    shaft speed's start [rpm] (an earlier solve's), or 60% of the no-load speed. `folding`: as `diameter_of`.

    Adds the shaft speed to `opti` as a variable, and the torque balance of motor [Drela] and propeller
    [UIUC] as a constraint. Returns a dict of expressions, with the keys of `mission.powertrain`:
    "rpm", "J", "thrust" [N], "motor_current", "motor_voltage", "battery_current" (without the
    avionics) [A], "battery_power", "shaft_power", "propulsive_power" [W], "motor_efficiency",
    "propeller_efficiency" and "total_efficiency".
    """
    D = diameter_of(folding)
    kv = hw.motor_kv * np.pi / 30  # [rad/s/V]
    no_load_speed = throttle * battery_voltage * kv / (2 * np.pi)  # [rev/s], without the I0 term
    size = max(np.length(airspeed), np.length(throttle))
    n = opti.variable(  # The shaft speed [rev/s]
        init_guess=0.6 * (no_load_speed * np.ones(size) if size > 1 else no_load_speed) if init_rpm is None else init_rpm / 60,
        scale=100,
        lower_bound=1,
    )
    resistance = hw.motor_resistance + throttle**2 * battery_resistance  # Seen by the motor
    J = airspeed / (n * D)
    if isinstance(folding, dict):
        points = [(airspeed if np.length(airspeed) == 1 else airspeed[k], n if size == 1 else n[k]) for k in range(size)]
        thrust, propeller_torque = (np.array(x) if size > 1 else x[0] for x in zip(*(blades.loads(opti, *point, folding) for point in points)))
    else:
        CT, CP = propeller_coefficients(J, 60 * n, folding)
        thrust, propeller_torque = CT * rho * n**2 * D**4, CP / (2 * np.pi) * rho * n**2 * D**5
    motor_current = (throttle * battery_voltage - 2 * np.pi * n / kv) / resistance
    # The torque balance, as currents [A]: the motor's torque is (I - I0) / kv
    opti.subject_to(motor_current == hw.motor_no_load_current + kv * propeller_torque)

    shaft_power = 2 * np.pi * n * propeller_torque
    battery_current = throttle * motor_current
    battery_power = battery_voltage * battery_current
    motor_voltage = throttle * (battery_voltage - battery_current * battery_resistance)
    propulsive_power = thrust * airspeed
    return dict(
        rpm=60 * n,
        J=J,
        thrust=thrust,
        motor_current=motor_current,
        motor_voltage=motor_voltage,
        battery_current=battery_current,
        battery_power=battery_power,
        shaft_power=shaft_power,
        propulsive_power=propulsive_power,
        motor_efficiency=shaft_power / (motor_voltage * motor_current),
        propeller_efficiency=propulsive_power / shaft_power,
        total_efficiency=propulsive_power / battery_power,
    )


def stream_drag(params: dict, thrust, diameter=None):
    """
    The drag [N] that the propeller's stream adds in the climb to what stands in it, which the analyses put in the free stream: its dynamic
    pressure is greater by the thrust over the disc's area (Froude), on the pod, the mounts and the tail's fittings, whose drag areas are
    `hw.exposed_drag_areas` and the pod's friction, and on a strip of the wing's root as wide as the disc. An estimate: the stream narrows by a tenth on its way,
    its mixing and swirl are left out, and so is the lift that it adds to the wing's root (2026-12-31). `diameter` [m], if not the design's.
    """
    from feather.design import exposed_drag_area  # (It imports this module)

    D = diameter or diameter_of(blades.of(params))
    in_stream = hw.pod_friction_drag_area + exposed_drag_area(params) + hw.pod_excrescence_drag_area + hw.wing_drag_coefficient_in_climb * D * params["wing_chords"][0]
    return thrust / (np.pi * D**2 / 4) * in_stream


def with_thrust_line(analysis, params: dict, mass_props, thrust):
    """
    `analysis` for an `asb.Trim` of the airplane under power, whose thrust [N] pulls along the motor's shaft (`geometry.motor_turn`) and not, as asb.Trim takes it,
    along the flight path through the CG: its moment about the CG, the lift of its tilt, and, in the drag, what of it is lost along the path. `analysis` itself for
    a design that does not say how its motor stands (all before 2026-12-31). A side tilt's yaw is left out: no rudder is in these trims. So are what the stream does to
    the wing's root and the tail, and the propeller's own force across its shaft: of the 6.5 deg of elevator between the glide and the full-power climb, 9 deg down take
    4 to 5 here, and about 2.5 in the simulator, which has them.
    """
    if params.get("motor_down") is None:
        return analysis
    turn = geo.motor_turn(params)
    pull = [-thrust * turn[0, 0], -thrust * turn[2, 0]]  # Aft and up [N]
    arm = [params["x_nose"] - mass_props.x_cg, geo.motor_z - mass_props.z_cg]

    def under_power(airplane, op_point):
        air = analysis(airplane=airplane, op_point=op_point)
        run = air.run

        def run_with_thrust():
            aero, alpha = run(), op_point.alpha_deg
            along, across = pull[1] * np.sind(alpha) - pull[0] * np.cosd(alpha), pull[1] * np.cosd(alpha) + pull[0] * np.sind(alpha)
            return {**aero, "L": aero["L"] + across, "D": aero["D"] + thrust - along, "m_b": aero["m_b"] + arm[1] * pull[0] - arm[0] * pull[1]}

        air.run = run_with_thrust
        return air

    return under_power


def climb(opti: asb.Opti, design, analysis, init_speed=5.0, folding=False, airplane=None, speed=None, extra_drag_area=0.0,
          extra_drag=None, init_gamma=15.0, init_rpm=None):
    """
    A steady, straight climb of `design` (a `feather.design.Design`) at full throttle, at an airspeed
    that is an optimization variable, so that the optimizer can pick it.

    As `feather.design`'s glides: an asb.Trim by the elevator, with the flight path angle a variable,
    and the thrust that the trim needs equal to the propeller's thrust, less the drag that AeroBuildup
    leaves out. The propeller spins, so that drag is only the motor and brick in the flow
    (`hw.pod_excrescence_drag_area`). `analysis` is the aerodynamics analysis, as in `asb.Trim`.

    `airplane` replaces `design.airplane` (e.g. with the wing as it deforms in the climb), and `speed`
    the airspeed variable (one the caller made, to shape that airplane with).

    Returns (trim, climb_rate [m/s], powertrain dict); the airspeed is `trim.op_point.velocity`.
    The caller limits `power["battery_current"]`, e.g. to `hw.esc_current_max`.
    """
    if speed is None:
        speed = opti.variable(init_guess=init_speed, lower_bound=1, upper_bound=20)
    gamma = opti.variable(init_guess=init_gamma, lower_bound=-45, upper_bound=80)
    power = powertrain(
        opti, speed, throttle=1.0, folding=folding, battery_resistance=hw.battery(design.params)["resistance"],
        init_rpm=init_rpm,
    )
    trim = asb.Trim(
        airplane=design.airplane if airplane is None else airplane,
        op_point=asb.OperatingPoint(velocity=speed),
        mass_props=design.mass_props_TOGW,
        controls=["Elevator"],
        flight_path_angle_deg=gamma,
        analysis=with_thrust_line(analysis, design.params, design.mass_props_TOGW, power["thrust"]),
        opti=opti,
    )
    opti.subject_to(
        trim.thrust
        == power["thrust"] - trim.op_point.dynamic_pressure() * (hw.pod_excrescence_drag_area + extra_drag_area)
        - (0.0 if extra_drag is None else extra_drag(trim))  # A drag [N] that depends on the trim
        - stream_drag(design.params, power["thrust"])
    )
    return trim, speed * np.sind(gamma), power
