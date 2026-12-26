"""
Powered climb, and the mission per battery charge: climb on the motor, then glide down at minimum sink.

The powertrain is the Buzzard 4gram 1S PRO-BRICK combo (see `feather.hardware`): an EX1103 6000 kV
motor on a 5 A ESC, a GWS EP-5030 (5 x 3 in) propeller, and a 1S 150 mAh LiPo.

Assumptions:
- Mark Drela's first-order motor model [Drela], with the resistance of the ESC and the wires lumped
  into the motor's. The ESC is an ideal chopper: at throttle (duty cycle) d it gives the motor d times
  the battery's terminal voltage, and draws d times the motor current from the battery.
- The battery is an open-circuit voltage behind its internal resistance. The open-circuit voltage is
  the nominal 3.7 V, the average over a discharge, unless given.
- The propeller follows the UIUC CT and CP versus J data [UIUC], interpolated linearly. Those were
  taken at 9047 rpm; at lower rpm, CT is scaled down by (rpm / 9047)^0.1 for the lower Reynolds
  number (an estimate: low-Re propeller data drop a few percent in CT for a 20% drop in rpm).
- The thrust acts along the flight path. No propwash reaches the wing (the propeller is ahead of a
  stick pod), and the folded propeller adds no drag in the glide.
- Climbs are steady: no time or energy for the transition from launch to climb or climb to glide.
- The receiver, flight controller and servos draw `avionics_current` all the time, an estimate.

Sources:
    [Drela]  M. Drela, "First-Order DC Electric Motor Model", MIT, 2007:
             http://web.mit.edu/drela/Public/web/qprop/motor1_theory.pdf
    [UIUC]   See `feather.hardware`.
    [Buzzard] See `feather.hardware`: the static thrust test of this motor and propeller.

Run as `python -m feather.analysis.mission [design.json ...]`: it writes its figures and a summary
to build/mission/, for the 2023 design and for each design given.
"""

import functools
import sys
from dataclasses import dataclass
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp

from feather import design as d
from feather import hardware as hw

rho = 1.225  # Sea-level standard air [kg/m^3]
propeller_data_rpm = 9047  # Of the UIUC data [UIUC]
propeller_reynolds_exponent = 0.1  # CT ~ rpm^0.1 below the data's rpm: an estimate (see above)
avionics_current = 0.05  # Receiver, flight controller and idle servos [A]: an estimate, not measured
launch_heights = (30.0, 60.0, 100.0)  # [m]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "mission"


##### Powertrain


def propeller_coefficients(J, rpm):
    """
    CT and CP of the GWS EP-5030 at advance ratio J = V / (n D) and speed `rpm` [UIUC].

    Linear interpolation of the data; beyond the last point (J = 0.563), linear extrapolation, so
    that the thrust reaches zero near J = 0.59 and turns negative (windmilling) past it.
    Below 9047 rpm, CT is scaled by (rpm / 9047)^0.1; CP is not.
    """
    data = hw.propeller_data
    J = onp.asarray(J, dtype=float)

    def interp(y):
        slope = (y[-1] - y[-2]) / (data["J"][-1] - data["J"][-2])
        return onp.where(
            J <= data["J"][-1],
            onp.interp(J, data["J"], y),
            y[-1] + slope * (J - data["J"][-1]),
        )

    reynolds_factor = onp.minimum(onp.asarray(rpm) / propeller_data_rpm, 1) ** propeller_reynolds_exponent
    return interp(data["CT"]) * reynolds_factor, interp(data["CP"])


def powertrain(
    throttle,
    airspeed,
    battery_voltage=hw.battery_voltage_nominal,
    motor_resistance=hw.motor_resistance,
):
    """
    The steady operating point of battery, ESC, motor and propeller, at a throttle (ESC duty cycle,
    0 to 1) and an airspeed [m/s]. Both may be arrays, which broadcast.

    `battery_voltage` is the open-circuit voltage of the cell [V]. The rpm at which the motor torque
    [Drela] equals the propeller torque [UIUC] is found by bisection.

    Returns a dict of arrays, SI units: "rpm", "J", "thrust" [N], "motor_current", "motor_voltage",
    "battery_current" (without the avionics), "battery_power" (open-circuit voltage times battery
    current: the energy the cell gives up per second, its own losses included) [W],
    "shaft_power" and "propulsive_power" (thrust times airspeed) [W], and the efficiencies
    "motor_efficiency" (shaft over electrical at the motor), "propeller_efficiency" and
    "total_efficiency" (propulsive over battery power).
    """
    throttle, airspeed = onp.broadcast_arrays(
        onp.asarray(throttle, dtype=float), onp.asarray(airspeed, dtype=float)
    )
    kv = hw.motor_kv * np.pi / 30  # [rad/s/V]
    D = hw.propeller_diameter
    resistance = motor_resistance + throttle**2 * hw.battery_resistance  # Seen by the motor

    def state(n):  # n: revolutions per second
        rpm = 60 * n
        J = airspeed / onp.maximum(n * D, 1e-9)
        CT, CP = propeller_coefficients(J, rpm)
        motor_current = (throttle * battery_voltage - 2 * np.pi * n / kv) / resistance
        motor_torque = (motor_current - hw.motor_no_load_current) / kv
        propeller_torque = CP / (2 * np.pi) * rho * n**2 * D**5
        return dict(
            rpm=rpm,
            J=J,
            CT=CT,
            CP=CP,
            thrust=CT * rho * n**2 * D**4,
            motor_current=motor_current,
            shaft_power=CP * rho * n**3 * D**5,
            torque_excess=motor_torque - propeller_torque,
        )

    lower = onp.zeros_like(throttle)
    upper = throttle * battery_voltage * kv / (2 * np.pi)  # The no-load speed, without the I0 term
    for _ in range(60):
        middle = (lower + upper) / 2
        speeding_up = state(middle)["torque_excess"] > 0
        lower = onp.where(speeding_up, middle, lower)
        upper = onp.where(speeding_up, upper, middle)
    s = state((lower + upper) / 2)

    battery_current = throttle * s["motor_current"]
    battery_power = battery_voltage * battery_current
    motor_voltage = throttle * (battery_voltage - battery_current * hw.battery_resistance)
    propulsive_power = s["thrust"] * airspeed
    with onp.errstate(divide="ignore", invalid="ignore"):
        return dict(
            rpm=s["rpm"],
            J=s["J"],
            thrust=s["thrust"],
            motor_current=s["motor_current"],
            motor_voltage=motor_voltage,
            battery_current=battery_current,
            battery_power=battery_power,
            shaft_power=s["shaft_power"],
            propulsive_power=propulsive_power,
            motor_efficiency=s["shaft_power"] / (motor_voltage * s["motor_current"]),
            propeller_efficiency=propulsive_power / s["shaft_power"],
            total_efficiency=propulsive_power / battery_power,
        )


def static_test_check() -> dict:
    """
    Compares the motor and propeller model with Buzzard's static test (60 gf at 2.8 A and 3.5 V).

    Two of the three measured numbers fix the third. Returns a dict:
    "resistance_from_thrust": the effective resistance [ohm] that the measured thrust and voltage
        imply (the thrust gives the rpm through the static CT, hence the back-EMF);
    "resistance_from_current": the same from the measured current and voltage (the current gives the
        torque, hence the rpm through the static CP);
    "current_for_thrust": the current [A] the model needs for the measured thrust;
    "thrust_at_current": the thrust [N] the model gives at the measured current.
    """
    test = hw.propeller_static_thrust_test
    kv = hw.motor_kv * np.pi / 30
    D = hw.propeller_diameter
    CT0, CP0 = (hw.propeller_data[k][0] for k in ["CT", "CP"])

    def ct(n):
        return CT0 * min(60 * n / propeller_data_rpm, 1) ** propeller_reynolds_exponent

    ### From the thrust: solve T = CT(n) rho n^2 D^4 for n by fixed-point iteration
    n = (test["thrust"] / (CT0 * rho * D**4)) ** 0.5
    for _ in range(20):
        n = (test["thrust"] / (ct(n) * rho * D**4)) ** 0.5
    torque = CP0 / (2 * np.pi) * rho * n**2 * D**5
    current_for_thrust = torque * kv + hw.motor_no_load_current
    resistance_from_thrust = (test["voltage"] - 2 * np.pi * n / kv) / test["current"]

    ### From the current: the torque gives n through the static CP
    torque = (test["current"] - hw.motor_no_load_current) / kv
    n = (torque / (CP0 / (2 * np.pi) * rho * D**5)) ** 0.5
    thrust_at_current = ct(n) * rho * n**2 * D**4
    resistance_from_current = (test["voltage"] - 2 * np.pi * n / kv) / test["current"]
    return dict(
        resistance_from_thrust=resistance_from_thrust,
        resistance_from_current=resistance_from_current,
        current_for_thrust=current_for_thrust,
        thrust_at_current=thrust_at_current,
    )


##### Climb


@dataclass
class Climb:
    """Steady climbs on a grid of throttle (rows) and airspeed (columns); arrays in SI units."""

    throttle: onp.ndarray  # [-], shape (n_throttle,)
    airspeed: onp.ndarray  # [m/s], shape (n_speed,)
    flight_path_angle: onp.ndarray  # [deg], shape (n_throttle, n_speed), and so on below
    climb_rate: onp.ndarray  # [m/s]
    drag: onp.ndarray  # [N]
    alpha: onp.ndarray  # [deg]
    elevator: onp.ndarray  # [deg]
    power: dict  # The `powertrain` outputs, each of shape (n_throttle, n_speed)
    battery_current: onp.ndarray  # With the avionics [A]
    energy_per_height: onp.ndarray  # Battery energy (open-circuit) per metre gained [J/m]
    charge_per_height: onp.ndarray  # [C/m]


def climb(
    dsn: d.Design,
    airspeed,
    throttle=(1.0,),
    battery_voltage=hw.battery_voltage_nominal,
    model_size="medium",
) -> Climb:
    """
    Steady, straight climbs of the design at each throttle and airspeed [m/s].

    The airplane is trimmed by its ruddervators (asb.Trim with AeroBuildup) at the flight path angle
    gamma where the thrust T of the powertrain at that airspeed balances D + W sin(gamma). Since D
    depends on gamma (the lift is W cos(gamma)), this is iterated: gamma = asin((T - D) / W).
    Speeds at which the airplane cannot be trimmed raise a RuntimeError from asb.Trim.
    """
    throttle = onp.atleast_1d(onp.asarray(throttle, dtype=float))
    airspeed = onp.atleast_1d(onp.asarray(airspeed, dtype=float))
    T, V = onp.meshgrid(throttle, airspeed, indexing="ij")
    power = powertrain(T, V, battery_voltage=battery_voltage)
    mass_props = dsn.mass_props_TOGW
    weight = mass_props.mass * hw.g
    analysis = functools.partial(asb.AeroBuildup, model_size=model_size)

    gamma = onp.zeros(T.size)
    for _ in range(6):
        trim = asb.Trim(
            airplane=dsn.airplane,
            op_point=asb.OperatingPoint(velocity=V.ravel()),
            mass_props=mass_props,
            controls=["Elevator"],
            flight_path_angle=gamma,
            analysis=analysis,
        )
        new_gamma = onp.degrees(
            onp.arcsin(onp.clip((power["thrust"].ravel() - trim.aero["D"]) / weight, -0.99, 0.99))
        )
        converged = onp.max(onp.abs(new_gamma - gamma)) < 0.01
        gamma = new_gamma
        if converged:
            break

    shape = T.shape
    gamma = gamma.reshape(shape)
    climb_rate = V * onp.sin(onp.radians(gamma))
    battery_current = power["battery_current"] + avionics_current
    with onp.errstate(divide="ignore", invalid="ignore"):
        charge_per_height = onp.where(climb_rate > 0, battery_current / climb_rate, onp.inf)
    return Climb(
        throttle=throttle,
        airspeed=airspeed,
        flight_path_angle=gamma,
        climb_rate=climb_rate,
        drag=onp.asarray(trim.aero["D"]).reshape(shape),
        alpha=onp.asarray(trim.op_point.alpha).reshape(shape),
        elevator=onp.asarray(trim.deflections["Elevator"]).reshape(shape),
        power=power,
        battery_current=battery_current,
        energy_per_height=battery_voltage * charge_per_height,
        charge_per_height=charge_per_height,
    )


def best_climb_rate(c: Climb, row: int = 0) -> dict:
    """The fastest climb on row `row` of the throttle grid (by default the first, full throttle)."""
    j = int(onp.argmax(c.climb_rate[row]))
    return _condition(c, row, j)


def least_energy_climb(c: Climb) -> dict:
    """The throttle and airspeed of the grid that gain height for the least battery energy."""
    i, j = onp.unravel_index(onp.argmin(c.energy_per_height), c.energy_per_height.shape)
    return _condition(c, int(i), int(j))


def _condition(c: Climb, i: int, j: int) -> dict:
    return dict(
        throttle=float(c.throttle[i]),
        airspeed=float(c.airspeed[j]),
        flight_path_angle=float(c.flight_path_angle[i, j]),
        climb_rate=float(c.climb_rate[i, j]),
        battery_current=float(c.battery_current[i, j]),
        energy_per_height=float(c.energy_per_height[i, j]),
        charge_per_height=float(c.charge_per_height[i, j]),
        rpm=float(c.power["rpm"][i, j]),
        thrust=float(c.power["thrust"][i, j]),
        total_efficiency=float(c.power["total_efficiency"][i, j]),
    )


##### Mission


def mission(
    climb_condition: dict,
    sink_rate: float,
    heights=launch_heights,
    battery_voltage=hw.battery_voltage_nominal,
) -> dict:
    """
    Flights on one charge: climb from the ground to each height on the motor, at `climb_condition`
    (from `best_climb_rate` or `least_energy_climb`), then glide down in still air at `sink_rate`
    [m/s], and repeat until the usable charge is spent.

    The usable charge is `battery_usable_fraction` of the rated capacity. The avionics draw
    `avionics_current` in the glide too. Returns a dict of arrays, one value per height [m]:
    "climb_time", "glide_time", "cycle_time" [s], "climb_energy" (open-circuit voltage times charge,
    avionics included) [J], "climb_charge", "cycle_charge" [C], "climbs" (per charge, fractional),
    "flight_time" (per charge) [s], and "climbing_fraction" (of the flight time).
    """
    heights = onp.asarray(heights, dtype=float)
    usable_charge = hw.battery_capacity * hw.battery_usable_fraction
    climb_time = heights / climb_condition["climb_rate"]
    glide_time = heights / sink_rate
    climb_charge = climb_condition["battery_current"] * climb_time
    cycle_charge = climb_charge + avionics_current * glide_time
    climbs = usable_charge / cycle_charge
    return dict(
        heights=heights,
        climb_time=climb_time,
        glide_time=glide_time,
        cycle_time=climb_time + glide_time,
        climb_energy=battery_voltage * climb_charge,
        climb_charge=climb_charge,
        cycle_charge=cycle_charge,
        climbs=climbs,
        flight_time=climbs * (climb_time + glide_time),
        climbing_fraction=climb_time / (climb_time + glide_time),
    )


def analyze_mission(params: dict, n_speeds: int = 16, throttles=None) -> dict:
    """
    The whole analysis of one design: its minimum-sink glide (`feather.design.analyze`), its climbs
    on a grid of throttle and airspeed (from 0.95 to 2.6 times the minimum-sink speed), the fastest
    and the most economical climb, and the missions at both.
    """
    if throttles is None:
        throttles = onp.round(onp.arange(1.0, 0.39, -0.05), 2)
    dsn, perf = d.analyze(params)
    speeds = perf["speed"] * onp.linspace(0.95, 2.6, n_speeds)
    c = climb(dsn, speeds, throttles)
    fastest = best_climb_rate(c)
    cheapest = least_energy_climb(c)
    return dict(
        design=dsn,
        perf=perf,
        climb=c,
        fastest=fastest,
        cheapest=cheapest,
        mission_fastest=mission(fastest, perf["sink_rate"]),
        mission_cheapest=mission(cheapest, perf["sink_rate"]),
    )
