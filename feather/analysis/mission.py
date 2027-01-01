"""
Powered climb, and the mission per battery charge: climb on the motor, then glide down at minimum sink.

The powertrain is the Buzzard 4gram 1S PRO-BRICK combo (see `feather.hardware`): an EX1103 6000 kV
motor on a 5 A ESC, a 1S LiPo of the design's capacity, and the design's propeller: the GWS EP-5030 (5 x 3 in)
or the 5.5 x 3.3 in folding one (`feather.propulsion.propellers`).

Assumptions:
- Mark Drela's first-order motor model [Drela], with the resistance of the ESC and the wires lumped
  into the motor's. The ESC is an ideal chopper: at throttle (duty cycle) d it gives the motor d times
  the battery's terminal voltage, and draws d times the motor current from the battery.
- The battery is an open-circuit voltage behind its internal resistance. The open-circuit voltage is
  the nominal 3.7 V, the average over a discharge, unless given.
- The propeller follows the UIUC CT and CP versus J data [UIUC], interpolated linearly. The GWS's were
  taken at 9047 rpm (the folding one's: `feather.propulsion`); at lower rpm, CT is scaled down by (rpm / 9047)^0.1 for the lower Reynolds
  number (an estimate: low-Re propeller data drop a few percent in CT for a 20% drop in rpm).
- The thrust acts along the motor's shaft, if the design says how it stands (`propulsion.with_thrust_line`), else along the flight path. The propeller's stream adds drag to what stands in it (`propulsion.stream_drag`), no lift. In the glide, the stopped propeller's drag is in `feather.design`'s sink rate.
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

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp

from feather import blades as own_blades
from feather import design as d
from feather import hardware as hw
from feather import propulsion
from feather import transition

rho = 1.225  # Sea-level standard air [kg/m^3]
propeller_data_rpm = propulsion.propellers[False][2]  # Of the UIUC data of the GWS EP-5030 [UIUC]
propeller_reynolds_exponent = 0.1  # CT ~ rpm^0.1 below the data's rpm: an estimate (see above)
avionics_current = hw.avionics_current
launch_heights = (30.0, 60.0, 100.0)  # [m]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "mission"


##### Powertrain


def propeller_coefficients(J, rpm, folding=False):
    """
    CT and CP of the GWS EP-5030, or of the `folding` propeller, at advance ratio J = V / (n D) and speed `rpm`
    (`feather.propulsion.propellers`), or of a design's own (`feather.blades.of`).

    Linear interpolation of the data; beyond the last point (the GWS's: J = 0.563), linear extrapolation, so
    that the thrust reaches zero (near J = 0.59) and turns negative (windmilling) past it.
    Below the data's rpm, CT is scaled by (rpm / data's)^0.1; CP is not.
    """
    if isinstance(folding, dict):
        return own_blades.coefficients(J, rpm, folding)
    _, data, data_rpm = propulsion.propellers[bool(folding)]
    J = onp.asarray(J, dtype=float)

    def interp(y):
        slope = (y[-1] - y[-2]) / (data["J"][-1] - data["J"][-2])
        return onp.where(
            J <= data["J"][-1],
            onp.interp(J, data["J"], y),
            y[-1] + slope * (J - data["J"][-1]),
        )

    reynolds_factor = onp.minimum(onp.asarray(rpm) / data_rpm, 1) ** propeller_reynolds_exponent
    return interp(data["CT"]) * reynolds_factor, interp(data["CP"])


def powertrain(
    throttle,
    airspeed,
    battery_voltage=hw.battery_voltage_nominal,
    motor_resistance=hw.motor_resistance,
    battery_resistance=hw.battery_resistance,
    folding=False,
    motor_kv=hw.motor_kv,
    no_load_current=hw.motor_no_load_current,
    diameter=None,
    blades=(1.0, 1.0),
):
    """
    The steady operating point of battery, ESC, motor and propeller, at a throttle (ESC duty cycle,
    0 to 1) and an airspeed [m/s]. Both may be arrays, which broadcast.

    `battery_voltage` is the open-circuit voltage of the cell [V]; `folding`: with the folding propeller, or a design's own (`feather.blades.of`). The rpm at which the motor torque
    [Drela] equals the propeller torque [UIUC] is found by bisection.

    For other drives (feather.review.propulsion): `motor_kv` [rpm/V] and `no_load_current` [A] of another motor, `diameter` [m] of a propeller of the same shape,
    and `blades`, what its CT and CP are times the data's. A gear of ratio G that passes a share e of the torque is a motor of Kv / G whose propeller has CP / e.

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
    kv = motor_kv * np.pi / 30  # [rad/s/V]
    D0 = propulsion.diameter_of(folding)
    D = D0 if diameter is None else diameter
    resistance = motor_resistance + throttle**2 * battery_resistance  # Seen by the motor

    def state(n):  # n: revolutions per second
        rpm = 60 * n
        J = airspeed / onp.maximum(n * D, 1e-9)
        CT, CP = (x * k for x, k in zip(propeller_coefficients(J, rpm * (D / D0) ** 2, folding), blades))  # (The data's rpm stands for a Reynolds number, n D^2)
        motor_current = (throttle * battery_voltage - 2 * np.pi * n / kv) / resistance
        motor_torque = (motor_current - no_load_current) / kv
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
    motor_voltage = throttle * (battery_voltage - battery_current * battery_resistance)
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

    The airplane is trimmed by its ruddervators (asb.Trim with AeroBuildup), all points at once, at the flight path angle
    where the thrust of the powertrain (with the design's own propeller) at that airspeed balances the weight along the
    path and the drag: AeroBuildup's plus that of the motor and brick in the flow (hardware.pod_excrescence_drag_area; the
    propeller spins) and of the exposed rib tails (`feather.design.rib_drag_area`). Unlike the optimizer's climb
    (`feather.propulsion.climb`), on the wing as built, not as the air twists it.
    Where the airplane cannot be trimmed, the results are NaN.
    """
    throttle = onp.atleast_1d(onp.asarray(throttle, dtype=float))
    airspeed = onp.atleast_1d(onp.asarray(airspeed, dtype=float))
    T, V = onp.meshgrid(throttle, airspeed, indexing="ij")
    pod_drag = 0.5 * rho * V.ravel() ** 2 * (
        hw.pod_excrescence_drag_area + d.exposed_drag_area(dsn.params) + d.rib_drag_area(dsn.params, V.ravel()))
    power = powertrain(T, V, battery_voltage=battery_voltage, battery_resistance=hw.battery(dsn.params)["resistance"],
                       folding=own_blades.of(dsn.params))
    pod_drag = pod_drag + propulsion.stream_drag(dsn.params, power["thrust"].ravel())
    mass_props = dsn.mass_props_TOGW
    analysis = transition.wing_analysis(dsn.params, model_size=model_size)

    try:
        trim = asb.Trim(
            airplane=dsn.airplane,
            op_point=asb.OperatingPoint(velocity=V.ravel()),
            mass_props=mass_props,
            controls=["Elevator"],
            thrust=power["thrust"].ravel() - pod_drag,
            analysis=propulsion.with_thrust_line(analysis, dsn.params, mass_props, power["thrust"].ravel()),
        )
    except asb.Trim.TrimError as error:  # Some points have no trim: NaN there, and the rest as found
        trim = error.trim
    gamma, drag, alpha, elevator = (onp.broadcast_to(x, T.size) for x in (
        trim.flight_path_angle_deg, trim.aero["D"], trim.op_point.alpha_deg, trim.deflections_deg["Elevator"]))

    shape = T.shape
    gamma = gamma.reshape(shape)
    climb_rate = V * onp.sin(onp.radians(gamma))
    battery_current = power["battery_current"] + avionics_current
    with onp.errstate(divide="ignore", invalid="ignore"):
        charge_per_height = onp.where(
            climb_rate > 0, battery_current / climb_rate, onp.where(onp.isnan(climb_rate), onp.nan, onp.inf)
        )
    return Climb(
        throttle=throttle,
        airspeed=airspeed,
        flight_path_angle=gamma,
        climb_rate=climb_rate,
        drag=(drag + pod_drag).reshape(shape),
        alpha=alpha.reshape(shape),
        elevator=elevator.reshape(shape),
        power=power,
        battery_current=battery_current,
        energy_per_height=battery_voltage * charge_per_height,
        charge_per_height=charge_per_height,
    )


def best_climb_rate(c: Climb, row: int = 0) -> dict:
    """The fastest climb on row `row` of the throttle grid (by default the first, full throttle)."""
    j = int(onp.nanargmax(c.climb_rate[row]))
    return _condition(c, row, j)


HANDS_OFF_THROTTLE = 0.6  # The most at which the airplane climbs by itself, its sticks held (the simulator's flights, 2026-12-31): at full throttle it goes over


def least_energy_climb(c: Climb, most: float = 1.0) -> dict:
    """The throttle, at `most` that much, and airspeed of the grid that gain height for the least battery energy."""
    energy = onp.where(c.throttle[:, None] <= most + 1e-9, c.energy_per_height, onp.nan)
    i, j = onp.unravel_index(onp.nanargmin(energy), energy.shape)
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
    capacity=hw.battery_capacity,
    avionics_current=avionics_current,
) -> dict:
    """
    Flights on one charge: climb from the ground to each height on the motor, at `climb_condition`
    (from `best_climb_rate` or `least_energy_climb`), then glide down in still air at `sink_rate`
    [m/s], and repeat until the usable charge is spent.

    The usable charge is `battery_usable_fraction` of the rated `capacity` [C]. The avionics draw
    `avionics_current` in the glide too. Returns a dict of arrays, one value per height [m]:
    "climb_time", "glide_time", "cycle_time" [s], "climb_energy" (open-circuit voltage times charge,
    avionics included) [J], "climb_charge", "cycle_charge" [C], "climbs" (per charge, fractional),
    "flight_time" (per charge) [s], and "climbing_fraction" (of the flight time).
    """
    heights = onp.asarray(heights, dtype=float)
    usable_charge = capacity * hw.battery_usable_fraction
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
    for name, condition in dict(fastest=fastest, cheapest=cheapest).items():
        if condition["airspeed"] in (speeds[0], speeds[-1]):
            warnings.warn(f"The {name} climb is at the edge of the speed grid: widen it.")
    return dict(
        design=dsn,
        perf=perf,
        climb=c,
        fastest=fastest,
        cheapest=cheapest,
        mission_fastest=mission(fastest, perf["sink_rate"], capacity=hw.battery(params)["capacity"]),
        mission_cheapest=mission(cheapest, perf["sink_rate"], capacity=hw.battery(params)["capacity"]),
        battery_capacity=hw.battery(params)["capacity"],
    )


##### Figures and report

FASTEST_COLOR = "#d62728"  # The full-throttle, fastest climb
CHEAPEST_COLOR = "#ff7f0e"  # The least-energy climb, which the missions fly
GLIDE_COLOR = "#1f77b4"  # Gliding, the motor off
CONTEXT_COLOR = "0.7"


def plot_climb_performance(result: dict, path: Path) -> None:
    """Climb rate and battery energy per metre versus airspeed, at full and part throttle."""
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    c = result["climb"]
    fastest, cheapest = result["fastest"], result["cheapest"]
    i_cheapest = int(onp.argmin(onp.abs(c.throttle - cheapest["throttle"])))
    shown = sorted(
        {0, i_cheapest, *range(0, len(c.throttle), 3)}, key=lambda i: -c.throttle[i]
    )
    fig, (ax_rate, ax_energy) = plt.subplots(2, 1, sharex=True, figsize=(7, 7))
    for i in shown:
        color = {0: FASTEST_COLOR, i_cheapest: CHEAPEST_COLOR}.get(i, CONTEXT_COLOR)
        lw = 2 if color != CONTEXT_COLOR else 1.2
        label = f"{c.throttle[i]:.0%}" + (" throttle" if i == 0 else "")
        rate_ok = c.climb_rate[i] > 0
        ax_rate.plot(c.airspeed, c.climb_rate[i], color=color, lw=lw)
        energy = onp.where(rate_ok, c.energy_per_height[i], onp.nan)
        ax_energy.plot(c.airspeed, energy, color=color, lw=lw)
        if color != CONTEXT_COLOR:  # Label where the two highlighted lines are apart
            k = int(0.85 * (len(c.airspeed) - 1))
            ax_energy.annotate(
                f"{c.throttle[i]:.0%}", (c.airspeed[k], energy[k]), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center", color=color, fontsize=9,
            )
        if not onp.any(rate_ok):  # This throttle does not climb at all
            continue
        j = int(onp.nanargmax(onp.where(rate_ok, c.climb_rate[i], onp.nan)))
        ax_rate.annotate(
            label, (c.airspeed[j], c.climb_rate[i, j]), xytext=(0, 4),
            textcoords="offset points", ha="center", va="bottom", color=color, fontsize=9,
        )
    ax_rate.plot(fastest["airspeed"], fastest["climb_rate"], "o", color=FASTEST_COLOR)
    ax_rate.annotate(
        f"Fastest: {fastest['climb_rate']:.2f} m/s at {fastest['airspeed']:.1f} m/s",
        (fastest["airspeed"], fastest["climb_rate"]), xytext=(0, -12),
        textcoords="offset points", color=FASTEST_COLOR, fontsize=9, va="top", ha="center",
    )
    ax_energy.plot(cheapest["airspeed"], cheapest["energy_per_height"], "o", color=CHEAPEST_COLOR)
    ax_energy.annotate(
        f"Least energy: {cheapest['energy_per_height']:.2f} J/m\n"
        f"at {cheapest['throttle']:.0%} throttle and {cheapest['airspeed']:.1f} m/s",
        (cheapest["airspeed"], cheapest["energy_per_height"]), xytext=(0, 45),
        textcoords="offset points", color=CHEAPEST_COLOR, fontsize=9, ha="center",
    )
    v_ms = result["perf"]["speed"]
    for ax in (ax_rate, ax_energy):
        ax.axvline(v_ms, color=CONTEXT_COLOR, ls="--", lw=1)
    ax_rate.text(v_ms, 0.02, " min-sink speed", color="0.5", fontsize=8, transform=ax_rate.get_xaxis_transform())
    e_min = onp.nanmin(c.energy_per_height)
    ax_energy.set_ylim(0.9 * e_min, 2 * e_min)
    ax_rate.set_ylim(bottom=0)
    ax_rate.set_ylabel("Climb rate [m/s]")
    ax_energy.set_ylabel("Energy\nper height\n[J/m]")
    ax_energy.set_xlabel("Airspeed [m/s]")
    mass = result["design"].mass_props_TOGW.mass
    p.show_plot(
        f"Powered climb, {mass * 1e3:.1f} g, {hw.battery_voltage_nominal:.1f} V battery",
        savefig=path,
        show=False,
    )


def plot_mission(result: dict, path: Path) -> None:
    """Height versus time over one charge, for each launch height: climbs and glides."""
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    m = result["mission_cheapest"]
    cheapest = result["cheapest"]
    sink_rate = result["perf"]["sink_rate"]
    usable_charge = result.get("battery_capacity", hw.battery_capacity) * hw.battery_usable_fraction
    fig, axes = plt.subplots(len(m["heights"]), 1, sharex=True, figsize=(8, 6.5))
    for k, (ax, h) in enumerate(zip(axes, m["heights"])):
        t, charge = 0.0, usable_charge
        charge_per_height = m["cycle_charge"][k] / h
        while charge > 1e-9:
            top = min(h, charge / charge_per_height)  # The last climb uses what is left
            t_top = t + top / cheapest["climb_rate"]
            t_end = t_top + top / sink_rate
            ax.plot([t / 60, t_top / 60], [0, top], color=CHEAPEST_COLOR, lw=1.5)
            ax.plot([t_top / 60, t_end / 60], [top, 0], color=GLIDE_COLOR, lw=1.5)
            t, charge = t_end, charge - top * charge_per_height
        ax.set_ylim(0, 1.25 * h)
        ax.set_ylabel("Height [m]")
        ax.text(
            0.99, 0.97,
            f"{m['climbs'][k]:.1f} climbs to {h:.0f} m, {m['flight_time'][k] / 60:.1f} min, "
            f"{m['climbing_fraction'][k]:.0%} of it climbing",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
        )
    h = m["heights"][-1]
    t_top = h / cheapest["climb_rate"] / 60
    axes[-1].annotate("climb", (t_top / 2, h / 2), xytext=(-4, 0), textcoords="offset points",
                     ha="right", va="center", color=CHEAPEST_COLOR, fontsize=9)
    axes[-1].annotate("glide", (t_top + h / sink_rate / 120, h / 2), xytext=(4, 0),
                     textcoords="offset points", ha="left", va="bottom", color=GLIDE_COLOR, fontsize=9)
    axes[-1].set_xlabel("Time [min]")
    p.show_plot(
        f"One charge: climbs at {cheapest['throttle']:.0%} throttle and {cheapest['climb_rate']:.2f} m/s, "
        f"glides at {sink_rate:.3f} m/s sink",
        savefig=path,
        show=False,
    )


def summary(results: dict) -> str:
    """A text table of the key numbers of each design (keyed by name), side by side."""
    names = list(results)
    rows = []

    def row(label, f):
        rows.append([label] + [f(results[n]) for n in names])

    row("Mass [g]", lambda r: f"{r['design'].mass_props_TOGW.mass * 1e3:.1f}")
    row("Min sink [m/s]", lambda r: f"{r['perf']['sink_rate']:.3f}")
    row("Min-sink speed [m/s]", lambda r: f"{r['perf']['speed']:.2f}")
    for key, name in [("fastest", "Fastest climb"), ("cheapest", "Least-energy climb")]:
        row(f"{name}: throttle", lambda r: f"{r[key]['throttle']:.0%}")
        row("  airspeed [m/s]", lambda r: f"{r[key]['airspeed']:.2f}")
        row("  climb rate [m/s]", lambda r: f"{r[key]['climb_rate']:.2f}")
        row("  climb angle [deg]", lambda r: f"{r[key]['flight_path_angle']:.1f}")
        row("  battery current [A]", lambda r: f"{r[key]['battery_current']:.2f}")
        row("  energy [J/m]", lambda r: f"{r[key]['energy_per_height']:.2f}")
        row("  battery to height efficiency", lambda r: f"{r['design'].mass_props_TOGW.mass * hw.g / r[key]['energy_per_height']:.1%}")
    for k, h in enumerate(launch_heights):
        prefix = f"To {h:.0f} m (least energy):"
        row(prefix + " climb time [s]", lambda r: f"{r['mission_cheapest']['climb_time'][k]:.1f}")
        row("  climb energy [J]", lambda r: f"{r['mission_cheapest']['climb_energy'][k]:.0f}")
        row("  glide time [s]", lambda r: f"{r['mission_cheapest']['glide_time'][k]:.0f}")
        row("  climbs per charge", lambda r: f"{r['mission_cheapest']['climbs'][k]:.1f}")
        row("  flight time per charge [min]", lambda r: f"{r['mission_cheapest']['flight_time'][k] / 60:.1f}")
        row("  fraction of time climbing", lambda r: f"{r['mission_cheapest']['climbing_fraction'][k]:.1%}")
    row("Flight time per charge, fastest climbs [min]", lambda r: f"{r['mission_fastest']['flight_time'][0] / 60:.1f}")

    check = static_test_check()
    widths = [max(len(r[i]) for r in rows + [[""] + names]) for i in range(len(names) + 1)]
    lines = ["  ".join(s.ljust(w) for s, w in zip([""] + names, widths))]
    lines += ["  ".join(s.ljust(w) for s, w in zip(r, widths)) for r in rows]
    lines += [
        "",
        f"Battery {hw.battery_voltage_nominal} V open-circuit, {hw.battery_resistance} ohm; usable "
        f"{hw.battery_capacity * hw.battery_usable_fraction / 3.6:.0f} mAh; avionics {avionics_current * 1e3:.0f} mA.",
        f"Static test [Buzzard], 60 gf at 2.8 A and 3.5 V: the model needs {check['current_for_thrust']:.2f} A "
        f"for 60 gf, and gives {check['thrust_at_current'] / hw.g * 1e3:.0f} gf at 2.8 A. Effective resistance "
        f"from the thrust {check['resistance_from_thrust']:.2f} ohm, from the current "
        f"{check['resistance_from_current']:.2f} ohm (model: {hw.motor_resistance} ohm).",
    ]
    return "\n".join(lines)


def main(argv=None):
    paths = [ROOT / "designs" / "design_2023.json"] + [
        Path(a) for a in (sys.argv[1:] if argv is None else argv)
    ]
    results = {}
    for path in paths:
        name = Path(path).stem
        if name in results:
            continue
        result = analyze_mission(d.load_params(path))
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        plot_climb_performance(result, out / "climb_performance.png")
        plot_mission(result, out / "mission.png")
        results[name] = result
    text = summary(results)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
