"""
What drives the airplane, how well its parts match, and what other drives would do. All by `mission.powertrain`, the page's own climbs
(`mission.climb`), and what `hardware` and `propulsion` say of the parts.

Sources (read 2027-01-01):
    [SA1103]  EaglePower SA1103 6000 kV, 0.395 ohm: a listing's text (rcsearch.ru), of a motor of the same stator; Happymodel gives no resistance of the EX1103.
    [EX1103]  Happymodel's table of the EX1103: 3.7 g, and bench runs up to 4.6 A at 14.8 V with this winding (happymodel.cn, 2019-06-04).
    [F1404]   T-Motor F1404: 9.34 g with 150 mm of leads; 2900, 3800, 4600 kV: 310, 195, 138 mohm, 0.4, 0.5, 0.6 A idle at 10 V (store.tmotor.com).
    [F1204]   T-Motor F1204 5000 kV: 6.9 g with its leads, 240 mohm, 0.7 A idle at 10 V (store.tmotor.com).
    [AP05]    AP-05 5000 kV for one cell: 5.7 g, 60 g of static thrust with the GWS 5x3, no resistance given (buzzardmodels.com).
    [Small]   Folding blades of 4.5 x 3 in with this yoke's 1.5 mm pins (Aloft Hobbies); a 4.1 x 2 in folder for a 1.5 mm shaft (Angelwing).
    [Becker]  K. M. Becker, Int. J. Heat Mass Transfer 6, 1963: a cylinder turning in still air, Nu = 0.133 Re^(2/3) Pr^(1/3).
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

from feather import geometry as geo
from feather import hardware as hw
from feather import propulsion
from feather.analysis import mission

ROOT = Path(__file__).parents[2]
WINDING = 0.395  # [ohm] Of `hardware.motor_resistance`, the motor's own part [SA1103]: the rest is the ESC's, the leads' and their plugs'
GEAR = dict(efficiency=0.9, mass=1.0e-3)  # Of one stage of small spur gears with its shaft and bearings (judged)
INCH = 0.0254

# Other drives: what it is, and how it differs from the design's. `more` [kg] of mass than the design's motor, `sold` if it can be bought as it stands here
OTHERS = (
    dict(key="p45", name="Same motor, a 4.5 in propeller", diameter=4.5 * INCH, sold="blades sold as 4.5 × 3 in, for the same pins"),
    dict(key="p41", name="Same motor, a 4.1 in propeller", diameter=4.1 * INCH, sold="a folder sold as 4.1 × 2 in, for this shaft"),
    dict(key="g2", name="Same motor, geared 2 : 1", gear=2.0, more=GEAR["mass"], sold=None),
    dict(key="g3", name="Same motor, geared 3 : 1", gear=3.0, more=GEAR["mass"], sold=None),
    dict(key="f1404_2900", name="T-Motor F1404, 2,900 rpm/V", kv=2900, winding=0.310, no_load=0.4, more=9.34e-3 - hw.motor_mass, sold="sold"),
    dict(key="f1404_3800", name="T-Motor F1404, 3,800 rpm/V", kv=3800, winding=0.195, no_load=0.5, more=9.34e-3 - hw.motor_mass, sold="sold"),
    dict(key="f1204", name="T-Motor F1204, 5,000 rpm/V", kv=5000, winding=0.240, no_load=0.7, more=6.9e-3 - hw.motor_mass, sold="sold"),
)


def rewound(kv: float) -> dict:
    """The same motor with as much copper in fewer or more turns: its resistance goes with 1 / Kv^2, and its friction's torque stays."""
    return dict(kv=kv, winding=WINDING * (hw.motor_kv / kv) ** 2, no_load=hw.motor_no_load_current * kv / hw.motor_kv)


def drive(throttle, airspeed, capacity, kv=hw.motor_kv, winding=WINDING, no_load=hw.motor_no_load_current, gear=None, diameter=None, blades=(1.0, 1.0), **_) -> dict:
    """`mission.powertrain` of such a drive on a cell of `capacity` [C], what is ahead of the winding as it is."""
    return mission.powertrain(
        throttle, airspeed, motor_resistance=winding + hw.motor_resistance - WINDING, battery_resistance=hw.battery(dict(battery_capacity=capacity))["resistance"], folding=True,
        motor_kv=kv / (gear or 1), no_load_current=no_load, diameter=diameter, blades=(blades[0], blades[1] / (GEAR["efficiency"] if gear else 1)))


def climbs(params: dict, climb: dict, mass: float, sink: float, capacity: float, **other) -> dict:
    """
    The fastest climb at full throttle of this airplane with another drive, and the height per charge, by the page's own climbs: at each of their airspeeds the climb
    rate goes with the thrust (between their throttles, and on along the last two), and with the weight. Neither the trim at another weight nor another balance is in it.
    """
    speed, thrust, rate = (np.array(a, dtype=float) for a in (climb["airspeed"], climb["power"]["thrust"], climb["climb_rate"]))
    s = drive(1.0, speed, capacity, **other)
    pull = s["thrust"] - propulsion.stream_drag(params, s["thrust"], other.get("diameter")) + propulsion.stream_drag(params, s["thrust"])  # What the stream takes more
    own = hw.battery(params)["mass"]
    weight = (mass + other.get("more", 0.0) + hw.battery(dict(battery_capacity=capacity))["mass"] - own) / mass
    up = np.full(len(speed), np.nan)
    for j, x in enumerate(pull):
        k = np.argsort(thrust[:, j])
        k = k[np.isfinite(rate[k, j])]
        if len(k) > 1:
            t, r = thrust[k, j], rate[k, j]
            up[j] = np.interp(x, t, r) if x <= t[-1] else r[-1] + (x - t[-1]) * (r[-1] - r[-2]) / (t[-1] - t[-2])
    j = int(np.nanargmax(up / weight))
    v, current = up[j] / weight, s["battery_current"][j] + hw.avionics_current
    ascent = capacity * hw.battery_usable_fraction / (current / v + hw.avionics_current / sink)  # As `design`'s total_ascent
    back_emf = s["rpm"][j] * (other.get("gear") or 1) / other.get("kv", hw.motor_kv)
    useful = s["shaft_power"][j] * (GEAR["efficiency"] if other.get("gear") else 1)
    return dict(
        speed=speed[j], climb_rate=v, ascent=ascent, current=current, rpm=s["rpm"][j], thrust=s["thrust"][j], back_emf=back_emf, motor_voltage=s["motor_voltage"][j],
        motor_efficiency=useful / (s["motor_voltage"][j] * s["motor_current"][j]), propeller_efficiency=s["propulsive_power"][j] / useful,
        heat=s["motor_voltage"][j] * s["motor_current"][j] - useful)


def least_cell(asked: dict, *args, **other) -> float | None:
    """The smallest capacity [C], in steps of 5 mAh, with which a drive still does what is asked of the climb at full throttle."""
    for mAh in range(100, 305, 5):
        c = climbs(*args, 3.6 * mAh, **other)
        if c["climb_rate"] >= asked["climb_rate"] and c["ascent"] >= asked["ascent"] and c["current"] <= hw.battery(dict(battery_capacity=3.6 * mAh))["current_max"]:
            return 3.6 * mAh
    return None


def budget(power: dict, i: int, j: int, drag: float, weight: float, climb_rate: float, airspeed: float) -> dict:
    """Where the cell's power goes [W] in the page's climb `i`, `j`: in order, down to the height gained."""
    P = {k: power[k][i][j] for k in ("battery_power", "motor_voltage", "motor_current", "shaft_power", "propulsive_power")}
    at_motor, I = P["motor_voltage"] * P["motor_current"], P["motor_current"]
    winding = WINDING * I**2
    leads = (hw.motor_resistance - WINDING) * I**2
    return dict(
        cell=P["battery_power"], lost_cell=P["battery_power"] - at_motor, lost_leads=leads, lost_winding=winding, lost_friction=at_motor - leads - winding - P["shaft_power"],
        lost_propeller=P["shaft_power"] - P["propulsive_power"], drag=drag * airspeed, height=weight * climb_rate, shaft=P["shaft_power"], thrust_power=P["propulsive_power"])


def warming(power: dict) -> dict:
    """
    How much the motor warms up above the air [K] over a climb: one lump of `capacity` [J/K], cooled by hA. The least: only its own winding's heat, and a bell that turns
    in open air [Becker]. The most: all the heat of motor, ESC and leads in the motor, and nearly still air round it. Both with the resistance as it is when cold. `plate_softens` [deg C]: of the PETG of the motor's plate (`feather.cad.pod.petg_density`).
    """
    can = (hw.motor_diameter, 11e-3)  # [m] As `feather.cad.pod.motor_can_length` (judged)
    area = np.pi * can[0] * can[1] + 2 * np.pi / 4 * can[0] ** 2
    heat_capacity = 3.7e-3 * 450.0  # [J/K] 3.7 g [EX1103] of steel, copper, magnets and a little aluminium
    air = dict(conductivity=0.026, viscosity=1.5e-5, prandtl=0.71)
    seconds = np.arange(0, 121, 5.0)
    out = {}
    for name, (I, rpm, heat) in power.items():
        reynolds = rpm * 2 * np.pi / 60 * can[0] ** 2 / 2 / air["viscosity"]  # On the surface's speed and the diameter
        h = 0.133 * reynolds ** (2 / 3) * air["prandtl"] ** (1 / 3) * air["conductivity"] / can[0]
        friction = hw.motor_no_load_current * rpm / hw.motor_kv
        rows = []
        for watts, film in ((WINDING * I**2 + friction, h), (heat, 20.0)):  # 20 W/m^2/K (judged)
            tau = heat_capacity / (film * area)
            rows.append(dict(watts=watts, film=film, tau=tau, rise=watts / (film * area) * (1 - np.exp(-seconds / tau))))
        out[name] = rows
    return dict(seconds=seconds, heat_capacity=heat_capacity, area=area, cases=out, air=25.0, plate_softens=80.0, winding_at_bench=WINDING * 4.6**2, bench_current=4.6)


def blades_as_drawn(points: dict) -> dict:
    """The blades of the CAD, and their thrust and torque by blade elements (sim/tables/propeller.py, NeuralFoil's sections), as shares of the data's at `points` [(airspeed, rpm, thrust, torque)]."""
    from feather.cad import pod

    spec = importlib.util.spec_from_file_location("blade_elements", ROOT / "sim" / "tables" / "propeller.py")
    elements = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(elements)
    at, front, rear, thick = np.array(pod.blade_sections, dtype=float).T * 1e-3
    pitch, tip = pod.folding_blade_pitch * 1e-3, pod.folding_blade_diameter / 2 * 1e-3
    r = np.linspace(at[0], at[-1], 25)
    chord, t = np.interp(r, at, front - rear), np.interp(r, at, thick)
    shares = {}
    for name, (V, rpm, thrust, torque) in points.items():
        polar = elements.section_polar(pod.blade_camber, np.clip(t / chord, 0.02, 0.3), np.hypot(2 * np.pi * rpm / 60 * r, V) * chord / elements.NU)
        T, Q = elements.cross_flow(r, chord, pitch, polar, tip, V, rpm / 60)[:2]
        shares[name] = [T / thrust, Q / torque]
    return dict(radius=at, chord=front - rear, thickness=thick, angle=np.degrees(np.arctan2(pitch, 2 * np.pi * at)), tip=tip, pitch=pitch, hinge=pod.blade_hinge * 1e-3, shares=shares,
                angle_75=float(np.degrees(np.arctan2(pitch, 2 * np.pi * 0.75 * tip))), chord_75=float(np.interp(0.75 * tip, at, front - rear)))


def thrust_line(params: dict, cg, thrust: float, mass: float) -> dict:
    """The thrust's moment about the CG [N m], nose up positive, and how far over the CG its line passes [m], with the shaft 0 to 12 deg down (`propulsion.with_thrust_line` has the same)."""
    nose, z = params["x_nose"] - cg[0], geo.motor_z - cg[2]
    downs = np.arange(0.0, 13.0)
    turns = [geo.motor_turn(dict(params, motor_down=a)) for a in downs]
    moment = np.array([z * (-thrust * t[0, 0]) - nose * (-thrust * t[2, 0]) for t in turns])
    own = int(round(params["motor_down"]))
    return dict(down=downs, moment=moment, over=-moment / thrust, as_cg=moment / (mass * hw.g), own=own, motor_z=geo.motor_z)


def data(params, perf, page, saved=None) -> dict | None:
    w = page.get("power")
    if not w or not params.get("folding_propeller"):
        return None
    climb, mass, cell = w["climb"], page["mass"]["total"], hw.battery(params)
    weight, sink = mass * hw.g, perf["sink_rate"]
    resistance, D = cell["resistance"], propulsion.folding_propeller_diameter
    at = {k: (climb["throttle"].index(w[k]["throttle"]), climb["airspeed"].index(w[k]["airspeed"])) for k in ("fastest", "cheapest")}
    P = lambda key, which: climb["power"][key][at[which][0]][at[which][1]]  # noqa: E731

    ### Torque and power against rpm
    kv = hw.motor_kv * np.pi / 30
    rpm = np.linspace(0, 22000, 111)
    motors = {}
    for which in at:
        d = w[which]["throttle"]
        full = (d * hw.battery_voltage_nominal - rpm * np.pi / 30 / kv) / (hw.motor_resistance + d**2 * resistance)
        torque = (full - hw.motor_no_load_current) / kv
        power = torque * rpm * np.pi / 30
        taken = d * full * hw.battery_voltage_nominal
        motors[which] = dict(throttle=d, torque=np.where(torque >= 0, torque, np.nan), power=np.where(torque >= 0, power, np.nan), efficiency=np.where((torque >= 0) & (full > 0), power / np.maximum(taken, 1e-9), np.nan))
    flights = {}
    for name, V in (("still", 0.0), ("glide", perf["speed"]), ("climb", w["fastest"]["airspeed"])):
        n = np.maximum(rpm, 1.0) / 60
        J = V / (n * D)
        _, CP = mission.propeller_coefficients(J, rpm, True)
        inside = J <= propulsion.folding_propeller_data["J"][-1]
        torque = np.where(inside, CP / (2 * np.pi) * mission.rho * n**2 * D**5, np.nan)
        flights[name] = dict(speed=V, torque=torque, power=torque * rpm * np.pi / 30)
    runs = {k: dict(rpm=w[k]["rpm"], speed=w[k]["airspeed"], power=P("shaft_power", k), torque=P("shaft_power", k) / (w[k]["rpm"] * np.pi / 30), efficiency=P("shaft_power", k) / P("battery_power", k)) for k in at}

    ### Over the airspeed
    V = np.linspace(0, 6, 61)
    speeds = {}
    for which in at:
        s = mission.powertrain(w[which]["throttle"], V, battery_resistance=resistance, folding=True)
        I, terminal = s["motor_current"], s["motor_voltage"]
        ahead = (hw.motor_resistance - WINDING) * I
        speeds[which] = dict(
            thrust=s["thrust"], current=s["battery_current"], cell=terminal * I / s["battery_power"], leads=(terminal - ahead) / terminal, motor=s["shaft_power"] / ((terminal - ahead) * I),
            propeller=s["propeller_efficiency"], total=s["total_efficiency"])

    ### Other drives
    args = (params, climb, mass, sink)
    q = json.loads((ROOT / "designs" / "feather.settings.json").read_text())
    from feather.design import Settings

    asked = dict(climb_rate=q.get("climb_rate_min", Settings.climb_rate_min), ascent=q.get("total_ascent_min", Settings.total_ascent_min))
    lighter = next((r for r in (page.get("package") or {}).get("what_if") or [] if r[0].startswith("All-up mass -3")), None)
    per_gram = (page["polar"]["min_sink"]["sink_rate"] - lighter[2]) / 3 if lighter else None  # [m/s] of sink for a gram less
    drives = []
    for other in (dict(key="now", name="As designed", sold="sold"), *OTHERS, dict(key="rewound", name="Same motor, wound for 4,000 rpm/V", sold=None, **rewound(4000))):
        least = least_cell(asked, *args, **other)
        as_high = least_cell(dict(asked, ascent=drives[0]["ascent"] if drives else 0.0), *args, **other)  # That climbs as high per charge as the design does now
        saved_mass = None if least is None else cell["mass"] - hw.battery(dict(battery_capacity=least))["mass"] - other.get("more", 0.0)
        drives.append({**other, **climbs(*args, cell["capacity"], **other), "least_cell": least, "as_high": as_high, "saved": saved_mass})
    lines = dict(
        propeller=[dict(at=x, **climbs(*args, cell["capacity"], diameter=x * INCH)) for x in np.arange(5.5, 2.99, -0.25)],
        gear=[dict(at=x, **climbs(*args, cell["capacity"], gear=x, more=GEAR["mass"])) for x in np.arange(1.25, 4.01, 0.25)],
        winding=[dict(at=x, **climbs(*args, cell["capacity"], **rewound(x))) for x in np.arange(7500, 2999, -500)])

    speed, sink_speed = w["fastest"]["airspeed"], perf["speed"]
    drawn = blades_as_drawn({k: (v["speed"], v["rpm"], w[k]["thrust"], v["torque"]) for k, v in runs.items()})
    folded = lambda area: 0.5 * mission.rho * sink_speed**3 * area / weight  # noqa: E731  Sink [m/s] that a drag area costs, by its power over the weight
    best = [dict(rpm=rpm[i], power=m["power"][i]) for m in motors.values() for i in [int(np.nanargmax(m["power"]))]]
    thin = {k: climbs(*args, cell["capacity"], blades=drawn["shares"]["fastest"], diameter=x) for k, x in (("as_drawn", None), ("small_as_drawn", OTHERS[0]["diameter"]))}
    solved = json.loads((ROOT / "designs" / "feather_solved.performance.json").read_text())
    return dict(
        asked=asked, prices=dict(climb_rate=solved.get("multiplier_climb_rate"), ascent=solved.get("multiplier_total_ascent")),
        motor=dict(kv=hw.motor_kv, resistance=hw.motor_resistance, winding=WINDING, no_load=hw.motor_no_load_current, mass=hw.motor_mass, torque_per_amp=1 / kv, diameter=hw.motor_diameter,
                   constant=1 / kv / WINDING**0.5, check=mission.static_test_check(), test=hw.propeller_static_thrust_test),
        esc=dict(current_max=hw.esc_current_max, mass=hw.brick_mass, voltage=hw.battery_voltage_nominal),
        cell=dict(capacity=cell["capacity"], mass=cell["mass"], resistance=resistance, voltage=hw.battery_voltage_nominal, usable=hw.battery_usable_fraction, current_max=cell["current_max"], size=cell["size"], avionics=hw.avionics_current),
        propeller=dict(diameter=D, pitch=propulsion.folding_propeller_pitch, mass=hw.folding_propeller_mass, data=propulsion.folding_propeller_data, data_rpm=propulsion.folding_propeller_data_rpm,
                       exponent=propulsion.propeller_reynolds_exponent, folded=hw.folding_propeller_drag_area, rigid=hw.propeller_drag_area, sink_folded=folded(hw.folding_propeller_drag_area), sink_rigid=folded(hw.propeller_drag_area),
                       drawn=drawn, **thin),
        rpm=rpm, motors=motors, flights=flights, climbs=runs, most=dict(zip(motors, best)), airspeed=V, speeds=speeds, climb_speed=speed,
        budget={k: budget(climb["power"], *at[k], climb["drag"][at[k][0]][at[k][1]], weight, w[k]["climb_rate"], w[k]["airspeed"]) for k in at},
        heat=warming({k: (P("motor_current", k), w[k]["rpm"], P("motor_voltage", k) * P("motor_current", k) - P("shaft_power", k)) for k in at}),
        drives=drives, lines=lines, gear=GEAR, per_gram=per_gram,
        thrust_line=thrust_line(params, page["mass"]["cg"], w["fastest"]["thrust"], mass),
    )
