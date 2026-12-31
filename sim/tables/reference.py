"""
What the design's own model says of the flights that `check.py` compares: written as JSON, on the cluster.

    /path/to/svg.sh -c 4 -m 24G -t 1:00:00 'python -W ignore sim/tables/reference.py .scratch/out/reference.json'

Glides by component and their modes (AeroBuildup, `feather.analysis`), turns, climbs at full and at 60 percent throttle.
"""

import json
import sys
from pathlib import Path

import aerosandbox as asb
import numpy as np

from feather import design as dsn
from feather import handling
from feather import hardware as hw
from feather.analysis import mission
from feather.analysis import performance as pf

ROOT = Path(__file__).resolve().parents[2]
SPEEDS = [2.15, 2.25, 2.371, 2.6, 2.8, 2.9, 3.3, 3.5, 3.7, 4.2, 4.742]


def number(x):
    return float(np.ravel(x)[0])


def glide(design, speed, guess, n_crit=9.0, modes=True):
    """One glide of the design's polar: its trim, its forces and moments by component about the center of gravity, and its modes."""
    params, mass = design.params, design.mass_props_TOGW
    try:
        g = pf._solve_glides(design, speed, ("Elevator",), 0.0, mass, guess, n_crit=n_crit)
    except RuntimeError:
        return None
    g = {k: number(v) for k, v in g.items()}
    structure = dsn.wing_structure_of(params)
    twist, camber = dsn.flight_shape(design, structure, speed, g["alpha"], 1.0)
    airplane = dsn.deformed_airplane(design, twist, dsn.bend(structure, mass.mass * hw.g), camber).with_control_deflections(deflections_deg={"Elevator": g["Elevator"]})
    airplane.xyz_ref = list(mass.xyz_cg)
    at = asb.OperatingPoint(velocity=speed, alpha_deg=g["alpha"])
    analysis = pf.analysis(params, n_crit=n_crit)(airplane=airplane, op_point=at)
    aero = analysis.run_with_stability_derivatives()
    q = number(at.dynamic_pressure())

    class Trim:  # What `induced_drag_correction` reads of a trim
        op_point, mass_props = at, mass
    Trim.aero = aero
    correction, line = dsn.induced_drag_correction(design, Trim, twist, camber)
    out = dict(g, twist_tip=float(twist[-1]), camber_root=float(camber[0]), q=q, correction=number(correction), induced=number(line["D"]), span_efficiency=number(line["e"]))
    for name, c in (("wing", aero["wing_aero_components"][0]), ("tail", aero["wing_aero_components"][1]), ("body", aero["fuselage_aero_components"][0])):
        out[name] = dict(L=number(c.L), D=number(c.D), M=number(c.M_b[1] if hasattr(c, "M_b") else c.M_g[1]))
    out["extra_drag_area"] = number(dsn.parasite_drag_area(params, speed))
    out["derivatives"] = {k: number(aero[k]) for k in ("CLa", "Cma", "Cmq", "CLq", "Clp", "Clb", "Clr", "Cnb", "Cnr", "Cnp", "CYb") if k in aero}
    if modes:
        found = asb.get_modes(airplane, at, mass, aero, g=hw.g)
        out["modes"] = {k: [number(v["eigenvalue_real"]), number(v["eigenvalue_imag"])] for k, v in found.items()}
    return out


def turn(design, speed, bank, guess):
    """A banked glide of the design, and its drag by component."""
    mass = design.mass_props_TOGW
    g = {k: number(v) for k, v in pf._solve_glides(design, speed, ("Elevator", "Rudder"), bank, mass, guess).items()}
    structure = dsn.wing_structure_of(design.params)
    twist, camber = dsn.flight_shape(design, structure, speed, g["alpha"], 1 / np.cos(np.radians(bank)))
    airplane = dsn.deformed_airplane(design, twist, dsn.bend(structure, mass.mass * hw.g), camber).with_control_deflections(deflections_deg={k: g[k] for k in ("Elevator", "Rudder")})
    airplane.xyz_ref = list(mass.xyz_cg)
    at = handling.steady_turn(speed, g["alpha"], g["sideslip"], bank, g["gamma"])
    aero = pf.analysis(design.params)(airplane=airplane, op_point=at).run()

    class Trim:
        op_point, mass_props = at, mass
    Trim.aero = aero
    correction, line = dsn.induced_drag_correction(design, Trim, twist, camber)
    parts = zip(("wing", "tail", "body"), [*aero["wing_aero_components"], *aero["fuselage_aero_components"]])
    return dict(g, bank=bank, q=number(at.dynamic_pressure()), correction=number(correction), induced=number(line["D"]), span_efficiency=number(line["e"]),
                D=number(aero["D"]), D_induced=number(aero["D_induced"]) if "D_induced" in aero else None, **{k: dict(L=number(c.L), D=number(c.D)) for k, c in parts})


def main(out):
    params = dsn.load_params(ROOT / "designs" / "feather_A.json")
    perf = json.loads((ROOT / "designs" / "feather_A.performance.json").read_text())
    design = dsn.make_design(params)
    guess = dict(speed=perf["speed"], gamma=perf["gamma"], alpha=perf["alpha"], Elevator=perf["elevator"])
    glides = [g for g in (glide(design, v, guess) for v in SPEEDS) if g]
    smooth = [g for g in (glide(design, v, guess, 11.0, False) for v in SPEEDS) if g]
    turning = dict(gamma=perf["turn_gamma"], alpha=perf["turn_alpha"], sideslip=perf["turn_sideslip"], Elevator=perf["turn_elevator"], Rudder=perf["turn_rudder"])
    turns = [turn(design, perf["turn_speed"], 25.0, turning)]
    speeds = np.array([3.0, 3.5, 4.05, 4.6, 5.2])
    climb = mission.climb(design, speeds, throttle=(1.0, 0.6))
    c = dict(speed=speeds.tolist(), throttle=[1.0, 0.6], climb=climb.climb_rate.tolist(), elevator=climb.elevator.tolist(), alpha=climb.alpha.tolist(), rpm=climb.power["rpm"].tolist(),
             thrust=climb.power["thrust"].tolist(), current=climb.battery_current.tolist())
    Path(out).write_text(json.dumps(dict(glides=glides, very_smooth=smooth, turns=turns, climb=c), indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
