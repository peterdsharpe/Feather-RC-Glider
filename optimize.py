"""
Optimize Feather: wing A (built up, film on top only, its bottom open) from its last optimum, designs/feather_solved.json, for the settings
of `WING_A`, compare the result with it, and move its body forward by `BODY_FORWARD`: that is the design to build, designs/feather.json.

    uv run python optimize.py             # About 35 minutes: on a machine with memory to spare, not a shared one
    uv run python optimize.py --polish    # Then again with the exact Hessian, which can find a little less sink

First with the riblets' spacing free, then again with a whole number of riblets.
Keeps the results in build/runs/ (feather_free, feather_solved, and feather, with its body moved) and prints how the second compares with
the saved one. To adopt it, copy build/runs/feather.* and feather_solved.* to designs/ and make its package again (make_package.py). Another start can end a percent or so apart: before
you trust a small difference, start from another design too (--start).
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import aerosandbox.numpy as np

from feather import design as d
from feather import hardware as hw

DESIGNS = Path(__file__).parent / "designs"
RUNS = Path(__file__).parent / "build" / "runs"

SETTINGS = d.Settings(variant="clean_sheet")  # The requirements, with the V-tail's shape and size free
# Wing A as Peter wants it now (2026-12-30: built up, the bottom open, about 1.50 m). What he prefers is in the objective, never a
# constraint: the span is free, and lands where sink, turn and hours put it with today's models; when those change, so does it. The
# weights: ordinary and very smooth air alike, slow glides most, and his hours at 1 mm/s of sink each. Without `span_weight` the span
# lands at 1.53 m, on a curve so flat (0.22 m/s per m^2) that 0.7 mm/s for each 10 cm takes it to about 1.50 m, which he likes and which
# goes through doors more easily: calibrate it again if he wants another span, not if the models move it. The twist's smoothing is ten
# times the default: at that, the first rib stood 0.7 to 2.2 deg above its neighbours, for less gain than one start differs from the next.
# The tube, the cell, the rib caps and the tail's 3 mm core are held as they are sold; 2 mm would sink 0.4 mm/s less, but a push of
# 61 g at a tail's tip breaks it, not 92. `rib_bays` is a count: with
# fewer than 7 the film's pull tips the trailing-edge strip over between ribs (`structures.te_strip_tipping_factor`: 0.65 of it at 5, 1.9 at 7).
# Peter wants to fly it with the stick held, power on and off, straight and circling, in wind, and gave 5 to 10 mm/s of sink for it (2026-12-31). These cost 6.7 mm/s of the
# objective over the limits before them. Chosen among 18 designs by the simulator's hands-off flights: this one climbs at 60% throttle and circles by itself in 2 m/s of wind.
# With the tail's trim nearer neutral (`rudder_pitch_max` 1.0) the nose keeps still with the rudder at 3 m/s too, for 3 mm/s more, and it circles worse.
HANDS_OFF = dict(
    static_margin_min=0.16, speed_margin_min=0.08, spiral_time_to_double_min=-4.0, mode_speed_ratios=(0.9, 1.4, 2.0), rudder_pitch_max=1.6,
    turn_deflection_max=21.0)  # The turn's up-elevator comes on top of a trim near neutral: 21 of the 25 deg of travel
WING_A = dataclasses.replace(
    SETTINGS, hours_weight=1e-3, span_weight=7e-3, twist_roughness_weight=1e-4, objective_speed_ratios=(0.9, 1.0, 1.1, 1.25, 1.4), objective_weights=(1, 1, 1, 1, 0.5), speed_ratios=(0.9, 1.4, 1.55, 1.7, 2.0),
    extra_n_crits=(11.0,), total_ascent_min=300.0, boom_length_max=hw.boom_length_max, rib_bays=7, **HANDS_OFF, held=("boom_scale", "battery_capacity", "rib_cap_thickness", "vtail_sheet_thickness"))

# How the motor stands [deg], where the start does not say: held, as no model here sees what it is for. Peter's simulator flew 0 to 12 deg down (2026-12-31): with the
# sticks held, the nose's rise at full power grows slowest at 9. To the side it wants 1 to 2 deg left, of unsure sign: none, and shims for the first flights (`pod.motor_shim`)
MOTOR = dict(motor_down=9.0, motor_right=0.0)

# [m] The pod, the boom and the tail go this far forward under the finished wing, and the CG 9.1 mm with them, to 100 mm behind the root's leading edge. The saved
# optimum was found with AeroSandbox 6378e966, whose AeroBuildup gave it 16% of static margin; since f5708674 it gives 2.6 to 5% along the trim curve at 3.6 to 4.7 m/s, and at least 8% with the CG moved
# so, as its nonlinear lifting line does (2027-01-01). An optimum found with the present one has its margins as it is, and needs no move. It costs 5 mm/s of sink in the glide and 7 in the turn by this model, and in the simulator the airplane then climbs at 60% throttle by itself in
# 22 of 24 flights in 4 m/s of wind, and circles in 21 of 24 in 2 m/s. Its turn asks 23 deg of a ruddervator's 25.
BODY_FORWARD = 0.0143
MOVED = dict(turn_deflection_max=24.0)  # What `WING_A` asks, where the moved design may miss it


def optimize(settings: d.Settings, start: dict, guess: dict, name: str, polish: bool = False):
    """
    `feather.design.optimize` from the design `start`, its trims first solved again at these settings from those of `guess` (its
    performance); with `polish`, then with the exact Hessian (`feather.design.polish_optimum`), kept if that converges or finds a
    lower objective. Keeps the result in build/runs/, as `name`.
    """
    t = time.time()
    try:
        _, guess = d.analyze(start, settings, init_speeds=(guess["speed"],), guess=guess)
    except RuntimeError:
        print(f"  {name}: the start's trims did not converge; starting from the guess", flush=True)
    design, performance = d.optimize(settings, start=start, guess=guess)
    save(name, design, performance, RUNS)  # Before the polish, which can fail
    if polish:
        try:
            polished = d.polish_optimum(settings, design.params, performance)
        except Exception as error:  # noqa: BLE001
            print(f"  {name}: the polish failed ({type(error).__name__}: {error}); kept the L-BFGS result", flush=True)
        else:
            if polished[1]["converged"] or (polished[1]["acceptable"] and polished[1]["solver_objective"] < performance["solver_objective"]):
                design, performance = polished
                save(name, design, performance, RUNS)
            else:
                print(f"  {name}: the polish did not converge; kept the L-BFGS result", flush=True)
    state = "converged" if performance["converged"] else "acceptable" if performance["acceptable"] else "NOT CONVERGED"
    print(f"{name}: {(time.time() - t) / 60:.0f} min, {state}, largest violation {performance['violation']:.1e}, objective {performance['solver_objective']:.4f}", flush=True)
    return design, performance


def of_stock(params: dict, settings: d.Settings) -> tuple:
    """`params` with a whole number of riblets in each rib bay and the tail's core of the next thickness sold, and `settings` that hold them."""
    riblets = max(int(np.ceil(params["rib_spacing"] / params["riblet_spacing"] - 1 - 0.15)), 0)  # A little over a whole number is that number
    sold = hw.vtail_core_stocks[params["vtail_core"]]
    thickness = next((t for t in sold if t >= params["vtail_sheet_thickness"] - 0.1e-3), sold[-1])
    return (dict(params, riblet_spacing=params["rib_spacing"] / (riblets + 1), vtail_sheet_thickness=thickness),
            dataclasses.replace(settings, riblets_per_bay=riblets, held=tuple(dict.fromkeys((*settings.held, "vtail_sheet_thickness")))))


def body_forward(params: dict, by: float) -> dict:
    """`params` with the pod, the boom, the tail and the ballast `by` [m] forward: the wing slid aft on the boom."""
    return dict(params, **{k: params[k] - by for k in ("x_nose", "x_tail", "ballast_x")})


def save(name: str, design: d.Design, performance: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    d.save_params(design.params, directory / f"{name}.json")
    (directory / f"{name}.performance.json").write_text(
        json.dumps(
            {k: np.array(v, dtype=float).tolist() for k, v in performance.items()},
            indent=4,
        )
        + "\n"
    )


def report(saved: dict, new: dict) -> None:
    """The saved design's performance beside the new one's."""
    print(f"{'':34s}{'saved':>10s}{'new':>10s}{'change':>10s}")
    for key, label, scale in (
        ("objective", "Objective [mm/s]", 1e3), ("sink_rate", "Least sink, straight [mm/s]", 1e3), ("turn_sink_rate", "Least sink in the turn [mm/s]", 1e3),
        ("speed", "Speed of least sink [m/s]", 1), ("LD", "L/D there", 1), ("span", "Span [m]", 1), ("wing_area", "Wing area [m^2]", 1),
        ("mass", "Mass [g]", 1e3), ("build_hours", "Hands-on hours, wing", 1), ("climb_rate", "Climb rate [m/s]", 1), ("total_ascent", "Climb per charge [m]", 1),
        ("static_margin", "Static margin", 1), ("airfoil_max_thickness", "Airfoil thickness, root", 1), ("airfoil_max_camber", "Airfoil camber, root", 1),
    ):
        a, b = float(saved[key]) * scale, float(new[key]) * scale
        print(f"{label:34s}{a:10.4g}{b:10.4g}{b / a - 1:+10.1%}")


def main(start: Path, polish: bool) -> None:
    params, guess = {**MOTOR, **d.load_params(start)}, json.loads(start.with_suffix(".performance.json").read_text())
    design, performance = optimize(WING_A, params, guess, "feather_free")
    params, settings = of_stock(design.params, WING_A)
    design, performance = optimize(settings, params, performance, "feather_solved", polish)
    report(json.loads((DESIGNS / "feather_solved.performance.json").read_text()), performance)
    solved = design.params
    for share in (0.55, 1.0):  # In two steps: in one, the slowest glide's trim runs off
        design, performance = d.analyze(body_forward(solved, share * BODY_FORWARD), moved := dataclasses.replace(settings, **MOVED), init_speeds=(performance["speed"],), guess=performance)
    save("feather", design, performance, RUNS)
    for name, its in (("feather_solved", settings), ("feather", moved)):
        changed = {f.name: v for f in dataclasses.fields(its) if (v := getattr(its, f.name)) != f.default}
        (RUNS / f"{name}.settings.json").write_text(json.dumps(changed, indent=1) + "\n")  # As make_package.py reads them


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start", type=Path, default=DESIGNS / "feather_solved.json", help="the design to start from (.json, its .performance.json beside it)")
    parser.add_argument("--polish", action="store_true", help="solve the second stage again with the exact Hessian: more memory and time")
    args = parser.parse_args()
    main(args.start, args.polish)
