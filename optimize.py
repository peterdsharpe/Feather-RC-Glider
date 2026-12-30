"""
Optimize Feather: search the ways to build it for the lowest sink rate, at the size that physics picks,
and compare with the 2023 design.

    uv run python optimize.py --workers 7            # The designs: under an hour on a 32-core box
    uv run python optimize.py --workers 7 --trades   # Also what the requirements cost
    uv run python optimize.py --trades-only          # Only those, of designs/design_2026.json

Each optimization runs in a process of its own and takes about 8 GB, so run this on a remote box (a
Brev CPU instance), not on a shared workstation; on four shared cores it took about 5 hours.

1. The 2023 design, analyzed as drawn (its printed tail, the cast foam wing, the rigid propeller).
2. Every way to build the wing (`hardware.WING_CONSTRUCTIONS`) with the rigid or a folding propeller,
   each optimized with its span free (designs/option_<construction>_<propeller>.json), from the warm
   start designs/start.json (an earlier optimum; any reasonable design will do, more slowly), and each
   polished with the exact Hessian.
3. The best of these is the 2026 design (designs/design_2026.json).
4. With --trades, designs/trades.json: the 2026 design re-optimized for other climb rates (the size of
   the airplane is bound by its fixed motor's climb), and with its span held at 1 m.

Each design has designs/<name>.performance.json: what `feather.design` computes for it. Every
optimization's result is also kept in build/runs/. Prints a comparison.
"""

import argparse
import dataclasses
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import aerosandbox.numpy as np

from feather import design as d
from feather import hardware as hw

DESIGNS = Path(__file__).parent / "designs"
RUNS = Path(__file__).parent / "build" / "runs"  # Every optimization's result, by what it optimized

def optimize(settings: d.Settings, start: dict, guess: dict, polish: bool = True):
    """
    `feather.design.optimize`, then a check of the result's minimum sink from two starting speeds, 20%
    below and 25% above its own: if one sinks slower, the optimizer stopped at a local minimum over
    speed, so optimize again from it. Then a polish with the exact Hessian (`feather.design.polish_optimum`),
    kept if it converges (or, with `polish` False, none). Keeps the result in build/runs/.
    """
    t = time.time()
    name = (
        f"{option_name(start)}_climb_{settings.climb_rate_min:g}"
        + ("" if settings.free_span else f"_span_{settings.span:g}m")
        + ("" if settings.vtail_aspect_ratio_bounds == d.Settings().vtail_aspect_ratio_bounds else f"_vtail_AR_{settings.vtail_aspect_ratio_bounds[1]:g}x")
        + ("" if tuple(settings.objective_speed_ratios) == (1.0,) else "_band")
    )
    design, performance = d.optimize(settings, start=start, guess=guess)
    print(
        f"  {name}: optimized in {(time.time() - t) / 60:.1f} min "
        f"({'converged' if performance['converged'] else 'acceptable' if performance['acceptable'] else 'NOT CONVERGED'}"
        f", best iterate {performance.get('best_iteration', float('nan')):.0f} of {performance.get('iterations', float('nan')):.0f}): "
        f"sink rate {performance['sink_rate']:.4f} m/s, objective {performance.get('solver_objective', float('nan')):.4f}",
        flush=True,
    )
    try:  # (Only a point design flies its design point at its minimum sink, which the check compares.)
        if tuple(settings.objective_speed_ratios) != (1.0,):
            raise RuntimeError
        _, check = d.analyze(design.params, settings, init_speeds=(0.8 * performance["speed"], 1.25 * performance["speed"]))
    except RuntimeError:  # Neither start trimmed, or no point design: no sign of another minimum
        check = performance
    if check["sink_rate"] < 0.995 * performance["sink_rate"]:
        print(
            f"  It sinks {check['sink_rate']:.4f} m/s at {check['speed']:.2f} m/s, not {performance['sink_rate']:.4f} m/s "
            f"at {performance['speed']:.2f} m/s: optimizing again from there.",
            flush=True,
        )
        again = d.optimize(settings, start=design.params, guess=check)
        if again[1]["sink_rate"] < performance["sink_rate"]:
            design, performance = again
    save(name + "_lbfgs", design, performance, RUNS)  # Before the polish, which can fail
    if not polish:
        save(name, design, performance, RUNS)
        return design, performance
    try:
        polished = d.polish_optimum(settings, design.params, performance)
    except Exception as error:  # noqa: BLE001
        print(f"  {name}: the polish failed ({type(error).__name__}: {error}); kept the L-BFGS result", flush=True)
        save(name, design, performance, RUNS)
        return design, performance
    # Kept if it converged, or if it found a feasible point (`design._solve`'s best iterate) of lower objective
    better = polished[1]["converged"] or (
        polished[1]["acceptable"] and polished[1]["solver_objective"] < performance.get("solver_objective", float("inf"))
    )
    print(
        f"  {name}: polished ({'converged' if polished[1]['converged'] else 'acceptable' if better else 'NOT CONVERGED, kept the L-BFGS result'}): "
        f"sink rate {polished[1]['sink_rate']:.4f} m/s, objective {polished[1]['solver_objective']:.4f} "
        f"(L-BFGS {performance.get('solver_objective', float('nan')):.4f})",
        flush=True,
    )
    if better:
        design, performance = polished
    save(name, design, performance, RUNS)
    return design, performance


def save(name: str, design: d.Design, performance: dict, directory: Path = DESIGNS) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    d.save_params(design.params, directory / f"{name}.json")
    (directory / f"{name}.performance.json").write_text(
        json.dumps(
            {k: np.array(v, dtype=float).tolist() for k, v in performance.items()},
            indent=4,
        )
        + "\n"
    )


def report(results: dict) -> None:
    keys = [
        ("mass", "Mass [g]", 1e3),
        ("span", "Span [m]", 1),
        ("sink_rate", "Min sink rate [m/s]", 1),
        ("climb_rate", "Climb rate [m/s]", 1),
        ("speed", "Min-sink speed [m/s]", 1),
        ("LD", "L/D at min sink", 1),
        ("CL", "CL at min sink", 1),
        ("reynolds", "Wing Reynolds number", 1e-3),
        ("turn_sink_rate", "Sink rate in the turn [m/s]", 1),
        ("static_margin", "Static margin", 1),
        ("wing_area", "Wing area [m^2]", 1),
        ("wing_aspect_ratio", "Wing aspect ratio", 1),
        ("airfoil_max_thickness", "Airfoil thickness", 1),
        ("airfoil_max_camber", "Airfoil camber", 1),
    ]
    names = list(results)
    print(f"{'':32s}" + "".join(f"{n[:15]:>16s}" for n in names))
    for key, label, scale in keys:
        print(
            f"{label:32s}"
            + "".join(f"{float(results[n][key]) * scale:16.4g}" for n in names)
        )
    print(
        f"{'Min L/D, 0.9-2x min-sink speed':32s}"
        + "".join(f"{min(results[n]['envelope_LD']):16.4g}" for n in names)
    )


def option_name(params: dict) -> str:
    propeller = "folding" if params["folding_propeller"] else "rigid"
    return f"{params['wing_construction']}_{propeller}"


def settings_for(settings: d.Settings, params: dict) -> d.Settings:
    """`settings`, with the foam density of the design's wing construction."""
    foam = {"foam_core": hw.eps_density, "xps_core": hw.xps_density}.get(params["wing_construction"], hw.foam_density)
    return dataclasses.replace(settings, foam_density=foam)


SETTINGS = d.Settings(variant="clean_sheet")  # The requirements: a balsa V-tail, sized and stretched
# Wing A as Peter wants it now (2026-12-30: built up, the bottom open, about 1.50 m). What he prefers is in the objective, never a
# constraint: the span is free, and lands where sink, turn and hours put it with today's models; when those change, so does it. The
# weights: ordinary and very smooth air alike, slow glides most, and his hours at 1 mm/s of sink each. Without `span_weight` the span
# lands at 1.53 m, on a curve so flat (0.22 m/s per m^2) that 0.7 mm/s for each 10 cm takes it to about 1.50 m, which he likes and which
# goes through doors more easily: calibrate it again if he wants another span, not if the models move it. The twist's smoothing is ten
# times the default: at that, the first rib stood 0.7 to 2.2 deg above its neighbours, for less gain than one start differs from the next.
# The tube, the cell and the rib caps are held as they are sold; `rib_bays` is a count.
WING_A = dataclasses.replace(
    SETTINGS, hours_weight=1e-3, span_weight=7e-3, twist_roughness_weight=1e-4, objective_speed_ratios=(0.9, 1.0, 1.1, 1.25, 1.4), objective_weights=(1, 1, 1, 1, 0.5), speed_ratios=(0.9, 1.4, 1.7, 2.0),
    extra_n_crits=(11.0,), total_ascent_min=300.0, boom_length_max=hw.boom_length_max, rib_bays=5, held=("boom_scale", "battery_capacity", "rib_cap_thickness"))
WORKERS = 2  # Processes at a time: two on a shared workstation; on a remote box, one per job (--workers)


def optimize_all(jobs: dict) -> dict:
    """Runs `optimize` on each of `jobs` ({name: (settings, start, guess)}, or {name: (function, *args)}),
    `WORKERS` at a time."""
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {
            name: pool.submit(*job) if callable(job[0]) else pool.submit(optimize, *job) for name, job in jobs.items()
        }
        return {name: future.result() for name, future in futures.items()}


def main(trades: bool = False):
    results = {}
    settings = SETTINGS

    ### 1. The 2023 design, analyzed alongside 2., every way to build it, from the warm start
    start = d.load_params(DESIGNS / "start.json")
    guess = json.loads((DESIGNS / "start.performance.json").read_text())
    jobs = {"2023": (d.analyze, d.DESIGN_2023)}
    for construction in hw.WING_CONSTRUCTIONS:
        for folding in (False, True):
            params = {**start, "wing_construction": construction, "folding_propeller": folding}
            params["foam_density"] = settings_for(settings, params).foam_density
            jobs[option_name(params)] = (settings_for(settings, params), params, guess)
    for name, (design, performance) in optimize_all(jobs).items():
        results[name] = performance
        if name == "2023":
            save("design_2023", design, performance)
            continue
        save(f"option_{name}", design, performance)
        print(f"{name}: sink rate {performance['sink_rate']:.4f} m/s at {performance['span']:.2f} m span", flush=True)

    ### 3. The best is the 2026 design
    options = [name for name in results if name != "2023"]
    best = min(options, key=lambda name: results[name]["sink_rate"])
    design_2026 = d.make_design(d.load_params(DESIGNS / f"option_{best}.json"))
    save("design_2026", design_2026, results[best])
    print(
        f"The 2026 design: {best}, "
        f"{1 - results[best]['sink_rate'] / results['2023']['sink_rate']:.1%} less sink than 2023.",
        flush=True,
    )
    report(results)

    if trades:
        run_trades(design_2026, results[best], settings_for(settings, design_2026.params))


def run_trades(design: d.Design, performance: dict, settings: d.Settings) -> None:
    """
    Writes designs/trades.json: the design re-optimized with other climb-rate requirements (the fixed
    motor's climb bounds the airplane's size), with its span held at 1 m, and with its V-tail's aspect
    ratio allowed to four times the 2023 tail's (twice is the default bound).
    """
    jobs = {
        f"climb_{rate:g}": (dataclasses.replace(settings, climb_rate_min=rate), design.params, performance)
        for rate in (1.0, 2.0)
    }
    jobs["span_1m"] = (dataclasses.replace(settings, free_span=False, span=1.0), design.params, performance)
    jobs["vtail_aspect_ratio_4x"] = (dataclasses.replace(settings, vtail_aspect_ratio_bounds=(0.5, 4.0)), design.params, performance)
    trades = {"2026": performance}
    for name, (_, result) in optimize_all(jobs).items():
        trades[name] = result
        print(f"{name}: sink rate {result['sink_rate']:.4f} m/s at {result['span']:.2f} m span", flush=True)
    as_lists = {name: {k: np.array(v, dtype=float).tolist() for k, v in perf.items()} for name, perf in trades.items()}
    (DESIGNS / "trades.json").write_text(json.dumps(as_lists, indent=4) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trades", action="store_true", help="then the trades of the 2026 design")
    parser.add_argument("--trades-only", action="store_true", help="only the trades of designs/design_2026.json")
    parser.add_argument("--workers", type=int, default=WORKERS, help="optimizations at a time")
    args = parser.parse_args()
    WORKERS = args.workers
    if args.trades_only:
        params = d.load_params(DESIGNS / "design_2026.json")
        performance = json.loads((DESIGNS / "design_2026.performance.json").read_text())
        run_trades(d.make_design(params), performance, settings_for(SETTINGS, params))
    else:
        main(trades=args.trades)
