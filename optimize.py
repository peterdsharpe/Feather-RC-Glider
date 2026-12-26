"""
Optimize Feather: search the ways to build it for the lowest sink rate, and compare with the 2023 design.

    uv run python optimize.py             # The designs, about 2.5 hours (two optimizations at a time)
    uv run python optimize.py --trades    # Also the span and foam-density trades, about 1.5 hours more

1. The 2023 design, analyzed as drawn (its printed tail, the cast foam wing, the rigid propeller).
2. The parts in hand: a new cast-foam wing and a new balsa tail, with the rigid propeller
   (designs/option_cast_foam_rigid.json), optimized from the 2023 design.
3. From there, every other way to build the wing (`hardware.WING_CONSTRUCTIONS`) with the rigid or a
   folding propeller (designs/option_<construction>_<propeller>.json).
4. The best of these is the 2026 design (designs/design_2026.json).

Each design has designs/<name>.performance.json: what `feather.design` computes for it. Prints a
comparison.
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

def optimize(settings: d.Settings, start: dict, guess: dict):
    """
    `feather.design.optimize`, then a check of the result's minimum sink from several starting speeds:
    if one sinks slower, the optimizer stopped at a local minimum over speed, so optimize again from it.
    Keeps the result in build/runs/.
    """
    t = time.time()
    name = f"{settings.variant}_{option_name(start)}_{settings.span:g}m"
    design, performance = d.optimize(settings, start=start, guess=guess)
    print(
        f"  {name}: optimized in {(time.time() - t) / 60:.1f} min "
        f"({'converged' if performance['converged'] else 'NOT CONVERGED'}): sink rate {performance['sink_rate']:.4f} m/s",
        flush=True,
    )
    _, check = d.analyze(design.params, settings)
    if check["sink_rate"] < 0.995 * performance["sink_rate"]:
        print(
            f"  It sinks {check['sink_rate']:.4f} m/s at {check['speed']:.2f} m/s, not {performance['sink_rate']:.4f} m/s "
            f"at {performance['speed']:.2f} m/s: optimizing again from there."
        )
        design, performance = d.optimize(settings, start=design.params, guess=check)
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
        ("sink_rate", "Min sink rate [m/s]", 1),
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
    print(f"{'':32s}" + "".join(f"{n:>16s}" for n in names))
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
    foam = hw.eps_density if params["wing_construction"] == "foam_core" else hw.foam_density
    return dataclasses.replace(settings, foam_density=foam)


def optimize_all(jobs: dict) -> dict:
    """Runs `optimize` on each of `jobs` ({name: (settings, start, guess)}), two at a time."""
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {name: pool.submit(optimize, *job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


def main(trades: bool = False):
    results = {}

    ### 1. The 2023 design
    _, results["2023"] = d.analyze(d.DESIGN_2023)
    save("design_2023", d.make_design(d.DESIGN_2023), results["2023"])

    ### 2. The parts in hand. Each optimization starts from the previous design and its trimmed flight
    # conditions: first a new wing on the 2023 tail with the 2023 airfoil, then everything, with a balsa tail.
    settings = d.Settings(variant="new_wing", free_airfoil=False)
    design, performance = optimize(settings, start=d.DESIGN_2023, guess=results["2023"])
    settings = dataclasses.replace(settings, variant="clean_sheet", free_airfoil=True)
    start = {**design.params, "vtail_areal_density": hw.vtail_areal_density}
    in_hand, results["cast_foam_rigid"] = optimize(settings, start=start, guess=performance)
    save("option_cast_foam_rigid", in_hand, results["cast_foam_rigid"])

    ### 3. Every other way to build it, from there
    jobs = {}
    for construction in hw.WING_CONSTRUCTIONS:
        for folding in (False, True):
            start = {**in_hand.params, "wing_construction": construction, "folding_propeller": folding}
            if option_name(start) not in results:
                jobs[option_name(start)] = (settings_for(settings, start), start, results["cast_foam_rigid"])
    for name, (design, performance) in optimize_all(jobs).items():
        results[name] = performance
        save(f"option_{name}", design, performance)

    ### 4. The best is the 2026 design
    options = [name for name in results if name != "2023"]
    best = min(options, key=lambda name: results[name]["sink_rate"])
    design_2026 = d.make_design(d.load_params(DESIGNS / f"option_{best}.json"))
    save("design_2026", design_2026, results[best])
    print(f"The 2026 design: {best}, {1 - results[best]['sink_rate'] / results['2023']['sink_rate']:.1%} less sink than 2023.")
    report(results)

    if trades:
        run_trades(design_2026, results[best], settings_for(settings, design_2026.params))


def run_trades(design: d.Design, performance: dict, settings: d.Settings) -> None:
    """
    Writes designs/trades.json: the design re-optimized for other spans (two at a time), with a boom of any
    length (a longer tube of the same kind can be bought); and, for a foam wing, analyzed as it is with
    other foam densities, since a cast wing can come out lighter or heavier than planned.
    """
    trades = {"span": {settings.span: performance}, "foam_density": {}}
    spans = [0.6, 0.8, 1.25, 1.5, 2.0]
    jobs = {
        span: (dataclasses.replace(settings, span=span, boom_length_max=np.inf), design.params, performance)
        for span in spans
    }
    for span, (_, result) in optimize_all(jobs).items():
        trades["span"][span] = result
        print(f"span {span} m: sink rate {result['sink_rate']:.4f} m/s", flush=True)
    densities = {"cast_foam": [32, 43, 55, 64], "foam_core": [12, 16, 24, 32]}.get(design.params["wing_construction"], [])
    for density in densities:
        _, trades["foam_density"][density] = d.analyze({**design.params, "foam_density": density}, settings)
        print(f"foam {density} kg/m^3: sink rate {trades['foam_density'][density]['sink_rate']:.4f} m/s", flush=True)
    as_lists = {
        trade: {key: {k: np.array(v, dtype=float).tolist() for k, v in perf.items()} for key, perf in runs.items()}
        for trade, runs in trades.items()
    }
    (DESIGNS / "trades.json").write_text(json.dumps(as_lists, indent=4) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trades", action="store_true")
    main(trades=parser.parse_args().trades)
