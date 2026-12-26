"""
Optimize Feather, and compare the result with the 2023 design.

    uv run python optimize.py             # The designs, about 1.5 hours
    uv run python optimize.py --trades    # Also the span and foam-density trades, about 2 hours more

Three designs, each optimized from the one before: the 2023 design (analyzed only), a new wing on the
2023 tail (new_wing), and the 2026 design, whose tail is new too, cut from balsa sheet instead of
printed. All are built of the same parts and materials (`feather.hardware`), except the tail. Writes
designs/<name>.json (the design parameters) and designs/<name>.performance.json (what
`feather.design` computes for it), and prints a comparison.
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

def optimize(settings: d.Settings, start: dict, guess: dict):
    """
    `feather.design.optimize`, then a check of the result's minimum sink from several starting speeds:
    if one sinks slower, the optimizer stopped at a local minimum over speed, so optimize again from it.
    """
    t = time.time()
    design, performance = d.optimize(settings, start=start, guess=guess)
    print(
        f"  optimized in {(time.time() - t) / 60:.1f} min ({'converged' if performance['converged'] else 'NOT CONVERGED'}): "
        f"sink rate {performance['sink_rate']:.4f} m/s",
        flush=True,
    )
    _, check = d.analyze(design.params, settings)
    if check["sink_rate"] < 0.995 * performance["sink_rate"]:
        print(
            f"  It sinks {check['sink_rate']:.4f} m/s at {check['speed']:.2f} m/s, not {performance['sink_rate']:.4f} m/s "
            f"at {performance['speed']:.2f} m/s: optimizing again from there."
        )
        design, performance = d.optimize(settings, start=design.params, guess=check)
    return design, performance


def save(name: str, design: d.Design, performance: dict) -> None:
    d.save_params(design.params, DESIGNS / f"{name}.json")
    (DESIGNS / f"{name}.performance.json").write_text(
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


def main(trades: bool = False):
    results = {}

    # Each optimization starts from the previous design and its trimmed flight conditions.
    _, results["2023"] = d.analyze(d.DESIGN_2023)
    save("design_2023", d.make_design(d.DESIGN_2023), results["2023"])

    ### A new wing on the 2023 tail: first with the 2023 airfoil, then with its own
    settings = d.Settings(variant="new_wing", free_airfoil=False)
    design, performance = optimize(settings, start=d.DESIGN_2023, guess=results["2023"])
    print(f"New wing, 2023 airfoil: sink rate {performance['sink_rate']:.4f} m/s")
    settings = dataclasses.replace(settings, free_airfoil=True)
    new_wing, results["new wing"] = optimize(settings, start=design.params, guess=performance)
    save("new_wing", new_wing, results["new wing"])

    ### The 2026 design: a balsa V-tail, whose size and aspect ratio are free too
    settings = dataclasses.replace(settings, variant="clean_sheet")
    start = {**new_wing.params, "vtail_areal_density": hw.vtail_areal_density}
    design_2026, results["2026"] = optimize(settings, start=start, guess=results["new wing"])
    save("design_2026", design_2026, results["2026"])

    sink = {k: v["sink_rate"] for k, v in results.items()}
    print(
        f"Minimum sink rate: the new wing alone {1 - sink['new wing'] / sink['2023']:.1%} below 2023, "
        f"with the new tail {1 - sink['2026'] / sink['2023']:.1%} below."
    )
    report(results)

    if trades:
        run_trades(design_2026, results["2026"], settings)


def run_trades(design: d.Design, performance: dict, settings: d.Settings) -> None:
    """
    Writes designs/trades.json: the design re-optimized for other spans; and analyzed as it is with other
    foam densities, since a cast wing can come out lighter or heavier than planned, and with a folding
    propeller instead of the rigid one.
    """
    trades = {"span": {settings.span: performance}, "foam_density": {}, "propeller": {"rigid": performance}}
    _, trades["propeller"]["folding"] = d.analyze({**design.params, "folding_propeller": True}, settings)
    print(f"folding propeller: sink rate {trades['propeller']['folding']['sink_rate']:.4f} m/s", flush=True)
    for span in [0.8, 1.2, 1.5]:
        _, trades["span"][span] = optimize(
            dataclasses.replace(settings, span=span), start=design.params, guess=performance
        )
        print(f"span {span} m: sink rate {trades['span'][span]['sink_rate']:.4f} m/s", flush=True)
    for density in [24, 32, 48, 64]:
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
