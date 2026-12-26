"""
Optimize Feather, and compare the result with the 2023 design.

    uv run python optimize.py             # The design variants, about 15 minutes
    uv run python optimize.py --trades    # Also the span and foam-density trades, about an hour more

Writes designs/<name>.json (the design parameters) and designs/<name>.performance.json (what
`feather.design` computes for it), and prints a comparison.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import aerosandbox.numpy as np

from feather import design as d

DESIGNS = Path(__file__).parent / "designs"

# Ease of build: the 2023 V-tail panels, boom and pod are built. A clean-sheet tail must beat the new wing
# alone by this much to be worth building.
CLEAN_SHEET_GAIN_REQUIRED = 0.03


def optimize(settings: d.Settings, start: dict, guess: dict):
    """
    `feather.design.optimize`, then a check of the result's minimum sink from several starting speeds:
    if one sinks slower, the optimizer stopped at a local minimum over speed, so optimize again from it.
    """
    design, performance = d.optimize(settings, start=start, guess=guess)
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


def load_performance(name: str) -> dict:
    return json.loads((DESIGNS / f"{name}.performance.json").read_text())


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
    _, results["2023"] = d.analyze(d.AS_BUILT_2023)
    save("as_built_2023", d.make_design(d.AS_BUILT_2023), results["2023"])

    ### A new wing on the 2023 tail: first with the 2023 airfoil, then with its own
    settings = d.Settings(variant="new_wing", free_airfoil=False)
    design, performance = optimize(settings, start=d.AS_BUILT_2023, guess=results["2023"])
    print(f"New wing, 2023 airfoil: sink rate {performance['sink_rate']:.4f} m/s")
    settings = dataclasses.replace(settings, free_airfoil=True)
    new_wing, results["new wing"] = optimize(settings, start=design.params, guess=performance)
    save("new_wing", new_wing, results["new wing"])

    ### A clean sheet: the V-tail's size is free too
    settings_clean = dataclasses.replace(settings, variant="clean_sheet")
    clean, results["clean sheet"] = optimize(
        settings_clean, start=new_wing.params, guess=results["new wing"]
    )
    save("clean_sheet", clean, results["clean sheet"])

    gain = 1 - results["clean sheet"]["sink_rate"] / results["new wing"]["sink_rate"]
    chosen = "clean_sheet" if gain > CLEAN_SHEET_GAIN_REQUIRED else "new_wing"
    print(
        f"A clean-sheet tail sinks {gain:.1%} slower than the new wing on the 2023 tail; "
        f"chosen: {chosen}."
    )
    (DESIGNS / "chosen.txt").write_text(chosen + "\n")
    report(results)

    if trades:
        run_trades(
            d.load_params(DESIGNS / f"{chosen}.json"),
            load_performance(chosen),
            settings_clean if chosen == "clean_sheet" else settings,
        )


def run_trades(start: dict, guess: dict, settings: d.Settings) -> None:
    """Re-optimize at other spans and foam densities; writes designs/trades.json."""
    trades = {"span": {}, "foam_density": {}}
    for span in [0.8, 1.0, 1.2, 1.5, 2.0]:
        design, performance = optimize(
            dataclasses.replace(settings, span=span), start=start, guess=guess
        )
        trades["span"][span] = {k: np.array(v).tolist() for k, v in performance.items()}
        print(f"span {span} m: sink rate {performance['sink_rate']:.4f} m/s, mass {performance['mass'] * 1e3:.1f} g")
    for density in [24, 32, 48, 64]:
        design, performance = optimize(
            dataclasses.replace(settings, foam_density=density), start=start, guess=guess
        )
        trades["foam_density"][density] = {k: np.array(v).tolist() for k, v in performance.items()}
        print(f"foam {density} kg/m^3: sink rate {performance['sink_rate']:.4f} m/s, mass {performance['mass'] * 1e3:.1f} g")
    (DESIGNS / "trades.json").write_text(json.dumps(trades, indent=4) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trades", action="store_true")
    main(trades=parser.parse_args().trades)
