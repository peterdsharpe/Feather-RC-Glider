"""
Keep what the simulator's hands-off test found of a design beside it, as <design>.hands_off.json, for its page (make_package.py).

    uv run python hands_off_summary.py result.json designs/feather.json

`result.json` is the --out of the flight simulator's sim/tables/hands_off.py, run on that design: each of five steady flights with the
sticks held where they trim it, a minute at a time, in calm air after small pushes and in the gusts of 2 and 4 m/s of wind. `mix`, if it
has one: the elevator [deg] to mix in with the throttle, the most with which it still climbs, the stick let go, its trim `trim_off` [deg]
wrong; how high its nose goes (`peak`) and stays (`nose`); how fast it turns then (`turn` [deg/s], right positive); the least that makes it dive (`too_much`); and the most elevator
with which it has a steady climb (`most`, trim and mix together). `first`: what the first power does, opened as the airplane leaves the
hand: its `throttle`, the `peak` of the nose [deg], the `lowest` height [m] and how far it is up after 20 s (`rise_20s` [m]), at worst.
"""

import argparse
import json
from pathlib import Path

STATES = ("glide", "fast", "turn", "climb60", "climb")  # At least sink, at 3 m/s, in a 25 deg turn, climbing at 60% and at full throttle


def summary(result: dict) -> dict:
    out = {}
    for state in STATES:
        flown, trim = result[state], result[state]["trim"]
        pushed = [q for name, q in flown["calm"].items() if name != "very smooth" and "fails" in q]
        out[state] = dict(
            **{k: round(trim[k], 4) for k in ("speed", "sink", "elevator", "rudder")},
            calm=[sum(not q["fails"] for q in pushed), len(pushed)],
            **{f"wind_{w}": [flown[f"wind {w}"]["stay"], len(flown[f"wind {w}"]["flights"])] for w in (2, 4)},
            **{f"sink_{w}": round(flown[f"wind {w}"]["sink"], 4) for w in (2, 4)},
        )
    return out | {key: result[key] for key in ("mix", "first") if key in result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("result", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("--name", help="the design's name in the result, if not its file's")
    args = parser.parse_args()
    found = summary(json.loads(args.result.read_text())[args.name or args.design.stem])
    path = args.design.with_suffix(".hands_off.json")
    path.write_text(json.dumps(found, indent=1) + "\n")
    print(path)
