#!/usr/bin/env -S uv run --quiet --script
# /// script
# dependencies = ["numpy"]
# ///
"""
Does a design fly hands off? The simulator's airplane made of it flies glides, a climb and a turn with the sticks held where they are trimmed, a minute each, in calm
air and in the gusts of 2 and 4 m/s of wind; and this judges the flights by a pilot's bounds, below. It also finds how much elevator to mix in with the throttle (`mix_of`).

    sim/tables/hands_off.py design.json [more.json ...] [--feather CHECKOUT] [--gyro 65 [65]] [--out result.json]

Each design needs its `.performance.json` beside it. Its tables are made by `aero.py` (some minutes and 2 GB a design; kept, so that they are made once)
with the `feather/` of the checkout that the design's file lies in, or of `--feather`: here, with the checkout's `.venv`, or by the command in FEATHER_CLUSTER, which is given a
shell command to run in a copy of this checkout elsewhere, and brings back what that wrote to `.scratch/`. The flights are flown here (a minute a design on 24 cores), by
`sim/flight/examples/hands_off.rs`. With `--gyro`, the stabilizer of the receiver's board works too, at this sensitivity in pitch and yaw, 0 to 125
(`sim/flight/src/gyro.rs`, which says what of it is known). It works from any folder; what it makes on the way is in `.scratch/hands-off/` of the checkout that this file is in.
"""

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check import poles  # noqa: E402

### What a pilot asks of an airplane that he does not hold. The bounds are judged by the reasons beside them, not fitted to any design.
LONGEST_STALL = 1.0  # [s] A gust's stall is over sooner; after that the nose has fallen and the height is lost
STALLS = 1  # In a minute: one may be a gust's; a second is the first one's, as it stalls, dives, zooms and stalls again
MOST_BANK = 60.0  # [deg] Twice the weight on the wing: steeper than anyone flies it, and the start of a spiral dive
MOST_SINK = 1.5  # Times that of the trimmed flight, over the minute: a third of the time in the air is lost
SLOWEST_CLIMB = 0.5  # Of the trimmed climb, likewise
BACK = dict(speed=0.15, bank=3.0, pitch=2.0)  # [m/s, deg] From where it flies undisturbed, a minute after a small push: what the eye sees no difference in, 40 m off
MOTOR_PITCH = 45.0  # [deg] As the motor goes on or off: he would take the stick
TRIM_CHANGE = 5.0  # [deg] Of the elevator between two of the flights: a quarter of the stick's 20, what a transmitter's trim has, so that no stick need be held
DOUBLES = 20.0  # [s] No slow motion grows faster: what MIL-F-8785C allows a spiral at its best level

CARGO = Path.home() / ".rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratch" / "hands-off"
SWITCHES = {"motor on": "glide/motor 1", "motor off": "climb/motor 0", "motor on, to 60%": "glide/motor 0.6", "motor off, from 60%": "climb60/motor 0"}
STATES = dict(glide="glide, least sink", fast="glide, 3.0 m/s", climb="climb, full power", climb60="climb, 60%", turn="turn, 25 deg")
WINDS = ("2", "4")


def performance_of(design):
    return design.with_suffix(".performance.json")


def tables(designs, feather):
    """The unzipped tables of each design; those that are not there yet are made."""
    made, missing = [], {}
    for old in WORK.glob("job-*"):  # Of runs that were stopped, or brought back by another's copy of the folder
        if not Path(f"/proc/{old.name[4:]}").exists():
            shutil.rmtree(old, ignore_errors=True)
    aero = Path(__file__).with_name("aero.py")
    for design in designs:
        source = Path(feather or subprocess.run(["git", "-C", design.parent, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()) / "feather"
        code = sorted(p for p in source.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        key = hashlib.sha256(b"".join(p.read_bytes() for p in [aero, design, performance_of(design), *code])).hexdigest()[:16]
        made.append(WORK / "tables" / f"{key}.bin")
        if not made[-1].exists():
            missing[key] = (design, source)
    if missing:
        folder = WORK / f"job-{os.getpid()}"
        inside = folder.relative_to(ROOT)
        lines = []
        for key, (design, source) in missing.items():
            shutil.copytree(source, folder / key / "feather", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(design, folder / key / design.name)
            shutil.copy(performance_of(design), folder / key / performance_of(design).name)
            lines.append(f"PYTHONPATH={inside}/{key} python -W ignore sim/tables/aero.py {inside}/{key}.bin.gz {inside}/{key}/{design.name} > {inside}/{key}.log 2>&1")
        (folder / "jobs").write_text("\n".join(lines) + "\n")
        elsewhere = shlex.split(os.environ.get("FEATHER_CLUSTER", ""))
        print(f"The tables of {len(missing)}, some minutes", file=sys.stderr)
        done = subprocess.run([*(elsewhere or ["nice", "-n", "19", "bash", "-c"]), f"xargs -P {8 if elsewhere else 2} -d '\\n' -n 1 bash -c < {inside}/jobs"], cwd=ROOT,
                              env=os.environ | {"PATH": f"{ROOT}/.venv/bin:{os.environ['PATH']}"})
        (WORK / "tables").mkdir(exist_ok=True)
        for key, (design, _) in missing.items():
            packed, log = folder / f"{key}.bin.gz", folder / f"{key}.log"
            if not packed.exists():
                sys.exit(f"No tables for {design} (the job ended with {done.returncode}):\n{log.read_text()[-3000:] if log.exists() else 'no log'}")
            whole = WORK / "tables" / f"{key}.bin"
            part = whole.with_suffix(f".{os.getpid()}")
            part.write_bytes(subprocess.run(["gunzip", "-c", packed], capture_output=True, check=True).stdout)
            part.replace(whole)
        shutil.rmtree(folder)
    return made


def slow(runs, columns, order, step, least=4):
    """The motion that dies out the slowest, or grows the fastest: the time in which it halves (or, negative, doubles) and its period [s]; None for want of flight."""
    end = len(runs[0]) / 240
    if end < least:
        return None
    z = max(poles(runs, columns, order, 0.5 if end < 4 else 1.0, end, step), key=lambda z: z.real)
    return dict(halves=-math.log(2) / z.real, period=2 * math.pi / abs(z.imag) if abs(z.imag) > 0.02 else None)


def modes(runs, turning):
    """In a turn all goes together; with the wings level, or nearly, pitch and what goes sideways are apart, as the disturbances were (two in speed, two in bank). Where the flight leaves its trim within 4 s, what goes sideways cannot be told."""
    if turning:
        return dict(all=slow(runs, [0, 3, 4, 6, 7], 5, 12))
    return dict(pitch=slow(runs[:2], [0, 3], 2, 12, least=2), sideways=slow(runs[2:], [4, 6, 7], 3, 6))


def leaves(flight, trim):
    """Why a flight is not one that stays, in a word; or None."""
    stalls = flight["stalls"]
    if flight["most_bank"] > MOST_BANK:
        return "goes over by its nose" if flight["most_pitch"] > MOST_BANK else "banks past 60 deg"
    if flight["down"]:
        return "comes down within the minute"
    if stalls and max(stalls) > LONGEST_STALL + 0.01:
        return "stays stalled"
    if len(stalls) > STALLS:
        return "stalls again and again"
    if flight["sink"] > (MOST_SINK if trim["sink"] > 0 else SLOWEST_CLIMB) * trim["sink"]:
        return "loses its height"
    return None


def mix_of(raw):
    """The elevator to mix in with the throttle [deg at 60%, trailing edges down]: the most with which it climbs on, the stick let go, as the throttle is opened at
    once in the glide at 3 m/s, though the glide's trim is three and a half degrees off: two for a
    pilot who cannot see his speed, and one and a half as two models differ by more in the trim itself. Too
    little only lifts the nose; too much is a dive, where the glide's trim and the mix are more than any speed asks for at 60% throttle (`most`). What it does with that mix, the cell full, as it is the worst for the nose: the nose, speeds and `climb_full`; the `climb` with the cell at its mean voltage, as the climbs of `STATES` have it; its circle, `turn` [deg/s], and its speeds where the pilot keeps it `straight` by the
    rudder alone; then the least that is too much with the trim right, and how high the nose goes with none. None: nothing holds it."""
    trims, flights = raw["trims"], raw["flights"]
    glide, climb = trims["fast"], trims["climb60"]
    if not glide or not climb:
        return None
    flown = {}
    for name, f in flights.items():
        kind, *of = name.split("/", 2)
        if kind == "mix":
            f["fails"] = leaves(f, climb)
            flown.setdefault(float(of[0]), {})[of[1]] = f
    most = max(e for _, e in raw["powered"])
    climbs = lambda f: not f["fails"] or "stall" in f["fails"]  # noqa: E731  (A stall on the way, as the nose goes too high, costs some of the climb)
    good = [m for m, f in flown.items() if all(climbs(f[off]) for off in ("-3.5", "0", "3.5"))]
    if not good:
        return None
    best = max(good)
    f, bad = flown[best]["0"], [m for m, f in flown.items() if m > best and f["0"]["fails"]]
    windy = [f["fails"] for k, f in flown[best].items() if k.startswith("wind")]
    stall = sum(bool(w) and "stall" in w for w in windy)  # It climbs on after them
    return dict(elevator=best, throttle=0.6, from_speed=round(glide["speed"], 2), trim_off=3.5, peak=round(glide["pitch"] + f["worst"][2], 1), nose=round(glide["pitch"] + f["end"][2], 1),
                slowest=round(f["speeds"][0], 2), fastest=round(f["speeds"][1], 2), climb=round(-flown[best]["half empty"]["sink"], 2), climb_full=round(-f["sink"], 2), speed=round(glide["speed"] + f["end"][0], 2), turn=round(abs(f["worst"][3]) / f["seconds"], 1), straight=[round(v, 2) for v in flown[best]["straight"]["speeds"]],
                wind_2=[sum(not w for w in windy) + stall, len(windy)], wind_2_stall=stall, too_much=min(bad) if bad else None, most=round(most, 1), without=round(glide["pitch"] + flown[0.0]["0"]["worst"][2], 1))


def first_power(raw):
    """The first power, from the hand, the worst over glide trims for 2.7 to 3.5 m/s and the nose level or 5 deg up; None if it ever comes down."""
    flown = raw["first"]
    if any(f["down"] for f in flown):
        return None
    worst = lambda key, of: of(f[key] for f in flown)  # noqa: E731
    return dict(throttle=0.45, mix=1.0, peak=round(worst("peak", max), 1), lowest=round(worst("lowest", min), 2), slowest=round(worst("slowest", min), 2), fastest=round(worst("fastest", max), 2), rise_20s=round(worst("rise", min), 1))


def judged(raw):
    """All about one design: `fails` in a pilot's words, the numbers for the table, and what they are from."""
    trims, flights, fails, out = raw["trims"], raw["flights"], [], {}
    level = trims["glide"]
    for state, name in STATES.items():
        trim = trims[state]
        if trim is None:
            fails.append(f"{name}: no trim")
            continue
        got = out[state] = dict(trim=trim, modes=modes(flights[f"{state}/modes"], state == "turn"))
        calm = {k.split("/")[2]: v for k, v in flights.items() if k.startswith(f"{state}/calm/")}
        usual = calm["undisturbed"]["end"]
        for what, f in calm.items():
            why = leaves(f, trim)
            off = [abs(a - b) + s for a, b, s in zip(f["end"], usual, f["swing"])]
            if not why and what != "very smooth" and any(o > b for o, b in zip(off, BACK.values())):
                why = "does not come back"
            f["fails"] = why
        got["calm"] = calm
        bad = {w: f["fails"] for w, f in calm.items() if f["fails"]}
        if bad:
            fails.append(f"{name}, calm: {' and '.join(sorted(set(bad.values())))} ({', '.join(bad)})" if len(bad) < len(calm) else f"{name}, calm: {' and '.join(sorted(set(bad.values())))}")
        for motion in got["modes"].values():
            if motion and -DOUBLES < motion["halves"] < 0:
                fails.append(f"{name}: a motion doubles in {-motion['halves']:.1f} s")
        for wind in WINDS:
            rows = [f for name, f in flights.items() if name.startswith(f"{state}/wind {wind}/")]
            for f in rows:
                f["fails"] = leaves(f, trim)
            bad = [f["fails"] for f in rows if f["fails"]]
            rms = np.sqrt(np.mean([np.square(f["rms"]) for f in rows], 0))
            worst = np.max(np.abs([f["worst"] for f in rows]), 0)
            got[f"wind {wind}"] = dict(stay=len(rows) - len(bad), rms=list(rms), worst=list(worst), sink=float(np.mean([f["sink"] for f in rows])), flights=rows,
                                       stalls=float(np.mean([len(f["stalls"]) for f in rows])), stalled=max([0.0, *(s for f in rows for s in f["stalls"])]))
            if bad:
                fails.append(f"{name}, {wind} m/s: {len(bad)} of {len(rows)}: {max(set(bad), key=bad.count)}")
        change = trim["elevator"] - level["elevator"] if level else 0
        if abs(change) > TRIM_CHANGE:
            fails.append(f"{name}: elevator {change:+.1f} deg from the glide")
    for what, flight in SWITCHES.items():
        f = flights.get(flight)
        if f:
            f["fails"] = "banks past 60 deg" if f["most_bank"] > MOST_BANK and f["most_pitch"] < MOTOR_PITCH else f"pitches to {f['most_pitch']:.0f} deg" if f["most_pitch"] > MOTOR_PITCH else \
                "stays stalled" if f["stalls"] and max(f["stalls"]) > LONGEST_STALL else None
            out[what] = f
            if f["fails"]:
                fails.append(f"{what}: {f['fails']}")
    for state, speed in (("slow", "2.4"), ("fast", "3.0")):
        rows = flights.get(f"{state}/rudder")
        if rows:
            out[f"rudder at {speed}"] = dict(pitch=[r[3] - rows[0][3] for r in rows[1:4]], bank=[r[7] for r in rows[1:4]])
    return dict(passes=not fails, fails=fails, mix=mix_of(raw), first=first_power(raw), **out)


def rows(r):
    """The table's lines of one design: (what, text)."""
    def time(m):
        if m is None:
            return "gone too soon"
        swing = f", swings in {m['period']:.1f}" if m["period"] else ""
        return f"{'halves' if m['halves'] > 0 else 'DOUBLES'} in {abs(m['halves']):.1f} s{swing}"

    for state, name in STATES.items():
        if state not in r:
            yield name.upper(), "no trim"
            continue
        s, t = r[state], r[state]["trim"]
        yield name.upper(), f"{t['speed']:.2f} m/s, sinks {1000 * t['sink']:.0f} mm/s"
        yield "  elevator, rudder [deg]", f"{t['elevator']:+.1f}, {t['rudder']:+.1f}"
        for k, m in s["modes"].items():
            yield {"pitch": "  slowest in pitch", "sideways": "  slowest sideways", "all": "  slowest"}[k], time(m)
        bad = {k: f["fails"] for k, f in s["calm"].items() if f["fails"]}
        yield "  calm, and from small pushes", "stays" if not bad else f"{len(bad)} of {len(s['calm'])}: {next(iter(bad.values()))}"
        yield "  calm, very smooth: speed, sink", f"{t['speed'] + s['calm']['very smooth']['end'][0]:.2f} m/s, {1000 * s['calm']['very smooth']['sink']:.0f} mm/s"
        for wind in WINDS:
            w = s[f"wind {wind}"]
            yield f"  wind {wind} m/s: stay", f"{w['stay']} of {len(w['flights'])}"
            yield "    sink, stalls a minute", f"{1000 * w['sink']:.0f} mm/s, {w['stalls']:.1f} (to {w['stalled']:.1f} s)"
            yield "    speed rms, worst [m/s]", f"{w['rms'][0]:.2f}, {w['worst'][0]:.1f}"
            yield "    bank; pitch [deg]", f"{w['rms'][1]:.0f}, {w['worst'][1]:.0f}; {w['rms'][2]:.0f}, {w['worst'][2]:.0f}"
            if state != "turn":  # A turn's heading goes round
                yield "    heading [deg]", f"{w['rms'][3]:.0f}, {w['worst'][3]:.0f}"
    for what in SWITCHES:
        if what in r:
            f = r[what]
            yield f"{what.upper()}, 10 s: pitch, bank to", f"{f['most_pitch']:.0f}, {f['most_bank']:.0f} deg"
            yield "  speeds", f"{f['speeds'][0]:.1f} to {f['speeds'][1]:.1f} m/s"
    if r.get("mix"):
        m = r["mix"]
        yield "THROTTLE MIXED TO ELEVATOR", f"{m['elevator']:.1f} deg at 60%" + (f", {m['too_much']:.1f} dives" if m["too_much"] else "")
        yield "  nose at most, and after", f"{m['peak']:.0f}, {m['nose']:.0f} deg ({m['without']:.0f} without)"
        yield "  it circles; kept straight", f"{m['turn']:.0f} deg/s; {m['straight'][0]:.1f} to {m['straight'][1]:.1f} m/s"
        yield "  speeds; 2 m/s of wind", f"{m['slowest']:.1f} to {m['fastest']:.1f} m/s; {m['wind_2'][0]} of {m['wind_2'][1]} climb on, {m['wind_2_stall']} with a stall"
    for speed in ("2.4", "3.0"):
        if f"rudder at {speed}" in r:
            yield f"RUDDER +10 deg at {speed}: pitch", ", ".join(f"{p:+.1f}" for p in r[f"rudder at {speed}"]["pitch"]) + " deg"
            yield "  bank (after 1, 2, 3 s)", ", ".join(f"{p:+.0f}" for p in r[f"rudder at {speed}"]["bank"]) + " deg"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("designs", nargs="+", type=lambda p: Path(p).resolve(), metavar="design.json")
    parser.add_argument("--feather", type=lambda p: Path(p).resolve(), help="the checkout whose feather/ made the designs; else each the one that it lies in")
    parser.add_argument("--gyro", nargs="+", type=float, default=[0.0], metavar=("PITCH", "YAW"), help="the sensitivity of the board's stabilizer, 0 to 125; one for both, or two")
    parser.add_argument("--out", type=Path, help="where all of it goes as JSON")
    args = parser.parse_args()
    if len(args.gyro) > 2 or not all(0 <= g <= 125 for g in args.gyro):
        parser.error("--gyro takes one or two numbers of 0 to 125")
    gyro = [args.gyro[0], args.gyro[-1]]
    for design in args.designs:
        if not performance_of(design).exists():
            sys.exit(f"{performance_of(design)} is not there: the speeds and the loads are from it")
    # The files' names, and before them the first folder that tells those of one name apart
    names = [d.stem for d in args.designs]
    if len(set(names)) < len(names):
        names = [next((f"{part}/{d.stem}" for k, part in enumerate(d.parts) if any(e.stem == d.stem and e.parts[k:k + 1] != (part,) for e in args.designs)), d.stem) for d in args.designs]
    if len(set(names)) < len(names):
        sys.exit("The designs cannot be told apart by their files' names and folders")
    made = tables(args.designs, args.feather)
    env = os.environ | {"PATH": f"{CARGO}:{os.environ['PATH']}"}
    subprocess.run(["nice", "-n", "19", "cargo", "build", "--quiet", "--release", "-j", "4", "-p", "flight", "--example", "hands_off"], cwd=ROOT / "sim", env=env, check=True)
    results = {}
    for name, design, path in zip(names, args.designs, made):
        performance = json.loads(performance_of(design).read_text())
        speeds = [str(performance[k]) for k in ("speed", "turn_speed", "climb_speed")]
        flown = subprocess.run(["nice", "-n", "19", ROOT / "sim/target/release/examples/hands_off", path, *speeds, *map(str, gyro)], capture_output=True, text=True)
        if flown.returncode:
            results[name] = dict(passes=False, fails=["cannot be flown: " + flown.stderr.strip().splitlines()[-1][:200]])
        else:
            results[name] = dict(judged(json.loads(flown.stdout)), gyro=gyro)
        r = results[name]
        print(f"{name}: {'PASS' if r['passes'] else 'FAILS ' + '; '.join(r['fails'])}")
        costs = [f"{key} {' and '.join(format(r[key][f'wind {w}']['sink'] / r[key]['trim']['sink'], '.2f') for w in WINDS)}" for key in STATES if key in r]
        if costs:
            print(f"  sink over the trimmed one's in {' and '.join(WINDS)} m/s of wind: {', '.join(costs)}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
    # Side by side; a name that comes more than once belongs to the state and the wind above it
    columns, order = [], {}
    for r in results.values():
        column, state, wind = {}, "", ""
        for what, text in rows(r):
            state, wind = (what, "") if what[0] != " " else (state, what if "wind" in what else wind)
            column[state, wind, what] = text
        columns.append(column)
        order |= dict.fromkeys(column)
    if len(columns) > 1 and any(len(c) < len(order) for c in columns):
        order = sorted(order, key=lambda k: max((list(c).index(k) for c in columns if k in c)))
    wide = [max(map(len, [name, *column.values()])) for name, column in zip(results, columns)]
    first = max((len(what) for *_, what in order), default=0)
    print("\n" + " " * first + "".join("  " + name.rjust(w) for name, w in zip(results, wide)))
    for key in order:
        print(key[2].ljust(first) + "".join("  " + column.get(key, "-").rjust(w) for column, w in zip(columns, wide)))


if __name__ == "__main__":
    main()
