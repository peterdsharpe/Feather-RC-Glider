"""
The simulator's flights against the design's own model, as tables for `sim/flight/VALIDATION.md` and a picture:

    python -W ignore sim/tables/reference.py .scratch/reference.json                                 # the design's: its head says what it needs
    FLIGHTS=$PWD/.scratch/flights.json cargo test -p flight flights -- --ignored                    # the simulator's, from sim/
    python sim/tables/check.py .scratch/flights.json .scratch/reference.json build/feather/analysis .scratch/check.jpg

The third is the package's folder with the glide's and the turns' tables.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

RATE = 240.0  # Of the disturbed flights' samples [Hz]


def table(path):
    with open(path) as f:
        return [{k: float(v) if v.replace(".", "").replace("-", "").replace("e", "").isdigit() else v for k, v in row.items()} for row in csv.DictReader(f)]


def poles(runs, columns, order, start, end, step, rows=4):
    """The slow poles [1/s] that explain how `runs` go on from each few samples to the next (dynamic mode decomposition with delays), in one window of time."""
    before, after = [], []
    for run in runs:
        x = np.array(run)[int(start * RATE):int(end * RATE):step][:, columns]
        h = np.stack([x[i:len(x) - rows + i] for i in range(rows)], 1).reshape(len(x) - rows, -1)
        before.append(h[:-1])
        after.append(h[1:])
    before, after = np.concatenate(before), np.concatenate(after)
    scale = np.sqrt((before**2).mean(0))
    basis = np.linalg.svd(before / scale, full_matrices=False)[2][:order].T
    a = np.linalg.lstsq(before / scale @ basis, after / scale @ basis, rcond=None)[0]
    return np.log(np.linalg.eigvals(a).astype(complex)) * RATE / step


def modes(runs):
    """What a pilot would name of six disturbed flights (three in pitch, three sideways)."""
    phugoid = max(poles(runs[:3], [0, 3], 2, 1.5, 9, 12, rows=5), key=lambda z: z.imag)
    sideways = poles(runs[3:], [4, 6, 7], 3, 0.5, 3, 6)
    dutch, spiral = max(sideways, key=lambda z: z.imag), min(sideways, key=lambda z: abs(z))
    fall = lambda run, column: float(np.argmax(np.array(run)[:, column] < np.exp(-1) * run[0][column]) / RATE)  # noqa: E731
    return dict(phugoid=phugoid, dutch=dutch, spiral=spiral.real, plunge=fall(runs[1], 1), roll=fall(runs[4], 5))


def main(flights, reference, package, picture):
    f, r = json.loads(Path(flights).read_text()), json.loads(Path(reference).read_text())
    package = Path(package)
    polar, smooth, turns = (table(package / f"{name}.csv") for name in ("glide_ordinary_air", "glide_very_smooth_air", "turn"))
    speed = np.array([p["speed"] for p in f["polar"]])

    def at(key, v):
        return float(np.interp(v, speed, [p[key] for p in f["polar"]]))

    print("| Speed [m/s] | Sink: design | simulator | | Elevator [deg]: design | simulator |\n|---|---|---|---|---|---|")
    for g in polar[::2]:
        v = g["speed_m_s"]
        if v < 5.3:
            print(f"| {v:.2f} | {g['sink_rate_m_s']:.3f} | {at('sink', v):.3f} | {100 * (at('sink', v) / g['sink_rate_m_s'] - 1):+.1f}% | {g['elevator_deg']:.1f} | {at('elevator', v):.1f} |")
    print("\n| In very smooth air (n_crit 11), speed [m/s] | Sink: design | simulator | | More than in ordinary air: design | simulator |\n|---|---|---|---|---|---|")
    of = lambda rows, v: float(np.interp(v, [p["speed"] for p in rows], [p["sink"] for p in rows]))  # noqa: E731
    for g in smooth:
        v = g["speed_m_s"]
        if f["smooth"][0]["speed"] < v < 4.5:
            ordinary = np.interp(v, [p["speed_m_s"] for p in polar], [p["sink_rate_m_s"] for p in polar])
            mine = of(f["smooth"], v)
            print(f"| {v:.2f} | {g['sink_rate_m_s']:.3f} | {mine:.3f} | {100 * (mine / g['sink_rate_m_s'] - 1):+.1f}% | {100 * (g['sink_rate_m_s'] / ordinary - 1):+.1f}% | {100 * (mine / at('sink', v) - 1):+.1f}% |")
    print("\n| Bank [deg] | Speed [m/s]: design | simulator | Sink: design | simulator | | Elevator, rudder, sideslip [deg]: design | simulator |\n|---|---|---|---|---|---|---|---|")
    for t, m in zip(turns, f["turns"]):
        # At the design's speed, or else at the nearest where one is found; the least sink of those
        found = m["at"] or min((q for q in m["near"] if q), key=lambda q: abs(q[0]["speed"] - t["speed_m_s"]), default=None)
        if not found:
            print(f"| {t['bank_deg']:.0f} | {t['speed_m_s']:.2f} | no steady turn found |")
            continue
        near, sink = found[0], found[0]["sink"]
        print(f"| {t['bank_deg']:.0f} | {t['speed_m_s']:.2f} | {near['speed']:.2f} | {t['sink_rate_m_s']:.3f} | {sink:.3f} | {100 * (sink / t['sink_rate_m_s'] - 1):+.1f}% | {t['elevator_deg']:.1f}, {t['rudder_deg']:.1f}, "
              f"{t['sideslip_deg']:.1f} | {near['elevator']:.1f}, {near['rudder']:.1f}, {near['beta']:.1f} |")
    print("\n| Throttle | Speed [m/s] | Climb [m/s]: design | simulator | without the stream | Shaft [rev/min] | | Thrust [N] | |\n|---|---|---|---|---|---|---|---|---|")
    c = r["climb"]
    for m in f["climbs"]:
        v, climb, _, rpm, thrust, _ = m["of"]
        k = c["throttle"].index(m["throttle"])
        of = lambda key: np.interp(v, c["speed"], np.array(c[key][k], dtype=float))  # noqa: E731
        bare = m["without_stream"][1]
        print(f"| {m['throttle']:.0%} | {v:.2f} | {of('climb'):.2f} | {climb:.2f} ({100 * (climb / of('climb') - 1):+.0f}%) | {bare:.2f} ({100 * (bare / of('climb') - 1):+.0f}%) | {of('rpm'):.0f} | {rpm:.0f} | {of('thrust'):.3f} | {thrust:.3f} |")
    pair = lambda z: f"{z.real:.2f} ± {abs(z.imag):.2f}i"  # noqa: E731
    print("\n| Speed [m/s] | | Phugoid [1/s] | Dutch roll [1/s] | Spiral [1/s] | A plunge falls to 1/e in | A roll in |\n|---|---|---|---|---|---|---|")
    last = None
    for m in sorted(f["modes"], key=lambda m: m["speed"]):
        if m["speed"] != last:
            last = m["speed"]
            glide = min(r["glides"], key=lambda g: abs(g["speed"] - last))
            own, plunge = glide["modes"], glide["speed"] * glide["CL"] / (9.81 * glide["derivatives"]["CLa"])  # 2 m / (rho V S CLa)
            print(f"| {last:.2f} | design (`asb.get_modes`) | {pair(complex(*own['phugoid']))} | {pair(complex(*own['dutch_roll']))} | {own['spiral'][0]:.2f} | {1000 * plunge:.0f} ms | {-1000 / own['roll_subsidence'][0]:.0f} ms |")
        d = modes(m["runs"])
        print(f"| | simulator{', ' * bool(m['what'])}{m['what']} | {pair(d['phugoid'])} | {pair(d['dutch'])} | {d['spiral']:.2f} | {1000 * d['plunge']:.0f} ms | {1000 * d['roll']:.0f} ms |")
    speeds = [t["speed"] for t in f["stability"][0]["trims"]]
    print("\n| Elevator [deg] at [m/s] | " + " | ".join(f"{v:.1f}" for v in speeds) + " | Let go at 4.5, after a minute at |\n|---" + "|---" * (len(speeds) + 1) + "|")
    print("| design | " + " | ".join(f"{np.interp(v, [g['speed_m_s'] for g in polar], [g['elevator_deg'] for g in polar]):.2f}" for v in speeds) + " | |")
    for m in f["stability"]:
        print(f"| simulator, {m['what']} | " + " | ".join(f"{t['elevator']:.2f}" for t in m["trims"]) + f" | {m['let_go'][-1]:.2f} m/s |")
    # Along the trims, the moment that the elevator makes up from one glide to the next is the margin's, over the change of lift: secants, with all that gives
    print("\n| Margin along the trims [% of the mean chord] from | " + " | ".join(f"{a:.1f} to {b:.1f}" for a, b in zip(speeds, speeds[1:])) + " |\n|---" + "|---" * (len(speeds) - 1) + "|")
    for m in f["stability"]:
        margins = [100 * np.radians(b["elevator"] - a["elevator"]) * (a["Cm_elevator"] + b["Cm_elevator"]) / 2 / (b["CL"] - a["CL"]) for a, b in zip(m["trims"], m["trims"][1:])]
        print(f"| simulator, {m['what']} | " + " | ".join(f"{v:.1f}" for v in margins) + " |")
    print("\n| Speed [m/s] | Wing's twist at the tip | aft section's bend at the root [deg] | Lift's middle: outward | behind the root's leading edge [mm] |\n|---|---|---|---|---|")
    for g in f["glides"]:
        print(f"| {g['trim']['speed']:.2f} | {g['twist_tip']:.1f} | {g['aft_root']:.1f} | {g['lift_out']:.0f} | {g['lift_behind']:.1f} |")
    names = ("CLa", "Cma", "Cmq", "CYb", "Clb", "Cnb", "Clp", "Cnp", "Clr", "Cnr")
    print("\n| | " + " | ".join(names) + " |\n|---" * 1 + "|---" * len(names) + "|")
    for d in f["derivatives"]:
        other = min(r["glides"], key=lambda g: abs(g["speed"] - d["speed"]))["derivatives"]
        print(f"| {d['speed']} m/s, design | " + " | ".join(f"{other[n]:.2f}" for n in names) + " |")
        print("| simulator | " + " | ".join(f"{v:.2f}" for v in d["of"]) + " |")
    print(f"\nMost lift coefficient at a Reynolds number of 24,000: {f['most_lift']:.3f}")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = [g["speed_m_s"] for g in polar]
    for ax, key, column, label in ((axes[0], "sink", "sink_rate_m_s", "Sink rate [m/s]"), (axes[1], "elevator", "elevator_deg", "Elevator [deg, trailing edge down]")):
        ax.plot(x, [g[column] for g in polar], "k.", label="design")
        ax.plot(speed, [p[key] for p in f["polar"]], "C0", label="simulator")
        ax.set(xlabel="Airspeed [m/s]", ylabel=label, xlim=(2, 5.3))
        ax.legend()
    axes[0].set_ylim(0, 1.2)
    axes[2].plot([t["bank_deg"] for t in turns], [t["sink_rate_m_s"] for t in turns], "k.", label="design")
    axes[2].plot([m["bank"] for m in f["turns"] if m["polar"]], [min(p["sink"] for p in m["polar"]) for m in f["turns"] if m["polar"]], "C0.-", label="simulator, at its best speed")
    axes[2].set(xlabel="Bank [deg]", ylabel="Sink rate [m/s]", xlim=(0, 42), ylim=(0, 0.5))
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(picture, dpi=90)


if __name__ == "__main__":
    main(*sys.argv[1:])
