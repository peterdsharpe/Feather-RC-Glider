"""
The simulator's flights against the design's own model, as tables for `sim/flight/VALIDATION.md` and a picture:

    /path/to/svg.sh 'python -W ignore sim/tables/reference.py .scratch/reference.json'              # the design's, on the cluster
    FLIGHTS=$PWD/.scratch/flights.json cargo test -p flight flights -- --ignored                    # the simulator's, from sim/
    python sim/tables/check.py .scratch/flights.json .scratch/reference.json build/feather-A/analysis .scratch/check.jpg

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
    phugoid = max(poles(runs[:1], [0, 3], 2, 2, 9, 6), key=lambda z: z.imag)
    sideways = poles(runs[3:], [4, 6, 7], 3, 0.5, 3, 6)
    dutch, spiral = max(sideways, key=lambda z: z.imag), min(sideways, key=lambda z: abs(z))
    fall = lambda run, column: float(np.argmax(np.array(run)[:, column] < np.exp(-1) * run[0][column]) / RATE)  # noqa: E731
    return dict(phugoid=phugoid, dutch=dutch, spiral=spiral.real, plunge=fall(runs[1], 1), roll=fall(runs[4], 5))


def main(flights, reference, package, picture):
    f, r = json.loads(Path(flights).read_text()), json.loads(Path(reference).read_text())
    package = Path(package)
    polar, turns = table(package / "glide_ordinary_air.csv"), table(package / "turn.csv")
    speed = np.array([p["speed"] for p in f["polar"]])

    def at(key, v):
        return float(np.interp(v, speed, [p[key] for p in f["polar"]]))

    print("| Speed [m/s] | Sink: design | simulator | | Elevator [deg]: design | simulator |\n|---|---|---|---|---|---|")
    for g in polar[::2]:
        v = g["speed_m_s"]
        if v < 5.3:
            print(f"| {v:.2f} | {g['sink_rate_m_s']:.3f} | {at('sink', v):.3f} | {100 * (at('sink', v) / g['sink_rate_m_s'] - 1):+.1f}% | {g['elevator_deg']:.1f} | {at('elevator', v):.1f} |")
    print("\n| Bank [deg] | Speed [m/s] | Sink: design | simulator | | Elevator, rudder, sideslip [deg]: design | simulator |\n|---|---|---|---|---|---|---|")
    for t in turns:
        found = [p for m in f["turns"] if m["bank"] == t["bank_deg"] for p in m["polar"]]
        near = min(found, key=lambda p: abs(p["speed"] - t["speed_m_s"]), default=None)
        if near and abs(near["speed"] - t["speed_m_s"]) < 0.1:
            sink = near["sink"]
            print(f"| {t['bank_deg']:.0f} | {t['speed_m_s']:.2f} | {t['sink_rate_m_s']:.3f} | {sink:.3f} | {100 * (sink / t['sink_rate_m_s'] - 1):+.1f}% | {t['elevator_deg']:.1f}, {t['rudder_deg']:.1f}, "
                  f"{t['sideslip_deg']:.1f} | {near['elevator']:.1f}, {near['rudder']:.1f}, {near['beta']:.1f} |")
    print("\n| Throttle | Speed [m/s] | Climb [m/s]: design | simulator | Shaft [rev/min] | | Thrust [N] | |\n|---|---|---|---|---|---|---|---|")
    c = r["climb"]
    for m in f["climbs"]:
        v, climb, _, rpm, thrust, _ = m["of"]
        k = c["throttle"].index(m["throttle"])
        of = lambda key: np.interp(v, c["speed"], np.array(c[key][k], dtype=float))  # noqa: E731
        print(f"| {m['throttle']:.0%} | {v:.2f} | {of('climb'):.2f} | {climb:.2f} | {of('rpm'):.0f} | {rpm:.0f} | {of('thrust'):.3f} | {thrust:.3f} |")
    glide = min(r["glides"], key=lambda g: abs(g["speed"] - 2.371))
    own, plunge = glide["modes"], glide["speed"] * glide["CL"] / (9.81 * glide["derivatives"]["CLa"])  # 2 m / (rho V S CLa)
    found = {name: modes(runs) for name, runs in {**f["modes"], **f["quick"]}.items() if not name.startswith("at")}
    pair = lambda z: f"{z.real:.2f} ± {abs(z.imag):.2f}i"  # noqa: E731
    print("\n| At 2.37 m/s | Phugoid [1/s] | Dutch roll [1/s] | Spiral [1/s] | A plunge falls to 1/e in | A roll in |\n|---|---|---|---|---|---|")
    print(f"| design (`asb.get_modes`) | {pair(complex(*own['phugoid']))} | {pair(complex(*own['dutch_roll']))} | {own['spiral'][0]:.2f} | {1000 * plunge:.0f} ms | {-1000 / own['roll_subsidence'][0]:.0f} ms |")
    for name, m in found.items():
        print(f"| simulator{'' if name == 'whole' else ', ' + name} | {pair(m['phugoid'])} | {pair(m['dutch'])} | {m['spiral']:.2f} | {1000 * m['plunge']:.0f} ms | {1000 * m['roll']:.0f} ms |")
    names = ("CLa", "Cma", "Cmq", "CYb", "Clb", "Cnb", "Clp", "Cnp", "Clr", "Cnr")
    print("\n| | " + " | ".join(names) + " |\n|---" * 1 + "|---" * len(names) + "|")
    for d in f["derivatives"]:
        other = min(r["glides"], key=lambda g: abs(g["speed"] - d["speed"]))["derivatives"]
        print(f"| {d['speed']} m/s, design | " + " | ".join(f"{other[n]:.2f}" for n in names) + " |")
        print(f"| simulator | " + " | ".join(f"{v:.2f}" for v in d["of"]) + " |")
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
