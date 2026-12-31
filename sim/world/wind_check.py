"""Pictures of the air against what is measured: `flight/air-*.svg`, for `flight/AIR.md`.

    python sim/world/wind_check.py      # From the project's folder; needs Rust, NumPy, SciPy, Matplotlib. Two minutes

`flight/examples/air.rs` samples the air itself, with the valley's wind and ground if their files are in `assets/`."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIM = Path(__file__).resolve().parents[1]
WORK = SIM.parent / ".scratch" / "check"
BLUE, ORANGE, GREEN, GRAY = "#1f6fb2", "#d9660f", "#2f8f4e", "0.6"


def sampled():
    WORK.mkdir(parents=True, exist_ok=True)
    for packed in [*(SIM / "assets").glob("air-*.bin.gz"), *(SIM / "assets").glob("world-heights-*.bin.gz")]:
        (WORK / packed.stem).write_bytes(gzip.decompress(packed.read_bytes()))
    (WORK / "world.json").write_bytes((SIM / "assets" / "world.json").read_bytes())
    subprocess.run(["nice", "-n", "19", "cargo", "run", "-q", "--release", "-j", "2", "-p", "flight", "--example", "air", "--", str(WORK / "air.json"), str(WORK)], cwd=SIM, check=True)
    return json.loads((WORK / "air.json").read_text())


def plain(ax, title, x, y):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)


def gusts(a):
    """Spectra along the wind against Kaimal's, and the profiles."""
    from scipy.signal import welch

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    kaimal = [lambda f: 102 * f / (1 + 33 * f) ** (5 / 3), lambda f: 17 * f / (1 + 9.5 * f) ** (5 / 3), lambda f: 2.1 * f / (1 + 5.3 * f ** (5 / 3))]
    for c, (ax, name) in enumerate(zip(axes, ["along the wind", "across", "up"])):
        f = np.geomspace(3e-3, 30, 200)
        ax.loglog(f, kaimal[c](f), color="k", lw=1)
        for z, color in ((2.0, ORANGE), (10.0, BLUE), (40.0, GREEN)):
            lines = np.array(a[f"line {z}"])[:, :, c]
            k, S = welch(lines, fs=4.0, nperseg=2048, axis=1)  # Cycles a metre
            S = S.mean(0)
            edges = np.geomspace(k[1], k[-1], 26)
            bins = [(k >= lo) & (k < hi) for lo, hi in zip(edges, edges[1:])]
            x = np.array([[k[b].mean() * z, (k * S)[b].mean()] for b in bins if b.any()]).T
            ax.loglog(x[0], x[1] / a[f"friction {z}"] ** 2, color=color, lw=1.6, label=f"{z:g} m up")
        plain(ax, f"Gusts {name}", "height / wavelength", "k S(k) / u*²" if c == 0 else "")
        ax.set_ylim(1e-3, 3)
    axes[0].text(0.05, 0.05, "black: Kaimal et al. 1972", transform=axes[0].transAxes, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(SIM / "flight" / "air-gusts.svg")


def day(a):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    hour, heat, depth, w_star, *_ = np.array(a["day"]).T
    axes[0].plot(hour, heat, color=ORANGE)
    axes[0].axhspan(100, 250, xmin=0.42, xmax=0.6, color="0.9")
    plain(axes[0], "Heat into the air", "hour (solar)", "W/m²")
    axes[1].plot(hour, w_star, color=BLUE)
    axes[1].axhspan(1, 2, xmin=0.42, xmax=0.6, color="0.9")
    plain(axes[1], "Convective velocity w*", "hour (solar)", "m/s")
    axes[2].plot(hour, depth, color=GREEN)
    plain(axes[2], "Mixed layer", "hour (solar)", "m deep")
    for name, color in (("dawn", BLUE), ("overcast", GRAY), ("noon", ORANGE)):
        h, wind, rms = np.array(a[f"profile {name}"]).T
        axes[3].semilogy(wind, h, color=color, label=name)
        axes[3].semilogy(rms, h, color=color, ls="--")
    plain(axes[3], "Wind, and rms of gusts (dashed)", "m/s", "m over the meadow")
    axes[3].legend(frameon=False, fontsize=9)
    fig.savefig(SIM / "flight" / "air-day.svg")


def thermals(a):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained", width_ratios=[1, 1.5, 1.1])
    span = [-800, 800, -800, 800]
    axes[0].imshow(np.reshape(a["plan"], (161, 161)), origin="lower", extent=span, cmap="RdBu_r", vmin=-2, vmax=2)
    plain(axes[0], "What rises 50 m up, at half past twelve", "m east", "m north")
    picture = axes[1].imshow(np.reshape(a["section"], (81, 161)), origin="lower", extent=[-800, 800, 0, 400], cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    plain(axes[1], "A section, with gusts", "m east", "m up")
    fig.colorbar(picture, ax=axes[1], label="m/s")
    r, w = np.array(a["rings"]).T
    w_star, depth = a["rings day"]
    sys.path.insert(0, str(SIM.parent))
    from feather.analysis.performance import allen_thermal, allen_updraft

    axes[2].plot(r, allen_updraft(r, allen_thermal(z=40.0, zi=depth, w_star=w_star)), color="k", lw=1, label="Allen 2006")
    axes[2].plot(r, w, color=ORANGE, label="mean of these")
    axes[2].axhline(0, color="0.8", lw=0.8, zorder=0)
    plain(axes[2], "Over the distance from the core, 40 m up", "m", "m/s")
    axes[2].legend(frameon=False)
    fig.savefig(SIM / "flight" / "air-thermals.svg")


def soaring(a):
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for i, hour in enumerate(h for h in a if h.startswith("soar")):
        time, best = np.array(a[hour]).T
        ax.plot(np.sort(time) / 60, np.linspace(0, 1, len(time)), color=plt.cm.viridis(i / 6), label=f"{hour[5:]} h, {np.mean(best > 100):.0%} above 100 m")
        print(hour, f"median {np.median(time) / 60:.1f} min, over 10 min {np.mean(time > 600):.0%}, above 100 m {np.mean(best > 100):.0%}, highest {best.max():.0f} m")
    plain(ax, "How long from 60 m, without motor (30 min at most)", "minutes", "share of 40 flights that are down")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(SIM / "flight" / "air-soaring.svg")


if __name__ == "__main__":
    a = sampled()
    for picture in (gusts, day, thermals, soaring):
        picture(a)
