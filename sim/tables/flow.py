"""
The flow on the wing's and the tail's surface, for the simulator's view of the forces: `sim/assets/flow-tables.bin.gz`.

    python -W ignore sim/tables/flow.py .scratch/flow-tables.bin.gz && mv .scratch/flow-tables.bin.gz sim/assets/   # Seconds. Prints how well it agrees with the sections' cl and cd

Of the very sections that the airplane flies by (`aero.py`), from NeuralFoil's boundary layer at its 32 stations of each side: the pressure coefficient, 1 - (ue / V)^2, and the wall's
shear stress over the dynamic pressure of the flight, cf (ue / V)^2, with cf from the momentum thickness and the shape parameter by Drela's closures (XFOIL's CFL and CFT), negative where the
flow at the wall runs forward. From 15 to 20 degrees of angle of attack it goes over to a plate across the flow: even on both sides, Rayleigh's pressure in front and behind it what
is left of the section's normal force; no shear.

The file, as `aero.py`'s: a header's length, the header, the tables; i8, each value as the square root of its share of the scale, with its sign. Axes: [pressure, shear], n_crit, eta, flex or
deflection, angle of attack, Reynolds number, then the upper side's stations from the leading edge and the lower's. `sim/flight/src/airplane/flow.rs` reads it.
"""

import gzip
import json
import struct
import sys
from pathlib import Path

import aerosandbox as asb
import neuralfoil
import numpy as np

import aero
from feather import constructions
from feather import design as dsn
from feather import geometry as geo

ALPHA = np.concatenate([[-180, -150, -120, -90, -60, -45, -30, -20, -15], np.arange(-12, 17, 1.0), [18, 20, 25, 30, 45, 60, 90, 120, 150, 180]])
WING_RE = np.array([12e3, 24e3, 45e3, 90e3])
WING_ETA = np.array([0.0, 0.5, 1.0])
FLEX = np.array([-5.0, 0.0])
TAIL_RE = np.array([5e3, 12e3, 30e3])
DEFLECTION = np.arange(-30, 30.1, 7.5)
SCALE = (6.0, 0.09)  # The most that the pressure and the shear can be
N = len(neuralfoil.bl_x_points)


def friction(re_theta, H, laminar):
    """Cf of the edge's own dynamic pressure (Drela, XFOIL 6.99, `CFL` and `CFT`; the second is Swafford's)."""
    a = np.where(H < 5.5, 0.0727 * (5.5 - np.minimum(H, 5.5)) ** 3 / (H + 1) - 0.07, 0.015 * (1 - 1 / (np.maximum(H, 5.5) - 4.5)) ** 2 - 0.07) / re_theta
    log = np.maximum(np.log(re_theta), 3.0) / np.log(10)
    b = 0.3 * np.exp(-1.33 * H) * log ** (-1.74 - 0.31 * H) + 1.1e-4 * (np.tanh(4 - H / 0.875) - 1)
    return np.where(laminar, a, np.maximum(a, b))


def surface(airfoil, reynolds, **kwargs):
    """[pressure, shear] by angle, Reynolds number and station, and the section's cl and cd."""
    a, r = (v.ravel() for v in np.meshgrid(ALPHA, reynolds, indexing="ij"))
    got = airfoil.get_aero_from_neuralfoil(alpha_deg=a, Re=r, model_size=aero.MODEL, **kwargs)
    of = lambda name: np.broadcast_to(np.asarray(got[name], dtype=float), a.shape)  # noqa: E731
    x, sides = neuralfoil.bl_x_points, []
    for side, turn in (("upper", "Top_Xtr"), ("lower", "Bot_Xtr")):
        ue, theta, H = (np.stack([of(f"{side}_bl_{q}_{k}") for k in range(N)], axis=1) for q in ("ue/vinf", "theta", "H"))
        cf = friction(np.maximum(r[:, None] * np.abs(ue) * theta, 1.0), np.maximum(H, 1.05), x < of(turn)[:, None])
        sides.append((1 - ue**2, cf * ue**2))
    cp, cf = (np.concatenate([s[k] for s in sides], axis=1) for k in (0, 1))
    cl, cd, angle = of("CL"), of("CD"), np.radians(a)
    normal = cl * np.cos(angle) + cd * np.sin(angle)
    ahead = 2 * np.pi * np.abs(np.sin(angle)) / (4 + np.pi * np.abs(np.sin(angle)))  # Mean pressure on a plate's front (Rayleigh, 1876)
    below = np.where(a > 0, ahead, ahead + normal)  # (a < 0: behind it is the lower side, and the normal force is negative)
    plate = np.concatenate([np.repeat((below - normal)[:, None], N, 1), np.repeat(below[:, None], N, 1)], axis=1)
    share = np.clip((np.abs(a) - 15) / 5, 0, 1)[:, None]
    return np.stack([(1 - share) * cp + share * plate, (1 - share) * cf]).reshape(2, len(ALPHA), len(reynolds), 2 * N), cl, cd


def agreement(what, out, cl, cd, reynolds):
    """Prints the pressure over the chord against cl, and the friction's share of cd, over the angles flown at."""
    upper, lower = out[..., :N].mean(axis=-1), out[..., N:].mean(axis=-1)
    cl, cd = cl.reshape(upper[0].shape), cd.reshape(upper[0].shape)
    angle = np.radians(ALPHA)[:, None]
    lift = (lower[0] - upper[0]) / np.cos(angle) - cd * np.tan(angle)
    print(f"\n{what}\n\n| Angle of attack [deg] | " + " | ".join(f"cl at Re {r / 1e3:.0f}k: by pressure, section; friction over cd" for r in reynolds) + " |\n|---" + "|---" * len(reynolds) + "|")
    for a in (-4, -2, 0, 2, 4, 6, 8, 10):
        i = list(ALPHA).index(a)
        print(f"| {a} | " + " | ".join(f"{lift[i, k]:.2f}, {cl[i, k]:.2f}; {(upper[1] + lower[1])[i, k] / cd[i, k]:.0%}" for k in range(len(reynolds))) + " |")
    near = (ALPHA >= -2) & (ALPHA <= 8)
    off = (lift - cl)[near]
    print(f"\nFrom -2 to 8 degrees: cl off by {np.sqrt((off**2).mean()):.3f} rms, {np.abs(off).max():.3f} at most")


def main(out=aero.ROOT / "sim" / "assets" / "flow-tables.bin.gz"):
    params = dsn.load_params(aero.DESIGN)
    settings, variables, x_spar = constructions.settings_of(params), constructions.variables_of(params), params["spar_x_over_c"]
    wing = np.zeros((2, len(aero.N_CRIT), len(WING_ETA), len(FLEX), len(ALPHA), len(WING_RE), 2 * N))
    for j, eta in enumerate(WING_ETA):
        section = dsn._with_transition(params, constructions.air_section(geo.wing_airfoil_at(params, float(eta)), float(geo.wing_chords(params, eta)[0]), settings, variables, x_spar))
        for i, n_crit in enumerate(aero.N_CRIT):
            for k, flex in enumerate(FLEX):
                wing[:, i, j, k], *of = surface(section, WING_RE, n_crit=n_crit, control_surfaces=[asb.ControlSurface(name="aft", hinge_point=x_spar, deflection_deg=flex)])
                if i == 0 and k == 1:
                    agreement(f"Wing, {eta:.0%} of the half span", wing[:, i, j, k], *of, WING_RE)
    tail = np.zeros((2, 1, 1, len(DEFLECTION), len(ALPHA), len(TAIL_RE), 2 * N))
    for k, deflection in enumerate(DEFLECTION):
        flap = asb.ControlSurface(name="ruddervator", hinge_point=params["vtail_hinge_fraction"], deflection_deg=deflection)
        tail[:, 0, 0, k], *of = surface(geo.vtail_airfoil.to_kulfan_airfoil(), TAIL_RE, control_surfaces=[flap])
        if deflection in (0, 7.5):
            agreement(f"Tail, ruddervator {deflection:.1f} degrees down", tail[:, 0, 0, k], *of, TAIL_RE)
    blob = b""
    for table in (wing, tail):
        share = np.stack([np.clip(table[k] / SCALE[k], -1, 1) for k in (0, 1)])
        blob += np.round(127 * np.sign(share) * np.sqrt(np.abs(share))).astype("i1").tobytes()
    header = dict(alpha=np.radians(ALPHA), n_crit=aero.N_CRIT, scale=SCALE, wing_eta=WING_ETA, flex=np.radians(FLEX), wing_reynolds=WING_RE, deflection=np.radians(DEFLECTION), tail_reynolds=TAIL_RE)
    head = json.dumps({**aero.numbers(header), "stations": N}, separators=(",", ":")).encode()
    data = gzip.compress(struct.pack("<I", len(head)) + head + blob, 9, mtime=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_bytes(data)
    part.replace(out)
    print(f"\n{out}: {len(data) / 1e3:.0f} kB, {len(blob) / 1e3:.0f} unzipped; pressure from {wing[0].min():.1f} to {wing[0].max():.1f}, shear from {wing[1].min():.4f} to {wing[1].max():.4f}")


if __name__ == "__main__":
    main(*[Path(a) for a in sys.argv[1:]])
