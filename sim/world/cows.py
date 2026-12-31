"""Brown Swiss cows, for which Urnerboden is known: one grazing, one looking up, one lying. Each faces north from the origin of its own axes, made as
the pilot is (pilot.py), and where the herds stand."""
import numpy as np

from pilot import egg, limb, melt, solid
from shapes import Mesh

HIDE, DARK, PALE, HORN = np.array((0.105, 0.080, 0.058)), np.array((0.026, 0.020, 0.016)), np.array((0.36, 0.30, 0.23)), (0.42, 0.37, 0.27)


def coat(muzzle):
    """Grey-brown, darker below, on the legs and the head, with the pale ring round the muzzle."""

    def tint(v):
        dark = np.clip((0.75 - v[:, 2]) / 0.5, 0, 1) * 0.55 + np.clip((v[:, 1] - 0.75) / 0.4, 0, 1) * 0.35
        c = HIDE * (1 - dark[:, None]) + DARK * dark[:, None]
        d = np.linalg.norm(v - muzzle, axis=1)
        ring = np.exp(-(((d - 0.14) / 0.035) ** 2))[:, None]
        nose = np.clip((0.10 - d) / 0.02, 0, 1)[:, None]
        return (c * (1 - 0.8 * ring) + PALE * 0.8 * ring) * (1 - nose) + DARK * nose

    return tint


def cow(pose):
    low = 0.62 if pose == "lying" else 0.0
    poll, muzzle = {"grazing": ((0, 1.08, 0.72), (0, 1.22, 0.24)), "standing": ((0, 0.98, 1.47), (0, 1.36, 1.22)), "lying": ((0, 0.95, 0.93), (0, 1.30, 0.70))}[pose]
    poll, muzzle = np.array(poll), np.array(muzzle)
    withers = np.array([0, 0.52, 1.13 - low])

    def body(p):
        d = melt(limb(p, (0, -0.62, 1.03 - low), (0, 0.42, 1.0 - low), 0.27, 0.29), egg(p, (0, -0.1, 0.90 - low), (0.36, 0.72, 0.36)), 0.12)
        d = melt(d, egg(p, (0, 0.50, 1.02 - low), (0.26, 0.30, 0.36)), 0.10)
        d = melt(d, limb(p, (-0.17, -0.70, 1.20 - low), (0.17, -0.70, 1.20 - low), 0.11, 0.11), 0.10)  # Hips
        d = melt(d, limb(p, (0, -0.7, 1.31 - low), (0, 0.5, 1.33 - low), 0.045, 0.06), 0.10)  # Backbone
        d = melt(d, limb(p, withers, poll + (0, -0.05, -0.02), 0.20, 0.115), 0.12)
        head = melt(limb(p, poll, poll * 0.45 + muzzle * 0.55, 0.115, 0.088), limb(p, poll * 0.45 + muzzle * 0.55, muzzle, 0.085, 0.072), 0.04)
        d = melt(d, head, 0.05)
        for s in (-1, 1):
            d = melt(d, limb(p, poll + (s * 0.08, -0.03, 0.02), poll + (s * 0.25, -0.05, 0.0), 0.03, 0.045), 0.02)
            if pose == "lying":
                d = melt(d, melt(egg(p, (s * 0.27, -0.55, 0.27), (0.14, 0.34, 0.24)), limb(p, (s * 0.36, -0.3, 0.09), (s * 0.40, -0.72, 0.07), 0.07, 0.05), 0.05), 0.06)
                d = melt(d, limb(p, (s * 0.20, 0.55, 0.22), (s * 0.24, 0.92, 0.09), 0.10, 0.055), 0.05)
                d = melt(d, limb(p, (s * 0.24, 0.92, 0.08), (s * 0.20, 0.62, 0.06), 0.055, 0.045), 0.02)
            else:
                step = 0.10 * s
                front, back = (s * 0.15, 0.48 + step, 0.0), (s * 0.17, -0.68 - step, 0.0)
                d = melt(d, melt(limb(p, (s * 0.16, 0.48, 0.86), (front[0], front[1], 0.48), 0.10, 0.055), limb(p, (front[0], front[1], 0.48), (front[0], front[1] + 0.01, 0.05), 0.046, 0.044), 0.03), 0.06)
                hock = (back[0], back[1] - 0.10, 0.52)
                d = melt(d, melt(limb(p, (s * 0.17, -0.60, 0.95), hock, 0.17, 0.065), limb(p, hock, (back[0], back[1], 0.05), 0.05, 0.046), 0.03), 0.07)
        if pose != "lying":
            d = melt(d, egg(p, (0, -0.42, 0.60), (0.16, 0.20, 0.15)), 0.05)
        tail = melt(limb(p, (0, -0.92, 1.26 - low), (0.02, -1.0, max(0.95 - low, 0.2)), 0.035, 0.025), limb(p, (0.02, -1.0, max(0.95 - low, 0.2)), (0.05, -0.98, max(0.5 - low, 0.08)), 0.025, 0.05), 0.03)
        return melt(d, tail, 0.03)

    mesh = Mesh()
    solid(mesh, body, (-0.62, -1.12, -0.02), (0.62, 1.48, 1.72), "hide", coat(muzzle), 0.4, cell=0.022, faces=5200)
    for s in (-1, 1):
        mesh.tube([poll + (s * 0.07, -0.02, 0.09), poll + (s * 0.17, -0.01, 0.13), poll + (s * 0.20, 0.05, 0.22)], [0.022, 0.017, 0.006], "hide", 7, tint=HORN, number=0.2)
        mesh.lathe(poll + (s * 0.092, 0.07, -0.01) if pose != "grazing" else poll + (s * 0.095, 0.05, -0.12), [(0.0, -0.018), (0.018, 0.0), (0.0, 0.018)], "hide", 8, tint=(0.01, 0.008, 0.006), number=0.0)
    # The bell on its strap
    neck = withers * 0.42 + poll * 0.58
    mesh.lathe(neck + (0, 0.02, -0.34), [(0.085, 0.0), (0.075, 0.03), (0.055, 0.12), (0.02, 0.145), (0.0, 0.145)], "hide", 14, tint=(0.32, 0.22, 0.09), number=0.9)
    return mesh


def groups():
    return {"cow0": cow("grazing"), "cow1": cow("standing"), "cow2": cow("lying")}


def herds(cover, ground, dice):
    """Of each cow its pose, place, heading and how the ground tilts along it; on short grass that is neither too steep nor near the pilot."""
    short = cover[..., 0] == 0
    found = []

    def fits(p):
        i, j = int(p[0] + 1024), int(p[1] + 1024)
        return 3 < i < 2045 and 3 < j < 2045 and short[j - 2:j + 3, i - 2:i + 3].all() and np.hypot(*p) > 90 and abs(ground(p + (3, 0)) - ground(p - (3, 0))) < 2.2 and abs(ground(p + (0, 3)) - ground(p - (0, 3))) < 2.2

    tries = 0
    while len(found) < 84 and tries < 4000:
        tries += 1
        middle = dice.uniform(-750, 750, 2)
        if not fits(middle) or any(np.hypot(*(middle - q)) < 120 for q, *_ in found):
            continue
        heading = dice.uniform(0, 2 * np.pi)
        herd = []
        for _ in range(60):
            p = middle + dice.normal(0, 16, 2)
            if len(herd) < dice.integers(9, 15) and fits(p) and all(np.hypot(*(p - q)) > 4.5 for q, *_ in herd):
                herd.append((p, dice.choice(3, p=(0.62, 0.18, 0.20)), heading + dice.normal(0, 0.9)))
        if len(herd) >= 7:
            found += herd
    rows = []
    for p, pose, heading in found:
        way = np.array([np.sin(heading), np.cos(heading)])
        tilt = np.arctan((ground(p + way * 0.7) - ground(p - way * 0.7)) / 1.4)
        rows.append((pose, *p, (ground(p + way * 0.7) + ground(p - way * 0.7)) / 2, heading, tilt))
    print(len(rows), "cows")
    return np.array(rows, "<f4")
