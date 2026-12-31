"""The pilot, standing with his transmitter: made of rounded solids that melt into one another, each garment by itself with folds where it bunches.
He faces north from the origin of his own axes; his head is a group of its own, to turn after the glider (sim/render/src/props.rs)."""
import fast_simplification
import numpy as np
from skimage.measure import marching_cubes

from shapes import Mesh

JACKET, TROUSERS, BOOTS = (0.030, 0.042, 0.055), (0.085, 0.074, 0.056), (0.055, 0.035, 0.022)
SKIN, HAIR, FELT = (0.36, 0.20, 0.135), (0.045, 0.028, 0.018), (0.20, 0.165, 0.11)
SKULL = np.array([0.0, 0.0, 1.53])  # Where the head turns


def melt(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def limb(p, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    t = np.clip((p - a) @ d / (d @ d), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def egg(p, c, r):
    r = np.array(r)
    q = (p - np.array(c)) / r
    k = np.linalg.norm(q, axis=-1)
    return k * (k - 1) / np.maximum(np.linalg.norm(q / r, axis=-1), 1e-6)


def folds(p, about, reach, size, step, turn=0.0):
    """Creases across a sleeve or a leg near a place where the cloth bunches [m]."""
    d = np.linalg.norm(p - np.array(about), axis=-1)
    wave = np.sin((p[..., 2] + 0.25 * np.sin(9 * p[..., 0] + 7 * p[..., 1] + turn) * 0.1 + 0.5 * (p[..., 1] - about[1]) * np.cos(turn)) * 2 * np.pi / step + turn)
    return -size * np.maximum(wave, -0.4) * np.exp(-((d / reach) ** 2))


def solid(mesh, distance, low, high, skin, tint, number, cell=0.007, faces=3000):
    axes = [np.arange(a, b + cell, cell) for a, b in zip(low, high)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    d = distance(p)
    v, f, *_ = marching_cubes(d.astype(np.float32), 0.0, spacing=(cell,) * 3)
    v += np.array(low)
    if len(f) > faces:
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), 1 - faces / len(f))
    e = 0.004
    n = np.stack([distance(v + e * np.eye(3)[i]) - distance(v - e * np.eye(3)[i]) for i in range(3)], -1)
    # Marching cubes may wind either way: outward is where the distance grows
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if (np.cross(b - a, c - a) * n[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    uv = np.c_[np.arctan2(v[:, 1] - 0.02, v[:, 0]) * 0.15, v[:, 2]]
    mesh.add(v, n, uv, f, skin, tint=tint(v) if callable(tint) else tint, number=number)


def trousers(p):
    d = egg(p, (0, -0.012, 0.95), (0.168, 0.125, 0.14))
    for s in (-1, 1):
        leg = melt(limb(p, (s * 0.085, -0.005, 0.90), (s * 0.115, 0.022, 0.50), 0.092, 0.066), limb(p, (s * 0.115, 0.022, 0.50), (s * 0.135, -0.022, 0.07), 0.066, 0.060), 0.03)
        leg += folds(p, (s * 0.115, -0.02, 0.50), 0.13, 0.006, 0.055, s) + folds(p, (s * 0.135, 0.0, 0.10), 0.10, 0.008, 0.045, 2 * s) + folds(p, (s * 0.06, 0.05, 0.88), 0.12, 0.005, 0.05, 1.5 * s)
        d = melt(d, leg, 0.035)
    return np.maximum(d, 0.055 - p[..., 2])


def jacket(p):
    d = melt(egg(p, (0, 0.0, 1.30), (0.192, 0.128, 0.24)), egg(p, (0, 0.0, 0.99), (0.196, 0.152, 0.36)), 0.08)  # It hangs over the trousers
    d = melt(d, limb(p, (-0.165, -0.012, 1.425), (0.165, -0.012, 1.425), 0.066, 0.066), 0.06)
    for s in (-1, 1):
        arm = melt(limb(p, (s * 0.198, -0.012, 1.41), (s * 0.262, -0.075, 1.15), 0.066, 0.055), limb(p, (s * 0.262, -0.075, 1.15), (s * 0.125, 0.20, 1.075), 0.055, 0.043), 0.03)
        arm += folds(p, (s * 0.255, -0.05, 1.16), 0.10, 0.007, 0.042, s) + folds(p, (s * 0.15, 0.16, 1.08), 0.07, 0.004, 0.03, 2 * s)
        d = melt(d, arm, 0.03)
    d += folds(p, (0.0, -0.10, 1.06), 0.20, 0.006, 0.075, 0.7) + folds(p, (0.1, -0.10, 1.33), 0.14, 0.004, 0.09, 2.2)
    collar = np.maximum(np.abs(np.hypot(p[..., 0], p[..., 1] + 0.004) - 0.076) - 0.009, np.abs(p[..., 2] - 1.505) - 0.045)
    d = melt(d, collar, 0.02)
    return np.maximum(d, 0.86 + 0.01 * np.sin(6 * p[..., 0]) - p[..., 2])


def boots(p):
    d = np.full(p.shape[:-1], 1.0)
    for s in (-1, 1):
        turn = 0.18 * s
        q = p - np.array([s * 0.135, -0.01, 0.0])
        q = np.stack([q[..., 0] * np.cos(turn) - q[..., 1] * np.sin(turn), q[..., 0] * np.sin(turn) + q[..., 1] * np.cos(turn), q[..., 2]], -1)
        shoe = melt(egg(q, (0, 0.085, 0.045), (0.052, 0.125, 0.055)), melt(egg(q, (0, -0.02, 0.05), (0.046, 0.075, 0.06)), limb(q, (0, -0.02, 0.05), (0, -0.02, 0.16), 0.052, 0.056), 0.03), 0.03)
        sole = np.maximum(np.maximum(np.abs(q[..., 0]) - 0.05 + 0.06 * (q[..., 1] - 0.04) ** 2 * 10, np.abs(q[..., 1] - 0.055) - 0.15), np.abs(q[..., 2] - 0.012) - 0.012)
        d = np.minimum(d, np.minimum(np.maximum(shoe, 0.018 - q[..., 2]), np.maximum(sole, egg(q, (0, 0.055, 0.012), (0.058, 0.16, 0.1)))))
    return d


def hands(p):
    d = np.full(p.shape[:-1], 1.0)
    for s in (-1, 1):
        hand = melt(limb(p, (s * 0.128, 0.195, 1.075), (s * 0.108, 0.262, 1.075), 0.027, 0.034), limb(p, (s * 0.108, 0.262, 1.09), (s * 0.052, 0.262, 1.125), 0.016, 0.011), 0.02)
        for k in range(4):
            hand = melt(hand, limb(p, (s * 0.118, 0.27, 1.085 - 0.02 * k), (s * 0.085, 0.335, 1.075 - 0.018 * k), 0.012, 0.009), 0.012)
        d = np.minimum(d, hand)
    return melt(d, limb(p, (0, -0.004, 1.44), (0, 0.012, 1.57), 0.056, 0.052), 0.001)


def face(p):
    d = melt(egg(p, (0, 0.008, 1.675), (0.076, 0.096, 0.108)), egg(p, (0, 0.045, 1.605), (0.056, 0.062, 0.062)), 0.04)
    d = melt(d, limb(p, (0, 0.10, 1.668), (0, 0.118, 1.642), 0.009, 0.014), 0.018)
    for s in (-1, 1):
        d = melt(d, egg(p, (s * 0.078, -0.002, 1.655), (0.012, 0.022, 0.034)), 0.008)
    return melt(d, limb(p, (0, 0.005, 1.55), (0, 0.012, 1.62), 0.053, 0.055), 0.03)


def hair(p):
    d = egg(p, (0, -0.012, 1.682), (0.082, 0.095, 0.108))
    return np.maximum(np.maximum(d, p[..., 1] - 0.035 - 0.4 * np.maximum(p[..., 2] - 1.70, 0)), 1.605 - p[..., 2])


def hat(p):
    r = np.hypot(p[..., 0], (p[..., 1] - 0.0) * 0.92)
    z = p[..., 2] - 0.05 * np.maximum(r - 0.09, 0) * np.cos(2 * np.arctan2(p[..., 1], p[..., 0])) * -4 * 0.5
    crown = np.maximum(np.maximum(r - (0.094 - 0.12 * np.maximum(z - 1.74, 0)), np.abs(z - 1.755) - 0.055), -(z - 1.715))
    crown = np.maximum(crown, melt(crown, -egg(p, (0, 0.0, 1.83), (0.02, 0.09, 0.03)), 0.01) * 0 + crown)
    brim = np.maximum(np.abs(z - 1.718 + 0.10 * np.maximum(r - 0.095, 0)) - 0.0035, r - 0.158)
    return melt(crown - 0.006, brim, 0.012)


def groups():
    body, head, ribbon = Mesh(), Mesh(), Mesh()
    solid(body, trousers, (-0.26, -0.2, 0.03), (0.26, 0.2, 1.1), "cloth", TROUSERS, 0.35, faces=6000)
    solid(body, jacket, (-0.36, -0.2, 0.82), (0.36, 0.3, 1.58), "cloth", JACKET, 0.6, faces=8000)
    solid(body, boots, (-0.25, -0.16, -0.02), (0.25, 0.26, 0.24), "plain", BOOTS, 0.7, faces=3000)
    solid(body, hands, (-0.18, -0.08, 0.98), (0.18, 0.36, 1.6), "plain", SKIN, 0.55, cell=0.005, faces=3500)
    # The transmitter, tilted toward him, two sticks, a display, and the strap about his neck
    a = 0.55
    turn = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    at = lambda u, v, w: np.array([0, 0.285, 1.09]) + turn @ np.array([u, v, w])
    body.box(at(0, 0, 0), (0.088, 0.082, 0.021), "plain", turn, tint=(0.028, 0.028, 0.030), number=0.45)
    body.box(at(0, 0, 0.004), (0.080, 0.088, 0.014), "plain", turn, tint=(0.05, 0.05, 0.053), number=0.4)
    body.box(at(0, -0.045, 0.021), (0.036, 0.019, 0.002), "glass", turn, number=0.2)
    for s in (-1, 1):
        body.lathe(at(s * 0.05, 0.022, 0.016), [(0.021, 0), (0.02, 0.006), (0, 0.007)], "plain", 16, tint=(0.09, 0.09, 0.09), number=0.4)
        body.tube([at(s * 0.05, 0.022, 0.02), at(s * 0.05, 0.024, 0.045)], [0.0028, 0.004], "plain", 8, tint=(0.5, 0.5, 0.5), number=0.3)
        body.tube([at(s * 0.082, 0.06, 0.02), (s * 0.10, 0.17, 1.25), (s * 0.082, 0.075, 1.42), (s * 0.07, -0.02, 1.50), (s * 0.02, -0.085, 1.505)], 0.006, "cloth", 6, tint=(0.02, 0.02, 0.02), number=0.5)
    body.tube([at(0.03, 0.085, 0.01), at(0.03, 0.12, 0.05), at(0.03, 0.13, 0.17)], [0.006, 0.005, 0.0045], "plain", 8, tint=(0.02, 0.02, 0.02), number=0.5)
    # The head, about its own turning point
    about = lambda f: lambda p: f(p + SKULL)
    solid(head, about(face), (-0.11, -0.12, 0.0), (0.11, 0.15, 0.28), "plain", SKIN, 0.55, cell=0.005, faces=4000)
    solid(head, about(hair), (-0.11, -0.13, 0.05), (0.11, 0.12, 0.28), "cloth", HAIR, 0.4, cell=0.005, faces=1500)
    solid(head, about(hat), (-0.18, -0.19, 0.12), (0.18, 0.19, 0.31), "cloth", FELT, 0.4, cell=0.005, faces=4000)
    for s in (-1, 1):  # Dark glasses
        head.box(np.array([s * 0.033, 0.100, 0.145]), (0.026, 0.006, 0.017), "plain", tint=(0.01, 0.01, 0.012), number=0.08)
        head.tube([(s * 0.058, 0.098, 0.150), (s * 0.080, 0.05, 0.150), (s * 0.082, -0.01, 0.142)], 0.003, "plain", 6, tint=(0.02, 0.02, 0.02), number=0.3)
    # The ribbon: its place is made in the shader, by the wind; u along it, v across, both 0 to 1
    n = 48
    uv = np.array([(i / n, j) for i in range(n + 1) for j in (0, 1)], float)
    tri = [t for i in range(n) for t in ((2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2))]
    ribbon.add(np.c_[uv, np.zeros(len(uv))], (0, 0, 1), uv, tri, "ribbon", tint=(0.70, 0.06, 0.02), number=0.5)
    return {"pilot": body, "head": head, "ribbon": ribbon}
