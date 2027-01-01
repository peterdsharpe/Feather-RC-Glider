"""The meadow as one looks down on it from ten metres and more: tufts of blades, rosettes, clover and straw, drawn one over the other on a square that
repeats: out/world-clumps-color.avif and -shape.avif, as those of materials.py. A picture of a meadow from close by, spread wider, shows leaves of a metre."""
import cv2, numpy as np
from PIL import Image

from colors import linear, srgb
from layers import OUT
from materials import MEAN, SIDE

METERS = 12.8
FINE = 2 * SIDE  # Drawn twice as fine
SCALE = FINE / METERS  # [px/m]


def noise(cells, dice):
    """Smooth, repeating, 0 in the mean and 1 its rms."""
    f = np.fft.fft2(dice.normal(size=(FINE, FINE)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(FINE) * FINE, np.fft.fftfreq(FINE) * FINE))
    a = np.fft.ifft2(f * np.exp(-((k / cells) ** 2))).real
    return (a / a.std()).astype(np.float32)


if __name__ == "__main__":
    dice = np.random.default_rng(3)
    rich, kinds, dry = noise(14, dice), noise(7, dice), noise(9, dice)
    color = np.zeros((FINE, FINE, 3), np.uint8)
    color[:] = (52, 58, 34)  # Moss, straw and shade between the tufts, sRGB
    height = np.zeros((FINE, FINE), np.uint8)
    n = 46000
    at = dice.random((n, 2)) * FINE
    i, j = at[:, 1].astype(int), at[:, 0].astype(int)
    tall = np.clip(0.5 + 0.2 * rich[i, j] + 0.16 * dice.normal(size=n), 0.08, 1.0)
    for t in np.argsort(tall):
        lush, kind, straw = rich[i[t], j[t]], kinds[i[t], j[t]] + 0.5 * dice.normal(), dry[i[t], j[t]] + 0.6 * dice.normal()
        base = np.array([86, 116, 45.0])
        if kind > 0.9:
            base = np.array([77, 114, 49.0])  # Clover and lady's mantle: bluer, round
        elif kind < -1.1:
            base = np.array([99, 121, 48.0])  # Hawkbit and fescue
        if straw > 1.1:
            base = np.array([118, 122, 64.0])
        base = base * (0.66 + 0.52 * tall[t]) * dice.normal(1, 0.07)
        round_ = kind > 0.9 and straw <= 1.1
        blades, long_ = (9, 0.05) if round_ else (13, 0.10 + 0.13 * tall[t])
        turn, lean = dice.random() * 7, dice.normal(size=2) * 0.25 + 0.2
        for b in range(blades):
            a = turn + b * 2.4 + dice.normal() * 0.8
            way = (np.array([np.cos(a), np.sin(a)]) + lean) * long_ * SCALE * dice.uniform(0.4, 1.25)
            tint = np.clip(base * dice.normal(1.0, 0.13) * (1 + 0.16 * np.cos(a - 0.8)), 0, 255)
            p, q = at[t] + way * 0.15, at[t] + way
            level = int(np.clip(255 * (0.25 + 0.7 * tall[t]), 0, 255))
            for ox in {0, -FINE if max(p[0], q[0]) > FINE - 60 else 0, FINE if min(p[0], q[0]) < 60 else 0}:
                for oy in {0, -FINE if max(p[1], q[1]) > FINE - 60 else 0, FINE if min(p[1], q[1]) < 60 else 0}:
                    ends = [tuple(int(v) for v in np.round((e + (ox, oy)) * 8)) for e in (p, q)]
                    cv2.line(color, *ends, tuple(tint.tolist()), 5 if round_ else 1 + (b % 3 == 0), cv2.LINE_AA, 3)
                    cv2.line(height, *ends, level, 5 if round_ else 1 + (b % 3 == 0), cv2.LINE_AA, 3)
    light = linear(color)
    # Little light gets down between the tufts
    h = height.astype(np.float32) / 255
    wrap = lambda a, s: cv2.GaussianBlur(np.tile(a, (2, 2)), (0, 0), s)[FINE // 2:3 * FINE // 2, FINE // 2:3 * FINE // 2]
    wrap = lambda a, s, w=wrap: np.roll(w(a, s), (FINE // 2, FINE // 2), (0, 1))
    under = wrap(h, 0.10 * SCALE) - h
    light *= np.exp(-1.1 * np.clip(under, -0.3, 1.0))[..., None] * (1 + 0.07 * rich + 0.03 * kinds)[..., None]
    small = lambda a: cv2.resize(a, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    light, soft = small(light.astype(np.float32)), small(wrap(h, 0.025 * SCALE)) + 0.12 * small(rich)
    gx, gy = [(np.roll(soft, -1, a) - np.roll(soft, 1, a)) * 0.14 / (2 * METERS / SIDE) for a in (1, 0)]
    up = 1 / np.sqrt(1 + gx * gx + gy * gy)
    normal = np.dstack([-gx * up, gy * up]) * 0.5 + 0.5  # The picture's v runs down, its green up
    color = np.clip(srgb(light / light.mean((0, 1)) * MEAN) * 255 + 0.5, 0, 255).astype(np.uint8)
    tall = np.clip((soft - soft.min()) / (np.ptp(soft)) * 255, 0, 255).astype(np.uint8)
    rough = np.full((SIDE, SIDE), 225, np.uint8)
    for kind, a, quality in [("color", np.dstack([color, tall]), 62), ("shape", np.dstack([(normal * 255 + 0.5).astype(np.uint8), rough]), 66)]:
        f = OUT / f"world-clumps-{kind}.avif"
        Image.fromarray(a).save(f, quality=quality, subsampling="4:4:4" if kind == "shape" else "4:2:0", speed=3)
        print(f, round(f.stat().st_size / 1e6, 2), "MB", light.std((0, 1)) / light.mean((0, 1)))
    Image.fromarray(color).save(OUT / "look-clumps.jpg", quality=80)
