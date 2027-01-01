"""The ground's albedo from swisstopo's aerial pictures: out/world-color-<layer>-<piece>.avif, rows from south to north as the heights (layers.py), in
pieces that a browser decodes side by side.

A picture is lit: its light is worked out from the heights and taken away. The sun's place at the flight is the one whose shadows fit the
picture best; how much more light the lit side of a shadow's edge has than the dark one gives the sky's share, by color. What the surface model
has standing on the meadow (trees by themselves, houses) and the rims of shadows are filled from around. Then a power and a factor by color
bring known surfaces to their measured albedo."""
import sys

import cv2, numba, numpy as np

from layers import CELLS, HALF, ORIGIN, OUT, RAW, mosaic

# Side of a pixel [m], by layer
PIXELS = (4096, 6144, 3072, 2048)
# Albedo of the darkest and the brightest anchor and of the meadow (linear sRGB): spruce canopy, limestone scree, July meadow (after the ECOSTRESS library)
KNOWN = {"meadow": (0.054, 0.084, 0.028), "rock": (0.34, 0.335, 0.318), "spruce": (0.022, 0.034, 0.015)}


@numba.njit(parallel=True, fastmath=True)
def horizon(z, cell, wide, wide_cell, at_x, at_y, sun_x, sun_y, reach):
    """Tangent of the horizon's height toward the sun, over a square of heights within a wider one, both about the origin, at pixels `at`."""
    n, m, half, wide_half = len(z), len(wide), len(z) * cell / 2, len(wide) * wide_cell / 2
    out = np.zeros((len(at_y), len(at_x)), np.float32)

    def look(a, x, y, h, c):
        u, v = (x + h) / c - 0.5, (y + h) / c - 0.5
        i, j = int(u), int(v)
        if i < 0 or j < 0 or i >= len(a) - 1 or j >= len(a) - 1:
            return -1e4
        f, g = u - i, v - j
        return (a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g

    for r in numba.prange(len(at_y)):
        for c in range(len(at_x)):
            x, y = at_x[c], at_y[r]
            z0 = look(z, min(max(x, -half + cell), half - cell), min(max(y, -half + cell), half - cell), half, cell) + 0.3
            t, top = 1.5 * cell, -1.0
            while t < reach:
                px, py = x + sun_x * t, y + sun_y * t
                h = look(z, px, py, half, cell)
                if h < -9e3:
                    h = look(wide, px, py, wide_half, wide_cell)
                top = max(top, (h - z0) / t)
                t += max(cell, 0.01 * t)
            out[r, c] = top
    return out


def linear(a):
    a = a.astype(np.float32) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def middles(n, half):
    return ((np.arange(n) + 0.5) * 2 * half / n - half).astype(np.float32)


def resized(a, n):
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA if n < a.shape[0] else cv2.INTER_LINEAR)


def filled(a, good, levels=9):
    """`a` where it is good (0 to 1: how much it counts), and elsewhere what is good around, the nearest first (push and pull)."""
    good = good.astype(np.float32)
    stack = [(a * good[..., None], good)]
    for _ in range(levels):
        s, w = stack[-1]
        size = (max(s.shape[1] // 2, 1), max(s.shape[0] // 2, 1))
        stack.append((cv2.resize(s, size, interpolation=cv2.INTER_AREA), cv2.resize(w, size, interpolation=cv2.INTER_AREA)))
    out = stack[-1][0] / np.maximum(stack[-1][1], 1e-6)[..., None]
    for s, w in stack[-2::-1]:
        up = cv2.resize(out, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_LINEAR)
        t = np.clip(w, 0, 1)[..., None]
        out = np.where(w[..., None] > 1e-4, s / np.maximum(w, 1e-4)[..., None], 0) * t + up * (1 - t)
    return out


def light_of(surface, cell, wide, wide_cell, half, direction, n, reach):
    """Share of the sun's disc seen, and the cosine it falls at, on n by n pixels."""
    azimuth, height = np.radians(direction)
    at = middles(n, half)
    top = horizon(surface.astype(np.float32), cell, wide.astype(np.float32), wide_cell, at, at, np.sin(azimuth), np.cos(azimuth), reach)
    seen = np.clip((height - np.arctan(top)) / 0.0093 + 0.5, 0, 1)
    gy, gx = np.gradient(cv2.GaussianBlur(surface.astype(np.float32), (0, 0), 1.0), cell)
    face = (np.sin(height) - np.cos(height) * (np.sin(azimuth) * gx + np.cos(azimuth) * gy)) / np.sqrt(1 + gx * gx + gy * gy)
    return seen, resized(np.maximum(face, 0).astype(np.float32), n)


def sun_of(picture, surface, cell, wide, wide_cell, half, reach):
    """Azimuth and height [deg] of the sun whose light fits the picture's brightness best."""
    n = 512
    brightness = np.log(resized(picture.mean(-1), n) + 0.004)
    brightness -= cv2.GaussianBlur(brightness, (0, 0), 40)

    def fit(direction):
        seen, face = light_of(surface, cell, wide, wide_cell, half, direction, n, reach)
        l = np.log(seen * face + 0.12)
        l -= cv2.GaussianBlur(l, (0, 0), 40)
        return np.corrcoef(l.ravel(), brightness.ravel())[0, 1]

    best = max((fit((a, h)), a, h) for a in range(100, 261, 12) for h in range(26, 67, 8))
    for step in (6, 3, 1.5, 0.7):
        best = max((fit((best[1] + i * step, best[2] + j * step)), best[1] + i * step, best[2] + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1))
    print(f"  sun at {best[1]:.1f} deg, {best[2]:.1f} deg high, correlation {best[0]:.2f}", flush=True)
    return best[1:]


def unlit(picture, surface, cell, wide, wide_cell, half, bare, reach):
    """The picture (linear) less its light, up to a factor; where that can be trusted; and where the sun did not reach."""
    n = picture.shape[0]
    small = resized(surface, 1536) if len(surface) > 1536 else surface
    direction = sun_of(picture, small, 2 * half / len(small), wide, wide_cell, half, reach)
    seen, face = light_of(surface, cell, wide, wide_cell, half, direction, n, reach)
    # Across the shadows' edges on open ground: dark over lit, less what the sun's angle makes of it
    k = max(int(4 / (2 * half / n)), 2) * 2 + 1
    lit, dark = cv2.erode((seen > 0.95).astype(np.uint8), np.ones((3, 3))), cv2.erode((seen < 0.05).astype(np.uint8), np.ones((3, 3)))
    lit, dark = lit * bare * (face > 0.3), dark * bare
    share = lambda m: cv2.blur(m.astype(np.float32), (4 * k + 1, 4 * k + 1))
    a, b = share(lit), share(dark)
    edge = (a > 0.1) & (b > 0.1)
    ratio = []
    for c in range(3):
        bright = share(picture[..., c] * lit)[edge] / a[edge] / (share(face * lit)[edge] / a[edge])
        shade = share(picture[..., c] * dark)[edge] / b[edge]
        r = np.median(shade / bright)  # Sky's light over the sun's at a right angle: r = E_sky / (E_sun + E_sky / cos)
        ratio.append(float(np.clip(r, 0.05, 0.6)))
    print("  sky over sun by color", np.round(ratio, 3), "from", int(edge.sum()), "pixels", flush=True)
    sky = np.array(ratio, np.float32)
    light = seen[..., None] * face[..., None] * (1 - sky) + sky
    rim = cv2.dilate(((seen > 0.05) & (seen < 0.95)).astype(np.uint8), np.ones((3, 3))) > 0
    return picture / np.maximum(light, 0.1), ~rim, cv2.GaussianBlur((seen < 0.5).astype(np.float32), (0, 0), 1.5)


def to_known(albedo, masks):
    """A power, the same for all colors, and a mixing of the colors that bring the anchors' medians to KNOWN."""
    have = np.array([[np.median(albedo[..., c][m]) for c in range(3)] for m in masks.values()])
    want = np.array([KNOWN[k] for k in masks])
    power = float(np.clip(np.log(want[1].mean() / want[0].mean()) / np.log(have[1].mean() / have[0].mean()), 1.0, 1.5))
    have = have**power
    plain = np.diag((want[:2] / have[:2]).mean(0))
    weight = np.diag([3.0, 2.0, 0.5]) / want.mean(1)[:, None]
    # Least squares, drawn a little toward no mixing at all
    a = np.vstack([weight @ have, 0.05 * np.eye(3)])
    mix = np.linalg.lstsq(a, np.vstack([weight @ want, 0.05 * plain]), rcond=None)[0]
    print("  power", round(power, 2), "anchors", (have @ mix).round(3).tolist(), flush=True)
    return np.maximum(np.maximum(albedo, 1e-4) ** power @ mix.astype(np.float32), 1e-3)


def tamed(albedo, slope, meters, dark, high=False):
    """Keeps to what ground can be: colors of stone and plants, plants no brighter than hay, no spots much brighter than what is around; and walls,
    which a picture from above hardly shows and whose light the heights do not tell, of weathered limestone with a little of the picture's light and dark."""
    r, g, b = np.moveaxis(albedo, -1, 0)
    r = np.clip(r, 0.52 * g, 1.35 * g)
    b = np.clip(b, 0.28 * g, 0.95 * g)
    r = np.minimum(r, 1.35 * g - 0.27 * b)  # Not pink: what is as blue as green is no redder
    r = np.where(b > 0.72 * g, np.maximum(r, 0.98 * g), r)  # nor green
    leaf = np.clip((0.95 - r / g) / 0.1, 0, 1) * np.clip((0.7 - b / g) / 0.15, 0, 1)
    most = 0.34 * (1 - leaf) + 0.105 * leaf
    if not high:  # What the sun did not reach may be divided by too little light: no stone there is paler than the shaded walls are elsewhere
        most *= 1 - 0.5 * dark * (1 - leaf)
    albedo = np.dstack([r, g, b])
    stone = (np.clip(1.25 - np.abs(r / g - 1.03) / 0.2, 0, 1) * (1 - leaf) * 0.5)[..., None]  # Limestone is greyer than haze and grass light make it
    albedo = albedo * (1 - stone) + albedo.mean(-1, keepdims=True) * np.array([1.02, 1.0, 0.95], np.float32) * stone
    earth = (np.clip((0.24 - albedo.mean(-1)) / 0.1, 0, 1) * (1 - leaf) * 0.65)[..., None]  # and what is darker is soil and withered grass
    albedo = albedo * (1 - earth) + albedo.mean(-1, keepdims=True) * np.array([1.14, 1.04, 0.70], np.float32) * earth
    if high:  # Stone and snow are grey: here the colors were matched by their spread alone, which tints what is bright
        grey = (np.clip((albedo.mean(-1) - 0.10) / 0.15, 0, 1) * (1 - leaf))[..., None]
        albedo = albedo * (1 - grey) + albedo.mean(-1, keepdims=True) * np.array([1.02, 1.0, 0.97], np.float32) * grey
        most = np.where(albedo.mean(-1) > 0.5, 0.75, most)
    bright = albedo.mean(-1)
    around = cv2.GaussianBlur(np.log(bright + 1e-3), (0, 0), 12 / meters)
    over = np.log(bright + 1e-3) - around
    albedo *= np.exp(np.where(over > 0.4, 0.4 + 0.3 * (over - 0.4), over) - over)[..., None]
    bright = albedo.mean(-1)
    albedo *= (np.where(bright > most, most * (bright / most) ** 0.25, bright) / bright)[..., None]
    wall = (np.clip((slope - 1.2) / 0.6, 0, 1) * (1 - 0.7 * leaf))[..., None]
    stone = 0.62 * np.array(KNOWN["rock"], np.float32) * np.exp(0.35 * np.clip(over, -1.5, 1.0))[..., None]
    return albedo * (1 - 0.8 * wall) + stone * 0.8 * wall


def anchors(albedo, height, slope, tall):
    r, g, b = np.moveaxis(albedo, -1, 0)
    green = (g > r * 1.02) & (g > b * 1.15)
    grey = (np.abs(r - g) < 0.1 * g) & (np.abs(b - g) < 0.2 * g)
    return {"meadow": green & ~tall & (slope < 0.3) & (height < 150), "rock": grey & (height > 350) & (slope > 0.3) & ~tall, "spruce": tall & (height < 500)}


def surface_model(half, size):
    a = np.zeros((round(2 * half / size),) * 2, np.float32)
    import rasterio

    k = round(size / 0.5)
    for f in sorted(RAW.glob("swisssurface3d-raster_*_0.5_*.tif")):
        with rasterio.open(f) as d:
            west, south = d.bounds.left - ORIGIN[0] + half, d.bounds.bottom - ORIGIN[1] + half
            t = d.read(1)[::-1].astype(np.float32)
        if k > 1:
            t = cv2.resize(t, (t.shape[1] // k, t.shape[0] // k), interpolation=cv2.INTER_AREA)
        x, y = round(west / size), round(south / size)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + t.shape[1], len(a)), min(y + t.shape[0], len(a))
        if x1 > x0 and y1 > y0:
            a[y0:y1, x0:x1] = t[y0 - y:y1 - y, x0 - x:x1 - x]
    return a


def from_mosaic(name, half, n):
    m = np.load(RAW / name)
    p, size = m["picture"], float(m["size"])
    x, y = (ORIGIN[0] - half - m["west"]) / size, (m["north"] - ORIGIN[1] - half) / size
    k = 2 * half / size
    cut = p[int(round(y)):int(round(y + k)), int(round(x)):int(round(x + k))][::-1, :, ::-1]
    return resized(cut, n)


PIECE = 2048  # Side of a piece at the most [px]


def save(layer, albedo, quality):
    """In pieces row by row, as sim/render/src/terrain.rs puts them together."""
    from concurrent.futures import ProcessPoolExecutor

    rows = np.array_split((srgb(albedo) * 255 + 0.5).astype(np.uint8), -(-len(albedo) // PIECE))
    pieces = [piece for row in rows for piece in np.array_split(row, len(rows), axis=1)]
    files = [OUT / f"world-color-{layer}-{k}.avif" for k in range(len(pieces))]
    with ProcessPoolExecutor() as pool:
        list(pool.map(encoded, pieces, files, [quality] * len(files)))
    print("layer", layer, len(files), "pieces,", round(sum(f.stat().st_size for f in files) / 1e6, 2), "MB", flush=True)


def encoded(picture, path, quality):
    from PIL import Image

    Image.fromarray(picture).save(path, quality=quality, speed=0, subsampling="4:2:0")  # (The slowest: 3% smaller than at 4, and as good at a step of quality less)


if __name__ == "__main__":
    import json

    ground = [np.load(RAW / f"heights-{k}.npy") for k in range(4)]
    base = json.loads((OUT / "world.json").read_text())["origin"][2]
    cells = [2 * HALF[k] / CELLS[k] for k in range(4)]
    which = [int(a) for a in sys.argv[1:]] or [1, 0, 2, 3]
    for k in which:
        print("layer", k, flush=True)
        n, half = PIXELS[k], HALF[k]
        if k == 0:
            tiles = mosaic(sorted(RAW.glob("swissimage-dop10_2024_*.tif")), ORIGIN[0] - half, ORIGIN[1] - half, ORIGIN[0] + half, ORIGIN[1] + half, 0.1)
            picture = resized(np.moveaxis(tiles[:3], 0, -1), n)
        else:
            picture = from_mosaic(("", "mosaic-0.5.npz", "mosaic-5.npz", "mosaic-20.npz")[k], half, n)
        picture = linear(picture)
        if k <= 1:
            size = (0.5, 2.0)[k]
            top = surface_model(half, size) - base
            missing = top < -900
            top[missing] = resized(ground[k], len(top))[missing]
            tall_ = top - resized(ground[k], len(top)) > 1.5
        else:
            top, size, tall_ = ground[k], cells[k], np.zeros(ground[k].shape, bool)
        tall = cv2.resize(tall_.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST) > 0
        wide = ground[min(k + 1, 3)]
        albedo, sure, dark = unlit(picture, top, size, wide, cells[min(k + 1, 3)], half, (~tall).astype(np.uint8), (1500, 5000, 8000, 12000)[k])
        z = resized(ground[k], n)
        gy, gx = np.gradient(cv2.GaussianBlur(z, (0, 0), 1), 2 * half / n)
        slope = np.hypot(gx, gy)
        if k == 1:
            factors = anchors(albedo, z, slope, tall)
            print({a: int(m.sum()) for a, m in factors.items()})
            albedo = to_known(albedo, factors)
            np.save(RAW / "albedo-1.npy", albedo.astype(np.float16))
        else:
            # As the second layer has it, color by color, over the ground that both show
            near = np.load(RAW / "albedo-1.npy").astype(np.float32)
            if k == 0:
                w = round(6144 * HALF[0] / HALF[1])
                same, own = near[3072 - w // 2:3072 + w // 2, 3072 - w // 2:3072 + w // 2], resized(albedo, w)
            else:
                w = round(n * HALF[1] / half)
                same, own = resized(near, w), albedo[n // 2 - w // 2:n // 2 + w // 2, n // 2 - w // 2:n // 2 + w // 2]
            for c in range(3):
                q = np.linspace(5, 95, 19)
                x, y = np.log(np.percentile(own[..., c], q) + 1e-4), np.log(np.percentile(same[..., c], q) + 1e-4)
                power = float(np.clip(np.polyfit(x, y, 1)[0], 0.7, 1.4))
                shift = float(np.median(y - power * x))
                print("  color", c, "power", round(float(power), 2), "factor", round(float(np.exp(shift)), 2))
                albedo[..., c] = np.exp(shift) * np.maximum(albedo[..., c], 1e-4) ** power
        if k <= 1:
            # Forest stays as it is seen from above; what stands by itself goes, as the plants and the houses are drawn
            across = (40, 60)[k] / (2 * half / n)
            forest = cv2.GaussianBlur(tall.astype(np.float32), (0, 0), across / 2) > 0.45
            grow = np.ones((int(2.5 / (2 * half / n)) * 2 + 1,) * 2)
            hole = (cv2.dilate(tall.astype(np.uint8), grow) > 0) & ~forest | ~sure & ~forest
            # A house stands among gravel, but what is under a tree or behind a house is meadow more often than not: green counts eightfold
            r, g, b = np.moveaxis(albedo, -1, 0)
            green = (r < 0.92 * g) & (b < 0.7 * g)
            albedo = np.where(hole[..., None], filled(albedo, np.where(green, 1.0, 0.12) * ~hole), albedo)
        else:
            albedo = np.where(sure[..., None], albedo, filled(albedo, sure))
        albedo = np.clip(tamed(np.maximum(albedo, 1e-4).astype(np.float32), cv2.GaussianBlur(slope.astype(np.float32), (0, 0), max(4 * n / (2 * half), 0.6)), 2 * half / n, dark, k >= 2), 0.01, 0.8)
        if k <= 1:
            np.save(RAW / f"clean-{k}.npy", albedo.astype(np.float16))  # stones.py saves these two
        else:
            save(k, albedo, (53, 55)[k - 2])
        cv2.imwrite(str(OUT / f"look-{k}.jpg"), cv2.resize((srgb(albedo) * 255).astype(np.uint8), (900, 900), interpolation=cv2.INTER_AREA)[::-1, :, ::-1], [1, 75])
