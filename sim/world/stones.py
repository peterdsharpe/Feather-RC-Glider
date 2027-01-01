"""What the aerial picture shows and what is drawn as a thing of its own, or not at all, goes out of the ground's color: stones on the meadow, which
come back as stones, and cars by the houses, which have driven off. After colors.py and cover.py: out/world-color-0-*.avif and -1-*, and
out/world-stones.bin: rows of four f32, the largest first: x and y, world axes, the greatest width [m], and a turn about the vertical [rad], all in
steps of 1/64, the width of 1/128."""
import cv2, numpy as np

from colors import PIXELS, filled, resized, save
from layers import HALF, OUT, RAW, write

SHORT, LONG, GRAVEL, ASPHALT, WATER, BUILT = 0, 1, 3, 6, 9, 10  # As in cover.py


def disc(meters, pixel):
    k = 2 * max(round(meters / 2 / pixel), 1) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def blobs(mask, least, most, pixel):
    """Those of a mask's blobs whose areas [m2] are between two, and that are about as long as wide: which pixels, and middle and area of each."""
    n, label, stats, middle = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area = stats[:, 4] * pixel**2
    side = np.maximum(stats[:, 2], stats[:, 3]) * pixel
    good = (area >= least) & (area <= most) & (side * side < 5 * area) & (np.arange(n) > 0)
    return good[label], middle[good], area[good]


def near(mask, meters, pixel):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * pixel < meters


if __name__ == "__main__":
    dice = np.random.default_rng(5)
    cover = np.load(RAW / "cover.npy")
    stones = []
    for k in (1, 0):
        n, half = PIXELS[k], HALF[k]
        pixel = 2 * half / n
        rise = np.gradient(cv2.GaussianBlur(resized(np.load(RAW / f"heights-{k}.npy"), 1536), (0, 0), 3), 2 * half / 1536)
        slope = np.hypot(*rise)
        color = np.load(RAW / f"clean-{k}.npy").astype(np.float32)
        kind = np.full((n, n), 255, np.uint8)  # Of the cover's map, over its own 2 km
        if k == 0:
            kind = cv2.resize(cover[512:-512, 512:-512, 0], (n, n), interpolation=cv2.INTER_NEAREST)
        else:
            kind[n // 2 - 1024:n // 2 + 1024, n // 2 - 1024:n // 2 + 1024] = cover[..., 0]
        bright = color.mean(-1)
        r, g, b = np.moveaxis(color, -1, 0)
        green = (g > 1.12 * r) & (g > 1.3 * b)
        # Cars: spots of some metres among grey, much darker or brighter than it, not far from a house
        grey = cv2.blur((~green).astype(np.float32), (round(9 / pixel),) * 2)
        yard = near(kind == BUILT, 70, pixel) & (grey > 0.35) & (kind != BUILT)
        shut = lambda way, m: cv2.morphologyEx(cv2.GaussianBlur(bright, (0, 0), 0.4 / pixel), way, disc(m, pixel))
        car = yard & ((bright < 0.74 * shut(cv2.MORPH_CLOSE, 8.0)) | (grey > 0.75) & (bright > 1.45 * shut(cv2.MORPH_OPEN, 5.0)))
        car = cv2.dilate(cv2.morphologyEx(car.astype(np.uint8), cv2.MORPH_OPEN, disc(0.7, pixel)), disc(2.6, pixel)) > 0
        # Stones: spots that are not as green as the meadow about them
        meadow = np.isin(kind, (SHORT, LONG)) if k == 0 else np.isin(kind, (SHORT, LONG, 255))
        open_ = cv2.blur((green & meadow).astype(np.float32), (round(8 / pixel),) * 2) > 0.62
        leaf = np.log(g / np.sqrt(np.maximum(r * b, 1e-6)))
        less = cv2.GaussianBlur(leaf, (0, 0), 5 / pixel) - cv2.GaussianBlur(leaf, (0, 0), 0.25 / pixel)
        around = np.abs(np.log(bright / cv2.GaussianBlur(bright, (0, 0), 5 / pixel)))
        far = ~near(np.isin(kind, (BUILT, ASPHALT, WATER, GRAVEL)), 5, pixel)
        spots, middle, area = blobs(open_ & far & (less > 0.17) & (less + around > (0.36, 0.8)[k]), (0.3, 1.8)[k], 11.0, pixel)
        at = (middle + 0.5) * pixel - half
        # On the valley's floor they are cows of that day. And within the first square its own picture shows them better
        steep = resized(slope, n)[middle[:, 1].astype(int), middle[:, 0].astype(int)] > 0.1
        own = steep if k == 0 else steep & (np.abs(at).max(1) > HALF[0]) & (np.abs(at).max(1) < 1600)
        stones += [(x, y, 1.1 * np.sqrt(a)) for (x, y), a in zip(at[own], area[own])]
        out = car | (cv2.dilate(spots.astype(np.uint8), disc(1.3, pixel)) > 0)
        print("layer", k, "cars", round(float(car.sum() * pixel**2)), "m2, stones", int(own.sum()), flush=True)
        # Under a car lies gravel, and what is left of its rim goes with it; under a stone grass
        yard = near(car, 4, pixel) & yard & ~green
        gravel = cv2.GaussianBlur(filled(color, ~near(car, 1.5, pixel) & ~green & (kind != ASPHALT)), (0, 0), 3 / pixel)
        patched = np.where(yard[..., None], gravel, filled(color, ~out & green))
        out |= yard
        # with a grain of its own
        grain = dice.normal(size=(n, n)).astype(np.float32)
        grain = np.exp(0.09 * grain + 0.10 * cv2.GaussianBlur(grain, (0, 0), 0.8 / pixel) * 1.5 / pixel)[..., None]
        soft = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.3 / pixel)[..., None]
        color = color * (1 - soft) + np.clip(patched * grain, 0.01, 0.8) * soft
        # Ten photographs of the valley from the ground have meadows of a duller green than the airplane's camera (green over red 1.24 to 1.61, not 1.7)
        r, g, b = np.moveaxis(color, -1, 0)
        leaf = (np.clip((0.95 - r / g) / 0.15, 0, 1) * np.clip((0.7 - b / g) / 0.15, 0, 1))[..., None]
        color = color * (1 + leaf * np.array([0.14, -0.01, 0.28], np.float32))
        save(k, color, (65, 59)[k])
        if k == 0:
            for name, (x, y) in {"church": (-440, -300), "meadow": (-60, -20)}.items():
                i, j = round((y + half) / pixel), round((x + half) / pixel)
                cut = np.hstack([np.load(RAW / "clean-0.npy", mmap_mode="r")[i - 240:i + 240, j - 240:j + 240].astype(np.float32), color[i - 240:i + 240, j - 240:j + 240]])
                cv2.imwrite(str(OUT / f"look-{name}.jpg"), (np.clip(cut * 2.5, 0, 1)[::-1, :, ::-1] ** (1 / 2.2) * 255).astype(np.uint8), [1, 80])
    # Boulders that the Faetschbach has left along its banks: the larger the fewer
    edge = (cover[..., 2].astype(np.float32) - 128) / 10
    bed = cv2.dilate((edge < -1.0).astype(np.uint8), disc(9, 1.0)) > 0  # Where it is wider than two metres; its side brooks have none
    y, x = np.nonzero(bed & (edge > -1.6) & (edge < 2.5) & np.isin(cover[..., 0], (SHORT, LONG, GRAVEL, WATER)))
    some = dice.random(len(x)) < 0.10
    x, y = x[some] + dice.random(some.sum()) - 1024, y[some] + dice.random(some.sum()) - 1024
    sizes = np.minimum(0.35 * (1 - dice.random(len(x))) ** (-1 / 2.2), 2.6)
    print("by the stream", len(x))
    all_ = np.array(stones + list(zip(x, y, sizes)), np.float32)
    all_ = np.c_[all_, dice.random(len(all_)) * 2 * np.pi].astype("<f4")
    all_ = all_[np.argsort(-all_[:, 2])]
    print(len(all_), "stones, by size", np.percentile(all_[:, 2], [0, 10, 50, 90, 100]).round(2))
    steps = np.array([64, 64, 128, 64], "<f4")
    write("world-stones.bin", (np.round(all_ * steps) / steps).astype("<f4").tobytes())
