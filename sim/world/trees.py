"""Every tree round Urnerboden, from swisstopo's open data: where the surface with its trees (swissSURFACE3D, 0.5 m) stands over the ground
(swissALTI3D, 0.5 m), its peaks are tree tops, and the aerial picture (SWISSIMAGE, 2 m) and the crown's shape tell spruce from broadleaf.

    python sim/world/trees.py out.bin.gz cache/     # On the cluster: some 6 GB to fetch, 40 GB of memory, ten minutes. rasterio, scipy, numpy

What it writes, little endian: uint32 how many, float32 the side of the square round the origin [m], float32 the height above the sea of z = 0 [m], and
float32 the step of z [m]; then for each tree uint16 x and y [side / 65536, from the south-west corner], uint16 z of its foot [steps],
uint8 height [0.2 m], uint8 kind * 32 + crown radius [0.25 m]. Kinds: 0 spruce, 1 maple and other broadleaves, 2 larch, 3 shrub (green alder).
Nearest to the origin first."""
import gzip
import json
import struct
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage, spatial

E, N = 2712030, 1194420
HALF = 6000  # [m]
ALL = 3000  # Within this, the small ones too [m]
STEP = 0.5
ROUGH = 0.25  # The least bend of a crown's surface between neighbors [m]: roofs have a tenth of it
STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo."


def newest(collection, ending, tiles):
    """The address of each tile's latest file."""
    found = {}
    url = STAC + f"{collection}/items?bbox=8.77,46.82,9.01,46.97&limit=100"
    while url:
        page = json.load(urllib.request.urlopen(url))
        for item in page["features"]:
            year, tile = item["id"].split("_")[-2:]
            if tile in tiles and year >= found.get(tile, ("",))[0]:
                found.update({tile: (year, a["href"]) for a in item["assets"].values() if a["href"].endswith(ending)})
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
    return {tile: href for tile, (_, href) in found.items()}


def fetch(address, cache):
    path = cache / address.split("/")[-1]
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(address, part)
        part.rename(path)
    return path


def mosaics(cache):
    """The square's surface, ground [m above the sea] and picture, row 0 in the south."""
    import rasterio
    from rasterio.enums import Resampling

    n = int(2 * HALF / STEP)
    tiles = {f"{e}-{k}" for e in range((E - HALF) // 1000, (E + HALF) // 1000 + 1) for k in range((N - HALF) // 1000, (N + HALF) // 1000 + 1)}
    jobs = [("surface", newest("swisssurface3d-raster", "_0.5_2056_5728.tif", tiles)), ("ground", newest("swissalti3d", "_0.5_2056_5728.tif", tiles)), ("picture", newest("swissimage-dop10", "_2_2056.tif", tiles))]
    out = {"surface": np.full((1, n, n), np.nan, np.float32), "ground": np.full((1, n, n), np.nan, np.float32), "picture": np.zeros((3, n // 4, n // 4), np.uint8)}
    with ThreadPoolExecutor(24) as pool:
        for name, addresses in jobs:
            print(name, len(addresses), "tiles of", len(tiles), flush=True)
            step = 2.0 if name == "picture" else STEP
            for tile, path in zip(addresses, pool.map(lambda a: fetch(a, cache), addresses.values())):
                with rasterio.open(path) as f:
                    side = round(1000 / step)
                    values = f.read(out_shape=(f.count, side, side), resampling=Resampling.average)[: len(out[name]), ::-1]
                    if name != "picture":
                        values = np.where(values < 0, np.nan, values)
                x, y = (round((int(v) * 1000 - o + HALF) / step) for v, o in zip(tile.split("-"), (E, N)))
                m = out[name].shape[1]
                x0, x1, y0, y1 = max(x, 0), min(x + side, m), max(y, 0), min(y + side, m)
                if x0 < x1 and y0 < y1:
                    out[name][:, y0:y1, x0:x1] = values[:, y0 - y : y1 - y, x0 - x : x1 - x]
    return out["surface"][0], out["ground"][0], out["picture"]


def trees_of(block):
    """The trees of one block, seen with a margin round it: x, y [m from the square's corner], foot, height, radius, kind."""
    row, col, size = block
    pad = 40
    r0, c0 = max(row - pad, 0), max(col - pad, 0)
    part = np.s_[r0 : row + size + pad, c0 : col + size + pad]
    ground = DATA[1][part]
    over = np.nan_to_num(np.clip(DATA[0][part] - ground, 0, 50))
    # A roof or a rock is plane where a crown is rough: how it bends, by the median, that a ridge or an eave does not move
    rough = ndimage.median_filter(np.abs(ndimage.laplace(over)), 7)
    slope = np.hypot(*np.gradient(np.nan_to_num(ndimage.gaussian_filter(ground, 2)), STEP))
    picture = DATA[2][:, r0 // 4 : r0 // 4 + over.shape[0] // 4 + 1, c0 // 4 : c0 // 4 + over.shape[1] // 4 + 1].astype(np.float32)
    soft = ndimage.gaussian_filter(over, 1.0)
    peak = (soft == ndimage.maximum_filter(soft, 3)) & (soft > 0.9)
    y, x = np.nonzero(peak)
    h = over[np.clip(y[:, None] + [-1, 0, 1, 0, 0], 0, over.shape[0] - 1), np.clip(x[:, None] + [0, 0, 0, -1, 1], 0, over.shape[1] - 1)].max(1)
    red, green, blue = picture[:, np.minimum(y // 4, picture.shape[1] - 1), np.minimum(x // 4, picture.shape[2] - 1)]
    # Leaves are green, or in the shade, which the picture shows dark and blue; roofs and rocks are neither
    light = (red + green + blue) / 3
    leafy = (green > np.maximum(blue * 1.02, red * 0.96)) | ((light < 62) & (h > 4))
    keep = leafy & (rough[y, x] > ROUGH) & (slope[y, x] < 1.9)
    x, y, h, red, green, blue = (v[keep] for v in (x, y, h, red, green, blue))
    rough = rough[y, x]
    if not len(x):
        return np.zeros((0, 10))
    # The highest first; within its crown no other
    order = np.argsort(-h)
    x, y, h, red, green, blue, rough = (v[order] for v in (x, y, h, red, green, blue, rough))
    near = spatial.cKDTree(np.column_stack([x, y]) * STEP)
    alive = np.ones(len(x), bool)
    for i in range(len(x)):
        if alive[i]:
            others = near.query_ball_point(near.data[i], 0.9 + 0.055 * h[i])
            alive[[j for j in others if j > i]] = False
    x, y, h, red, green, blue, rough = (v[alive] for v in (x, y, h, red, green, blue, rough))
    # The crown: out along twelve rays to where it is down to half its height, or rises again to a neighbor
    turn = np.arange(12) * np.pi / 6
    reach = np.arange(1, 17)
    rays = ndimage.map_coordinates(soft, [(y[:, None, None] + np.sin(turn)[:, None] * reach).ravel(), (x[:, None, None] + np.cos(turn)[:, None] * reach).ravel()], order=1).reshape(len(x), 12, 16)
    ends = (rays < 0.5 * h[:, None, None]) | (np.diff(rays, axis=2, prepend=np.repeat(soft[y, x][:, None, None], 12, axis=1)) > 0.15)
    radius = np.where(ends.any(2), ends.argmax(2) + 0.5, 16).mean(1) * STEP
    steep = (h - rays[:, :, 2].mean(1)) / 1.5 / np.maximum(h, 5) ** 0.5  # How it falls away from its top in 1.5 m
    foot = np.nan_to_num(ground)[y, x]
    inside = (y + r0 >= row) & (y + r0 < row + size) & (x + c0 >= col) & (x + c0 < col + size)
    return np.column_stack([(x + c0 + 0.5) * STEP, (y + r0 + 0.5) * STEP, foot, h, radius, steep, rough, red, green, blue])[inside]


def kinds(t):
    """Each tree's kind, by its color, by how it falls away from its top, by its neighbors and by the height of its place."""
    foot, h, radius, steep = t[:, 2:6].T
    light, green = t[:, 7:10].mean(1), t[:, 8]
    # Beeches and maples rule below 1200 m; up at the meadow they stand singly among spruces, whose tops the survey rounds off too
    blunt = np.interp(foot, [1150, 1400], [0.42, 0.24])
    broad = ((steep < blunt) & (green > 62) & (light > 45)) | ((light > 92) & (steep < blunt + 0.15))
    larch = ~broad & (light > 88) & (h > 6)
    # Between dark spruces the picture shows sunny grass as light as a maple: up there a tree in a wood is no spruce only if it is lighter than the trees
    # for 40 m about and most of its neighbors seem no spruces either; one that stands alone, if it is light and wider than a spruce would be
    tall = np.nonzero(h > 6)[0]
    away, near = spatial.cKDTree(t[tall, :2]).query(t[:, :2], k=24, distance_upper_bound=40, workers=-1)
    others = np.isfinite(away) & (away > 0.1)
    usual = np.nanmedian(np.where(others, light[tall[np.minimum(near, len(tall) - 1)]], np.nan), axis=1)
    alone = (away < 18).sum(1) < 4
    seems = (broad | larch)[tall][np.minimum(near[:, 1:6], len(tall) - 1)].mean(1) > 0.5
    sure = np.where(alone, (light > 60) & (radius > 0.24 * h), seems & (light > 1.3 * np.maximum(usual, 45)))
    high = foot > np.random.default_rng(2).uniform(1100, 1280, len(t))
    broad &= sure | ~high
    larch &= sure | ~high
    kind = np.zeros(len(t))
    kind[broad], kind[larch], kind[h < 3.0] = 1, 2, 3
    return kind


def main(out, cache):
    cache.mkdir(parents=True, exist_ok=True)
    global DATA
    DATA = mosaics(cache)
    n, size = len(DATA[0]), 1000
    with ProcessPoolExecutor(12) as pool:
        t = np.concatenate(list(pool.map(trees_of, [(r, c, size) for r in range(0, n, size) for c in range(0, n, size)])))
    np.save(cache / "survey.npy", t)
    write(t, out)


def write(t, out):
    """`t`: of trees_of, of all blocks."""
    kind = kinds(t)
    away = np.hypot(t[:, 0] - HALF, t[:, 1] - HALF)
    shrub = kind == 3
    keep = (t[:, 2] > 0) & np.where(away < ALL, True, (t[:, 3] > 5))
    # Shrubs stand thicker than they can be drawn: enough of them to cover
    keep &= ~shrub | (np.random.default_rng(1).random(len(t)) < np.clip(1.4 - away / 2000, 0.25, 1.0))
    order = np.flatnonzero(keep)[np.argsort(away[keep], kind="stable")]
    t, kind = t[order], kind[order]
    print(len(t), "trees; of each kind", np.bincount(kind.astype(int)), "within 3 km", (np.hypot(t[:, 0] - HALF, t[:, 1] - HALF) < 3000).sum())
    for name, i in (("height", 3), ("radius", 4), ("steep", 5), ("rough", 6), ("green", 8)):
        print(name, [np.percentile(t[kind == k, i], [5, 25, 50, 75, 95]).round(2).tolist() for k in range(4) if (kind == k).any()])
    low, step = 500.0, 0.05
    record = np.zeros(len(t), [("x", "<u2"), ("y", "<u2"), ("z", "<u2"), ("height", "u1"), ("crown", "u1")])
    record["x"], record["y"] = (np.clip(t[:, k] / (2 * HALF) * 65536, 0, 65535) for k in (0, 1))
    record["z"] = np.clip((t[:, 2] - low) / step + 0.5, 0, 65535)
    record["height"] = np.clip(t[:, 3] / 0.2 + 0.5, 1, 255)
    record["crown"] = kind * 32 + np.clip(t[:, 4] / 0.25 + 0.5, 2, 31)
    with gzip.open(out, "wb", 9) as f:
        f.write(struct.pack("<Ifff", len(t), 2 * HALF, low, step) + record.tobytes())
    print(out, round(Path(out).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
