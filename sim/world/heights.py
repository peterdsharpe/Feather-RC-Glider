"""The heights of the four layers (layers.py), from swissALTI3D and swissALTIRegio: out/world-heights-<layer>.bin, and out/world.json.
A file: cells along a side (u32), half a side [m], step [m], offset [m] (f32); then each height over the offset, in steps (u16)."""
import json, struct

import cv2, numpy as np

from layers import CELLS, HALF, ORIGIN, OUT, RAW, STEP, mosaic, places, write


def square(layer, pattern, size):
    h = HALF[layer]
    return mosaic(sorted(RAW.glob(pattern)), ORIGIN[0] - h, ORIGIN[1] - h, ORIGIN[0] + h, ORIGIN[1] + h, size)[0]


def wide(layer):
    """From the heights at 10 m of the whole country and its neighbours; a ridge keeps half of what its mean over a cell would take off it."""
    import rasterio
    from rasterio.windows import from_bounds

    margin, h, cell = 200, HALF[layer], 2 * HALF[layer] / CELLS[layer]
    with rasterio.open(RAW / "swissaltiregio_2056_5728.tif") as d:
        w = from_bounds(ORIGIN[0] - h - margin, ORIGIN[1] - h - margin, ORIGIN[0] + h + margin, ORIGIN[1] + h + margin, d.transform).round_offsets().round_lengths()
        a, t = d.read(1, window=w, boundless=True, fill_value=np.nan).astype(np.float32), d.window_transform(w)
    a[(a < -100) | (a > 5000)] = np.nan
    print("layer", layer, "missing", np.isnan(a).mean())
    a = np.nan_to_num(a, nan=400.0)
    k = max(1, round(cell / 10))
    if k > 1:
        a = 0.5 * cv2.blur(a, (k, k)) + 0.5 * cv2.dilate(cv2.blur(a, (3, 3)), np.ones((k, k)))
    e, n = places(layer)
    x, y = (e - t.c) / t.a - 0.5, (n - t.f) / t.e - 0.5
    return cv2.remap(a, np.tile(x, (len(y), 1)).astype(np.float32), np.tile(y[:, None], (1, len(x))).astype(np.float32), cv2.INTER_CUBIC)


layers = [square(0, "swissalti3d*_0.5_*.tif", 0.5), square(1, "swissalti3d*_2_2056*.tif", 2.0), wide(2), wide(3)]
middle = layers[0][1023:1025, 1023:1025].mean()
height = round(float(middle), 2)
print("height of the origin", height, "ranges", [(float(a.min()), float(a.max())) for a in layers])
OUT.mkdir(exist_ok=True)
(OUT / "world.json").write_text(json.dumps({"origin": [*ORIGIN, height]}))
for k, a in enumerate(layers):
    a = a - height
    np.save(RAW / f"heights-{k}.npy", a.astype(np.float32))
    offset = float(np.floor(a.min()))
    steps = np.round((a - offset) / STEP[k])
    assert steps.max() < 65536, steps.max()
    write(f"world-heights-{k}.bin", struct.pack("<Ifff", CELLS[k], HALF[k], STEP[k], offset) + steps.astype("<u2").tobytes())
