"""The terrain's layers, each a square about the world's origin and four times or so as wide as the one within: what `heights.py`, `colors.py` and
sim/render/src/terrain.rs share. Rows run from south to north, columns from west to east; the first cell's middle is half a cell from the corner."""
from pathlib import Path

import numpy as np

ORIGIN = (2712030, 1194420)
HALF = (512, 3072, 12288, 49152)  # Half of a side [m]
CELLS = (2048, 3072, 2048, 2048)  # Heights along a side
STEP = (0.01, 0.05, 0.5, 2.0)  # What a height is rounded to [m]
RAW, OUT = Path("raw"), Path("out")


def places(layer: int, cells: int | None = None):
    """LV95 east and north of the middles of a layer's cells."""
    cells = cells or CELLS[layer]
    line = (np.arange(cells) + 0.5) * 2 * HALF[layer] / cells - HALF[layer]
    return line + ORIGIN[0], line + ORIGIN[1]


def mosaic(files, west, south, east, north, size):
    """Tiles of one kilometre as one array, rows from south to north."""
    import rasterio

    out = None
    for f in files:
        with rasterio.open(f) as d:
            b = d.bounds
            if b.right <= west or b.left >= east or b.top <= south or b.bottom >= north:
                continue
            a = d.read()[:, ::-1]
        if out is None:
            out = np.zeros((a.shape[0], round((north - south) / size), round((east - west) / size)), a.dtype)
        x, y = round((b.left - west) / size), round((b.bottom - south) / size)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + a.shape[2], out.shape[2]), min(y + a.shape[1], out.shape[1])
        out[:, y0:y1, x0:x1] = a[:, y0 - y:y1 - y, x0 - x:x1 - x]
    return out


def write(name: str, data: bytes):
    """Zipped, for the page to unzip."""
    import gzip

    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.gz"
    path.write_bytes(gzip.compress(data, 9))
    print(name, f"{path.stat().st_size / 1e6:.2f} MB", flush=True)
