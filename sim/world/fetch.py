"""swisstopo's open data for the valley, into raw/ (run on the cluster: `python fetch.py`). What it needs, by layer of the terrain:
heights at 0.5 m and 2 m (swissALTI3D), at 10 m to the horizon (swissALTIRegio), the surface with trees and roofs (swissSURFACE3D), pictures of
three years at 10 cm round the origin and swisstopo's mosaic further out (SWISSIMAGE), buildings, roads, streams and land cover."""
import concurrent.futures, json, sys, urllib.request, zipfile
from pathlib import Path

ORIGIN = (2712030, 1194420)
RAW = Path("raw")
STAC = "https://data.geo.admin.ch/api/stac/v1/collections/"


def get(url: str) -> bytes:
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "feather-sim"}), timeout=120).read()
        except Exception:
            if attempt == 5:
                raise


def degrees(e: float, n: float) -> tuple[float, float]:
    """Longitude and latitude of LV95 (swisstopo's approximation, good to a metre)."""
    y, x = (e - 2.6e6) / 1e6, (n - 1.2e6) / 1e6
    return ((2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x - 0.0436 * y**3) * 100 / 36,
            (16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x - 0.0447 * y * y * x - 0.014 * x**3) * 100 / 36)


def tiles(collection: str, half: float, ending: str, every_year=False) -> list[str]:
    """Addresses of the files of a collection within `half` metres of the origin: the newest of each square kilometre, or of every year."""
    (w, s), (e, n) = degrees(ORIGIN[0] - half, ORIGIN[1] - half), degrees(ORIGIN[0] + half, ORIGIN[1] + half)
    url, found = f"{STAC}{collection}/items?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}&limit=100", {}
    while url:
        page = json.loads(get(url))
        for item in page["features"]:
            *_, year, place = item["id"].split("_")
            for name, asset in item["assets"].items():
                if name.endswith(ending):
                    found.setdefault(place, {})[year] = asset["href"]
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
    return [url for years in found.values() for url in (years.values() if every_year else [years[max(years)]])]


def save(url: str):
    path = RAW / url.rsplit("/", 1)[1]
    if not path.exists():
        part = path.with_suffix(".part")
        part.write_bytes(get(url))
        part.rename(path)


def mosaic(size: float, half: float, out: str):
    """SWISSIMAGE's mosaic at `size` metres a pixel, from swisstopo's map tiles."""
    import numpy as np, cv2

    levels = {20: 19, 5: 21, 0.5: 26}  # Of swisstopo's tile matrix
    if (RAW / out).exists():
        return
    side, count = 256 * size, None
    west, north = ORIGIN[0] - half, ORIGIN[1] + half
    c0, r0 = int((west - 2420000) // side), int((1350000 - north) // side)
    count = int(2 * half // side) + 2
    picture = np.zeros((count * 256, count * 256, 3), np.uint8)

    def one(k):
        r, c = divmod(k, count)
        url = f"https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/2056/{levels[size]}/{c0 + c}/{r0 + r}.jpeg"
        try:
            picture[r * 256:r * 256 + 256, c * 256:c * 256 + 256] = cv2.imdecode(np.frombuffer(get(url), np.uint8), 1)
        except Exception:
            pass  # Outside the country there is none

    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        list(pool.map(one, range(count * count)))
    np.savez(RAW / out, picture=picture, west=2420000 + c0 * side, north=1350000 - r0 * side, size=size)


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    what = sys.argv[1:] or ["heights", "wide", "pictures", "surface", "things", "country"]
    wanted = []
    if "heights" in what:
        wanted += tiles("ch.swisstopo.swissalti3d", 620, "_0.5_2056_5728.tif") + tiles("ch.swisstopo.swissalti3d", 3600, "_2_2056_5728.tif")
    if "wide" in what:
        wanted += ["https://data.geo.admin.ch/ch.swisstopo.swissaltiregio/swissaltiregio/swissaltiregio_2056_5728.tif"]
    if "pictures" in what:
        wanted += tiles("ch.swisstopo.swissimage-dop10", 620, "_0.1_2056.tif", every_year=True)
    if "surface" in what:
        wanted += tiles("ch.swisstopo.swisssurface3d-raster", 3600, "_0.5_2056_5728.tif")
    if "things" in what:
        wanted += tiles("ch.swisstopo.swissbuildings3d_3_0", 1500, ".citygml.zip")
    print(len(wanted), "files", flush=True)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        list(pool.map(save, wanted))
    if "pictures" in what:
        mosaic(0.5, 3300, "mosaic-0.5.npz")
        mosaic(5, 13000, "mosaic-5.npz")
        mosaic(20, 50000, "mosaic-20.npz")
    if "country" in what:
        if not list(RAW.glob("SWISSTLM3D*.gpkg")):
            save("https://data.geo.admin.ch/ch.swisstopo.swisstlm3d/swisstlm3d_2026-02/swisstlm3d_2026-02_2056_5728.gpkg.zip")
            zipped = RAW / "swisstlm3d_2026-02_2056_5728.gpkg.zip"
            zipfile.ZipFile(zipped).extractall(RAW)
            zipped.unlink()
    print("done")
