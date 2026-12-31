"""What covers the ground within a kilometre of the origin, a metre a cell, rows from south to north: out/world-cover.bin.gz, four bytes a cell.
  1. one of KINDS (COVER_ in sim/shaders/world.wgsl, `Surface` in sim/flight/src/ground.rs);
  2. distance to the edge of a paved road and 3. to a stream's: 128 at it, more outside, a decimetre a step;
  4. height of a roof over the ground, a decimetre a step.
And into out/world.json the axis of the road through the valley, for its lines and its wear (ground.wgsl). From swissTLM3D's roads, waters, woods and rocks, the surface model less the ground, and the picture's own colors where the map is silent."""
import json, warnings

import cv2, numpy as np, pyogrio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt as distance, gaussian_filter1d
from shapely import force_2d
from shapely.geometry import Polygon
from shapely.ops import linemerge

from colors import from_mosaic, linear, resized, surface_model
from layers import ORIGIN, OUT, RAW, write

warnings.filterwarnings("ignore")
KINDS = ("short", "long", "soil", "gravel", "rock", "scree", "asphalt", "forest", "snow", "water", "built")
SHORT, LONG, SOIL, GRAVEL, ROCK, SCREE, ASPHALT, FOREST, SNOW, WATER, BUILT = range(11)
HALF, FINE = 1024, 0.25  # [m]
# Paved width by class [m]: the map's classes say at least so many metres; the Klausen road was measured in the picture
WIDTH = {"10m Strasse": 10, "8m Strasse": 8, "6m Strasse": 6.2, "4m Strasse": 5.6, "3m Strasse": 3.2, "2m Weg": 2.4, "2m Wegfragment": 2.0, "1m Weg": 0.7, "1m Wegfragment": 0.6}


def layer(name):
    m = HALF + 60
    return pyogrio.read_dataframe(RAW / "SWISSTLM3D_2026_LV95_LN02.gpkg", layer=name, bbox=(ORIGIN[0] - m, ORIGIN[1] - m, ORIGIN[0] + m, ORIGIN[1] + m))


def drawn(shapes, size):
    n = round(2 * HALF / size)
    shapes = [s for s in shapes if s is not None and not s.is_empty]
    if not shapes:
        return np.zeros((n, n), bool)
    return rasterize(shapes, (n, n), transform=from_origin(ORIGIN[0] - HALF, ORIGIN[1] + HALF, size, size))[::-1] > 0


def signed(shapes):
    """Distance to the shapes' edge [m], negative inside, a metre a cell."""
    a = drawn(shapes, FINE)
    d = (distance(~a) - distance(a)) * FINE
    return cv2.resize(d.astype(np.float32), (2 * HALF, 2 * HALF), interpolation=cv2.INTER_AREA)


def through_road(roads):
    """The Klausen road's axis: its y [m] at every fourth metre of x from -HALF to HALF, as the road never turns back there. Smoothed over 5 m, as
    the map has it in straight pieces."""
    line = linemerge(roads[(roads.strassenname == "Klausenstrasse") & ~roads.kunstbaute.isin(["Tunnel"])].geometry.map(force_2d).tolist())
    points = np.array([line.interpolate(d).coords[0] for d in np.arange(0, line.length, 0.5)]) - ORIGIN
    points = points[:: 1 if points[0, 0] < points[-1, 0] else -1]
    points = gaussian_filter1d(points, 10, axis=0, mode="nearest")
    assert (np.diff(points[:, 0]) > 0).all()
    return np.round(np.interp(np.arange(-HALF, HALF + 1, 4), *points.T), 2).tolist()


if __name__ == "__main__":
    n = 2 * HALF
    a, b = 3072 - HALF, 3072 + HALF
    color = np.load(RAW / "albedo-1.npy")[a:b, a:b].astype(np.float32)
    color = cv2.GaussianBlur(color, (0, 0), 1.0)
    world = json.loads((OUT / "world.json").read_text())
    base = world["origin"][2]
    ground = resized(np.load(RAW / "heights-1.npy")[1536 - 512:1536 + 512, 1536 - 512:1536 + 512], n)
    top = surface_model(HALF, 1.0) - base
    stands = np.maximum(top - ground, 0)
    gy, gx = np.gradient(cv2.GaussianBlur(ground, (0, 0), 2))
    slope = np.hypot(gx, gy)
    r, g, bl = np.moveaxis(color, -1, 0)
    bare = np.clip((r / g - 0.86) / 0.1, 0, 1) * np.clip((bl / g - 0.45) / 0.2, 0, 1)  # Stone is grey, soil is brown, leaves are neither
    brown = (r > 0.92 * g) & (bl < 0.6 * g)

    soils, roads, waters, houses = layer("tlm_bb_bodenbedeckung"), layer("tlm_strassen_strasse"), layer("tlm_gewaesser_fliessgewaesser"), layer("tlm_bauten_gebaeude_footprint")
    soil = lambda *kinds: drawn(soils[soils.objektart.isin(kinds)].geometry, 1.0)
    # The field that the pilot stands in is mown: a farmer's strip along the valley, 150 m by 64 m
    x, y = np.meshgrid(np.arange(n) + 0.5 - HALF, np.arange(n) + 0.5 - HALF)
    mown = (np.abs(0.906 * x + 0.423 * y - 12) < 75) & (np.abs(0.906 * y - 0.423 * x - 4) < 32)
    cover = np.where((slope > 0.22) | mown, SHORT, LONG).astype(np.uint8)
    cover[brown & (slope > 0.1)] = SOIL
    cover[bare > 0.6] = SCREE
    cover[(bare > 0.6) & (slope < 0.12)] = GRAVEL
    cover[soil("Lockergestein") & (bare > 0.3)] = SCREE
    cover[(soil("Fels") & (bare > 0.25)) | (slope > 1.25)] = ROCK
    # Trees, not houses
    thick = cv2.GaussianBlur(((stands > 2.5) & ~(cv2.dilate(drawn(houses.geometry, 1.0).astype(np.uint8), np.ones((5, 5))) > 0)).astype(np.float32), (0, 0), 5)
    cover[thick > 0.28] = FOREST
    print("roads", roads.groupby(["objektart", "belagsart"]).size().to_dict())
    print("waters", waters.objektart.value_counts().to_dict(), waters.columns.tolist())
    roads = roads[~roads.kunstbaute.isin(["Tunnel"])]
    (OUT / "world.json").write_text(json.dumps(world | {"road": through_road(roads)}))
    width = roads.objektart.map(WIDTH).fillna(1.0)
    hard = roads.belagsart.astype(str).str.lower().str.contains("hart")
    shapes = [s.buffer(w / 2, cap_style="flat" if w > 3 else "round") for s, w in zip(roads.geometry, width)]
    paved = signed([s for s, h in zip(shapes, hard) if h])
    # Squares, lanes and yards that the map does not have: grey in the picture as it was taken, close to a house. In the village they are paved
    r, g, bl = np.moveaxis(cv2.GaussianBlur(linear(from_mosaic("mosaic-0.5.npz", HALF, round(n / FINE / 2))), (0, 0), 0.8), -1, 0)
    walls = cv2.resize(drawn(houses.geometry, FINE).astype(np.uint8), r.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    parks = layer("tlm_areale_verkehrsareal")
    grey = (np.abs(g - r) < 0.07 * g) & (bl > 0.80 * g) & (g > 0.10)
    # The square before the church, half of it in the tower's shadow or under cars, by its corners in the picture
    square = Polygon(np.array([(-500, -304), (-493, -300), (-477, -295), (-476, -301), (-468, -309), (-471, -316), (-481, -321), (-488, -313), (-496, -308)]) + ORIGIN)
    grey |= cv2.resize(drawn([square], 0.5).astype(np.uint8), r.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    grey |= cv2.resize(drawn(parks[parks.objektart.str.contains("Parkplatz")].geometry, 0.5).astype(np.uint8), r.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    oval = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    grey = cv2.morphologyEx((grey | walls).astype(np.uint8), cv2.MORPH_CLOSE, oval(9))  # Cars stand on it, and it goes up to the walls
    grey = (cv2.morphologyEx(grey, cv2.MORPH_OPEN, oval(7)) > 0) & ~walls & (distance(~walls) * 0.5 < 28)
    count, label, stats, _ = cv2.connectedComponentsWithStats(grey.astype(np.uint8))
    grey = (stats[:, 4] * 0.25 > 40)[label] & (label > 0)
    u, v = np.meshgrid((np.arange(2 * n) + 0.5) / 2 - HALF, (np.arange(2 * n) + 0.5) / 2 - HALF)
    village = (u > -650) & (u < -330) & (v > -450) & (v < -180)
    square = grey & village
    paved = np.minimum(paved, cv2.resize(((distance(~square) - distance(square)) * 0.5).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA))
    cover[(cv2.resize((grey & ~village).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) > 0.5) & (slope < 0.3)] = GRAVEL
    print("squares", int(square.sum() / 4), "m2 paved,", int((grey & ~village).sum() / 4), "m2 of gravel")
    for w, kind in ((1.2, SOIL), (9.0, GRAVEL)):
        cover[drawn([s for s, h, x in zip(shapes, hard, width) if not h and (x <= 1.2) == (w <= 1.2)], 1.0)] = kind
    beds = soils[soils.objektart == "Fliessgewaesser"].geometry.tolist()
    lines = waters[waters.objektart == "Fliessgewaesser"]
    if "verlauf" in lines:
        lines = lines[~lines.verlauf.astype(str).str.contains("nterirdisch")]
    stream = signed(beds + [s.buffer(0.3) for s in lines.geometry])  # The brooks are ditches that one steps over
    cover[(stream < 1.6) & (bare > 0.3)] = GRAVEL
    cover[stream < 0] = WATER
    cover[paved < 0] = ASPHALT
    house = drawn(houses.geometry, 1.0)
    cover[house] = BUILT
    roof = np.where(cv2.dilate(house.astype(np.uint8), np.ones((3, 3))) > 0, stands, 0)
    byte = lambda d: np.clip(np.round(d * 10 + 128), 0, 255).astype(np.uint8)
    out = np.dstack([cover, byte(paved), byte(stream), np.clip(np.round(roof * 10), 0, 255).astype(np.uint8)])
    print({k: round(float((cover == i).mean() * 100), 2) for i, k in enumerate(KINDS)})
    write("world-cover.bin", out.tobytes())
    np.save(RAW / "cover.npy", out)
    shades = np.array([(120, 190, 90), (70, 150, 50), (130, 100, 60), (180, 170, 150), (130, 130, 140), (200, 195, 190), (40, 40, 40), (20, 70, 30), (255, 255, 255), (50, 100, 220), (220, 60, 50)], np.uint8)
    cv2.imwrite(str(OUT / "look-cover.jpg"), cv2.resize(shades[cover], (1000, 1000), interpolation=cv2.INTER_NEAREST)[::-1, :, ::-1], [1, 80])
