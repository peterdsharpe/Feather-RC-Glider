"""The materials near by, from Poly Haven (CC0): out/world-<name>-color.avif, its color over its own mean, MEAN standing for 1, with its height as alpha, and -shape.avif, the normal's x and y
(OpenGL's sense) and the roughness. The names' order is the layers' in shaders/materials.wgsl."""
import io, json, sys

import numpy as np
from PIL import Image

from colors import linear, srgb
from fetch import RAW, get
from layers import OUT

MATERIALS = dict(grass="leafy_grass", soil="grass_path_2", gravel="ganges_river_pebbles", rock="rock_face_03", scree="rocks_ground_01", asphalt="asphalt_04",
                 forest="forest_ground_04", snow="snow_02", cliff="marble_cliff_05", planks="weathered_brown_planks", grey="wood_planks_grey", slate="roof_slates_03",
                 shingle="roof_slates_02", plaster="white_stucco_02")
SIDE = 1024
MEAN = 0.2  # Linear: the brightest five times the mean


def picture(slug: str, kind: str) -> Image.Image:
    path = RAW / f"{slug}-{kind}.jpg"
    if not path.exists():
        files = json.loads(get(f"https://api.polyhaven.com/files/{slug}"))
        path.write_bytes(get(files[kind]["2k"]["jpg"]["url"]))
    return Image.open(io.BytesIO(path.read_bytes()))


if __name__ == "__main__":
    total = 0
    for name, slug in MATERIALS.items():
        small = lambda kind, mode: np.asarray(picture(slug, kind).convert(mode).resize((SIDE, SIDE), Image.LANCZOS))
        color, normal, height, rough = small("Diffuse", "RGB"), small("nor_gl", "RGB"), small("Displacement", "L").astype(float), small("Rough", "L")
        light = linear(color)
        color = (srgb(light / light.mean((0, 1)) * MEAN) * 255 + 0.5).astype(np.uint8)
        low, high = np.percentile(height, [0.5, 99.5])
        height = np.clip((height - low) / max(high - low, 1) * 255, 0, 255).astype(np.uint8)
        for kind, a, quality in [("color", np.dstack([color, height]), 62), ("shape", np.dstack([normal[..., :2], rough]), 66)]:
            f = OUT / f"world-{name}-{kind}.avif"
            Image.fromarray(a).save(f, quality=quality, subsampling="4:4:4" if kind == "shape" else "4:2:0", speed=3)
            total += f.stat().st_size
        print(name, slug, "mean", color.reshape(-1, 3).mean(0).round(), "MB so far", round(total / 1e6, 2), flush=True)
