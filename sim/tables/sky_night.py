"""The night's files: python sim/tables/sky_night.py bsc5.dat moon.jpg milkyway.jpg

render/src/stars.bin: the 1,600 brightest stars of the Yale Bright Star Catalogue, 5th edition (public domain), each as four half floats: right
ascension [rad], declination [rad], magnitude, B-V. assets/sky-moon.jpg: the moon's near side as a disc, from NASA's CGI Moon Kit (LRO).
assets/sky-milkyway.jpg: the light of the faint stars, from NASA's Deep Star Maps 2020 (Gaia and Hipparcos), in celestial coordinates."""
import os, sys
from pathlib import Path
import numpy as np
from PIL import Image

sim = Path(__file__).resolve().parents[1]
stars = []
for line in open(sys.argv[1], encoding="latin1"):
    if not line[75:77].strip() or not line[102:107].strip():
        continue
    n = lambda a, b: float(line[a:b].strip() or 0)
    ra = np.radians(15 * (n(75, 77) + n(77, 79) / 60 + n(79, 83) / 3600))
    dec = np.radians((n(84, 86) + n(86, 88) / 60 + n(88, 90) / 3600) * (-1 if line[83] == "-" else 1))
    stars.append((n(102, 107), ra, dec, n(109, 114)))
stars = sorted(stars)[:1600]
np.array([(ra, dec, m, bv) for m, ra, dec, bv in stars], np.float32).tofile(sim / "render/src/stars.bin")
print(len(stars), "stars to magnitude", stars[-1][0])


def save(picture, name, quality):
    part = sim / "assets" / (name + ".part")
    picture.save(part, "JPEG", quality=quality)
    os.replace(part, sim / "assets" / name)
    print(name, os.path.getsize(sim / "assets" / name))


side = 512
moon = np.asarray(Image.open(sys.argv[2]).convert("L"), float)
y, x = (np.mgrid[:side, :side] + 0.5) / side * 2 - 1
z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
lon, lat = np.arctan2(x, np.maximum(z, 1e-3)), np.arcsin(np.clip(-y, -1, 1))
u = np.clip((lon / (2 * np.pi) + 0.5) * moon.shape[1], 0, moon.shape[1] - 1).astype(int)
v = np.clip((0.5 - lat / np.pi) * moon.shape[0], 0, moon.shape[0] - 1).astype(int)
disc = moon[v, u]
save(Image.fromarray(np.clip(disc / disc[x * x + y * y < 1].mean() * 150, 0, 255).astype(np.uint8)), "sky-moon.jpg", 88)
if len(sys.argv) > 3:
    Image.MAX_IMAGE_PIXELS = None
    save(Image.open(sys.argv[3]).convert("RGB").resize((2048, 1024), Image.LANCZOS), "sky-milkyway.jpg", 85)
