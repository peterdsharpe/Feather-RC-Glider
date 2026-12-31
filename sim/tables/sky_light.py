"""The light that the shaders' clear air lets fall on the ground, against published models: python sim/tables/sky_light.py

The tables of shaders/sky_tables.wgsl once more in numpy, with the coefficients read from shaders/atmosphere.wgsl: direct light, and the sky's by Hillaire's
sum of light scattered once and again. No clouds, mist or mountains. tests/test_sim_sky.py holds it to the bounds below."""
import re
from pathlib import Path

import numpy as np

SHADER = (Path(__file__).parents[1] / "shaders/atmosphere.wgsl").read_text()


def constant(name):
    value = re.search(rf"const {name} = (?:vec3f\()?([^;)]*)", SHADER)[1]
    v = np.array([float(x) for x in value.split(",")])
    return v if v.size > 1 else v[0]


PLANET, GROUND, TOP, RAYLEIGH, OZONE, AEROSOL, ALBEDO, AEROSOL_HEIGHT, SUN_COLOR, EARTH = map(constant, (
    "PLANET", "GROUND", "TOP", "RAYLEIGH", "OZONE", "AEROSOL", "AEROSOL_ALBEDO", "AEROSOL_HEIGHT", "SUN_COLOR", "EARTH_ALBEDO"))
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
SUN = 128.0  # [klx], as in render/src/scene.rs

# What the light on level ground should be at 1350 m under a sun so high [deg]: direct, square to the sun, and the sky's [klx]. Irradiance by pvlib 0.16,
# (a) of Ineichen and Perez (2002) at a Linke turbidity of 2.6, (b) of Bird and Hulstrom (1981) at an aerosol depth of 0.074 at 550 nm, which is that of
# 60 km of sight here; 300 Dobson, 15 mm of water, day 196. Light per watt by Perez et al. (1990), its coefficients as in Radiance's gendaylit.c.
REFERENCE = {  # Direct a, b; diffuse a, b
    5: (21.4, 15.4, 1.3, 3.6),
    8: (37.2, 27.2, 2.3, 5.8),
    15: (63.5, 51.1, 4.6, 9.1),
    30: (88.6, 79.6, 8.3, 11.8),
    45: (97.3, 89.8, 10.9, 12.6),
    65: (101.7, 95.4, 13.0, 12.9),
}


class Air:
    def __init__(self, visibility=60000.0):
        self.aerosol = max(3.912 / visibility - 1e-5, 1e-6)
        # Light scattered twice and more, over height and the sine of the sun's height
        self.heights = GROUND + 1.0 + (TOP - GROUND - 2.0) * np.linspace(0.0, 1.0, 16) ** 2
        self.sines = np.linspace(-1.0, 1.0, 16) * abs(np.linspace(-1.0, 1.0, 16))
        h, mu = np.meshgrid(self.heights, self.sines, indexing="ij")
        once, share = 0.0, 0.0
        for i in range(32):
            z = 1.0 - (i + 0.5) / 16.0
            c = np.sqrt((1.0 - z * z) * (1.0 - mu * mu)) * np.cos(2.39996 * i) + z * mu
            part = lambda sun, air: (sun / (4.0 * np.pi) * self.gives(air), self.gives(air))
            a, b = self.along(h, np.full_like(h, z), c, mu, part, 16, 2, land=True)
            once, share = once + a / 32.0, share + b / 32.0
        self.again = once / (1.0 - share)

    def at(self, h):
        h = np.asarray(h)[..., None]
        return (RAYLEIGH * np.exp(-h / 8000.0), AEROSOL * self.aerosol * np.exp(-(h - GROUND) / AEROSOL_HEIGHT), OZONE * np.maximum(0.0, 1.0 - abs(h - 25000.0) / 15000.0))

    def gives(self, air):
        return air[0] + ALBEDO * air[1]

    def end(self, h, up):
        """How far a ray goes until it leaves the air or meets the planet, and whether it does."""
        r = PLANET + h
        ground = (r * up) ** 2 - (h - GROUND) * (r + PLANET + GROUND)
        meets = (up < 0.0) & (ground > 0.0)
        far = -r * up + np.sqrt((r * up) ** 2 + (TOP - h) * (r + PLANET + TOP))
        return np.where(meets, -r * up - np.sqrt(np.maximum(ground, 0.0)), far), meets

    def height(self, h, up, t):
        return h + up * t + t * t * (1.0 - up * up) / (2.0 * (PLANET + h))

    def through(self, h, mu):
        """What the air lets through from a height to the sun."""
        d, meets = self.end(h, mu)
        depth = 0.0
        for i in range(24):
            a, b = (i / 24) ** 2, ((i + 1) / 24) ** 2
            depth = depth + sum(self.at(np.maximum(self.height(h, mu, 0.5 * (a + b) * d), GROUND))) * ((b - a) * d)[..., None]
        return np.exp(-depth) * ~meets[..., None]

    def along(self, h, up, c, mu, source, steps, power, land=False):
        """Sums of what `source` says of the sunlight and the air along a ray, `c` the cosine between it and the sun."""
        far, meets = self.end(h, up)
        sums, clear, before = 0.0, 1.0, 0.0
        for k in range(1, steps + 1):
            t = far * (k / steps) ** power
            at = 0.5 * (before + t)
            here = self.height(h, up, at)
            sine = (c * at + (PLANET + h) * mu) / (PLANET + here)
            air = self.at(here)
            step = np.exp(-sum(air) * np.asarray(t - before)[..., None])
            self.here, self.sine = here, sine
            sums = sums + np.array(source(self.through(here, sine), air)) * clear * (1.0 - step) / sum(air)
            clear, before = clear * step, t
        if land:
            sine = (c * far + (PLANET + h) * mu) / (PLANET + GROUND)
            sums[0] += clear * meets[..., None] * EARTH / np.pi * np.maximum(sine, 0.0)[..., None] * self.through(np.full_like(h, GROUND + 1.0), sine)
        return sums

    def scattered_again(self, h, mu):
        x = np.interp(h, self.heights, np.arange(16.0)), np.interp(mu, self.sines, np.arange(16.0))
        i, j = (np.minimum(v.astype(int), 14) for v in x)
        f, g = (x[0] - i)[..., None], (x[1] - j)[..., None]
        t = self.again
        return (1 - f) * ((1 - g) * t[i, j] + g * t[i, j + 1]) + f * ((1 - g) * t[i + 1, j] + g * t[i + 1, j + 1])

    def light(self, elevation, h=1350.0):
        """Direct light square to the sun, and the sky's on level ground [klx]."""
        mu = np.sin(np.radians(elevation))
        z, a = np.meshgrid(((np.arange(32) + 0.5) / 32) ** 2, (np.arange(24) + 0.5) * np.pi / 24, indexing="ij")
        weight = 2.0 * np.sqrt(z) / 32 * z * 2.0 * np.pi / 24  # Cosine and solid angle, both halves of the sky
        c = np.sqrt((1.0 - z * z) * (1.0 - mu * mu)) * np.cos(a) + z * mu
        henyey = lambda g: (1.0 - g * g) / (4.0 * np.pi * (1.0 + g * g - 2.0 * g * c) ** 1.5)
        rayleigh, aerosol = 3.0 / (16.0 * np.pi) * (1.0 + c * c), 0.18 * henyey(0.05) + 0.82 * henyey(0.78)

        def source(sun, air):
            return [sun * (air[0] * rayleigh[..., None] + ALBEDO * air[1] * aerosol[..., None]) + self.scattered_again(self.here, self.sine) * self.gives(air)]

        sky = self.along(np.full_like(z, h), z, c, mu, source, 32, 3)[0]
        direct = self.through(np.array(h), np.array(mu))
        return tuple(SUN * (SUN_COLOR * v) @ LUMINANCE for v in (direct, (sky * weight[..., None]).sum((0, 1))))


if __name__ == "__main__":
    air = Air()
    print("sun [deg]   direct  (a, b)          sky   (a, b)       both on level ground  (a, b) [klx]")
    for el, (da, db, sa, sb) in REFERENCE.items():
        direct, sky = air.light(el)
        s = np.sin(np.radians(el))
        print(f"{el:6d}   {direct:8.1f}  ({da:5.1f} {db:5.1f}) {sky:8.1f}  ({sa:4.1f} {sb:4.1f}) {direct * s + sky:8.1f}  ({da * s + sa:5.1f} {db * s + sb:5.1f})")
