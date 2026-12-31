"""The clear air's coefficients in red, green and blue, for shaders/air.wgsl: python sim/tables/sky_colors.py

The shaders know three colors (linear sRGB), the air has a spectrum. What passes through a path is, in truth, the sun's spectrum times
exp(-Rayleigh a - ozone o - aerosol m), seen by the eye. This finds the three coefficients of each that agree best with that over the paths that
light takes in a sky, from the zenith to 40 air masses (the sun on the horizon). Spectra: the sun and ozone (cross sections at 293 K) as tabulated in E. Bruneton's
"Precomputed Atmospheric Scattering" (BSD license; ASTM E-490 and Univ. of Bremen's), Rayleigh from Bucholtz (1995), the eye by Wyman et al. (2013)."""
import re, sys
import numpy as np
from scipy.optimize import least_squares

source = open(sys.argv[1]).read()  # demo.cc of Bruneton's precomputed_atmospheric_scattering
table = lambda name: np.array([float(v) for v in re.search(name + r"\[48\] = \{(.*?)\}", source, re.S)[1].replace("\n", " ").split(",") if v.strip()])
wave = np.arange(360, 831, 10.0)
sun, ozone = table("kSolarIrradiance"), table("kOzoneCrossSection")

g = lambda x, m, a, b: np.exp(-0.5 * ((x - m) / np.where(x < m, a, b)) ** 2)
x = 1.056 * g(wave, 599.8, 37.9, 31.0) + 0.362 * g(wave, 442.0, 16.0, 26.7) - 0.065 * g(wave, 501.1, 20.4, 26.2)
y = 0.821 * g(wave, 568.8, 46.9, 40.5) + 0.286 * g(wave, 530.9, 16.3, 31.1)
z = 1.217 * g(wave, 437.0, 11.8, 36.0) + 0.681 * g(wave, 459.0, 26.0, 13.8)
to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
see = lambda spectrum: to_rgb @ np.array([(spectrum * c).sum(-1) for c in (x, y, z)])

rayleigh = 1.1406e-5 * (550 / wave) ** (3.916 + 7.4e-5 * wave + 50.0 / wave) / (550 / 550) ** 0 / 1.0  # [1/m] at sea level, 15 C
rayleigh *= 1.1406e-5 / np.interp(550, wave, rayleigh)
ozone = ozone * 300 * 2.687e20 / 15000  # [1/m] at the peak of a 300 Dobson layer, a tent 30 km wide
aerosol = (550 / wave) ** 1.3

white = see(sun)
sun_color = white / (np.array([0.2126, 0.7152, 0.0722]) @ white)
print("sun", sun_color)
luminous = (np.array([0.2126, 0.7152, 0.0722]) @ white)

paths = [(a, o, m) for a in (0.3, 1, 2, 4, 8, 16, 28, 38) for o in (1.0,) for m in (0.05, 0.12)]
def through(c, a, o, m):
    c = c.reshape(3, 3)
    return np.exp(-c[0] * a * 8000 * 1e-6 - c[1] * a * 15000 * 1e-6 * o * min(1, 14 / a if a > 14 else 1) - c[2] * a * m)
def truth(a, o, m):
    return see(sun * np.exp(-rayleigh * a * 8000 - ozone * a * 15000 * o * min(1, 14 / a if a > 14 else 1) - aerosol * a * m)) / white
def miss(c):
    out = []
    for p in paths:
        t, f = truth(*p), through(c, *p)
        lum = max((np.array([0.2126, 0.7152, 0.0722]) * sun_color) @ t, 1e-6)
        out.append((f - np.maximum(t, 0)) / (lum + 0.02 * 0 + 1e-3) * np.array([0.7, 1.0, 0.6]))
    # What scatters by a little air, seen direct: the sky's own blue
    out.append((np.log(c[:3]) - np.log(see(sun * rayleigh) / white * 1e6)) * 1.0)
    return np.concatenate(out)
fit = least_squares(miss, np.array([5.8, 13.5, 33.1, 0.65, 1.88, 0.085, 0.8, 1.0, 1.3]), bounds=(1e-4, 60))
c = fit.x.reshape(3, 3)
print("thin air scatters", see(sun * rayleigh) / white * 1e6, "aerosol", see(sun * aerosol) / white)
print("Rayleigh [1e-6/m]", c[0], "\nozone    [1e-6/m]", c[1], "\naerosol, over green's", c[2])
for p in paths[1::2]:
    print(p[0], np.round(truth(*p), 4), np.round(through(fit.x, *p), 4))
