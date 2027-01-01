"""The mean wind over the valley, for `sim/flight/src/air/`: `air-wind.bin.gz`.

    bash sim/world/wind.sh                                                 # The terrain, then all twelve cases at once: two hours on 72 cores with 80 GB
    python sim/world/wind.py pack                                          # Here: .scratch/wind/*.npz into assets/air-wind.bin.gz

It solves the Reynolds-averaged equations of incompressible flow over swissALTI3D's terrain, 9.6 x 9.6 km at 60 m and from the
valley's floor to 4,400 m in steps of 14 to 110 m, marched to a steady state:

- the ground cuts the cells (open fractions of their faces in the continuity equation), so the air's mass is conserved to the solver's
  tolerance along real slopes and cliffs;
- eddy viscosity by a mixing length (Blackadar, 60 m aloft), drag by the law of the wall with the roughness of meadow, forest and rock.
  The flow so separates behind the cliffs by itself, which a linear or potential flow cannot;
- eight winds: 5 m/s above the ridges from each eighth of the compass. Of a rough wall's flow, all speeds are the same but for scale;
- four thermally driven circulations with no wind above: the slopes heated by the July sun at 8.5, 12.5 and 16.5 h, with their real
  incidence and the mountains' shadows, and cooled at night, in air of 4 K/km (Boussinesq), after 90 minutes.

What is left out: the stratification's hold on the wind (it is neutral), and anything smaller than 60 m."""
import sys
from pathlib import Path

import numpy as np

OUT = Path(".scratch/wind")
ORIGIN = np.array([2712030.0, 1194420.0])
DX, N = 60.0, 160
X = (np.arange(N) + 0.5) * DX - N * DX / 2
LEVELS = [15.0, 35.0, 70.0, 130.0, 230.0, 400.0, 700.0, 1200.0]  # [m] over the ground, of what is saved
INNER = slice(30, 130)  # Saved: x and y from -2970 to 2970 m
KAPPA, G, THETA, LAPSE = 0.4, 9.81, 290.0, 0.004
WINDS = [f"wind{d}" for d in range(0, 360, 45)]  # Where they come from
CIRCULATIONS = {"sun8.5": 8.5, "sun12.5": 12.5, "sun16.5": 16.5, "night": None}
U0 = 5.0


def terrain():
    """Heights above the sea, and those of what stands on them (trees, roofs), at 20 m, averaged to the grid; from swisstopo's cloud-optimized tiles."""
    import json
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import rasterio
    from rasterio.enums import Resampling

    def links(collection, ending):
        url = f"https://data.geo.admin.ch/api/stac/v1/collections/{collection}/items?bbox=8.80,46.83,8.98,46.95&limit=100"
        found = {}
        while url:
            page = json.load(urllib.request.urlopen(url, timeout=60))
            for item in page["features"]:
                e, n = map(int, item["id"].split("_")[-1].split("-"))
                for name, asset in item["assets"].items():
                    if name.endswith(ending):
                        found[e, n] = max(found.get((e, n), ""), asset["href"])  # The latest year
            url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
        return found

    side = 50  # Pixels of 20 m in a tile
    e0, n0 = 2706, 1189  # [km]
    size = 12

    def mosaic(tiles):
        whole = np.full((size * side, size * side), np.nan)

        def read(key):
            e, n = key[0] - e0, key[1] - n0
            if not (0 <= e < size and 0 <= n < size):
                return
            for attempt in range(4):
                try:
                    with rasterio.open("/vsicurl/" + tiles[key]) as f:
                        a = f.read(1, out_shape=(side, side), resampling=Resampling.average, masked=True).filled(np.nan)
                    whole[n * side : (n + 1) * side, e * side : (e + 1) * side] = a[::-1]
                    return
                except rasterio.errors.RasterioIOError as error:
                    print(key, attempt, error, flush=True)

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(read, tiles))
        return whole

    ground = mosaic(links("ch.swisstopo.swissalti3d", "_2_2056_5728.tif"))
    top = mosaic(links("ch.swisstopo.swisssurface3d-raster", "_0.5_2056_5728.tif"))
    print("missing", np.isnan(ground).mean(), np.isnan(top).mean(), flush=True)
    cover = np.nan_to_num(np.clip(top - ground, 0, 40))
    ce, cn = (e0 * 1000 + 10 + 20 * np.arange(size * side) - ORIGIN[0]), (n0 * 1000 + 10 + 20 * np.arange(size * side) - ORIGIN[1])

    def onto(field):  # Averages of 3 x 3 points in each cell
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((ce, cn), field.T, bounds_error=False, fill_value=None)
        off = np.array([-20.0, 0.0, 20.0])
        fine = (X[:, None] + off).ravel()
        return f(np.stack(np.meshgrid(fine, fine, indexing="ij"), -1)).reshape(N, 3, N, 3).mean((1, 3))

    from scipy.ndimage import distance_transform_edt

    where = distance_transform_edt(np.isnan(ground), return_distances=False, return_indices=True)
    height, cover = onto(ground[tuple(where)]), onto(cover)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "terrain.npz", height=height, cover=cover)
    print("terrain", height.min(), height.max(), "at the origin", height[N // 2, N // 2], "forest", (cover > 5).mean(), flush=True)


def sun(hour, day=196.0, latitude=0.81838):
    declination = np.arcsin(0.39795 * np.cos(np.radians(0.98563 * (day - 173.0))))
    a = np.radians(15 * (hour - 12))
    sd, cd, sl, cl = np.sin(declination), np.cos(declination), np.sin(latitude), np.cos(latitude)
    return np.array([-cd * np.sin(a), sd * cl - cd * sl * np.cos(a), sd * sl + cd * cl * np.cos(a)])


def heating(height, cover, hour):
    """The sensible heat flux [W/m^2] of each cell: a quarter of the sun's light on a meadow, a third on forest and bare rock, less 30 of the
    ground's own cooling. (Measured at midday in July over alpine valley floors: 100 to 250.)"""
    if hour is None:
        return np.full_like(height, -30.0)
    s = sun(hour)
    gx, gy = np.gradient(height, DX)
    incidence = np.clip((-gx * s[0] - gy * s[1] + s[2]) / np.sqrt(1 + gx**2 + gy**2), 0, None)
    lit = np.ones_like(height, bool)
    from scipy.ndimage import map_coordinates

    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    flat = np.hypot(s[0], s[1])
    for d in np.arange(1, 90) * 0.8:
        there = map_coordinates(height, [i + d * s[0] / flat, j + d * s[1] / flat], order=1, mode="nearest")
        lit &= there < height + d * DX * s[2] / flat + 5
    beam = 1000 * 0.75 ** (1 / max(s[2], 0.05) ** 0.678) * lit * incidence  # Clear sky at 2,000 m (Meinel)
    share = np.where((cover > 5) | (np.hypot(gx, gy) > 1.0), 0.33, 0.25)
    return share * (beam + 90 * s[2]) - 30


def solve(case):
    import numba as nb
    import scipy.fft as fft

    data = np.load(OUT / "terrain.npz")
    height, cover = np.clip(data["height"], 1235, None), data["cover"]
    ### The outer 12 cells lead over to the opposite edge, as the box repeats; there the wind is held to the one above the ridges
    edge = np.minimum(np.arange(N), np.arange(N)[::-1])
    inside = np.clip((edge - 1) / 12, 0, 1)
    inside = inside * inside * (3 - 2 * inside)
    for axis in (0, 1):
        w = inside[:, None] if axis == 0 else inside[None, :]
        height = w * height + (1 - w) * 0.5 * (height + np.flip(height, axis))
    fringe = (1 - np.minimum(inside[:, None], inside[None, :])) / 40.0  # [1/s]

    dz = [14.0] * 26
    while sum(dz) < 4400 - 1230:
        dz.append(min(dz[-1] * 1.08, 110.0))
    dz = np.array(dz)
    zf = 1230 + np.concatenate([[0], np.cumsum(dz)])
    zc = 0.5 * (zf[1:] + zf[:-1])
    nz = len(dz)
    print(case, nz, "levels", flush=True)
    hu, hv = 0.5 * (height + np.roll(height, 1, 0)), 0.5 * (height + np.roll(height, 1, 1))
    gx = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * DX)
    gy = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * DX)
    spread = DX * (np.abs(gx) + np.abs(gy)) + 2.0
    ones = lambda h: np.clip((zf[1:] - h[..., None]) / dz, 0, 1).astype(np.float32)
    au, av = ones(hu), ones(hv)
    aw = np.zeros((N, N, nz + 1), np.float32)
    aw[..., 1:nz] = np.clip((zf[1:nz] - height[..., None]) / spread[..., None] + 0.5, 0, 1)
    for a in (au, av, aw):
        a[:] = np.where(a < 0.15, 0, np.maximum(a, 0.4))  # A sliver of a face would let its air through at any speed
    fluid = (au + np.roll(au, -1, 0) + av + np.roll(av, -1, 1) + aw[..., :-1] + aw[..., 1:]) > 0
    rough = np.where(cover > 5, 1.5, np.where(np.hypot(gx, gy) > 0.8, 0.5, 0.05))
    above = np.clip(zc - height[..., None], 2.0, None).astype(np.float32)
    steep = np.sqrt(1 + gx**2 + gy**2)

    def drag_of(h, z0):  # Over the speed: 1/s per m/s, in the first cell above the ground of a column of faces
        d = zc - h[..., None]
        first = (d < 0.5 * dz + 7.0) & (zf[1:] > h[..., None])
        thick = np.clip(zf[1:] - np.maximum(h[..., None], zf[:-1]), 0.5 * dz, None)
        return (first * (KAPPA / np.log(np.clip(d, 4.0, None) / z0[..., None])) ** 2 / thick * np.minimum(steep, 3)[..., None]).astype(np.float32)

    z0 = np.minimum(rough, 1.2)
    drag_u, drag_v = drag_of(hu, z0), drag_of(hv, z0)
    length = (KAPPA * above / (1 + KAPPA * above / 60.0)).astype(np.float32)
    thermal = case in CIRCULATIONS
    if thermal:
        flux = heating(height, cover, CIRCULATIONS[case])
        first = (zc - height[..., None] < 0.5 * dz + 7.0) & (zf[1:] > height[..., None]) & fluid
        weight = first * dz
        source = (flux[..., None] / 1050.0 * steep[..., None] * first / np.maximum(weight.sum(-1, keepdims=True), 1)).astype(np.float32)
        extra = np.minimum(0.4 * 1.2 * above, 25.0) if flux.mean() > 0 else np.full_like(above, 1.0)
        target = (0.0, 0.0)
    else:
        source, extra = np.zeros_like(au), np.full_like(above, 0.5)
        angle = np.radians(float(case[4:]))
        target = (-U0 * np.sin(angle), -U0 * np.cos(angle))
    extra = extra.astype(np.float32)
    sponge = np.clip((zf - 3500) / 900, 0, 1) ** 2 / 30.0
    J = nb.njit(parallel=True, fastmath=True, cache=False)

    @J
    def viscosity(u, v, w, K):
        for i in nb.prange(N):
            ip, im = (i + 1) % N, i - 1
            for j in range(N):
                jp, jm = (j + 1) % N, j - 1
                for k in range(nz):
                    kp, km = min(k + 1, nz - 1), max(k - 1, 0)
                    h = zc[kp] - zc[km]
                    if above[i, j, k] < 1.2 * dz[k]:  # At the wall: the log law's own shear
                        s = np.sqrt((u[i, j, k] ** 2 + v[i, j, k] ** 2)) / (above[i, j, k] * 2.5)
                    else:
                        uz = (u[i, j, kp] + u[ip, j, kp] - u[i, j, km] - u[ip, j, km]) / (2 * h)
                        vz = (v[i, j, kp] + v[i, jp, kp] - v[i, j, km] - v[i, jp, km]) / (2 * h)
                        uy = (u[i, jp, k] - u[i, jm, k]) / (2 * DX)
                        vx = (v[ip, j, k] - v[im, j, k]) / (2 * DX)
                        wx = (w[ip, j, k] - w[im, j, k]) / (2 * DX)
                        wy = (w[i, jp, k] - w[i, jm, k]) / (2 * DX)
                        ux = (u[ip, j, k] - u[i, j, k]) / DX
                        vy = (v[i, jp, k] - v[i, j, k]) / DX
                        s = np.sqrt((uz + wx) ** 2 + (vz + wy) ** 2 + (uy + vx) ** 2 + 2 * (ux * ux + vy * vy) + 2 * (ux + vy) ** 2)
                    K[i, j, k] = min(length[i, j, k] ** 2 * s, 60.0) + extra[i, j, k]

    @J
    def advance(q, u, v, w, K, open_, di, dj, dk, out):
        """-u.grad q + div(K grad q), q at the lower face of the cell in direction (di, dj, dk). A closed neighbour counts as the point itself.
        Central differences with a fifth of first-order upwinding's diffusion, and with all of it beside the ground."""
        top = nz
        for i in nb.prange(N):
            ip, im = (i + 1) % N, i - 1
            for j in range(N):
                jp, jm = (j + 1) % N, j - 1
                for k in range(1 if dk else 0, top):
                    if open_[i, j, k] == 0:
                        out[i, j, k] = 0
                        continue
                    a, b, c = i - di, j - dj, k - dk
                    if di:
                        U = u[i, j, k]
                    else:
                        U = 0.25 * (u[i, j, k] + u[ip, j, k] + u[i, b, c] + u[ip, b, c])
                    if dj:
                        V = v[i, j, k]
                    else:
                        V = 0.25 * (v[i, j, k] + v[i, jp, k] + v[a, j, c] + v[a, jp, c])
                    if dk:
                        W = w[i, j, k]
                    else:
                        W = 0.25 * (w[i, j, k] + w[i, j, k + 1] + w[a, b, k] + w[a, b, k + 1])
                    nu = 0.5 * (K[i, j, k] + K[a, b, c])
                    f = q[i, j, k]
                    e_ = q[ip, j, k] if open_[ip, j, k] > 0 else f
                    w_ = q[im, j, k] if open_[im, j, k] > 0 else f
                    n_ = q[i, jp, k] if open_[i, jp, k] > 0 else f
                    s_ = q[i, jm, k] if open_[i, jm, k] > 0 else f
                    beside = open_[ip, j, k] == 0 or open_[im, j, k] == 0 or open_[i, jp, k] == 0 or open_[i, jm, k] == 0 or (k > 0 and open_[i, j, k - 1] == 0)
                    up_ = 0.5 if beside else 0.1
                    r = -U * (e_ - w_) / (2 * DX) + (nu + up_ * abs(U) * DX) * (e_ + w_ - 2 * f) / DX**2
                    r += -V * (n_ - s_) / (2 * DX) + (nu + up_ * abs(V) * DX) * (n_ + s_ - 2 * f) / DX**2
                    last = nz if dk else nz - 1
                    t_ = q[i, j, k + 1] if k < last and (k + 1 == nz or open_[i, j, k + 1] > 0) else f
                    b_ = q[i, j, k - 1] if k > 0 and open_[i, j, k - 1] > 0 else f
                    if dk:
                        hu_, hd, hm = dz[k], dz[k - 1], 0.5 * (dz[k] + dz[k - 1])
                        Ku, Kd = K[i, j, k], K[i, j, k - 1]
                    else:
                        hu_ = zc[k + 1] - zc[k] if k < nz - 1 else dz[k]
                        hd = zc[k] - zc[k - 1] if k > 0 else dz[k]
                        hm = dz[k]
                        Ku = 0.5 * (nu + 0.5 * (K[i, j, min(k + 1, nz - 1)] + K[a, b, min(k + 1, nz - 1)]))
                        Kd = 0.5 * (nu + 0.5 * (K[i, j, max(k - 1, 0)] + K[a, b, max(k - 1, 0)]))
                    r += -W * (t_ - b_) / (hu_ + hd)
                    e = up_ * abs(W) * hm
                    r += ((Ku + e) * (t_ - f) / hu_ - (Kd + e) * (f - b_) / hd) / hm
                    out[i, j, k] = r

    @J
    def divergence(u, v, w, out):
        for i in nb.prange(N):
            ip = (i + 1) % N
            for j in range(N):
                jp = (j + 1) % N
                for k in range(nz):
                    out[i, j, k] = ((au[ip, j, k] * u[ip, j, k] - au[i, j, k] * u[i, j, k] + av[i, jp, k] * v[i, jp, k] - av[i, j, k] * v[i, j, k]) * dz[k] / DX
                                    + aw[i, j, k + 1] * w[i, j, k + 1] - aw[i, j, k] * w[i, j, k])

    @J
    def apply(p, out):  # Minus the divergence of the open gradient, times dz: symmetric
        for i in nb.prange(N):
            ip, im = (i + 1) % N, i - 1
            for j in range(N):
                jp, jm = (j + 1) % N, j - 1
                for k in range(nz):
                    f = p[i, j, k]
                    r = (au[ip, j, k] * (f - p[ip, j, k]) + au[i, j, k] * (f - p[im, j, k]) + av[i, jp, k] * (f - p[i, jp, k]) + av[i, j, k] * (f - p[i, jm, k])) * dz[k] / DX**2
                    if k < nz - 1:
                        r += aw[i, j, k + 1] * (f - p[i, j, k + 1]) / (zc[k + 1] - zc[k])
                    if k > 0:
                        r += aw[i, j, k] * (f - p[i, j, k - 1]) / (zc[k] - zc[k - 1])
                    out[i, j, k] = r

    @J
    def project(p, u, v, w, dt):
        for i in nb.prange(N):
            for j in range(N):
                for k in range(nz):
                    u[i, j, k] = u[i, j, k] - dt * (p[i, j, k] - p[i - 1, j, k]) / DX if au[i, j, k] > 0 else 0
                    v[i, j, k] = v[i, j, k] - dt * (p[i, j, k] - p[i, j - 1, k]) / DX if av[i, j, k] > 0 else 0
                    if k > 0:
                        w[i, j, k] = w[i, j, k] - dt * (p[i, j, k] - p[i, j, k - 1]) / (zc[k] - zc[k - 1]) if aw[i, j, k] > 0 else 0

    ### The preconditioner: the same problem without ground, by Fourier in x and y and elimination in z
    m = np.arange(N)
    lam = (2 - 2 * np.cos(2 * np.pi * m / N)) / DX**2
    lam = lam[:, None] + lam[None, : N // 2 + 1]
    up = np.concatenate([1 / np.diff(zc), [0]])
    down = np.concatenate([[0], 1 / np.diff(zc)])
    diag = lam[..., None] * dz + up + down + 1e-7
    cp = np.zeros_like(diag)
    den = np.zeros_like(diag)
    den[..., 0] = diag[..., 0]
    for k in range(1, nz):
        cp[..., k - 1] = -up[k - 1] / den[..., k - 1]
        den[..., k] = diag[..., k] + down[k] * cp[..., k - 1]
    inverse = 1 / den

    @J
    def eliminate(s):
        for i in nb.prange(N):
            for j in range(N // 2 + 1):
                s[i, j, 0] *= inverse[i, j, 0]
                for k in range(1, nz):
                    s[i, j, k] = (s[i, j, k] + down[k] * s[i, j, k - 1]) * inverse[i, j, k]
                for k in range(nz - 2, -1, -1):
                    s[i, j, k] -= cp[i, j, k] * s[i, j, k + 1]

    workers = nb.get_num_threads()

    def precondition(r):
        s = fft.rfft2(r, axes=(0, 1), workers=workers)
        eliminate(s)
        return fft.irfft2(s, s=(N, N), axes=(0, 1), workers=workers).astype(np.float32) * fluid

    p = np.zeros((N, N, nz), np.float32)
    Ap = np.zeros_like(p)

    def pressure(rhs, steps):
        nonlocal p
        apply(p, Ap)
        r = (rhs - Ap) * fluid
        z = precondition(r)
        d = z.copy()
        rz = float(np.vdot(r, z))
        for _ in range(steps):
            apply(d, Ap)
            a = rz / max(float(np.vdot(d, Ap)), 1e-30)
            p += a * d
            r -= a * Ap
            z = precondition(r)
            new = float(np.vdot(r, z))
            d = z + new / max(rz, 1e-30) * d
            rz = new
        return float(np.abs(r).max())

    blank = lambda extra_=0: np.zeros((N, N, nz + extra_), np.float32)
    u, v, w, theta = blank(), blank(), blank(1), blank()
    u[:], v[:] = target[0] * (au > 0), target[1] * (av > 0)
    K = blank()
    now, before = [blank(), blank(), blank(1), blank()], [blank(), blank(), blank(1), blank()]
    div = blank()
    openc = fluid.astype(np.float32)
    end = 5400.0 if thermal else 7200.0
    start = end - 1800.0  # The mean is taken from here on
    mean = [blank(), blank(), blank(1)]
    t = weight_ = 0.0
    n = 0
    dt = 1.0
    fr = fringe[..., None].astype(np.float32)
    while t < end:
        if n % 10 == 0:
            fast = max(float(np.abs(u).max()) / DX + float((np.abs(w[..., 1:]) / dz).max()), 1e-3)
            dt = min(0.35 / fast, 0.12 * 14**2 / float(K[..., :26].max() + 1e-3), 2.5)
        viscosity(u, v, w, K)
        now, before = before, now
        advance(u, u, v, w, K, au, 1, 0, 0, now[0])
        advance(v, u, v, w, K, av, 0, 1, 0, now[1])
        advance(w, u, v, w, K, aw, 0, 0, 1, now[2])
        if thermal:
            advance(theta, u, v, w, K, openc, 0, 0, 0, now[3])
            now[3] += source - LAPSE * 0.5 * (w[..., 1:] + w[..., :-1])
            now[2][..., 1:nz] += G / THETA * 0.5 * (theta[..., 1:] + theta[..., :-1]) * (aw[..., 1:nz] > 0)
        a, b = (1.5, -0.5) if n else (1.0, 0.0)
        speed_u = np.abs(u) + np.abs(np.roll(v, 1, 0)) * 0.7
        speed_v = np.abs(v) + np.abs(np.roll(u, 1, 1)) * 0.7
        u += dt * (a * now[0] + b * before[0])
        v += dt * (a * now[1] + b * before[1])
        w += dt * (a * now[2] + b * before[2])
        u = (u + dt * fr * target[0]) / (1 + dt * (fr + drag_u * speed_u))
        v = (v + dt * fr * target[1]) / (1 + dt * (fr + drag_v * speed_v))
        w /= 1 + dt * (fr + sponge.astype(np.float32))
        if thermal:
            theta += dt * (a * now[3] + b * before[3])
            theta /= 1 + dt * (fr + sponge[1:].astype(np.float32))
            theta *= fluid
        u *= au > 0
        v *= av > 0
        w *= aw > 0
        for q in (u, v, w):
            np.clip(q, -20, 20, out=q)  # Never in the steady state: only while it starts
        divergence(u, v, w, div)
        left = pressure(-div / dt, 60 if n < 3 else 5)
        project(p, u, v, w, dt)
        if t > start:
            for m_, q in zip(mean, (u, v, w)):
                m_ += dt * q
            weight_ += dt
        t += dt
        n += 1
        if n % 200 == 0:
            i = N // 2
            k = int(np.searchsorted(zc, height[i, i] + 15))
            print(f"{case} t={t:.0f} dt={dt:.2f} div={left * dt / 14:.1e}/s meadow {u[i, i, k]:.2f} {v[i, i, k]:.2f} {w[i, i, k]:.2f} max {np.abs(u).max():.1f} {np.abs(v).max():.1f} {np.abs(w).max():.1f}", flush=True)
            if not np.isfinite(u).all():
                sys.exit(f"{case} diverged")
    u, v, w = (m_ / weight_ for m_ in mean)

    ### Onto heights over the ground, at the middle of the cells: between the open cells only, and below the lowest of them by the log law
    cells = [0.5 * (u + np.roll(u, -1, 0)), 0.5 * (v + np.roll(v, -1, 1)), 0.5 * (w[..., 1:] + w[..., :-1])]
    both = [(au > 0) & (np.roll(au, -1, 0) > 0), (av > 0) & (np.roll(av, -1, 1) > 0), fluid]
    saved = np.zeros((3, len(LEVELS), N, N), np.float32)
    for i in range(N):
        for j in range(N):
            for c in range(3):
                ok = both[c][i, j] & (zc > height[i, j] + 5)
                d = zc[ok] - height[i, j]
                saved[c, :, i, j] = np.interp(LEVELS, d, cells[c][i, j][ok])
                low = np.array(LEVELS) < d[0]
                if c < 2:
                    saved[c, low, i, j] *= np.log(np.array(LEVELS)[low] / z0[i, j]) / np.log(d[0] / z0[i, j])
    from scipy.ndimage import gaussian_filter

    saved = gaussian_filter(saved, (0, 0, 0.6, 0.6), mode="nearest")
    np.savez_compressed(OUT / f"{case}.npz", field=saved[:, :, INNER, INNER], height=height[INNER, INNER], cover=cover[INNER, INNER],
                        flux=flux[INNER, INNER] if thermal else 0)
    print(case, "done", n, "steps; at the meadow, by height:", saved[:, :, N // 2, N // 2].round(2).tolist(), flush=True)


def pack():
    """`air-wind.bin.gz`: a head of 8 numbers (f32: how many points a side, the first point's x and y, their distance, how many levels, how many cases,
    the unit of the i16s of the winds and of the circulations [m/s]), the levels (f32), and for each case u, v, w (i16), each level by level, and in them row by row from the south-west."""
    import gzip
    import os

    n = INNER.stop - INNER.start
    units = 0.004, 0.02  # Of the wind above the ridges; and [m/s]
    out = np.array([n, X[INNER.start], X[INNER.start], DX, len(LEVELS), len(WINDS) + len(CIRCULATIONS), *units], "<f4").tobytes() + np.array(LEVELS, "<f4").tobytes()
    for case in [*WINDS, *CIRCULATIONS]:
        f = np.load(OUT / f"{case}.npz")["field"].transpose(0, 1, 3, 2)  # Rows of x
        f = f / U0 / units[0] if case in WINDS else f / units[1]
        out += np.clip(np.rint(f), -32000, 32000).astype("<i2").tobytes()
    path = Path(__file__).parents[1] / "assets" / "air-wind.bin.gz"
    part = path.with_name(".air-wind.part")
    part.write_bytes(gzip.compress(out, 9))
    os.replace(part, path)
    print(path, path.stat().st_size / 1e6, "MB, unzipped", len(out) / 1e6)


if __name__ == "__main__":
    {"terrain": terrain, "pack": pack}.get(sys.argv[1], lambda: solve(sys.argv[1]))()
