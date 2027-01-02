"""
The structure of Feather, sized inside the optimization, and the wing's shape in flight.

Each member is as big as the requirement that governs it demands, and no smaller than the thinnest
stock sold (`feather.hardware`). At the small end of the design space the members sit at their stock
limits, and the structure scales with the geometry alone; at the large end, strength, stiffness or
aeroelastic stability take over. The wing bends and twists under its loads, and the aerodynamics see
the wing so deformed (`flexed_wing`).

Every function works with numbers and with optimization variables, as `feather.geometry` does.

Requirements, from CS-22, the European rules for sailplanes, by analogy [CS22]:
- Strength: the limit load factor 5.3 (Utility category, CS 22.337) up to the manoeuvring speed,
  which is about the fastest speed of the flight envelope (twice the min-sink speed,
  `design.Settings.speed_ratios`); ultimate loads are 1.5 times the limit loads (CS 22.303).
- Aeroelastic stability: no divergence of the wing, and no divergence or control reversal of the
  tail panels, up to 1.2 times the design dive speed V_D (CS 22.629), with V_D from CS 22.335(f).
- Static stability up to V_D, with the tail boom's flex.

Strip theory throughout: each station of the wing carries its own load, and twists about its elastic axis: of the
constructions A and A', the shear center of the D-box (`constructions.nose_cell`), and with the trailing-edge strip, which the
film drives (`flexibility`); of the others, the spar, which is straight (`geometry.spar_x`), at the same fraction of every
chord. The spar's sweep counts in the twist of A and A', and in every wing's divergence.
The lift is spread along the span as Schrenk's approximation says, for the torque with what the twist moves of it
(`torque`), and the sections' pitching moment comes from NeuralFoil.

    [CS22] EASA, CS-22, "Sailplanes and Powered Sailplanes", Amendment 3, 2021.
"""

import contextlib

import aerosandbox.numpy as np
from scipy.optimize import brentq

from feather import geometry as geo
from feather import hardware as hw

N_LIMIT = 5.3
FACTOR_OF_SAFETY = 1.5
N_ULTIMATE = FACTOR_OF_SAFETY * N_LIMIT
AEROELASTIC_MARGIN = 1.2  # On V_D [CS 22.629]
# How far above the speed required `divergence_margin` holds the wing: it reads above the vortex lattice
# (`analysis.structures.wing_aeroelasticity`), by 0.4% to 3.6% on six of round 17's wings, but by 9% on a washed-out one. So it is no
# bound: check each final design by the vortex lattice
DIVERGENCE_SPEED_RATIO = 1.03
# What a wing may turn out to be: a quarter softer balsa, along its grain and in shear, and the lift 3% of the chord farther ahead, as far as the page's own static margin moves from speed to
# speed (judged). Both at once it must not twist off before V_D, and the speed never to exceed is that of this case over `AEROELASTIC_MARGIN`
BAD_CASE = dict(balsa=0.75, lift_ahead=0.03)
RHO = 1.225  # Sea-level air [kg/m^3]
# The spar of an optimized wing runs from the root to this fraction of the half-span, where the wing is
# still deep enough for the thinnest tube; beyond, the wing's own structure carries the little moment left.
SPAR_END = 0.9


def dive_speed(mass, wing_area, CD_min):
    """
    The design dive speed V_D [m/s] of CS 22.335(f): 18 (W/S)^(1/3) (1 / C_D,min)^(1/3) km/h, with
    the wing loading W/S in daN/m^2.
    """
    wing_loading = mass * hw.g / wing_area / 10
    return 18 / 3.6 * (wing_loading / CD_min) ** (1 / 3)


def helmbold(aspect_ratio):
    """The lift slope of a wing [1/rad] of this aspect ratio, by Helmbold's formula."""
    return 2 * np.pi * aspect_ratio / (2 + (aspect_ratio**2 + 4) ** 0.5)


##### Integration along the span (on the wing's stations, in eta = y / half-span)


def _cumulative_matrices(eta):
    """
    Matrices of the trapezoidal rule: (from_tip @ f)[i] is the integral of f from eta[i] to the tip,
    and (from_root @ f)[i] the integral from the root to eta[i], both over eta.
    """
    eta = np.array(eta, dtype=float)
    n = len(eta)
    from_tip = np.zeros((n, n))
    from_root = np.zeros((n, n))
    for k in range(n - 1):
        h = (eta[k + 1] - eta[k]) / 2
        from_tip[: k + 1, k] += h
        from_tip[: k + 1, k + 1] += h
        from_root[k + 1 :, k] += h
        from_root[k + 1 :, k + 1] += h
    return from_tip, from_root


def _trapezoid(f, x):
    return np.sum((f[1:] + f[:-1]) / 2 * (x[1:] - x[:-1]))


##### Sections


def airfoil_section(airfoil, x_spar, n_points: int = 41) -> dict:
    """
    Section properties of the wing airfoil at unit chord (scale lengths by the chord c):

    - of the solid section: 'area' (c^2), 'x_centroid' and 'z_centroid' (c), 'I' (about its
      horizontal centroidal axis, c^4), 'J' (St. Venant's torsion constant of a thin solid section,
      (1/3) of the integral of t^3 dx [Roark, Table 10.1], c^4) and 'z_max' (its farthest fibre from
      that axis, c);
    - of a thin shell over both surfaces: 'perimeter' and its 'perimeter_x_centroid' (c);
    - of the nose cell, closed by a straight web at `x_spar`: 'cell_area' (c^2), 'cell_perimeter'
      (the surfaces' arc plus the web, c), 'cell_I' (the integral of z^2 ds over them, about the
      solid section's centroid, c^3; times a sheet's thickness, its second moment) and
      'cell_x_centroid' (c). As a closed cell of sheet of thickness t and shear modulus G, its
      torsional stiffness is Bredt and Batho's, GJ = 4 area^2 G t / perimeter;
    - 'nose_radius': the upper surface's radius of curvature between the leading edge and `x_spar`, from
      its sag at mid-panel, as of a circular arc (c);
    - 'depth': the thickness at `x_spar` (c).
    """
    x = np.cosspace(0, 1, n_points)
    upper = airfoil.upper_coordinates(x)[:, 1]
    lower = airfoil.lower_coordinates(x)[:, 1]
    t = upper - lower
    area = _trapezoid(t, x)
    x_centroid = _trapezoid(t * x, x) / area
    z_c = _trapezoid((upper**2 - lower**2) / 2, x) / area
    fibres = np.concatenate([upper - z_c, z_c - lower])
    # A smooth maximum, within 2% of the largest; shifted to typical values, so that no exponential underflows
    z_max = 3e-4 * np.log(np.sum(np.exp((fibres - 0.03) / 3e-4))) + 0.03
    dx = x[1:] - x[:-1]
    ds_upper = (dx**2 + (upper[1:] - upper[:-1]) ** 2) ** 0.5
    ds_lower = (dx**2 + (lower[1:] - lower[:-1]) ** 2) ** 0.5
    x_mid = (x[1:] + x[:-1]) / 2
    perimeter = np.sum(ds_upper + ds_lower)

    # The leading edge's point a constant: sqrt(x) in Kulfan's class function has no derivative in x_spar at 0
    xc = np.concatenate([np.zeros(1), x_spar * np.cosspace(0, 1, 25)[1:]])
    cu = airfoil.upper_coordinates(xc)[:, 1]
    cl = airfoil.lower_coordinates(xc)[:, 1]
    dxc = xc[1:] - xc[:-1]
    dsu = (dxc**2 + (cu[1:] - cu[:-1]) ** 2) ** 0.5
    dsl = (dxc**2 + (cl[1:] - cl[:-1]) ** 2) ** 0.5
    zu = (cu[1:] + cu[:-1]) / 2 - z_c
    zl = (cl[1:] + cl[:-1]) / 2 - z_c
    web = cu[-1] - cl[-1]
    arc = np.sum(dsu + dsl)
    sag = airfoil.upper_coordinates(np.array([x_spar / 2]))[0, 1] - (cu[0] + cu[-1]) / 2
    return dict(
        area=area,
        x_centroid=x_centroid,
        z_centroid=z_c,
        I=_trapezoid(((upper - z_c) ** 3 - (lower - z_c) ** 3) / 3, x),
        J=_trapezoid(t**3, x) / 3,
        z_max=z_max,
        perimeter=perimeter,
        perimeter_x_centroid=np.sum(x_mid * (ds_upper + ds_lower)) / perimeter,
        cell_area=_trapezoid(cu - cl, xc),
        cell_perimeter=arc + web,
        cell_I=np.sum(zu**2 * dsu + zl**2 * dsl) + ((cu[-1] - z_c) ** 3 - (cl[-1] - z_c) ** 3) / 3,
        cell_x_centroid=(np.sum((xc[1:] + xc[:-1]) / 2 * (dsu + dsl)) + x_spar * web) / (arc + web),
        nose_radius=x_spar**2 / (8 * np.fmax(sag, 1e-4)),
        depth=web,
    )


def spar_tube(outer_diameter):
    """
    The spar tube at each station: pultruded carbon, its wall a quarter of its diameter up to
    `hardware.spar_wall`, as stock tubes are. Returns 'I' [m^4], 'area' [m^2], 'EI', 'GJ' [N m^2] and
    'mass_per_length' [kg/m]. GJ is that of a unidirectional tube, with the matrix-dominated shear
    modulus G12 [hardware].
    """
    D = outer_diameter if np.is_symbolic(outer_diameter) else np.array(outer_diameter, dtype=float)
    wall = -2e-5 * np.log(np.exp(-hw.spar_wall / 2e-5) + np.exp(-D / 4 / 2e-5))  # A smooth min
    d = D - 2 * wall
    I = np.pi / 64 * (D**4 - d**4)
    area = np.pi / 4 * (D**2 - d**2)
    return dict(
        I=I,
        area=area,
        EI=hw.spar_youngs_modulus * I,
        GJ=hw.spar_shear_modulus * 2 * I,
        mass_per_length=hw.spar_density * area,
    )


def sheet_buckling_stress(thickness, width, radius=np.inf):
    """
    The stress [Pa] at which a long panel of balsa sheet, its grain along the load, its long edges
    simply supported `width` apart and curved to `radius` across them, buckles. As Bruhn ("Analysis and
    Design of Flight Vehicle Structures", C9) estimates a curved panel: the flat panel's stress plus 0.3
    times the classical cylinder's, which allows for imperfections:

    - the flat, orthotropic plate's: pi^2 t^2 / (6 b^2) (sqrt(E_L E_T) + 2 G_LT) (Timoshenko and Gere,
      "Theory of Elastic Stability", Sec. 9.11, with the Poisson terms left out);
    - the orthotropic cylinder's: (t / R) sqrt(E_L E_T / 3).

    E_T / E_L = 0.015, the Wood Handbook's ratio for balsa (from memory: its Table 5-1 could not be
    fetched). On a D-tube's nose (b^2 / (R t) of 15 to 55) the curvature raises the stress 2 to 4 times:
    flat, the 2026 design's D-tube would buckle at 0.36 g, though the wing's 1 g stiffness counts it.
    """
    E_L = hw.balsa_youngs_modulus
    E_T = 0.015 * E_L
    flat = np.pi**2 * thickness**2 / (6 * width**2) * ((E_L * E_T) ** 0.5 + 2 * hw.balsa_shear_modulus)
    return flat + 0.3 * thickness / radius * (E_L * E_T / 3) ** 0.5


def wing(params: dict) -> dict:
    """
    The right half of the wing at its stations (`geometry.wing_stations`, root to tip), built as
    params["wing_construction"] says (`hardware.WING_CONSTRUCTIONS`), with a carbon spar of outer
    diameter params["spar_diameters"] at each station, at params["spar_x_over_c"] of the chord (zero
    where there is none; an optimized spar ends at `SPAR_END`):

    - "cast_foam", "foam_core" and "xps_core": a solid section of foam (cast foam, or EPS or XPS under tissue with a balsa
      trailing edge). The foam and the spar share the bending moment in proportion to their EI.
    - "built_up": a nose cell of balsa sheet, params["dtube_thickness"] thick, closed by a web at the
      spar (the D-tube), with balsa ribs and strips, under Polyspan. Where the wing is deep, its sheet
      buckles between the leading edge and the spar below the ultimate load (2026: 1.6 g at the root), so there
      the spar alone carries the ultimate bending moment, though the D-tube stiffens the wing at 1 g;
      beyond the spar, the D-tube carries it, up to its buckling stress (`sheet_buckling_stress`).

    The covering's own stiffness is left out (no source gives tissue's or film's on a frame, and film
    on an open frame carries shear only in tension [hardware: MMM]).

    Returns a dict: arrays 'eta', 'y' (along the surface) [m], 'chord' [m], 'twists' (built in) [deg], 'EI',
    'GJ' [N m^2] of the whole section, 'wing_sweep' [deg], 'spar_x_over_c' (a number), 'spar' (`spar_tube`), 'has_spar' (numbers: 1 where the spar runs, else 0), 'EI_shared'
    [N m^2] (of the structure that shares the ultimate bending moment with the spar), 'E' and 'strength'
    (of that structure's material [Pa]), 'shares' (numbers: 1 where it shares), 'z_max' [m], 'depth' (at
    the spar) [m], 'cover' (the material needed between the spar and the surface) [m], and 'parts': for
    each part of the wing, its mass per length [kg/m] and chordwise centroid [-] at each station.
    """
    construction = params["wing_construction"]
    eta = geo.wing_stations(params)
    half_span = params["span"] / 2
    chord = geo.wing_chords(params)
    f = params["spar_x_over_c"]
    s = geo.per_station(lambda airfoil: airfoil_section(airfoil, f), geo.wing_airfoil_at(params, eta))  # At each station
    spar_diameters = params["spar_diameters"]
    if not np.is_symbolic(spar_diameters):
        spar_diameters = np.array(spar_diameters, dtype=float)
    spar = spar_tube(spar_diameters)
    ones = np.ones(len(eta))
    has_spar = (eta <= SPAR_END + 1e-9) * 1.0
    parts = dict(wing_spar=(spar["mass_per_length"], f * ones))

    if construction in ("cast_foam", "foam_core", "xps_core"):
        density = params["foam_density"]
        if construction == "cast_foam":
            G, strength = hw.foam_shear_modulus, hw.foam_compressive_strength
        else:
            if construction == "foam_core":
                G, strength = hw.eps_shear_modulus(density), hw.eps_compressive_strength(density)
            else:
                G, strength = hw.xps_shear_modulus, hw.xps_compressive_strength
            parts["wing_covering"] = (
                hw.tissue_areal_density * s["perimeter"] * chord,
                s["perimeter_x_centroid"] * ones,
            )
            parts["wing_trailing_edge"] = (hw.balsa_density * hw.trailing_edge_strip_area * ones, 0.97 * ones)
        E = 2 * G * (1 + 0.3)  # Isotropic foam, Poisson's ratio 0.3
        EI_own = E * s["I"] * chord**4
        shares = ones
        strength = strength * ones
        GJ_own = G * s["J"] * chord**4
        parts["wing_core"] = (density * s["area"] * chord**2, s["x_centroid"] * ones)
        cover = hw.spar_foam_cover * ones
    elif construction == "built_up":
        t = params["dtube_thickness"]
        E = hw.balsa_youngs_modulus
        strength = sheet_buckling_stress(t, f * chord, s["nose_radius"] * chord)
        EI_own = E * t * s["cell_I"] * chord**3
        shares = 1 - has_spar
        GJ_own = 4 * (s["cell_area"] * chord**2) ** 2 * hw.balsa_shear_modulus * t / (s["cell_perimeter"] * chord)
        parts.update(
            wing_dtube=(hw.balsa_density * t * s["cell_perimeter"] * chord, s["cell_x_centroid"] * ones),
            wing_ribs=(hw.balsa_density * hw.rib_thickness / hw.rib_spacing * s["area"] * chord**2, s["x_centroid"] * ones),
            wing_leading_edge=(hw.balsa_density * hw.leading_edge_strip_area * ones, 0.01 * ones),
            wing_trailing_edge=(hw.balsa_density * hw.trailing_edge_strip_area * ones, 0.97 * ones),
            wing_covering=(hw.built_up_covering_areal_density * s["perimeter"] * chord, s["perimeter_x_centroid"] * ones),
        )
        cover = t * ones
    else:
        raise ValueError(f"Unknown wing construction {construction!r}")

    return dict(
        eta=eta,
        spar_x_over_c=f,
        y=eta * half_span,
        half_span=half_span,
        chord=chord,
        twists=geo.wing_twists(params),
        wing_sweep=params.get("wing_sweep", 0.0),
        spar_diameters=spar_diameters,
        EI=EI_own + spar["EI"],
        GJ=GJ_own + spar["GJ"],
        spar=spar,
        has_spar=has_spar,
        EI_shared=shares * EI_own,
        E=E,
        strength=strength,
        shares=shares,
        z_max=s["z_max"] * chord,
        depth=s["depth"] * chord,
        cover=cover,
        section=s,
        parts=parts,
    )


def mass_per_length(ws: dict):
    """Of the whole half wing at each station [kg/m], and its chordwise centroid [-]."""
    mass = sum(m for m, _ in ws["parts"].values())
    x = sum(m * x for m, x in ws["parts"].values()) / mass
    return mass, x


##### Loads and deformation


def lift_per_length(ws: dict, lift):
    """
    The lift per unit span [N/m] at the stations of a wing that carries `lift` [N] (both halves), by
    Schrenk's approximation: the mean of an elliptic distribution and one proportional to the chord.
    """
    eta, chord = ws["eta"], ws["chord"]
    shape = (4 / np.pi) * (1 - eta**2 + 1e-12) ** 0.5 + chord / _trapezoid(chord, eta)
    shape = shape / _trapezoid(shape, eta)  # Integrates to 1 over eta, here as in the continuum
    return lift / 2 * shape / ws["half_span"]


def bending_moment(ws: dict, load):
    """The bending moment [N m] at the stations of the half wing, cantilevered at the root, under a net
    load `load` [N/m] at the stations (lift less inertia). On a swept spar (ws["spar_length_factor"], 1 / cos of its
    sweep, from `constructions.wing_structure`), each load's arm about the spar's own axis is its distance along the
    spar, that factor times its spanwise distance; the shear is the same."""
    from_tip, _ = _cumulative_matrices(ws["eta"])
    L = ws["half_span"]
    shear = L * np.dot(from_tip, load)
    return ws.get("spar_length_factor", 1.0) * L * np.dot(from_tip, shear)


def deflection(ws: dict, moment, strip_force=None):
    """The deflection [m] normal to the wing at the stations, under the bending moment `moment`, and of a wing whose trailing-edge
    strip takes part of it, under the `strip_force` that goes with it."""
    _, from_root = _cumulative_matrices(ws["eta"])
    L = ws["half_span"]
    curvature = moment / ws["EI"]
    if strip_force is not None:
        curvature = curvature + ws["section"]["cell"]["strip_bending"] * strip_force
    slope = L * np.dot(from_root, curvature)
    return L * np.dot(from_root, slope)


def flexibility(ws: dict) -> dict:
    """
    How a half wing of construction A or A' bends and twists: matrices that take a load per unit span [N/m] at the D-box's shear center ('..._load'), or a
    nose-up torque per unit span [N m/m] ('..._torque'), at the stations, to what they make there, the root clamped: 'twist' [rad, nose-up, in the
    flow's direction], the D-box's own torque 'cell' [N m], and the trailing-edge strip's force 'strip' [N, in tension].

    The strip is a flange, and the taut film its shear web: it lies low and far aft, so that a bent wing pulls it, and its force twists the D-box as it
    grows (`constructions.nose_cell`). The film's shear is soft, so the force does not follow the sections' strains: a strip of EA on a film L deep would
    take (EA L / (G t))^(1/2), more than a half wing, to do so. Hence one unknown along the span, by the least complementary energy of D-box, strip and film,

        integral of N^2 (1 / EA + a) / 2 + b M N + s N'^2 / 2 + (T - w N')^2 / (2 GJ),

    with no force at the tip, and no slip at the plane of symmetry, where the halves' strips and root ribs are glued to each other. The matrix is positive
    definite and depends on the wing alone. The film stays taut: its shear flow in flight at 1 g is a fifth of its tension. Once it goes slack, the strip drops out,
    and the wing then washes out with lift. So it does with the halves' aft sections apart (`constructions.Settings.te_joined`): the strip's force is then
    nothing at the center too. Do not trust `divergence_margin` there: it finds no divergence where finite elements of the walls, whose D-box also warps by itself, find
    it at 14 to 80 m/s on three wings. And the film has to end free with the strip: glued to root ribs that are glued to each other, it holds the strip's end.
    """
    cell, eta, L = ws["section"]["cell"], np.array(ws["eta"], dtype=float), ws["half_span"]
    te = hw.cap_stocks[ws["settings"].te_strip]
    n = len(eta)
    from_tip, from_root = _cumulative_matrices(eta)
    step = np.diff(eta)
    weight = np.concatenate([step, np.zeros(1)]) / 2 + np.concatenate([np.zeros(1), step]) / 2
    rise = np.eye(n)[1:] - np.eye(n)[:-1]  # Of a quantity over each bay
    mean = (np.eye(n)[1:] + np.eye(n)[:-1]) / 2
    along = np.tril(np.ones((n, n - 1)), -1)  # Sums the bays from the root to each station
    bays = np.stack([(eta[1:] - eta[:-1] > 0) * (mean[:, k] > 0) for k in range(n)], axis=1) * 1.0
    to_stations = bays.T / np.sum(bays.T, axis=1)[:, None]

    compliance, warping = np.dot(mean, 1 / ws["GJ"]), np.dot(mean, cell["strip_warping"])
    coupling = compliance * warping
    torque = L * from_tip
    moment = ws["spar_length_factor"] * L**2 * np.dot(from_tip, from_tip)
    stiffness = L * np.diag(weight * (1 / (hw.carbon_youngs_modulus * te["area"]) + cell["strip_own"])) + np.dot(
        rise.T, np.dot(np.diag((np.dot(mean, cell["strip_slip"]) + coupling * warping) / (L * step)), rise))
    first = 0 if ws["settings"].te_joined else 1
    free = slice(first, n - 1)  # No force at the tip

    def strip(right):  # The force [N] for each column of the energy's linear part
        return np.concatenate([*([np.zeros((1, n))] * first), np.linalg.solve(stiffness[free, free], right[free, :]), np.zeros((1, n))], axis=0)

    N_load = strip(-np.dot(np.diag(L * weight * cell["strip_bending"]), moment))
    N_torque = strip(np.dot(rise.T, np.dot(np.diag(coupling), np.dot(mean, torque))))
    wash = np.sind(ws["wing_sweep"]) * L * from_root

    def twist_by(N, T):
        return np.dot(L * from_root, np.dot(np.diag(1 / ws["GJ"]), T)) - np.dot(along, np.dot(np.diag(coupling), np.dot(rise, N)))

    def cell_torque(N, T):
        return T - np.dot(to_stations, np.dot(np.diag(warping / (L * step)), np.dot(rise, N)))

    return dict(
        strip_load=N_load, strip_torque=N_torque,
        twist_load=twist_by(N_load, 0 * torque) - np.dot(wash, np.dot(np.diag(1 / ws["EI"]), moment) + np.dot(np.diag(cell["strip_bending"]), N_load)),
        twist_torque=twist_by(N_torque, torque) - np.dot(wash, np.dot(np.diag(cell["strip_bending"]), N_torque)),
        cell_load=cell_torque(N_load, 0 * torque), cell_torque=cell_torque(N_torque, torque),
    )


def _flexibility_of(ws: dict) -> dict:
    """`flexibility`, kept in `ws` for as long as its stiffnesses are the same."""
    if "_flexibility" not in ws or any(ws["_flexibility"][k] is not ws[k] for k in ("EI", "GJ", "section")):
        ws["_flexibility"] = dict(flexibility(ws), EI=ws["EI"], GJ=ws["GJ"], section=ws["section"])
    return ws["_flexibility"]


def strip_force(ws: dict, load):
    """The force [N, in tension] in the trailing-edge strip of a wing of construction A or A' that bends under `load` [N/m] (`flexibility`); None for the others."""
    return np.dot(_flexibility_of(ws)["strip_load"], load) if "shear_center_x_over_c" in ws else None


def _twist_per_lift(ws: dict):
    """The elastic twist [rad] at the stations per lift per unit span [N/m] at their quarter chords, of a wing of construction A or A'."""
    flex = _flexibility_of(ws)
    return flex["twist_load"] + np.dot(flex["twist_torque"], np.diag((ws["shear_center_x_over_c"] - 0.25) * ws["chord"]))


def _flight_loads(ws: dict, dynamic_pressure, Cm, lift, load_factor, lift_slope) -> tuple:
    """Of a wing of construction A or A', per unit span at the stations: the load [N/m] and the torque about the D-box's shear center [N m/m], as `torque` says."""
    flex, c, axis = _flexibility_of(ws), ws["chord"], ws["shear_center_x_over_c"]
    mass, x_cg = mass_per_length(ws)
    per_lift, weight = _twist_per_lift(ws), load_factor * hw.g * mass
    spread = lift_per_length(ws, lift)
    couple = dynamic_pressure * c**2 * Cm + weight * (x_cg - axis) * c
    by_planform = np.dot(per_lift, spread) - np.dot(flex["twist_load"], weight) + np.dot(flex["twist_torque"], couple)
    moved = 0 * spread
    for _ in range(TWIST_TERMS + 1):
        local_twist = np.radians(ws["twists"]) + by_planform + np.dot(per_lift, moved)
        moved = dynamic_pressure * c * lift_slope * (local_twist - _trapezoid(local_twist * c, ws["eta"]) / _trapezoid(c, ws["eta"]))
    return spread + moved - weight, couple + (spread + moved) * (axis - 0.25) * c


# Terms of the lift that the twist moves, in `torque`: each is about q / q_D of the one before, with q_D the dynamic
# pressure at which the twist would grow without end at a fixed lift. Round 14's three wings get there at 13.5 to 22.5
# m/s, with V_D at 10: at most 0.55 there, and 0.55^9 = 0.5% is left out; 4% at the 0.69 = 1 / 1.2^2 of the margin on V_D.
TWIST_TERMS = 8


def torque(ws: dict, dynamic_pressure, Cm, lift, load_factor, lift_slope):
    """
    The torque on the wing's spar, or on the D-box of A and A' [N m, nose-up positive], at the stations, of the sections' pitching moment about their
    quarter chord (`Cm`), their lift there (`lift` [N], both halves), and the weight of the structure at its centroid,
    times `load_factor`. Of A and A', about the D-box's shear center, less what the trailing-edge strip takes off it (`flexibility`).

    The lift is spread by `lift_per_length`, plus what the twist, built in (ws["twists"]) and elastic, moves along the
    span at the same total, since the airplane trims to it: by strip theory, dynamic pressure x chord x `lift_slope`
    [1/rad] times the twist less its mean over the wing's area. The elastic twist follows from the torque in turn:
    `TWIST_TERMS` times over, in place of a linear solve, which an optimizer's iterate past q_D would break.

    No section stalls in it. At V_D the wings of round 14 twist by 14 to 34 deg: with the lift coefficients held within
    -0.8 and 1.2, the torque of two of them there is a quarter to a half less outboard, and 10 to 17% more at the root.
    """
    if "shear_center_x_over_c" in ws:
        flex = _flexibility_of(ws)
        load, couple = _flight_loads(ws, dynamic_pressure, Cm, lift, load_factor, lift_slope)
        return np.dot(flex["cell_load"], load) + np.dot(flex["cell_torque"], couple)
    from_tip, from_root = _cumulative_matrices(ws["eta"])
    L = ws["half_span"]
    c = ws["chord"]
    arm = (ws["spar_x_over_c"] - 0.25) * c
    mass, x_cg = mass_per_length(ws)
    planform_torque = L * np.dot(from_tip, (
        dynamic_pressure * c**2 * Cm
        + lift_per_length(ws, lift) * arm
        + load_factor * hw.g * mass * (x_cg - ws["spar_x_over_c"]) * c
    ))
    total = planform_torque
    for _ in range(TWIST_TERMS + 1):  # The first of the built-in twist and the planform's torque
        local_twist = np.radians(ws["twists"]) + L * np.dot(from_root, total / ws["GJ"])
        moved = local_twist - _trapezoid(local_twist * c, ws["eta"]) / _trapezoid(c, ws["eta"])
        total = planform_torque + L * np.dot(from_tip, dynamic_pressure * c * lift_slope * moved * arm)
    return total


def twist(ws: dict, dynamic_pressure, Cm, lift, load_factor, lift_slope):
    """The elastic twist [deg] of the stations, nose-up positive, under `torque`, and of A and A' under their bending too (`flexibility`). The root is clamped."""
    if "shear_center_x_over_c" in ws:
        flex = _flexibility_of(ws)
        load, couple = _flight_loads(ws, dynamic_pressure, Cm, lift, load_factor, lift_slope)
        return 180 / np.pi * (np.dot(flex["twist_load"], load) + np.dot(flex["twist_torque"], couple))
    _, from_root = _cumulative_matrices(ws["eta"])
    total = torque(ws, dynamic_pressure, Cm, lift, load_factor, lift_slope)
    return 180 / np.pi * ws["half_span"] * np.dot(from_root, total / ws["GJ"])


def ultimate_stresses(ws: dict, weight):
    """
    The bending moment [N m] and stresses [Pa] at the stations at the ultimate load (`N_ULTIMATE` times
    the 1 g load of an airplane of weight `weight` [N], less the wing's inertia): 'spar', and 'shared'
    (in the outermost fibre of the structure that shares the moment with the spar, zero if none does).
    """
    mass, _ = mass_per_length(ws)
    moment = bending_moment(ws, N_ULTIMATE * (lift_per_length(ws, weight) - hw.g * mass))
    sharing = ws["spar"]["EI"] + ws["EI_shared"] + 1e-12
    return dict(
        moment=moment,
        spar=moment * hw.spar_youngs_modulus * ws["spar_diameters"] / 2 / sharing,
        shared=moment * ws["E"] * ws["z_max"] / sharing,
    )


def _twist_of_twist(ws: dict, lift_slope, local_twist, lift_ahead=0.0):
    """
    The elastic twist [rad, nose-up, in the flow's direction] at the stations, per Pa of dynamic pressure, under the
    lift that a twist `local_twist` [rad] makes by strip theory, at the quarter chord, with the root clamped. The spar,
    swept by ws["wing_sweep"], turns the wing by its torsion, and, bending up, turns a swept-back wing nose-down (and
    one swept forward nose-up) by the sine of the sweep. (Of A and A', as `flexibility` has it.) `lift_ahead`: how much farther ahead the lift acts [chords].
    """
    if "shear_center_x_over_c" in ws:
        load = lift_slope * ws["chord"] * local_twist
        return np.dot(_twist_per_lift(ws), load) + np.dot(_flexibility_of(ws)["twist_torque"], lift_ahead * ws["chord"] * load)
    from_tip, from_root = _cumulative_matrices(ws["eta"])
    L, sweep = ws["half_span"], ws["wing_sweep"]
    load = lift_slope * ws["chord"] * local_twist
    # About the spar: an arm shorter by cos(sweep), along a length longer by its inverse
    torsion = L * np.dot(from_root, L * np.dot(from_tip, load * (ws["spar_x_over_c"] - 0.25 + lift_ahead) * ws["chord"]) / ws["GJ"])
    # Its slope along the spar: the moment's arm and the length that it bends are both longer
    slope = L * np.dot(from_root, L**2 * np.dot(from_tip, np.dot(from_tip, load)) / ws["EI"]) / np.cosd(sweep) ** 2
    return np.cosd(sweep) * torsion - np.sind(sweep) * slope


DIVERGENCE_ITERATIONS = 6


@contextlib.contextmanager
def balsa_moduli(share: float):
    """All that is built inside has balsa of `share` times the moduli that the model takes."""
    kept = hw.balsa_youngs_modulus, hw.balsa_shear_modulus
    hw.balsa_youngs_modulus, hw.balsa_shear_modulus = (share * k for k in kept)
    try:
        yield
    finally:
        hw.balsa_youngs_modulus, hw.balsa_shear_modulus = kept


def divergence_margin(ws: dict, lift_slope, dynamic_pressure, lift_ahead=0.0):
    """
    1 less the twist that a twist makes (`_twist_of_twist`) over itself at `dynamic_pressure` [Pa], in the mode that
    grows the most: >= 0 where the wing does not diverge, and over 1 where the twist undoes itself, as with the spar
    ahead of the quarter chord. `lift_slope` is the sections' lift slope in the wing [1/rad].

    The mode comes from `DIVERGENCE_ITERATIONS` power iterations from sin(pi eta / 2), a uniform wing's; the next one's
    twist, projected on it, gives the ratio. At divergence the next mode is less than half as strong, and the speed
    within 0.2% of the eigenvalue's on round 14's wings. Well swept back on a soft spar, no real mode is left (the
    twist would swing, not grow) and the ratio is no eigenvalue: it can then ask for more stiffness than needed.
    """
    mode = np.sin(np.pi * ws["eta"] / 2)
    for _ in range(DIVERGENCE_ITERATIONS):
        mode = dynamic_pressure * _twist_of_twist(ws, lift_slope, mode, lift_ahead)
    grown = dynamic_pressure * _twist_of_twist(ws, lift_slope, mode, lift_ahead)
    return 1 - np.sum(mode * grown) / (np.sum(mode**2) + 1e-60)  # (With the spar at the quarter chord, the mode is 0)


def divergence_dynamic_pressure(ws: dict, lift_slope):
    """The wing's divergence dynamic pressure [Pa], at which `divergence_margin` is 0 (the ratio in it goes as the
    dynamic pressure); negative where the wing never diverges."""
    return 1 / (1 - divergence_margin(ws, lift_slope, 1.0))


def on_one_axis(ws: dict, lift_slope) -> dict:
    """
    `ws` (numbers) as a beam that twists about one straight axis, at ws["spar_x_over_c"] of every chord, for the analyses that know no other (the vortex
    lattice's, the flutter's). It is `ws` itself but for A and A', whose strip makes them no such beam: their GJ, with the EI that bends the tip as far under a
    lift at 1 g, and the axis about which the wing then diverges at the same speed by strip theory as it does by `flexibility`.
    """
    if "shear_center_x_over_c" not in ws:
        return ws
    load = lift_per_length(ws, 1.0)
    moment = bending_moment(ws, load)
    stiffer = float(deflection(ws, moment)[-1] / deflection(ws, moment, strip_force(ws, load))[-1])
    beam = {k: v for k, v in ws.items() if k not in ("shear_center_x_over_c", "_flexibility")}
    beam["EI"] = ws["EI"] * stiffer
    wanted = float(divergence_margin(ws, lift_slope, 1.0))
    beam["spar_x_over_c"] = brentq(lambda x: float(divergence_margin({**beam, "spar_x_over_c": x}, lift_slope, 1.0)) - wanted, 0.0, 0.9)
    return beam


##### The tail


def vtail_areal_density(params: dict):
    """Of the panels [kg/m^2]: of a core as thick as at their centroid of area (`geometry.vtail_core_thickness`), which is its mean."""
    along = vtail_area_centroid(params) / params["vtail_panel_span"]
    return vtail_panel(params, geo.vtail_core_thickness(params, along))["areal_density"]


def vtail_panel(params: dict, core_thickness) -> dict:
    """The V-tail's sheet (`hardware.vtail_cores`, `hardware.vtail_skins`) with a core `core_thickness` thick:
    its thickness [m], areal density with the fittings [kg/m^2], and per unit of width [N m^2 / m] its stiffness

    - in torsion: G t^3 / 3 for a bare sheet [Roark], and 2 G_s t_s (t + t_s)^2 more for two skins t_s thick
      (a sandwich plate's 4 D_66);
    - in bending along the span: E t^3 / 12 for a bare sheet, and E_s t_s (t + t_s)^2 / 2 more for the skins."""
    core = hw.vtail_cores[params.get("vtail_core") or "balsa"]
    skin = hw.vtail_skins.get(params.get("vtail_skin")) or dict(areal_density=0, thickness=0, shear_modulus=0, youngs_modulus=0)
    t_s = skin["thickness"]
    return dict(
        thickness=core_thickness + 2 * t_s,
        areal_density=core["density"] * core_thickness + 2 * skin["areal_density"] + hw.vtail_fittings_areal_density,
        torsional_stiffness=core["shear_modulus"] * core_thickness**3 / 3
        + 2 * skin["shear_modulus"] * t_s * (core_thickness + t_s) ** 2,
        bending_stiffness=core["youngs_modulus"] * core_thickness**3 / 12
        + skin["youngs_modulus"] * t_s * (core_thickness + t_s) ** 2 / 2,
    )


def flap_effectiveness(hinge):
    """The lift of a flap's deflection over that of as much angle of attack, of a flap hinged at x/c = `hinge`: thin-airfoil theory (Glauert); 1 if it is all of
    the chord, 0 if none."""
    t = np.arccos(1 - 2 * hinge)
    return (np.pi - t + np.sin(t)) / np.pi


def hinge_moment_coefficient(hinge):
    """-dCh/d(deflection) [1/rad], on the flap's chord squared, of a flap hinged at x/c = `hinge`: thin-airfoil theory, by the functions T4, T5, T10 and T12 of NACA TR 496."""
    c = 2 * hinge - 1
    r, t = (1 - c**2) ** 0.5, np.arccos(c)
    T4, T5, T10, T12 = c * r - t, -(r**2) - t**2 + 2 * c * r * t, r + t, r * (2 + c) - t * (2 * c + 1)
    return (T5 + T10 * (T12 - T4)) / (2 * np.pi * (1 - hinge) ** 2)


def ruddervator_effectiveness(params: dict):
    """`flap_effectiveness` of the V-tail's panels, its mean over their area (strip theory)."""
    h = geo.vtail_hinge_fraction(params)
    if np.length(h) == 1:
        return flap_effectiveness(h)
    eta, c = geo.vtail_stations(params), geo.vtail_chords(params)
    return np.trapezoid(flap_effectiveness(h) * c, eta) / np.trapezoid(c, eta)


def ruddervator_hinge_moment(params: dict, speed, deflection):
    """
    The air's moment about the hinge [N m] on a ruddervator deflected `deflection` [deg] out of the V, at `speed` [m/s], positive back into the V: `hinge_moment_coefficient` times its chord
    squared, per unit of span, each where the hinge has it. It is an upper bound: at these Reynolds numbers NeuralFoil's pressures on a flapped NACA 0003 give 60 to 90%
    of it. The panel's own angle to the flow is left out: in a trimmed glide it is opposite to the deflection, and relieves it.
    """
    root, full = geo.vtail_moving_ends(params)  # Its toed-in root: from nothing at the hinge to all of its chord
    eta, span = geo.vtail_stations(params), params["vtail_panel_span"]
    chords, h = geo.vtail_chords(params), geo.vtail_hinge_fraction(params)
    h = [h] * len(eta) if np.length(h) == 1 else h
    s = [root, full, *[eta[k] * span for k in range(1, len(eta))]]
    c = [*[geo.vtail_root_chord(params, v) for v in s[:2]], *[chords[k] for k in range(1, len(eta))]]
    fixed = [*[geo.vtail_hinge_fraction(params, s[k] / span) * c[k] for k in range(2)], *[h[k] * chords[k] for k in range(1, len(eta))]]
    total = 0
    for k in range(len(s) - 1):  # Gauss's three points between the stations, where both chords are straight
        for x, w in ((0.5 - 0.15**0.5, 5 / 18), (0.5, 8 / 18), (0.5 + 0.15**0.5, 5 / 18)):
            whole, ahead = (v[k] + x * (v[k + 1] - v[k]) for v in (c, fixed))
            total = total + w * (s[k + 1] - s[k]) * hinge_moment_coefficient(ahead / whole) * ((whole - ahead) * (x if k == 0 else 1)) ** 2
    return 0.5 * RHO * speed**2 * np.radians(deflection) * total


def servo_load(params: dict, speed, deflection):
    """What a servo has to push with [N] to hold a ruddervator `deflection` [deg] from its panel's plane at `speed` [m/s] and move it on: against the air (`ruddervator_hinge_moment`), by the
    horn's arm, which is over the hinge at 0, and the rod's friction."""
    air = ruddervator_hinge_moment(params, speed, deflection) / (geo.horn_arm(params) * np.cosd(deflection))
    return (air**2 + 1e-3**2) ** 0.5 + hw.pushrod_friction  # (Either way, smoothly, to 1 mN)


VTAIL_CELLS = 4  # Of the integrals along the panel, between two of its stations


def _vtail_free_panel(params: dict) -> dict:
    """
    One V-tail panel from the mouth of its socket in the adapter, which clamps it, to its tip, in `VTAIL_CELLS` cells
    between each two of its stations: of each cell, 's' (its middle, from the boom axis), 'ds' and 'chord' [m] and
    'area' [m^2]; 'chord_edges' [m]; and of the cells' ends at the mouth and at the stations but the tip, 's_stations'
    [m]; and of the fixed part ahead of the hinge, its chord at all ends, 'fixed_edges', and at the latter, 'fixed_stations' [m], and its share of each cell's, 'hinge'. A chord counts by its positive part (smoothly, to 0.05 mm), so that a panel that an
    iterate shrinks to nothing stays finite.
    """
    eta, chords = geo.vtail_stations(params), geo.vtail_chords(params)
    n = len(eta) - 1
    mouth = geo.vtail_adapter(params)["tab_tip"]
    ends = np.array([mouth, *[eta[k] * params["vtail_panel_span"] for k in range(1, n + 1)]])
    chord_ends = np.array([geo.vtail_root_chord(params, mouth), *[chords[k] for k in range(1, n + 1)]])
    chord_ends = (chord_ends + (chord_ends**2 + 1e-4**2) ** 0.5) / 2
    h = geo.vtail_hinge_fraction(params)
    if np.length(h) > 1:  # At the ends of the cells, as the chords
        h = np.array([geo.vtail_hinge_fraction(params, mouth / params["vtail_panel_span"]), *[h[k] for k in range(1, n + 1)]])
    fixed_ends = h * chord_ends
    fine = np.linspace(0, n, n * VTAIL_CELLS + 1)
    between = np.stack([np.interp(fine, np.arange(n + 1), row) for row in np.eye(n + 1)], axis=1)
    s, c, fixed = np.dot(between, ends), np.dot(between, chord_ends), np.dot(between, fixed_ends)
    ds, chord = s[1:] - s[:-1], (c[1:] + c[:-1]) / 2
    return dict(
        s=(s[1:] + s[:-1]) / 2, ds=ds, chord=chord, area=chord * ds, chord_edges=c,
        s_stations=ends[:-1], fixed_edges=fixed, fixed_stations=fixed_ends[:-1],
        hinge=h if np.length(h) == 1 else (fixed[1:] + fixed[:-1]) / (c[1:] + c[:-1]),
    )


def _vtail_twist(params: dict, core_thickness, panel: dict, lift, couple):
    """
    The elastic twist [rad, nose-up] at the cells of `_vtail_free_panel` under a `lift` [N] at each cell's quarter
    chord and a nose-up `couple` [N m] on it, both per unit of dynamic pressure: the integral of torque / GJ from the
    socket's mouth outboard, so that a narrow neck adds its compliance in series.

    The fixed part (ahead of the hinge, `geometry.vtail_hinge_fraction` of the chord) carries it; the ruddervator, on tape,
    adds none. Its axis, the middle of its width, is x(s) = -hinge chord / 2 from the straight hinge line (positive
    aft), so a neck, which lies at the hinge line, carries the lift of the wide panel outboard far ahead of itself.
    A plate-beam whose sections stay straight, w = v(s) - x theta(s), gives the torque about it
    GJ theta' = x V - (integral of lift x_ac from s to the tip) - x' M + couples, with the shear V and the bending
    moment M: x' M is what a swept axis turns of the bending into twist.
    """
    s, ds, fixed, hinge = panel["s"], panel["ds"], panel["fixed_edges"], panel["hinge"]
    outboard = np.triu(np.ones((len(s), len(s))), 1) + 0.5 * np.eye(len(s))  # Of each cell's middle
    axis, axis_step = -(fixed[1:] + fixed[:-1]) / 4, -(fixed[1:] - fixed[:-1]) / 2  # Its step along a cell: x' ds
    shear = np.dot(outboard, lift)
    moment = np.dot(outboard, lift * s) - s * shear
    torque = axis * shear + np.dot(outboard, lift * (hinge - 0.25) * panel["chord"] + couple)
    # The mean of 1 / width over a cell is one over its ends' logarithmic mean: here by Polya and Szego's
    # approximation, within 1% up to a ratio of 10, and without its 0 / 0 at equal ends
    log_mean = 2 / 3 * (fixed[1:] * fixed[:-1]) ** 0.5 + (fixed[1:] + fixed[:-1]) / 6
    tapered = geo.vtail_core_thickness(params, s / params["vtail_panel_span"]) / params["vtail_sheet_thickness"]
    GJ = vtail_panel(params, core_thickness * tapered)["torsional_stiffness"] * log_mean
    return np.dot(outboard.T, (torque * ds - moment * axis_step) / GJ)


def tail_panel_reversal_dynamic_pressure(params: dict, sheet_thickness):
    """
    The dynamic pressure [Pa] at which the V-tail's ruddervators lose all their effect (control reversal), by strip
    theory on one flat panel of the V-tail's sheet (`vtail_panel`), its core `sheet_thickness` thick, clamped at the
    mouth of its socket.

    By thin-airfoil theory a ruddervator's lift effectiveness is CL_delta = 2 (pi - theta + sin theta), with cos theta
    = 1 - 2 hinge (0 behind a hinge at the trailing edge, 2 pi at the leading one), and its moment about the quarter
    chord Cm_delta = -sin(theta) (1 - cos theta) / 2 [Abbott and von Doenhoff, Sec. 8.4]. At reversal the twist's lift cancels the ruddervator's, so that this couple alone turns the
    panel, whatever the axis (a couple has no arm) and the lift slope (it scales both lifts alike): the twist, averaged
    by the chord, is then -CL_delta / (2 pi) per radian of deflection (`flap_effectiveness`). The twist comes from its compliance
    (`_vtail_twist`), so a soft neck lowers the speed, to zero as it vanishes. For a rigid panel on a torsion spring
    this is exact [Bisplinghoff, Ashley and Halfman, Sec. 8-3]; against the solution of the panel's strip equations,
    which lets the lifts cancel only in sum, it is within 5% in speed on a uniform panel, and about a fifth below it on
    a tapered one (design_2026), whose axis, swept aft, washes the nose-down twist out again.
    """
    panel = _vtail_free_panel(params)
    theta = np.arccos(1 - 2 * panel["hinge"])
    couple = np.sin(theta) * (1 - np.cos(theta)) / 2 * panel["area"] * panel["chord"]
    twist = _vtail_twist(params, sheet_thickness, panel, 0 * couple, couple)
    return np.sum(flap_effectiveness(panel["hinge"]) * panel["area"]) / np.sum(panel["area"] * twist)


def tail_panel_divergence_margin(params: dict, sheet_thickness, dynamic_pressure):
    """
    At least 0 where the V-tail's panels do not diverge at `dynamic_pressure` [Pa], and always between -1 and 1.42:
    (1 - x) / sqrt(1 + x^2), with x the lift that the panel's twist adds, per unit of the lift that twists it
    (`_vtail_twist`), for a lift spread as the chord. That spread is a rigid panel's on a soft neck, for which x = 1 is
    divergence exactly; on a uniform panel its speed is 10% above the exact one. A tapered panel's axis is swept aft of
    the straight hinge's: its x is negative, and it does not diverge.
    """
    panel = _vtail_free_panel(params)
    a = helmbold(geo.vtail_aspect_ratio(params))
    twist = _vtail_twist(params, sheet_thickness, panel, panel["area"], 0 * panel["area"])
    x = dynamic_pressure * a * np.sum(panel["area"] * twist) / np.sum(panel["area"])
    return (1 - x) / (1 + x**2) ** 0.5


def vtail_sheet_loads(params: dict, dynamic_pressure) -> dict:
    """
    The V-tail sheet's bending stresses over its strengths, at the socket's mouth and at each of the panel's stations
    outboard of it but the tip, at the ultimate tail load of `vtail_adapter_margins` spread as the chord. At most 1
    holds, there and so everywhere: between stations the chord is straight, and moment over chord has no maximum.
    The fixed part's width alone carries the moment, `geometry.vtail_hinge_fraction` of the chord: the ruddervator hangs on
    tape. Core and skins bend as one section (`vtail_panel`), so each takes the stress of its own modulus:

    - core: at its faces, over its bending strength along the span, the balsa's grain (feather/cad/tail.py);
    - skins (if any): over their strength, the same in tension and in compression, or over the stress at which they
      wrinkle on the core if that is lower, 0.5 (E_s E_c G_c)^(1/3) (Hoff and Mautner; Allen, "Analysis and Design of
      Structural Sandwich Panels", 1969), with the core's modulus across the sheet.

    The core's shear, far from its strength wherever the bending arm is over a few millimetres, is left out, and so
    is the torque's shear in the skins, whose fibres, at 45 deg, carry it at over twice the stress.
    """
    panel = _vtail_free_panel(params)
    pressure = hw.ultimate_factor * dynamic_pressure * hw.vtail_lift_coefficient_max
    n = len(panel["s"])
    outboard = np.array([[float(j >= k) for j in range(n)] for k in range(0, n, VTAIL_CELLS)])  # Of each station
    # The cells' areas and their centroids, so that the moments are exact for a chord straight between the stations
    c0, c1 = panel["chord_edges"][:-1], panel["chord_edges"][1:]
    centroid = panel["s"] + panel["ds"] * (c1 - c0) / (6 * (c0 + c1))
    moment = pressure * (np.dot(outboard, panel["area"] * centroid) - panel["s_stations"] * np.dot(outboard, panel["area"]))
    return _vtail_sheet_use(params, panel, moment)


def _vtail_sheet_use(params: dict, panel: dict, moment) -> dict:
    """The stresses over the strengths of `vtail_sheet_loads` under a bending `moment` [N m] at each of the `panel`'s 's_stations' (`_vtail_free_panel`)."""
    t = geo.vtail_core_thickness(params, panel["s_stations"] / params["vtail_panel_span"])
    curvature = moment / (panel["fixed_stations"] * vtail_panel(params, t)["bending_stiffness"])
    core, skin = hw.vtail_cores[params.get("vtail_core") or "balsa"], hw.vtail_skins.get(params.get("vtail_skin"))
    loads = dict(core=core["youngs_modulus"] * curvature * t / 2 / core["bending_strength"])
    if skin:
        wrinkling = 0.5 * (skin["youngs_modulus"] * core["youngs_modulus_across"] * core["shear_modulus"]) ** (1 / 3)
        loads["skins"] = skin["youngs_modulus"] * curvature * (t / 2 + skin["thickness"]) / min(skin["strength"], wrinkling)
    return loads


def vtail_tip_push(params: dict):
    """The push on a panel's tip, across it, that breaks its sheet [N]: a hand, a door frame, the ground. Outboard of the glass straps, which hold its root (feather/cad/tail.py)."""
    panel = _vtail_free_panel(params)
    strapped = np.concatenate([np.ones(1) * hw.vtail_strap_lap, np.zeros(len(geo.vtail_stations(params)) - 2)])
    arm = params["vtail_panel_span"] - panel["s_stations"] - strapped
    return 1 / np.max(np.concatenate([use for use in _vtail_sheet_use(params, panel, arm).values()]))


def vtail_area_centroid(params: dict):
    """The spanwise centroid of one V-tail panel's area, from the boom axis [m], its chord straight between the
    stations."""
    eta, c = geo.vtail_stations(params), geo.vtail_chords(params)
    area = moment = 0
    for k in range(len(eta) - 1):  # Of each trapezoid between stations: its area, and that area's moment
        d = eta[k + 1] - eta[k]
        area = area + d * (c[k] + c[k + 1]) / 2
        moment = moment + d * (c[k] * (2 * eta[k] + eta[k + 1]) + c[k + 1] * (eta[k] + 2 * eta[k + 1])) / 6
    return params["vtail_panel_span"] * moment / area


def vtail_adapter_margins(params: dict, dynamic_pressure) -> dict:
    """
    The tail adapter's (`geometry.vtail_adapter`) loads over its strengths, at the ultimate tail load: each panel
    at its stall (`hardware.vtail_lift_coefficient_max`) at `dynamic_pressure` (the dive speed's), times
    `hardware.ultimate_factor`. The panel's lift, at its centroid of area, bends its root tab about the socket's
    mouth with a moment m per unit of the tab's chordwise length. At most 1 holds:

    - bearing: the tab turns in its socket as a lever, pressing on its faces with p = 6 m / d^2 at the mouth and
      the bottom of a socket d deep (a linear pressure with no net force, whose moment is p d^2 / 6); the sheet's
      core, crushed across its thickness (`hardware.vtail_cores`), carries it;
    - cheeks: the socket's two cheeks, glued to the tab, carry m in bending, as plates of the wall's thickness t_w
      either side of the sheet t: the stress m (t/2 + t_w) / I, I = 2 (t_w^3 / 12 + t_w ((t + t_w) / 2)^2), within
      LW-ASA's strength (`hardware.lw_asa_strength`).
    """
    adapter = geo.vtail_adapter(params)
    lift = hw.ultimate_factor * dynamic_pressure * hw.vtail_lift_coefficient_max * geo.vtail_panel_area(params)
    moment = lift * (vtail_area_centroid(params) - adapter["tab_tip"]) / adapter["tab_length"]  # Per unit length
    core = hw.vtail_cores[params.get("vtail_core") or "balsa"]
    t, t_w, d = geo.vtail_sheet_thickness(params), adapter["wall"], params["vtail_tab_depth"]
    I = 2 * (t_w**3 / 12 + t_w * ((t + t_w) / 2) ** 2)
    return dict(
        bearing=6 * moment / (core["compressive_strength"] * d**2),
        cheeks=moment * (t / 2 + t_w) / (I * hw.lw_asa_strength),
    )


def plain_vtail(params: dict, dive_speed: float) -> dict:
    """
    `params` (numbers) with a plain tapered V-tail in place of theirs, as a start for an optimization: the 2023 panel
    (`hardware.vtail_planform`), whose shape design_2026's tail has too, scaled to their tail's area, at their angles,
    and with the boom's end moved to keep the tail's aerodynamic center, and so its volumes. Its core, tab and adapter
    wall are the least, on grids of 0.05, 0.1 and 0.05 mm, that carry the ultimate tail load at `dive_speed` [m/s] and
    keep the panels from reversal and divergence at `AEROELASTIC_MARGIN` times it. Raises ValueError where none does.
    """
    panel = geo.vtail_from_2023_scaled(1.0, geo.vtail_aspect_ratio_2023, params["vtail_hinge_fraction"])
    scale = float((geo.vtail_panel_area(params) / geo.vtail_panel_area(panel)) ** 0.5)
    panel = geo.vtail_from_2023_scaled(scale, geo.vtail_aspect_ratio_2023, params["vtail_hinge_fraction"])
    out = dict(params, **panel, vtail_tab_depth=0.0, vtail_adapter_wall=hw.print_wall_min)
    q = 0.5 * RHO * dive_speed**2
    q_aeroelastic = AEROELASTIC_MARGIN**2 * q
    core = hw.vtail_cores[params.get("vtail_core") or "balsa"]

    def least(name, values, holds):
        for value in values:
            out[name] = float(value)
            if holds():
                return
        raise ValueError(f"No {name} up to {values[-1]:.4g} m holds the plain V-tail")

    least("vtail_sheet_thickness", np.arange(core["thickness_min"], 6e-3, 0.05e-3), lambda: (
        max(float(np.max(v)) for v in vtail_sheet_loads(out, q).values()) <= 1
        and tail_panel_reversal_dynamic_pressure(out, out["vtail_sheet_thickness"]) >= q_aeroelastic
        and tail_panel_divergence_margin(out, out["vtail_sheet_thickness"], q_aeroelastic) >= 0))
    # The wall moves the tab outboard, and so relieves it: the tab first, at the thinnest wall
    least("vtail_tab_depth", np.arange(1e-3, 0.1, 0.1e-3), lambda: vtail_adapter_margins(out, q)["bearing"] <= 1)
    least("vtail_adapter_wall", np.arange(hw.print_wall_min, 5e-3, 0.05e-3), lambda: vtail_adapter_margins(out, q)["cheeks"] <= 1)
    out["x_tail"] += float(geo.make_vtail(params).aerodynamic_center()[0] - geo.make_vtail(out).aerodynamic_center()[0])
    if geo.vtail_root_end(out) > geo.vtail_moving_root_limit(out) or np.min(geo.vtail_ruddervator_clearance(out)[2:]) < 0:
        raise ValueError("The plain V-tail's ruddervators do not clear each other by the panel's next station")
    out["vtail_areal_density"] = vtail_areal_density(out)
    return out


def boom_torsional_compliance(params: dict):
    """
    The twist [rad] per unit of torque [N m] of the tail boom from the end of the wing mount (`geometry.wing_mount_end`)
    to the tail (`geometry.boom_diameters`), in shear modulus `hw.boom_shear_modulus`.
    """
    x0, x1 = geo.wing_mount_end(params), params["x_tail"]
    s = np.linspace(0, 1, 9)
    along = (x0 + s * (x1 - x0) - params["x_nose"]) / (params["x_tail"] - params["x_nose"])  # 0 at the nose
    outer, inner = geo.boom_diameters(params, along)
    polar = np.pi / 32 * (outer**4 - inner**4)
    return (x1 - x0) * _trapezoid(1 / (hw.boom_shear_modulus * polar), s)


def tail_roll_moment_per_q(params: dict, flow_angle):
    """
    The V-tail's moment about the boom [N m per rad of roll, per Pa of dynamic pressure] that rolling it
    makes, turning it further when positive: rolled by theta about the boom, in a flow at `flow_angle` [deg]
    to the boom (positive from below), the panels see a sideslip of about flow_angle * theta, whose
    antisymmetric load on them, at their spanwise centroid of area r, makes a moment
    -2 r S_panel a sin(Gamma) flow_angle theta. Its lift slope a = 2 pi A / (A + 4), for the antisymmetric
    loading of lifting-line theory, is within 13% of the vortex lattice method and 27% of AeroBuildup, above
    both. The panels' incidence and ruddervators roll with them,
    so their part of the tail's load does not change with the roll.
    """
    radius = vtail_area_centroid(params)
    panel_area = geo.vtail_panel_area(params)
    aspect_ratio = geo.vtail_aspect_ratio(params)
    lift_slope = 2 * np.pi * aspect_ratio / (aspect_ratio + 4)
    return -2 * radius * panel_area * lift_slope * np.sind(params["vtail_dihedral"]) * np.radians(flow_angle)


def boom_bending_stiffness(params: dict):
    """The tail boom's EI [N m^2], at its mean diameter (`geometry.boom_diameters`)."""
    D, d = geo.boom_diameters(params, 0.5)
    return hw.boom_youngs_modulus * np.pi / 64 * (D**4 - d**4)


def fin_effectiveness(params: dict):
    """
    The V-tail's side force per unit of area and sideslip, over that of the 2023 tail (Drela's Allegro panel, for whose like his
    Vv B is a rule). In sideslip the panels lift opposite ways and the load at their joint is zero, so that each works as a wing
    of its own aspect ratio, half the tail's: 2 pi A / (A + 8), for A = `geometry.vtail_aspect_ratio`. From A = 4 to 11 the ratio is
    within 5% of the vortex lattice's.
    """
    A, A_2023 = geo.vtail_aspect_ratio(params), geo.vtail_aspect_ratio_2023
    return A / (A + 8) * (A_2023 + 8) / A_2023


def tail_flex_factor(params: dict, dynamic_pressure, tail_lift_slope, tail_area, tail_arm):
    """
    The fraction of its rigid lift slope that the tail keeps on the flexible boom, 1 / (1 + q S a L^2 /
    (2 EI)): the boom, a cantilever from the wing's mount, turns its tip by
    F L^2 / (2 EI) under the tail's lift F at L behind that, `tail_arm`.
    """
    EI = boom_bending_stiffness(params)
    return 1 / (1 + dynamic_pressure * tail_area * tail_lift_slope * tail_arm**2 / (2 * EI))
