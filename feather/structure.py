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

Strip theory throughout: each station of the wing carries its own load, and twists about the spar,
which is straight and unswept (`geometry.spar_x`), at the same fraction of every chord. The lift is spread along
the span as Schrenk's approximation says, and the sections' pitching moment comes from NeuralFoil.

    [CS22] EASA, CS-22, "Sailplanes and Powered Sailplanes", Amendment 3, 2021.
"""

import aerosandbox.numpy as np

from feather import geometry as geo
from feather import hardware as hw

N_LIMIT = 5.3
FACTOR_OF_SAFETY = 1.5
N_ULTIMATE = FACTOR_OF_SAFETY * N_LIMIT
AEROELASTIC_MARGIN = 1.2  # On V_D [CS 22.629]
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

    Returns a dict: arrays 'eta', 'y' (along the surface) [m], 'chord' [m], 'EI', 'GJ' [N m^2] of the
    whole section, 'spar_x_over_c' (a number), 'spar' (`spar_tube`), 'has_spar' (numbers: 1 where the spar runs, else 0), 'EI_shared'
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


def deflection(ws: dict, moment):
    """The deflection [m] normal to the wing at the stations, under the bending moment `moment`."""
    _, from_root = _cumulative_matrices(ws["eta"])
    L = ws["half_span"]
    slope = L * np.dot(from_root, moment / ws["EI"])
    return L * np.dot(from_root, slope)


def torque(ws: dict, dynamic_pressure, Cm, lift, load_factor):
    """
    The torque about the spar [N m, nose-up positive] at the stations, of the sections' pitching moment about their
    quarter chord (`Cm`), their lift there (`lift` [N], both halves, spread by `lift_per_length`), and the weight of
    the structure at its centroid, times `load_factor`.
    """
    from_tip, _ = _cumulative_matrices(ws["eta"])
    L = ws["half_span"]
    c = ws["chord"]
    mass, x_cg = mass_per_length(ws)
    torque_per_length = (
        dynamic_pressure * c**2 * Cm
        + lift_per_length(ws, lift) * (ws["spar_x_over_c"] - 0.25) * c
        + load_factor * hw.g * mass * (x_cg - ws["spar_x_over_c"]) * c
    )
    return L * np.dot(from_tip, torque_per_length)


def twist(ws: dict, dynamic_pressure, Cm, lift, load_factor):
    """The elastic twist [deg] of the stations, nose-up positive, under `torque`. The root is clamped."""
    _, from_root = _cumulative_matrices(ws["eta"])
    return 180 / np.pi * ws["half_span"] * np.dot(from_root, torque(ws, dynamic_pressure, Cm, lift, load_factor) / ws["GJ"])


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


def divergence_margin(ws: dict, lift_slope, dynamic_pressure):
    """
    1 less the aerodynamic moment about the spar over the torsional stiffness at `dynamic_pressure` [Pa], in the
    Rayleigh quotient of `divergence_dynamic_pressure`: >= 0 where the wing does not diverge, as it never does with
    its spar ahead of the quarter chord (no case to tell apart, as dividing by the moment would need).
    """
    eta, c, L = ws["eta"], ws["chord"], ws["half_span"]
    mode = np.sin(np.pi * eta / 2)
    mode_slope = np.pi / (2 * L) * np.cos(np.pi * eta / 2)
    arm = (ws["spar_x_over_c"] - 0.25) * c
    stiffness = L * _trapezoid(ws["GJ"] * mode_slope**2, eta)
    aerodynamic = L * _trapezoid(lift_slope * arm * c * mode**2, eta)
    return 1 - dynamic_pressure * aerodynamic / stiffness


def divergence_dynamic_pressure(ws: dict, lift_slope):
    """
    The wing's divergence dynamic pressure [Pa] by strip theory: the Rayleigh quotient of the torsional
    stiffness and the aerodynamic moment about the spar, with the twist shaped as sin(pi eta / 2) (exact
    for a uniform wing: pi^2 GJ / (4 L^2 e c a) [Bisplinghoff, Ashley and Halfman, Sec. 8-1]). `lift_slope`
    is the sections' lift slope in the wing [1/rad].
    """
    eta, c, L = ws["eta"], ws["chord"], ws["half_span"]
    mode = np.sin(np.pi * eta / 2)
    mode_slope = np.pi / (2 * L) * np.cos(np.pi * eta / 2)
    arm = (ws["spar_x_over_c"] - 0.25) * c
    stiffness = L * _trapezoid(ws["GJ"] * mode_slope**2, eta)
    aerodynamic = L * _trapezoid(lift_slope * arm * c * mode**2, eta)
    return stiffness / aerodynamic


##### The tail


def vtail_panel(params: dict, core_thickness) -> dict:
    """The V-tail's sheet (`hardware.vtail_cores`, `hardware.vtail_skins`) with a core `core_thickness` thick:
    its thickness [m], areal density with the fittings [kg/m^2], and torsional stiffness per unit of width
    [N m^2 / m]: G t^3 / 3 for a bare sheet [Roark], and 2 G_s t_s (t + t_s)^2 more for two skins t_s thick
    (a sandwich plate's 4 D_66)."""
    core = hw.vtail_cores[params.get("vtail_core") or "balsa"]
    skin = hw.vtail_skins.get(params.get("vtail_skin")) or dict(areal_density=0, thickness=0, shear_modulus=0)
    t_s = skin["thickness"]
    return dict(
        thickness=core_thickness + 2 * t_s,
        areal_density=core["density"] * core_thickness + 2 * skin["areal_density"] + hw.vtail_fittings_areal_density,
        torsional_stiffness=core["shear_modulus"] * core_thickness**3 / 3
        + 2 * skin["shear_modulus"] * t_s * (core_thickness + t_s) ** 2,
    )


def tail_panel_reversal_dynamic_pressure(params: dict, sheet_thickness):
    """
    The dynamic pressure [Pa] at which the V-tail's ruddervators lose all their effect (control
    reversal), by strip theory on one flat panel of the V-tail's sheet (`vtail_panel`), its core
    `sheet_thickness` thick:

    - The fixed part of the panel (ahead of the straight hinge, `vtail_hinge_fraction` of the chord) twists about
      its mid-chord with the sheet's torsional stiffness (`vtail_panel`); the ruddervator, on tape, adds none.
      Divergence is the Rayleigh quotient of that stiffness and the moment of the panel's lift about that axis,
      as for the wing.
    - The ruddervator's own moment twists the panel against its lift. By thin-airfoil theory for a
      40% flap, its lift effectiveness is CL_delta = 2 (pi - theta + sin theta) with cos theta = 0.2,
      and its moment about the quarter chord -sin(theta) (1 - cos theta) / 2 [Abbott and von Doenhoff,
      Sec. 8.4]; reversal comes at q_R = q_D CL_delta / (CL_delta - a Cm_delta / Cm_alpha), about the
      twist axis [Bisplinghoff, Ashley and Halfman, Sec. 8-3], at 0.70 q_D.
    """
    eta = geo.vtail_stations(params)
    chord = geo.vtail_chords(params)
    span = params["vtail_panel_span"]
    hinge = params["vtail_hinge_fraction"]
    axis = hinge / 2
    GJ = vtail_panel(params, sheet_thickness)["torsional_stiffness"] * hinge * chord
    aspect_ratio = geo.vtail_aspect_ratio(params)
    a = 2 * np.pi * aspect_ratio / (2 + (aspect_ratio**2 + 4) ** 0.5)  # Helmbold, per radian
    mode = np.sin(np.pi * eta / 2)
    mode_slope = np.pi / (2 * span) * np.cos(np.pi * eta / 2)
    q_divergence = span * _trapezoid(GJ * mode_slope**2, eta) / (
        span * _trapezoid(a * (axis - 0.25) * chord**2 * mode**2, eta)
    )
    theta = np.arccos(1 - 2 * (1 - hinge))
    CL_delta = 2 * (np.pi - theta + np.sin(theta))
    Cm_delta = -np.sin(theta) * (1 - np.cos(theta)) / 2 + CL_delta * (axis - 0.25)
    Cm_alpha = 2 * np.pi * (axis - 0.25)
    return q_divergence * CL_delta / (CL_delta - 2 * np.pi * Cm_delta / Cm_alpha)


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
      LW-PLA's strength (`hardware.lw_pla_strength`).
    """
    adapter = geo.vtail_adapter(params)
    lift = hw.ultimate_factor * dynamic_pressure * hw.vtail_lift_coefficient_max * geo.vtail_panel_area(params)
    moment = lift * (vtail_area_centroid(params) - adapter["tab_tip"]) / adapter["tab_length"]  # Per unit length
    core = hw.vtail_cores[params.get("vtail_core") or "balsa"]
    t, t_w, d = geo.vtail_sheet_thickness(params), adapter["wall"], params["vtail_tab_depth"]
    I = 2 * (t_w**3 / 12 + t_w * ((t + t_w) / 2) ** 2)
    return dict(
        bearing=6 * moment / (core["compressive_strength"] * d**2),
        cheeks=moment * (t / 2 + t_w) / (I * hw.lw_pla_strength),
    )


def boom_torsional_compliance(params: dict):
    """
    The twist [rad] per unit of torque [N m] of the tail boom from the end of the wing mount (the trailing
    edge of the wing's root) to the tail (`geometry.boom_diameters`), in shear modulus `hw.boom_shear_modulus`.
    """
    x0, x1 = params["wing_chords"][0], params["x_tail"]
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
    both (.scratch/spar-2026-12-27/tail_roll_check.py). The panels' incidence and ruddervators roll with them,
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


def tail_flex_factor(params: dict, dynamic_pressure, tail_lift_slope, tail_area, tail_arm):
    """
    The fraction of its rigid lift slope that the tail keeps on the flexible boom, 1 / (1 + q S a L^2 /
    (2 EI)): the boom, a cantilever from the wing's trailing edge at the root, turns its tip by
    F L^2 / (2 EI) under the tail's lift F at the tail arm L.
    """
    EI = boom_bending_stiffness(params)
    return 1 / (1 + dynamic_pressure * tail_area * tail_lift_slope * tail_arm**2 / (2 * EI))
