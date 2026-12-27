"""
Stall progression of Feather's wing, as a requirement the optimization can evaluate.

A lifting line of both wing halves gives the section lift coefficient along the span, in straight
flight and in a steady turn; NeuralFoil gives each section's maximum lift at its own Reynolds number;
and NACA TN 713's criterion says whether the wing stalls gently: when the first section reaches its
maximum lift, the sections at 0.7 of the half-span must still have a lift margin of 0.1 [TN713].

Physics and sources:
- The lifting line is Prandtl's, in the discrete form of horseshoe vortices with their bound legs on
  the quarter-chord line (as in Phillips and Snyder [PS2000]), linearized: each section's lift is
  affine in its angle of attack, so the circulation is the solution of one linear system. The flow
  each section sees is the freestream plus the rotation of the airplane about its center of gravity,
  in the axes and with the signs of `asb.OperatingPoint`: in a steady turn the inner wing is slower
  (V - r y) and the roll rate changes the angle of attack along the span; in sideslip, the dihedral
  raises the angle of attack of the wing the wind comes from.
- A section stalls at its maximum lift coefficient (R-572: stall starts where the section c_l curve
  touches the c_l,max curve [R572]). NeuralFoil's c_l at these Reynolds numbers (10k-50k) rises in a
  jump where the laminar bubble forms, peaks, falls, and in deep stall can rise again; as in
  `feather.analysis.performance.stall`, the maximum is the peak before the lift first falls 5% below
  its running maximum (a pilot flies through a smaller dip; the deep-stall branch is unflyable).
- TN 713: c_l,max - c_l >= 0.1 at 0.7 b/2 when the wing reaches its maximum lift; if the stall starts
  outboard of 0.7 b/2, the margin is "increased in the ratio of the distance from the center of the
  wing" to 0.7 b/2. Anderson's reason: that margin gives positive damping in roll at the stall, which
  should prevent a wing from dropping suddenly [TN713, p. 4].

NeuralFoil is optimistic about the maximum lift below Re 100k (E387 at Re 60k: 0.92 against 0.66
measured; its docs: "Below 100,000, rely on neither NeuralFoil nor XFoil without a measurement"
[NF]). If it errs alike at every station, the margin, a difference, holds; but its error grows as the
Reynolds number falls, and so toward the tip, whose chord is the smallest, and on the slower inner
wing in a turn. So the real c_l,max falls faster toward the tip than computed: the real stall starts
farther outboard, and the real margin at 0.7 b/2 is smaller than computed.

Every function works with numbers and with CasADi expressions (`aerosandbox.numpy`), with no
branches on their values: the minimum and maximum here are smooth (weighted by a softmax).

    [TN713] R. F. Anderson, "A comparison of several tapered wings designed to avoid tip stalling",
            NACA TN 713, 1939.
    [R572]  R. F. Anderson, "Determination of the characteristics of tapered wings", NACA Report 572, 1936.
    [PS2000] W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic lifting-line
            theory", Journal of Aircraft 37(4), 2000.
    [NF]    P. Sharpe, NeuralFoil documentation, "Limits"; arXiv 2503.16323.
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)

TN713_MARGIN = 0.1  # c_l,max - c_l at 0.7 b/2 at the wing's maximum lift [TN713]
TN713_ETA = 0.7  # Where TN 713 takes the margin, as a fraction of the half-span
STALL_DROP = 0.05  # A section has stalled once its c_l falls this far below its running maximum
# NeuralFoil's c_l is sampled on this grid of angles of attack [deg] to find its maximum. Every section's
# peak lies inside it on Feather's airfoils (at Re 10k-50k, at 6-8 deg; without a laminar bubble, at Re
# below 10k, near 17 deg).
CL_MAX_ALPHAS = onp.arange(0.0, 20.01, 0.5)
# Each section's lift law is the secant of its c_l curve from its own angle of attack to its maximum
# (`_secant_to_stall`), and spans at least LIFT_SECANT degrees: within that of the maximum, past the laminar
# bubble's jump, NeuralFoil's c_l is nearly straight. The first pass starts there.
LIFT_SECANT = 2.0  # [deg]
SOFTNESS_CL = 0.01  # Of the smooth maxima of c_l [-]: about the change of c_l over one step of the grid
ITERATIONS = 8  # Passes of the lifting line that bring each section's lift law to its own angle of attack
RELAXATION = 0.3  # Of each pass's new angles of attack: with more, sections at the laminar bubble's jump in c_l flip
SIDES = ("right", "left")
SOFTNESS_ALPHA = 0.1  # Of the smooth minimum over the span of the angle-of-attack margin to stall [deg]
# The linear method (Anderson, NACA R-572, on which TN 713 rests; `stall_margins`' default): each section's lift
# law is NeuralFoil's c_l secant between these angles of attack [deg], where it is attached; a slope floor far
# below any real section's (2 pi per radian is 0.11 per degree), and one on the strips' lift per degree, keep it
# finite on the optimizer's wildest iterates. The secant method's passes divided by slopes that ran to zero there
# (round 12, 2026-12-27: stall onsets of -16,000 deg).
LINEAR_ALPHAS = (0.0, 4.0)
LINEAR_SLOPE_FLOOR = 0.03  # [1/deg]
CL_PER_ALPHA_FLOOR = 0.01  # [1/deg]


def _sigmoid(x):
    return 0.5 * (1 + np.tanh(x / 2))


def _length(x) -> int:
    return np.length(x) if np.is_casadi_type(x) else onp.size(x)


def _at_stations(x, n: int):
    """`x` at each of `n` stations: a number for all, or already an array."""
    return x * onp.ones(n) if onp.ndim(x) == 0 and not np.is_casadi_type(x) else x


def _interpolation_matrix(eta, at) -> onp.ndarray:
    """The matrix that interpolates values at stations `eta` linearly to positions `at` (both numbers)."""
    eye = onp.eye(len(eta))
    return onp.stack([onp.interp(at, eta, eye[:, j]) for j in range(len(eta))], axis=1)


def strips(eta, strips_per_panel: int = 2) -> dict:
    """
    The lifting line's strips along a half-span with stations at `eta` (fractions of the half-span, root
    to tip, numbers): each panel between two stations cut into `strips_per_panel` equal strips, so that
    the wing is straight between stations, as built. Returns their edges and centers (fractions of the
    half-span) and the matrices that interpolate station values to them.
    """
    eta = onp.asarray(eta, dtype=float)
    fractions = onp.arange(strips_per_panel) / strips_per_panel
    edges = onp.concatenate([eta[:-1, None] + fractions * onp.diff(eta)[:, None]]).ravel()
    edges = onp.append(edges, eta[-1])
    centers = (edges[1:] + edges[:-1]) / 2
    return dict(
        edges=edges,
        centers=centers,
        to_edges=_interpolation_matrix(eta, edges),
        to_centers=_interpolation_matrix(eta, centers),
    )


def steady_turn(velocity, alpha, beta, bank_angle, flight_path_angle=0.0, g: float = 9.81) -> asb.OperatingPoint:
    """
    The operating point of a steady turn, with its body rates, as `asb.Trim` sets them: the airplane
    rotates about the vertical at g tan(bank) / V. Angles [deg]; positive bank is a turn to the right.
    """
    op_point = asb.OperatingPoint(velocity=velocity, alpha=alpha, beta=beta)
    turn_rate = g * np.tand(bank_angle) / velocity  # [rad/s]
    down = (
        -np.sind(flight_path_angle),
        np.cosd(flight_path_angle) * np.sind(bank_angle),
        np.cosd(flight_path_angle) * np.cosd(bank_angle),
    )
    op_point.p, op_point.q, op_point.r = op_point.convert_axes(
        *[turn_rate * component for component in down], from_axes="wind", to_axes="body"
    )
    return op_point


def _section_frames(dihedral, twist, side):
    """Unit chord (leading to trailing edge) and normal (up) vectors of sections of one half, side +1 for
    the right half and -1 for the left one, twisted `twist` [deg] nose-up: lists of three arrays."""
    up = [0.0, -side * np.sind(dihedral), np.cosd(dihedral)]
    chord = [np.cosd(twist) - 0 * twist, *[-np.sind(twist) * u for u in up[1:]]]
    normal = [np.sind(twist), *[np.cosd(twist) * u for u in up[1:]]]
    return chord, normal


def local_flow(op_point: asb.OperatingPoint, eta, half_span, twist, dihedral, x=0.0, xyz_ref=(0.0, 0.0, 0.0)) -> dict:
    """
    The flow that sections of the wing see, without the wing's own downwash: at fractions `eta` of the
    half-span (numbers or expressions, along the surface), at `x` [m] along their chords, with their
    twist `twist` [deg, nose-up], on halves of dihedral `dihedral` [deg]; `xyz_ref` is the center of the
    rotation (the CG). Returns, for the right half and then the left one ("right", "left"), each a dict of
    `speed` (in the section's plane) [m/s] and `alpha` (geometric) [deg].
    """
    out = {}
    freestream = op_point.compute_freestream_velocity_geometry_axes()
    for side, name in ((1, "right"), (-1, "left")):
        y = eta * half_span
        points = [x - xyz_ref[0] + 0 * y, side * y * np.cosd(dihedral) - xyz_ref[1], y * np.sind(dihedral) - xyz_ref[2]]
        rotation = op_point.compute_rotation_velocity_geometry_axes(np.stack(points, axis=1))
        u = [freestream[k] + rotation[:, k] for k in range(3)]
        chord, normal = _section_frames(dihedral, twist, side)
        along = sum(u[k] * chord[k] for k in range(3))
        across = sum(u[k] * normal[k] for k in range(3))
        out[name] = dict(speed=(along**2 + across**2) ** 0.5, alpha=np.arctan2d(across, along))
    return out


def lifting_line(
    op_point: asb.OperatingPoint,
    eta,
    half_span,
    chord,
    twist,
    dihedral,
    lift_slope,
    zero_lift_alpha,
    x=0.0,
    xyz_ref=(0.0, 0.0, 0.0),
    strips_per_panel: int = 2,
) -> dict:
    """
    The section lift coefficients along both halves of a wing, from a linearized lifting line.

    The wing: stations at `eta` (fractions of the half-span `half_span` [m], numbers, root to tip), with
    `chord` [m], total twist `twist` (built-in plus elastic) [deg, nose-up] and quarter-chord position
    `x` [m] there, straight between stations; two flat halves of dihedral `dihedral` [deg]. The flight:
    `op_point` (speed, alpha, beta and body rates p, q, r, as in `asb.OperatingPoint`), rotating about
    `xyz_ref`. Each section's lift: c_l = lift_slope (alpha - zero_lift_alpha), with `lift_slope` [1/deg]
    and `zero_lift_alpha` [deg] at the stations, each a pair (right half, left half) of arrays.

    The circulation of strip i is G_i = V_i c_i c_l,i / 2 (Kutta-Joukowski, with V_i the speed in the
    section's plane), and its angle of attack is its geometric one plus the normal velocity that all
    horseshoes induce there, over V_i. Since c_l is affine in the angle of attack, and so in the
    freestream's, the solution is too: `cl` at `op_point.alpha` and `cl_per_alpha` per degree of it.

    Returns a dict: `eta` (strip centers), `width` (of the strips) [m], `chord` [m] and, per half
    ("right", "left"): `cl`, `cl_per_alpha` [1/deg], `speed` [m/s] and `alpha` (geometric) [deg] at the
    strip centers.
    """
    s = strips(eta, strips_per_panel)
    W, We = s["to_centers"], s["to_edges"]
    n = len(s["centers"])
    c = np.dot(W, chord)
    t = np.dot(W, twist)
    x = _at_stations(x, len(eta))
    xc, xe = np.dot(W, x), np.dot(We, x)
    width = onp.diff(s["edges"]) * half_span

    # The flow at the three-quarter chord: there the normal velocity of a pitching (or rolling) section sets
    # its lift, as thin-airfoil theory has it (Pistolesi's theorem)
    flow = local_flow(op_point, s["centers"], half_span, t, dihedral, xc + c / 2, xyz_ref)
    alpha_up = op_point.copy()
    alpha_up.alpha = op_point.alpha + 1
    flow_up = local_flow(alpha_up, s["centers"], half_span, t, dihedral, xc + c / 2, xyz_ref)

    # Horseshoes: bound legs from left to right on the quarter-chord line, trailing legs aft along x.
    # Right half: strips 0..n-1 root to tip; left half: strips n..2n-1, root to tip.
    ye = s["edges"] * half_span
    yc = s["centers"] * half_span
    cos_d, sin_d = np.cosd(dihedral), np.sind(dihedral)
    left_ends = [np.concatenate([xe[:-1], xe[1:]]), np.concatenate([ye[:-1] * cos_d, -ye[1:] * cos_d]),
                 np.concatenate([ye[:-1] * sin_d, ye[1:] * sin_d])]
    right_ends = [np.concatenate([xe[1:], xe[:-1]]), np.concatenate([ye[1:] * cos_d, -ye[:-1] * cos_d]),
                  np.concatenate([ye[1:] * sin_d, ye[:-1] * sin_d])]
    field = [np.concatenate([xc, xc]), np.concatenate([yc * cos_d, -yc * cos_d]), np.concatenate([yc * sin_d, yc * sin_d])]
    m = 2 * n
    repeat = onp.kron(onp.eye(m), onp.ones((m, 1)))  # Field point i, for every vortex j
    tile = onp.kron(onp.ones((m, 1)), onp.eye(m))  # Vortex j, for every field point i
    induced = calculate_induced_velocity_horseshoe(  # All columns: numbers and expressions mix
        *[np.reshape(np.dot(repeat, f), (-1, 1)) for f in field],
        *[np.reshape(np.dot(tile, e), (-1, 1)) for e in left_ends],
        *[np.reshape(np.dot(tile, e), (-1, 1)) for e in right_ends],
        vortex_core_radius=1e-6 * half_span,
    )
    normals = [_section_frames(dihedral, t, side)[1] for side in (1, -1)]
    normal = [np.concatenate([normals[0][k] * onp.ones(n), normals[1][k] * onp.ones(n)]) for k in range(3)]
    # Normal velocity at field point i per unit circulation of horseshoe j
    A = sum(np.reshape(induced[k], (m, m)) * np.reshape(np.dot(repeat, normal[k]), (m, m)) for k in range(3))

    speed = np.concatenate([flow["right"]["speed"], flow["left"]["speed"]])
    slope = np.concatenate([np.dot(W, lift_slope[0]), np.dot(W, lift_slope[1])])  # [1/deg]
    alpha_0 = np.concatenate([np.dot(W, zero_lift_alpha[0]), np.dot(W, zero_lift_alpha[1])])
    alpha = np.concatenate([flow["right"]["alpha"], flow["left"]["alpha"]])
    d_alpha = np.concatenate([flow_up["right"]["alpha"], flow_up["left"]["alpha"]]) - alpha
    # c_l,i - slope_i (180/pi) / V_i sum_j A_ij V_j c_j c_l,j / 2 = slope_i (alpha_i - alpha_0,i)
    cc = np.concatenate([c, c])
    rows = np.reshape(slope * 180 / onp.pi / speed, (m, 1)) @ onp.ones((1, m))  # CasADi does not broadcast
    columns = (np.reshape(speed * cc / 2, (m, 1)) @ onp.ones((1, m))).T
    M = onp.eye(m) - rows * A * columns
    rhs = np.stack([slope * (alpha - alpha_0), slope * d_alpha], axis=1)
    solution = np.linalg.solve(M, rhs)
    cl, cl_per_alpha = solution[:, 0], solution[:, 1]
    out = dict(eta=s["centers"], width=width, chord=c)
    for k, name in enumerate(("right", "left")):
        part = slice(k * n, (k + 1) * n)
        out[name] = dict(
            cl=cl[part], cl_per_alpha=cl_per_alpha[part], speed=speed[part], alpha=alpha[part]
        )
    return out


def section_cl_max(airfoil: asb.Airfoil, Re, model_size: str = "medium") -> dict:
    """
    The maximum lift coefficient of `airfoil` at each Reynolds number of `Re` (an array), from
    NeuralFoil on the grid `CL_MAX_ALPHAS`: a smooth maximum of c_l over the angles of attack before
    the lift first falls `STALL_DROP` below its running maximum. The weights of a softmax over the grid
    give `cl_max` and the angle of attack there, `alpha_cl_max` [deg]; and the secant of the c_l curve
    over the last `LIFT_SECANT` degrees before it, a first lift law near stall: `lift_slope` [1/deg] and
    `zero_lift_alpha` [deg].
    """
    n = _length(Re)
    K = len(CL_MAX_ALPHAS)
    aero = airfoil.get_aero_from_neuralfoil(
        alpha=onp.repeat(CL_MAX_ALPHAS, n),
        Re=np.concatenate([Re] * K),
        model_size=model_size,
    )
    cls = [aero["CL"][k * n : (k + 1) * n] for k in range(K)]
    running, still_flying = cls[0], 1.0
    gates = []
    for cl in cls:
        running = np.softmax(running, cl, softness=SOFTNESS_CL / 2)
        still_flying = still_flying * _sigmoid((cl - (1 - STALL_DROP) * running) / SOFTNESS_CL)
        gates.append(still_flying)
    top = cls[0]
    for cl in cls[1:]:
        top = np.fmax(top, cl)  # Only shifts the exponents: the weights do not depend on it
    weights = [gate * np.exp((cl - top) / SOFTNESS_CL) for gate, cl in zip(gates, cls)]
    total = sum(weights)
    step = int(round(LIFT_SECANT / (CL_MAX_ALPHAS[1] - CL_MAX_ALPHAS[0])))
    cl_max = sum(w * cl for w, cl in zip(weights, cls)) / total
    alpha_cl_max = sum(w * a for w, a in zip(weights, CL_MAX_ALPHAS)) / total
    cl_before = sum(w * cls[max(k - step, 0)] for k, w in enumerate(weights)) / total
    alpha_before = sum(w * CL_MAX_ALPHAS[max(k - step, 0)] for k, w in enumerate(weights)) / total
    lift_slope = (cl_max - cl_before) / (alpha_cl_max - alpha_before)
    return dict(
        cl_max=cl_max,
        alpha_cl_max=alpha_cl_max,
        lift_slope=lift_slope,
        zero_lift_alpha=alpha_cl_max - cl_max / lift_slope,
    )


def _linear_law(airfoil, Re, model_size: str) -> dict:
    """Each section's lift law at its Reynolds number `Re` (an array): NeuralFoil's c_l secant over `LINEAR_ALPHAS`,
    its slope [1/deg] floored smoothly at `LINEAR_SLOPE_FLOOR`, and its zero-lift angle [deg]."""
    n = _length(Re)
    a, b = LINEAR_ALPHAS
    cl = airfoil.get_aero_from_neuralfoil(alpha=onp.repeat([a, b], n), Re=np.concatenate([Re, Re]), model_size=model_size)["CL"]
    slope = np.softmax((cl[n:] - cl[:n]) / (b - a), LINEAR_SLOPE_FLOOR, softness=0.005)
    return dict(lift_slope=slope, zero_lift_alpha=a - cl[:n] / slope)


def _secant_to_stall(airfoil, Re, sections: dict, alpha, model_size: str) -> dict:
    """
    The lift law of each section through its c_l at angle of attack `alpha` [deg] and its maximum: the
    secant of NeuralFoil's c_l curve from `alpha`, or from `LIFT_SECANT` degrees before the maximum if
    that is lower (a smooth minimum), to the maximum. Exact at both ends, across the laminar bubble's
    jump in c_l between them. Returns `lift_slope` [1/deg] and `zero_lift_alpha` [deg].
    """
    alpha_low = np.softmin(alpha, sections["alpha_cl_max"] - LIFT_SECANT, softness=0.25)
    cl_low = airfoil.get_aero_from_neuralfoil(alpha=alpha_low, Re=Re, model_size=model_size)["CL"]
    lift_slope = (sections["cl_max"] - cl_low) / (sections["alpha_cl_max"] - alpha_low)
    return dict(lift_slope=lift_slope, zero_lift_alpha=sections["alpha_cl_max"] - sections["cl_max"] / lift_slope)


def _solve(op_point, eta, half_span, chord, twist, dihedral, airfoil, x, xyz_ref, strips_per_panel, model_size,
           at_stall: bool, iterations: int, method: str = "linear") -> dict:
    """
    The lifting line with NeuralFoil's sections, at `op_point.alpha` or, if `at_stall`, at the stall
    onset. `method` "linear": the section lift laws are NeuralFoil's attached secants (`_linear_law`), one solve
    (Anderson's method, NACA R-572). "secant": they are secants (`_secant_to_stall`) through each section's angle
    of attack in the previous solution, `iterations` times, starting from the secants just below the maximum: closer
    to NeuralFoil's c_l near the maximum, for analysis, but not robust inside an optimization.
    """
    if method not in ("linear", "secant"):
        raise ValueError(f"Unknown method {method!r}")
    eta = onp.asarray(eta, dtype=float)
    N = len(eta)
    x = _at_stations(x, N)
    nu = op_point.atmosphere.kinematic_viscosity()
    stations = local_flow(op_point, eta, half_span, twist, dihedral, x + chord / 2, xyz_ref)
    Re = np.concatenate([stations[s]["speed"] * chord / nu for s in SIDES])
    sections = section_cl_max(airfoil, Re, model_size)
    law = sections
    if method == "linear":
        law, iterations = _linear_law(airfoil, Re, model_size), 0
    alpha_stations = sections["alpha_cl_max"] - LIFT_SECANT  # Where the first lift laws start
    halves = (slice(0, N), slice(N, 2 * N))
    centers = strips(eta, strips_per_panel)["centers"]
    W = _interpolation_matrix(eta, centers)  # Stations to strips
    back = _interpolation_matrix(centers, eta)  # Strips to stations
    n = len(centers)
    for i in range(iterations + 1):
        ll = lifting_line(
            op_point, eta, half_span, chord, twist, dihedral,
            lift_slope=[law["lift_slope"][h] for h in halves],
            zero_lift_alpha=[law["zero_lift_alpha"][h] for h in halves],
            x=x, xyz_ref=xyz_ref, strips_per_panel=strips_per_panel,
        )
        cl = np.concatenate([ll[s]["cl"] for s in SIDES])
        cl_per_alpha = np.concatenate([ll[s]["cl_per_alpha"] for s in SIDES])
        cl_max = np.concatenate([np.dot(W, sections["cl_max"][h]) for h in halves])
        delta, weights = 0.0, None
        if at_stall:
            # The angle of attack each strip has left to its maximum lift; the stall starts at the least
            # of them. A smooth minimum, never below the least.
            to_stall = (cl_max - cl) / np.softmax(cl_per_alpha, CL_PER_ALPHA_FLOOR, softness=0.002)
            weights = np.exp(-(to_stall - np.min(to_stall)) / SOFTNESS_ALPHA)
            weights = weights / np.sum(weights)
            delta = np.sum(weights * to_stall)
            cl = cl + delta * cl_per_alpha
        if i == iterations:
            break
        slope = np.concatenate([np.dot(W, law["lift_slope"][h]) for h in halves])
        alpha_0 = np.concatenate([np.dot(W, law["zero_lift_alpha"][h]) for h in halves])
        alpha_strips = alpha_0 + cl / slope  # Each strip's angle of attack, with the downwash
        alpha_stations = RELAXATION * np.concatenate([np.dot(back, alpha_strips[k * n : (k + 1) * n]) for k in range(2)]) + (
            1 - RELAXATION
        ) * alpha_stations
        law = _secant_to_stall(airfoil, Re, sections, alpha_stations, model_size)
    return dict(ll=ll, cl=cl, cl_max=cl_max, Re=np.concatenate([np.dot(W, Re[h]) for h in halves]), delta=delta,
                weights=weights, n=n)


def section_cl(
    op_point: asb.OperatingPoint,
    eta,
    half_span,
    chord,
    twist,
    dihedral,
    airfoil: asb.Airfoil,
    x=0.0,
    xyz_ref=(0.0, 0.0, 0.0),
    strips_per_panel: int = 2,
    model_size: str = "medium",
    iterations: int = ITERATIONS,
    method: str = "linear",
) -> dict:
    """
    The section lift coefficients along both halves of the wing (see `lifting_line` for the arguments)
    in the flight of `op_point`, with NeuralFoil's c_l curves of `airfoil`, each at its Reynolds number:
    `lifting_line` with each section's lift law the secant from its own angle of attack to its maximum
    lift, found in `iterations` passes. Returns `eta` (strip centers) and per half ("right", "left"):
    `cl`, `cl_max`, `margin` (c_l,max - c_l) and `Re`, at the strip centers.
    """
    sol = _solve(op_point, eta, half_span, chord, twist, dihedral, airfoil, x, xyz_ref, strips_per_panel,
                 model_size, at_stall=False, iterations=iterations, method=method)
    n = sol["n"]
    out = dict(eta=sol["ll"]["eta"])
    for k, s in enumerate(SIDES):
        part = slice(k * n, (k + 1) * n)
        out[s] = dict(cl=sol["cl"][part], cl_max=sol["cl_max"][part], margin=sol["cl_max"][part] - sol["cl"][part],
                      Re=sol["Re"][part])
    return out


def stall_margins(
    op_point: asb.OperatingPoint,
    eta,
    half_span,
    chord,
    twist,
    dihedral,
    airfoil: asb.Airfoil,
    x=0.0,
    xyz_ref=(0.0, 0.0, 0.0),
    strips_per_panel: int = 2,
    model_size: str = "medium",
    iterations: int = ITERATIONS,
    method: str = "linear",
) -> dict:
    """
    NACA TN 713's stall criterion for the wing (see `lifting_line` for the wing's arguments), in the
    flight of `op_point` (speed, sideslip and body rates; its alpha is only a reference): the angle of
    attack is raised until the first section reaches its maximum lift (`section_cl_max`, at its own
    Reynolds number in this flight), and there the margin c_l,max - c_l at 0.7 b/2 of each half must be
    at least 0.1, times eta_stall / 0.7 if the stall starts outboard of 0.7 b/2. The lift laws are as
    in `section_cl`, at the stall onset.

    In a turn to the right (positive bank, `steady_turn`), the right half is the inner wing.

    Returns a dict:
        alpha_stall    the freestream angle of attack at the stall onset [deg]
        CL_stall       the wing's lift coefficient there (lift over q S, S along the surface) [-]
        eta_stall      where the stall starts, as a fraction of the half-span [-]
        right_stall    the share of the stall onset on the right half, 0 to 1 [-]
        margin_07      per half ("right", "left"): c_l,max - c_l at 0.7 b/2 at the stall onset [-]
        required_07    the margin TN 713 requires there [-]
        criterion      per half: margin_07 - required_07, >= 0 if the wing passes [-]
        margin_outboard     per half: the least c_l,max - c_l from 0.7 b/2 to the tip at the stall onset
                            (a smooth minimum) [-]
        criterion_outboard  per half: margin_outboard - required_07 [-]
    TN 713's wings all stalled first at the center (sharp leading edges made them), so its margin at 0.7 b/2
    stood for the whole outer wing. On a wing without such devices the letter of it lets the tip stall
    first: with the stall at eta 0.9 it asks only 0.13 at 0.7 b/2, and wash-in at the tip, which makes the
    tip stall sooner, raises the margin there. `criterion_outboard` holds the margin over the whole outer
    wing, as TN 713's wings had it, and fails whenever the stall starts outboard of 0.7 b/2.
    and `eta` (the strip centers) and per half, in "strips": `cl_stall` (c_l at the stall onset),
    `cl_max` and `Re` at the strip centers.
    """
    sol = _solve(op_point, eta, half_span, chord, twist, dihedral, airfoil, x, xyz_ref, strips_per_panel,
                 model_size, at_stall=True, iterations=iterations, method=method)
    ll, n, weights = sol["ll"], sol["n"], sol["weights"]
    eta_stall = np.sum(weights * onp.concatenate([ll["eta"], ll["eta"]]))
    required = TN713_MARGIN * np.softmax(1.0, eta_stall / TN713_ETA, softness=0.02)
    at_07 = _interpolation_matrix(ll["eta"], onp.array([TN713_ETA]))[0]
    out = dict(alpha_stall=op_point.alpha + sol["delta"], eta_stall=eta_stall, right_stall=np.sum(weights[:n]),
               required_07=required, eta=ll["eta"], margin_07={}, criterion={}, margin_outboard={},
               criterion_outboard={}, strips={})
    lift = 0.0
    for k, s in enumerate(SIDES):
        part = slice(k * n, (k + 1) * n)
        cl_stall, cl_max = sol["cl"][part], sol["cl_max"][part]
        out["margin_07"][s] = np.sum(at_07 * (cl_max - cl_stall))
        out["criterion"][s] = out["margin_07"][s] - required
        outboard = np.concatenate([np.reshape(out["margin_07"][s], (1,)), (cl_max - cl_stall)[onp.flatnonzero(ll["eta"] > TN713_ETA)]])
        least = np.exp(-(outboard - np.min(outboard)) / SOFTNESS_CL)
        out["margin_outboard"][s] = np.sum(least * outboard) / np.sum(least)
        out["criterion_outboard"][s] = out["margin_outboard"][s] - required
        out["strips"][s] = dict(cl_stall=cl_stall, cl_max=cl_max, Re=sol["Re"][part])
        lift = lift + np.sum(cl_stall * ll["chord"] * ll["width"] * ll[s]["speed"] ** 2) * np.cosd(dihedral)
    out["CL_stall"] = lift / (op_point.velocity**2 * 2 * np.sum(ll["width"] * ll["chord"]))
    return out
