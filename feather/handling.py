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
- The optimizer's criterion (`criterion_damping`) is that margin as the roll disturbance it stands for: a
  roll rate changes each section's angle of attack in proportion to its distance from the center, by 0.1 of
  c_l per 0.7 b/2 here. The sections whose margin is short of that stall; the lift they fail to add, times
  its arm, is the damping in roll the stall costs, taken once a fixed share of the wing's lift slope is gone.
  It may cost no more than on a wing like TN 713's, which stalled at the center (made to by sharp leading
  edges there) with 0.1 at 0.7 b/2, "when stalling started at the center" being the case its damping was
  calculated for [TN713, p. 4]: a margin growing from the center as eta squared (c_l is flat at the plane of
  symmetry) to 0.1 at 0.7 b/2.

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
# `criterion_damping` judges every wing once this share of its lift slope is gone. Judged: enough that no narrow strip's
# stall brings the state on by itself (a pinched chord did, round 14), and still short of the wing's maximum lift. At 0.2
# the criterion told a gentle stall from a harsh one only while it failed: past zero it soon levels off (+0.09 to +0.10 for
# wings that keep 36% to 81% of their damping in roll near C_L,max by the nonlinear lifting line), and the optimizer met any
# margin on it without a gentler stall. At 0.4 those wings score +0.03 to +0.21. Over 17 such wings the ranks agree with
# the nonlinear lifting line's best there (Spearman 0.94, against 0.77 at 0.2); over 12 plain tapered ones, equally (0.83, 0.85).
STALLED_SHARE = 0.4
STALL_WIDTH = 0.25  # [deg] Of the sigmoid by which a strip's lift slope goes: a section's peak rounds off over about 1 deg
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


def _alpha_at_stalled_share(to_stall, lift_slope):
    """
    The angle of attack [deg] at which `STALLED_SHARE` of the lift slope of a wing's strips is gone: a weighted quantile
    of `to_stall`, the angles at which the strips stall [deg], each with its own `lift_slope`, going over
    `STALL_WIDTH`. By bisection and then two Newton steps, which make its first and second derivatives exact.
    """
    share = lift_slope / np.sum(lift_slope)

    def gone(alpha):
        return share * _sigmoid((alpha - to_stall) / STALL_WIDTH)

    low, high = np.min(to_stall) - 20 * STALL_WIDTH, np.max(to_stall) + 20 * STALL_WIDTH
    for _ in range(30):
        middle = (low + high) / 2
        before = np.sum(gone(middle)) < STALLED_SHARE
        low, high = np.where(before, middle, low), np.where(before, high, middle)
    alpha = (low + high) / 2
    for _ in range(2):
        g = gone(alpha)
        alpha = alpha - (np.sum(g) - STALLED_SHARE) * STALL_WIDTH / np.sum(g * (1 - g / share))
    return alpha


def _length(x) -> int:
    return np.length(x) if np.is_symbolic(x) else onp.size(x)


def _at_stations(x, n: int):
    """`x` at each of `n` stations: a number for all, or already an array."""
    return x * onp.ones(n) if onp.ndim(x) == 0 and not np.is_symbolic(x) else x


def _cl(airfoil, alpha, Re, model_size: str):
    """
    NeuralFoil's c_l of `airfoil` at each angle of attack [deg] and Reynolds number of `alpha` and `Re` (arrays of one
    length). `airfoil` is one for all stations, or a list of N, one at each: then entry m is station m mod N's, as
    the stations' values run here (each half's N stations in turn, repeated), and each distinct airfoil is analyzed
    at its own entries.
    """
    if not isinstance(airfoil, (list, tuple)) or all(a is airfoil[0] for a in airfoil):
        one = airfoil[0] if isinstance(airfoil, (list, tuple)) else airfoil
        return one.get_aero_from_neuralfoil(alpha_deg=alpha, Re=Re, model_size=model_size)["CL"]
    N, M = len(airfoil), _length(Re)
    alpha = alpha * onp.ones(M) if onp.ndim(alpha) == 0 and not np.is_symbolic(alpha) else alpha
    groups = {}  # Entries of each distinct airfoil
    for m in range(M):
        groups.setdefault(id(airfoil[m % N]), (airfoil[m % N], []))[1].append(m)
    parts, order = [], []
    for a, entries in groups.values():
        parts.append(a.get_aero_from_neuralfoil(alpha_deg=alpha[entries], Re=Re[entries], model_size=model_size)["CL"])
        order.extend(entries)
    where = onp.argsort(onp.array(order))  # Of each entry in the parts, in order
    return np.concatenate(parts)[where.tolist()]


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
    op_point = asb.OperatingPoint(velocity=velocity, alpha_deg=alpha, beta_deg=beta)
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
    collocation: str = "quarter",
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
    freestream's, the solution is too: `cl` at `op_point.alpha_deg` and `cl_per_alpha` per degree of it.

    `collocation` "quarter": Prandtl's, each strip's induced angle taken on the bound-vortex line and added to its lift
    law's angle of attack. On a swept or kinked quarter-chord line the neighbours' bound legs then induce flow there
    that grows without bound as the strips refine (a waisted, swept wing's span efficiency moved from 0.617 to 0.582
    between 2 and 4 strips a panel). "weissinger": each strip's control point lies a c / (4 pi) behind its bound
    vortex, with a its lift slope per radian, and the flow is tangent there to the section's zero-lift line: in 2D its
    own bound vortex then gives c_l = a (alpha - alpha_0) exactly (Weissinger's 3/4-chord rule for a = 2 pi; AVL
    corrects the lift slope the same way, CLAF), and the 3D flow of a swept or kinked line converges. With it, the
    dict also holds `gamma` and `gamma_per_alpha`, the strips' circulation [m^2/s] (right half, then left) and its
    change per degree, and `trefftz`, the normal velocity far downstream at each strip per unit circulation of each,
    for the induced drag (`induced_drag`).

    Returns a dict: `eta` (strip centers), `width` (of the strips) [m], `chord` [m] and, per half
    ("right", "left"): `cl`, `cl_per_alpha` [1/deg], `speed` [m/s] and `alpha` (geometric) [deg] at the
    strip centers.
    """
    if collocation not in ("quarter", "weissinger"):
        raise ValueError(f"Unknown collocation {collocation!r}")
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
    alpha_up.alpha_deg = op_point.alpha_deg + 1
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
    slope = np.concatenate([np.dot(W, lift_slope[0]), np.dot(W, lift_slope[1])])  # [1/deg]
    cc = np.concatenate([c, c])
    x_field = np.concatenate([xc, xc])
    if collocation == "weissinger":  # a c / (4 pi) behind the bound vortex, a per radian
        x_field = x_field + slope * 180 / onp.pi * cc / (4 * onp.pi)
    field = [x_field, np.concatenate([yc * cos_d, -yc * cos_d]), np.concatenate([yc * sin_d, yc * sin_d])]
    m = 2 * n
    repeat = onp.kron(onp.eye(m), onp.ones((m, 1)))  # Field point i, for every vortex j
    tile = onp.kron(onp.ones((m, 1)), onp.eye(m))  # Vortex j, for every field point i
    induced = calculate_induced_velocity_horseshoe(  # All columns: numbers and expressions mix
        *[np.reshape(np.dot(repeat, f), (-1, 1)) for f in field],
        *[np.reshape(np.dot(tile, e), (-1, 1)) for e in left_ends],
        *[np.reshape(np.dot(tile, e), (-1, 1)) for e in right_ends],
        vortex_core_radius=1e-6 * half_span,
        trailing_vortex_core_radius=1e-12 * half_span,  # Not widened far downstream (`lifting_line`)
    )
    normals = [_section_frames(dihedral, t, side)[1] for side in (1, -1)]
    normal = [np.concatenate([normals[0][k] * onp.ones(n), normals[1][k] * onp.ones(n)]) for k in range(3)]
    # Normal velocity at field point i per unit circulation of horseshoe j
    A = sum(np.reshape(induced[k], (m, m)) * np.reshape(np.dot(repeat, normal[k]), (m, m)) for k in range(3))

    speed = np.concatenate([flow["right"]["speed"], flow["left"]["speed"]])
    alpha_0 = np.concatenate([np.dot(W, zero_lift_alpha[0]), np.dot(W, zero_lift_alpha[1])])
    alpha = np.concatenate([flow["right"]["alpha"], flow["left"]["alpha"]])
    d_alpha = np.concatenate([flow_up["right"]["alpha"], flow_up["left"]["alpha"]]) - alpha
    columns = (np.reshape(speed * cc / 2, (m, 1)) @ onp.ones((1, m))).T  # CasADi does not broadcast
    # An antisymmetric twist, as of ailerons: +eta deg on the right half, -eta deg on the left, for `induced_drag`
    anti = onp.concatenate([s["centers"], -s["centers"]])
    if collocation == "quarter":
        # c_l,i - slope_i (180/pi) / V_i sum_j A_ij V_j c_j c_l,j / 2 = slope_i (alpha_i - alpha_0,i)
        rows = np.reshape(slope * 180 / onp.pi / speed, (m, 1)) @ onp.ones((1, m))
        M = onp.eye(m) - rows * A * columns
        rhs = np.stack([slope * (alpha - alpha_0), slope * d_alpha, slope * anti], axis=1)
    else:
        # Tangency at the control points: sum_j A_ij V_j c_j c_l,j / 2 = -V_i (alpha_i - alpha_0,i) pi/180
        M = A * columns
        rhs = np.stack([-speed * (alpha - alpha_0) * onp.pi / 180, -speed * d_alpha * onp.pi / 180,
                        -speed * anti * onp.pi / 180], axis=1)
    solution = np.linalg.solve(M, rhs)
    cl, cl_per_alpha, cl_per_anti = solution[:, 0], solution[:, 1], solution[:, 2]
    out = dict(eta=s["centers"], width=width, chord=c)
    if collocation == "weissinger":
        # Far downstream (the Trefftz plane) the trailing legs are infinite lines and the bound legs are gone
        far = [1e3 * half_span + 0 * yc, *field[1:]]
        far = [np.concatenate([far[0], far[0]]), far[1], far[2]]
        induced_far = calculate_induced_velocity_horseshoe(
            *[np.reshape(np.dot(repeat, f), (-1, 1)) for f in far],
            *[np.reshape(np.dot(tile, e), (-1, 1)) for e in left_ends],
            *[np.reshape(np.dot(tile, e), (-1, 1)) for e in right_ends],
            vortex_core_radius=1e-6 * half_span,
            trailing_vortex_core_radius=1e-12 * half_span,  # Not widened far downstream (`lifting_line`)
        )
        out["trefftz"] = sum(np.reshape(induced_far[k], (m, m)) * np.reshape(np.dot(repeat, normal[k]), (m, m)) for k in range(3))
        out["gamma"] = speed * cc / 2 * cl
        out["gamma_per_alpha"] = speed * cc / 2 * cl_per_alpha
        out["gamma_per_anti"] = speed * cc / 2 * cl_per_anti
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
    CL = _cl(airfoil, onp.repeat(CL_MAX_ALPHAS, n), np.concatenate([Re] * K), model_size)
    cls = [CL[k * n : (k + 1) * n] for k in range(K)]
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
    cl = _cl(airfoil, onp.repeat([a, b], n), np.concatenate([Re, Re]), model_size)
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
    cl_low = _cl(airfoil, alpha_low, Re, model_size)
    lift_slope = (sections["cl_max"] - cl_low) / (sections["alpha_cl_max"] - alpha_low)
    return dict(lift_slope=lift_slope, zero_lift_alpha=sections["alpha_cl_max"] - sections["cl_max"] / lift_slope)


def _solve(op_point, eta, half_span, chord, twist, dihedral, airfoil, x, xyz_ref, strips_per_panel, model_size,
           at_stall: bool, iterations: int, method: str = "linear") -> dict:
    """
    The lifting line with NeuralFoil's sections, at `op_point.alpha_deg` or, if `at_stall`, at the stall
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
            collocation="weissinger" if method == "linear" else "quarter",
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


def induced_drag(
    op_point: asb.OperatingPoint,
    eta,
    half_span,
    chord,
    twist,
    dihedral,
    airfoil: asb.Airfoil,
    x=0.0,
    xyz_ref=(0.0, 0.0, 0.0),
    zero_lift_shift=0.0,
    lift=None,
    rolling_moment=None,
    strips_per_panel: int = 2,
    model_size: str = "medium",
    law: dict = None,
) -> dict:
    """
    The wing's induced drag in the flight of `op_point` (see `lifting_line` for the wing's arguments; `x` is the
    quarter chord's), from the linear lifting line with Weissinger's collocation and each section's attached lift law
    from NeuralFoil at its own Reynolds number (`_linear_law`, or `law`: lift_slope and zero_lift_alpha, each 2N, right
    half then left), the stations' zero-lift angles shifted by `zero_lift_shift` [deg] (by the aft section's flex,
    say); the drag in the Trefftz plane, from the strips' circulation. This sees what the spanwise load does: twist, taper, a
    waist in the planform, and the slow inner wing of a turn, which AeroBuildup (4.5.0) does not: it takes the induced
    drag from a span efficiency of the planform (on a wing with 6.6 deg of washout and a waist near the tip, 0.94 where
    the vortex lattice found 0.60 and this 0.62; .scratch/induced-2026-12-28).

    With `lift` [N] (both halves, each in its own plane), the drag at that lift: the lifting line's circulation is
    affine in its angle of attack, so its lift is too and its drag quadratic, and the angle at which its lift is `lift`
    follows from its lift slope, never from a lift that can pass through zero; the drag is taken there. With
    `rolling_moment` [N m] too (about the x axis through the root, positive raising the right half), an antisymmetric
    twist (as of ailerons, `lifting_line`) is added until the lifting line's rolling moment is that: in a trimmed
    turn, the moment that the wing carries there. Without it, the lifting line's own response to the trim's sideslip
    and rates, which differs from the trim's model, left it a rolling moment that nothing balances, whose drag ran
    away at odd iterates (a span efficiency of 0.026 in a turn). So the drag belongs to the lift that a trim carries, not to the lifting line's own lift at the
    trim's angle of attack (its lift law is a secant over 0-4 deg).

    Returns D [N], L (the strips' lift, both halves, each in its own plane) [N], e, Oswald's span efficiency
    L^2 / (q pi (2 half_span)^2 D) [-], and delta, the shift of the angle of attack [deg].
    """
    eta = onp.asarray(eta, dtype=float)
    N = len(eta)
    x = _at_stations(x, N)
    if law is None:
        nu = op_point.atmosphere.kinematic_viscosity()
        stations = local_flow(op_point, eta, half_span, twist, dihedral, x + chord / 2, xyz_ref)
        Re = np.concatenate([stations[s]["speed"] * chord / nu for s in SIDES])
        law = _linear_law(airfoil, Re, model_size)
    halves = (slice(0, N), slice(N, 2 * N))
    shift = _at_stations(zero_lift_shift, N)
    ll = lifting_line(
        op_point, eta, half_span, chord, twist, dihedral,
        lift_slope=[law["lift_slope"][h] for h in halves],
        zero_lift_alpha=[law["zero_lift_alpha"][h] + shift for h in halves],
        x=x, xyz_ref=xyz_ref, strips_per_panel=strips_per_panel, collocation="weissinger",
    )
    rho = op_point.atmosphere.density()
    width = np.concatenate([ll["width"], ll["width"]])
    speed = np.concatenate([ll[s]["speed"] for s in SIDES])
    arm = onp.concatenate([ll["eta"], -ll["eta"]]) * half_span  # Along each half, signed: the lift's rolling arm
    force = rho * speed * width  # Lift per unit circulation, strip by strip (Kutta and Joukowski)
    L0, L1, La = (np.sum(force * ll[k]) for k in ("gamma", "gamma_per_alpha", "gamma_per_anti"))
    M0, M1, Ma = (np.sum(force * arm * ll[k]) for k in ("gamma", "gamma_per_alpha", "gamma_per_anti"))
    delta, anti = 0.0, 0.0
    if lift is not None and rolling_moment is None:
        delta = (lift - L0) / L1
    elif lift is not None:  # Both: L1 and Ma carry the determinant, La and M1 vanish in straight flight
        det = L1 * Ma - La * M1
        delta = ((lift - L0) * Ma - La * (rolling_moment - M0)) / det
        anti = (L1 * (rolling_moment - M0) - M1 * (lift - L0)) / det
    gamma = ll["gamma"] + delta * ll["gamma_per_alpha"] + anti * ll["gamma_per_anti"]
    # In the Trefftz plane: D = -(rho / 2) sum_i Gamma_i w_i width_i, w the normal velocity there
    D = -0.5 * rho * np.sum(gamma * width * np.dot(ll["trefftz"], gamma))
    L = L0 + delta * L1 + anti * La
    q = op_point.dynamic_pressure()
    return dict(D=D, L=L, e=L**2 / (q * np.pi * (2 * half_span) ** 2 * D), delta=delta, anti=anti)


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
    straight: dict = None,
) -> dict:
    """
    NACA TN 713's stall criterion for the wing (see `lifting_line` for the wing's arguments), in the
    flight of `op_point` (speed, sideslip and body rates; its alpha is only a reference): the angle of
    attack is raised until the first section reaches its maximum lift (`section_cl_max`, at its own
    Reynolds number in this flight), and there the margin c_l,max - c_l at 0.7 b/2 of each half must be
    at least 0.1, times eta_stall / 0.7 if the stall starts outboard of 0.7 b/2. The lift laws are as
    in `section_cl`, at the stall onset.

    In a turn to the right (positive bank, `steady_turn`), the right half is the inner wing. `straight` is then this
    function's result for the same wing in straight flight, for `criterion_damping`.

    Returns a dict:
        alpha_stall    the freestream angle of attack at the stall onset [deg]
        CL_stall       the wing's lift coefficient there (lift over q S, S along the surface) [-]
        L_stall        the wing's lift there [N]
        eta_stall      where the stall starts, as a fraction of the half-span [-]
        right_stall    the share of the stall onset on the right half, 0 to 1 [-]
        margin_07      per half ("right", "left"): c_l,max - c_l at 0.7 b/2 at the stall onset [-]
        required_07    the margin TN 713 requires there [-]
        criterion      per half: margin_07 - required_07, >= 0 if the wing passes [-]
        margin_outboard     per half: the least c_l,max - c_l from 0.7 b/2 to the tip at the stall onset
                            (a smooth minimum) [-]
        criterion_outboard  per half: margin_outboard - required_07 [-]
        damping_kept        of the damping in roll of both halves in TN 713's roll disturbance (0.1 of c_l per 0.7
                            b/2 from the center), the share left once `STALLED_SHARE` of the wing's lift slope is
                            gone [-]
        criterion_damping   damping_kept, less that of a center-stalling wing with 0.1 at 0.7 b/2 at the same state;
                            in a turn (with `straight`), of that wing in the same turn: >= 0 if the wing loses no
                            more [-]
    TN 713's wings all stalled first at the center (sharp leading edges made them), so its margin at 0.7 b/2
    stood for the whole outer wing. On a wing without such devices the letter of it lets the tip stall
    first: with the stall at eta 0.9 it asks only 0.13 at 0.7 b/2, and wash-in at the tip, which makes the
    tip stall sooner, raises the margin there. `criterion_outboard` holds the margin over the whole outer
    wing, as TN 713's wings had it, and fails whenever the stall starts outboard of 0.7 b/2. But it is a
    step at 0.7 b/2, and the optimizer met it with a planform that steps there too (round 12, attempt 7: a
    chord waist at eta 0.59, where the stall started, and a bulge to 1.4 times the elliptic chord at 0.81).
    The margin is for damping in roll: a roll rate p changes a section's angle of attack by p y / V, in
    proportion to its distance from the center, so the margin that keeps a section flying in a roll
    disturbance grows in that proportion. Asked of every section, that margin cannot be had near the
    root, where c_l is flat; but there the arm is short. `criterion_damping` weighs each section's shortfall
    by the lift it fails to add and its arm, and allows what the center-stalling wing loses.

    The state it weighs them at is one of the whole wing, not the stall onset. At the onset (until round 14) a
    pinched chord passed: its narrow strip stalled alone, early, while all others still had margin (wing A_large, the
    chord at 80% of the half-span pinched by 19 mm: +0.005, and -0.507 with the pinch filled), yet AeroSandbox's
    `NonlinearLiftingLine` gives the two wings the same damping near the stall (14 and 15% of the attached one, from
    0.9 of C_L,max to C_L,max). Now they get -0.380 and -0.382. Wings that pass clearly keep 70-90% there. A strip past
    its stall loses all that the disturbance would add, and no more. On design_2026's wing made rectangular at its area
    it scores +0.055 untwisted and +0.153 with 2 deg of linear washout; tapered 0.5, it needs about 3.5 deg to reach 0, as
    by the letter of TN 713 at 0.7 b/2, and 6 deg to reach 0.15. The optimizer asks for more than 0
    (`design.Settings.stall_progression_min`): the marginal wing's stall is not gentle.

    In a turn the slow inner half stalls first on every planform: no reference that stalls at the center on both
    halves at once can be met there within reason (a rectangle needs 6-8 deg of washout, a taper of 0.7 more than 10),
    and at the stall onset only pinched wings met it. But the outer half goes on damping: in a 25 deg turn the nonlinear
    lifting line keeps 55-80% of the whole wing's damping at 0.90-0.97 of C_L,max, on tapers of 0.35 to 1, washed out
    or not. So the turn may cost what it costs a gentle wing: the marginal wing flies the same turn, each of its strips'
    stall angles shifted as the turn shifts this wing's.

    The other outputs are read at the first strip's stall, by TN 713's letter: a pinch raises `margin_07` and
    `criterion` as it raised the damping's, so no requirement rests on them. The lift there (`L_stall`) does carry
    one: a pinch only lowers it, so it is conservative.
    It also returns `eta` (the strip centers) and, per half, in "strips": `cl_stall` (c_l at the stall onset),
    `cl_max`, `Re` and `to_stall` (the angle of attack from the onset to the strip's own stall [deg]) at the strip centers.
    """
    sol = _solve(op_point, eta, half_span, chord, twist, dihedral, airfoil, x, xyz_ref, strips_per_panel,
                 model_size, at_stall=True, iterations=iterations, method=method)
    ll, n, weights = sol["ll"], sol["n"], sol["weights"]
    eta_stall = np.sum(weights * onp.concatenate([ll["eta"], ll["eta"]]))
    required = TN713_MARGIN * np.softmax(1.0, eta_stall / TN713_ETA, softness=0.02)
    at_07 = _interpolation_matrix(ll["eta"], onp.array([TN713_ETA]))[0]
    out = dict(alpha_stall=op_point.alpha_deg + sol["delta"], eta_stall=eta_stall, right_stall=np.sum(weights[:n]),
               required_07=required, eta=ll["eta"], margin_07={}, criterion={}, margin_outboard={},
               criterion_outboard={}, strips={})
    # Each strip's lift slope [1/deg], and the angle of attack from the stall onset to its own stall [deg]
    slope = np.softmax(np.concatenate([ll[s]["cl_per_alpha"] for s in SIDES]), CL_PER_ALPHA_FLOOR, softness=0.002)
    to_stall = (sol["cl_max"] - sol["cl"]) / slope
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
        out["strips"][s] = dict(cl_stall=cl_stall, cl_max=cl_max, Re=sol["Re"][part], to_stall=to_stall[part])
        lift = lift + np.sum(cl_stall * ll["chord"] * ll["width"] * ll[s]["speed"] ** 2) * np.cosd(dihedral)
    # The damping in roll of both halves in TN 713's roll disturbance, of what it is unstalled, on this wing and on the
    # marginal one, each once `STALLED_SHARE` of its lift slope is gone
    eta_both = onp.concatenate([ll["eta"], ll["eta"]])
    force = np.concatenate([ll["chord"] * ll["width"] * ll[s]["speed"] ** 2 for s in SIDES])  # Lift per unit of c_l
    disturbance = TN713_MARGIN * eta_both / TN713_ETA  # The c_l it adds, or takes on the other half
    marginal = TN713_MARGIN * (eta_both / TN713_ETA) ** 2 / slope
    if straight is not None:
        marginal = marginal + to_stall - np.concatenate([straight["strips"][s]["to_stall"] for s in SIDES])
    kept = []
    for angles in (to_stall, marginal):
        margin = slope * (angles - _alpha_at_stalled_share(angles, force * slope))
        # Each strip adds c_l up to its margin: none past its stall, and no more than the disturbance
        added = SOFTNESS_CL * (np.softplus(margin / SOFTNESS_CL) - np.softplus((margin - disturbance) / SOFTNESS_CL))
        kept.append(np.sum(force * eta_both * added) / np.sum(force * eta_both * disturbance))
    out["damping_kept"], out["criterion_damping"] = kept[0], kept[0] - kept[1]
    out["CL_stall"] = lift / (op_point.velocity**2 * 2 * np.sum(ll["width"] * ll["chord"]))
    out["L_stall"] = 0.5 * op_point.atmosphere.density() * lift
    return out
