"""
Flutter of the whole free airplane, its V-tail's ruddervators on their pushrods included: a first check, as `asb.AeroelasticAnalysis`
(`structures.wing_aeroelasticity`) has the wing alone, on a rigid tail.

The airplane is a frame of beams, free in space: the half wings on their axis of twist (`structure.on_one_axis`), the boom from the end of the
wing's mount to the tail, and the two tail panels from their sockets, each on the axis of its fixed part. What is ahead of the mount is
rigid. Each ruddervator is a rigid plate on a hinge, held by a spring: its pushrod. The masses are `feather.mass`'s, those of wing and
tail spread over strips.

The air acts on strips, by Theodorsen's theory of a flapping section with a control surface (NACA TR 496, 1935), apparent mass included. His C(k) is R. T.
Jones's two exponentials (NACA TR 681, 1940), which add two states per strip, so that the equations are linear in time and every root at a speed
comes from one eigenvalue problem, damped or not. Each surface's circulation is scaled to its own lift slope in three dimensions.

Left out: gravity, drag and the steady loads (so the phugoid and the spiral are not in it); downwash of the wing on the tail, and the tips' loss
of lift; the free play and the friction of the linkage; the sheet's buckling; and the air's Reynolds number, which is far below what the theory was
compared with: a laminar separation can feed a small vibration that this theory has damped.

Axes: x aft, y right, z up, as `geometry`. A node's six freedoms are its displacement [m] and its rotation [rad].
"""

import numpy as np
from scipy.linalg import eig, eigh
from scipy.optimize import linear_sum_assignment

from feather import design as d
from feather import geometry as geo
from feather import hardware as hw
from feather import mass, structure

JONES = ((0.165, 0.0455), (0.335, 0.3))  # C(s) = 1 - sum of a s / (s + b), s in semichords travelled


def theodorsen(hinge: float) -> dict:
    """T1 to T13 of NACA TR 496 for the section's axis at mid-chord (a = 0) and a hinge at the fraction `hinge` of the chord."""
    c, a = 2 * hinge - 1, 0.0
    r, t = np.sqrt(1 - c * c), np.arccos(c)
    T = {1: -r * (2 + c * c) / 3 + c * t, 3: -(1 / 8 + c * c) * t * t + c * r * t * (7 + 2 * c * c) / 4 - (1 - c * c) * (5 * c * c + 4) / 8,
         4: -t + c * r, 5: -(1 - c * c) - t * t + 2 * c * r * t, 7: -(1 / 8 + c * c) * t + c * r * (7 + 2 * c * c) / 8,
         8: -r * (2 * c * c + 1) / 3 + c * t, 10: r + t, 11: t * (1 - 2 * c) + r * (2 - c), 12: r * (2 + c) - t * (2 * c + 1)}
    T[9] = (r**3 / 3 + a * T[4]) / 2
    T[13] = (-T[7] - (c - a) * T[1]) / 2
    return T


def strip_air(b: float, hinge: float, slope: float, rho: float = structure.RHO) -> tuple:
    """
    The air on a strip of semichord `b` [m], per unit of span, in its freedoms (h: mid-chord, down; alpha: nose up; beta: the surface's trailing edge
    down): the forces on them are -(Ma q'' + U Ca q' + U^2 Ka q) + 2 pi rho b U slope R (C(k) Q), with Q = S1 q' + U S0 q the downwash at the
    three-quarter chord. `slope`: the lift slope over 2 pi. Returns Ma, Ca, Ka (apparent mass, whose own terms in U are all of the plate's that do not
    pass by the wake), R, S1, S0.
    """
    T, c, pi = theodorsen(hinge), 2 * hinge - 1, np.pi
    Ma = rho * b**2 * np.array([[pi, 0, -T[1] * b], [0, pi * b**2 / 8, -(T[7] + c * T[1]) * b**2], [-T[1] * b, 2 * T[13] * b**2, -T[3] * b**2 / pi]])
    Ca = rho * b**2 * np.array([[0, pi, -T[4]], [0, pi * b / 2, (T[1] - T[8] - c * T[4] + T[11] / 2) * b], [0, (-2 * T[9] - T[1] - T[4] / 2) * b, -T[4] * T[11] * b / (2 * pi)]])
    Ka = rho * b**2 * np.array([[0, 0, 0], [0, 0, T[4] + T[10]], [0, 0, (T[5] - T[4] * T[10]) / pi]])
    R = 2 * pi * rho * b * slope * np.array([-1, b / 2, -b * T[12] / (2 * pi)])  # On h, alpha, beta, of U C Q
    return Ma, Ca, Ka, R, np.array([1, b / 2, b * T[11] / (2 * pi)]), np.array([0, 1, T[10] / pi])


def _cross(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


def _carried(r) -> np.ndarray:
    """(6, 6): the motion of a point at `r` from a node that carries it rigidly."""
    return np.block([[np.eye(3), -_cross(r)], [np.zeros((3, 3)), np.eye(3)]])


def _beam(a, b, EI_flap, EI_lag, GJ, normal) -> np.ndarray:
    """(12, 12): stiffness of a straight beam from `a` to `b`; it bends by EI_flap along `normal` and by EI_lag across it; in length it gives next to nothing."""
    L = np.linalg.norm(b - a)
    ex = (b - a) / L
    ez = normal - ex * (normal @ ex)
    ez = ez / np.linalg.norm(ez)
    axes = np.array([ex, np.cross(ez, ex), ez])
    K = np.zeros((12, 12))
    for value, i in ((1e5 / L, 0), (GJ / L, 3)):
        K[np.ix_([i, i + 6], [i, i + 6])] += value * np.array([[1, -1], [-1, 1]])
    for EI, (w, t), s in ((EI_lag, (1, 5), 1), (EI_flap, (2, 4), -1)):
        k = EI / L**3 * np.array([[12, 6 * L * s, -12, 6 * L * s], [6 * L * s, 4 * L**2, -6 * L * s, 2 * L**2],
                                  [-12, -6 * L * s, 12, -6 * L * s], [6 * L * s, 2 * L**2, -6 * L * s, 4 * L**2]])
        K[np.ix_([w, t, w + 6, t + 6], [w, t, w + 6, t + 6])] += k
    T = np.kron(np.eye(4), axes)
    return T.T @ K @ T


class Frame:
    """
    Beams, masses and strips on nodes: `M`, `K` of its freedoms (the free nodes', six each, then the two control surfaces' angles, trailing edge down), and its `strips`.
    """

    def __init__(self):
        self.T, self.elements, self.masses, self.strips, self.free = [], [], [], [], 0

    def _node(self, at, on=None) -> int:
        """A node at `at`: free, or carried by node `on`. Kept as its place, the free node it follows, and how (6, 6)."""
        if on is None:
            self.T.append((at, self.free, np.eye(6)))
            self.free += 1
        else:
            place, master, T = self.T[on]
            self.T.append((at, master, _carried(at - place) @ T))
        return len(self.T) - 1

    def _rows(self, pair, at, where) -> list:
        """Of the point `where`, carried by the middle `at` of the beam between the nodes `pair`: [(free node, (6, 6))]."""
        return [(self.T[n][1], 0.5 * _carried(where - at) @ self.T[n][2]) for n in pair]

    def _mass(self, pair, at, where, m, about_span, flap=None, arm=0.0, normal=None):
        """A mass `m` at `where`, with its moment of inertia about the beam, `about_span`; on a ruddervator, `arm` behind the hinge."""
        span = self.T[pair[1]][0] - self.T[pair[0]][0]
        self.masses.append((self._rows(pair, at, where), m, np.zeros(3) if not np.any(span) else span / np.linalg.norm(span), about_span, flap, arm, normal))

    def _point(self, node, where, m, inertia=None):
        self.masses.append(([(self.T[node][1], _carried(where - self.T[node][0]) @ self.T[node][2])], m, inertia, None, None, 0.0, None))

    def _strip(self, pair, at, point, c, ds, normal, hinge, slope, flap):
        self.strips.append(dict(rows=self._rows(pair, at, point(0.5)), b=c / 2, ds=ds, normal=normal, hinge=hinge if flap is not None else 0.58, slope=slope, flap=flap))

    def _assemble(self):
        n = 6 * self.free + 2
        # (The masses stand between the nodes: a trifle at each, so that no freedom of a node is without any)
        self.M, self.K = np.diag(np.append(np.tile([1e-7] * 3 + [1e-10] * 3, self.free), [0, 0])), np.zeros((n, n))
        for a, b, k, _ in self.elements:
            J = np.zeros((12, n))
            for i, node in enumerate((a, b)):
                _, master, T = self.T[node]
                J[6 * i : 6 * i + 6, 6 * master : 6 * master + 6] += T
            self.K += J.T @ k @ J
        full = lambda rows: sum(np.pad(R, ((0, 0), (6 * f, n - 6 * f - 6))) for f, R in rows)  # noqa: E731
        for rows, m, span, about, flap, arm, normal in self.masses:
            J = full(rows)
            if about is None:  # A point's, with its own inertia
                self.M += m * J[:3].T @ J[:3] + (0 if span is None else J[3:].T @ span @ J[3:])
                continue
            move, turn = J[:3].copy(), span @ J[3:]
            if flap is not None:  # Trailing edge down by beta: what is behind the hinge goes against the normal
                move[:, -2 + flap] -= arm * normal
                turn = self._alpha(J, normal).copy()
                turn[-2 + flap] += 1
            self.M += m * move.T @ move + about * np.outer(turn, turn)
        for s in self.strips:  # (h, alpha, beta) of the freedoms
            J = full(s["rows"])
            s["q"] = np.array([-s["normal"] @ J[:3], self._alpha(J, s["normal"]), np.zeros(n)])
            if s["flap"] is not None:
                s["q"][2, -2 + s["flap"]] = 1

    @staticmethod
    def _alpha(J, normal):
        """Nose up, as the flow along x sees it: -normal . (rotation x ex)."""
        return -(normal[1] * J[5] - normal[2] * J[4])

    def modes(self, rod: float, n: int = 24, air: bool = False) -> tuple:
        """(frequencies [Hz], shapes, stiffness), the rigid motions first, each control surface held by `rod` [N m/rad]; `air`: with the apparent mass of air at rest."""
        K, M = self.K.copy(), self.M
        K[[-2, -1], [-2, -1]] += rod
        if air:
            M = M + sum(s["q"].T @ strip_air(s["b"], s["hinge"], s["slope"])[0] @ s["q"] * s["ds"] for s in self.strips)
        w2, shapes = eigh(K, (M + M.T) / 2)
        return np.sqrt(np.maximum(w2[:n], 0)) / (2 * np.pi), shapes[:, :n], K

    def roots(self, speeds, rod: float, damping: float = 0.0, n: int = 24) -> list:
        """At each of `speeds` [m/s]: (roots [1/s], of the oscillating and the real motions; shapes in the airplane's freedoms), by its first `n` modes, with structural
        `damping` (a ratio of critical, on every elastic mode)."""
        f, V, K = self.modes(rod, n)
        M, K = V.T @ self.M @ V, V.T @ K @ V
        C0 = np.diag(2 * damping * 2 * np.pi * f * np.diag(M))
        out = []
        strips = [(strip_air(s["b"], s["hinge"], s["slope"]), s["q"] @ V, s["ds"], s["b"]) for s in self.strips]
        M = M + sum(q.T @ a[0] @ q * ds for a, q, ds, b in strips)
        C1, K1 = sum(q.T @ a[1] @ q * ds for a, q, ds, b in strips), sum(q.T @ a[2] @ q * ds for a, q, ds, b in strips)
        R = np.array([q.T @ a[3] * ds for a, q, ds, b in strips]).T  # (n, strips)
        S1, S0 = np.array([a[4] @ q for a, q, ds, b in strips]), np.array([a[5] @ q for a, q, ds, b in strips])
        b = np.array([q[3] for q in strips])
        m = len(strips)
        for U in np.atleast_1d(speeds):
            direct = 1 - sum(a for a, _ in JONES)
            A = np.zeros((2 * n + 2 * m, 2 * n + 2 * m))
            A[:n, n : 2 * n] = np.eye(n)
            A[n : 2 * n, :n] = -(K + U**2 * K1) + U * direct * R @ (U * S0)
            A[n : 2 * n, n : 2 * n] = -(C0 + U * C1) + U * direct * R @ S1
            for j, (a, beta) in enumerate(JONES):
                z = slice(2 * n + j * m, 2 * n + (j + 1) * m)
                A[n : 2 * n, z] = U * a * beta * R * (U / b)
                A[z, :n], A[z, n : 2 * n], A[z, z] = U * S0, S1, -np.diag(beta * U / b)
            A[n : 2 * n] = np.linalg.solve(M, A[n : 2 * n])
            w, shapes = eig(A)
            out.append((w, V @ shapes[:n]))
        return out


class Airplane(Frame):
    """
    The whole airplane, free in space; its two control surfaces are the ruddervators, right and left.

    `balance`: how much of each ruddervator's moment of mass about its hinge one weight takes away (0 to 1), `arm` [m] ahead of it and
    `at_span` of the way along it. `skin`: times the
    stiffness of the tail's panels; `boom`: of the boom's in twist; `axis` [chords]: how far ahead
    of `structure.on_one_axis`'s the wing's axis of twist is; `clamp` [m]: where the boom becomes free, by default where the wing's mount ends in the CAD.
    """

    def __init__(self, params: dict, clamp: float = None, balance: float = 0.0, arm: float = 0.015, at_span: float = 0.5, skin: float = 1.0, boom: float = 1.0, axis=0.0,
                 n_wing: int = 10, n_boom: int = 10, n_panel: int = 8):
        from feather.cad import wing_mount

        super().__init__()
        self.params = params
        dsn = d.make_design(params)
        ws = d.wing_structure_of(params)
        props = mass.make_mass_props(params, dsn.airplane, ws)
        ws = structure.on_one_axis(ws, float(structure.helmbold(dsn.wing.aspect_ratio())))
        axis = params["spar_x_over_c"] - ws["spar_x_over_c"] + axis  # Ahead of the spar
        x_spar = float(geo.spar_x(params, 0.0))
        clamp = wing_mount.layout(params)["x_tail"] / 1e3 if clamp is None else clamp
        root = self._node(np.array([x_spar, 0, 0.0]))  # The rigid middle: the mount, and all on the boom ahead of its end

        ### The wing: its own mass, and of the growth the share that is glue in it
        spread, x_cg = structure.mass_per_length(ws)
        grown = 1 + hw.wing_glue_fraction[params["wing_construction"]]
        self.wing_slope = structure.helmbold(dsn.wing.aspect_ratio()) / (2 * np.pi)
        eta = np.linspace(0, 1, n_wing + 1)
        at = lambda v, e: np.interp(e, np.asarray(ws["eta"], float), np.asarray(v, float) * np.ones(len(ws["eta"])))  # noqa: E731
        for side in (1, -1):
            flip = np.array([1, side, 1])
            point = lambda e, x: flip * np.array([float(np.ravel(v)[0]) for v in geo.wing_point(params, e, x)])  # noqa: B023, E731
            chord = lambda e: float(np.ravel(geo.wing_chords(params, np.array([e])))[0])  # noqa: E731
            spar = lambda e: point(e, float(np.ravel(geo.spar_x(params, e))[0]) - float(at(axis, e)) * chord(e))  # noqa: B023, E731
            up = flip * np.array([0, -np.sin(np.radians(params["wing_dihedral"])), np.cos(np.radians(params["wing_dihedral"]))])
            last = self._node(spar(0.0), on=root)
            for e0, e1 in zip(eta, eta[1:]):
                e, here = (e0 + e1) / 2, self._node(spar(e1))
                GJ = float(at(ws["GJ"], e))
                self.elements.append((last, here, _beam(self.T[last][0], self.T[here][0], float(at(ws["EI"], e)), 1e3, GJ, up), "wing"))
                c, ds = chord(e), (e1 - e0) * params["span"] / 2
                le = float(np.ravel(geo.wing_leading_edge_x(params, c, e))[0])
                own = sum(float(at(m, e)) * (float(at(x, e)) - float(at(x_cg, e))) ** 2 for m, x in ws["parts"].values()) * c**2  # Of the parts about their middle [kg m]
                self._strip((last, here), spar(e), lambda x: point(e, le + x * c), c, ds, up, 1.0, self.wing_slope, None)  # noqa: B023
                self._mass((last, here), spar(e), point(e, le + float(at(x_cg, e)) * c), grown * float(at(spread, e)) * ds, grown * own * ds)
                last = here
        ### What is rigid, as points: all but the wing, the panels, and what is aft on the boom
        for name, m in props.items():
            if name.startswith("wing_") or name in ("vtail", "vtail_mount", "boom", "linkages", "glue"):
                continue
            self._point(root, np.array([float(m.x_cg), float(m.y_cg), float(m.z_cg)]), float(m.mass), np.diag([0, float(m.Iyy), float(m.Izz)]))
        self._point(root, np.array([params["wing_chords"][0] / 2, 0, 0]), hw.wing_joint_mass[params["wing_construction"]])
        self._point(root, np.array([(params["x_nose"] + params["wing_chords"][0]) / 2, 0, geo.boom_z(params)]), hw.airframe_extras_mass)
        ### The boom
        x_nose, x_tail = params["x_nose"], params["x_tail"]
        tube = lambda x: [float(v) for v in geo.boom_diameters(params, (x - x_nose) / (x_tail - x_nose))]  # noqa: E731
        along = lambda x: hw.boom_density * np.pi / 4 * (tube(x)[0] ** 2 - tube(x)[1] ** 2) + float(props["linkages"].mass) / (x_tail - x_nose)  # [kg/m]  # noqa: E731
        for x0, x1 in zip(np.linspace(x_nose, clamp, 9), np.linspace(x_nose, clamp, 9)[1:]):
            self._point(root, np.array([(x0 + x1) / 2, 0, geo.boom_z(params)]), along((x0 + x1) / 2) * (x1 - x0))
        x_adapter = float(geo.vtail_adapter(params)["x_front"])
        last, up = self._node(np.array([clamp, 0, geo.boom_z(params)]), on=root), np.array([0.0, 0, 1])
        for x0, x1 in zip(np.linspace(clamp, x_adapter, n_boom + 1), np.linspace(clamp, x_adapter, n_boom + 1)[1:]):
            here = self._node(np.array([x1, 0, geo.boom_z(params)]))
            outer, inner = tube((x0 + x1) / 2)
            I = np.pi / 64 * (outer**4 - inner**4)
            self.elements.append((last, here, _beam(self.T[last][0], self.T[here][0], hw.boom_youngs_modulus * I, hw.boom_youngs_modulus * I, boom * hw.boom_shear_modulus * 2 * I, up), "boom"))
            self._mass((last, here), np.array([(x0 + x1) / 2, 0, geo.boom_z(params)]), np.array([(x0 + x1) / 2, 0, geo.boom_z(params)]), along((x0 + x1) / 2) * (x1 - x0), 0.0)
            last = here
        tail = last
        self.tail = tail
        ### The tail: the adapter, and the panels from its sockets' mouths
        a, panel, h = geo.vtail_adapter(params), structure.vtail_panel(params, params["vtail_sheet_thickness"]), lambda s: float(geo.vtail_hinge_fraction(params, s / params["vtail_panel_span"]))
        self._point(tail, np.array([(x_adapter + x_tail) / 2, 0, geo.boom_z(params)]), float(a["mass"]) + hw.wear_tape_masses["tail"] + 2 * params["vtail_areal_density"] * h(0.0) * params["vtail_chords"][0] * float(a["tab_tip"] - a["tab_root"]) + along(x_tail) * (x_tail - x_adapter))
        self.tail_slope = structure.helmbold(geo.vtail_aspect_ratio(params)) / (2 * np.pi)
        b_tail, mouth, moving = params["vtail_panel_span"], float(a["tab_tip"]), float(geo.vtail_moving_root(params))
        chord = lambda s: float(np.interp(s, np.asarray(geo.vtail_stations(params), float) * b_tail, geo.vtail_chords(params)))  # noqa: E731
        areal = params["vtail_areal_density"]
        self.flap = []
        for k, side in enumerate((1, -1)):
            flip = np.array([1, side, 1])
            point = lambda s, x: flip * np.array([float(v) for v in geo.vtail_point(params, s, x)])  # x aft of the hinge  # noqa: B023, E731
            normal = flip * np.array([float(v) for v in np.subtract(geo.vtail_point(params, 0, 0, 1.0), geo.vtail_point(params, 0, 0, 0.0))])
            s = np.linspace(mouth, b_tail, n_panel + 1)
            axis = lambda s: point(s, -h(s) * chord(s) / 2)  # The middle of the fixed part  # noqa: B023, E731
            last, flap = self._node(axis(mouth), on=tail), dict(mass=0.0, moment=0.0, inertia=0.0)
            for s0, s1 in zip(s, s[1:]):
                mid, ds, here = (s0 + s1) / 2, s1 - s0, self._node(axis(s1))
                c, pair = chord(mid), (last, here)
                hinge = h(mid)
                wide = hinge * c
                self.elements.append((last, here, _beam(self.T[last][0], self.T[here][0], skin * panel["bending_stiffness"] * wide, 1e2, skin * panel["torsional_stiffness"] * wide, normal), "tail"))
                share = np.clip((s1 - moving) / ds, 0, 1)  # Of the strip that the ruddervator runs along
                self._strip(pair, axis(mid), lambda x: point(mid, (x - hinge) * c), c, ds, normal, hinge, self.tail_slope, k if share > 0.5 else None)  # noqa: B023
                self._mass(pair, axis(mid), point(mid, -wide / 2), areal * wide * ds, areal * wide**3 / 12 * ds)
                m, c_f = areal * (c - wide) * ds * share, c - wide
                self._mass(pair, axis(mid), point(mid, c_f / 2), m, m * c_f**2 / 12, k, c_f / 2, normal)
                flap = dict(mass=flap["mass"] + m, moment=flap["moment"] + m * c_f / 2, inertia=flap["inertia"] + m * c_f**2 / 3)
                last = here
            if balance:
                weight, s_at = balance * flap["moment"] / arm, moving + at_span * (b_tail - moving)
                nearest = int(np.clip(round((s_at - mouth) / (b_tail - mouth) * n_panel), 1, n_panel))
                near = len(self.T) - n_panel - 1 + nearest
                self._mass((near, near), axis(s[nearest]), point(s_at, -arm), weight, 0.0, k, -arm, normal)
                flap["weight"] = weight
            self.flap.append(flap)
        self._assemble()


def tracked(speeds, roots, least: float = 2.0) -> list:
    """The oscillating motions over `speeds` that are faster than `least` [Hz] at the first of them: [(roots [1/s] along the speeds)], each followed to the nearest root at the next."""
    swings = [w[w.imag > 0] for w, _ in roots]
    lines = [[x] for x in sorted(swings[0], key=lambda x: x.imag) if x.imag > 2 * np.pi * least]
    for w in swings[1:]:
        ahead = np.array([2 * q[-1] - q[-2] if len(q) > 1 else q[-1] for q in lines])
        i, j = linear_sum_assignment(np.abs(ahead[:, None] - w[None, :]))
        for a, b in zip(i, j):
            lines[a].append(w[b])
    return [np.array(q) for q in lines if len(q) == len(speeds)]


def onset(speeds, roots, least: float = 2.0) -> tuple | None:
    """(speed [m/s], frequency [Hz]) at which a motion faster than `least` [Hz] first grows; None if none does at any of `speeds`."""
    for U, (w, _) in zip(speeds, roots):
        growing = w[(w.imag > 2 * np.pi * least) & (w.real > 1e-4)]
        if len(growing):
            return float(U), float(growing[np.argmax(growing.real)].imag / (2 * np.pi))
    return None


def energies(frame: Frame, shape) -> dict:
    """Where a mode's strain energy is: its shares in the wing, in the boom's bending and twist, and in the tail's panels; and 'symmetric', whether the two sides move alike."""
    out = dict(wing=0.0, boom_bending=0.0, boom_twist=0.0, tail=0.0)
    for a, b, k, part in frame.elements:
        u = np.concatenate([frame.T[i][2] @ shape[6 * frame.T[i][1] : 6 * frame.T[i][1] + 6] for i in (a, b)])
        if part == "boom":  # It lies along x
            twist = k[3, 3] * (u[3] - u[9]) ** 2
            out["boom_twist"] += twist
            out["boom_bending"] += u @ k @ u - twist
        else:
            out[part] += u @ k @ u
    total = sum(out.values())
    middle = shape[:6]  # Of the rigid middle: y, roll and yaw belong to the antisymmetric motions
    return {**{k: float(v / total) for k, v in out.items()}, "symmetric": bool(abs(shape[-1] * shape[-2]) < 1e-30 and np.sum(middle[[2, 4]] ** 2) > np.sum(middle[[1, 3, 5]] ** 2) or shape[-1] * shape[-2] > 0)}


def goland() -> dict:
    """This code on Goland's wing (Goland 1945; Goland and Luke 1948), a uniform cantilever that flutter codes are tested with: its flutter speed [m/s] and frequency [Hz], with the
    137.2 m/s and 70.7 rad/s of the exact solution."""
    span, c, m, inertia, axis, middle = 6.096, 1.8288, 35.71, 8.64, 0.33 * 1.8288, 0.43 * 1.8288
    frame, up, y = Frame(), np.array([0, 0, 1.0]), np.linspace(0, span, 13)
    last = frame._node(np.array([axis, 0, 0.0]))
    for y0, y1 in zip(y, y[1:]):
        here, at = frame._node(np.array([axis, y1, 0.0])), np.array([axis, (y0 + y1) / 2, 0.0])
        frame.elements.append((last, here, _beam(frame.T[last][0], frame.T[here][0], 9.77e6, 1e9, 0.987e6, up), "wing"))
        frame._strip((last, here), at, lambda x: np.array([x * c, at[1], 0.0]), c, y1 - y0, up, 1.0, 1.0, None)  # noqa: B023
        frame._mass((last, here), at, np.array([middle, at[1], 0.0]), m * (y1 - y0), (inertia - m * (middle - axis) ** 2) * (y1 - y0))
        last = here
    frame._assemble()
    frame.K[:6, :6] += 1e10 * np.eye(6)
    frame.M += np.diag(np.append(np.full(6 * frame.free, 1e-2), [1, 1]))  # (For the eigenvalues' sake, at this size)
    speeds = np.arange(120.0, 160.0, 0.5)
    speed, frequency = onset(speeds, frame.roots(speeds, 1e3, 0.0, 12))
    return dict(speed=speed, frequency=frequency, exact_speed=137.2, exact_frequency=70.7 / (2 * np.pi))


def clamped_divergence(airplane: Airplane, rod: float) -> float | None:
    """The speed [m/s] at which the wing twists off with its root held, as `structures.wing_aeroelasticity` has it."""
    kept = airplane.K.copy()
    airplane.K[:6, :6] += 1e6 * np.eye(6)
    try:
        speeds = np.arange(8.0, 25.0, 0.25)
        for U, (w, _) in zip(speeds, airplane.roots(speeds, rod, 0.0, 30)):
            if np.any((np.abs(w.imag) < 1e-6) & (w.real > 1e-3)):
                return float(U)
    finally:
        airplane.K = kept
