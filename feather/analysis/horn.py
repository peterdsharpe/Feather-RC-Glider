"""
The horn on the V-tail's skinned foam: what tears it off, by linear finite elements, and the other ways to mount one.

A piece of a ruddervator round its horn (feather/cad/tail.py), in mm, N and MPa: x aft of the hinge, y along the span from the fin (minus toward the boom, where the panel ends),
z up from the panel's outer face. Bricks of 8 nodes with Wilson's three bending modes each, on a rectilinear grid, one material a cell; the glass skins are
membranes on the foam's two faces. The panel is clamped 20 mm outboard, and the hinge's tape holds its front edge. Unit forces at the hole, superposed (`study`).

The foam tears where its greatest tension, averaged over a cube with sides `reach`, passes its strength: at a foot's edge the elastic stress grows without end as
the cells shrink, and that mean does not. `reach` is twice the critical distance, (toughness / strength)^2 / pi (Taylor's theory of critical distances).
"""

import numpy as np

from feather import hardware as hw

TOUGHNESS = 0.06  # K_Ic of Rohacell 31 [MPa m^0.5] (judged, from PVC foams of its density, 0.06 to 0.08)
FOAM_TENSION = 1.0  # Of Rohacell 31 IG-F [MPa] ([Evonik], from memory: check)
FIN_STRENGTH = 30.0  # Of solid PLA pulled across its printed layers [MPa] (judged: half to two thirds of its 50 along them)
SKIN_STRENGTH = hw.vtail_skins["glass"]["strength"] / 1e6  # [MPa]
SERVO_STALL = 1.0  # What a linear servo of the brick's size pushes at most [N] (judged, high: its maker gives none)
PULL_TEST = dict(rod=100, side=150)  # What each horn is pulled with once it is glued [g]: along its rod, as a stalled servo, and sideways at its hole (judged: a third of what breaks its fin)
KNOCK = np.array([0.0, 1.0, 0.0])
MATERIALS = {1: (hw.vtail_cores["rohacell"]["youngs_modulus"] / 1e6, 0.38), 2: (3000.0, 0.35), 3: (3300.0, 0.35)}  # Foam, epoxy, PLA: (E [MPa], Poisson's ratio)
FOAM, EPOXY, PLA = MATERIALS
GLUE, SLIP = 0.1, 0.15  # Thickness of the epoxy under a foot, and either side of a keel in its slot [mm] (judged)
_CORNERS = np.array([[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], float)
_TENSOR = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])

# The ways to mount it, {id: (name, its parts [mm], minutes that it adds for both sides)} (minutes judged)
SMALL = dict(width=5.0, thickness=0.6, corner=0.0)
WAYS = {
    "foot": ("A wide foot, glued on the skin (chosen)", dict(), 0),
    "narrow": ("A foot 5 mm wide", dict(SMALL), 0),
    "pins": ("That foot, and six pricked holes filled with epoxy", dict(SMALL, pins=6), 6),
    "patch": ("That foot, and a ply of glass over it", dict(SMALL, patch=True), 8),
    "plate": ("That foot, and a plate on the outer face", dict(SMALL, plate=0.6), 5),
    "keel": ("No foot: the fin in a slot, down to the outer skin", dict(width=0.0, corner=0.0, keel=True), 10),
}


def _b_matrix(at, size):
    """Strains (xx, yy, zz, xy, yz, zx) at `at` of a brick with sides `size`, by its 24 displacements and 9 bending modes."""
    p = 1 + _CORNERS * at
    shape = np.stack([_CORNERS[:, 0] * p[:, 1] * p[:, 2], _CORNERS[:, 1] * p[:, 0] * p[:, 2], _CORNERS[:, 2] * p[:, 0] * p[:, 1]], 1) / 8
    grad = np.vstack([shape, np.diag(-2 * np.asarray(at))]) * 2 / size
    B = np.zeros((6, 33))
    for k, (a, b, c) in enumerate(grad):
        B[:, 3 * k:3 * k + 3] = [[a, 0, 0], [0, b, 0], [0, 0, c], [b, a, 0], [0, c, b], [c, 0, a]]
    return B


def _brick(size, material):
    """(stiffness, stress at the middle) by the 24 displacements."""
    E, nu = MATERIALS[material]
    C = np.diag([E / (1 + nu)] * 3 + [E / (2 * (1 + nu))] * 3)
    C[:3, :3] += E * nu / ((1 + nu) * (1 - 2 * nu))
    size = np.array(size)
    K = sum(B.T @ C @ B for B in (_b_matrix(q, size) for q in _CORNERS / 3**0.5)) * np.prod(size) / 8
    modes = np.linalg.solve(K[24:, 24:], K[24:, :24])
    B = _b_matrix(np.zeros(3), size)
    return K[:24, :24] - K[:24, 24:] @ modes, C @ (B[:, :24] - B[:, 24:] @ modes)


def _membrane(dx, dy):
    """(stiffness, stress at the middle) of a skin's rectangle, its threads at 45 deg: soft along x and y, stiff in shear."""
    skin = hw.vtail_skins["glass"]
    E, G, nu, t = skin["youngs_modulus"] / 1e6, skin["shear_modulus"] / 1e6, 0.5, skin["thickness"] * 1e3
    C = np.array([[E, nu * E, 0], [nu * E, E, 0], [0, 0, G * (1 - nu**2)]]) / (1 - nu**2)
    s = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])

    def B(a, b):
        x, y = s[:, 0] * (1 + s[:, 1] * b) / (2 * dx), s[:, 1] * (1 + s[:, 0] * a) / (2 * dy)
        out = np.zeros((3, 8))
        out[0, ::2], out[1, 1::2], out[2, ::2], out[2, 1::2] = x, y, y, x
        return out

    g = 3**-0.5
    return sum(q.T @ C @ q for q in (B(a, b) for a in (-g, g) for b in (-g, g))) * t * dx * dy / 4, C @ B(0, 0)


def _graded(a, b, step, most):
    """From a to b, in steps that grow from `step` to `most`."""
    out, sign = [a], np.sign(b - a)
    while abs(b - out[-1]) > 1.6 * step:
        out.append(out[-1] + sign * step)
        step = min(1.35 * step, most)
    return np.array([*out, b])


def horn(params: dict) -> dict:
    """The horn as drawn (feather/cad/tail.py) [mm], from the hinge and the outer face: the `outline` of its fin, `front` and `length` of its foot, its `width`, its `corner`s' radius, its `thickness`, the `fin`'s, its hole's height `arm`, the
    foam's `depth` under it, and how far inboard of the fin the panel ends, `inboard`, at the foot's middle."""
    from feather.cad import tail

    (x, y), zero, hinge = tail.horn_station(params), tail.hinge_z(params), float(tail.hinge_x(params))
    length, width, thickness = tail.horn_foot
    skin = hw.vtail_skins["glass"]["thickness"] * 1e3
    depth = tail.horn_base(params) - zero - 2 * skin
    return dict(outline=tail.horn_outline(params) - [0, zero + 2 * skin], front=x - hinge, length=length, width=width, thickness=thickness, corner=tail.horn_corner, fin=tail.horn_thickness,
                arm=tail.horn_hole_arm(params) - 2 * skin, depth=depth, inboard=y - float(tail.moving_cut(params, x + length / 2)))


def solve(made: dict, unbonded: float = 0.0, fine: float = 1.0) -> dict:
    """
    The stresses of a horn `made` as `horn` has it, with any of `WAYS`' parts, by unit forces along x, y and z at its hole: of each cell its middle (`x`, `y`, `z`), `volume`, `material` and
    `stress` (6 components, 3 forces); the `skins`' (middle, sides, stress); the hole's `give` [mm/N] along each force. `unbonded`: how much of the glue's width is missing along the foot's inboard edge [mm].
    `fine`: the cells' size, over the usual.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    x0, x1, depth, half, fin = made["front"], made["front"] + made["length"], made["depth"], made["width"] / 2, made["fin"] / 2
    keel, plate = made.get("keel"), made.get("plate")
    ### The grid, finest at the foot's edges
    step, middle = 0.3 * fine, (x0 + x1) / 2
    X = np.unique(np.round(np.r_[_graded(x0, 0, step, 0.8), _graded(x0, middle, step, 0.9), _graded(x1, middle, step, 0.9), _graded(x1, x1 + 12, step, 2.0)], 6))
    near = np.r_[np.linspace(0, fin, 3), fin + SLIP]
    edge = max(half, near[-1])
    if half > near[-1]:
        near = np.r_[near, _graded(half, near[-1], step, 0.6)]
    Y = np.unique(np.round(np.r_[near, _graded(edge, 20, step, 2.0), -near, -_graded(edge, max(made["inboard"], edge + 0.9), step, 1.0)], 6))
    top = depth + (GLUE if half else 0.0)
    Z = np.r_[np.linspace(0, depth, int(round(8 / fine)) + 1), top + np.linspace(0, made["thickness"], 3)[0 if half else 1:]]
    Z = np.r_[[-GLUE - plate, -GLUE] if plate else [], Z, np.arange(Z[-1] + 0.6, made["outline"][:, 1].max() + 0.01, 0.6)]
    Z = np.unique(np.round(Z, 6))
    outer, inner = (int(np.argmin(np.abs(Z - z))) for z in (0, depth))
    ### The cells' materials
    x, y, z = (((a[1:] + a[:-1]) / 2) for a in (X, Y, Z))
    CX, CY, CZ = np.meshgrid(x, y, z, indexing="ij")
    M, foam = np.zeros(CX.shape, int), (CZ > 0) & (CZ < depth)
    M[foam] = FOAM
    r = made["corner"]
    under = (CX > x0) & (CX < x1) & (np.abs(CY) < half) & (np.hypot(np.maximum(np.abs(CX - middle) - (x1 - x0) / 2 + r, 0), np.maximum(np.abs(CY) - half + r, 0)) < max(r, 1e-6) + 1e-9)
    M[under & (CZ > depth) & (CZ < top) & (CY > -half + unbonded)] = EPOXY
    M[under & (CZ > top) & (CZ < top + made["thickness"])] = PLA
    inside = np.zeros(CX.shape, bool)
    for (a, b), (c, e) in zip(made["outline"], np.roll(made["outline"], 1, axis=0)):
        if b != e:
            inside ^= ((b > CZ) != (e > CZ)) & (CX < (c - a) * (CZ - b) / (e - b) + a)
    M[inside & (np.abs(CY) < fin) & (CZ > top)] = PLA
    slot = np.zeros(M.shape[:2], bool)
    if keel:
        along = (CX > x0) & (CX < x1)
        slot = (along & (np.abs(CY) < fin + SLIP))[:, :, 0]
        M[along & (np.abs(CY) < fin + SLIP) & foam] = EPOXY
        M[along & (np.abs(CY) < fin) & foam] = PLA
    for a in np.linspace(x0 + 1.2, x1 - 1.2, made.get("pins", 0) // 2):
        M[(np.abs(CX - a) < 0.45) & (np.abs(np.abs(CY) - half + 0.9) < 0.45) & foam] = EPOXY
    if plate:
        M[under & (CZ < 0) & (CZ > -GLUE)], M[under & (CZ < -GLUE)] = EPOXY, PLA
    ### The stiffness
    def node(i, j, k):
        return (i * len(Y) + j) * len(Z) + k

    i, j, k = np.nonzero(M)
    nodes = np.stack([node(i + (a > 0), j + (b > 0), k + (c > 0)) for a, b, c in _CORNERS], 1)
    dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(i), 24)
    size = np.stack([np.diff(X)[i], np.diff(Y)[j], np.diff(Z)[k]], 1)
    kinds, which = np.unique(np.c_[size.round(6), M[i, j, k]], axis=0, return_inverse=True)
    bricks = [_brick(q[:3], int(q[3])) for q in kinds]
    rows, cols, values, skins = [np.repeat(dofs, 24, axis=1)], [np.tile(dofs, 24)], [np.array([b[0] for b in bricks])[which.ravel()].reshape(len(i), -1)], []

    def skin(level, where):
        a, b = np.nonzero(where)
        n = np.stack([node(a + p, b + q, level) for q in (0, 1) for p in (0, 1)], 1)
        n = (3 * n[:, :, None] + np.arange(2)).reshape(len(a), 8)
        m = [_membrane(np.diff(X)[p], np.diff(Y)[q]) for p, q in zip(a, b)]
        rows.append(np.repeat(n, 8, axis=1)), cols.append(np.tile(n, 8)), values.append(np.array([q[0] for q in m]).reshape(len(a), -1))
        skins.append((x[a], y[b], np.stack([np.diff(X)[a], np.diff(Y)[b]], 1), n, np.array([q[1] for q in m])))

    skin(outer, np.ones(slot.shape, bool))
    skin(inner, ~slot)
    if made.get("patch"):  # A ply over the foot and 5 mm round it, held to the foot's edge by its own stiffness down the step
        on, rim = under[:, :, 0], int(np.argmin(np.abs(Z - top - made["thickness"])))
        skin(inner, (CX[:, :, 0] > x0 - 1.5) & (CX[:, :, 0] < x1 + 5) & (np.abs(CY[:, :, 0]) < half + 5) & ~on)
        skin(rim, on)
        wide = np.gradient(X)
        for side in (-1, 1):
            q = int(np.argmin(np.abs(Y - side * half)))
            for p in np.nonzero((X >= x0 - 1e-6) & (X <= x1 + 1e-6))[0]:
                stiff = hw.vtail_skins["glass"]["youngs_modulus"] / 1e6 * hw.vtail_skins["glass"]["thickness"] * 1e3 * wide[p] / (Z[rim] - Z[inner])
                a, b = 3 * node(p, q, inner) + np.arange(3), 3 * node(p, q, rim) + np.arange(3)
                rows.append(np.r_[a, a, b, b]), cols.append(np.r_[a, b, a, b]), values.append(stiff * np.repeat([1, -1, -1, 1], 3))
    N = 3 * len(X) * len(Y) * len(Z)
    K = sp.csr_matrix((np.concatenate([v.ravel() for v in values]), (np.concatenate([v.ravel() for v in rows]), np.concatenate([v.ravel() for v in cols]))), shape=(N, N))
    ### Clamped outboard, held by the tape in front; the unit forces over the fin's thickness at the hole
    a, b, c = np.meshgrid(*(range(len(v)) for v in (X, Y, Z)), indexing="ij")
    n, held = node(a, b, c), np.zeros(N, bool)
    held[(3 * n[:, -1, :].ravel()[:, None] + np.arange(3)).ravel()] = True
    held[(3 * n[0, :, outer][:, None] + [0, 2]).ravel()] = True
    free = np.setdiff1d(dofs.ravel(), np.nonzero(held)[0])
    hole = node(int(np.argmin(np.abs(X))), np.nonzero(np.abs(Y) <= fin + 1e-6)[0], int(np.argmin(np.abs(Z - made["arm"]))))
    U, F = np.zeros((N, 3)), np.zeros((N, 3))
    for q in range(3):
        F[3 * hole + q, q] = 1 / len(hole)
    U[free] = splu(K[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0).solve(F[free])
    stress = np.einsum("nij,njk->nik", np.array([b[1] for b in bricks])[which.ravel()], U[dofs])
    return dict(x=x[i], y=y[j], z=z[k], size=size, volume=np.prod(size, axis=1), material=M[i, j, k], stress=stress, depth=depth, base=top + (made["thickness"] if half else 0.0), fin=fin, hole=made["arm"], front=x0, rear=x1,
                skins=[(a, b, c, np.einsum("nij,njk->nik", s, U[n])) for a, b, c, n, s in skins], give=np.array([U[3 * hole + q, q].mean() for q in range(3)]),
                glued=float(np.sum(np.prod(size[:, :2], axis=1)[M[i, j, k] == EPOXY])))


def _principal(stress):
    return np.linalg.eigvalsh(stress[..., _TENSOR])


def reach() -> float:
    """[mm], over which the foam's tension is averaged."""
    return 2 * (TOUGHNESS / FOAM_TENSION) ** 2 / np.pi * 1e3 / 2


def _greatest(at, size, stress, side, tension) -> float:
    """The greatest of `tension` of the cells' `stress`, averaged over a box with sides `side` [mm] round each of the 150 where it is highest by itself."""
    half, out = np.maximum(side, 1e-3) / 2, 0.0
    for c in np.argsort(-tension(stress))[:150]:
        inside = np.prod(np.clip(np.minimum(at + size / 2, at[c] + half) - np.maximum(at - size / 2, at[c] - half), 0, None), axis=1)  # Of each cell, in the box
        out = max(out, float(tension((stress * inside[:, None]).sum(0) / inside.sum())))
    return out


def peaks(result: dict, force) -> dict:
    """Under `force` (x, y, z) at the hole [N], the greatest `foam` tension and the greatest in the `skin`s, each averaged over `reach`; and in the `fin`, above its foot, between its layers, averaged as far along it [MPa]."""
    near = lambda x, y: (x > result["front"] - 0.5) & (x < result["rear"] + 3) & (np.abs(y) < 9)  # noqa: E731
    at, size, whole = np.stack([result[k] for k in "xyz"], 1), result["size"], result["stress"] @ force
    q = (result["material"] == FOAM) & near(*at[:, :2].T)
    foam = _greatest(at[q], size[q], whole[q], (reach(),) * 3, lambda s: _principal(s)[..., 2])
    skin = 0.0
    for x, y, area, stress in result["skins"]:
        k = near(x, y)
        skin = max(skin, _greatest(np.c_[x, y][k], area[k], (stress @ force)[k], (reach(),) * 2, lambda t: np.abs(t[..., 0] + t[..., 1]) / 2 + np.hypot((t[..., 0] - t[..., 1]) / 2, t[..., 2])))
    fin = (result["material"] == PLA) & (at[:, 2] > result["base"]) & (at[:, 2] < result["hole"] - 1) & (np.abs(at[:, 1]) < result["fin"])
    fin &= np.abs(at[:, 1]) > np.abs(at[fin, 1]).max() - 1e-6  # Its outermost cells; bending is linear on to its faces
    bent = _greatest(at[fin], size[fin], whole[fin], (reach(), 0, 0), lambda s: np.abs(s[..., 2])) * result["fin"] / np.abs(at[fin, 1]).max()
    return dict(foam=foam, skin=skin, fin=bent)


def rod_force(params: dict, deflection: float) -> np.ndarray:
    """The direction (x, y, z), in the ruddervator's frame, in which its rod pulls the horn when the ruddervator stands at `deflection` [deg] into the V."""
    from feather.cad import tail

    path, turn = tail.pushrod_paths(params, deflection)[1], np.radians(deflection)
    pull = tail.panel_matrix(params)[:3, :3].T @ (path[-2] - path[-1])
    pull = pull / np.linalg.norm(pull)
    return np.array([np.cos(turn) * pull[0] + np.sin(turn) * pull[2], pull[1], np.cos(turn) * pull[2] - np.sin(turn) * pull[0]])


def extra_mass(made: dict, chosen: dict) -> float:
    """What a way weighs over the plain 5 mm foot's [g], a side: PLA, glue and cloth."""
    from feather.cad.pod import pla_density

    def grams(q):
        plan, deep = q["length"] * q["width"] - (4 - np.pi) * q["corner"] ** 2, q["length"] * q["depth"] if q.get("keel") else 0.0
        pla = plan * (q["thickness"] + (q.get("plate") or 0.0)) + deep * q["fin"]
        epoxy = plan * GLUE * (2 if q.get("plate") else 1) + deep * 2 * SLIP + q.get("pins", 0) * np.pi / 4 * q["depth"]
        cloth = (q["length"] + 6.5) * (q["width"] + 10) * hw.vtail_skins["glass"]["areal_density"] * 1e-3 if q.get("patch") else 0.0
        return pla * pla_density * 1e-6 + epoxy * 1.15e-3 + cloth

    return float(grams(made) - grams(chosen))


def ways(params: dict) -> dict:
    """{id: the horn so made}"""
    base = horn(params)
    return {k: {**base, **v[1]} for k, v in WAYS.items()}


def loads_at_failure(result: dict, params: dict) -> dict:
    """{case: {"foam", "skin", "fin": force at the hole that breaks it [N]}}: the rod's pull or push at three deflections, a knock on the fin's top from either side, and a pull straight off the panel."""
    from feather import geometry as geo

    strength = dict(foam=FOAM_TENSION, skin=SKIN_STRENGTH, fin=FIN_STRENGTH)
    travel = float(geo.ruddervator_travel(params))
    rod = {f"rod {deg:+.0f}".replace("+0", "0"): [s * rod_force(params, deg) for s in (1, -1)] for deg in (-travel, 0.0, travel)}
    out = {}
    for case, forces in {**rod, "knock": [KNOCK, -KNOCK], "off": [np.array([0.0, 0, 1])]}.items():
        each = [peaks(result, q) for q in forces]
        out[case] = {k: float(s / max(e[k] for e in each)) for k, s in strength.items()}
    return out


def unbonded_load(made: dict, missing=(1.0, 1.5)) -> float:
    """The knock [N] under which a strip of the foot's edge, `missing` [mm] wide (from, to), that never took the glue starts to run: where the energy that its growth gives up reaches the foam's toughness."""
    (a, b) = (solve(made, unbonded=m, fine=0.8) for m in missing)
    release = (b["give"][1] - a["give"][1]) / (a["glued"] - b["glued"]) / 2  # [N/mm], of 1 N
    return float((TOUGHNESS**2 * 1e3 / MATERIALS[FOAM][0] / release) ** 0.5)


def section(result: dict, force, x: float) -> dict:
    """The cells across the span at `x` [mm], for a picture: each one's (y, z, width, height), its material, and the foam's greatest tension under `force` [MPa]."""
    at = np.unique(result["x"])
    q = result["x"] == at[np.argmin(np.abs(at - x))]
    q &= np.abs(result["y"]) < 7
    return dict(cells=np.c_[result["y"], result["z"], result["size"][:, 1:]][q].round(3).tolist(), material=result["material"][q].tolist(),
                tension=np.maximum(_principal(result["stress"][q] @ force)[:, 2], 0).round(4).tolist())


def study(params: dict) -> dict:
    """What the page shows of it: {way: its loads at failure, its `give` under a knock [mm/N], what it `adds` [g a side], and its `section`}, and the `unbonded` ones of two."""
    made, out = ways(params), {}
    plain = made["narrow"]
    for k, q in made.items():
        r = solve(q)
        out[k] = dict(fails=loads_at_failure(r, params), give=float(r["give"][1]), adds=extra_mass(q, plain), section=section(r, KNOCK, q["front"] + 1.4))
    return dict(ways=out, unbonded={k: unbonded_load(made[k]) for k in ("foot", "narrow")}, depth=made["foot"]["depth"])
