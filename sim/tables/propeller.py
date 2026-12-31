"""
What a propeller's disc makes of air that crosses it, by blade elements with the momentum of each ring: a force against the cross flow, as a fin has, and a moment
about the axis square to it, as the blade that goes against the cross flow pulls more than the one that goes with it (the P-factor). Both are means over a turn.

`cross_flow` gives them, and the thrust and torque to hold against the propeller's data. `tests/test_sim_propeller.py` holds it against closed forms.
"""

import numpy as np

RHO, NU = 1.225, 1.46e-5
BLADES = 2


def section_polar(camber, thickness, reynolds):
    """Lift and drag of a blade's section at a few places along it, by NeuralFoil: f(alpha [rad], k) for the k-th of `thickness` and `reynolds`."""
    import aerosandbox as asb

    angles = np.linspace(-20, 25, 91)
    aero = [asb.Airfoil(f"naca{100 * camber:.0f}5{100 * t:02.0f}").get_aero_from_neuralfoil(alpha_deg=angles, Re=re, model_size="medium") for t, re in zip(thickness, reynolds)]
    return lambda alpha, k: (np.interp(np.degrees(alpha), angles, aero[k]["CL"]), np.interp(np.degrees(alpha), angles, aero[k]["CD"]))


def cross_flow(r, chord, pitch, polar, tip, along, n, induced=True, more=0.0):
    """
    Of a propeller of helical `pitch` [m] with its blades' `chord` at radii `r` [m], turning at `n` [1/s] and flying `along` its axis [m/s]: thrust [N], torque [N m], and
    for each m/s of flow across the axis the force against it [N s/m] and the moment [N s]. `more`: angle added to the blade's [rad]; not `induced`: without any
    air that the blades set in motion.
    """
    omega = 2 * np.pi * n
    out = np.zeros((4, len(r)))
    for k, (at, c) in enumerate(zip(r, chord)):
        beta = np.arctan2(pitch / (2 * np.pi), at) + more

        def loads(through, round_):
            """Of one blade per length: along the axis, and against the turning."""
            phi = np.arctan2(through, round_)
            cl, cd = polar(beta - phi, k)
            q = 0.5 * RHO * (through**2 + round_**2) * c
            return q * (cl * np.cos(phi) - cd * np.sin(phi)), q * (cl * np.sin(phi) + cd * np.cos(phi))

        inflow = swirl = 0.0
        rings = 0.0  # What a m/s more of inflow takes off a blade's push by the ring's momentum
        if induced:
            for _ in range(400):
                push, drag = loads(along + inflow, omega * at - swirl)
                f = BLADES / 2 * (tip - at) / (at * max(np.sin(np.arctan2(along + inflow, omega * at)), 1e-3))
                loss = max(2 / np.pi * np.arccos(np.exp(-f)), 0.05)  # Prandtl's, at the tip
                ring = 4 * np.pi * RHO * at * loss / BLADES
                inflow += 0.1 * (np.sqrt(along**2 / 4 + max(push, 0) / ring) - along / 2 - inflow)
                swirl += 0.1 * (drag / (ring * max(along + inflow, 0.1)) - swirl)
            rings = ring * (along + 2 * inflow)
        push, drag = loads(along + inflow, omega * at - swirl)
        # The cross flow comes and goes with the turn, w sin(psi), in the flow against the blade; where a side of the ring pushes more, more air goes through that side
        h = 0.01 * omega * at
        by_round = (np.array(loads(along + inflow, omega * at - swirl + h)) - loads(along + inflow, omega * at - swirl - h)) / (2 * h)
        by_through = (np.array(loads(along + inflow + h, omega * at - swirl)) - loads(along + inflow - h, omega * at - swirl)) / (2 * h)
        inflow_of = by_round[0] / (rings - by_through[0]) if induced else 0.0
        pushes, drags = by_round + by_through * inflow_of
        out[:, k] = BLADES * push, BLADES * drag * at, BLADES / 2 * drags, BLADES / 2 * pushes * at  # The mean of sin^2 is a half
    return np.trapezoid(out, r, axis=1)
