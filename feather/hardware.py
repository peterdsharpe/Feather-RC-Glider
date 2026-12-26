"""
Off-the-shelf parts and materials of Feather, with where each number comes from.

All values are in SI units: meters, kilograms, seconds, newtons, volts, amps, ohms.

Sources:
    [2023]    Peter Sharpe's 2023 build of Feather: measured, or estimated where noted.
    [Buzzard] https://www.buzzardmodels.com/4gram1spro-brick and the pages of its parts.
    [UIUC]    UIUC Propeller Data Site, vol. 2, GWS direct-drive 5x3:
              https://m-selig.ae.illinois.edu/props/volume-2/propDB-volume-2.html
    [DPP]     https://www.dpp-pultrusion.com/en-NL/products/carbon-tube-d300x200
    [PP]      Professional Plastics, carbon rods and tubes data sheet (pultruded, unidirectional).
    [USC]     https://www.uscomposites.com/foam.html (2 lb/ft^3 pour foam)
    [NIST]    NBSIR 81-1654: properties of 32 kg/m^3 polyurethane foam.
    [CNCK]    https://www.cnckitchen.com/blog/colorfabb-lw-pla-testing-foaming-pla
"""

import aerosandbox.numpy as np
import aerosandbox.tools.units as u

g = 9.81  # m/s^2

##### Propulsion and avionics: the Buzzard 4gram 1S PRO-BRICK combo

motor_mass = 4.49e-3  # Happymodel EX1103 6000 kV, with its three-phase wires [2023]
motor_bolts_mass = 4 * 0.075e-3  # [2023]
motor_diameter = 13.5e-3  # [Buzzard]
motor_length = 16e-3  # Including the shaft [Buzzard]
motor_kv = 6000  # rpm/V [Buzzard]
motor_resistance = 0.8  # Effective, with the ESC and wires: (3.5 V - 1.3 V back-EMF) / 2.8 A in the thrust test below
motor_no_load_current = 0.13  # A; Happymodel gives 0.12 to 0.14 A, at an unstated voltage

propeller_mass = 1.54e-3  # GWS EP-5030, 5 x 3 in [2023]
propeller_band_mass = 0.06e-3  # [2023]
propeller_diameter = 5 * u.inch
propeller_pitch = 3 * u.inch
propeller_static_thrust_test = dict(  # GWS EP-5030 on the EX1103 6000 kV, 1S [Buzzard]
    thrust=60e-3 * g,  # 60 grams-force
    current=2.8,
    voltage=3.5,
)

brick_mass = 4.30e-3  # Receiver with a 5 A ESC and two linear servos [2023]; 4.32 g with its power lead [Buzzard]
brick_size = (32.0e-3, 24.25e-3, 7.9e-3)  # Length, width, height [Buzzard]
esc_current_max = 5.0  # A [Buzzard]

battery_mass = 4.61e-3  # 1S 150 mAh LiPo [2023]
battery_size = (38e-3, 12e-3, 7e-3)  # Of a Lectron Pro 160 mAh 1S pack, which is similar [Buzzard]
battery_capacity = 150e-3 * 3600  # Coulombs (150 mAh)
battery_voltage_nominal = 3.7
battery_resistance = 0.1  # Of a new 1S pack of this size: 0.07 to 0.12 ohm
battery_usable_fraction = 0.8  # Of the rated capacity, to leave margin for age and cold

### GWS EP-5030 propeller: thrust and power coefficients versus advance ratio J = V / (n D),
# with n in revolutions per second; CT = T / (rho n^2 D^4), CP = P / (rho n^3 D^5). [UIUC], at 9047 rpm.
propeller_data = dict(
    J=np.array([0.0, 0.062, 0.218, 0.374, 0.406, 0.499, 0.563]),
    CT=np.array([0.111, 0.105, 0.079, 0.049, 0.042, 0.021, 0.0058]),
    CP=np.array([0.046, 0.0447, 0.0396, 0.0316, 0.0293, 0.0224, 0.0170]),
)

##### Small parts, estimated in 2023

linkages_mass = 1.0e-3  # Spectra-line pull-pull linkages, guides and horns
# The printed motor, avionics and wing mounts: 4.15 g as solid prints of feather/cad (LW-PLA, and PLA for
# the motor mount) for the 2023 design, plus 0.85 g of wires and connectors (estimated). 2023 estimate: 7 g.
pod_mass = 5.0e-3
vtail_mount_mass = 0.46e-3  # Printed LW-PLA sleeve at the end of the boom, from feather/cad
glue_fraction = 0.08  # Glue and adapters, as a fraction of the mass of everything else

##### Materials

foam_density = 2 * u.lbm / u.foot ** 3  # 32 kg/m^3: rigid 2 lb/ft^3 polyurethane pour foam [USC]
foam_compressive_strength = 0.28e6  # [NIST]
foam_shear_strength = 0.22e6  # [NIST]
foam_shear_modulus = 2.5e6  # Estimated: no source measured it; Gibson-Ashby scaling of [NIST] moduli

lw_pla_density = 0.40e3  # Foamed LW-PLA as printed [2023]; tests reach 0.44-0.55 g/cm^3 [CNCK]
lw_pla_youngs_modulus = 0.9e9  # At 44% of solid density [CNCK]

### Wing spar: a pultruded carbon tube, 2 mm outer and 1 mm inner diameter. The 2023 build used a 3 x 2 mm
# tube (5.6 g/m [DPP]), which is about 8 times stronger than this wing needs; the 2 x 1 mm tube still has a
# margin of 2.7 at the ultimate load and bends 4% of the half-span at 1 g (feather/analysis/structures.py).
spar_outer_diameter = 2e-3
spar_inner_diameter = 1e-3
spar_linear_density = 1550 * np.pi / 4 * (spar_outer_diameter**2 - spar_inner_diameter**2)  # 3.65 g/m
spar_youngs_modulus = 127e9  # Flexural, minimum [PP]
spar_flexural_strength = 1.37e9  # Minimum [PP]
spar_foam_cover = 0.5e-3  # Foam between the spar and the surface, on each side, so that it casts in

### Tail boom: the Buzzard "p000" tapered carbon tube (Skyshark Zeroair, high-modulus, wrapped)
boom_length_max = 826e-3  # The tube on hand [2023]
boom_mass_per_length = 7.0e-3 / boom_length_max  # 7.0 g for 826 mm [Buzzard]
boom_outer_diameter_front = 6.7e-3  # [Buzzard]
boom_inner_diameter_front = 6.2e-3
boom_outer_diameter_rear = 5.2e-3
boom_inner_diameter_rear = 4.4e-3
boom_youngs_modulus = 200e9  # High-modulus carbon, estimated

##### The V-tail of the 2023 design: two flat panels printed in LW-PLA, each with a living hinge. They taper
# from 0.9 mm thick at the root to 0.1 mm at the tip, 0.5 mm on average (measured on the 2023 STL).

vtail_mass = 4.26e-3  # Both panels, with their hinges and horns [2023]
vtail_planform = dict(  # One panel, measured from its root along its surface [2023]
    x_le=np.array([0, 0.28, 0.63, 0.93, 1.25, 1.75]) * u.inch,
    y_le=np.array([0, 2, 4, 5, 5.58, 6]) * u.inch,
    chord=np.array([2.75, 2.50, 2.06, 1.72, 1.36, 0.75]) * u.inch,
)
vtail_hinge_x_over_c = 0.6  # Estimated from the 2023 drawing
