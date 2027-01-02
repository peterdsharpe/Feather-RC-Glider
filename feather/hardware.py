"""
Off-the-shelf parts and materials of Feather, with where each number comes from.

All values are in SI units: meters, kilograms, seconds, newtons, volts, amps, ohms.

Sources (checked against the web on 2026-12-26):
    [2023]     Peter Sharpe's 2023 build of Feather: measured, or estimated where noted.
    [Buzzard]  https://www.buzzardmodels.com/4gram1spro-brick and the pages of its parts.
    [UIUC]     UIUC Propeller Data Site, vol. 2, GWS direct-drive 5x3: performance and geometry
               (data/gwsdd_5x3_geom.txt): https://m-selig.ae.illinois.edu/props/volume-2/propDB-volume-2.html
    [Hoerner]  S. F. Hoerner, Fluid-Dynamic Drag, 1965, p. 13-21: stopped propellers.
    [Sprunger] Sprunger, wind-tunnel drag of stopped and windmilling ~14 cm propellers below 5 m/s,
               Goshen College, 2002: https://www.peter2000.co.uk/aviation/misc/prop.pdf
    [DPP]      https://www.dpp-pultrusion.com/en-NL/products/carbon-tube-d200x100 (and d300x200)
    [PP]       Goodwinds / Professional Plastics carbon rod and tube data (pultruded, unidirectional):
               https://goodwinds.com/composite-resources/technical-material-specifications/
    [USC]      https://www.uscomposites.com/foam.html and faq_foam.html (2 lb/ft^3 pour foam)
    [NIST]     NBSIR 81-1654 and NBSIR 83-1684: polyurethane foams of 32 and 64 kg/m^3.
    [Skyshark] https://www.skysharktubes.com/pt-series.html (Zero Air tube)
    [MA]       Model Aviation, balsa grades: https://www.modelaviation.com/balsa
    [KapyCAD]  Printed living hinges in PLA "snap within a few folds" (citing Balderrama-Armendariz,
               2019): flexures of PLA hold only below about 1% strain.
    [HF]       HyperFlight: 5.5 x 3.3 in folding blades, 1.8 g a pair, 1.5 mm pin holes (code HF55X33);
               the Sugar Glider's printed 25.5 mm spinner yoke, 2.4 g (SG-SPINNER); its assembly, 4.2 g.
    [X-57]     NASA NTRS 20200002658: folded propeller blades add about 1.5% of the drag that fixed,
               stopped ones add (full scale).
    [KBlade]   Let's Craft Instead, "All About How to Use the Cricut Maker's Knife Blade to Cut Wood" (2026), its
               table of Cricut's limits: https://letscraftinstead.com/all-about-how-to-use-the-cricut-makers-knife-blade-to-cut-wood/
    [Cricut]   Cricut Help, "Cutting balsa with the Knife Blade" and "Preparing materials" (read 2026-12-30):
               help.cricut.com/hc/en-us/articles/360009556693 and .../360009431914
    [MAcov]    Model Aviation, "Covering Materials for FF" (2025): Mylar 5 um 6.8 g/m^2; tissues 9-14
               g/m^2; a weighed E-36 wing gained 6.5 g of Polyspan over 0.303 m^2 of covering.
    [Joyner]   Model Aviation, "New Construction Materials For Gliders": foams for hot-wire cutting.
    [MMM]      Pangell, "Intro to Structures Design for Model Aircraft" (freeflight.org): covering on an
               open frame carries twist only in tension, along wrinkles; a closed tube is up to 224 times
               stiffer in torsion than the same tube slotted.
    [Drela]    Drela's built-up sailplanes close the wing's nose into a D-tube of balsa sheet: the
               Allegro-Lite's is 1/16 in, 6 lb/ft^3 sheet, to 30% of the chord below and 45% above
               (charlesriverrc.org, Allegro-Lite parts list); the Bubble Dancer's tip panel has 6 g of it.
"""

import aerosandbox.numpy as np
import aerosandbox.tools.units as u

g = 9.81  # m/s^2

##### Propulsion and avionics: the Buzzard 4gram 1S PRO-BRICK combo
# The receiver and idle servos draw this all the time [A]: an estimate, not measured. Micro receivers draw
# 20-30 mA at 5 V (FrSky XM, XM+), about 40 mA from the cell through the brick's 5 V boost converter; idle
# servos a few mA each.
avionics_current = 0.05

motor_mass = 4.49e-3  # Happymodel EX1103 6000 kV, with its three-phase wires [2023]
motor_bolts_mass = 4 * 0.075e-3  # [2023]
motor_diameter = 13.5e-3  # [Buzzard]
motor_length = 16e-3  # Including the shaft [Buzzard]
motor_kv = 6000  # rpm/V [Buzzard]
# Effective, with the ESC and wires: (3.5 V - 1.3 V back-EMF) / 2.8 A in the thrust test below. About twice a
# comparable 1103 motor's own winding (0.4 ohm), the rest being the ESC, the lead and its connectors.
motor_resistance = 0.8
motor_no_load_current = 0.13  # A; Happymodel gives 0.12 to 0.14 A, at an unstated voltage

# The GWS EP-5030 is a rigid, direct-drive propeller: it does not fold. The brick's ESC has no brake
# setting, so in the glide it stops or windmills, nearly flat to the flow (blades 12-20 deg from the disc
# plane [UIUC]). A stopped propeller's drag coefficient is 1.0-1.2 on its developed blade area [Hoerner],
# and a low-pitch propeller windmilling drags as much or more [Sprunger]. At minimum sink this is about a
# fifth of the airplane's drag.
propeller_mass = 1.54e-3  # GWS EP-5030, 5 x 3 in [2023]
propeller_band_mass = 0.06e-3  # [2023]
propeller_blade_area = 14.1e-4  # Both blades, the integral of the chord from 15% of the radius out [UIUC]
propeller_drag_area = 1.0 * propeller_blade_area  # In the glide [m^2]
# A folding propeller removes nearly all of that drag. None is sold to fit the EX1103's bare 1.5 mm shaft as
# a tractor, so: HyperFlight's Sugar Glider assembly, 5.5 x 3.3 in blades in a printed 25.5 mm spinner,
# 4.2 g [HF] (made to bolt to a motor's bell with two M2 screws), on a small hub that grips the shaft and
# carries those threads: 0.5 g with its screws, an estimate. Folded back, the blades lie some 10 to 17 deg off the shaft
# (feather/cad/pod.py, `fold_angle`: their wide roots' trailing edges touch the pod first), which is more than the 1.5% of the drag of stopped
# ones that a full-scale propeller's add [X-57]: 0.6 cm^2, an estimate, of plates of 10 cm^2 and aspect ratio 0.2 at 14 deg to the air, on top and under the belly alike
# with the shaft 9 deg down and the pod 5 deg up (slender-wing lift and
# its cross-flow, C_N = pi/2 AR a + 2 sin^2 a, 0.5 cm^2) and their friction.
folding_propeller_mass = 4.2e-3 + 0.5e-3
# A design with its own propeller (`feather.blades`) has HyperFlight's blades in proportion to their area (no seller gives a smaller pair's mass), and a spinner printed in one piece with its yoke and its
# hub: 2.29 g of solid PETG (feather/cad/pod.py, `_spinner`), two steel pins of 1.5 x 6.6 mm, 0.18, and glue, 0.03. Their center of mass is so far behind the motor's face
folding_blades_mass, folding_yoke_mass, folding_yoke_x = 1.8e-3, 2.5e-3, -9.7e-3
folding_pin_x = -4.2e-3  # Of the blades' pins
folding_propeller_x = -0.5e-3  # Of the whole of HyperFlight's, folded: 2.4 g of spinner at -9 mm, 1.8 g of blades at +13, 0.5 g of hub at -12
folding_propeller_drag_area = 0.6e-4
# Of the pod, what AeroBuildup's smooth body leaves out: the air drawn through it to cool the motor and the ESC, which enters at the
# spinner's holes and leaves at the pushrods' notch (some 0.3 cm^2 of stream, stopped inside: up to twice that in drag, but at a
# third of the airspeed, 0.2 cm^2). An estimate. Until 2026-12-30 1.2 cm^2, for a motor and a brick in the open: the one now runs inside the spinner, the other inside the shell;
# and until 2027-01-01 0.1 more for the receiver's antenna, which now lies inside the shell.
pod_excrescence_drag_area = 0.2e-4  # m^2
# For the propeller's stream (`propulsion.stream_drag`): the smooth pod's and boom's friction, as AeroBuildup has it on wing A in the climb, and its root
# section's profile drag there by NeuralFoil (cl 0.9)
pod_friction_drag_area = 1.7e-4  # m^2
wing_drag_coefficient_in_climb = 0.02
# What else stands in the air on the designs of `feather.constructions`, and is in no aerodynamic model (Peter, 2026-12-30): drag
# areas [m^2] at about 2.3 m/s, on the CAD's frontal areas (wing A at 1.43 m). ESTIMATES: no data for such small parts was looked up.
# Cylinders across the flow by White's fit, 1 + 10 Re^(-2/3), at their own Reynolds numbers (30 to 460); the tail's in `tail_mount`; the rods' friction
# along their length as on a thin cylinder. Their sum is likely 2.4 cm^2, between 1.6 and 3.5
exposed_drag_areas = dict(
    # The wing's pylon, 1.3 cm^2 from ahead with its sleeve, a strut six times as long as it is thick, rounded in front and closing to an upright edge: slice by slice 0.28 by
    # Hoerner's data to 0.44 by NeuralFoil, at its length's Re of 15,000 (`feather.review.decisions.pylon_tails`), and the sleeve's friction. Its tail sloped down to the boom until
    # 2027-01-01, and it had 0.5. Straight ahead: `wing_pylon_side_area` adds the sideslip's. The grip under it, a fin of 40 x 18 mm, had 0.3 more until 2026-12-31: a hand holds the pylon itself
    wing_mount=0.4e-4,
    # The tail's, of 2026-12-30 (1.3 cm^2, likely 0.8 to 1.9), on the CAD's frontal areas:
    tail_mount=0.5e-4,  # 1.4 cm^2 outside the boom and the panels, at 0.35: ramped in front, rounded below
    # The V-tail's trailing edges, 0.55 mm thick where the model's NACA 0003 has 0.06: Hoerner's base drag, 0.135 Cf^(-1/3) (h / c)^(4/3) with both faces'
    # laminar friction Cf 0.022, 0.0005 on 500 cm^2 (0.15 to 0.5). Square, as thick as the panel, they had 0.0029, 1.4 cm^2 (until 2026-12-30, in no model)
    tail_edges=0.3e-4,
    horns=0.3e-4,  # 0.33 cm^2, two fins edge-on
    pushrods=0.3e-4,  # Two of 0.7 mm: friction, half in the boom's boundary layer; the climb to the horns and the wire ends across the flow
    pushrod_guides=0.2e-4,  # 6 or 7 of some 0.2 cm^2 in the boom's boundary layer, 7 to 10 mm thick, at a fifth to a third of the dynamic pressure, at 0.5
)
# In sideslip the pylon has, besides, this area times the sine of the angle, squared: its side above the sleeve, 98 x 10.6 mm, at a coefficient of 1 (0.3 cm^2 at 10 deg; likely 0.1 to 0.5).
# Ten times as long as it is high, between wing and boom, it is no section in two dimensions, whose stall would add 0.9 (NeuralFoil and, where it converges, XFoil): the air goes under it. It is
# half of a wing of aspect ratio 0.22, or with the boom 0.38, of which the wing above is the mirror. Those have, at 10 deg, 0.1 and 0.3 more by AeroBuildup; 0.05 and 0.17 of induced drag by vortex
# lattice, and 0.1 to 0.2 of crossflow (2 sin^3 a) besides; 0.2 and 0.5 by pi/2 AR a + 2 sin^2 a with no suction at the nose. Left out: the turn's yaw, 1 deg more at the pylon, and the slower air under the wing.
# Its side force, 1 to 3 cm^2 there, is under 1% of the lift, and its yaw under 1% of the tail's: in no model. AeroBuildup has the crossflow of the pod and the boom; the rods and the horns have under 0.1 cm^2 each
wing_pylon_side_area = 10.4e-4  # [m^2]
# Those are the pylon's on a boom so far under the wing, its strut so high from sleeve to wing. A higher one (`design.exposed_drag_areas`) has, straight ahead, 0.033 cm^2 a millimeter more (0.024 by Hoerner, 0.036 by NeuralFoil),
# so all of its 0.4 but the sleeve's friction; and in sideslip its side's area and aspect ratio both grow: of the 0.3 at 10 deg, 0.63 is the part that goes as the aspect ratio
boom_drop, wing_pylon_height = 8.0e-3, 10.6e-3  # [m]
wing_pylon_strut_share, wing_pylon_lift_share = 0.88, 0.63
propeller_diameter = 5 * u.inch
propeller_pitch = 3 * u.inch
propeller_static_thrust_test = dict(  # GWS EP-5030 on the EX1103 6000 kV, 1S [Buzzard]
    thrust=60e-3 * g,  # 60 grams-force
    current=2.8,
    voltage=3.5,
)

# Crossover-RX MXL-RX62E-G: a receiver with a 5 A ESC, two linear servos and a 3-axis gyro (SR3X) built in. Peter has this version; the
# one without the "-G" has no gyro. Still sold, with the motor and propeller too [Buzzard].
brick_name = "Crossover-RX MXL-RX62E-G"  # Before the G stands the letter of the transmitter's protocol, such as -D-G for DSMX
brick_mass = 4.30e-3  # [2023]; 4.32 g with its power lead [Buzzard], 4.28 g from its maker
brick_size = (32.0e-3, 24.25e-3, 7.9e-3)  # Length, width, height [Buzzard]
esc_current_max = 5.0  # A [Buzzard]
brick_voltage = (3.0, 5.0)  # [V] That it works at, so that a cell charged to 4.35 V does not harm it (buzzardmodels.com/mxl-rx62e, its working voltage)

# The 1S 150 mAh pack on hand, with the brick's Molex 1.25 mm (UMX) plug. (A Lectron Pro 160 mAh weighs 4.08 g,
# $8.99 for two [Buzzard]: 0.5 g less, if it comes to that.)
battery_mass = 4.61e-3  # [2023]
battery_size = (38e-3, 12e-3, 7e-3)  # Of the Lectron Pro 160 mAh, which is similar [Buzzard]
battery_capacity = 150e-3 * 3600  # Coulombs (150 mAh)
battery_voltage_nominal = 3.7
battery_voltage_full = 4.2  # Of a fresh LiPo cell
battery_resistance = 0.15  # Estimated: new 1S packs of 150-260 mAh measure 0.1-0.2 ohm
battery_usable_fraction = 0.8  # Of the rated capacity, to leave margin for age and cold: an estimate
# Or a 1S LiPo cell whose capacity the optimizer sizes (params["battery_capacity"] [C]), after 33 cells sold for
# micro RC airplanes and quadcopters, of 100-1100 mAh, at least two brands a size [BAT]:
# - mass: 0.64 g + 24.7 g/Ah, the least-squares line through the 26 of 100-600 mAh (listed or weighed; rms
#   0.71 g), 4.35 g at 150 mAh against the 4.61 g of the pack on hand;
# - resistance: 22.5 mohm Ah / capacity, the middle of Rotorama's DC tests at a 30C load, leads included, of
#   cells of 300-550 mAh (18-27 mohm Ah): 150 mohm at 150 mAh, as estimated for the pack on hand;
# - current: at most 25C, the rating of the Lectron Pro 160 mAh that Buzzard pairs with the brick.
# Buzzard sets the brick up for 130-220 mAh cells; its Mark 8 kit, on the same brick, allows 130-1600 mAh. Cells
# of 300 mAh and more come with other plugs: re-terminate them for the brick's Molex PicoBlade (UMX).
battery_capacity_bounds = (100e-3 * 3600, 1100e-3 * 3600)  # [C]
battery_C_rating = 25.0


# - size: length, width and thickness, each a power law of the capacity, the least-squares lines in log-log through
#   the 18 cells of 150-1100 mAh with listed dimensions, of nine makers (E-flite, Lectron Pro, Turnigy, Hi-Energy,
#   GNB, BetaFPV, Tattu, Dualsky, Dogcom) [BAT]; rms scatter 17%, 22% and 12%. The cells of one capacity come long
#   and narrow or short and wide (300 mAh: 37 x 18 or 67 x 12 mm), so the fit is a typical cell, and the pod is
#   sized for it. At 150 mAh, 43 x 10.5 x 5.8 mm, against the 38 x 12 x 7 mm of the pack on hand; at 1100 mAh,
#   75 x 25 x 7.3 mm (GNB 1100: 56 x 26 x 8).
# [BAT] makers' and sellers' listings (GNB, BetaFPV, Tattu, Dualsky, Dogcom), and the Rotorama benchmark; read 2026-12-27.
battery_size_fit = dict(  # Of each dimension [m]: coefficient at 1 Ah, and exponent of the capacity in Ah
    length=(72.6e-3, 0.281),
    width=(24.2e-3, 0.439),
    thickness=(7.26e-3, 0.111),
)

# What is sold of one capacity, over that typical cell, in length, width and thickness: the long, narrow cells (at 300 mAh 62 to 65 x 10.5 to 11.5 x 6.5
# to 7 mm: BetaFPV, Tattu, GNB, NewBeeDrone, Dogcom), which most are, and which the airplane is drawn with, and the short, wide ones (52 x 14.3 x 6.4). The pod's bay holds both
battery_shapes = dict(long=(1.256, 0.79, 1.10), wide=(1.01, 1.01, 1.01))


def battery(params: dict) -> dict:
    """The design's battery: capacity [C], mass [kg], resistance [ohm], current_max [A], size (length, width,
    thickness) [m] and `shapes`, the same of each kind sold (`battery_shapes`), for the pod's bay to hold. A design without params["battery_capacity"] flies the pack on hand."""
    if "battery_capacity" not in params or params["battery_capacity"] is None:
        return dict(
            capacity=battery_capacity,
            mass=battery_mass,
            resistance=battery_resistance,
            current_max=battery_C_rating * battery_capacity / 3600,
            size=battery_size,
            shapes=[battery_size],
        )
    capacity = params["battery_capacity"]
    typical = [k * (capacity / 3600) ** e for k, e in battery_size_fit.values()]
    return dict(
        capacity=capacity,
        mass=0.64e-3 + 24.7e-3 * capacity / 3600,
        resistance=22.5e-3 / (capacity / 3600),
        current_max=battery_C_rating * capacity / 3600,
        size=tuple(k * v for k, v in zip(battery_shapes["long"], typical)),
        shapes=[tuple(k * v for k, v in zip(shape, typical)) for shape in battery_shapes.values()],
    )

### GWS EP-5030 propeller: thrust and power coefficients versus advance ratio J = V / (n D),
# with n in revolutions per second; CT = T / (rho n^2 D^4), CP = P / (rho n^3 D^5). [UIUC], at 9047 rpm.
propeller_data = dict(
    J=np.array([0.0, 0.062, 0.218, 0.374, 0.406, 0.499, 0.563]),
    CT=np.array([0.111, 0.105, 0.079, 0.049, 0.042, 0.021, 0.0058]),
    CP=np.array([0.046, 0.0447, 0.0396, 0.0316, 0.0293, 0.0224, 0.0170]),
)

##### Small parts, estimated in 2023

linkages_mass = 1.0e-3  # As built in 2023: two lines, their guides and horns
# On the designs of `feather.constructions`: two 0.7 mm carbon pushrods (0.9 g), their wire ends, guides and horns, as feather/cad/tail.py
# has them, 1.7 g with 7 guides (1.45 until 2026-12-30), and their glue
pushrods_mass = 1.75e-3
# The motor's plate and mount (PETG), the brick's tray, the cell's shelf and the wing's mount (LW-PLA): 4.15 g as solid prints of feather/cad for the 2023
# design, and the wires. 2023 estimate: 7 g.
pod_mass = 4.55e-3
# Of that, the wires: the plug that the cells are sold with, 0.34 g, soldered on in place of the brick's own, and solder and shrink tube on its two joints. The motor's three leads are in `motor_mass`, the brick's lead in
# `brick_mass`, the cell's in the cell's (until 2027-01-01 0.85 g stood here for them once more)
pod_wires_mass = 0.40e-3
# On the designs of `feather.constructions`, what their mounts weigh over those: the pylon (2.18 g) and the block in the wing (0.60) for the 2023
# saddle (1.83); and what the shell has besides its wall: its lips, the tongues, the pads (feather/cad on the 1.49 m wing A)
mounts_growth_mass, pod_shell_fittings_mass = 0.94e-3, 0.24e-3
# Where those are (feather/cad on wing A): the pylon and the block in the wing stay with the wing, so far ahead of its spar; the motor's plate and mount (1.40), the
# brick's tray (0.42), the cell's shelf (0.50) and the wires (0.40) go with the pod, so far behind x_nose and over the boom's axis
wing_mount_mass, wing_mount_x_spar, pod_mounts_x, pod_mounts_z = 2.78e-3, -15.6e-3, 31.8e-3, 8.2e-3
# And by how much more it weighs [kg/m], and how far lower its center lies, a meter farther from the wing to the boom than `boom_drop` (feather/cad, from 8 to 23 mm, at 0 to 5 deg of the wing's angle, which adds about 0.02 g a degree and is left out)
wing_mount_mass_per_height, wing_mount_z_per_height = 0.072, -0.44
# And by how much more it weighs a meter longer than that pylon (feather/cad: 2.33 g at 80 mm)
wing_mount_mass_per_length, wing_pylon_length = 24.5e-3, 97.6e-3
wing_pylon_tail = 36.0e-3  # From the spar to the pylon's rear end, which holds the boom (judged: its sides close at 10 to 15 deg)
wing_mount_front_screw = 0.075  # Over the root chord (judged: where the D-box is deep, behind the leading-edge strip)
pushrod_guide_height = 1.8e-3  # Of the guides' tops over the boom's skin, the rods' 0.8 lower (feather/cad/tail.py)
# What the root asks over the boom (`constructions.root_over_boom`). Its lower side behind the pylon, over the guides: 1.2 mm is half a degree of its angle at the trailing edge, the most that the jig passes (`cad.jig.TWIST`), 1.0
# the boom, bent up by the tail's greatest limit load at the dive speed, and 0.2 the mount's play on it. In flight the air bends the ribs' tails up, away from it. A hand's 30 g
# on the root's trailing edge closes it, and the boom then holds the two tails there, which alone would bend 11 mm and break at 120 g: more room would protect less. And its lower side at the mount's front screw, over the sleeve: 3 mm of thread, 0.5 to cut the screw to, 0.2 that the seat slopes
wing_tail_room, wing_front_seat = 2.4e-3, 3.7e-3
pod_slot_wall = 0.8e-3  # Of the pod's printed sleeves, sockets and trays: two lines
motor_plate_thickness = 1.5e-3  # Of the motor's plate, in PETG (judged; 0.8 mm of PLA in 2023)
# The pod's shell: a printed LW-PLA fairing over the brick, the boom and the cell, one extrusion line thick, the
# thinnest wall a 0.4 mm nozzle lays; light printed airframes use walls of 0.4-0.6 mm in LW-PLA (Planeprint Dash). Its area is the pod's wetted area (geometry.pod_size).
print_wall_min = 0.4e-3
pod_shell_thickness = print_wall_min

##### Expected growth: what the parts above leave out, as a builder can expect it (contingency for the
# unexpected is not in it). Estimates, by the joints each way of building has:
# - Glue, as a fraction of the wing's parts. The built-up wing has about six joints a rib (spar, leading and
#   trailing edges, the D-tube's two edges, the web) at about 10 mg of CA each, and the sheet's seams: about
#   8%. (Drela's Bubble Dancer tip panel, of three times the chord, carries 4% of glue on its weight sheet
#   [BD]; smaller ribs mean more joints per gram.) A hot-wire core has its spar glued into a slot along its
#   1.5 m, and its trailing-edge strip: about 5%, some 2 g (its tissue's finish is in
#   `tissue_areal_density`). A cast wing has its spar cast in: 1%.
#   The constructions of feather.constructions: A and A' as built_up; H, a foam nose glued to the web and the
#   ribs glued to it, 6%; the molded wings, whose resin is in their skins (feather.constructions), have their caps
#   and web glued into a slot: 3%.
wing_glue_fraction = dict(
    built_up=0.08, foam_core=0.05, xps_core=0.05, cast_foam=0.01, **{"A": 0.08, "A'": 0.08, "H": 0.06, "B'": 0.03, "B": 0.03}
)
# - The wing's center joint and tips: a dihedral brace of thin plywood and doubled root ribs, and balsa tip
#   blocks (Bubble Dancer: 1 g of tip on its 27 g panel [BD]); or a foam core's spar joiner and glass tape
#   over its joint (some 0.5 g of tape and as much resin), the tips sanded from the core. Estimates:
wing_joint_mass = dict(
    built_up=1.0e-3, foam_core=1.0e-3, xps_core=1.0e-3, cast_foam=1.0e-3, **{k: 1.0e-3 for k in ("A", "A'", "H", "B'", "B")}
)
# - The small parts of the pod and tail not in their masses above: the battery's pad, a hatch, the
#   antenna's routing, the linkages' exits, and the glue of the boom into the pod and of the tail into its
#   mount:
airframe_extras_mass = 1.1e-3  # An estimate, on the designs before `feather.constructions`
# On those, what the CAD draws: the wing's two nylon screws with their inserts, at the pylon; and the cell's hook and loop, the hatch's tape, the glass on the belly, the plate's and the shell's
# screws, so far behind x_nose and over the boom's axis. And the glue that holds the boom in the motor's mount, in the pylon and in the tail's adapter, a third each (judged)
wing_screws_mass, pod_fastenings_mass, pod_fastenings_x, pod_fastenings_z, boom_glue_mass = 0.45e-3, 0.48e-3, 39.4e-3, 7.9e-3, 0.5e-3
# - Clear tape where the airplane touches the ground (0.05 mm of polypropylene with its adhesive, as the hinges'), on what a
#   landing wears: [mm] under the tail adapter, and at the tips' rear corners, both together. The pod's belly has its glass (feather/cad/pod.py)
wear_tape = dict(tail=(20.0, 45.0), tips=(60.0, 15.0))  # (judged)
wear_tape_masses = {k: a * b * 1e-6 * 0.05e-3 * 1200.0 for k, (a, b) in wear_tape.items()}  # [kg]
wear_tape_mass = sum(wear_tape_masses.values())

##### Materials

### Wing foam: rigid polyurethane pour foam, sold as 2 lb/ft^3 (32 kg/m^3) at free rise [USC]. In a closed mold
# it packs denser: the 2023 casting weighed about 35 g over 713 cm^3 with a 4.6 g spar, 43 kg/m^3. The vendor
# advises at most 10% overfill (about 35 kg/m^3), and its 3 or 4 lb/ft^3 foam for castings [USC].
foam_density = 43.0
# Strengths and stiffness, from NIST's tests at 32 and 64 kg/m^3, which scale as density^1.2 [NIST]:
_foam_scaling = (foam_density / 32) ** 1.2
foam_compressive_strength = 0.28e6 * _foam_scaling  # [NIST]; 0.276 MPa at 32 kg/m^3 [USC]
foam_shear_strength = 0.22e6 * _foam_scaling  # [NIST]; 0.207 MPa at 32 kg/m^3 [USC]
# Nobody measured it: the low end of G = 3/8 E (Gibson and Ashby) with NIST's E of 6-14 MPa at 32 kg/m^3
foam_shear_modulus = 2.5e6 * _foam_scaling

lw_pla_density = 0.40e3  # Foamed colorFabb LW-PLA as printed [2023]: the vendor's lowest, 0.40-1.24 g/cm^3
# The same maker's foaming ASA, for the wing's pylon and the tail adapter, each of which loses the airplane if it creeps in a hot
# car: as light at its lowest (0.40-1.07 g/cm^3), but it bears heat to 96 deg C where LW-PLA's glass transition is at 55-60 (both by
# ColorFabb's data sheets, colorfabb.com/media/datasheets/tds/colorfabb/TDS_E_ColorFabb_LW-ASA.pdf and ..._LW-PLA.pdf):
lw_asa_density = 0.40e3
lw_pla_softens, lw_asa_softens = 55.0, 96.0  # [deg C]

##### How the wing is built: each design names one of these in params["wing_construction"] (masses in
# feather.mass, airfoil rules in feather.design):
# - "cast_foam": the pour foam above, cast in 3D-printed molds around the spar (the 2023 concept);
# - "foam_core": EPS cut with a hot wire on printed templates, covered, with a balsa trailing edge;
# - "xps_core": the same in XPS (Foamular 150), as a CNC hot-wire cutter set up for it cuts;
# - "built_up": balsa ribs, leading and trailing edges and the spar, with a D-tube of balsa sheet from
#   the spar round the leading edge, all covered with Polyspan.
# The masses of the hot-wire cores and the built-up wing are sums of their parts, and such sums run light: a weighed E-36 free-flight wing of this
# size came out about twice its parts' sum, though it is built for a powered vertical climb [MAcov].
WING_CONSTRUCTIONS = ("cast_foam", "foam_core", "xps_core", "built_up")
balsa_density = 96.0  # kg/m^3: 6 lb/ft^3, light rib and strip stock [MA]
# Balsa's stiffness: the Wood Handbook's ratios G_LT / E_L = 0.037 and G_LR / E_L = 0.054 give 98 and
# 143 MPa at E_L = 2.65 GPa (Ramos, M.Sc. thesis, IST Lisbon, Table 5.2, after the Wood Handbook's
# Table 5-1). Lighter sheet is less stiff, about in proportion to its density: at 6 lb/ft^3,
balsa_shear_modulus = 80e6  # In the plane of a sheet, along the grain (G_LT)
balsa_youngs_modulus = balsa_shear_modulus / 0.037  # Along the grain (E_L), 2.2 GPa
eps_density = 16.0  # kg/m^3: 1 lb/ft^3 EPS [Joyner]


def eps_shear_modulus(density):
    """Of EPS [Pa]: 1.82, 2.27 and 2.73 MPa at 15, 17.5 and 20 kg/m^3, the characteristic values of
    EN 13163 (EOTA TR019, Annex E.3.1.1, p. 57), as a power law."""
    return 1.82e6 * (density / 15) ** 1.4


def eps_compressive_strength(density):
    """Of EPS [Pa], at 10% strain: its EN 13163 class, 60 kPa for EPS60 at about 15 kg/m^3 and 100 kPa
    for EPS100 at about 20 kg/m^3, as a power law."""
    return 60e3 * (density / 15) ** 1.8


# XPS, as Foamular 150 (Owens Corning), the foam MIT AeroAstro's CNC hot-wire cutter is set up for: ASTM C578
# Type X, at least 1.3 lb/ft^3 (20.8 kg/m^3); compressive strength at least 15 psi (104 kPa) [OC150]. Owens
# Corning gives no shear values; a static (EN 12090) test of XPS at 23.4 kg/m^3 gave 4.32 MPa (Taskin et
# al.), the low end of the 4-12 MPa that tests of XPS at 23-36 kg/m^3 give (dynamic ones read higher).
xps_density = 23.0  # kg/m^3, about the density of that test
xps_shear_modulus = 4.3e6
xps_compressive_strength = 104e3
# Hot-wire-cut foam does not hold a thin edge, so the core stops short (about 0.8 mm thick, in practice)
# and a balsa strip makes the edge:
trailing_edge_strip_area = 1.5e-3 * 10e-3 / 2  # A 1.5 x 10 mm tapered strip [m^2]
leading_edge_strip_area = 3e-3 * 3e-3  # A 3 x 3 mm strip, for the built-up wing [m^2]
# Ribs of 1/16 in sheet, 2 in apart, the most that builders advise for film over a built-up wing
# (forum practice; Drela's winch-launched wings use 3/32 in ribs, sized for the launch):
rib_thickness = 1 / 16 * u.inch
rib_spacing = 2 * u.inch
# The D-tube makes the built-up wing's nose a closed cell, which resists twist; film on an open frame
# does not [MMM]. As Drela's [Drela]; closed at the spar by a web of the same sheet. Its thickness is a
# design parameter (params["dtube_thickness"]), at least the thinnest common sheet, 1/32 in:
dtube_thickness_min = 1 / 32 * u.inch
# Coverings, per unit of covered (wetted) area:
# Tissue on a foam core, as applied: Kozo tissue with water-based polyurethane (Minwax Polycrylic) on blue
# foam weighed 20.9-23.5 g/m^2 a side (HPA forum, "Covering Blue Foam"); Polyspan about 20 [MAcov]
tissue_areal_density = 22e-3
# A built-up wing's covering: Polyspan (a polyester tissue) doped on, as applied: 6.5 g over the 0.303 m^2 of
# an E-36 wing's frame, about 21 g/m^2 [MAcov]. (5 um Mylar weighs 6.8 g/m^2 bare [MAcov], but its adhesive
# can weigh more than the film; light iron-on film, as Oralight, about 36 g/m^2.)
built_up_covering_areal_density = 21e-3

### Wing spar: pultruded carbon tubes, stepped down along the span. Their outer diameter at each station of
# the wing is a design parameter, params["spar_diameters"], sized by the optimizer for the ultimate load
# (feather.structure). Stock tubes have a wall of a quarter of their diameter up to 2 mm, then 0.5 mm:
# 0.7 x 0.3 and 1.0 x 0.5 mm (Easy Composites, 0.4 and 0.8 g/m), 1.5 x 0.7 mm (Compositesplaza, 2.0 g/m),
# 2 x 1, 3 x 2 and 4 x 3 mm (Hyperflight, 3.7, 6.0 and 8.7 g/m).
spar_wall = 0.5e-3  # The most, at 2 mm and above
spar_diameter_min = 0.7e-3  # The thinnest tube
spar_density = 1500.0  # kg/m^3 [PP]: 3.53 g/m for 2 x 1 mm, against 3.50 [DPP]; 5.9 for 3 x 2, against 5.6 [DPP]
spar_youngs_modulus = 127e9  # Flexural, minimum [PP]
spar_flexural_strength = 1.37e9  # Minimum [PP]
# In-plane shear modulus G12 of unidirectional carbon, which sets a tube's torsional stiffness: 4.47 GPa for
# T300/QY8911 (Polymers 16, 2918, 2024, Table 1; PMC11511394)
spar_shear_modulus = 4.5e9


def spar_inner_diameter(outer_diameter):
    return outer_diameter - 2 * spar_wall


def spar_linear_density(outer_diameter):
    """Of the spar tube [kg/m]."""
    return spar_density * np.pi / 4 * (outer_diameter**2 - spar_inner_diameter(outer_diameter) ** 2)


def spar_second_moment(outer_diameter):
    """Of the spar tube's section [m^4]."""
    return np.pi / 64 * (outer_diameter**4 - spar_inner_diameter(outer_diameter) ** 4)


spar_foam_cover = 0.5e-3  # Foam between the spar and the surface, on each side, so that it casts in

### Tail boom: the Skyshark Zero Air tapered carbon tube on hand, 826 mm long, 7.0 g [2023] (sold by Buzzard as
# "p000" in 2023, now by kite shops; Skyshark lists 7.5 g, kite shops 6.8-7 g).
boom_length_max = 826e-3
boom_outer_diameter_front = 6.7e-3  # [Buzzard]; [Skyshark] gives 6.86 mm
boom_inner_diameter_front = 6.2e-3  # [Buzzard, Skyshark]
boom_outer_diameter_rear = 5.2e-3  # [Buzzard]. [Skyshark]'s 4.95 mm "ID small end" does not fit 7 g: measure it.
boom_inner_diameter_rear = 4.4e-3
boom_youngs_modulus = 130e9  # Standard-modulus carbon [PP]; nobody publishes this tube's modulus
# In shear, G12 of unidirectional carbon (as the spar's): a lower bound, since a rolled tube with plies at
# +-45 deg is several times stiffer in torsion. Twisting the tube on hand under a known torque would tell.
boom_shear_modulus = spar_shear_modulus
# A boom of another size: a tube like it, its diameters scaled by params["boom_scale"], its walls as thick
# (geometry.boom_diameters): stiffness, not the wall, then sets its size. Its density, from its mass:
boom_wall_front = (boom_outer_diameter_front - boom_inner_diameter_front) / 2  # 0.25 mm
boom_wall_rear = (boom_outer_diameter_rear - boom_inner_diameter_rear) / 2  # 0.4 mm
_along = np.linspace(0, 1, 101)
_outer = boom_outer_diameter_front + _along * (boom_outer_diameter_rear - boom_outer_diameter_front)
_inner = boom_inner_diameter_front + _along * (boom_inner_diameter_rear - boom_inner_diameter_front)
boom_density = 7.0e-3 / (boom_length_max * np.trapezoid(np.pi / 4 * (_outer**2 - _inner**2), _along))  # 1.5 g/cm^3
# The smallest: a bore of 1.2 mm at the tail (three walls), a mandrel to roll it on. Stiffness sets the size
# well above it.
boom_scale_min = 5 * boom_wall_rear / boom_outer_diameter_rear

##### V-tail: two flat panels of contest-grade balsa sheet (4-6 lb/ft^3 [MA]), each ruddervator on a tape hinge.
# The sheet's thickness is a design parameter (params["vtail_sheet_thickness"]), at least 1/32 in:
vtail_sheet_thickness_min = 1 / 32 * u.inch
vtail_sheet_thickness = 1.0e-3  # Of the 2023 design's panels, for the mass of its balsa version
vtail_sheet_density = 80.0  # kg/m^3: 5 lb/ft^3, the middle of contest grade [MA]
# Mass per unit of panel area of the tape hinges and glue (about 0.2 g per dm^2, an estimate; the horns,
# 0.11 g each in feather/cad, are in pushrods_mass):
vtail_fittings_areal_density = 0.02  # kg/m^2
vtail_areal_density = vtail_sheet_density * vtail_sheet_thickness + vtail_fittings_areal_density
# Or a sandwich: a light core under two thin skins, the same on both faces and mirrored at +-45 deg so that
# the panel stays flat, as light gliders' tails are built (F3K: Rohacell 31 under 20 g/m^2 carbon; Charles
# River RC: 1/16 in contest balsa under 0.5-0.75 oz/yd^2 glass in thin epoxy, pressed flat) [TL].
# params["vtail_core"] names the core (default balsa), params["vtail_skin"] the skin (default none), and
# params["vtail_sheet_thickness"] is the core's thickness.
vtail_cores = dict(
    balsa=dict(density=vtail_sheet_density, shear_modulus=balsa_shear_modulus, thickness_min=vtail_sheet_thickness_min,
               compressive_strength=0.4e6, youngs_modulus=balsa_youngs_modulus, youngs_modulus_across=0.015 * balsa_youngs_modulus,
               bending_strength=21.6e6 * vtail_sheet_density / 160),
    rohacell=dict(density=32.0, shear_modulus=13e6, thickness_min=1e-3,  # Rohacell 31 IG-F [Evonik], from 1 mm [TL]
                  compressive_strength=0.4e6, youngs_modulus=36e6, youngs_modulus_across=36e6, bending_strength=0.8e6),
)
# compressive_strength: across the sheet, where a socket bears on it. Rohacell 31 IG-F: 0.4 MPa [Evonik]. Balsa of
# 5 lb/ft^3 across its grain: about as much, an estimate (no source found; crush a coupon to check).
# Bending along the span, the balsa's grain (feather/cad/tail.py): balsa's modulus of rupture, 21.6 MPa at 160 kg/m^3
# [WH], scaled to this density as `balsa_bending_strength` is, and across the sheet E_T = 0.015 E_L
# (`balsa_transverse_ratio`). Rohacell 31 IG-F: modulus 36 MPa, flexural strength 0.8 MPa ([Evonik], from memory: check).
# Each skin as cured by hand, with as much resin as cloth (R&G's calculated weights), and its shear modulus in
# the panel's plane at +-45 deg: that of woven E-glass, 8 GPa, and of carbon, 30 GPa, at 50% fiber by volume
# [PC], taken at about 2/3 for a light hand layup's 35% or so (an estimate) [TL]:
# Along the span, across which their fibres run at 45 deg, [PC] gives woven glass 12.2 GPa and carbon 19.1 GPa, and both
# 120 MPa in tension and in compression (the resin's: it fails in shear), at the same 50%; also taken at 2/3 (judged).
vtail_skins = dict(
    glass=dict(areal_density=45e-3, thickness=0.027e-3, shear_modulus=5.5e9,  # 0.75 oz/yd^2 (25 g/m^2) E-glass
               youngs_modulus=8e9, strength=80e6),
    carbon=dict(areal_density=40e-3, thickness=0.03e-3, shear_modulus=20e9,  # 20 g/m^2 +-45 carbon spread tow
                youngs_modulus=12.7e9, strength=80e6),
)
# The 2023 design drew printed LW-PLA panels with printed living hinges and horns: 4.26 g for both, over
# 168.2 cm^2 [2023]. Printed PLA hinges crack within a few folds [KapyCAD].
vtail_areal_density_2023 = 4.26e-3 / 168.2e-4  # kg/m^2
# The 2023 panel, measured from its root along its surface [2023]. Designs since 2026-12-27 have their own planform
# (geometry.make_vtail); this one is kept to migrate the designs that scaled it.
vtail_planform = dict(
    x_le=np.array([0, 0.28, 0.63, 0.93, 1.25, 1.75]) * u.inch,
    y_le=np.array([0, 2, 4, 5, 5.58, 6]) * u.inch,
    chord=np.array([2.75, 2.50, 2.06, 1.72, 1.36, 0.75]) * u.inch,
)
### The tail adapter (geometry.vtail_adapter, feather/cad/tail.py): a printed LW-ASA sleeve over the boom's end, with
# a socket for each panel's root tab. Its wall and the tab's depth are design parameters (params["vtail_adapter_wall"]
# and params["vtail_tab_depth"]), sized by `structure.vtail_adapter_margins` for the ultimate tail load:
vtail_mount_bore_clearance = 0.1e-3  # Radial, on the boom's outer diameter: a slip fit for a glued joint
vtail_strap_lap = 12e-3  # Of the two glass straps over the adapter, on each panel past its socket (feather/cad/tail.py) (judged)
vtail_socket_clearance = 0.2e-3  # Of each socket on the sheet's thickness, total: a snug fit for a glued tab
# LW-PLA's tensile strength as foamed (250 deg C, 45% flow), 10.8 MPa (ColorFabb TDS); its density as printed is
# `lw_pla_density`
lw_pla_strength = 10.8e6
lw_asa_strength = 8.9e6  # LW-ASA's, as foamed (260 deg C, 45% flow), 8.91 MPa (ColorFabb TDS)
# The panel's lift coefficient at the ultimate tail load: it cannot lift more than at its stall. Thin flat plates at
# Re 20-60k stall at CL 0.8-0.9 (Laitone 1997; Pelletier and Mueller 2000); NeuralFoil gives NACA 0003 0.93 at 25
# deg, at low confidence. One-third of the ruddervator's throw at V_D (CS 22.423) adds less than stall does.
vtail_lift_coefficient_max = 0.9
ultimate_factor = 1.5  # CS 22.303
ruddervator_travel = 25.0  # Each way [deg], where the design has no params["vtail_travel"]
# What moves each ruddervator: a linear servo of the brick, by a pushrod to a horn, whose hole is over the hinge (feather/cad/tail.py)
horn_arm = 8e-3  # From the hinge's axis, normal to the panel, where the design has no params["horn_arm"]: 25 deg either way take 6.8 mm of a servo's stroke
horn_top = 3.2e-3  # Width of a horn's fin round its hole
servo_stroke = 7e-3  # The least of such servos, end to end (judged from Spektrum's like ones, 7 to 9 mm: MEASURE it, Buzzard publishes none)
hole_play = 0.02e-3  # Of the wire in the horn's and the servo's holes, each, once drilled to the wire (judged)
horn_mass_per_arm, horn_drag_per_arm = 9.5e-3, 0.3e-4 / 8e-3  # Of both horns, for each meter more of arm [kg/m, m^2/m]: a fin 3.2 mm wide and 1.2 thick of PLA; its share of `exposed_drag_areas`
horn_foot_length, vtail_horn_clearance = 10e-3, 0.2e-3  # Of the horn's foot, along the chord, on the flat of the ruddervator; and from there to its bevel, the hinge's half gap included
pushrod_friction = 0.03  # Of a rod, bent over its guides [N]: 0.023 to 0.029 by the CAD (feather/cad/tail.py: `pushrod_loads`)
# At stall [N]: 80 g, as Spektrum's linear servos in such bricks. Judged, to be measured first of all (feather/drawings/sequence.py, `_servos`): Buzzard publishes none. What the air and the friction ask, times
# `servo_margin`, as in that test, is at most this: a servo slows with its load
servo_force, servo_margin = 0.8, 1.5
# The panels' section (`geometry.vtail_section`), as feather/cad/tail.py draws it: the front edge a half circle, unless params["vtail_nose_length"] sands it to a
# half ellipse that long; a skinned core's rear sanded from both faces, over so far (or params["vtail_rear_taper"]), to so thin, before the skins go on (judged).
vtail_rear_taper, vtail_rear_thickness = 10e-3, 0.5e-3
# What such a section does at Re 5,000 to 12,000. Okamoto, Yasuda and Azuma (J. Exp. Biol. 199, 1996) measured plates 1, 3, 5 and 10% thick near Re 10,000: one of 5% has
# c_l 0.49 at 5 deg, then keeps 0.60 from 6.5 deg to 12, and 0.7 at 20 (read off the replot in J. Winslow's thesis, University of Maryland, 2016, fig. 2.5). XFoil and NeuralFoil
# have that only if the flow off the nose turns turbulent early and closes again, at an n_crit of 3 to 4; at 9 it stays open from c_l 0.43 (5%) or 0.2 to 0.3 (7.6%) on. At 4 NeuralFoil's
# lift is a tenth too high. Its drag is below the measured by 0.02, most of it those plates' square front edges (judged): a tenth more.
vtail_section_n_crit, vtail_section_lift, vtail_section_drag = 4.0, 0.9, 1.1
ruddervator_gap = 1e-3  # Clearance around moving parts, total
vtail_hinge_tape_width, vtail_bevel_margin = 6e-3, 5.0  # [m] Of the clear tape on the hinge; [deg] by which the bevel of the ruddervator's leading edge, back from the taped face, passes its travel (judged)

##### The wing constructions of feather.constructions (2026-12-27): A, A' (built up), H (hybrid), B', B (molded).
# Sources (read 2026-12-27):
#   [CPZ]  Compositesplaza, pultrusion profiles TDS (2017): standard-modulus carbon/epoxy, Vf 63%.
#   [DPP]  DPP and R&G round rods, g/m.     [HYF] Hyperflight carbon strips, g/m.
#   [RG]   R&G glass cloth, calculated hand-layup laminate at 35% fibre by volume.
#   [WH]   USDA Wood Handbook (FPL-GTR-190), Table 5-5a, balsa at 12% moisture, specific gravity 0.16:
#          modulus of rupture 21.6 MPa, compression along the grain 14.9 MPa, shear along the grain 2.1 MPa
#          (read 2026-12-30). Scaled here in proportion to density.
#   [GRG]  Gregorie, F1A wing: carbon TE and carbon-capped ribs; riblets under the D-box.
#   [JOY]  Joyner (Model Aviation): carbon rib caps 0.08-0.13 mm thick, top and bottom of each rib.
#   [AND]  Andrews, Gioux, Onck and Gibson, "Size effects in ductile cellular solids", Int. J. Mech. Sci. 43
#          (2001): a foam's modulus and strength fall below their bulk values once a section is less than
#          about 6 cells across.

### Pultruded carbon [CPZ]: the compressive strength is 64% of the tensile; nobody gives it for rods under
# 1 mm, so the bulk value stands for all stock here.
carbon_youngs_modulus = 140e9
carbon_compressive_strength = 1.6e9
carbon_density = 1550.0
# Spar-cap stock: area [m^2], height normal to the wing [m], width [m] and mass per length [kg/m] [DPP, HYF].
# A cap of strips is a stack of layers glued flat, its ends staggered to step it down; a cap of rods is a bundle
# laid side by side under the skin ("bundled"), one rod high, its rods ending in turn.
cap_stocks = {
    "rod 0.5 mm": dict(area=np.pi / 4 * 0.5e-3**2, height=0.5e-3, width=0.5e-3, mass_per_length=0.27e-3, bundled=True),
    "rod 0.7 mm": dict(area=np.pi / 4 * 0.7e-3**2, height=0.7e-3, width=0.7e-3, mass_per_length=0.60e-3, bundled=True),
    "rod 1.0 mm": dict(area=np.pi / 4 * 1.0e-3**2, height=1.0e-3, width=1.0e-3, mass_per_length=1.10e-3, bundled=True),
    "strip 0.3 x 3 mm": dict(area=0.9e-6, height=0.3e-3, width=3e-3, mass_per_length=0.9e-6 * carbon_density),  # Its sellers list 1.2 g/m, which would be 1,330 kg/m^3
    "strip 0.5 x 3 mm": dict(area=1.5e-6, height=0.5e-3, width=3e-3, mass_per_length=2.3e-3),
}
# Let in flush at the wing's very front, in the seam of the D-box's sheets (A, A'): bare 6 lb/ft^3 balsa, sanded to a radius of some 0.5 mm, takes a dent
# from the first grass stem; the rod spreads the knock. Its own radius is half that, so the nose sanded to its gauge just touches it (Peter's builder's audit, 2026-12-30)
leading_edge_rod = "rod 0.5 mm"
# The rib caps: strips of unidirectional carbon (spread tow or thin sheet) on the top and bottom edges of each
# rib tail, overlapping the spar and the trailing edge [GRG, JOY]. Their thickness is a design variable; their
# width covers the rib's edge, with room for the glue (an estimate):
rib_cap_width = 1.0e-3
# The thinnest rib caps of free-flight practice: carbon tow or unidirectional tape, 0.08-0.13 mm (Joyner); the thinnest pultruded strip sold 3 mm wide is 0.3 mm;
# 1.0 mm wide, 0.13, 0.4 and 0.5 mm (DPP, R&G, Free Flight Supplies, Wind Catcher RC)
rib_cap_thickness_min = 0.1e-3
# The shallowest rib tail [m] that is cut from the rib sheet (1/32 in balsa) and survives the weeding: an ASSUMPTION
# (judged), 1.0 mm, to measure with a coupon of tapering strips on Peter's Cricut. The knife blade cuts balsa in
# several passes under pressure, and Cricut's guidance for its woods warns that narrow sections "can separate, fall
# apart or be crushed" [KBlade]; its stated floor, about a pencil's width, is for the thicker woods, and 1/32 in balsa
# rib tails in practice run to about a millimetre at the trailing-edge stock.
rib_tail_depth_min = 1.0e-3
# Behind the spar, over which an open bottom's rib turns from the airfoil's lower side into its own even fall in depth
# (`constructions.rib_edge`): judged, as short as keeps the pull of the rib cap that bends with it at half its glue's strength (`structures.rib_joints`)
rib_edge_bend = 6e-3
rib_cap_ramp = 8e-3  # Behind the spar, over which the rib caps come out from under the D-box's sheets (feather/cad/builtup.py): judged, a slope of 1:30 (`structures.rib_joints` checks it)
# The plate that joins the wing's halves, on edge between the spar caps (feather/cad/builtup.py, where each is explained; all judged)
# 7075-T6 aluminium (as rolled plate, T651), alike in every direction: the brace is a shallow V, whose arms run some 13 deg off any one line. A 0/90 carbon plate has
# 500 MPa along its fibres and some 320 there (Tsai-Hill, with 85 MPa of shear between them: judged). The least that AMS-QQ-A-250/12 asks of plate 1/4 to 1/2 in thick is
# 78 ksi, and 67 ksi of yield (from memory: check on the certificate; merchants' sheets give 540 and 465 MPa at the most, Smiths Metal Centres, 7075)
brace_strength = 538e6  # [Pa]
brace_yield = 462e6  # [Pa] Past it, it stays bent: above the ultimate load too
brace_density = 2810.0  # [kg/m^3]
brace_margin = 1.25  # The least on the strength (judged)
brace_bond_strength = 10e6  # Of epoxy on abraded carbon and aluminium [Pa] (judged)
brace_glue = 0.05e-3  # Its thickness at the corner of each edge that comes nearest its cap [m] (judged)
fitting_factor = 1.15  # On a fitting's load (CS 22.625)
brace_plate_max = 5e-3  # The thickest plate that the optimizer counts on [m]
joint_margin = 1.5  # On a glued joint's judged strength at the ultimate load, as on the brace's bond (judged)
# The sharpest leading edge [m, radius] the build holds: an ASSUMPTION (judged), 0.5 mm, to check on a coupon: what a
# balsa leading-edge strip keeps when sanded and handled without denting, and what 25 g/m^2 glass or carbon tissue
# drapes over wet. Sharper noses also stall abruptly from the leading edge, which the section model does not see.
leading_edge_radius_min = 0.5e-3

# The drag of the step under an open-bottomed wing (A, H), on the step's depth: an ESTIMATE from a shear balance along
# the separated bubble, K_e (1 - Cp_s): K_e 0.07 (0.02 to 0.21), Cp_s the lower side's pressure coefficient ahead of the
# step, 0.28; so 0.014 to 0.15. The shear along the bubble less the friction of the fairing that stands for it
# (`constructions.air_section`), which is turbulent (`feather.transition`): K_e was 0.11 until 2026-12-30, when the fairing's
# friction was laminar, and part of that is now counted there. No measurement at this step (Reynolds number about 1000 on
# its depth) was found, and the shear layer is only probably transitional before it reattaches (judged, 75%). A glide test, open against faired, would settle it.
step_drag_coefficient = 0.05

# The clear nitrate dope that keeps damp out of the bare D-box (A, A'), on its outside, dry [kg/m^2]: one thin coat,
# thinned 1:1 (judged). A water-based sealer would warp sheet this thin.
dbox_sealer_areal_density = 4e-3
# One ply of the 25 g/m^2 glass on the D-box (`constructions.Settings.dbox_glass`), cured [kg/m^2]: as much resin as cloth and a fifth more. Laid by hand and blotted with no vacuum: a
# 600 in^2 wing, whose epoxy was scraped off on the wing, gained 1.9 oz, 70 g/m^2 with its cloth (airfieldmodels.com, "Apply Fiberglass Cloth"); a builder of free-flight D-boxes who rolls and
# blots each ply on film still finds "60% epoxy", 62 g/m^2 of such cloth (gregorie.org, "D-box options"); Easy Composites and Model Aviation name equal weights, 50, as the aim. Read
# 2027-01-02. The build weighs each sheet before it is glued on, and takes none over `dbox_ply_most`. Its stiffness is its fibres', 148 N/mm in shear however wet it is (`vtail_skins`)
dbox_ply_areal_density = 55e-3
dbox_ply_most = 65e-3

### Balsa (6 lb/ft^3, as `balsa_density`): strengths from [WH], scaled by density from 0.16 to 0.096
_balsa_scale = balsa_density / 160
balsa_bending_strength = 21.6e6 * _balsa_scale  # Modulus of rupture, along the grain: 13 MPa
balsa_shear_strength = 2.1e6 * _balsa_scale  # Along the grain (as a vertical-grain web carries it): 1.3 MPa
balsa_transverse_ratio = 0.015  # E_T / E_L, as in structure.sheet_buckling_stress
# Across the grain, in tension: JUDGED, 1 MPa at 160 kg/m^3 scaled the same way (no source found; pull a butt-glued coupon).
# It is what an end-grain joint on the side of a vertical-grain web holds: a tenth or less of the strength along the grain
balsa_cross_grain_strength = 1.0e6 * _balsa_scale  # 0.6 MPa
# In rolling shear (across the grain, on the sheet's face: a chordwise pull on the spanwise-grained D-box): 18-28% of the shear
# strength along it, and a modulus G_RT of 0.005 E_L for balsa ([WH], both from memory: check)
balsa_rolling_shear_strength = 0.2 * balsa_shear_strength  # 0.25 MPa
balsa_rolling_shear_modulus = 0.005 * balsa_youngs_modulus  # As the strength, from memory: check
# Sheet stock [m]: 1/64, 1/32, 3/64, 1/16, 3/32 in; sold 3 or 4 in wide, 36 in long, cut to the cutting mat.
balsa_sheet_stocks = tuple(k / 64 * u.inch for k in (1, 2, 3, 4, 6))
# The V-tail cores' thicknesses, as they are sold [m]: Rohacell 31's judged to be as IG 51's
vtail_core_stocks = dict(rohacell=(1.0e-3, 1.5e-3, 2.0e-3, 3.0e-3), balsa=balsa_sheet_stocks[1:])
balsa_sheet_length = 0.914  # Of balsa sheet and strip as sold, 36 in [m]
balsa_sheet_width = 4 * u.inch
cutting_mat = (12 * u.inch, 24 * u.inch)  # Cricut's long mat: three 4 in sheets side by side, cut to 24 in
# What its knife blade cuts of that mat (feather/cad/nesting.py; the hours model, `constructions.build`, counts the whole mat):
# 10.5 x 23.5 in, at least 1/4 in from the wood's edges, or the blade breaks; wood at most 11 in wide, or it passes under
# the star wheels; balsa of 1/32, 1/16 and 3/32 in; pieces at least 0.75 in each way [Cricut].
cricut_wood = (11 * u.inch, 23.5 * u.inch)
cricut_edge = 1 / 4 * u.inch
cricut_balsa = tuple(k / 32 * u.inch for k in (1, 2, 3))
cricut_piece_min = 0.75 * u.inch

### One ply of glass, 25 g/m^2 (style 106) at 0/90 deg [RG]: 45 g/m^2 and 0.027 mm as laminated by hand. Its
# moduli are estimates (no source covers such light cloth: materials.md): 12-16 GPa along either fibre
# direction at Vf 0.35, and an in-plane shear modulus of about 3 GPa (matrix-dominated).
glass_ply = dict(areal_density=45e-3, thickness=0.027e-3, youngs_modulus=14e9, shear_modulus=3e9)
# What to buy for each skin (`glass_ply`, `carbon_tissue`, `vtail_skins`): its dry weight [kg/m^2], its name, and more.
skin_cloths = dict(glass=(25e-3, "E-glass, style 106", "plain weave, 0.75 oz/yd^2"), carbon=(20e-3, "carbon spread tow", "+-45 deg"),
                   carbon_tissue=(17e-3, "carbon tissue", "a veil, 0.5 oz/yd^2"))
light_glass = f"{1e3 * skin_cloths['glass'][0]:.0f} g/m^2 glass"  # In the texts: on the brace's edges too, between its aluminium and the carbon
# Carbon tissue (non-woven veil), about 17 g/m^2 (0.5 oz/yd^2), vacuum-bagged in about its weight of resin, as
# Bauer's molded wings (precedents.md). Its modulus is an assumption, the napkin's (2 GPa), to measure: a
# random-mat laminate at Vf of about 0.15 might reach 5-10 GPa. Shear modulus as isotropic, nu 0.33.
carbon_tissue = dict(areal_density=34e-3, thickness=0.03e-3, youngs_modulus=2e9, shear_modulus=0.75e9)

### Heat-shrunk Mylar (polyester film): areal density by thickness [MAcov], modulus about 4 GPa (DuPont gives
# 3.5-4.5 GPa for Mylar A).
mylar_films = {5e-6: 6.8e-3, 7.5e-6: 10.2e-3, 10e-6: 13.6e-3, 12.5e-6: 20.4e-3}  # thickness: kg/m^2
mylar_youngs_modulus = 4e9
mylar_shear_modulus = mylar_youngs_modulus / 2.6  # Alike in every direction, Poisson's ratio 0.3
# The tension shrinking leaves in it is an ASSUMPTION, 3 MPa, to measure on a frame: it sets how far the wing may bend before the
# film on top goes slack, and it presses on the rib caps and the trailing-edge strip.
mylar_shrink_stress = 3e6
mylar_adhesive_areal_density = 2e-3  # Of covered area; 3M 77 spray or a heat-activated one, on the frame's edges only: an estimate

### Foam cores, hot-wired. Shear strength: EPS data sheets (EN 13163 classes) give about 0.75 of the
# compressive strength at 10% strain (from memory, not checked), and the same ratio is taken for XPS, whose
# maker gives none (conservative: XPS is usually stronger in shear). Cell sizes: EPS is fused beads of about
# 1-2 mm; XPS cells are about 0.2 mm (both estimates); with [AND], a core holds its bulk properties only where
# it is at least 6 cells thick.
foam_shear_to_compressive = 0.75
foam_cores = {
    "EPS": dict(density=eps_density, shear_modulus=eps_shear_modulus(eps_density),
                shear_strength=foam_shear_to_compressive * eps_compressive_strength(eps_density), cell_size=1.5e-3),
    "XPS": dict(density=xps_density, shear_modulus=xps_shear_modulus,
                shear_strength=foam_shear_to_compressive * xps_compressive_strength, cell_size=0.2e-3),
}
foam_cells_across_min = 6  # [AND]
