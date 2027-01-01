# How far the flight can be trusted

The simulator flies its own model: strips with a memory, in `src/airplane/`. This page holds it against the design's (AeroBuildup with the design's
lifting line for the induced drag, `feather/analysis`), against closed forms, and against what cannot be otherwise. Neither has been held against a flight.
`cargo test -p flight` runs the checks marked (t); the tables are from `sim/tables/check.py`, whose head says how, for `designs/feather.json` of 2027-01-01, at sea level
(1.225 kg/m³), in ordinary air (n_crit 9).

## Against the design

### Straight glides

| Speed [m/s] | Sink: design | simulator | | Elevator [deg]: design | simulator |
|---|---|---|---|---|---|
| 2.08 | 0.221 | 0.207 | -6.2% | -0.1 | -1.5 |
| 2.26 | 0.184 | 0.181 | -1.5% | 2.2 | 0.2 |
| 2.45 | 0.186 | 0.187 | +0.2% | 3.6 | 1.6 |
| 2.67 | 0.194 | 0.198 | +1.8% | 4.9 | 2.9 |
| 2.90 | 0.213 | 0.216 | +1.4% | 5.6 | 4.1 |
| 3.15 | 0.244 | 0.247 | +1.4% | 6.5 | 5.1 |
| 3.42 | 0.293 | 0.295 | +0.8% | 7.1 | 5.8 |
| 3.71 | 0.366 | 0.363 | -0.7% | 7.5 | 6.3 |
| 4.04 | 0.470 | 0.461 | -1.8% | 7.7 | 6.5 |
| 4.39 | 0.614 | 0.595 | -3.0% | 8.0 | 6.7 |
| 4.76 | 0.816 | 0.775 | -4.9% | 8.4 | 6.9 |
| 5.18 | 1.142 | 1.014 | -11.2% | 8.8 | 7.0 |

Over the speeds that the airplane is flown at, 2.2 to 4.4 m/s, the sink agrees to 3%. Where it does not:

- **Slower than 2.2 m/s, up to 6% less sink.** The lift falls off there over a few tenths of a degree; the lifting line spreads the first separation along the span,
  where AeroBuildup has all sections at one angle of attack.
- **Faster than 4.7 m/s, 5 to 11% less sink.** The wing twists nose-down with speed, here by 3.3° at the tip at 4.7 m/s. The design takes the
  twisting moment of the section as built; here the aft section yields first and relieves it. NeuralFoil's own confidence is under 0.75 there.
- **The elevator is 1.2 to 2.0° less down,** because AeroBuildup has the wing's lift further ahead: by one fit of its own, `neutral_point_deviation_due_to_unsweep`, and by the sections' moments.
  AeroSandbox's `LiftingLine` and its vortex lattice side with the strips here. So by two methods against one, the airplane will probably need less down-trim than the design says.

In very smooth air (n_crit 11), which the wing meets where the gusts' rms is near none, the sink agrees with the design's own smooth polar to 3%, from 2.2 to 4.4 m/s. Both sink more there than in ordinary air below 2.9 m/s, by 5 to 8% at least sink: the
laminar bubble lasts longer. Between the two airs the model goes evenly, up to gusts of 0.1 m/s rms; the telemetry says where it is (`smooth`), and the page's polar goes with it.

### Turns, by elevator and rudder

| Bank [deg] | Speed [m/s]: design | simulator | Sink: design | simulator | | Elevator, rudder, sideslip [deg]: design | simulator |
|---|---|---|---|---|---|---|---|
| 5 | 2.41 | 2.45 | 0.188 | 0.187 | -0.3% | 3.3, 6.4, 2.5 | 1.1, 4.2, 3.2 |
| 10 | 2.53 | 2.56 | 0.198 | 0.198 | -0.1% | 2.8, 10.2, 4.9 | 0.7, 7.5, 5.8 |
| 15 | 2.66 | 2.63 | 0.214 | 0.209 | -2.3% | 0.4, 12.4, 6.6 | -0.7, 9.9, 8.5 |
| 20 | 2.78 | 2.85 | 0.236 | 0.235 | -0.6% | -3.3, 14.1, 8.4 | -2.4, 11.6, 8.9 |
| 25 | 2.93 | 2.99 | 0.264 | 0.264 | -0.2% | -7.2, 13.8, 9.9 | -5.4, 13.5, 9.3 |
| 30 | 3.08 | 3.16 | 0.299 | 0.302 | +1.1% | -11.0, 13.3, 11.5 | -8.9, 15.9, 8.5 |
| 35 | 3.25 | 3.27 | 0.340 | 0.365 | +7.1% | -14.7, 12.3, 12.9 | -15.3, -4.8, 25.0 |
| 40 | 3.44 | 3.38 | 0.391 | 0.347 | -11.1% | -18.8, 12.4, 12.8 | -16.8, 5.1, 18.0 |

At the nearest speeds that the simulator was flown at, in steps of a few hundredths. Up to 30° the sink agrees to 3% and the controls to 3°. A steep turn can be held in more than one way: by the rudder, or in a sideslip of 20° and more that rolls
the airplane into its dihedral, and which of them exists changes over a few hundredths of a metre a second. The rows at 35 and 40° are of the second kind, and are not the design's turns.

### Climbs, the cell at 3.7 V

| Throttle | Speed [m/s] | Climb [m/s]: design | simulator | without the stream | Shaft [rev/min] | | Thrust [N] | |
|---|---|---|---|---|---|---|---|---|
| 100% | 4.05 | 1.56 | 1.65 (+6%) | 1.72 (+11%) | 5961 | 5958 | 0.357 | 0.358 |
| 100% | 4.60 | 1.50 | 1.58 (+5%) | 1.68 (+12%) | 6000 | 5997 | 0.340 | 0.341 |
| 60% | 3.47 | 0.58 | 0.65 (+12%) | 0.66 (+15%) | 4486 | 4484 | 0.184 | 0.184 |
| 60% | 4.07 | 0.50 | 0.55 (+10%) | 0.59 (+18%) | 4546 | 4542 | 0.171 | 0.172 |

Settled: the climb is the mean of 20 s after two minutes of a pilot who holds the nose. The motor and the propeller agree to 0.1%. The design allows more for the propeller's stream over the wing's root, the pod and the tail than the simulator finds,
so it climbs 0.05 to 0.09 m/s slower: the page's climbs are the careful ones.

### Small disturbances

| Speed [m/s] | | Phugoid [1/s] | Dutch roll [1/s] | Spiral [1/s] | A plunge falls to 1/e in | A roll in |
|---|---|---|---|---|---|---|
| 2.37 | design (`asb.get_modes`) | -0.37 ± 1.58i | -3.65 ± 3.32i | -0.62 | 33 ms | 12 ms |
| | simulator | -0.49 ± 1.68i | -3.81 ± 3.40i | -0.77 | 62 ms | 38 ms |
| | simulator, the wing's shape held | -0.53 ± 1.72i | -3.98 ± 3.09i | -0.69 | 67 ms | 42 ms |
| | simulator, without the air's mass | -0.41 ± 1.68i | -3.71 ± 3.25i | -0.67 | 42 ms | 21 ms |
| | simulator, without either that or memory | -0.33 ± 1.69i | -3.49 ± 3.13i | -0.68 | 25 ms | 17 ms |
| 2.80 | design (`asb.get_modes`) | -0.33 ± 0.92i | -4.17 ± 4.27i | -0.39 | 27 ms | 14 ms |
| | simulator | -0.32 ± 1.63i | -4.88 ± 2.58i | -1.02 | 50 ms | 33 ms |
| 3.50 | design (`asb.get_modes`) | -0.30 ± 1.18i | -4.96 ± 4.69i | -0.53 | 23 ms | 9 ms |
| | simulator | -0.31 ± 0.91i | -4.55 ± 3.08i | -1.33 | 38 ms | 21 ms |
| | simulator, the wing's shape held | -0.37 ± 1.13i | -4.66 ± 2.93i | -1.06 | 46 ms | 29 ms |

- **All slow motions die out at each of these speeds, in both models.** At 2.4 m/s they are the design's to a quarter. Faster, the Dutch roll swings 40% slower than the design's and the spiral closes two to three times as fast; the design's own numbers
  wander with the kinks in its lift curve, but that is not shown to be all of it.
- **A roll dies out in some 40 ms, not 12, and a plunge in 60, not 33.** The air that goes along with the wing (39 g of it, with 67 g of airplane) has 1.6 times the whole airplane's own moment of inertia in roll, and the wing's new lift comes over some chords
  of flight. Without these two the simulator has about the design's numbers.

### It holds its speed

| Elevator [deg] at [m/s] | 2.4 | 2.8 | 3.3 | 3.5 | 3.7 | 4.0 | 4.5 | 5.0 | 5.5 | Let go at 4.5, after a minute at |
|---|---|---|---|---|---|---|---|---|---|---|
| design | 3.24 | 5.28 | 6.92 | 7.25 | 7.47 | 7.72 | 8.16 | 8.66 | 9.14 | |
| simulator, as it is | 1.19 | 3.66 | 5.53 | 5.95 | 6.24 | 6.52 | 6.79 | 6.93 | 7.01 | 4.27 m/s |
| simulator, the wing's twist and its aft section held | 0.93 | 3.42 | 5.53 | 6.06 | 6.44 | 6.88 | 7.35 | 7.66 | 7.97 | 4.37 m/s |

| Margin along the trims [% of the mean chord] from | 2.4 to 2.8 | 2.8 to 3.3 | 3.3 to 3.5 | 3.5 to 3.7 | 3.7 to 4.0 | 4.0 to 4.5 | 4.5 to 5.0 | 5.0 to 5.5 |
|---|---|---|---|---|---|---|---|---|
| simulator, as it is | 18.0 | 16.4 | 12.5 | 10.1 | 8.0 | 6.2 | 4.4 | 3.5 |
| simulator, twist and aft section held | 18.8 | 19.0 | 15.6 | 13.5 | 12.4 | 10.5 | 9.2 | 11.3 |

Faster always asks for more elevator down, up to 5.5 m/s. But each metre a second asks for less than the one before: with speed the wing's tips twist down (1.4° at 3.3 m/s, 3.3° at 4.7), which takes lift from the swept wing's rear and pushes the nose up. That
takes half of the margin at 4.5 m/s. `asb.get_modes`, and any static margin of a wing of one shape, leaves it out. From 4 to 5.5 m/s half a degree of elevator is all there is between the speeds.

The derivatives about the center of gravity. The simulator's are from flows a degree to either side of the trim, at the wing and at the tail; the design's are slopes at a point (`asb.get_modes`'s), which wander with each kink of the sections' lift:

| | CLa | Cma | Cmq | CYb | Clb | Cnb | Clp | Cnp | Clr | Cnr |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.6 m/s, design | 5.33 | -1.17 | -11.09 | -0.53 | -0.21 | 0.11 | -0.42 | -0.04 | 0.11 | -0.11 |
| simulator | 5.35 | -0.83 | -8.12 | -0.40 | -0.24 | 0.07 | -0.48 | -0.03 | 0.17 | -0.08 |
| 3.3 m/s, design | 5.21 | -1.19 | -10.89 | -0.54 | -0.24 | 0.11 | -0.56 | -0.02 | 0.08 | -0.11 |
| simulator | 5.22 | -0.82 | -8.27 | -0.36 | -0.23 | 0.05 | -0.53 | -0.03 | 0.10 | -0.07 |
| 4.2 m/s, design | 5.94 | -1.21 | -8.49 | -0.48 | -0.26 | 0.07 | -0.73 | -0.03 | 0.03 | -0.08 |
| simulator | 5.45 | -0.91 | -8.16 | -0.36 | -0.23 | 0.05 | -0.56 | -0.04 | 0.05 | -0.07 |

The wing's agree. The tail's depend on how large the motion is, in both models: its thin plates, at a Reynolds number of some 10,000, are steepest within a fraction of a degree of no lift. Over the same swing they agree: at 2.6 m/s Cmq is -5.2 by the design and -5.0 here for ±7° at
the tail, as in a real swoop, and Cma over ±1° is -0.86 and -0.83. At 3.3 m/s the simulator's Cma stays a fifth to a quarter smaller, and its Cnb a third or more at all speeds: of the two, it is the more careful about stability. The static margin along the trims is 16% by the design's own secant and 15% here.
Nobody has measured such a plate at this size.

### With the sticks held

`sim/tables/hands_off.py designs/feather.json`: flights of a minute with the sticks where they trim it, in calm air from small pushes, and in the gusts of a wind, the nose at eight angles to it. How many stay, by a pilot's bounds (its head has them):

| | Speed [m/s] | Sink [m/s] | Elevator, rudder [deg] | Calm | 2 m/s of wind | 4 m/s |
|---|---|---|---|---|---|---|
| Glide, least sink | 2.34 | 0.182 | 0.8, 0 | 5 of 5 | 1 of 8 | 0 of 8 |
| Glide | 3.00 | 0.228 | 4.6, 0 | 5 of 5 | 8 of 8 | 7 of 8 |
| Turn, 25° | 2.92 | 0.256 | -6.5, 12.9 | 5 of 5 | 7 of 8 | 2 of 8 |
| Climb, 60% | 3.02 | -0.66 | 8.1, -1.5 | 4 of 5 | 8 of 8 | 0 of 8 |
| Climb, full throttle | 3.51 | -1.63 | 9.4, -1.0 | 0 of 5 | 0 of 8 | 0 of 8 |

- **At least sink, gusts stall it again and again:** it flies within a few tenths of a metre a second of the stall. At 3 m/s it stays, for 0.05 m/s more sink.
- **At full power a wing drops first:** a bank of 1° doubles in about 2 s, the turn tightens, and then the nose falls and it dives. A push in speed alone dies out.
- **At 60% it stays, but not in 4 m/s of wind:** there all eight flights end in a dive, 53 to 76° down.

### The throttle's mix to the elevator

From the glide at 3 m/s, the stick let go, the throttle is set to 60% at once, and with it so much elevator down; for a minute, in calm air:

| Mix [deg] | The glide's trim exact | 1.5° too little down | 1.5° too much down |
|---|---|---|---|
| 0 | climbs, nose to 35° | climbs, 40° | climbs, 30° |
| 1 | climbs, 32° | climbs, 37° | climbs, 25° |
| **1.5** | **climbs, 30°** | **climbs, 35°** | **climbs, 22°** |
| 2 | climbs, 28° | climbs, 34° | dives |
| 2.5 | climbs, 25° | climbs, 32° | dives |
| 3 | climbs, 22° | climbs, 30° | dives |
| 3.5 | dives | climbs, 28° | dives |

Too little mix only lifts the nose, and the airplane finds its climb by itself; too much is a dive, to 57° down and 10 m/s. The reason is a second trim. The elevator that holds the climb at 60% is 8.1° at 3.0 m/s, 8.4° at 3.8, and falls again to 7.9° at 5.4: so one and the same stick has two speeds, and at the faster the nose no longer
comes up by itself. With 3.5° of mix (8.1° in all) the airplane passes 5 m/s within two seconds of the throttle, and that trim with it.

So the mix is the most that allows for a trim a degree and a half off: **1.5° at 60%**, half of it at 30%. How sure that is, by what the model is least sure of; the limit is that of mix and trim error together, 3.3° as modeled:

| | Dives from [deg] |
|---|---|
| The propeller's stream half, three quarters, five quarters as strong | 2.7, 3.0, 3.8 |
| The glide trimmed for 2.8, 3.2, 3.4, 3.5 m/s in place of 3.0 | 4.3, 2.6, 2.1, 1.9 |
| The center of gravity 2 mm aft, 2 mm forward | 3.1, 3.6 |
| The motor canted 6 to 12° | 3.2 to 3.45 |
| The tail's lift slope 20% less or more, or its kink smoothed | 3.3 to 3.6 |
| At 1,350 m; in very smooth air | 3.5; 3.4 |

With 1.5° and the stick let go:

- The nose goes to 30° and settles at 16°, at 1.9 to 4.7 m/s on the way, and it climbs at 0.8 m/s. How fast the throttle opens, up to 3 s, changes the nose by less than a degree. In 2 m/s of wind all eight flights climb on, two of them after stalls of a second or so.
- **It climbs in a circle,** to the right, at 16° of bank, one turn in 10 s. A tilt of the shaft by 2° to either side does not change that. The circle is part of what holds it: kept straight by the rudder alone it swings between 1.0 and 4.7 m/s and stalls again and again, for this elevator trims straight flight at
  some 2.5 m/s. To climb straight, the pilot has to ease the stick forward as well.
- From least sink, and not 3 m/s, the nose goes past 40° and the wing stalls for a moment.
- At full throttle the same mix (2.5°) lifts the nose to 42°, and the airplane flies on at 6 m/s, near its top speed. More mix leads to a dive: none was found that holds full power.

Rudder alone, 10° at once, lifts the nose by 0.3° in the first second at 2.4 m/s and by 3.0° at 3 m/s; then it falls by 2°. (The first design's nose rose by 7°, with 12° of rudder, its tail set at a steeper angle to the flow.)

### A propeller at an angle to the air

It turns clockwise as seen from behind, in the CAD (`feather/cad/pod.py`) and here; so its torque rolls the airplane left, and with the nose up its right side pulls more and the nose goes left (the P-factor); slipping to the right its upper side does, and the nose goes down. By blade elements the mean moment over a turn is w/2 times
what the thrust gains by turning faster, w being the flow across the axis, whatever the blades are; so it is taken from the propeller's own data, and so is the force across the axis, a fin's, from its torque. The other effects of the angle (thrust and torque themselves) are of its square.

| At full power, before the motor was canted, for each radian between axis and flow | 2.4 m/s | 3.0 | 4.05 |
|---|---|---|---|
| Moment to the side [N mm] | 1.8 | 2.3 | 3.0 |
| Force across the axis, 0.26 m ahead of the center of gravity [mN] | 10.6 | 13.3 | 18.6 |
| The same by elements of the CAD's blades, with the momentum of each ring (`sim/tables/propeller.py`) | 1.0, 8.8 | 1.3, 10.8 | 1.7, 14.4 |
| Ribner's fin, of these blades' side (NACA Rep. 819), in the flow at the disc | 6.7 | 9.2 | 14.3 |

The blades of the CAD give only 0.55 of the thrust that the data have (those are of blades of another make, relatively wider), and so less of this too; the moment is within 5% of w/2 dT/dΩ for them as well. It is small: at the climb's 1.6° of angle of attack the P-factor is 0.08 N mm, where the
torque is 4.3 about the roll axis.

### The motor's cant, and what else the first design taught

The design of 2026-12-31 held its speed above 3.3 m/s hardly at all (a margin of 0 to 4%), lifted its nose with rudder, and left every climb by its nose within ten seconds. Why, cause by cause, and what each angle of the motor does, was worked out on that design
and is in this file's history (`git show 688b8a6:sim/flight/VALIDATION.md`). What it came to:

- The shaft ran 29 mm under the center of gravity. Canted 9° down, its line passes 7 mm over it. More cant than that helps no further: the stream goes with the shaft, up under the wing's root and over the tail.
- It needs no tilt to the side. The P-factor is worth 0.1° of rudder; the torque asks for 0.5 to 0.8° one way and the stream's swirl for 1.5 to 1.8° the other. That sum of large parts is the least sure number here, so the sign of a tilt has to come from the
  first flights. The final design circles to the right in the climb with the rudder let go (above).
- A static margin of 16% and more, and more dihedral, let the climb at 60% hold itself; at full power only ten points more with a flatter tail did.

## Against closed forms

| | Here | Known |
|---|---|---|
| (t) A sudden angle of attack on an elliptic wing of aspect ratio 6: the lift from one half-chord on, as a share of its last | within 0.04 | R. T. Jones, NACA Rep. 681 (1940) |
| (t) The same, aspect ratio 3 | within 0.05 | the same |
| (t) The lift slopes of these wings | 4.38, 3.20 | 4.53, 3.36 (Helmbold) |
| (t) A step gust on a strip in mid-wing | within 0.06 | Küssner's function, by Jones |
| (t) That gust's downwash at the tail | a sixth of it for 0.05 s, then the starting vortex goes by (0.15 to 0.2 s), and from 0.3 s on it stays | 0.5 m at 3.3 m/s: 0.15 s |
| (t) Ground effect: the induced drag less by, at 0.1, 0.2 and 0.4 spans up | 0.49, 0.27, 0.12 | 0.49, 0.29, 0.12 (Wieselsberger, NACA TM 77, 1922) |

## What cannot be otherwise

- (t) Tumbling for 4 s without air, the airplane keeps its energy to 0.02% of what moves and its turning to 0.06% (its frame's damping takes some; its inertia is that of the wing at rest, but for what the bending swings aside).
- (t) Left is right in the mirror, to 1e-9, through 5 s of rudder and stall, and through 8 s of gusts. (t) A steady wind changes nothing but the place, to 1e-6 m in still air and 1e-8 m in gusts that it carries along. (t) A copy flies on as the original.
- (t) The propeller's stream carries its torque and, once it has its speed, its thrust, to 3%, from 5 cm to 0.8 m behind it.
- (t) The motor, turning evenly, turns the airplane as hard as the air holds its propeller, to 0.1%.
- (t) The energy's account, drag, thrust and what the air gives, adds up at every step, and over 2 s through a gust's edge with power on to the height and speed that it had, to 1 cm of 85.
- (t) Thrown down in four attitudes on each of seven grounds, on a slope, against a hut, it comes to rest and never has more energy than it brought. It breaks a wing where the design's own margins say that the spar fails (0.69 N m at the root), or tears
  the wing off its pylon at a turn of 2.4 N m, as `feather/cad/wing_mount.py` has it.
- The ground's contact gives no energy: of 210 throws at up to 8 m/s on all grounds, no touch left the airplane with 0.2 mJ more than it had. In the flight after a touch the energy rises by up to 5 mJ (of some 1500), nearly always with a broken half that flails:
  the wing's bending is taken as small, and it is not then.
- Steps of 1/960 s against 1/3840 s, over forty flights of 5 s (15 to 40 m long) with the sticks thrown elsewhere in each second: the places at the end are 2 cm apart in the middle flight and 10 to 20 cm in the worst of twenty in still air, 7 cm and 20 to 40 cm in gusts of 0.5 m/s. With 1/480 s
  the wing's strips and their wakes upset each other from 5 m/s on, and the flights end metres apart; with 1/960 s this was looked for up to 9 m/s and not found (at 10 m/s the wing breaks).

## Far from a glide

Nothing here was measured; it is what the model does (`far_from_a_glide` in the tests prints it). The stick slowly back: a mush, then the nose falls by 30° and more, a metre is lost, and it flies again until the next, steeper each time if the stick stays back. Full rudder at the
stall: it yaws and swings, 45° of sideslip at most, in and out of the stall, and does not wind up into a spin: the dihedral rolls it level each time that the nose falls. On its back it
holds itself with the stick a little more than half forward, sinking 1 to 2 m/s, and slowly rolls out. Tail first it falls for half a second and swaps ends. A wing tip in tall grass turns it by some 50° within half a second and stops it.

## What is left out, or judged

- The time of a separation (3 half-chords) is from wind turbines at a hundred times the Reynolds number; a laminar bubble's own time is not known to me at all.
- The wing's own wake is straight behind it for the wing itself (for the tail it is where it went): in a circle of 2 m it curves, which would load the inner wing a little less.
- The propeller's stream does not bend with the airplane. The wing's thick wake does not slow the flow at the tail.
- Judged, for want of data: the servos' speed (60 mm/s) and force (0.8 N), the frame's damping (3%), the blades' folding, all of the grounds' softness and grip, gusts of 0.1 m/s as the edge of very smooth air (n_crit 11), and the
  elastic after a break. The rest is the design's own, by `sim/tables/aero.py`.
