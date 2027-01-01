# How far the flight can be trusted

The simulator flies its own model: strips with a memory, in `src/airplane/`. This page holds it against the design's (AeroBuildup with the design's
lifting line for the induced drag, `feather/analysis`), against closed forms, and against what cannot be otherwise. Neither has been held against a flight.
`cargo test -p flight` runs the checks marked (t); the tables are from `sim/tables/check.py`, whose head says how, for `designs/feather.json` of 2027-01-01 (its center of gravity 100 mm behind the root's leading edge), at sea level
(1.225 kg/m³), in ordinary air (n_crit 9).

## Against the design

### Straight glides

| Speed [m/s] | Sink: design | simulator | | Elevator [deg]: design | simulator |
|---|---|---|---|---|---|
| 2.10 | 0.227 | 0.214 | -5.8% | -4.7 | -5.8 |
| 2.28 | 0.190 | 0.188 | -1.1% | -1.1 | -3.3 |
| 2.47 | 0.193 | 0.193 | +0.3% | 1.3 | -1.3 |
| 2.69 | 0.201 | 0.206 | +2.2% | 3.0 | 0.4 |
| 2.92 | 0.221 | 0.225 | +1.6% | 3.9 | 2.0 |
| 3.17 | 0.254 | 0.257 | +1.2% | 5.0 | 3.3 |
| 3.44 | 0.304 | 0.305 | +0.4% | 5.8 | 4.2 |
| 3.74 | 0.379 | 0.375 | -0.9% | 6.2 | 4.9 |
| 4.06 | 0.484 | 0.475 | -2.0% | 6.6 | 5.4 |
| 4.41 | 0.630 | 0.612 | -2.9% | 7.1 | 5.7 |
| 4.79 | 0.834 | 0.794 | -4.8% | 7.6 | 6.0 |
| 5.21 | 1.175 | 1.037 | -11.8% | 8.0 | 6.2 |

Over the speeds that the airplane is flown at, 2.2 to 4.4 m/s, the sink agrees to 3%. Where it does not:

- **Slower than 2.2 m/s, up to 6% less sink.** The lift falls off there over a few tenths of a degree; the lifting line spreads the first separation along the span,
  where AeroBuildup has all sections at one angle of attack.
- **Faster than 4.7 m/s, 5 to 12% less sink.** The wing twists nose-down with speed, here by 3.3° at the tip at 4.7 m/s. The design takes the
  twisting moment of the section as built; here the aft section yields first and relieves it. NeuralFoil's own confidence is under 0.75 there.
- **The elevator is 1.1 to 2.6° less down,** because AeroBuildup has the wing's lift further ahead: by one fit of its own, `neutral_point_deviation_due_to_unsweep`, and by the sections' moments.
  AeroSandbox's `LiftingLine` and its vortex lattice side with the strips here. So by two methods against one, the airplane will probably need less down-trim than the design says.

In very smooth air (n_crit 11), which the wing meets where the gusts' rms is near none, the sink agrees with the design's own smooth polar to 3%, from 2.2 to 4.4 m/s. Both sink more there than in ordinary air below 3 m/s, by 6 to 7% at least sink: the
laminar bubble lasts longer. Between the two airs the model goes evenly, up to gusts of 0.1 m/s rms; the telemetry says where it is (`smooth`), and the page's polar goes with it.

### Turns, by elevator and rudder

| Bank [deg] | Speed [m/s]: design | simulator | Sink: design | simulator | | Elevator, rudder, sideslip [deg]: design | simulator |
|---|---|---|---|---|---|---|---|
| 5 | 2.42 | 2.45 | 0.194 | 0.193 | -0.2% | -0.1, 6.3, 2.5 | -2.2, 3.8, 3.3 |
| 10 | 2.55 | 2.56 | 0.203 | 0.203 | +0.1% | -0.5, 10.0, 4.9 | -2.5, 6.9, 5.9 |
| 15 | 2.68 | 2.63 | 0.221 | 0.215 | -3.0% | -2.2, 13.8, 6.6 | -4.0, 9.4, 8.7 |
| 20 | 2.79 | 2.85 | 0.243 | 0.241 | -0.7% | -5.9, 14.3, 8.5 | -5.6, 11.5, 9.0 |
| 25 | 2.94 | 2.99 | 0.272 | 0.271 | -0.1% | -9.7, 13.6, 9.8 | -8.3, 13.6, 9.5 |
| 30 | 3.09 | 3.11 | 0.307 | 0.371 | +20.6% | -13.3, 13.1, 11.5 | -14.0, -8.5, 26.8 |
| 35 | 3.26 | 3.27 | 0.350 | 0.376 | +7.6% | -16.9, 12.4, 12.5 | -17.6, -7.3, 26.4 |

At the nearest speeds that the simulator was flown at, in steps of a few hundredths. Up to 25° the sink agrees to 3% and the controls to 4.4°. Steeper than some 28° the clean turn asks for more than the ruddervators have: elevator and rudder together 26° at 30° of bank by the design too, where their stops are at 25°. What the
simulator finds there is a sideslip of 26° that rolls the airplane into its dihedral, and sinks 8 to 20% more. At 40° it finds no steady turn.

### Climbs, the cell at 3.7 V

| Throttle | Speed [m/s] | Climb [m/s]: design | simulator | without the stream | Shaft [rev/min] | | Thrust [N] | |
|---|---|---|---|---|---|---|---|---|
| 100% | 4.05 | 1.55 | 1.64 (+6%) | 1.72 (+11%) | 5961 | 5958 | 0.357 | 0.358 |
| 100% | 4.60 | 1.49 | 1.57 (+5%) | 1.68 (+12%) | 6000 | 5997 | 0.340 | 0.341 |
| 60% | 3.47 | 0.57 | 0.64 (+13%) | 0.65 (+15%) | 4486 | 4484 | 0.184 | 0.184 |
| 60% | 4.07 | 0.49 | 0.54 (+11%) | 0.58 (+18%) | 4546 | 4542 | 0.171 | 0.172 |

Settled: the climb is the mean of 20 s after two minutes of a pilot who holds the nose. The motor and the propeller agree to 0.1%. The design allows more for the propeller's stream over the wing's root, the pod and the tail than the simulator finds,
so it climbs 0.05 to 0.09 m/s slower: the page's climbs are the careful ones.

### Small disturbances

| Speed [m/s] | | Phugoid [1/s] | Dutch roll [1/s] | Spiral [1/s] | A plunge falls to 1/e in | A roll in |
|---|---|---|---|---|---|---|
| 2.37 | design (`asb.get_modes`) | -0.36 ± 1.77i | -4.22 ± 3.23i | -0.51 | 33 ms | 12 ms |
| | simulator | -0.24 ± 2.16i | -2.35 ± 3.55i | -0.61 | 62 ms | 38 ms |
| | simulator, the wing's shape held | -0.29 ± 2.25i | -2.44 ± 3.35i | -0.57 | 67 ms | 42 ms |
| | simulator, without the air's mass | -0.18 ± 2.09i | -2.27 ± 3.56i | -0.52 | 42 ms | 21 ms |
| | simulator, without either that or memory | -0.16 ± 2.04i | -2.53 ± 3.41i | -0.53 | 29 ms | 17 ms |
| 2.80 | design (`asb.get_modes`) | -0.29 ± 1.33i | -3.95 ± 4.26i | -0.35 | 29 ms | 14 ms |
| | simulator | -0.23 ± 2.00i | -3.34 ± 3.48i | -0.86 | 50 ms | 33 ms |
| 3.50 | design (`asb.get_modes`) | -0.28 ± 1.34i | -4.94 ± 4.77i | -0.49 | 23 ms | 9 ms |
| | simulator | -0.27 ± 1.23i | -4.14 ± 3.38i | -1.23 | 38 ms | 21 ms |
| | simulator, the wing's shape held | -0.33 ± 1.39i | -4.32 ± 3.19i | -0.99 | 46 ms | 29 ms |

- **All slow motions die out at each of these speeds, in both models.** At 2.4 m/s the simulator's phugoid and Dutch roll lose a third to nearly a half less of their swing each second than the design's. Faster, the Dutch roll swings 20 to 30% slower and the spiral closes more than twice as fast; the design's own numbers
  wander with the kinks in its lift curve, but that is not shown to be all of it.
- **A roll dies out in some 40 ms, not 12, and a plunge in 60, not 33.** The air that goes along with the wing (39 g of it, with 67 g of airplane) has 1.6 times the whole airplane's own moment of inertia in roll, and the wing's new lift comes over some chords
  of flight. Without these two the simulator has about the design's numbers.

### It holds its speed

| Elevator [deg] at [m/s] | 2.4 | 2.8 | 3.3 | 3.5 | 3.7 | 4.0 | 4.5 | 5.0 | 5.5 | Let go at 4.5, after a minute at |
|---|---|---|---|---|---|---|---|---|---|---|
| design | 0.47 | 3.49 | 5.42 | 5.88 | 6.18 | 6.55 | 7.19 | 7.80 | 8.41 | |
| simulator, as it is | -2.04 | 1.28 | 3.79 | 4.37 | 4.82 | 5.30 | 5.80 | 6.11 | 6.33 | 4.43 m/s |
| simulator, the wing's twist and its aft section held | -2.26 | 1.09 | 3.79 | 4.47 | 5.03 | 5.63 | 6.36 | 6.84 | 7.19 | 4.42 m/s |

| Margin along the trims [% of the mean chord] from | 2.4 to 2.8 | 2.8 to 3.3 | 3.3 to 3.5 | 3.5 to 3.7 | 3.7 to 4.0 | 4.0 to 4.5 | 4.5 to 5.0 | 5.0 to 5.5 |
|---|---|---|---|---|---|---|---|---|
| simulator, as it is | 20.7 | 21.2 | 17.7 | 16.0 | 13.8 | 11.5 | 10.0 | 9.4 |
| simulator, twist and aft section held | 21.9 | 23.1 | 20.6 | 19.7 | 17.2 | 16.8 | 15.4 | 15.1 |

Faster always asks for more elevator down, up to 5.5 m/s, and let go at 4.5 m/s it stays there. But each metre a second asks for less than the one before: with speed the wing's tips twist down (1.4° at 3.3 m/s, 3.3° at 4.7), which takes lift from the swept wing's rear and pushes the nose up. That
takes a third of the margin at 4.5 m/s. `asb.get_modes`, and any static margin of a wing of one shape, leaves it out. (The wing stood 14 mm further ahead before, with a margin of 18 to 3.5%.)

The derivatives about the center of gravity. The simulator's are from flows a degree to either side of the trim, at the wing and at the tail; the design's are slopes at a point (`asb.get_modes`'s), which wander with each kink of the sections' lift:

| | CLa | Cma | Cmq | CYb | Clb | Cnb | Clp | Cnp | Clr | Cnr |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.6 m/s, design | 5.48 | -1.27 | -9.27 | -0.48 | -0.23 | 0.09 | -0.44 | -0.04 | 0.11 | -0.09 |
| simulator | 5.34 | -0.86 | -6.53 | -0.35 | -0.23 | 0.05 | -0.49 | -0.03 | 0.17 | -0.06 |
| 3.3 m/s, design | 5.16 | -1.38 | -10.30 | -0.52 | -0.24 | 0.10 | -0.55 | -0.02 | 0.08 | -0.10 |
| simulator | 5.19 | -1.01 | -7.87 | -0.35 | -0.23 | 0.05 | -0.52 | -0.03 | 0.11 | -0.07 |
| 4.2 m/s, design | 5.88 | -1.38 | -7.45 | -0.44 | -0.25 | 0.06 | -0.72 | -0.04 | 0.02 | -0.07 |
| simulator | 5.45 | -1.16 | -8.15 | -0.36 | -0.23 | 0.05 | -0.56 | -0.04 | 0.05 | -0.07 |

The wing's agree. The tail's depend on how large the motion is, in both models: its thin plates, at a Reynolds number of some 10,000, are steepest within a fraction of a degree of no lift. With the center of gravity 9 mm further back, at 2.6 m/s, Cmq was -5.2 by the design and -5.0 here over the same ±7° at the tail, as in a
real swoop, where the slope at a point gave -11. Cma here is a fifth to a third smaller than the design's, and Cnb up to a half: of the two, the simulator is the more careful about stability. Nobody has measured such a plate at this size.

### With the sticks held

`sim/tables/hands_off.py designs/feather.json`: flights of a minute with the sticks where they trim it, in calm air from small pushes, and in the gusts of 24 winds of each strength, three at each eighth of the circle. How many stay, by a pilot's bounds (its head has them):

| | Speed [m/s] | Sink [m/s] | Elevator, rudder [deg] | Calm | 2 m/s of wind | 4 m/s |
|---|---|---|---|---|---|---|
| Glide, least sink | 2.33 | 0.187 | -2.6, 0 | 5 of 5 | 1 of 24 | 0 |
| Glide | 3.00 | 0.234 | 2.5, 0 | 5 of 5 | 24 | 16 |
| Turn, 25° | 2.94 | 0.265 | -9.0, 13.3 | 5 of 5 | 21 | 1 |
| Climb, 60% | 3.42 | -0.65 | 6.1, -0.8 | 5 of 5 | 24 | 22 |
| Climb, full throttle | 3.97 | -1.65 | 7.8, -0.8 | 0 of 5 | 0 | 0 |

- **At least sink, gusts stall it again and again:** it flies within a few tenths of a metre a second of the stall. At 3 m/s it stays, for 0.05 m/s more sink; in 4 m/s of wind two times in three.
- **At full power a wing drops first:** a bank of 1° doubles in some 5 s, the turn tightens, and then the nose falls and it dives. A push in speed alone dies out.

### The throttle's mix to the elevator

From the glide at 3 m/s, the stick let go, the throttle is set to 60% at once, and with it so much elevator down; for a minute, in calm air, with a full battery, which is the worst for the nose:

| Mix [deg] | The glide's trim exact | 3.5° too little down | 3.5° too much down |
|---|---|---|---|
| 0 | climbs, nose to 36° | climbs, 49°, stalls | climbs, 21° |
| **1** | **climbs, 33°** | **climbs, 45°, stalls** | **climbs, 13°** |
| 1.5 | climbs, 31° | climbs, 44° | dives |
| 2.5 | climbs, 27° | climbs, 39° | dives |
| 4 | climbs, 18° | climbs, 35° | dives |
| 5 | dives | climbs, 31° | dives |

Too little mix only lifts the nose, and the airplane finds its climb by itself; too much is a dive, to 56° down and 10 m/s. The reason: at 60% throttle the elevator that trims it rises with speed, 5.3° at 3.0 m/s, 6.3° at 3.6 and 7.0° at 4.4, but no further than 7.1°, from 4.6 m/s on. With more than that there is no steady flight, and it dives. The
glide's own trim at 3 m/s is 2.5°, so 4.6° are left for the mix and a wrong trim together.

So the mix is the most that allows for a trim three and a half degrees off, two for a pilot who cannot see his speed, and one and a half as the design's trim and this one differ by 1.8° and no flight has told yet which is right: **1° at 60%**, half of it at 30%. How sure the limit is, by what the model is least sure of; it is that of mix and trim error together, 4.7° as
modeled:

| | Dives from [deg] |
|---|---|
| The propeller's stream half, three quarters, five quarters as strong | 4.3, 4.5, 4.9 |
| The glide trimmed for 2.8, 3.2, 3.4, 3.5 m/s in place of 3.0 | 6.0, 3.8, 3.1, 2.8 |
| The center of gravity 4 and 2 mm aft, 2 and 4 mm forward | 4.0, 4.4, 5.0, 5.4 |
| The motor canted 6 to 12° | 4.6 to 4.7 |
| The tail's lift slope 20% more or less; its kink smoothed | 4.2, 5.6; 5.2 to 5.4 |
| At 1,350 m; in very smooth air | 4.8; 4.8 |

With 1° and the stick let go:

- The nose goes to 33° and settles at 17°, at 1.7 to 4.7 m/s on the way, with a full battery. It climbs at 0.8 m/s with that, and at 0.63 m/s at the cell's mean voltage. In 2 m/s of wind all 24 flights climb on, none stalls.
- **It climbs in a circle,** to the right, one turn in 8 s at 3.8 m/s. With the shaft tilted 2° to the left it circles to the left, and climbs slower; 2° to the right changes little.
- Kept straight by the rudder alone it swings between 1.4 and 4.4 m/s and stalls again and again (not with 1.5° or more): to climb straight, the pilot has to hold the stick a little forward as well.
- From least sink, where the glide's trim is 5° further up, the nose goes past 45°.
- No mix was found that holds full power.

Near the ground, from the hand at 1.8 m: with this mix and 45% throttle, the motor running at it as the airplane leaves the hand, the nose level to 5° up, it climbs away with a glide trimmed anywhere from 2.7 to 3.5 m/s: never under 1.4 m, the nose at most 27° up, 1.5 to 4.6 m/s, 7.7 m higher or more after 20 s. Thrown at 2.5 m/s, nose 8° down, or
with a wing 10° low it still climbs, and is never under 0.5 m. Mixed 2.5° with the trim for 3.5 m/s it comes down within four seconds. Opening the throttle over some seconds costs height there, as it glides down meanwhile; at 50 m it keeps the speed down.

Rudder alone, 10° at once, now lowers the nose: by 4° in the first second at 2.4 and at 3 m/s, and at 3 m/s by 12° after two, with the bank. (The first design's nose rose by 7°, with 12° of rudder, its tail set at a steeper angle to the flow.)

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
and is in this file's history (`git show 08211ed:sim/flight/VALIDATION.md`). What it came to:

- The shaft ran 29 mm under the center of gravity. Canted 9° down, its line passes 8 mm over it. More cant than that helps no further: the stream goes with the shaft, up under the wing's root and over the tail.
- It needs no tilt to the side. The P-factor is worth 0.1° of rudder; the torque asks for 0.5 to 0.8° one way and the stream's swirl for 1.5 to 1.8° the other. That sum of large parts is the least sure number here, so the sign of a tilt has to come from the
  first flights. The final design circles to the right in the climb with the rudder let go (above).
- More static margin and more dihedral let the climb at 60% hold itself; at full power only a good deal more of both did.

### The pressure and the friction on the surface

The forces' view (`src/airplane/flow.rs`, tables from `sim/tables/flow.py`, which prints these numbers) has them from the boundary layer that NeuralFoil gives for the very sections of the flight's tables, in ordinary air, with the ruddervator and the aft section where they are. Integrated over the chord they say again what the flight has from the same network's lift and drag:

| From -2 to 8° of angle of attack, Reynolds numbers of 12,000 to 90,000 (tail: 5,000 to 30,000) | cl by the pressure, off by rms | at most | Friction's share of cd at 0, 4 and 8° |
|---|---|---|---|
| Wing's root | 0.016 | 0.039 | 55 to 65%, 31 to 56%, 7 to 13% |
| Half way out | 0.012 | 0.025 | 59 to 66%, 33 to 56%, 6 to 10% |
| Tip | 0.008 | 0.019 | 55 to 64%, 32 to 51%, 5 to 10% |
| Tail's plate, ruddervator straight | 0.006 | 0.013 | 84 to 85%, 30 to 45%, 8 to 23% |
| The same, 7.5° down | 0.007 | 0.019 | 45 to 67%, 8 to 24%, 5 to 15% |

The rest of the drag is pressure drag, as it should be: on no section did the friction come to more than the whole. Nothing was fitted to make these agree.

- (t) **In flight** each strip's cl by its pressure is within 0.08 of what it flies with, in a glide and in a climbing turn. In a stall it is not: the flow comes off with a delay and the colors, by the angle of attack alone, do without it. The forces, the curtains and the share that is separated have it.
- **The wing's underside is open behind the spar.** What is painted there is the film, seen from below, with the flow that the section's model has on it: a free layer over the step that lies on again, turbulent. It is the least sure part of the picture.
- **Past 15 to 20°** the network's boundary layer is an extrapolation. There the picture is a plate's across the flow: an even pressure in front and behind, by the section's normal force, and no friction.
- **The view of the stall** shows the share of the chord that the flight model has separated: from some half of the chord on as it is, and under that only where the friction has gone too: it fades in as that falls from 0.0014 of the dynamic pressure, half of it at 0.001, all from 0.0007 down. The share alone is 0.2 in a good glide, on the wing and on the tail, since it says only by how much the lift falls short of the steepest line through its own curve.
- **The pod and the boom are an estimate:** a slender body of revolution of their cross-sections, sources on its axis for the flow along it, a cylinder with a dead lee side for the flow across it, and a laminar plate's friction scaled to the drag that the flight has for them. (t) The couple that this pressure makes is within 60% of that of the body's loads (17% in a glide), and some 1e-5 N m. Wing, mount and spinner change the flow there, and are left out.

(t) All the forces that the view draws add up to the telemetry's lift and drag to 1e-5 N, in a stall too. (t) The neutral point that it shows, by turning the nose by 1° either way in the trimmed glide of that speed and letting wing, film and wakes follow, is that of the derivatives above, to 1% of the mean chord: 16% behind the center of gravity at 2.6 m/s, 19% at 3.3 m/s.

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
