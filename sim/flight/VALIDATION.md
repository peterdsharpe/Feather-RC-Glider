# How far the flight can be trusted

The simulator flies its own model: strips with a memory, in `src/airplane/`. This page holds it against the design's (AeroBuildup with the design's
lifting line for the induced drag, `feather/analysis`), against closed forms, and against what cannot be otherwise. Neither has been held against a flight:
the airplane is not built. `cargo test -p flight` runs the checks marked (t); the tables are from `sim/tables/check.py`, whose head says how, for the design of
2026-12-31, at sea level (1.225 kg/m³), in ordinary air (n_crit 9).

## Against the design

### Straight glides

| Speed [m/s] | Sink: design | simulator | | Elevator [deg]: design | simulator |
|---|---|---|---|---|---|
| 2.10 | 0.229 | 0.214 | -6.2% | 3.7 | 2.4 |
| 2.28 | 0.181 | 0.179 | -0.9% | 4.8 | 3.3 |
| 2.48 | 0.184 | 0.182 | -1.0% | 5.2 | 4.0 |
| 2.69 | 0.192 | 0.193 | +0.3% | 5.6 | 4.6 |
| 2.92 | 0.210 | 0.211 | +0.4% | 5.8 | 5.1 |
| 3.17 | 0.240 | 0.242 | +1.2% | 6.1 | 5.6 |
| 3.45 | 0.286 | 0.289 | +1.3% | 6.3 | 5.8 |
| 3.74 | 0.359 | 0.360 | +0.4% | 6.3 | 5.9 |
| 4.07 | 0.464 | 0.462 | -0.4% | 6.3 | 5.9 |
| 4.42 | 0.608 | 0.600 | -1.4% | 6.4 | 5.9 |
| 4.80 | 0.830 | 0.783 | -5.7% | 6.3 | 5.9 |
| 5.21 | 1.125 | 1.026 | -8.8% | 6.5 | 5.9 |

Over the speeds that the airplane is flown at, 2.2 to 4.6 m/s, the sink agrees to 3%. Where it does not:

- **Slower than 2.2 m/s, up to 6% less sink.** The lift falls off there over a few tenths of a degree; the lifting line spreads the first separation along the span,
  where AeroBuildup has all sections at one angle of attack. The stall itself agrees: a lift coefficient of 1.04 at most against 1.03, at 2.05 and 2.06 m/s.
- **Faster than 4.7 m/s, 6 to 9% less sink.** The wing twists nose-down with speed, by 4.2° at the tip at 4.7 m/s against the design's 5.3°. The design takes the
  twisting moment of the section as built; here the aft section yields first (it bends up by 1.1° at the root, 0.4° at the tip), which relieves it. NeuralFoil's own confidence is under 0.75 there.
- **The elevator is 0.4 to 1.6° less down.** At 2.37 m/s the design's AeroBuildup gives the wing a moment coefficient of -0.021 about the center of
  gravity. AeroSandbox's own `LiftingLine` gives the same wing -0.042, and the strips here -0.040 (by what the tail balances). Three quarters of it is where the lift is: by the lifting line its middle is 26 mm further out than
  by AeroBuildup, which on this swept wing is 3.7 mm further aft; the rest is the sections' own moments at their own angles of attack. The tail carries the difference. The built airplane will
  probably need less down-trim than the design says.

### Turns, by elevator and rudder

| Bank [deg] | Speed [m/s] | Sink: design | simulator | | Elevator, rudder, sideslip [deg]: design | simulator |
|---|---|---|---|---|---|---|
| 5 | 2.45 | 0.186 | 0.183 | -1.5% | 5.5, 5.2, 2.3 | 3.9, 3.6, 3.3 |
| 10 | 2.56 | 0.201 | 0.194 | -3.9% | 6.3, 11.1, 4.5 | 3.9, 6.5, 6.1 |
| 15 | 2.63 | 0.218 | 0.206 | -5.2% | 3.0, 9.7, 8.5 | 2.3, 8.4, 9.0 |
| 20 | 2.85 | 0.233 | 0.229 | -1.8% | 0.1, 9.2, 8.7 | 0.3, 10.1, 9.7 |
| 25 | 2.99 | 0.262 | 0.257 | -1.7% | -3.6, 10.6, 10.7 | -2.7, 11.7, 10.2 |
| 30 | 3.16 | 0.296 | 0.316 | +7.0% | -6.8, 9.8, 12.5 | -6.6, 17.7, 7.3 |

Shallow turns find a cheaper trim, with less of both controls, because of that same difference in the wing's moment; so 4 to 5% less sink at 10 and 15°. Here 30° is close to the steepest bank that
the V-tail can hold: only near 3.2 m/s, against ruddervators at 24°. The design's trims go on to 40°.

### Climbs, the cell at 3.7 V

| Throttle | Speed [m/s] | Climb [m/s]: design | simulator | Shaft [rev/min] | | Thrust [N] | |
|---|---|---|---|---|---|---|---|
| 100% | 4.06 | 1.72 | 1.60 | 5961 | 5970 | 0.357 | 0.357 |
| 100% | 4.60 | 1.64 | 1.49 | 6000 | 6013 | 0.340 | 0.340 |
| 60% | 3.47 | 0.67 | 0.54 | 4486 | 4498 | 0.184 | 0.184 |
| 60% | 4.07 | 0.57 | 0.49 | 4547 | 4554 | 0.171 | 0.171 |

The motor and the propeller agree to 0.3%. The climb is 7 to 19% slower (0.08 to 0.15 m/s), and for one reason: the stream of the propeller, which the design leaves out, here blows over the
root of the wing, the pod and the tail, at nearly twice the airspeed. Without it the same flights climb at 1.75 m/s (full throttle, 4.05 m/s) and 0.60 (60%), 2 and 4% more than the design's, whose climb is on the wing as built, not twisted by the air.

### Small disturbances

| At 2.37 m/s | Phugoid [1/s] | Dutch roll [1/s] | Spiral [1/s] | A plunge falls to 1/e in | A roll in |
|---|---|---|---|---|---|
| design (`asb.get_modes`) | -0.25 ± 1.32i | -2.98 ± 3.35i | -0.53 | 29 ms | 9 ms |
| simulator | -0.34 ± 1.42i | -3.39 ± 2.88i | -0.60 | 58 ms | 38 ms |
| simulator, without the air's mass | -0.18 ± 1.27i | -3.44 ± 2.81i | -0.49 | 42 ms | 17 ms |
| simulator, without either | -0.23 ± 1.20i | -3.58 ± 2.95i | -0.48 | 29 ms | 17 ms |
| simulator, without memory | -0.38 ± 1.26i | -3.35 ± 2.92i | -0.59 | 38 ms | 12 ms |

- The slow motions are the design's: phugoid, Dutch roll and spiral within a sixth. (The lift curve kinks near this glide, so the design's own derivatives change by a third between 2.25 and 2.6 m/s.)
- **A roll dies out in 38 ms, not 9.** The air that goes along with the wing has 1.6 times the whole airplane's own moment of inertia in roll (17 to 38 ms), and its new lift comes over some chords of flight. The design's 9 ms
  also rests on a lift slope at a kink; an ordinary one gives the 17 ms that the simulator has without the air's mass.
- **A plunge dies out in 58 ms, not 29,** for the same two reasons: 39 g of air go with the 67 g of airplane when it moves up or down (rho pi c²/4 a metre of a wing with chords of 0.19 to 0.09 m, 4% less for its ends).

The derivatives about the center of gravity, away from the kink, are the design's to about a sixth, each from flows a degree to either side of the trim (the design's are local slopes, which wander more with
speed). The static margin -Cma/CLa is 9% of the chord at 2.6 m/s in both.

| | CLa | Cma | Cmq | CYb | Clb | Cnb | Clp | Cnp | Clr | Cnr |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.6 m/s, design | 4.69 | -0.42 | -7.16 | -0.39 | -0.18 | 0.08 | -0.43 | -0.05 | 0.11 | -0.09 |
| simulator | 5.54 | -0.50 | -6.42 | -0.41 | -0.21 | 0.08 | -0.50 | -0.04 | 0.16 | -0.09 |
| 3.3 m/s, design | 5.18 | -0.47 | -6.76 | -0.42 | -0.20 | 0.08 | -0.56 | -0.04 | 0.07 | -0.08 |
| simulator | 5.34 | -0.55 | -5.87 | -0.38 | -0.20 | 0.07 | -0.54 | -0.04 | 0.09 | -0.09 |
| 4.2 m/s, design | 6.16 | -0.68 | -6.52 | -0.43 | -0.23 | 0.07 | -0.76 | -0.06 | 0.01 | -0.08 |
| simulator | 5.50 | -0.59 | -5.99 | -0.36 | -0.20 | 0.06 | -0.57 | -0.05 | 0.03 | -0.09 |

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

- (t) Tumbling for 4 s without air, the airplane keeps its energy to 0.02% of what moves and its turning to 0.2% (its frame's damping takes some of the first; its flexing, which the inertia leaves
  out, moves the second to and fro).
- (t) Left is right in the mirror, to 1e-9, through 5 s of rudder and stall. (t) A steady wind changes nothing but the place, to 1e-6 m. (t) A copy flies on as the original.
- (t) The energy's account, drag, thrust and what the air gives, adds up at every step, and over 2 s through a gust's edge with power on to the height and speed that it had, to 1 cm of 85.
- (t) Thrown down in four attitudes on each of seven grounds, on a slope, against a hut, it comes to rest and never has more energy than it brought. It breaks a wing where the design's own margins say that the spar fails (0.69 N m at the root), or tears
  the wing off its pylon at a turn of 2.4 N m, as `feather/cad/wing_mount.py` has it.
- Steps of 1/960 s, by the midpoint rule: after 4 s of rudder, power and dive its place is within 2 mm of that with steps of 1/3840 s; with 1/480 s, within 6 mm.

## Far from a glide

Nothing here was measured; it is what the model does (`far_from_a_glide` in the tests prints it). The stick slowly back: a mush, then the nose falls by 30° and more, a metre is lost, and it flies again until the next, steeper each time if the stick stays back. Full rudder at the
stall: it yaws and swings, 45° of sideslip at most, in and out of the stall, and does not wind up into a spin: the dihedral rolls it level each time that the nose falls. On its back it
holds itself with the stick a little more than half forward, sinking 1 to 2 m/s, and slowly rolls out. Tail first it falls for half a second and swaps ends. A wing tip in tall grass turns it by some 50° within half a second and stops it.

## What is left out, or judged

- The time of a separation (3 half-chords) is from wind turbines at a hundred times the Reynolds number; a laminar bubble's own time is not known to me at all.
- The wing's own wake is straight behind it for the wing itself (for the tail it is where it went): in a circle of 2 m it curves, which would load the inner wing a little less.
- The propeller has no side force at an angle; its stream does not bend with the airplane. The wing's thick wake does not slow the flow at the tail.
- Judged, for want of data: the servos' speed (60 mm/s) and force (0.8 N), the frame's damping (3%), the blades' folding, all of the grounds' softness and grip, gusts of 0.1 m/s as the edge of very smooth air (n_crit 11), and the
  elastic after a break. The rest is the design's own, by `sim/tables/aero.py`.
