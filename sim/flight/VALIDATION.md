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
- **Faster than 4.7 m/s, 6 to 9% less sink.** The wing twists nose-down with speed, by 4.0° at the tip at 4.7 m/s against the design's 5.3°. The design takes the
  twisting moment of the section as built; here the aft section yields first (it bends up by 1.1° at the root, 0.4° at the tip), which relieves it. NeuralFoil's own confidence is under 0.75 there.
- **The elevator is 0.4 to 1.6° less down,** because AeroBuildup has the wing's lift further ahead. At 2.37 m/s it gives the wing a moment coefficient of -0.021 about the center of gravity;
  AeroSandbox's own `LiftingLine` gives -0.042, and the strips here -0.040 (by what the tail balances). The lift's middle is 87.8 mm behind the root's leading edge by AeroBuildup, 91.5 by `LiftingLine` and 91.1 here. Of that,
  3.1 mm (1.8% of the mean chord, 0.014 of moment: three quarters of the difference) is one fit in AeroBuildup, `neutral_point_deviation_due_to_unsweep`, which moves the lift of every strip ahead of its quarter chord. AeroSandbox's
  vortex lattice has it 0.6 mm ahead on this planform, flat and thin: so the fit is some 2.5 mm too much for this wing, and the simulator, which has the lift on the quarter chords, 0.6 mm too little. The rest is the sections' own moments at
  their own angles of attack. The tail carries the difference: by two methods against one, the built airplane will probably need less down-trim than the design says.

In very smooth air (n_crit 11), which the wing meets where the gusts' rms is near none, the sink agrees with the design's own smooth polar to 2%, from 2.2 to 4.5 m/s. Both sink more there than in ordinary air below 3 m/s: the laminar bubble lasts longer.
Between the two airs the model goes evenly, up to gusts of 0.1 m/s rms; the telemetry says where it is (`smooth`), and the page's polar goes with it.

| Very smooth air, speed [m/s] | Sink: design | simulator | | More than in ordinary air: design | simulator |
|---|---|---|---|---|---|
| 2.23 | 0.195 | 0.195 | -0.1% | +4.2% | +7.4% |
| 2.52 | 0.194 | 0.192 | -0.6% | +4.3% | +4.4% |
| 2.85 | 0.209 | 0.208 | -0.5% | +2.6% | +1.6% |
| 3.22 | 0.246 | 0.250 | +1.6% | -0.4% | +0.1% |
| 3.64 | 0.329 | 0.333 | +1.1% | -0.4% | +0.1% |
| 4.11 | 0.483 | 0.481 | -0.3% | +0.2% | +0.5% |

### Turns, by elevator and rudder

| Bank [deg] | Speed [m/s]: design | simulator | Sink: design | simulator | | Elevator, rudder, sideslip [deg]: design | simulator |
|---|---|---|---|---|---|---|---|
| 5 | 2.45 | 2.45 | 0.186 | 0.183 | -1.7% | 5.5, 5.2, 2.3 | 3.8, 3.6, 3.3 |
| 10 | 2.56 | 2.56 | 0.201 | 0.193 | -4.0% | 6.3, 11.1, 4.5 | 3.9, 6.6, 6.1 |
| 15 | 2.63 | 2.63 | 0.218 | 0.206 | -5.4% | 3.0, 9.7, 8.5 | 2.1, 8.3, 9.3 |
| 20 | 2.85 | 2.85 | 0.233 | 0.230 | -1.4% | 0.1, 9.2, 8.7 | 0.4, 10.1, 9.6 |
| 25 | 2.99 | 2.99 | 0.262 | 0.257 | -1.8% | -3.6, 10.6, 10.7 | -2.7, 11.7, 10.2 |
| 30 | 3.16 | 3.16 | 0.296 | 0.307 | +3.9% | -6.8, 9.8, 12.5 | -6.8, 16.3, 8.3 |
| 35 | 3.37 | 3.32 | 0.342 | 0.353 | +3.3% | -9.3, 5.2, 16.2 | -11.8, -12.6, 26.6 |
| 40 | 3.68 | 3.48 | 0.409 | 0.350 | -14.4% | -11.0, 6.3, 14.2 | -13.0, -0.2, 20.1 |

At the design's own speeds, or where none is found there (35° and 40°) at the nearest in steps of 0.05 m/s; all within the ruddervators' stops of 25°. Up to 25° the turns sink 1 to 5% less, with less of both controls in the shallow ones; at 30° 4% more.
A steep turn can be held in more than one way: by the rudder, or in a sideslip of 20° and more that rolls the airplane into its dihedral, and which of them exists changes over a few hundredths of a metre a second. At 35° there is
one with 19° of sideslip, 0.308 m/s of sink and hardly any rudder at 3.27 m/s, and at 40° one with 15° and 0.354 m/s at 3.43 m/s, close to the controls that the design has there but slower. So the V-tail holds
40° of bank, as the design says, though at 35 and 40° only at some speeds; steeper ones were not tried.

### Climbs, the cell at 3.7 V

| Throttle | Speed [m/s] | Climb [m/s]: design | simulator | without the stream | Shaft [rev/min] | | Thrust [N] | |
|---|---|---|---|---|---|---|---|---|
| 100% | 4.05 | 1.72 | 1.58 (-8%) | 1.74 (+1%) | 5961 | 5960 | 0.357 | 0.357 |
| 100% | 4.60 | 1.64 | 1.52 (-7%) | 1.69 (+3%) | 6000 | 6000 | 0.340 | 0.340 |
| 60% | 3.47 | 0.67 | 0.62 (-8%) | 0.68 (+2%) | 4486 | 4486 | 0.184 | 0.184 |
| 60% | 4.07 | 0.58 | 0.52 (-10%) | 0.60 (+4%) | 4546 | 4545 | 0.171 | 0.171 |

Settled: the climb is the mean of 20 s after two minutes of a pilot who holds the nose (after half a minute it still swung by half a metre a second at 60%, which an earlier version of this table had averaged). The motor and the propeller agree to 0.1%. The
climb is 7 to 10% slower than the design's (0.05 to 0.12 m/s), and for one reason: the stream of the propeller, which the design leaves out, blows here over the root of the wing, the pod and the tail. Without it the same
flights climb 1 to 4% faster than the design's, whose climb is on the wing as built, not twisted by the air.

### Small disturbances

| Speed [m/s] | | Phugoid [1/s] | Dutch roll [1/s] | Spiral [1/s] | A plunge falls to 1/e in | A roll in |
|---|---|---|---|---|---|---|
| 2.37 | design (`asb.get_modes`) | -0.25 ± 1.32i | -2.98 ± 3.35i | -0.53 | 29 ms | 9 ms |
| | simulator | -0.22 ± 1.36i | -3.34 ± 2.93i | -0.59 | 58 ms | 42 ms |
| | simulator, the wing's shape held | -0.27 ± 1.49i | -3.51 ± 2.77i | -0.46 | 67 ms | 42 ms |
| | simulator, without the air's mass | -0.17 ± 1.15i | -3.43 ± 2.95i | -0.49 | 42 ms | 17 ms |
| | simulator, without memory | -0.28 ± 1.28i | -3.39 ± 2.97i | -0.58 | 38 ms | 12 ms |
| | simulator, without either | -0.25 ± 1.16i | -3.58 ± 3.05i | -0.47 | 29 ms | 17 ms |
| 2.80 | design (`asb.get_modes`) | -0.35 ± 0.65i | -4.16 ± 4.21i | -0.22 | 28 ms | 13 ms |
| | simulator | -0.31 ± 1.11i | -4.82 ± 2.62i | -0.80 | 46 ms | 33 ms |
| | simulator, the wing's shape held | -0.37 ± 1.27i | -5.11 ± 2.40i | -0.57 | 58 ms | 33 ms |
| 3.50 | design (`asb.get_modes`) | -0.30 ± 0.94i | -4.19 ± 4.71i | -0.40 | 23 ms | 8 ms |
| | simulator | -0.16 ± 0.24i | -4.62 ± 2.74i | -1.17 | 38 ms | 12 ms |
| | simulator, the wing's shape held | -0.38 ± 0.77i | -4.98 ± 2.71i | -0.83 | 46 ms | 29 ms |

- **At 2.4 m/s the slow motions are the design's:** phugoid, Dutch roll and spiral within an eighth. Faster, the Dutch roll swings 40% slower than the design's and the spiral closes three times as fast; the design's own numbers wander with the kinks in its
  lift curve (its phugoid at 2.8 m/s, or a divergence at 2.9), but that is not shown to be all of it.
- **At 3.5 m/s the phugoid is nearly gone,** -0.2 ± 0.2i (its fit moves by 0.1 with the window) against the design's -0.30 ± 0.94i, which `asb.get_modes` has for a wing that keeps its shape. With the shape held it is -0.38 ± 0.77i here too. The next section says why.
- **A roll dies out in some 40 ms, not 9.** The air that goes along with the wing has 1.6 times the whole airplane's own moment of inertia in roll, and its new lift comes over some chords of flight. The design's 9 ms
  also rests on a lift slope at a kink; an ordinary one gives the 17 ms that the simulator has without the air's mass. (At 3.5 m/s a third is left after 12 ms, because the wing twists with the roll, but a sixth only after 50.)
- **A plunge dies out in 58 ms, not 29,** for the same two reasons: 39 g of air go with the 67 g of airplane when it moves up or down (rho pi c²/4 a metre of a wing with chords of 0.19 to 0.09 m, 4% less for its ends).

### Faster than 3.3 m/s it hardly holds its speed

| Elevator [deg] at [m/s] | 2.4 | 2.8 | 3.3 | 3.5 | 3.7 | 4.0 | 4.5 | 5.0 | 5.5 | Let go at 4.5, after a minute at |
|---|---|---|---|---|---|---|---|---|---|---|
| design | 5.01 | 5.88 | 6.25 | 6.28 | 6.28 | 6.27 | 6.38 | 6.41 | 6.70 | |
| simulator, as it is | 3.66 | 4.81 | 5.70 | 5.82 | 5.88 | 5.89 | 5.91 | 5.92 | 5.92 | 3.36 m/s |
| simulator, twist held | 3.30 | 4.62 | 5.70 | 5.94 | 6.10 | 6.25 | 6.49 | 6.69 | 6.83 | 4.15 m/s |
| simulator, aft section held | 3.58 | 4.79 | 5.70 | 5.84 | 5.92 | 5.98 | 6.07 | 6.19 | 6.31 | 3.60 m/s |
| simulator, both held | 3.22 | 4.60 | 5.70 | 5.96 | 6.14 | 6.33 | 6.64 | 6.92 | 7.14 | 4.22 m/s |

| Margin along the trims [% of the mean chord] from | 2.4 to 2.8 | 2.8 to 3.3 | 3.3 to 3.5 | 3.5 to 3.7 | 3.7 to 4.0 | 4.0 to 4.5 | 4.5 to 5.0 | 5.0 to 5.5 |
|---|---|---|---|---|---|---|---|---|
| simulator, as it is | 8.5 | 8.5 | 3.8 | 2.1 | 0.4 | 0.4 | 0.4 | -0.1 |
| simulator, twist held | 9.9 | 10.4 | 7.4 | 6.0 | 4.7 | 6.0 | 6.8 | 6.4 |
| simulator, aft section held | 8.9 | 8.8 | 4.4 | 3.0 | 1.6 | 2.4 | 3.9 | 5.3 |
| simulator, both held | 10.3 | 10.7 | 8.1 | 6.8 | 5.8 | 7.8 | 9.8 | 10.1 |

From 3.5 to 5.5 m/s one and the same elevator, to 0.1°, trims the airplane at every speed. The design's own polar says the same: 6.26° at 3.31 m/s and 6.35° at 4.42. So the stick let go at 4.5 m/s does not keep that speed: within ten seconds the airplane is
at 3.3 to 3.4 m/s and stays there, for a servo's step or its play (up to 0.3°) is worth more than a metre a second. It does not dive either: the margin is about none, not negative.

The cause is that the wing gives way to the air. With speed its tips twist down (1.7° at 3.3 m/s, 4.0° at 4.7), which takes lift from the swept wing's rear and pushes the nose up, where a stable airplane needs it pushed down; the aft section's bending up does the same, less. Held one at a time in
the shape of 3.3 m/s, the twist is worth 4 to 7 points of margin and the aft section 1 to 5; with both held the airplane is as stable at 5 m/s as at 2.5. `asb.get_modes`, and any static margin of a wing of one shape, leaves this out.

The design's authors have since found the same with AeroBuildup and the wing free to twist, by secants along the trims: 0.7 to 0.9% of margin from 3.3 to 3.7 m/s, and 3.7 to 4.9% with the shape held. Here it is 3.8 and 2.1% in the two halves of that range
and 0.4% above it, and 8.1 and 6.8% with the shape held: the same loss, from a start some 3 points higher.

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

### Rudder lifts the nose

In still air of 1.07 kg/m³, from the trimmed glide, the arrow key held with the help off (0.6 of the stick, 12° of rudder at the ruddervators). It is the airplane: the mix is exact in degrees and meets no stop.

| From [m/s] | 2.4 | 3.0 | 4.0 |
|---|---|---|---|
| The nose rises by [deg], within [s] | 3.7, 0.9 | 6.8, 1.2 | 13.3, 1.4 |
| Bank then, and the least speed of the first 2 s [m/s] | 7°, 2.0 | 9°, 2.1 | 12°, 2.2 |
| Without the bend of the ruddervators' lift curve, after 1 s (3.7, 6.4 as it is) | 1.1 | 3.0 | |
| Without the bend of the panels' lift by their own angles too (slip, yaw, own downwash) | 0.6 | 0.6 | |
| The tail's incidence at -2° in place of -5.9° | 0 | 0.1 | 2.1 |

The tail's plates meet the flow at -3 to -5° in the glide, with both ruddervators 3 to 6° down to make up for it. With rudder, the one that goes up then gains more lift downward than the one that goes down gains upward, so the tail is pushed down before the
airplane banks; it slows, stalls and drops the nose by some 15°. Each other cause alone (the boom, the wing in the slip, its wake at the tail, the body, the tail's drag, the turning masses, the servos) switched off by itself changes that first second by less than half a degree.

The lift curve is NeuralFoil's at a Reynolds number of 12,000, where nobody has measured this plate. Its other sizes, n_crit from 6 to 12, or a tripped flow give 1.8 to 4.2° at 2.4 m/s and 3.3 to 8.5° at 3.0; straight lift with a flap that fades past 8° (judged) gives 2.8 and 5.3°. With -2° of
incidence all of them leave between 0 and 0.4° at these speeds.

### A propeller at an angle to the air

It turns clockwise as seen from behind, in the CAD (`feather/cad/pod.py`) and here; so its torque rolls the airplane left, and with the nose up its right side pulls more and the nose goes left (the P-factor); slipping to the right its upper side does, and the nose goes down. By blade elements the mean moment over a turn is w/2 times
what the thrust gains by turning faster, w being the flow across the axis, whatever the blades are; so it is taken from the propeller's own data, and so is the force across the axis, a fin's, from its torque. The other effects of the angle (thrust and torque themselves) are of its square.

| At full power, for each radian between axis and flow | 2.4 m/s | 3.0 | 4.05 |
|---|---|---|---|
| Moment to the side [N mm] | 1.8 | 2.3 | 3.0 |
| Force across the axis, 0.26 m ahead of the center of gravity [mN] | 10.6 | 13.3 | 18.6 |
| The same by elements of the CAD's blades, with the momentum of each ring (`sim/tables/propeller.py`) | 1.0, 8.8 | 1.3, 10.8 | 1.7, 14.4 |
| Ribner's fin, of these blades' side (NACA Rep. 819), in the flow at the disc | 6.7 | 9.2 | 14.3 |

The blades of the CAD give only 0.55 of the thrust that the data have (those are of blades of another make, relatively wider), and so less of this too; the moment is within 5% of w/2 dT/dΩ for them as well. It is small: at the climb's 1.6° of angle of attack the P-factor is 0.08 N mm, where the
torque is 4.3 about the roll axis.

### The climb does not stay

At full power at 4.05 m/s, trimmed, with the sticks held (`sim/tables/hands_off.py`): a speed that is off by 2 cm/s is off by twice as much each 0.9 s, and within ten seconds the airplane has dived past the vertical and lies on its back, or, pushed the other way, has zoomed. It goes over **by its nose, not by a wing**: a bank of 1° is
1.27° after two seconds, so it doubles in some 6 s. The elevator's trim says the same: 10.6° down at 3.7 m/s, 10.0° at 4.05, 9.1° at 4.6; faster, it wants less down, where a stable airplane wants more.

It is the airplane, and three things add up. Each switched off by itself or together, trimmed anew at the same speed, the ruddervators held; the rates are the fastest in pitch [1/s], positive where it grows, and the bank is what 1° has become:

| At 4.05 m/s, full power | Rate in pitch: wing free | wing's and boom's shape held | Elevator [deg] | Bank after 2 s |
|---|---|---|---|---|
| as it is | **+0.76** | +0.58 | 10.0 | 1.27° |
| the thrust through the center of gravity, not 29 mm under it | +0.58 | +0.49 | 8.5 | 1.28° |
| without the propeller's stream | +0.57 | +0.32 | 8.0 | 1.45° |
| without both | +0.17 | **-0.56** | 6.1 | 1.48° |
| no thrust: the glide at this speed | +0.13 | **-0.41** | 5.9 | 0.12° |

- **The shaft is 29 mm under the center of gravity.** Its push lifts the nose by the same moment at every speed, and the elevator that makes up for it grows with the speed's square: slower, the nose rises; faster, it falls.
- **The stream does the same,** on the wing's root (without it there +0.59) and on the tail (+0.61); its swirl is 0.11 of it. On the pod it does nothing.
- **The wing's flex has taken the margin** that would have borne some of it: of itself, the glide at 4 m/s only just does not hold its speed.
- Nothing else counts, in pitch: without the propeller's torque +0.75, without the turning masses +0.76, the ruddervators' lift curve made straight +0.72, a tail at -2° of incidence +0.71.
- **Sideways** a glide closes a bank of 1° to 0.12° in two seconds and the climb opens it. That is the path: on a steep one a turn of the nose turns into bank. It is not the torque (1.15° without), the swirl (1.30°), nor the turning masses (1.26°).

A slower climb is worse, less power hardly better: at full power +0.86 at 3.4 m/s and +1.0 at 2.6; at 60% +0.65 at 4.05, +0.78 at 3.4, +0.89 at 3.0. At 30%, just level flight, it stays up to 3.0 m/s and not at 3.4 (+0.38).
With the stick of the best glide, full power is another matter: that is 6.4° less down than the climb needs, so the nose goes to 60 to 80°, the airplane stands on its tail within three seconds and falls off it.

### The motor canted

The design's `motor_down` and `motor_right` [deg] tilt the shaft about the propeller, the stream with it. The delivered design, with its center of gravity ahead by so many hundredths of the chord (1.7 mm each), its tail at another incidence (it has -5.9°), more dihedral of the wing (10.9°). "Stays": of five flights of a minute with the
sticks held, from the trim, 0.3 m/s faster and slower, and 5° of bank either way; then the rate in pitch. "Motor on": the highest pitch and bank in the 10 s after full power is set in the best glide, the sticks held.

| Down | Also | Full power: 3.4 m/s | 4.05 | 4.6 | 60%: 3.4 m/s | 4.05 | 4.6 | Motor on, full | 60% |
|---|---|---|---|---|---|---|---|---|---|
| 0° | | 0, +0.85 | 0, +0.73 | 0, +0.65 | 0, +0.76 | 0, +0.61 | 0, +0.50 | 83°, 137° | 56°, 59° |
| 3° | | 0 | 0, +0.51 | 0, +0.49 | 0, +0.52 | 0, +0.48 | 0, +0.42 | 74°, 98° | 52°, 44° |
| 6.4° | | 0 | 0, +0.31 | 0, +0.32 | 0, +0.24 | 0, +0.31 | 1, +0.27 | 63°, 71° | 45°, 41° |
| 9° | | 0 | 0, +0.23 | 0, +0.28 | 0, +0.23 | 0, +0.31 | 0, +0.25 | 60°, 63° | 42°, 38° |
| 12° | | 0 | 0, +0.32 | 0, +0.27 | 0, +0.31 | 0, +0.42 | 0, +0.27 | 61°, 58° | 43°, 35° |
| 6.4° | tail -2° | 0 | 0, +0.28 | 0, +0.27 | 0, +0.27 | 0, +0.30 | 0, +0.22 | 63°, 70° | 44°, 38° |
| 6.4° | 3 points | 0 | 0, +0.25 | 0, +0.28 | 3, +0.07 | 0, +0.21 | 0, +0.20 | 70°, 87° | 48°, 45° |
| 9° | 3 points, tail -2° | 0 | 0, +0.07 | 0, +0.18 | 3, +0.04 | 3, +0.10 | 3, +0.08 | 68°, 75° | 45°, 39° |
| 9° | 6 points | 0 | 0, +0.17 | 0, +0.14 | **5**, -0.16 | **5**, -0.03 | **5**, +0.04 | 72°, 89° | 47°, 48° |
| 9° | 8 points, tail -2°, dihedral +4° | 3, -0.16 | 3, +0.04 | 5, +0.05 | **5**, -0.40 | **5**, -0.42 | **5**, -0.44 | 77°, 105° | 51°, 47° |
| 9° | 10 points, tail -2°, dihedral +4° | **5**, -0.41 | **5**, -0.06 | **5**, -0.01 | **5**, -0.40 | **5**, -0.41 | **5** | 79°, 116° | 52°, 51° |
| 0° | the same | 0, +0.62 | 0, +0.53 | 0, +0.42 | 0, +0.42 | 2, +0.24 | 4, +0.11 | 83°, 151° | 56°, 71° |

- **Down alone does not do it, and past 9° no more of it helps:** the stream goes with the shaft, up under the wing's root and over the tail. It halves the growth at 6.4° and takes 2.5° off the elevator's 6.4° between the glide and the climb; no angle takes the rest, which is the faster flight's own.
- **At full power it then goes over by a wing:** the bank doubles in 2 to 3 s at 4.05 m/s, in just over 1 s at 3.4; 4° more dihedral stop it at 4.05.
- **Wind asks for more than calm air.** At 60% and 3.48 m/s, 9° with 6 points stays in 4 of 8 flights in 2 m/s of wind and in none in 4 m/s; with 10 points, the tail at -2° and 4° more dihedral it stays in all 16, and at full power in 5 of 8 and none. (That one's turn of 25° at 3.0 m/s finds no trim.)
- **Full power set in the glide with the sticks held pitches it past 59° whatever was tried,** at 60% to 40 to 55°; more margin makes it worse, as the elevator then differs by more. Only a mix of the elevator to the throttle, or less power, would cure that.

The rudder that holds the straight climb [deg, right positive], the airplane as delivered; its bank is 1° or less without side tilt, and 0.9° more to the left for each degree of tilt to the right:

| Down, right | Full power: 3.0 m/s | 3.5 | 4.05 | Half: 3.0 | 3.5 | 4.05 |
|---|---|---|---|---|---|---|
| 0°, 0° | | -0.9 | -0.6 | -0.9 | -0.5 | -0.3 |
| 6.4°, 2° to the left | | +0.1 | -0.1 | -0.4 | -0.4 | -0.4 |
| 6.4°, 0° | -1.0 | -1.1 | -1.1 | -1.3 | -1.1 | -0.9 |
| 6.4°, 1° | -1.8 | -1.8 | -1.7 | -1.9 | -1.5 | -1.2 |
| 6.4°, 2° | -2.9 | -2.6 | -2.4 | -2.5 | -2.0 | -1.6 |
| 6.4°, 3° | -4.1 | -3.6 | -3.2 | -3.2 | -2.6 | -2.0 |
| 6.4°, 4° | -5.2 | -4.7 | -4.1 | -4.0 | -3.1 | -2.4 |
| 9°, 0° | -1.3 | -1.3 | -1.3 | -1.5 | -1.2 | -1.0 |
| 9°, 2° | | -2.4 | -2.1 | -2.2 | -1.8 | -1.4 |

- **It needs no tilt to the right; it would rather have 1 to 2° to the left.** What asks for right rudder is the torque, 0.5 to 0.8°, and what turns with the stream asks for left, 1.5 to 1.8°. The P-factor is worth 0.1°, and with the shaft down its sign is the other: the air then meets the disc from above.
- The swirl is two large parts that nearly cancel: that on the wing's root needs 2 to 4° of left rudder, that on the tail about as much to the right without the cant, 0.7° with 6.4° of it, as the stream then passes the tail otherwise. The wing's root takes the swirl out of the stream before the tail is there, as it should: the roll that it
  gets (7.7 N mm) is more than the torque (4.7), which no wing could do much better. So this sum is the least sure number here: without any swirl it would be +0.4 to +0.8°. The sign of the side tilt should come from the first flights.
- In the glide the blades are folded and none of this is there.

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
- The propeller has no side force at an angle; its stream does not bend with the airplane. The wing's thick wake does not slow the flow at the tail.
- Judged, for want of data: the servos' speed (60 mm/s) and force (0.8 N), the frame's damping (3%), the blades' folding, all of the grounds' softness and grip, gusts of 0.1 m/s as the edge of very smooth air (n_crit 11), and the
  elastic after a break. The rest is the design's own, by `sim/tables/aero.py`.
