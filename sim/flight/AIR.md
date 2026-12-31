# The air

What a 67 g glider that sinks 0.18 m/s flies in: `flight/src/air/`. At a place and a time the air's velocity is the sum of three things, each worked
out from the weather that the pilot chose, plus density, temperature, pressure and viscosity by height.

| Part | Model | File |
|---|---|---|
| Heat, stability, mixed layer | The sun on a level meadow through the clouds; a quarter of it warms the air. That heat mixes a layer whose depth follows from the night's stratification, and gives w\* (Deardorff 1970) and the Obukhov length | `day.rs` |
| Mean wind | Reynolds-averaged flow over the real valley, solved offline (`world/wind.py`): 60 m, mixing length, wall drag by meadow, forest and rock, separation behind the cliffs. Eight winds and four circulations that the sun on the slopes drives; the weather's wind is a sum of them. Below 15 m the law of the wall with Monin and Obukhov's stability, down into the grass | `terrain.rs` |
| Lees | From each tree and roof of the ground's `obstacle`, carried downwind: three quarters of the wind lost, back within about ten heights, with the gusts of its shear layer | `terrain.rs` |
| Gusts | Five copies of one box of random eddies without divergence, each four times as large as the last, from 0.4 m to 1.6 km. Their strengths by height, direction and stability make up the spectra of Kaimal et al. (1972) for the wind's part, and what Lenschow et al. (1980) and Kaimal et al. (1976) measured in mixed layers for the sun's. They go with the wind, and change as they go | `turbulence.rs` |
| Thermals | Allen's (2006) size, strength and number, from Lenschow and Stephens (1980). Up to three plumes at the ground merge to one. They start on the hottest of six spots tried on each thermal's own ground (slope to the sun, mountains' shadows, road, roofs, rock), rise as their updraft carries them, are fed for half to 1.3 turnovers of the layer (some 5 to 15 minutes), and leave from the ground up. They drift at 0.6 of the wind and lean. Each is a stream function: inflow along the ground, a ring of sink, slow sink over the rest of its ground; mass is conserved exactly | `thermals.rs` |

`atmosphere.rs` puts them together. What is slow is worked out at the corners of cells of 2 m and 0.1 s and read between them; only eddies under 6 m
are sampled at every call.

## Checks

`cargo test -p flight air -- --nocapture` prints them; `python sim/world/wind_check.py` draws them.

![Spectra of gusts](air-gusts.webp)

Over a flat meadow, a wind of 4 m/s under clouds. The spectra follow Kaimal's to wavelengths of about 1 m; below that they fall off, so that 5 m up in a
steady wind a fifth of the gusts' energy is missing (at 20 m a tenth). The teeth are the box's few waves of each size.

On a sunny day without wind the air at 5, 20, 80 and 200 m rises and sinks with an rms of 0.18, 0.28, 0.43 and 0.55 w\*, where Lenschow et al. (1980) have 0.21,
0.33, 0.50 and 0.63, and moves sideways with 0.58 w\* (0.6): at noon that is 1 m/s, much for a glider that flies 2.4.

![The day](air-day.webp)

A clear 15 July. The gray fields are the ranges we take for alpine valley floors at midday (Riviera valley, MAP 1999: Rotach et al. 2004, Weigel and Rotach
2004), quoted from memory. The wind is 2 m/s at 10 m in all three.

![Thermals](air-thermals.webp)

The mean of the thermals that reach 400 m, over the distance from their cores, against the model of the design's own analysis
(`feather/analysis/performance.py`). The number of plumes and their area are Allen's too: of whole fields at many times, 1.4, 4.7 and 7.0% of the area rises at
10, 50 and 150 m (Allen: 1.4, 4.0, 7.9%), and the mean over the field is 0.

![Soaring](air-soaring.webp)

SOARING

## Judged, not measured

The share of the light that heats the air (0.27, or 1.2 to 1.7 times that on forest, rock, road and roofs); how thermals share the wind (0.6) and lean; the strength
of each (0.6 to 1.4 of the mean); their roots; the ring's share of the sink (a fifth); a swirl of up to 0.3 w\* near the ground; the dawn's stratification
(8 K/km to 300 m, 4 above).

## Left out

- The solved wind is neutral: at dawn, cold air in the valley would hold a wind from above off the meadow. The circulations are of a clear July day at 8.5,
  12.5, 16.5 h and at night, scaled by the root of the heat; what is between is between them.
- The gusts of a rotor behind the cliffs are as strong as its shear asks, but do not know its shape.
- Thermals do not know the slope wind they rise from, nor each other.
- No waves in the dawn's layers, no rain, no gust front.
