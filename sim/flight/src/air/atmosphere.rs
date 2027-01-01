//! The whole air: the mean wind over the terrain, the thermals, the gusts, and the state of the air by height.
//!
//! The airplane asks some 60 times a step. What changes slowly over metres and tenths of a second (the wind, the thermals, eddies of more than
//! 6 m, the strength of the smaller ones) is worked out at the corners of cells of 2 m, lower near the ground, and 0.1 s, and read between
//! them; only the small eddies are sampled at each call. An eddy of 13 m loses 6% of its size by that, one of 25 m 1.5%.

use std::cell::RefCell;

use glam::{DVec3, dvec3};

use super::day::{Day, MEADOW};
use super::terrain::{NEAR_STEP, Terrain};
use super::thermals::{Thermal, Thermals};
use super::turbulence::{BANDS, FINE, Turbulence, hash, wavelength};
use super::{Air, AirSample, Weather};
use crate::Ground;

/// Time between a cell's two moments [s].
const MOMENT: f64 = 0.1;
/// At a corner: the slow air's velocity, then the rms of the small eddies along and across the wind and up, for each of the `FINE` copies.
const VALUES: usize = 3 + 3 * FINE;
type Corner = [f32; VALUES];

struct Cell {
    key: [i32; 4],
    corners: [Corner; 16],
}

const CELLS: usize = 256;
const CORNERS: usize = 2048;

struct Cache {
    cells: Vec<Cell>,
    corners: Vec<([i32; 4], Corner)>,
}

pub struct Atmosphere {
    pub day: Day,
    terrain: Terrain,
    thermals: Thermals,
    turbulence: Turbulence,
    weather: Weather,
    seed: u64,
    /// The meadow's height over the sea [m].
    elevation: f64,
    cache: RefCell<Cache>,
}

const NOWHERE: [i32; 4] = [i32::MIN; 4];

/// The height above the ground of the `k`th layer of corners [m], and the other way: 13 cm apart at the ground, 2 m from 7.5 m up.
fn layer_height(k: f64) -> f64 {
    let turn = 4.0 * 16f64.ln();
    if k < turn { 0.5 * ((k / 4.0).exp() - 1.0) } else { 7.5 + 2.0 * (k - turn) }
}
#[inline]
fn layer(height: f64) -> f64 {
    if height < 7.5 { 4.0 * (1.0 + 2.0 * height).ln() } else { 4.0 * std::f64::consts::LN_2 * 4.0 + 0.5 * (height - 7.5) }
}

/// The mean over the height up to `h` of the air's inflow to a thermal, over that well above: the grass and the ground hold the lowest 10 m back.
fn held_back(h: f64) -> f64 {
    let whole = (1.0 + 10.0 / MEADOW).ln();
    let sum = |h: f64| ((h + MEADOW) * (h / MEADOW).ln_1p() - h) / whole;
    if h < 10.0 { sum(h) / h } else { (sum(10.0) + h - 10.0) / h }
}

impl Atmosphere {
    /// `files` gives the bytes of an asset by name: `world.json` (the meadow's height over the sea) and `air-wind.bin` (without it the wind has the
    /// same direction everywhere). The ground is read once, here.
    pub fn new(files: &dyn Fn(&str) -> Option<Vec<u8>>, ground: &dyn Ground, weather: &Weather, seed: u64) -> Self {
        let elevation = files("world.json")
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|world| world["origin"][2].as_f64())
            .unwrap_or(1349.0);
        let day = Day::new(weather, elevation);
        let terrain = Terrain::new(ground, files("air-wind.bin"));
        let cache = Cache {
            cells: (0..CELLS).map(|_| Cell { key: NOWHERE, corners: [[0.0; VALUES]; 16] }).collect(),
            corners: vec![(NOWHERE, [0.0; VALUES]); CORNERS],
        };
        let mut air = Self {
            thermals: Thermals::new(seed, 0.0, &day, &terrain),
            day,
            terrain,
            turbulence: Turbulence::new(hash(seed)),
            weather: weather.clone(),
            seed,
            elevation,
            cache: RefCell::new(cache),
        };
        air.set_weather(weather);
        air
    }

    /// Another weather or hour from now on.
    pub fn set_weather(&mut self, weather: &Weather) {
        let seed = hash(self.seed ^ weather.seed.to_bits());
        self.weather = weather.clone();
        self.day = Day::new(weather, self.elevation);
        self.terrain.change(weather, &self.day);
        self.thermals = Thermals::new(seed, weather.thermals, &self.day, &self.terrain);
        self.turbulence.begin(seed);
        for band in 0..BANDS {
            // Eddies move with the air at about half of their size over the ground
            let height = (0.5 * wavelength(band)).max(2.0);
            let wind = self.terrain.mean_wind(0.0, 0.0, height, &self.day);
            self.turbulence.carried[band] = dvec3(wind.x, wind.y, 0.0);
            let rms = self.strengths(0.0, 0.0, height, 0.0)[band];
            self.turbulence.churn[band] = weather.turbulence * ((rms[0] * rms[0] + rms[1] * rms[1] + rms[2] * rms[2]) / 3.0).sqrt();
        }
        let mut cache = self.cache.borrow_mut();
        cache.cells.iter_mut().for_each(|c| c.key = NOWHERE);
        cache.corners.iter_mut().for_each(|c| c.0 = NOWHERE);
    }

    pub fn weather(&self) -> &Weather {
        &self.weather
    }

    fn strengths(&self, x: f64, y: f64, height: f64, rising: f64) -> [[f64; 3]; BANDS] {
        self.turbulence.strengths(height, self.terrain.friction.at(x, y), self.terrain.wake(x, y, height, &self.day), self.thermals.w_star * self.terrain.stirred.at(x, y), rising, &self.day)
    }

    /// The mean wind and what the thermals add, `h` over the ground.
    fn steady(&self, x: f64, y: f64, h: f64, t: f64) -> (DVec3, DVec3) {
        self.thermals.list(t, &self.terrain);
        (self.terrain.mean_wind(x, y, h, &self.day), self.thermals.velocity(x, y, h, t, held_back))
    }

    /// The air without the eddies smaller than those of copy `from`, and the strengths of all.
    fn slow(&self, x: f64, y: f64, h: f64, t: f64, from: usize) -> (DVec3, [[f64; 3]; BANDS]) {
        let (wind, lift) = self.steady(x, y, h, t);
        let mut rms = self.strengths(x, y, h, (lift.z / self.thermals.w_star.max(0.1)).clamp(0.0, 1.5));
        rms.iter_mut().flatten().for_each(|v| *v *= self.weather.turbulence);
        let p = dvec3(x, y, self.terrain.height(x, y) + h);
        let mut v = wind + lift;
        for (band, rms) in rms.iter().enumerate().skip(from) {
            v += self.along_wind(self.turbulence.band(band, p, t), *rms);
        }
        (v, rms)
    }

    /// An eddy's velocity with the strengths along the wind, across it, and up.
    #[inline]
    fn along_wind(&self, v: DVec3, rms: [f64; 3]) -> DVec3 {
        let d = self.terrain.toward;
        let (along, across) = ((v.x * d.x + v.y * d.y) * rms[0], (v.y * d.x - v.x * d.y) * rms[1]);
        dvec3(along * d.x - across * d.y, along * d.y + across * d.x, v.z * rms[2])
    }

    fn corner(&self, cache: &mut [([i32; 4], Corner)], key: [i32; 4]) -> Corner {
        let slot = &mut cache[slot(key, CORNERS)];
        if slot.0 != key {
            let (v, rms) = self.slow(key[0] as f64 * NEAR_STEP, key[1] as f64 * NEAR_STEP, layer_height(key[2] as f64), key[3] as f64 * MOMENT, FINE);
            let mut corner = [0.0; VALUES];
            for (to, from) in corner.iter_mut().zip(v.to_array().iter().chain(rms[..FINE].iter().flatten())) {
                *to = *from as f32;
            }
            *slot = (key, corner);
        }
        slot.1
    }

    /// What the flight feels at a place, `h` over the ground there.
    #[inline]
    fn velocity(&self, p: DVec3, h: f64, t: f64) -> DVec3 {
        let q = [p.x / NEAR_STEP, p.y / NEAR_STEP, layer(h), t / MOMENT];
        let low = q.map(f64::floor);
        let key = low.map(|v| v as i32);
        let f: [f32; 4] = std::array::from_fn(|i| (q[i] - low[i]) as f32);
        let cache = &mut *self.cache.borrow_mut();
        let cell = &mut cache.cells[slot(key, CELLS)];
        if cell.key != key {
            cell.key = key;
            for (n, corner) in cell.corners.iter_mut().enumerate() {
                *corner = self.corner(&mut cache.corners, std::array::from_fn(|i| key[i] + (n >> i & 1) as i32));
            }
        }
        let mut value = [0f32; VALUES];
        let of = |n: usize, i: usize| if n >> i & 1 == 1 { f[i] } else { 1.0 - f[i] };
        for (n, corner) in cell.corners.iter().enumerate() {
            let weight = of(n, 0) * of(n, 1) * of(n, 2) * of(n, 3);
            for (v, c) in value.iter_mut().zip(corner) {
                *v += weight * c;
            }
        }
        let mut v = dvec3(value[0] as f64, value[1] as f64, value[2] as f64);
        for band in 0..FINE {
            let rms: [f64; 3] = std::array::from_fn(|c| value[3 + 3 * band + c] as f64);
            if rms[0] + rms[2] > 1e-4 {
                v += self.along_wind(self.turbulence.band(band, p, t), rms);
            }
        }
        v
    }

    /// The mean wind at a place, without gusts and thermals [m/s].
    pub fn mean_wind(&self, p: DVec3) -> DVec3 {
        self.terrain.mean_wind(p.x, p.y, (p.z - self.terrain.height(p.x, p.y)).max(0.0), &self.day)
    }

    /// What the air does at a place without the gusts: how fast it rises [m/s].
    pub fn updraft_at(&self, p: DVec3, t: f64) -> f64 {
        let (wind, lift) = self.steady(p.x, p.y, (p.z - self.terrain.height(p.x, p.y)).max(0.0), t);
        wind.z + lift.z
    }

    /// Rms of the gusts at a place, the mean of the three directions [m/s].
    pub fn gust_rms(&self, p: DVec3) -> f64 {
        let rms = self.strengths(p.x, p.y, (p.z - self.terrain.height(p.x, p.y)).max(0.0), 0.3);
        self.weather.turbulence * (rms.iter().flatten().map(|v| v * v).sum::<f64>() / 3.0).sqrt()
    }

    /// The thermals of the valley now; the picture hangs its cumulus over them.
    pub fn thermals(&self, t: f64) -> Vec<Thermal> {
        self.thermals.list(t, &self.terrain);
        self.thermals.now(t)
    }

    /// The wind 1 m over the ground at `n` x `n` points `step` apart, row by row from the south-west `corner` [m/s, x and y]: gusts of 6 m and more. The
    /// mean wind and the largest eddies are worked out at every fourth point.
    pub fn wind_map(&self, corner: [f64; 2], step: f64, n: usize, t: f64) -> Vec<[f32; 2]> {
        const HEIGHT: f64 = 1.0;
        const APART: usize = 4;
        let m = n.div_ceil(APART) + 1;
        let place = |i: usize, j: usize, step: f64| (corner[0] + i as f64 * step, corner[1] + j as f64 * step);
        let nodes: Vec<[f64; 6]> = (0..m * m)
            .map(|k| {
                let (x, y) = place(k % m, k / m, step * APART as f64);
                let (v, rms) = self.slow(x, y, HEIGHT, t, 3);
                [v.x, v.y, rms[1][0], rms[1][1], rms[2][0], rms[2][1]]
            })
            .collect();
        (0..n * n)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                let (f, g) = ((i % APART) as f64 / APART as f64, (j % APART) as f64 / APART as f64);
                let at = j / APART * m + i / APART;
                let node: [f64; 6] = std::array::from_fn(|c| {
                    let (a, b) = (nodes[at][c] + f * (nodes[at + 1][c] - nodes[at][c]), nodes[at + m][c] + f * (nodes[at + m + 1][c] - nodes[at + m][c]));
                    a + g * (b - a)
                });
                let (x, y) = place(i, j, step);
                let p = dvec3(x, y, HEIGHT);
                let v = self.along_wind(self.turbulence.band(1, p, t), [node[2], node[3], 0.0]) + self.along_wind(self.turbulence.band(2, p, t), [node[4], node[5], 0.0]);
                [(node[0] + v.x) as f32, (node[1] + v.y) as f32]
            })
            .collect()
    }
}

/// Where a cell or corner is kept.
#[inline]
fn slot(key: [i32; 4], slots: usize) -> usize {
    let mix = (key[0] as u32).wrapping_mul(0x9e37_79b1) ^ (key[1] as u32).wrapping_mul(0x85eb_ca77) ^ (key[2] as u32).wrapping_mul(0xc2b2_ae3d) ^ (key[3] as u32).wrapping_mul(0x27d4_eb2f);
    ((mix ^ mix >> 15) as usize) & (slots - 1)
}

impl Air for Atmosphere {
    /// Straight from the models, as cells pay only where many ask for the same place; without the eddies of less than 6 m.
    fn drift(&self, p: DVec3, t: f64) -> DVec3 {
        self.slow(p.x, p.y, (p.z - self.terrain.height(p.x, p.y)).max(0.0), t, FINE).0
    }

    fn at(&self, p: DVec3, t: f64) -> AirSample {
        let h = (p.z - self.terrain.height(p.x, p.y)).max(0.0);
        let [temperature, pressure, density, viscosity] = self.day.state(p.z);
        AirSample { velocity: self.velocity(p, h, t), density, viscosity, temperature, pressure }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FlatGround;

    fn over_flat(weather: Weather) -> Atmosphere {
        Atmosphere::new(&|_| None, &FlatGround, &weather, 5)
    }

    fn breezy() -> Atmosphere {
        over_flat(Weather { hour: 5.0, cloud_cover: 1.0, cloud_base: 2500.0, wind_speed: 5.0, wind_from: 270.0, thermals: 0.0, ..Weather::default() })
    }

    /// Of a wind of 5 m/s under clouds: the rms and the spectrum along the wind and of what rises at 5 and 20 m, against Kaimal et al. (1972).
    #[test]
    fn gusts_have_the_measured_spectra() {
        let air = breezy();
        println!("u* {:.3}, 1/L {:+.4}", air.day.u_star, air.day.inverse_obukhov);
        for z in [5.0, 20.0] {
            // A line of points along the wind at one moment, in pieces of 1,024 points half a metre apart: means over pieces of the structure
            // function, 2 x the energy of what is smaller, are easier to compare than a spectrum
            let u_star = air.terrain.friction.at(0.0, 0.0);
            let kaimal = |c: usize, f: f64| if c == 0 { 102.0 * f / (1.0 + 33.0 * f).powf(5.0 / 3.0) } else { 2.1 * f / (1.0 + 5.3 * f.powf(5.0 / 3.0)) };
            for (c, name) in [(0, "along"), (2, "up")] {
                for lag in [2.0, 8.0, 32.0] {
                    let (mut sum, mut n) = (0.0, 0.0);
                    for i in 0..6000 {
                        let p = dvec3((i % 77) as f64 * 11.3 - 430.0, (i / 77) as f64 * 11.7 - 440.0, z);
                        let t = 60.0 * (i % 13) as f64;
                        let d = (air.at(p + DVec3::X * lag, t).velocity - air.at(p, t).velocity)[c];
                        (sum, n) = (sum + d * d, n + 1.0);
                    }
                    // The same from the spectrum: the integral of 2 (1 - cos k lag) S(k), over ln k
                    let asked: f64 = (0..900)
                        .map(|i| {
                            let k = 1e-3 * (i as f64 * 0.0125).exp();
                            2.0 * (1.0 - (k * lag).cos()) * kaimal(c, k * z / std::f64::consts::TAU) * 0.0125
                        })
                        .sum::<f64>()
                        * u_star
                        * u_star;
                    println!("{z:3} m, {name:5}, over {lag:3} m: {:.4} of {asked:.4} m2/s2, {:.2}", sum / n, sum / n / asked);
                    assert!((0.5..1.6).contains(&(sum / n / asked)));
                }
            }
        }
    }

    /// On a sunny day without wind the air rises and sinks as much as measured: Lenschow et al. (1980), var w = 1.8 (z/zi)^(2/3) (1 - 0.8 z/zi)^2 w*^2; and
    /// moves sideways with 0.6 w* or less (Kaimal et al. 1976).
    #[test]
    fn a_sunny_day_is_as_rough_as_measured() {
        let air = over_flat(Weather { hour: 12.5, wind_speed: 0.0, cloud_cover: 0.1, cloud_base: 2500.0, ..Weather::default() });
        let (w_star, depth) = (air.day.w_star, air.day.mixed_depth);
        for z in [5.0, 20.0, 80.0, 200.0] {
            let (mut up, mut flat, n) = (0.0, 0.0, 6000);
            for i in 0..n {
                let v = air.at(dvec3((i % 97) as f64 * 27.0 - 1300.0, (i / 97 % 53) as f64 * 49.0 - 1290.0, z), 700.0 + 400.0 * (i % 7) as f64).velocity;
                (up, flat) = (up + v.z * v.z, flat + 0.5 * (v.x * v.x + v.y * v.y));
            }
            let (up, flat) = ((up / n as f64).sqrt() / w_star, (flat / n as f64).sqrt() / w_star);
            let asked = 1.8f64.sqrt() * (z / depth).cbrt() * (1.0 - 0.8 * z / depth);
            println!("{z:4} m: rms up {up:.2} w* of {asked:.2}, sideways {flat:.2} w*");
            assert!((0.6..1.4).contains(&(up / asked)) && (0.2..0.75).contains(&flat));
        }
    }

    /// What is read from the cells is what it stands for.
    #[test]
    fn cells_lose_little() {
        let air = over_flat(Weather { hour: 12.0, wind_speed: 2.0, ..Weather::default() });
        let (mut wrong, mut whole) = (0.0, 0.0);
        for i in 0..3000 {
            let p = dvec3((i % 60) as f64 * 7.37, (i / 60) as f64 * 5.91, 0.3 + (i % 37) as f64);
            let t = 0.013 * i as f64;
            let (mut v, rms) = air.slow(p.x, p.y, p.z, t, 0);
            let _ = rms;
            let read = air.at(p, t).velocity;
            wrong += (read - v).length_squared();
            v -= air.mean_wind(p);
            whole += v.length_squared();
        }
        println!("rms error {:.1}% of what is not mean wind", 100.0 * (wrong / whole).sqrt());
        assert!((wrong / whole).sqrt() < 0.06);
    }

    /// No step anywhere: not from cell to cell, nor when thermals are born, listed anew, or die.
    #[test]
    fn nothing_jumps() {
        for (hour, height) in [(8.0, 3.0), (12.5, 40.0), (12.5, 200.0)] {
            let air = over_flat(Weather { hour, wind_speed: 2.0, ..Weather::default() });
            let place = |t: f64| dvec3(2.5 * t - 200.0, 60.0 * (0.05 * t).sin(), height);
            let mut last = air.at(place(0.0), 500.0).velocity;
            let mut most = 0.0f64;
            for i in 1..160_000 {
                let t = i as f64 / 960.0;
                let v = air.at(place(t), 500.0 + t).velocity;
                most = most.max((v - last).length());
                last = v;
            }
            println!("{hour} h, {height} m: at most {:.0} m/s2 between two steps", most * 960.0);
            assert!(most < 0.025, "{most}");
        }
    }

    #[test]
    fn it_is_quick() {
        use std::time::Instant;
        let begin = Instant::now();
        let mut air = over_flat(Weather::default());
        let made = begin.elapsed().as_secs_f64();
        let begin = Instant::now();
        air.set_weather(&Weather { hour: 13.0, ..Weather::default() });
        let changed = begin.elapsed().as_secs_f64();
        // An airplane of 60 points over 1.5 m that flies at 3 m/s, 960 steps a second
        let begin = Instant::now();
        let mut sum = DVec3::ZERO;
        for step in 0..4800 {
            let t = step as f64 / 960.0;
            for i in 0..60 {
                sum += air.at(dvec3(3.0 * t, i as f64 * 0.025, 20.0 + 0.1 * t), t).velocity;
            }
        }
        let call = begin.elapsed().as_secs_f64() / (4800.0 * 60.0);
        air.thermals.list(5.0, &air.terrain);
        let begin = Instant::now();
        let corners = 20_000;
        for i in 0..corners {
            sum += air.slow((i % 200) as f64 * 3.1 - 300.0, (i / 200) as f64 * 3.3 - 160.0, 1.0 + (i % 60) as f64, 5.0, FINE).0;
        }
        println!("a corner {:.0} ns", begin.elapsed().as_secs_f64() * 1e9 / corners as f64);
        let begin = Instant::now();
        let map = air.wind_map([-80.0, -80.0], 2.5, 64, 100.0);
        println!("made in {:.0} ms, changed in {:.0} ms, a call {:.0} ns, a wind map {:.2} ms, {} thermals ({sum:.1} {:?})", made * 1e3, changed * 1e3, call * 1e9, begin.elapsed().as_secs_f64() * 1e3, air.thermals(100.0).len(), map[7]);
        assert!(call < 2e-5 && changed < 5.0); // Only what would be wrong by far: the machine may be busy
    }

    #[test]
    fn calm_is_calm_and_the_asked_wind_blows() {
        let dawn = over_flat(Weather { hour: 5.0, wind_speed: 0.2, cloud_cover: 0.0, ..Weather::default() });
        assert!(dawn.gust_rms(dvec3(0.0, 0.0, 10.0)) < 0.06, "{}", dawn.gust_rms(dvec3(0.0, 0.0, 10.0)));
        let air = breezy();
        assert!((air.mean_wind(dvec3(0.0, 0.0, 10.0)) - DVec3::X * 5.0).length() < 0.05, "{}", air.mean_wind(dvec3(0.0, 0.0, 10.0)));
        let mean = (0..2000).map(|i| air.at(dvec3(i as f64 * 0.31 - 300.0, (i % 40) as f64 * 9.7, 10.0), i as f64).velocity).sum::<DVec3>() / 2000.0;
        assert!((mean - DVec3::X * 5.0).length() < 0.25, "{mean}");
        assert_eq!(air.at(dvec3(3.0, 4.0, 30.0), 7.0).velocity, breezy().at(dvec3(3.0, 4.0, 30.0), 7.0).velocity);
    }
}
