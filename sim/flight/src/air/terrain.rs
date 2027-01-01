//! The ground as the wind feels it, and the mean wind over it: heights, roughness and what stands on it, read once from the `Ground`; and
//! `air-wind.bin`, the flow over the real valley that `sim/world/wind.py` has solved.

use glam::{DVec2, DVec3, dvec2, dvec3};

use super::day::{Day, KAPPA, MEADOW, heat_flux, light};
use super::Weather;
use crate::{Ground, Surface};

/// Values on a square grid round the origin.
#[derive(Clone)]
pub struct Map {
    n: usize,
    step: f64,
    corner: f64,
    pub values: Vec<f32>,
}

impl Map {
    pub fn new(half: f64, step: f64, mut value: impl FnMut(f64, f64) -> f64) -> Self {
        let n = (2.0 * half / step).round() as usize + 1;
        let values = (0..n * n).map(|i| value(-half + (i % n) as f64 * step, -half + (i / n) as f64 * step) as f32).collect();
        Self { n, step, corner: -half, values }
    }

    /// Between the four points round it; beyond the edge, the edge's.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        let last = self.n as f64 - 1.001;
        let (u, v) = (((x - self.corner) / self.step).clamp(0.0, last), ((y - self.corner) / self.step).clamp(0.0, last));
        let (i, j) = (u as usize, v as usize);
        let (f, g) = ((u - i as f64) as f32, (v - j as f64) as f32);
        let k = j * self.n + i;
        let (a, b) = (&self.values[k..k + 2], &self.values[k + self.n..k + self.n + 2]);
        let (low, high) = (a[0] + f * (a[1] - a[0]), b[0] + f * (b[1] - b[0]));
        (low + g * (high - low)) as f64
    }

    fn has(&self, x: f64, y: f64) -> bool {
        x.abs().max(y.abs()) < -self.corner - self.step
    }

    /// Over a distance `e` to each side.
    fn slope(&self, x: f64, y: f64, e: f64) -> DVec2 {
        dvec2(self.at(x + e, y) - self.at(x - e, y), self.at(x, y + e) - self.at(x, y - e)) / (2.0 * e)
    }
}

/// Roughness length [m], and how much more or less of the light than dry meadow a surface gives to the air as heat (asphalt and roofs are dry;
/// water and wet things keep it).
fn feel(surface: Surface) -> (f64, f64) {
    match surface {
        Surface::Grass => (MEADOW, 1.0),
        Surface::LongGrass => (0.08, 0.9),
        Surface::Gravel => (0.01, 1.4),
        Surface::Asphalt => (0.003, 1.7),
        Surface::Water => (0.001, 0.05),
        Surface::Forest => (1.0, 1.2),
        Surface::Rock => (0.3, 1.4),
        Surface::Roof => (0.3, 1.7),
    }
}

/// The share of the wind that a tree or a house takes from its lee at first.
const STOPPED: f64 = 0.75;
/// Heights of the flow's levels over the ground without the file [m]; the file has its own.
const LEVELS: [f64; 8] = [15.0, 35.0, 70.0, 130.0, 230.0, 400.0, 700.0, 1200.0];
/// Side of the wide maps [m], half; and of the one round the launch, whose steps are the ones of `atmosphere`'s cells.
const WIDE: f64 = 3000.0;
const NEAR: f64 = 512.0;
pub const NEAR_STEP: f64 = 2.0;

/// What `wind.py` packs: flows by case, each u, v, w by level and place, for one m/s above the ridges, or of a circulation [m/s].
struct Flows {
    n: usize,
    corner: f64,
    step: f64,
    levels: Vec<f64>,
    cases: usize,
    units: [f32; 2],
    values: Vec<i16>,
}

/// The cases: eight winds from north on, clockwise; then the sun at 8.5, 12.5 and 16.5 h, and night.
const WINDS: usize = 8;

impl Flows {
    fn read(bytes: &[u8]) -> Option<Self> {
        let float = |i: usize| Some(f32::from_le_bytes(bytes.get(4 * i..4 * i + 4)?.try_into().ok()?));
        let (n, corner, step) = (float(0)? as usize, float(1)? as f64, float(3)? as f64);
        let (level_count, cases) = (float(4)? as usize, float(5)? as usize);
        let levels = (0..level_count).map(|i| float(8 + i).map(f64::from)).collect::<Option<Vec<_>>>()?;
        let values: Vec<i16> = bytes.get(4 * (8 + level_count)..)?.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
        (n > 1 && level_count > 3 && cases == WINDS + 4 && values.len() == cases * 3 * level_count * n * n).then_some(Self { n, corner, step, levels, cases, units: [float(6)?, float(7)?], values })
    }

    fn case(&self, case: usize) -> (&[i16], f32) {
        let size = self.values.len() / self.cases;
        (&self.values[case * size..(case + 1) * size], self.units[(case >= WINDS) as usize])
    }
}

/// The ground, and the mean wind over it as the weather of the hour has it.
pub struct Terrain {
    near: Map,
    wide: Map,
    /// By the surface: roughness length, and heat (`feel`), round the launch and everywhere.
    rough_near: Map,
    rough_wide: Map,
    heat_near: Map,
    heat_wide: Map,
    /// What stands on the ground [m]; how much of the wind it takes in its lee, and how high that reaches [m].
    obstacle: Map,
    shelter: Map,
    shelter_height: Map,
    /// Of the grid that the flow was solved on: its heights.
    coarse: Map,
    flows: Option<Flows>,
    /// The mean wind now, level by level.
    levels: Vec<f64>,
    log_levels: Vec<f64>,
    wind: Vec<[f32; 3]>,
    n: usize,
    corner: f64,
    step: f64,
    /// Friction velocity by place [m/s], and the heat of the sun on the slopes [W/m^2].
    pub friction: Map,
    pub heat: Map,
    /// The convective velocity over that of level, sunny ground: by the heat of what lies within 300 m. In the mountains' shadow the air calms down.
    pub stirred: Map,
    pub toward: DVec2,
}

impl Terrain {
    pub fn new(ground: &dyn Ground, file: Option<Vec<u8>>) -> Self {
        let flows = file.and_then(|bytes| Flows::read(&bytes));
        let wide = Map::new(WIDE, 20.0, |x, y| ground.height(x, y));
        let of = |half, step, which: fn((f64, f64)) -> f64| Map::new(half, step, |x, y| which(feel(ground.surface(x, y))));
        let (n, corner, step) = flows.as_ref().map_or((100, -2970.0, 60.0), |f| (f.n, f.corner, f.step));
        let coarse = Map::new(-corner, step, |x, y| (0..9).map(|k| wide.at(x + (k % 3 - 1) as f64 * 20.0, y + (k / 3 - 1) as f64 * 20.0)).sum::<f64>() / 9.0);
        let levels = flows.as_ref().map_or(LEVELS.to_vec(), |f| f.levels.clone());
        let nothing = Map::new(NEAR, 4.0, |_, _| 0.0);
        Self {
            near: Map::new(NEAR, NEAR_STEP, |x, y| ground.height(x, y)),
            rough_near: of(NEAR, 4.0, |f| f.0),
            rough_wide: of(WIDE, 60.0, |f| f.0),
            heat_near: of(NEAR, 4.0, |f| f.1),
            heat_wide: of(WIDE, 60.0, |f| f.1),
            obstacle: Map::new(NEAR, 4.0, |x, y| ground.obstacle(x, y)),
            shelter: nothing.clone(),
            shelter_height: nothing,
            friction: Map::new(WIDE, 60.0, |_, _| 0.0),
            heat: Map::new(WIDE, 60.0, |_, _| 0.0),
            stirred: Map::new(WIDE, 300.0, |_, _| 1.0),
            log_levels: levels.iter().map(|z| z.ln()).collect(),
            wide,
            coarse,
            flows,
            wind: vec![[0.0; 3]; n * n * levels.len()],
            levels,
            n,
            corner,
            step,
            toward: DVec2::Y,
        }
    }

    /// Height of the ground [m]: to centimetres round the launch, to metres beyond.
    #[inline]
    pub fn height(&self, x: f64, y: f64) -> f64 {
        if self.near.has(x, y) { self.near.at(x, y) } else { self.wide.at(x, y) }
    }

    pub fn roughness(&self, x: f64, y: f64) -> f64 {
        if self.rough_near.has(x, y) { self.rough_near.at(x, y) } else { self.rough_wide.at(x, y) }
    }

    /// Of the sun's light as it falls on the slope there, the heat into the air [W/m^2], by what grows or stands on it.
    pub fn heating(&self, x: f64, y: f64) -> f64 {
        self.heat.at(x, y) * if self.heat_near.has(x, y) { self.heat_near.at(x, y) } else { self.heat_wide.at(x, y) }
    }

    pub fn change(&mut self, weather: &Weather, day: &Day) {
        self.sun_on_slopes(weather, day);
        self.blow(weather, day);
        self.friction = Map::new(WIDE, 60.0, |x, y| self.friction_at(x, y, day));
        self.shelter();
    }

    /// The light on each slope, in the mountains' shadows.
    fn sun_on_slopes(&mut self, weather: &Weather, day: &Day) {
        let (direct, diffuse) = light(day.sun, weather.cloud_cover);
        let flat = dvec2(day.sun.x, day.sun.y);
        let (toward, rise) = (flat.normalize_or_zero(), day.sun.z / flat.length().max(1e-6));
        let highest = self.wide.values.iter().fold(f32::MIN, |a, b| a.max(*b)) as f64;
        self.heat = Map::new(WIDE, 60.0, |x, y| {
            let here = self.wide.at(x, y);
            let lit = direct > 0.0
                && (1..45)
                    .map(|i| 25.0 * i as f64 * (1.0 + i as f64 / 22.0)) // To 3.3 km, closer steps near by
                    .map(|d| (dvec2(x, y) + toward * d, here + d * rise))
                    .take_while(|(p, ray)| *ray < highest && p.x.abs().max(p.y.abs()) < WIDE)
                    .all(|(p, ray)| self.wide.at(p.x, p.y) < ray + 4.0);
            let slope = self.wide.slope(x, y, self.wide.step);
            let incidence = (day.sun.z - slope.dot(flat)).max(0.0) / (1.0 + slope.length_squared()).sqrt();
            heat_flux(if lit { direct * incidence } else { 0.0 } + diffuse, weather.cloud_cover)
        });
        let level = day.heat_flux.max(1.0);
        self.stirred = Map::new(WIDE, 300.0, |x, y| {
            let around = (-3..=3).flat_map(|j| (-3..=3).map(move |i| (i as f64 * 100.0, j as f64 * 100.0)));
            (around.map(|(dx, dy)| self.heat.at(x + dx, y + dy)).sum::<f64>() / 49.0 / level).clamp(0.0, 2.0).cbrt()
        });
    }

    /// Puts the mean wind together: the solved winds that give the asked one over the meadow, and the slopes' own circulation.
    fn blow(&mut self, weather: &Weather, day: &Day) {
        let from = weather.wind_from.to_radians();
        let wanted = -dvec2(from.sin(), from.cos()) * weather.wind_speed;
        self.toward = wanted.normalize_or(DVec2::Y);
        let (n, cells) = (self.n, self.n * self.n);
        let mut wind = vec![[0f32; 3]; cells * self.levels.len()];
        if let Some(flows) = &self.flows {
            // Over the launch, by level: the origin lies in the middle of the four middle points
            let meadow = |case: usize, level: usize| {
                let (values, unit) = flows.case(case);
                let mean = |c: usize| {
                    let row = |j: usize| ((c * flows.levels.len() + level) * n + j) * n + n / 2 - 1;
                    let sum: f64 = (n / 2 - 1..n / 2 + 1).flat_map(|j| &values[row(j)..row(j) + 2]).map(|v| *v as f64).sum();
                    sum / 4.0 * unit as f64
                };
                dvec2(mean(0), mean(1))
            };
            // The two neighbouring winds whose sum over the meadow is this one, the least above the ridges. (A wind across the valley turns there, so that
            // they are not the ones one would think)
            let split = |v: DVec2, level: usize| {
                let winds: [DVec2; WINDS] = std::array::from_fn(|case| meadow(case, level));
                let best = (0..WINDS)
                    .filter_map(|a| {
                        let b = (a + 1) % WINDS;
                        let det = winds[a].perp_dot(winds[b]);
                        let (p, q) = (v.perp_dot(winds[b]) / det, winds[a].perp_dot(v) / det);
                        (det.abs() > 1e-6 && p >= 0.0 && q >= 0.0).then_some((a, b, p, q))
                    })
                    .min_by(|a, b| (a.2 + a.3).total_cmp(&(b.2 + b.3)));
                let mut parts = [0.0; WINDS];
                if let Some((a, b, p, q)) = best {
                    (parts[a], parts[b]) = (p, q);
                }
                parts
            };
            let lowest = self.levels[0];
            let parts = split(wanted * (day.profile(lowest, MEADOW) / day.profile(10.0, MEADOW)), 0);
            let solved = |level: usize| (0..WINDS).map(|case| meadow(case, level) * parts[case]).sum::<DVec2>().length();
            let slopes = circulation(weather, day);
            // The solved winds are neutral. Under the sun, thermals mix the air so well that the wind hardly grows above a tenth of their layer
            let mixed = day.w_star / (day.w_star + 2.0 * day.u_star);
            for (k, level) in self.levels.iter().enumerate() {
                let mut shares = parts;
                if solved(k) > 1e-6 {
                    let even = day.profile(level.min(0.1 * day.mixed_depth).max(lowest), MEADOW) / day.profile(lowest, MEADOW) * solved(0) / solved(k);
                    shares = shares.map(|s| s * (1.0 + mixed * (even - 1.0)));
                }
                // The asked wind is the whole one over the meadow. Of the slopes' circulation there is what it differs by from its own wind there, in the
                // valley; higher up it stays as it is. (Shares that change with height leave a divergence of the rising wind over some 100 m: 0.002 1/s)
                let own: DVec2 = slopes.iter().enumerate().map(|(i, s)| meadow(WINDS + i, k) * *s).sum();
                let valley = ((900.0 - level) / 500.0).clamp(0.0, 1.0);
                split(-own * valley, k).iter().zip(&mut shares).for_each(|(more, share)| *share += more);
                for (case, share) in shares.iter().chain(&slopes).enumerate().filter(|(_, s)| **s != 0.0) {
                    let (values, unit) = flows.case(case);
                    let scale = unit * *share as f32;
                    for c in 0..3 {
                        let from = &values[(c * flows.levels.len() + k) * cells..][..cells];
                        wind[k * cells..][..cells].iter_mut().zip(from).for_each(|(w, v)| w[c] += *v as f32 * scale);
                    }
                }
            }
        } else {
            let ten = day.profile(10.0, MEADOW);
            for (k, level) in self.levels.iter().enumerate() {
                let speed = wanted * (day.profile(level.min(if day.inverse_obukhov > 0.0 { 40.0 } else { 130.0 }), MEADOW) / ten);
                for i in 0..cells {
                    let (x, y) = (self.corner + (i % n) as f64 * self.step, self.corner + (i / n) as f64 * self.step);
                    let up = speed.dot(self.coarse.slope(x, y, self.step)) * (-level / 150.0).exp();
                    wind[k * cells + i] = [speed.x as f32, speed.y as f32, up as f32];
                }
            }
        }
        self.wind = wind;
    }

    #[inline]
    fn level(&self, k: usize, x: f64, y: f64) -> DVec3 {
        let last = self.n as f64 - 1.001;
        let (u, v) = (((x - self.corner) / self.step).clamp(0.0, last), ((y - self.corner) / self.step).clamp(0.0, last));
        let (i, j) = (u as usize, v as usize);
        let (f, g) = (u - i as f64, v - j as f64);
        let at = |i: usize, j: usize| {
            let w = self.wind[(k * self.n + j) * self.n + i];
            dvec3(w[0] as f64, w[1] as f64, w[2] as f64)
        };
        (at(i, j) * (1.0 - f) + at(i + 1, j) * f) * (1.0 - g) + (at(i, j + 1) * (1.0 - f) + at(i + 1, j + 1) * f) * g
    }

    /// The mean wind at a height above the ground [m/s].
    pub fn mean_wind(&self, x: f64, y: f64, height: f64, day: &Day) -> DVec3 {
        let lowest = self.levels[0];
        let mut v = if height < lowest {
            // Below the lowest level by the law of the wall, down into the grass, and along the ground as it really is
            let rough = self.roughness(x, y);
            let share = day.profile(height, rough) / day.profile(lowest, rough);
            let mut v = self.level(0, x, y) * share;
            let e = 2.0 + 2.0 * height; // It passes over what is smaller than it is high
            let real = if self.near.has(x.abs() + e, y.abs() + e) { self.near.slope(x, y, e) } else { self.wide.slope(x, y, e.max(self.wide.step)) };
            v.z += dvec2(v.x, v.y).dot(real - self.coarse.slope(x, y, self.step)) * (1.0 - height / lowest);
            v
        } else {
            let h = height.ln();
            let k = self.log_levels.partition_point(|l| *l <= h).clamp(1, self.levels.len() - 1);
            let f = ((h - self.log_levels[k - 1]) / (self.log_levels[k] - self.log_levels[k - 1])).min(1.0);
            self.level(k - 1, x, y).lerp(self.level(k, x, y), f)
        };
        if self.shelter.has(x, y) {
            let top = self.shelter_height.at(x, y);
            if top > 0.5 {
                v *= 1.0 - self.shelter.at(x, y) / (1.0 + (height / (1.15 * top)).powi(4));
            }
        }
        v
    }

    /// The wind that trees and houses take away at a height, which turns to gusts [m/s]; and the size of these [m].
    pub fn wake(&self, x: f64, y: f64, height: f64, day: &Day) -> (f64, f64) {
        if !self.shelter.has(x, y) {
            return (0.0, 1.0);
        }
        let top = self.shelter_height.at(x, y);
        if top < 0.5 {
            return (0.0, 1.0);
        }
        let above = self.level(0, x, y).length() * day.profile(top.min(self.levels[0]), 0.1) / day.profile(self.levels[0], 0.1);
        // Strongest in the shear at the top; a third of the deficit is the rms measured there (Raupach et al. 1996: mixing layers 0.2 to 0.35)
        (0.33 * self.shelter.at(x, y) * above * (-((height - top) / (0.8 * top)).powi(2)).exp(), 2.0 * top)
    }

    /// Friction velocity from the wind there: of the ground's, or of a shear layer in the lee of a cliff, whichever is more.
    fn friction_at(&self, x: f64, y: f64, day: &Day) -> f64 {
        let low = self.level(0, x, y).length();
        let ground = KAPPA * low / day.profile(self.levels[0], self.rough_wide.at(x, y));
        let shear = KAPPA * (self.level(3, x, y) - self.level(1, x, y)).length() / (self.levels[3] / self.levels[1]).ln();
        let calm = 1.0 / (1.0 + 5.0 * 70.0 * day.inverse_obukhov.max(0.0));
        ground.max(shear * calm).hypot(0.05 * day.w_star)
    }

    /// Wakes: carried downwind from cell to cell, from everything that stands there; the wind's lost share fades over some ten times its height.
    fn shelter(&mut self) {
        let n = self.obstacle.n;
        let (dx, dy) = (self.toward.x, self.toward.y);
        let (a, b) = (dx.abs() / (dx.abs() + dy.abs()), dy.abs() / (dx.abs() + dy.abs()));
        let length = self.obstacle.step / (dx.abs() + dy.abs()) * (dx * dx + dy * dy).sqrt();
        let order = |up: bool, k: usize| if up { k } else { n - 1 - k };
        for q in 1..n {
            for p in 1..n {
                let (i, j) = (order(dx >= 0.0, p), order(dy >= 0.0, q));
                let (before_i, before_j) = (order(dx >= 0.0, p - 1), order(dy >= 0.0, q - 1));
                let (left, below) = (j * n + before_i, before_j * n + i);
                let part = |k: usize, share: f64| share * self.shelter.values[k] as f64;
                let (from_left, from_below) = (part(left, a), part(below, b));
                let mut lost = from_left + from_below;
                let mut top = 0.0;
                if lost > 0.01 {
                    top = (from_left * self.shelter_height.values[left] as f64 + from_below * self.shelter_height.values[below] as f64) / lost;
                    lost *= (-length / (9.0 * top)).exp();
                } else {
                    lost = 0.0;
                }
                let here = self.obstacle.values[j * n + i] as f64;
                if here > 0.5 {
                    // What stands in a lee is itself in the lower wind of the taller thing before it
                    top = here.max(top * lost / STOPPED);
                    lost = STOPPED;
                }
                self.shelter.values[j * n + i] = lost as f32;
                self.shelter_height.values[j * n + i] = top as f32;
            }
        }
    }
}

/// How much of each of the four circulations there is: by the hour between them, and by the sun's strength over that of a clear July day.
fn circulation(weather: &Weather, day: &Day) -> [f64; 4] {
    let hour = weather.hour;
    let mut shares = [0.0; 4];
    let strength = weather.thermals;
    if day.heat_flux <= 0.0 {
        shares[3] = strength * (-day.heat_flux / 30.0).min(1.0).sqrt();
    } else {
        // A slope wind's speed goes by the root of the heat (Prandtl's slope flow, integrated by Schumann 1990: between a third and a half)
        let clear = Day::new(&Weather { cloud_cover: 0.0, ..weather.clone() }, 1349.0).heat_flux;
        let root = strength * (day.heat_flux / clear.max(1.0)).min(1.0).sqrt();
        let morning = ((8.5 - hour) / 3.0).clamp(0.0, 1.0);
        let evening = ((hour - 16.5) / 2.5).clamp(0.0, 1.0);
        let noon = 1.0 - ((hour - 12.5) / 4.0).abs().min(1.0);
        shares[1] = root * noon;
        shares[0] = root * if hour < 12.5 { (1.0 - noon) * (1.0 - morning) } else { 0.0 };
        shares[2] = root * if hour >= 12.5 { (1.0 - noon) * (1.0 - evening) } else { 0.0 };
    }
    shares
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of trees across the wind.
    struct Hedge;
    impl Ground for Hedge {
        fn height(&self, _: f64, y: f64) -> f64 {
            0.05 * y
        }
        fn surface(&self, _: f64, _: f64) -> Surface {
            Surface::Grass
        }
        fn obstacle(&self, x: f64, y: f64) -> f64 {
            if (-4.0..4.0).contains(&y) && x.abs() < 100.0 { 10.0 } else { 0.0 }
        }
    }

    #[test]
    fn the_wind_is_the_asked_one_climbs_the_slope_and_leaves_a_lee() {
        let weather = Weather { wind_speed: 2.0, wind_from: 180.0, ..Weather::default() };
        let day = Day::new(&weather, 1349.0);
        let mut terrain = Terrain::new(&Hedge, None);
        terrain.change(&weather, &day);
        let v = terrain.mean_wind(0.0, -300.0, 10.0, &day);
        assert!((v.y - 2.0).abs() < 0.05 && v.x.abs() < 0.05, "{v}");
        assert!((terrain.mean_wind(0.0, -300.0, 0.5, &day).z / terrain.mean_wind(0.0, -300.0, 0.5, &day).y - 0.05).abs() < 0.01);
        assert_eq!(terrain.mean_wind(0.0, -300.0, 0.0, &day).length(), 0.0);
        let lee = |y: f64| terrain.mean_wind(0.0, y, 4.0, &day).y / terrain.mean_wind(0.0, -300.0, 4.0, &day).y;
        assert!(lee(30.0) < 0.5 && lee(30.0) < lee(100.0) && lee(300.0) > 0.85, "{} {} {}", lee(30.0), lee(100.0), lee(300.0));
        assert!(terrain.wake(0.0, 30.0, 10.0, &day).0 > 0.2 && terrain.wake(0.0, -30.0, 10.0, &day).0 == 0.0);
    }
    /// A file as `wind.py` packs it: over the meadow each wind comes down at 0.4 of its speed and turned by 30 degrees, and noon blows 1.5 m/s to the west.
    #[test]
    fn the_solved_winds_add_up_to_the_asked_one() {
        let (n, levels, units) = (20usize, [15f32, 35.0, 70.0, 130.0], [0.004f32, 0.02]);
        let mut file: Vec<u8> = [n as f32, -2850.0, -2850.0, 300.0, levels.len() as f32, 12.0, units[0], units[1]].iter().chain(&levels).flat_map(|v| v.to_le_bytes()).collect();
        for case in 0..12 {
            let toward = -DVec2::from_angle((60.0 - 45.0 * case as f64).to_radians());
            let v = if case < WINDS { toward * 0.4 / units[0] as f64 } else if case == WINDS + 1 { dvec2(-1.5, 0.0) / units[1] as f64 } else { DVec2::ZERO };
            for component in [v.x, v.y, 0.0] {
                (0..levels.len() * n * n).for_each(|_| file.extend((component as i16).to_le_bytes()));
            }
        }
        let mut terrain = Terrain::new(&crate::FlatGround, Some(file));
        assert!(terrain.flows.is_some());
        for (hour, speed, from) in [(12.5, 0.0, 0.0), (12.5, 2.0, 100.0), (23.0, 3.0, 310.0), (9.0, 1.0, 245.0)] {
            let weather = Weather { hour, wind_speed: speed, wind_from: from, cloud_cover: 0.0, ..Weather::default() };
            let day = Day::new(&weather, 1349.0);
            terrain.change(&weather, &day);
            let v = terrain.mean_wind(0.0, 0.0, 10.0, &day);
            let asked = -DVec2::from_angle((90.0 - from).to_radians()) * speed;
            assert!((v.truncate() - asked).length() < 0.02, "{v} is not {asked}");
        }
    }
}
