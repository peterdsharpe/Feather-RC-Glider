//! Where the clouds stand: a map of how high they reach over the land, for shaders/clouds.wgsl.
//!
//! A cumulus is a crowd of domes on one flat base. Over the valley it stands on a thermal of the air's; farther out, and where the scene names no
//! thermals, on places of its own, each of which grows, stands and falls apart in 20 to 40 minutes. All drift with the wind.

use glam::{dvec2, DVec2};

use flight::Weather;

use crate::{gpu::Gpu, renderer::half, Scene, Thermal};

/// Texels of a side, over `SIDE` metres about the world's origin (CLOUD_SIDE in shaders/atmosphere.wgsl).
pub const MAP: usize = 512;
const SIDE: f64 = 32768.0;
/// The map is drawn in this many frames, and takes as many to be sent.
const STEPS: usize = 8;
/// From one place of a cloud to the next [m].
const APART: f64 = 1500.0;
/// How far the air's thermals reach from the origin [m]: farther out the clouds make up their own.
const VALLEY: f64 = 2500.0;
const HIGHEST: f64 = 1500.0;
/// Summits that gather clouds: Clariden, Schärhorn, Chammliberg, Ortstock (swisstopo), world axes [m].
const SUMMITS: [[f64; 3]; 4] = [[-2757.0, -5546.0, 1918.0], [-5912.0, -7279.0, 1947.0], [-4752.0, -6172.0, 1866.0], [2935.0, 3829.0, 1368.0]];

#[derive(Clone, Copy, Debug)]
struct Dome {
    at: DVec2,
    radius: f64,
    /// Of its top over the base, and the base [m, world z].
    height: f64,
    base: f64,
    /// 0: firm, 1: in shreds.
    torn: f64,
}

pub struct CloudMap {
    /// How far the wind has carried the clouds [m].
    pub drift: DVec2,
    domes: Vec<Dome>,
    drawing: Vec<[f32; 4]>,
    ready: Vec<[f32; 4]>,
    step: usize,
}

impl CloudMap {
    pub fn new() -> Self {
        Self { drift: DVec2::ZERO, domes: vec![], drawing: vec![], ready: vec![], step: 0 }
    }

    /// Between what heights there can be clouds [m, world z].
    pub fn slab(scene: &Scene) -> (f64, f64) {
        let lowest = if scene.weather.cloud_cover < 0.1 { f64::MAX } else { SUMMITS[3][2] - 200.0 };
        (scene.weather.cloud_base.min(lowest) - 80.0, scene.weather.cloud_base + HIGHEST * day_growth(scene.weather.hour).max(0.45))
    }

    /// Goes on by a frame, or, if `whole`, draws all at once; what is ready goes to the texture.
    pub fn advance(&mut self, gpu: &Gpu, texture: &wgpu::Texture, scene: &Scene, whole: bool) {
        self.drift += dvec2(scene.wind.x, scene.wind.y) * 2.0 * scene.dt; // Twice the wind at 10 m, up there
        for _ in 0..if whole { 2 * STEPS } else { 1 } {
            if self.step == 0 {
                self.domes = domes(&scene.weather, &scene.thermals, dvec2(scene.wind.x, scene.wind.y), scene.time, self.drift);
                self.ready = std::mem::replace(&mut self.drawing, empty(scene.weather.cloud_base));
            }
            for d in self.domes.iter().skip(self.step).step_by(STEPS) {
                draw(&mut self.drawing, d);
            }
            if !self.ready.is_empty() {
                let rows = MAP / STEPS;
                let some = &self.ready[self.step * rows * MAP..][..rows * MAP];
                let halves: Vec<[u16; 4]> = some.iter().map(|v| v.map(half)).collect();
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: (self.step * rows) as u32, z: 0 }, aspect: wgpu::TextureAspect::All },
                    bytemuck::cast_slice(&halves),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(MAP as u32 * 8), rows_per_image: None },
                    wgpu::Extent3d { width: MAP as u32, height: rows as u32, depth_or_array_layers: 1 },
                );
            }
            self.step = (self.step + 1) % STEPS;
        }
    }
}

/// Far from any cloud.
fn empty(base: f64) -> Vec<[f32; 4]> {
    vec![[-0.5, 1.0, base as f32, 0.0]; MAP * MAP]
}

/// A dome is half an ellipsoid. What is drawn is the square of its height, and how steeply that falls outward [km^2 and km]: both are smooth right
/// through its rim, so that the map's texels do not show in the clouds.
fn draw(map: &mut [[f32; 4]], d: &Dome) {
    let texel = SIDE / MAP as f64;
    let (radius, height) = (d.radius / 1000.0, d.height / 1000.0);
    let reach = d.radius * (1.0 + 0.5 / (height * height)).sqrt().min(3.5); // To where it is as low as `empty`, or far enough
    let span = |v: f64| {
        let place = |v: f64| ((v / SIDE + 0.5) * MAP as f64 - 0.5).clamp(0.0, MAP as f64);
        place(v - reach).ceil() as usize..place(v + reach).ceil() as usize
    };
    for j in span(d.at.y) {
        for i in span(d.at.x) {
            let p = dvec2(i as f64 + 0.5, j as f64 + 0.5) * texel - SIDE / 2.0;
            let q = p.distance_squared(d.at) / (d.radius * d.radius);
            let square = (height * height * (1.0 - q)) as f32;
            let m = &mut map[j * MAP + i];
            if square > m[0] {
                *m = [square, (2.0 * height * height * q.sqrt() / radius) as f32, d.base as f32, d.torn as f32];
            }
        }
    }
}

/// How much the sun has made of the day: cumulus grow from mid-morning, stand tallest in the afternoon, and flatten toward evening.
fn day_growth(hour: f64) -> f64 {
    let ramp = |a: f64, b: f64| {
        let x = ((hour - a) / (b - a)).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    0.25 + 0.75 * ramp(8.5, 14.0) * (1.0 - ramp(17.0, 20.5))
}

fn domes(w: &Weather, thermals: &[Thermal], wind: DVec2, time: f64, drift: DVec2) -> Vec<Dome> {
    let growth = day_growth(w.hour);
    let cover = w.cloud_cover.clamp(0.0, 0.6); // Beyond, the sheet closes (shaders/clouds.wgsl)
    let mut all = vec![];
    if cover < 0.01 {
        return all;
    }
    let n = (SIDE / 2.0 / APART).ceil() as i64;
    let first = (-drift / APART).floor();
    let seed = w.day as i64 * 977;
    // Clouds of random places cover 1 - exp(-their area) of the sky; 0.48 is the mean of what `cumulus` makes of a radius squared, over a life
    let size = APART * (-(1.0 - cover).ln() / (std::f64::consts::PI * 0.48)).sqrt();
    for j in -n..=n {
        for i in -n..=n {
            let cell = first + dvec2(i as f64, j as f64);
            let key = |k: i64| hash(cell.x as i64, cell.y as i64, seed + k);
            let turn = time / (1300.0 + 900.0 * key(0)) + key(1);
            let life = turn.floor() as i64 * 31;
            let at = drift + (cell + 0.15 + 0.7 * dvec2(key(life + 2), key(life + 3))) * APART;
            let summit = w.cloud_cover >= 0.1 && SUMMITS.iter().any(|s| at.distance(dvec2(s[0], s[1])) < 1300.0); // It has a cloud of its own, lower
            if summit || !thermals.is_empty() && at.length() < VALLEY {
                continue;
            }
            cumulus(&mut all, at, size * (0.22 + 1.5 * key(life + 4).powi(3)), turn.fract(), growth, w.cloud_base + 50.0 * (key(life + 5) - 0.5), |k| key(life + 6 + k));
        }
    }
    // Air that is pushed up a summit makes a cloud there before the free air does, and trails it down the wind; it comes and goes
    for (k, s) in SUMMITS.iter().enumerate().filter(|_| w.cloud_cover >= 0.1) {
        let k = k as i64;
        let turn = time / 2400.0 + hash(k, w.day as i64, 1);
        let there = (std::f64::consts::TAU * turn).sin() * 0.5 + 0.2 + w.cloud_cover;
        let base = (s[2] - 190.0).min(w.cloud_base);
        cumulus(&mut all, dvec2(s[0], s[1]) + wind.normalize_or_zero() * 250.0, 620.0 * there.clamp(0.0, 1.1), 0.68, 0.45, base, |i| hash(k, i, w.day as i64));
    }
    for t in thermals {
        over_thermal(&mut all, t, size, growth, w.cloud_base);
    }
    all
}

/// One cloud at a moment of its life (0: born; 1: gone).
fn cumulus(all: &mut Vec<Dome>, at: DVec2, radius: f64, life: f64, growth: f64, base: f64, chance: impl Fn(i64) -> f64) {
    let grown = (life / 0.3).min(1.0) * (1.0 - ((life - 0.75) / 0.25).max(0.0)).sqrt();
    let torn = ((life - 0.6) / 0.4).max(0.0);
    let r = radius * grown.sqrt();
    if r < 70.0 {
        return;
    }
    let crowd = 4 + (r / 90.0).min(9.0) as i64;
    for k in 0..crowd {
        let (a, out) = (std::f64::consts::TAU * chance(3 * k), 0.75 * (k as f64 / crowd as f64).sqrt());
        let own = r * (0.62 - 0.3 * out + 0.18 * chance(3 * k + 1));
        let high = own * (0.7 + 0.6 * chance(3 * k + 2)) * (0.4 + 0.9 * growth) * (1.0 - 0.45 * torn);
        all.push(Dome { at: at + dvec2(a.cos(), a.sin() * 0.8) * r * out, radius: own, height: high.clamp(50.0, HIGHEST * growth.max(0.45) * 0.9), base, torn });
    }
}

/// The cloud that a thermal feeds: as big as it is strong, where its lean has carried it.
fn over_thermal(all: &mut Vec<Dome>, t: &Thermal, size: f64, growth: f64, base: f64) {
    let at = dvec2(t.x + t.lean[0] * base, t.y + t.lean[1] * base);
    let strength = t.strength.clamp(0.0, 1.0);
    let key = |k: i64| hash((t.radius * 1000.0) as i64, 7, k);
    let radius = (size * (0.22 + 1.5 * key(1).powi(3))).min(t.radius * 9.0);
    cumulus(all, at, radius * strength.sqrt(), 0.4, growth, base + 50.0 * (key(2) - 0.5), |k| key(6 + k));
}

/// 0 to 1, the same for the same numbers.
fn hash(x: i64, y: i64, z: i64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ (z as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as f64 / u64::MAX as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clouds_cover_what_the_weather_says() {
        for cover in [0.1, 0.25, 0.5] {
            let mut mean = 0.0;
            for k in 0..6 {
                let weather = Weather { hour: 13.0, cloud_cover: cover, ..Default::default() };
                let mut map = empty(1500.0);
                domes(&weather, &[], DVec2::X, 700.0 * k as f64, DVec2::ZERO).iter().for_each(|d| draw(&mut map, d));
                mean += map.iter().filter(|m| m[0] > 0.001).count() as f64 / map.len() as f64 / 6.0;
            }
            assert!((mean - cover).abs() < 0.25 * cover, "{mean} for {cover}");
        }
    }
}
