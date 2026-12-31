//! The clouds that have a reason to stand where they do, for shaders/clouds_map.wgsl, which makes up the others.

use glam::{dvec2, DVec2, Vec4};

use crate::Scene;

/// As `Cumulus` in shaders/clouds_map.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Cumulus {
    at: [f32; 2],
    radius: f32,
    life: f32,
    base: f32,
    growth: f32,
    seed: f32,
    on_summit: f32,
}

const MOST: usize = 60;

/// As `Named` in shaders/clouds_map.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Named {
    count: Vec4,
    clouds: [Cumulus; MOST],
}

/// Summits that gather clouds: Clariden, Schärhorn, Chammliberg, Ortstock (swisstopo), world axes [m].
const SUMMITS: [[f64; 3]; 4] = [[-2757.0, -5546.0, 1918.0], [-5912.0, -7279.0, 1947.0], [-4752.0, -6172.0, 1866.0], [2935.0, 3829.0, 1368.0]];
/// The cover under which the air is too dry for them.
const DRY: f64 = 0.1;
/// How tall a cumulus stands at the most, over its base [m].
const HIGHEST: f64 = 1100.0;

/// Between what heights there can be clouds [m, world z].
pub fn slab(scene: &Scene) -> (f64, f64) {
    let w = &scene.weather;
    let lowest = if w.cloud_cover < DRY { f64::MAX } else { SUMMITS[3][2] - 190.0 };
    (w.cloud_base.min(lowest) - 80.0, w.cloud_base + HIGHEST * day_growth(w.hour).max(0.55))
}

/// How much the sun has made of the day: cumulus grow from mid-morning, stand tallest in the afternoon, and flatten toward evening.
fn day_growth(hour: f64) -> f64 {
    let ramp = |a: f64, b: f64| {
        let x = ((hour - a) / (b - a)).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    0.25 + 0.75 * ramp(8.5, 14.0) * (1.0 - ramp(17.0, 20.5))
}

pub fn named(scene: &Scene) -> Named {
    let w = &scene.weather;
    let growth = day_growth(w.hour);
    let mut clouds = [Cumulus::default(); MOST];
    let mut count = 0;
    let mut add = |at: DVec2, radius: f64, life: f64, base: f64, growth: f64, seed: i64, on_summit: bool| {
        if count < MOST {
            let on_summit = if on_summit { 1.0 } else { 0.0 };
            clouds[count] = Cumulus { at: at.as_vec2().to_array(), radius: radius as f32, life: life as f32, base: base as f32, growth: growth as f32, seed: seed as f32, on_summit };
            count += 1;
        }
    };
    // Air that is pushed up a summit makes a cloud there before the free air does, and trails it down the wind; it comes and goes
    let wind = dvec2(scene.wind.x, scene.wind.y).normalize_or_zero();
    for (k, s) in SUMMITS.iter().enumerate().filter(|_| w.cloud_cover >= DRY) {
        let there = (std::f64::consts::TAU * (scene.time / 2400.0 + w.day * 0.37 + k as f64 * 0.29)).sin() * 0.5 + 0.2 + w.cloud_cover;
        add(dvec2(s[0], s[1]) + wind * 250.0, 620.0 * there.clamp(0.0, 1.1), 0.68, (s[2] - 190.0).min(w.cloud_base), 0.4, k as i64, true);
    }
    // A thermal feeds a cloud as big as it is strong, where its lean has carried it. On a dry day few reach their dew point
    if w.cloud_cover > 0.01 {
        for t in &scene.thermals {
            let seed = (t.radius * 977.0) as i64 % 9973 + 10;
            let feeds = (seed % 100) as f64 / 100.0 < w.cloud_cover * 2.0;
            let at = dvec2(t.x + t.lean[0] * w.cloud_base, t.y + t.lean[1] * w.cloud_base);
            let strength = if feeds { t.strength.clamp(0.0, 1.0) } else { 0.0 };
            add(at, (t.radius * 6.0).clamp(150.0, 550.0) * strength.sqrt(), 0.4, w.cloud_base, growth, seed, false);
        }
    }
    // Clouds of random places cover 1 - exp(-their area) of the sky; theirs is 1.18 times a typical radius squared (400 m), over sizes and lives.
    // Beyond a cover of 0.6 the sheet closes between them (shaders/clouds.wgsl)
    let cover = w.cloud_cover.min(0.6);
    let step = if cover > 0.01 { 400.0 * (1.18 / -(1.0 - cover).ln()).sqrt() } else { 0.0 };
    Named { count: Vec4::new(count as f32, step as f32, w.day as f32 * 31.0, growth as f32), clouds }
}
