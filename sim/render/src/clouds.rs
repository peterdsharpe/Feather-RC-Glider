//! The clouds that have a reason to stand where they do, for shaders/clouds_map.wgsl, which makes up the others.

use flight::Weather;
use glam::{dvec2, DVec2, Vec4};

use crate::{Scene, Thermal};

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

/// Radius of a typical cumulus [m], as in shaders/clouds_map.wgsl.
const TYPICAL: f64 = 400.0;
/// Half the side of the square in which the air has thermals [m].
const VALLEY: f64 = 3000.0;
const MOST: usize = 160;

/// As `Named` in shaders/clouds_map.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Named {
    count: Vec4,
    valley: Vec4,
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

/// `wind`: at 10 m [m/s], x and y; `time` [s].
pub fn named(w: &Weather, thermals: &[Thermal], wind: DVec2, time: f64) -> Named {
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
    let wind = wind.normalize_or_zero();
    for (k, s) in SUMMITS.iter().enumerate().filter(|_| w.cloud_cover >= DRY) {
        let there = (std::f64::consts::TAU * (time / 2400.0 + w.day * 0.37 + k as f64 * 0.29)).sin() * 0.5 + 0.2 + w.cloud_cover;
        add(dvec2(s[0], s[1]) + wind * 250.0, 620.0 * there.clamp(0.0, 1.1), 0.68, (s[2] - 190.0).min(w.cloud_base), 0.4, k as i64, true);
    }
    // Clouds of random places cover 1 - exp(-their area) of the sky; theirs is 1.18 times a typical radius squared, over sizes and lives. Beyond a
    // cover of 0.6 the sheet closes between them (shaders/clouds.wgsl)
    let cover = w.cloud_cover.min(0.6);
    let to_a_square = -(1.0 - cover).ln() / (1.18 * TYPICAL * TYPICAL); // Clouds to a square metre
    // The thermals that come near the clouds' base feed as many: which, their own chance says. A cloud is as big as its thermal is strong, where the
    // lean has carried it. In the morning too few come so high, and the clouds over the valley are the shader's own like all others
    let near = |t: &Thermal| ((t.top / w.cloud_base - 0.7) / 0.2).clamp(0.0, 1.0);
    let high = thermals.iter().filter(|t| near(t) > 0.0).count() as f64;
    let wanted = to_a_square * (2.0 * VALLEY).powi(2);
    let share = if high >= wanted { wanted / high.max(1.0) } else { 0.0 };
    for t in thermals {
        let grown = near(t) * ((share - t.chance) / (0.15 * share).max(1e-9)).clamp(0.0, 1.0) * t.strength.clamp(0.0, 1.0);
        if grown > 0.03 {
            let own = t.chance / share; // Again a number from 0 to 1
            let at = dvec2(t.x + t.lean[0] * w.cloud_base, t.y + t.lean[1] * w.cloud_base);
            add(at, 1.15 * TYPICAL * (0.3 + 1.1 * (own * 7.0).fract().powi(2)) * grown.sqrt(), 0.4, w.cloud_base, growth, (own * 9973.0) as i64 + 10, false);
        }
    }
    let valley = Vec4::new(if share > 0.0 { VALLEY as f32 } else { 0.0 }, 0.0, 0.0, 0.0);
    let step = if cover > 0.01 { to_a_square.recip().sqrt() } else { 0.0 };
    Named { count: Vec4::new(count as f32, step as f32, w.day as f32 * 31.0, growth as f32), valley, clouds }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn carried(cover: f64, count: usize) -> (usize, f32) {
        let thermal = |i| Thermal { x: i as f64, y: 0.0, strength: 1.0, lean: [0.1, 0.0], top: 1500.0, chance: i as f64 / count as f64 };
        let weather = Weather { hour: 14.0, cloud_cover: cover, cloud_base: 1500.0, ..Default::default() };
        let named = named(&weather, &(0..count).map(thermal).collect::<Vec<_>>(), DVec2::X, 0.0);
        (named.count.x as usize - SUMMITS.len(), named.valley.x)
    }

    #[test]
    fn as_many_thermals_carry_clouds_as_the_cover_asks_for() {
        // The shader's own would be 1.18 x 400^2 m^2 each: 55 over the valley for a quarter of the sky
        let (n, valley) = carried(0.25, 300);
        assert!((48..=56).contains(&n) && valley == VALLEY as f32, "{n}");
        assert_eq!(carried(0.25, 20), (0, 0.0)); // Too few come so high: the shader's own stand over the valley too
    }
}
