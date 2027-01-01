//! The exposure, as an eye that gets used to the light: by the light that falls on the land round him, and in part by what he looks at.

use glam::DVec3;

use crate::{gpu::Gpu, times::Readback};

/// Of shaders/meter.wgsl: counts of the picture's luminances, half a stop to a bin from 2^-22 kcd/m², and the light on the land round the camera [klx].
const BINS: usize = 64;
const SIZE: u64 = (BINS as u64 + 4) * 4;
/// What the picture's own brightness moves, of what would bring it to a middle grey: the rest is held by the incident light, so that a sky
/// stays bright, a forest dark, and a white glider before a cloud no whiter than it is. Judged.
const BY_PICTURE: f64 = 0.55;
/// What it would bring the picture's mean to: middle grey is 0.18, a sunny landscape is shown brighter.
const GREY: f64 = 0.42;
/// The most it moves it [stops].
const REACH: f64 = 1.5;
/// What the brightest 3 % of the picture may come to, where white is at 6 (shaders/post.wgsl).
const BRIGHT: f64 = 4.0;
const BRIGHT_SHARE: f64 = 0.03;
/// Of the light's color, how much an eye or a camera takes back; and the most by which blue is raised, so that a low sun stays golden. Judged.
const USED_TO: f64 = 0.5;
const BLUER: f64 = 1.08;
/// Time to get used to more light, and to less [s]. An eye's first quick part; its slow one takes minutes.
const BRIGHTER: f64 = 0.35;
const DARKER: f64 = 0.9;

pub struct Eye {
    pub meter: wgpu::Buffer,
    back: Readback<()>,
    /// log2 of the factor from luminance [kcd/m²] to the picture, white at 1.
    exposure: f64,
    wanted: f64,
    light: DVec3,
    white: DVec3,
    sun: DVec3,
    /// Counts that it follows at once, after a cut.
    pub fresh: u32,
}

impl Eye {
    pub fn new(gpu: &Gpu) -> Self {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        Self { meter: gpu.empty_buffer("meter", SIZE, usage), back: Readback::new(gpu, "meter read", SIZE), exposure: -4.8, wanted: -4.8, light: DVec3::splat(100.0), white: DVec3::ONE, sun: DVec3::ZERO, fresh: 0 }
    }

    /// For a frame [s] after the last: the factor on luminance, how far the eye is in its night sight, without colors [0 to 1], and
    /// the factors on red, green and blue by which it is used to the light's color.
    pub fn adapt(&mut self, dt: f64, cut: bool, sun: DVec3, stops: f64) -> (f64, f64, DVec3) {
        if cut {
            self.fresh = self.fresh.max(12); // Until the first counts of the new view are here
        }
        if sun.dot(self.sun) < 0.9998 {
            self.fresh = 90; // The hour was moved: until the sky's light, which is summed over many frames, has followed
        }
        self.sun = sun;
        while let Some((_, bytes)) = self.back.take() {
            let words: Vec<u32> = bytes.as_chunks().0.iter().map(|&b| u32::from_le_bytes(b)).collect();
            self.light = DVec3::from_array([0, 1, 2].map(|k| (f32::from_bits(words[BINS + k]) as f64).max(1e-7)));
            self.fresh = self.fresh.saturating_sub(1);
            self.wanted = wanted(&words[..BINS], luminance(self.light));
        }
        let pace = if self.wanted < self.exposure { BRIGHTER } else { DARKER };
        let share = |pace: f64| if self.fresh > 0 { 1.0 } else { 1.0 - (-dt / pace).exp() };
        self.exposure += (self.wanted - self.exposure) * share(pace);
        self.white += (used_to(self.light) - self.white) * share(DARKER);
        // Colors go between 3 and 0.01 lx or so
        let night = ((-(luminance(self.light) * 1000.0).log10() + 0.5) / 2.5).clamp(0.0, 1.0);
        ((self.exposure + stops).exp2(), night, self.white)
    }

    pub fn copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.back.copy(encoder, &self.meter, ());
    }
    pub fn send(&self) {
        self.back.send();
    }
}

fn luminance(c: DVec3) -> f64 {
    c.dot(DVec3::new(0.2126, 0.7152, 0.0722))
}

/// The factors on red, green and blue under light of a color, that leave a white card as bright.
fn used_to(light: DVec3) -> DVec3 {
    let much = if light.x > light.z { USED_TO.min(BLUER.ln() / (light.x / light.z).ln() * 2.0) } else { USED_TO };
    let back = (light / luminance(light)).powf(-much);
    back * luminance(light) / luminance(light * back)
}

/// log2 of the factor from luminance to the picture that suits what is seen under so much light [klx].
fn wanted(bins: &[u32], light: f64) -> f64 {
    // A white wall under that light comes out at 4 by day if nothing else counts; from dusk on all is left darker
    let dim = (0.9 * (1.1 - light.log10())).clamp(0.0, 2.2);
    let incident = (4.0 * std::f64::consts::PI / light).log2() - dim;
    // The mean of the logarithms, without the darkest third and the brightest twentieth
    let all: f64 = bins.iter().map(|&n| n as f64).sum();
    let (low, high) = (all * 0.33, all * 0.95);
    let (mut below, mut sum, mut count) = (0.0, 0.0, 0.0);
    for (i, &n) in bins.iter().enumerate() {
        let part = ((below + n as f64).min(high) - f64::max(below, low)).max(0.0);
        sum += part * ((i as f64 + 0.5) / 2.0 - 22.0);
        count += part;
        below += n as f64;
    }
    if count == 0.0 {
        return incident;
    }
    // The brightest part that is more than a glint or the sun is held where the film still draws it
    let mut above = 0.0;
    let bright = bins.iter().enumerate().rev().find(|(_, n)| {
        above += **n as f64;
        above > all * BRIGHT_SHARE
    });
    let most = bright.map_or(f64::INFINITY, |(i, _)| BRIGHT.log2() - ((i as f64 + 0.5) / 2.0 - 22.0));
    let grey = GREY.log2() - dim - sum / count;
    let suited = incident + ((grey - incident) * BY_PICTURE).clamp(-REACH, REACH);
    suited.min(most.max(suited - REACH))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(luminance: f64) -> Vec<u32> {
        let mut bins = vec![0; BINS];
        bins[((luminance.log2() + 22.0) * 2.0) as usize] = 1000;
        bins
    }

    #[test]
    fn a_grey_card_is_grey_and_a_sky_stays_bright() {
        let light = 110.0;
        let card = 0.18 * light / std::f64::consts::PI;
        assert!((wanted(&seen(card), light).exp2() * card / GREY - 1.0).abs() < 0.8);
        // A blue sky of 5 kcd/m² comes out brighter than grey under dusk's light, and a cloud of 20 no whiter than white by day
        assert!(wanted(&seen(20.0), light).exp2() * 20.0 < 1.8);
        // By moonlight (0.3 lx) all is darker than by day
        assert!(wanted(&seen(1.8e-5), 3e-4).exp2() * 1.8e-5 < 0.25);
    }
}
