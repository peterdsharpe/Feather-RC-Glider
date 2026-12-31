//! The air and the flight made visible, as lines in the world: what rises and sinks, the wind, the forces, the trail.

use flight::{Air, Ground, Pose, Telemetry};
use glam::DVec3;
use render::scene::Line;

/// Linear colors: rising or gaining, sinking or losing, wind, lift, weight, drag, thrust.
const RISE: [f32; 3] = [1.0, 0.36, 0.02];
const SINK: [f32; 3] = [0.05, 0.5, 1.0];
const WIND: [f32; 3] = [0.75, 0.85, 0.95];
const LIFT: [f32; 3] = [0.25, 0.85, 0.35];
const WEIGHT: [f32; 3] = [0.9, 0.9, 0.9];
const DRAG: [f32; 3] = [1.0, 0.16, 0.1];
const THRUST: [f32; 3] = [1.0, 0.72, 0.1];

/// How far from the airplane the air is shown [m]: sideways, up and down.
const REACH: [f64; 2] = [34.0, 16.0];
const BITS: usize = 1500;
/// How long a bit of air is followed [s], and how much of its way its streak shows [s].
const LIFE: f64 = 5.0;
const STREAK: f64 = 1.5;

#[derive(Clone, Copy)]
struct Bit {
    at: DVec3,
    /// The air's, when it was last asked [m/s].
    v: DVec3,
    age: f64,
}

#[derive(Default)]
pub struct Shown {
    pub air: bool,
    pub wind: bool,
    pub forces: bool,
    pub trail: bool,
    /// A ring to land in: x, y, radius [m].
    pub ring: [f64; 3],
    bits: Vec<Bit>,
    /// Pictures so far.
    turn: usize,
    /// Where the airplane was [m], and the rate of its energy there [m/s], ten times a second.
    path: Vec<(DVec3, f32)>,
    seed: u64,
}

impl Shown {
    fn random(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.seed >> 33) as f64 / (1u64 << 31) as f64
    }

    pub fn remember(&mut self, at: DVec3, rate: f32) {
        self.path.push((at, rate));
        if self.path.len() > 1200 {
            self.path.drain(..200);
        }
    }
    pub fn forget(&mut self, last: usize) {
        self.path.truncate(self.path.len().saturating_sub(last));
    }

    /// `eye`: where they are seen from.
    #[allow(clippy::too_many_arguments)]
    pub fn lines(&mut self, pose: &Pose, t: &Telemetry, eye: DVec3, air: &dyn Air, ground: &dyn Ground, time: f64, dt: f64) -> Vec<Line> {
        let mut lines = vec![];
        let here = pose.position;
        if self.trail {
            let n = self.path.len();
            for (i, w) in self.path.windows(2).enumerate() {
                let new = (i as f32 / n as f32).powf(0.7);
                let clear = |p: DVec3| 0.75 * new * (((p - eye).length() - 3.0) / 6.0).clamp(0.0, 1.0) as f32; // Not in the eyes of who follows it
                lines.push(Line { from: w[0].0, to: w[1].0, color: gain(w[1].1, 0.5), width: [2.2; 2], opacity: [clear(w[0].0), clear(w[1].0)], moved: DVec3::ZERO });
            }
        }
        let [x, y, radius] = self.ring;
        if radius > 0.0 {
            let at = |k: usize, r: f64| {
                let (s, c) = (k as f64 / 48.0 * std::f64::consts::TAU).sin_cos();
                let (x, y) = (x + r * c, y + r * s);
                DVec3::new(x, y, ground.height(x, y) + 0.35) // Over the grass
            };
            for r in [radius, radius * 0.2] {
                lines.extend((0..48).map(|k| Line { from: at(k, r), to: at(k + 1, r), color: RISE, width: [3.5; 2], opacity: [0.9; 2], moved: DVec3::ZERO }));
            }
        }
        if self.air {
            self.streaks(&mut lines, here, air, ground, time, dt);
        } else {
            self.bits.clear();
        }
        if self.wind {
            let step = 7.0;
            let middle = (here / step).round() * step;
            for i in -4..=4 {
                for j in -4..=4 {
                    let p = DVec3::new(middle.x + i as f64 * step, middle.y + j as f64 * step, here.z);
                    if p.z > ground.height(p.x, p.y) + 0.2 {
                        let fade = 1.0 - ((p - here).length() / (4.6 * step)) as f32;
                        arrow(&mut lines, p, air.drift(p, time), WIND, 3.0, fade.max(0.0).sqrt(), DVec3::ZERO);
                    }
                }
            }
        }
        if self.forces && t.phase > 0.0 {
            let nose = pose.attitude * DVec3::X;
            let through = DVec3::new((t.vx - t.wind_x) as f64, (t.vy - t.wind_y) as f64, (t.vz - t.wind_z) as f64).normalize_or(nose);
            let right = pose.attitude * DVec3::Y;
            let moved = DVec3::new(t.vx as f64, t.vy as f64, t.vz as f64) * dt;
            let up = right.cross(through).normalize_or(DVec3::Z) * -1.0;
            let up = if up.dot(pose.attitude * -DVec3::Z) < 0.0 { -up } else { up };
            // A metre to a newton; drag and thrust, a tenth as large, ten times that
            arrow(&mut lines, here, up * t.lift as f64, LIFT, 4.0, 0.95, moved);
            arrow(&mut lines, here, -DVec3::Z * t.weight as f64, WEIGHT, 4.0, 0.95, moved);
            arrow(&mut lines, here, through * -10.0 * t.drag as f64, DRAG, 4.0, 0.95, moved);
            arrow(&mut lines, here, nose * 10.0 * t.thrust as f64, THRUST, 4.0, 0.95, moved);
        }
        lines
    }

    /// Bits of air that drift with it, each with the way of its last second and a half behind it: orange where it rises, blue where it sinks.
    fn streaks(&mut self, lines: &mut Vec<Line>, here: DVec3, air: &dyn Air, ground: &dyn Ground, time: f64, dt: f64) {
        while self.bits.len() < BITS {
            let age = self.random() * LIFE;
            self.bits.push(Bit { at: DVec3::splat(f64::MAX), v: DVec3::ZERO, age });
        }
        let dt = dt.min(0.1);
        self.turn += 1;
        for i in 0..BITS {
            let mut b = self.bits[i];
            let off = b.at - here;
            let fresh = b.age > LIFE || off.x.abs() > REACH[0] || off.y.abs() > REACH[0] || off.z.abs() > REACH[1];
            if fresh {
                let r = [self.random(), self.random(), self.random()].map(|v| 2.0 * v - 1.0);
                b.at = here + DVec3::new(r[0] * REACH[0], r[1] * REACH[0], r[2] * REACH[1]);
                b.age = if b.age > LIFE { 0.0 } else { b.age };
                let floor = ground.height(b.at.x, b.at.y);
                if b.at.z < floor + 0.2 {
                    b.at.z = floor + 0.2 + self.random() * REACH[1];
                }
            }
            // Each asks the air at every third picture
            if fresh || (i + self.turn) % 3 == 0 {
                b.v = air.drift(b.at, time);
            }
            let v = b.v;
            b.at += v * dt;
            b.age += dt;
            self.bits[i] = b;
            let near = 1.0 - ((b.at - here).with_z(0.0).length() / REACH[0]).min(1.0);
            let shown = (std::f64::consts::PI * (b.age / LIFE).min(1.0)).sin() * near.powf(0.5).min(1.0);
            let strong = (0.25 + 1.6 * v.z.abs()).min(1.0);
            let color = gain(v.z as f32, 0.3);
            lines.push(Line { from: b.at - v * STREAK, to: b.at, color, width: [1.0, 3.6], opacity: [0.0, (shown * strong) as f32], moved: v * dt });
        }
    }
}

/// From sinking through white to rising, whole at `full`.
fn gain(rate: f32, full: f32) -> [f32; 3] {
    let k = (rate / full).clamp(-1.0, 1.0);
    let to = if k > 0.0 { RISE } else { SINK };
    std::array::from_fn(|i| 0.8 + (to[i] - 0.8) * k.abs())
}

fn arrow(lines: &mut Vec<Line>, from: DVec3, along: DVec3, color: [f32; 3], width: f32, opacity: f32, moved: DVec3) {
    let length = along.length();
    if length < 0.02 {
        return;
    }
    let head = from + along * (1.0 - (0.09 / length).clamp(0.12, 0.4));
    lines.push(Line { from, to: head, color, width: [width; 2], opacity: [opacity; 2], moved });
    lines.push(Line { from: head, to: from + along, color, width: [width * 3.6, 0.2], opacity: [opacity; 2], moved });
}
