//! The air and the flight made visible, as lines in the world: how it moves, and the trail. The forces: forces.rs.

use flight::{Air, Ground, Pose};
use glam::DVec3;
use render::scene::{Form, Line};

/// Linear colors: rising or gaining, sinking or losing, lift, weight, drag, thrust.
const RISE: [f32; 3] = [1.0, 0.36, 0.02];
const SINK: [f32; 3] = [0.05, 0.5, 1.0];
/// Of air that only drifts.
const PALE: [f32; 3] = [0.85, 0.95, 1.1];
pub const LIFT: [f32; 3] = [0.25, 0.85, 0.35];
pub const WEIGHT: [f32; 3] = [0.9, 0.9, 0.9];
pub const DRAG: [f32; 3] = [1.0, 0.16, 0.1];
pub const THRUST: [f32; 3] = [1.0, 0.72, 0.1];

/// How far from the airplane the air is shown [m]: sideways, up and down.
const REACH: [f64; 2] = [42.0, 16.0];
const BITS: usize = 1600;
/// How long a bit of air is followed [s]; and how often its way is marked [s], of which its streak shows the last marks.
const LIFE: f64 = 6.0;
const MARK: f64 = 0.5;
const MARKS: usize = 4;

#[derive(Clone, Copy)]
struct Bit {
    at: DVec3,
    /// The air there when it was last asked, every tenth picture: over so wide a space each asking takes 10 us [m/s].
    v: DVec3,
    age: f64,
    /// Where it was, the latest first, and since when.
    way: [DVec3; MARKS],
    since: f64,
}

#[derive(Default)]
pub struct Shown {
    pub air: bool,
    pub forces: bool,
    pub trail: bool,
    /// A ring to land in: x, y, radius [m].
    pub ring: [f64; 3],
    bits: Vec<Bit>,
    /// Where the airplane was [m], and the rate of its energy there [m/s], ten times a second.
    path: Vec<(DVec3, f32)>,
    seed: u64,
    turn: usize,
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
    pub fn lines(&mut self, pose: &Pose, eye: DVec3, air: &dyn Air, ground: &dyn Ground, time: f64, dt: f64) -> Vec<Line> {
        let mut lines = vec![];
        let here = pose.position;
        if self.trail {
            let n = self.path.len();
            for (i, w) in self.path.windows(2).enumerate() {
                let new = (i as f32 / n as f32).powf(0.7);
                let clear = |p: DVec3| 0.75 * new * (((p - eye).length() - 3.0) / 6.0).clamp(0.0, 1.0) as f32; // Not in the eyes of who follows it
                lines.push(Line { from: w[0].0, to: w[1].0, color: gain(w[1].1, 0.5), width: [2.2; 2], opacity: [clear(w[0].0), clear(w[1].0)], moved: DVec3::ZERO, form: Form::World });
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
                lines.extend((0..48).map(|k| Line { from: at(k, r), to: at(k + 1, r), color: RISE, width: [3.5; 2], opacity: [0.9; 2], moved: DVec3::ZERO, form: Form::World }));
            }
        }
        if self.air {
            self.streaks(&mut lines, here, eye, air, ground, time, dt);
        } else {
            self.bits.clear();
        }
        lines
    }

    /// Bits of air that go with it, each with its way of the last two seconds behind it, thicker toward its head: orange where it rises, blue where it sinks, and pale where
    /// it only drifts. There are more of them near the airplane, and where the air goes up or down, so that a thermal shows from afar.
    #[allow(clippy::too_many_arguments)]
    fn streaks(&mut self, lines: &mut Vec<Line>, here: DVec3, eye: DVec3, air: &dyn Air, ground: &dyn Ground, time: f64, dt: f64) {
        while self.bits.len() < BITS {
            let age = self.random() * LIFE;
            self.bits.push(Bit { at: DVec3::splat(f64::MAX), v: DVec3::ZERO, age, way: [DVec3::ZERO; MARKS], since: 0.0 });
        }
        let dt = dt.min(0.1);
        self.turn = (self.turn + 1) % 10;
        for i in 0..BITS {
            let mut b = self.bits[i];
            let off = b.at - here;
            if b.age > LIFE || off.truncate().length() > REACH[0] || off.z.abs() > REACH[1] {
                // Of three places the one where the air goes up or down the most, most of the time
                let mut best = -1.0;
                for _ in 0..3 {
                    let (far, (s, c)) = (REACH[0] * self.random().powf(0.75), (self.random() * std::f64::consts::TAU).sin_cos());
                    let at = (here + DVec3::new(far * s, far * c, 0.0)).truncate();
                    // Between the grass, or so far under it, and so far over it; most of them near its height
                    let (low, up) = ((ground.height(at.x, at.y) + 0.3 - here.z).max(-REACH[1]), 2.0 * self.random() - 1.0);
                    let at = at.extend(here.z + up.abs().powf(1.5) * if up < 0.0 { low } else { REACH[1] });
                    let v = air.drift(at, time);
                    let weight = (0.15 + (v.z.abs() / 0.5).min(1.0)) * self.random();
                    if weight > best {
                        (best, b.at, b.v) = (weight, at, v);
                    }
                }
                b.age = if b.age > LIFE { 0.0 } else { b.age };
                (b.way, b.since) = (std::array::from_fn(|k| b.at - b.v * MARK * (k + 1) as f64), MARK);
            } else if i % 10 == self.turn {
                b.v = air.drift(b.at, time);
            }
            b.at += b.v * dt;
            b.age += dt;
            b.since += dt;
            if b.since >= MARK {
                b.way.rotate_right(1);
                (b.way[0], b.since) = (b.at, b.since % MARK);
            }
            self.bits[i] = b;
            let near = 1.0 - ((b.at - here).truncate().length() / REACH[0]).min(1.0);
            let clear = (((b.at - eye).length() - 1.5) / 4.0).clamp(0.0, 1.0); // Not in the eyes of who looks
            let shown = (std::f64::consts::PI * (b.age / LIFE).min(1.0)).sin() * near.sqrt() * clear * (0.85 + 0.5 * b.v.z.abs()).min(1.0);
            let color = tint(PALE, b.v.z as f32, 0.3);
            // Its marks move on along its way as its head does, so that the streak keeps its length
            let back = (b.since / MARK).min(1.0);
            let place = |k: usize| if k == 0 { b.at } else if k < MARKS { b.way[k - 1] } else { b.way[k - 2].lerp(b.way[k - 1], 1.0 - back) };
            let strong = |k: usize| (shown * (1.0 - (k as f64 / MARKS as f64).powi(2))) as f32;
            let wide = |k: usize| 5.4 - 4.2 * k as f32 / MARKS as f32;
            for k in 0..MARKS {
                lines.push(Line { from: place(k + 1), to: place(k), color, width: [wide(k + 1), wide(k)], opacity: [strong(k + 1), strong(k)], moved: if k == 0 { b.v * dt } else { DVec3::ZERO }, form: Form::World });
            }
        }
    }
}

/// From sinking through white to rising, whole at `full`.
fn gain(rate: f32, full: f32) -> [f32; 3] {
    tint([0.8; 3], rate, full)
}
fn tint(calm: [f32; 3], rate: f32, full: f32) -> [f32; 3] {
    let k = (rate / full).clamp(-1.0, 1.0);
    let to = if k > 0.0 { RISE } else { SINK };
    std::array::from_fn(|i| calm[i] + (to[i] - calm[i]) * k.abs())
}

pub fn arrow(lines: &mut Vec<Line>, from: DVec3, along: DVec3, color: [f32; 3], width: f32, opacity: f32, moved: DVec3) {
    let length = along.length();
    if length < 0.02 {
        return;
    }
    let head = from + along * (1.0 - (0.09 / length).clamp(0.12, 0.4));
    lines.push(Line { from, to: head, color, width: [width; 2], opacity: [opacity; 2], moved, form: Form::World });
    lines.push(Line { from: head, to: from + along, color, width: [width * 3.6, 0.2], opacity: [opacity; 2], moved, form: Form::World });
}
