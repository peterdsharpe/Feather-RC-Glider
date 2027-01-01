//! The forces made visible: arrows where they act, the load along the span as a curtain of lines, and what the air does to the surface as colors on it.

use flight::airplane::{Seen, SeenStrip, Wall, HALF, PANEL, STATIONS, STRIPS, WING};
use flight::Airplane;
use glam::DVec3;
use render::scene::{Form, Line, Paint};

use crate::shown::{arrow, DRAG, LIFT, THRUST, WEIGHT};

/// Linear: what the wakes take.
const INDUCED: [f32; 3] = [0.62, 0.36, 1.0];

/// Meters to a newton, and for the small ones, drag and thrust.
const LONG: f64 = 1.0;
const LONGER: f64 = 10.0;
/// How high the curtains get at the most [m], and how long a piece of them stands for the number on the card [m].
const HIGH: f64 = 0.34;
pub const PIECE: f64 = 0.1;

/// Scales of colors by their places, 0 to 1 (sRGB), told apart without red from green too. Of the pressure, from suction to push.
const PRESSURE: [(f64, [u8; 3]); 7] = [(0.0, [8, 29, 110]), (0.17, [28, 86, 190]), (0.34, [96, 165, 230]), (0.5, [238, 238, 232]), (0.66, [250, 178, 92]), (0.83, [222, 98, 20]), (1.0, [127, 34, 4])];
/// Of the friction, from a quarter of the scale the other way round over none to all of it.
const SHEAR: [(f64, [u8; 3]); 8] = [(0.0, [232, 30, 150]), (0.185, [240, 130, 195]), (0.2, [16, 24, 62]), (0.3, [22, 62, 120]), (0.45, [20, 120, 140]), (0.62, [48, 176, 130]), (0.8, [170, 220, 90]), (1.0, [255, 244, 150])];
/// Of the separation: with flow on it, and without, in the color of what runs the other way round.
const STALL: [(f64, [u8; 3]); 4] = [(0.0, [138, 160, 178]), (0.35, [138, 160, 178]), (0.65, [232, 30, 150]), (1.0, [232, 30, 150])];
/// What the friction's scale shows of the other way round.
const BACK: f64 = 0.25;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub enum Along {
    #[default]
    None,
    Lift,
    Profile,
    Induced,
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub enum Surface {
    #[default]
    None,
    Pressure,
    Shear,
    Stall,
}

/// A scale of 1, 2 or 5 and its tens, that goes to another only when what it shows, over some seconds, has left it; and goes there gently.
#[derive(Clone, Copy, Default)]
struct Scale {
    seen: f64,
    round: f64,
    now: f64,
}

impl Scale {
    fn follow(&mut self, value: f64, dt: f64) -> f64 {
        let value = value.max(1e-9);
        if self.round == 0.0 {
            self.seen = value;
        }
        self.seen += (value - self.seen) * (1.0 - (-dt / if value > self.seen { 0.5 } else { 2.0 }).exp());
        if self.seen > self.round || self.seen < 0.3 * self.round {
            let least = 1.15 * self.seen;
            let tens = 10f64.powf(least.log10().floor());
            self.round = [1.0, 2.0, 5.0, 10.0].map(|k| k * tens).into_iter().find(|&r| r >= least).unwrap_or(10.0 * tens);
        }
        if self.now == 0.0 {
            self.now = self.round;
        }
        self.now *= (self.round / self.now).powf(1.0 - (-dt / 0.3).exp());
        self.now
    }
}

#[derive(Default)]
pub struct Forces {
    pub along: Along,
    pub surface: Surface,
    /// Of the curtains, a scale for each of what they can show; of the pressure and the friction.
    curtains: [Scale; 3],
    walls: [Scale; 2],
    /// The last picture's lines, for how they have moved.
    before: Vec<DVec3>,
    /// How far behind the center of gravity the neutral point is [m, of the chord], at each of `SPEEDS`; sought one at a picture.
    neutral: Vec<(f64, f64)>,
    told: Option<Told>,
}

struct Told {
    seen: Seen,
    margin: f64,
}

/// Indicated [m/s]: from the stall to where the wing's twist has taken most of the margin that it takes.
const SPEEDS: [f64; 7] = [2.3, 2.6, 3.0, 3.5, 4.1, 4.8, 5.5];

impl Forces {
    /// Called again after a pause, a launch or a jump: nothing of the last picture counts.
    pub fn forget(&mut self) {
        *self = Self { along: self.along, surface: self.surface, neutral: std::mem::take(&mut self.neutral), ..Default::default() };
    }

    /// The lines of this moment. `speed`: indicated [m/s]; `eye`: where they are seen from; `dt`: since the last picture, 0 if time stands still.
    pub fn lines(&mut self, airplane: &Airplane, speed: f64, eye: DVec3, dt: f64) -> Vec<Line> {
        let seen = airplane.seen();
        if let Some(&speed) = SPEEDS.get(self.neutral.len()) {
            let last = self.neutral.last().copied().unwrap_or_default();
            self.neutral.push(Airplane::neutral(speed).unwrap_or(last));
        }
        let (behind, margin) = self.neutral_at(speed);
        let mut lines = vec![];
        self.curtain(&mut lines, &seen, dt);
        let here = airplane.pose().position;
        let size = |at: DVec3| 1.0 + 0.6 * (1.0 - ((at - eye).length() / 6.0).min(1.0)) as f32;
        let over = lines.len();
        arrow(&mut lines, here, seen.weight.force * LONG, WEIGHT, 3.5, 0.95, DVec3::ZERO);
        for lift in &seen.lifts {
            arrow(&mut lines, lift.at, lift.force * LONG, LIFT, 3.5, 0.95, DVec3::ZERO);
        }
        arrow(&mut lines, seen.drag.at, seen.drag.force * LONGER, DRAG, 3.5, 0.95, DVec3::ZERO);
        arrow(&mut lines, seen.thrust.at, seen.thrust.force * LONGER, THRUST, 3.5, 0.95, DVec3::ZERO);
        lines[over..].iter_mut().for_each(|l| l.form = Form::Over);
        let mark = |at: DVec3, width: f32, form: Form| Line { from: at, to: at, color: [1.0; 3], width: [width * size(at); 2], opacity: [1.0; 2], moved: DVec3::ZERO, form };
        lines.push(mark(here - airplane.pose().attitude * DVec3::X * behind, 11.0, Form::Neutral));
        lines.push(mark(here, 15.0, Form::Center));
        let middles: Vec<DVec3> = lines.iter().map(|l| (l.from + l.to) / 2.0).collect();
        if middles.len() == self.before.len() {
            for (line, (now, before)) in lines.iter_mut().zip(middles.iter().zip(&self.before)) {
                line.moved = *now - *before;
            }
        }
        self.before = middles;
        self.told = Some(Told { seen, margin });
        lines
    }

    fn neutral_at(&self, speed: f64) -> (f64, f64) {
        let n = self.neutral.len();
        let k = SPEEDS[..n].partition_point(|&s| s <= speed).clamp(1, (n - 1).max(1)) - 1;
        let (a, b) = (self.neutral[k], self.neutral[(k + 1).min(n - 1)]);
        let f = ((speed - SPEEDS[k]) / (SPEEDS[k + 1] - SPEEDS[k])).clamp(0.0, 1.0);
        (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1))
    }

    /// The load for each meter of the wing, the tail's panels and the body, as thin lines from it with their ends joined: lift from a quarter of the chord the way that it pushes, drag from
    /// the rear edge with the flow, and the body's from it downward.
    fn curtain(&mut self, lines: &mut Vec<Line>, seen: &Seen, dt: f64) {
        let (which, color, kind): (_, _, fn(&SeenStrip) -> f64) = match self.along {
            Along::None => return,
            Along::Lift => (0, LIFT, |s| s.lift.length()),
            Along::Profile => (1, DRAG, |s| s.profile),
            Along::Induced => (2, INDUCED, |s| s.induced.abs()),
        };
        let most = seen.strips[..WING].iter().map(kind).fold(0.0, f64::max);
        let each = PIECE / self.curtains[which].follow(most * PIECE / HIGH, dt); // [m per N/m]
        let along = self.along;
        // What a strip's line starts from, and where it goes
        let of = |s: &SeenStrip| match along {
            Along::Lift => (s.at, s.lift * each),
            Along::Profile => (s.rear, seen.way * -s.profile * each),
            _ => (s.rear, seen.way * -s.induced * each),
        };
        let none = DVec3::ZERO;
        let mut draw = |points: &[(DVec3, DVec3)], steps: usize| {
            let mut last = None;
            for (k, w) in points.windows(2).enumerate() {
                let (a, d) = (points[k.saturating_sub(1)].1, points[(k + 2).min(points.len() - 1)].1);
                for step in 0..steps + (k + 2 == points.len()) as usize {
                    let t = step as f64 / steps as f64;
                    let base = w[0].0.lerp(w[1].0, t);
                    // Through the strips' own values, rounded between them (Catmull and Rom)
                    let (b, c) = (w[0].1, w[1].1);
                    let tip = base + b + (c - a + (a * 2.0 - b * 5.0 + c * 4.0 - d + (b * 3.0 - c * 3.0 + d - a) * t) * t) * 0.5 * t;
                    lines.push(Line { from: base, to: tip, color, width: [1.3; 2], opacity: [0.35, 0.7], moved: none, form: Form::World });
                    if let Some(last) = last.replace(tip) {
                        lines.push(Line { from: last, to: tip, color, width: [3.0; 2], opacity: [0.95; 2], moved: none, form: Form::World });
                    }
                }
            }
        };
        // The wing ends a quarter of a strip beyond its last one, with no load; the tail's panels too, and begin at the boom
        for (range, rooted) in [(0..WING, None), (WING..WING + PANEL, Some(WING + PANEL - 1)), (WING + PANEL..STRIPS, Some(WING + PANEL))] {
            let tip = |i: usize| (of(&seen.strips[i]).0 + seen.strips[i].outward * 0.75 * seen.strips[i].width, none);
            let mut points: Vec<_> = range.clone().map(|i| of(&seen.strips[i])).collect();
            if Some(range.start) != rooted {
                points.insert(0, tip(range.start));
            }
            if Some(range.end - 1) != rooted {
                points.push(tip(range.end - 1));
            }
            if let Some(i) = rooted {
                let (base, load) = of(&seen.strips[i]);
                let root = (base - seen.strips[i].outward * 0.5 * seen.strips[i].width, load);
                if i == range.start { points.insert(0, root) } else { points.push(root) }
            }
            draw(&points, if range.start < WING { 4 } else { 3 });
        }
        // The body's stretches, each with one load over all of it; its drag downward, as it lies along the flow itself
        if along != Along::Induced {
            let mut points = vec![];
            for s in &seen.body {
                let load = if along == Along::Lift { s.lift } else { seen.up * -s.drag } * each;
                let n = (s.ends[0].distance(s.ends[1]) / 0.03).ceil().max(1.0) as usize;
                points.extend((0..=n).map(|k| (s.ends[0].lerp(s.ends[1], k as f64 / n as f64), load)));
            }
            draw(&points, 1);
        }
    }

    /// The surface's colors of this moment; None if none are asked for, or their tables are not there.
    pub fn paint(&mut self, airplane: &Airplane, dt: f64) -> Option<Paint> {
        let pressure = self.told.as_ref()?.seen.pressure;
        let byte = |at: f32| (at.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let (texels, scale): (Vec<u8>, _) = match self.surface {
            Surface::None => return None,
            Surface::Pressure => {
                let full = self.walls[0].follow(1.1 * pressure, dt) as f32;
                (airplane.wall(Wall::Pressure)?.into_iter().map(|p| byte(0.5 + 0.5 * p / full)).collect(), ramp(&PRESSURE))
            }
            Surface::Shear => {
                let full = self.walls[1].follow(0.006 * pressure, dt) as f32;
                (airplane.wall(Wall::Shear)?.into_iter().map(|p| byte((p / full + BACK as f32) / (1.0 + BACK as f32))).collect(), ramp(&SHEAR))
            }
            Surface::Stall => {
                let strips = &self.told.as_ref()?.seen.strips;
                // The flight's share alone is some fifth in a good glide, by where its lift falls short of the steepest: up to half, it counts only where the air rubs no longer
                let off = |(k, rubs): (usize, f32)| {
                    let (at, Some(s)) = (k % (2 * STATIONS), strips.get(k / (2 * STATIONS))) else { return 0 }; // The body
                    let x = (at % STATIONS) as f64 + 0.5; // The flow leaves from behind: what is ahead of its place still has it
                    let off = (x - (1.0 - s.separated) * STATIONS as f64 + 0.5).clamp(0.0, 1.0) * (2.0 - rubs as f64 / (0.0007 * pressure)).max((s.separated - 0.45) / 0.15).clamp(0.0, 1.0);
                    byte(if (at < STATIONS) == s.upper { off as f32 } else { 0.0 })
                };
                (airplane.wall(Wall::Shear)?.into_iter().enumerate().map(off).collect(), ramp(&STALL))
            }
        };
        let plan = airplane.plan();
        Some(Paint { texels, scale, plan: plan.chords, reach: plan.reach, tail: plan.tail })
    }

    /// For the page's card, as JSON: forces [N], the margin over the mean chord, and the scales with their colors.
    pub fn told(&self) -> String {
        let Some(Told { seen, margin }) = &self.told else { return "null".into() };
        let lifts = seen.lifts.map(|l| l.force.dot(seen.up));
        let curtain = match self.along {
            Along::None => None,
            along => Some(self.curtains[along as usize - 1].round),
        };
        let css = |stops: &[(f64, [u8; 3])]| stops.iter().map(|(at, [r, g, b])| format!("rgb({r} {g} {b}) {:.1}%", 100.0 * at)).collect::<Vec<_>>().join(", ");
        let wall = match self.surface {
            Surface::None => None,
            Surface::Pressure => Some((-self.walls[0].round, self.walls[0].round, css(&PRESSURE))),
            Surface::Shear => Some((-BACK * self.walls[1].round, self.walls[1].round, css(&SHEAR))),
            Surface::Stall => Some((0.0, 1.0, css(&STALL))),
        };
        let stalled = [0, HALF].map(|k| seen.strips[k..k + HALF].iter().map(|s| s.separated).fold(0.0, f64::max));
        serde_json::json!({ "lifts": lifts, "drags": seen.drags, "thrust": seen.thrust.force.length(), "weight": seen.weight.force.length(), "margin": margin, "curtain": curtain, "wall": wall,
            "stalled": stalled }).to_string()
    }
}

/// A scale's colors at 256 places.
fn ramp(stops: &[(f64, [u8; 3])]) -> [[u8; 4]; 256] {
    std::array::from_fn(|i| {
        let at = i as f64 / 255.0;
        let k = stops.partition_point(|s| s.0 <= at).clamp(1, stops.len() - 1);
        let (a, b) = (stops[k - 1], stops[k]);
        let f = ((at - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
        let [r, g, b] = std::array::from_fn(|c| (a.1[c] as f64 + f * (b.1[c] as f64 - a.1[c] as f64)).round() as u8);
        [r, g, b, 255]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_is_round_and_does_not_pump() {
        let mut scale = Scale::default();
        let mut rounds = vec![];
        for i in 0..3600 {
            let t = i as f64 / 60.0;
            let value = if t < 30.0 { 3.4 + 1.2 * (5.0 * t).sin() } else { 14.0 }; // Gusts, then a dive
            scale.follow(value, 1.0 / 60.0);
            if rounds.last() != Some(&scale.round) {
                rounds.push(scale.round);
            }
        }
        assert_eq!(rounds, [5.0, 10.0, 20.0]);
        assert!((scale.now - 20.0).abs() < 1e-3);
    }

    #[test]
    fn colors_go_from_end_to_end() {
        for stops in [&PRESSURE[..], &SHEAR, &STALL] {
            let colors = ramp(stops);
            assert_eq!(colors[0][..3], stops[0].1);
            assert_eq!(colors[255][..3], stops[stops.len() - 1].1);
        }
        assert!(ramp(&PRESSURE)[128][..3].iter().all(|&c| c > 228)); // No pressure: white
    }
}
