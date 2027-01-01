//! Where the airplane touches: grass, hard ground, water, trees, roofs.
//!
//! Each point that can touch is a spring and a damper against the surface, and a spring along it that holds until the grip is spent (Cundall and Strack,
//! 1979). All of them push as they will half a step on, by the mass that the point moves, so that a light tip on hard ground stays calm.

use glam::DVec3;
use std::sync::Arc;

use super::forces::{Loads, Motion, moved};
use super::matrix::{Matrix, times};
use super::shape::{HALF, PANEL, Piece, STEP, Shape, WAYS, WING};
use crate::{Ground, Surface};

/// Something that broke, at which load over which limit [N m, or N].
#[derive(Clone, Copy, Debug)]
pub struct Damage {
    pub part: &'static str,
    /// Where on the half-span [0 to 1].
    pub place: f64,
    pub load: f64,
    pub limit: f64,
    pub time: f64,
}

struct Point {
    piece: Piece,
    arm: DVec3,
    /// The airplane's own give there [N/m].
    stiffness: f64,
}

/// What a surface does to a point: its spring [N/m], its damping over the critical, its grip, how high the grass stands on it [m] and how it holds a thing
/// that moves through it [N per m of depth].
struct Bed {
    spring: f64,
    damping: f64,
    grip: f64,
    grass: f64,
    stems: f64,
}

/// Judged: turf gives under a thumb by some millimetres at 5 N; a mown meadow drags on a wing tip with some tenths of a newton, tall grass stops it.
fn bed(surface: Surface) -> Bed {
    match surface {
        Surface::Grass => Bed { spring: 900.0, damping: 0.6, grip: 0.5, grass: 0.06, stems: 3.0 },
        Surface::LongGrass => Bed { spring: 900.0, damping: 0.6, grip: 0.5, grass: 0.4, stems: 6.0 },
        Surface::Forest => Bed { spring: 700.0, damping: 0.8, grip: 0.6, grass: 0.15, stems: 5.0 },
        Surface::Gravel => Bed { spring: 4000.0, damping: 0.3, grip: 0.5, grass: 0.0, stems: 0.0 },
        Surface::Asphalt | Surface::Rock | Surface::Roof => Bed { spring: 6000.0, damping: 0.2, grip: 0.45, grass: 0.0, stems: 0.0 },
        Surface::Water => Bed { spring: 25.0, damping: 0.5, grip: 0.0, grass: 0.0, stems: 0.0 },
    }
}

/// Of a point in water [m^2]: a hand's breadth of film or pod.
const WET: f64 = 25e-4;
/// A tree's crown holds each point that it caught by its twigs: a spring [N/m] to where it came in, up to a force [N].
const TWIGS: (f64, f64) = (25.0, 0.8);

#[derive(Clone)]
pub struct Touches {
    points: Arc<Vec<Point>>,
    /// Where each point last held, world axes, and how far it can stretch before it slips [m]; of a point that touches.
    held: Vec<Option<DVec3>>,
    slack: Vec<f64>,
    touching: Vec<bool>,
    /// What pushes on the wing's points now [N], body axes, and the strips that they are on.
    on_wing: [(usize, DVec3); 12],
    near: bool,
}

/// Which strip the wing's `i`th point is on: the tips' edges, then those further in (`Touches::new`).
fn strip_of(i: usize) -> usize {
    let n = [HALF / 3, 2 * HALF / 3][i.saturating_sub(4) / 4 % 2];
    if i < 4 { [0, WING - 1][i / 2] } else { [HALF - 1 - n, HALF + n][i / 2 % 2] }
}

impl Touches {
    pub fn new(shape: &Shape) -> Self {
        let mut points = vec![];
        let mut wing = |i: usize, arm: DVec3| points.push(Point { piece: shape.strips[i].piece.clone(), arm, stiffness: 1500.0 });
        for (i, side) in [(0, -1.0), (WING - 1, 1.0)] {
            let s = &shape.strips[i];
            let out = s.axis * side * 0.75 * s.width;
            wing(i, out + s.forward * s.edge);
            wing(i, out + s.forward * (s.edge - s.chord));
        }
        for n in [HALF / 3, 2 * HALF / 3] {
            for i in [HALF - 1 - n, HALF + n] {
                let s = &shape.strips[i];
                wing(i, s.forward * s.edge);
                wing(i, s.forward * (s.edge - s.chord));
            }
        }
        for (i, side) in [(WING, -1.0), (WING + 2 * PANEL - 1, 1.0)] {
            let s = &shape.strips[i];
            points.push(Point { piece: s.piece.clone(), arm: s.axis * side * 0.75 * s.width, stiffness: 800.0 });
        }
        for c in &shape.tables.header.contacts {
            let at = shape.body(c.at.into());
            let piece = if c.kind == "tail" { shape.tail_piece.clone() } else { Piece { at, modes: vec![] } };
            points.push(Point { arm: at - piece.at, piece, stiffness: if c.kind == "nose" { 4000.0 } else { 2500.0 } });
        }
        let n = points.len();
        Self { points: Arc::new(points), held: vec![None; n], slack: vec![0.0; n], touching: vec![false; n], on_wing: std::array::from_fn(|i| (strip_of(i), DVec3::ZERO)), near: true }
    }

    /// Whether anything to touch is near: looked at now and then, as a height costs time.
    pub fn near(&mut self, m: &Motion, ground: &dyn Ground) {
        let reach = 1.0 + 0.05 * m.velocity.length();
        let places = [DVec3::ZERO, DVec3::Y * 0.7, -DVec3::Y * 0.7, DVec3::X * reach].map(|p| m.position + m.attitude * p);
        self.near = places.iter().any(|p| p.z - ground.height(p.x, p.y) - ground.obstacle(p.x, p.y) < reach);
    }

    pub fn push(&mut self, shape: &Shape, m: &Motion, ground: &dyn Ground, inverse: &Matrix<WAYS>, out: &mut Loads) {
        self.touching.fill(false);
        self.on_wing.iter_mut().for_each(|w| w.1 = DVec3::ZERO);
        if !self.near {
            return;
        }
        let to_body = m.attitude.inverse();
        for (i, point) in self.points.clone().iter().enumerate() {
            let (at, turn, velocity, rates) = moved(&point.piece, m);
            let arm = point.arm + turn.cross(point.arm);
            let p = m.position + m.attitude * (at + arm);
            let (height, obstacle) = (ground.height(p.x, p.y), ground.obstacle(p.x, p.y));
            let surface = ground.surface(p.x, p.y);
            let above = p.z - height;
            let bed = bed(surface);
            if above > obstacle.max(bed.grass) {
                continue;
            }
            self.touching[i] = true;
            let v = m.velocity + m.attitude * (m.rates.cross(at + arm) + velocity + rates.cross(arm));
            let held = self.held[i].unwrap_or(p);
            // What a push along `way` moves there, for the implicit springs: the velocity per impulse
            let lightness = |way: DVec3| {
                let w = to_body * way;
                let mut push = Loads::default().ways;
                let about = (at + arm).cross(w);
                for k in 0..3 {
                    push[k] = w[k];
                    push[3 + k] = about[k];
                }
                for mode in &point.piece.modes {
                    push[6 + mode.way] += (mode.shift + mode.turn.cross(arm)).dot(w);
                }
                times(inverse, &push).iter().zip(&push).map(|(a, b)| a * b).sum::<f64>()
            };
            let mut force = DVec3::ZERO;
            if obstacle > 0.0 && above > 0.0 {
                if surface == Surface::Roof {
                    // From above it is a floor; from the side, a wall that holds what runs into it
                    let depth = obstacle - above;
                    let way = if depth < 0.15 - v.z.min(0.0) * 0.05 { DVec3::Z } else { (held - p).with_z(0.0).try_normalize().unwrap_or(-v.with_z(0.0).normalize_or(DVec3::X)) };
                    let into = if way == DVec3::Z { depth } else { (held - p).with_z(0.0).length() };
                    force += self.press(i, point.stiffness, &bed, into, way, v, held - p, &lightness);
                } else {
                    let w = lightness(DVec3::Z);
                    let (spring, most) = TWIGS;
                    let pull = ((held - p) * spring - v * (STEP * spring + 0.5)) / (1.0 + w * STEP * (0.5 + STEP * spring));
                    self.slack[i] = most / spring;
                    force += pull.clamp_length_max(most);
                }
            } else if surface == Surface::Water {
                let drag = 0.5 * 1000.0 * WET * v.length() * (-above / 0.02).clamp(0.0, 1.0);
                force += (DVec3::Z * (bed.spring * -above) - v * drag) / (1.0 + lightness(v.normalize_or(DVec3::Z)) * STEP * drag);
                self.slack[i] = 0.0;
            } else {
                // Through the grass: its stems yield, so that they hold about as hard whatever the speed
                if bed.grass > 0.0 {
                    let deep = (bed.grass - above).min(bed.grass);
                    let hold = bed.stems * deep / (v.length() + 0.2);
                    force -= v * hold / (1.0 + lightness(v.normalize_or(DVec3::Z)) * STEP * hold);
                }
                if above < 0.0 {
                    let normal = ground.normal(p.x, p.y);
                    force += self.press(i, point.stiffness, &bed, -above * normal.z, normal, v, held - p, &lightness);
                }
            }
            out.push(&point.piece, at, arm, to_body * force, DVec3::ZERO);
            if let Some((strip, push)) = self.on_wing.get_mut(i) {
                *push = to_body * force;
                out.normal[*strip] += push.dot(shape.strips[*strip].up);
            }
        }
    }

    /// What the ground does to a strip of the wing along its chord and span [N], body axes: what is normal to it is in the strip's own load.
    pub fn on_strip(&self, strip: usize, up: DVec3) -> DVec3 {
        self.on_wing.iter().filter(|w| w.0 == strip).map(|w| w.1 - up * w.1.dot(up)).sum()
    }

    /// A surface's push, `into` it along its normal, and its hold along it.
    #[allow(clippy::too_many_arguments)]
    fn press(&mut self, i: usize, own: f64, bed: &Bed, into: f64, normal: DVec3, v: DVec3, back: DVec3, lightness: &impl Fn(DVec3) -> f64) -> DVec3 {
        let spring = own * bed.spring / (own + bed.spring);
        let w = lightness(normal);
        let damping = 2.0 * bed.damping * (spring / w).sqrt();
        let out = v.dot(normal);
        let push = ((spring * (into - STEP * out) - damping * out) / (1.0 + w * STEP * (damping + STEP * spring))).max(0.0);
        let most = bed.grip * push;
        self.slack[i] = most / (spring / 2.0);
        let along = v - normal * out;
        let back = back - normal * back.dot(normal);
        let way = along.try_normalize().unwrap_or(DVec3::X);
        let w = lightness(way);
        let damping = 2.0 * 0.7 * (spring / 2.0 / w).sqrt();
        let hold = (back * (spring / 2.0) - along * (STEP * spring / 2.0 + damping)) / (1.0 + w * STEP * (damping + STEP * spring / 2.0));
        normal * push + hold.clamp_length_max(most)
    }

    /// After a step: where each point that touches holds now.
    pub fn settle(&mut self, m: &Motion) {
        for (i, point) in self.points.clone().iter().enumerate() {
            if !self.touching[i] {
                self.held[i] = None;
                continue;
            }
            let (at, turn, _, _) = moved(&point.piece, m);
            let p = m.position + m.attitude * (at + point.arm + turn.cross(point.arm));
            let held = self.held[i].unwrap_or(p);
            self.held[i] = Some(p + (held - p).clamp_length_max(self.slack[i]));
        }
    }

    /// Whether it lies on the ground.
    pub fn resting(&self, m: &Motion) -> bool {
        self.touching.iter().any(|t| *t) && m.velocity.length() < 0.5
    }
}
