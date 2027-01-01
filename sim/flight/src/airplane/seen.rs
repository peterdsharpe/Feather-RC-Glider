//! What the air does to the airplane now, piece by piece, for who looks at it: forces that add up to the telemetry's lift and drag, and where they act.

use glam::DVec3;

use super::forces::{bent, moved};
use super::shape::{row, STRIPS, WING};
use super::tables::interpolate;
use super::{trim, Airplane, LOOKS};
use crate::G;

/// A strip of the wing or the tail, world axes.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeenStrip {
    /// A quarter down its chord, its rear edge [m], and the way outward along the span.
    pub at: DVec3,
    pub rear: DVec3,
    pub outward: DVec3,
    pub width: f64,
    /// For each meter of span [N/m]: the force square to the way that the airplane flies, and along it the section's own drag and all the rest, which is the lift's tilt by the wakes.
    pub lift: DVec3,
    pub profile: f64,
    pub induced: f64,
    /// Of its chord, the share without flow on it, and on which side: the upper one (into the V of the tail) with lift, the lower one without.
    pub separated: f64,
    pub upper: bool,
}

/// A stretch of the pod or the boom, from its front to its rear [m], with its force for each meter [N/m].
#[derive(Clone, Copy, Debug, Default)]
pub struct SeenStretch {
    pub ends: [DVec3; 2],
    pub lift: DVec3,
    pub drag: f64,
}

/// A force [N] and the place where it acts [m], world axes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Acting {
    pub at: DVec3,
    pub force: DVec3,
}

#[derive(Clone, Debug)]
pub struct Seen {
    pub strips: [SeenStrip; STRIPS],
    pub body: Vec<SeenStretch>,
    /// What is square to the way that it flies, of the wing, the tail and the body; and the whole drag.
    pub lifts: [Acting; 3],
    pub drag: Acting,
    pub thrust: Acting,
    pub weight: Acting,
    /// The way that it flies through the air; and the way that its lift is counted along, as the telemetry's: over the airplane's back, square to that.
    pub way: DVec3,
    pub up: DVec3,
    /// By cause [N]: the wing's sections, the wing's lift, the tail, the body. They add up to the drag.
    pub drags: [f64; 4],
    /// The pressure of the air that it meets [Pa].
    pub pressure: f64,
}

/// Where the wing's, the tail's and the body's surface is at rest, geometry axes [m].
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// At 17 even places from the root to the tip: the leading edge's x and the chord of the wing, and of the tail.
    pub chords: [[f32; 4]; 17],
    /// The wing's tip, y; the body's nose, x, and its length.
    pub reach: [f32; 3],
    /// Of a tail's panel: the cosine and sine of its dihedral, its hinge's z, its span.
    pub tail: [f32; 4],
}

impl Airplane {
    pub fn plan(&self) -> Plan {
        let h = &self.shape.tables.header;
        let (w, t, x) = (&h.wing, &h.tail, &h.body.x);
        Plan {
            chords: std::array::from_fn(|k| {
                let eta = k as f64 / 16.0;
                let chord = interpolate(&t.s, &t.chord, eta * t.span) * t.incidence.cos();
                [interpolate(&w.eta, &w.x_le, eta), interpolate(&w.eta, &w.chord, eta), t.x_hinge - t.hinge_fraction * chord, chord].map(|v| v as f32)
            }),
            reach: [w.half_span * w.dihedral.cos(), x[0], x[x.len() - 1] - x[0]].map(|v| v as f32),
            tail: [t.dihedral.cos(), t.dihedral.sin(), t.z_hinge, t.span].map(|v| v as f32),
        }
    }

    /// The air that a piece takes along pushes back as it speeds up: on the mass `air` [kg per kg/m^3] that moves as `way` with the piece, body axes [N].
    fn back(&self, piece: &super::shape::Piece, arm: DVec3, way: DVec3, air: f64) -> DVec3 {
        way * (-self.density * air * row(piece, arm, way).iter().zip(&self.acceleration).map(|(r, a)| r * a).sum::<f64>())
    }

    /// What the airplane's turning adds to the drag of each strip and of the body [N], at so much airspeed. Each costs what its force does on its own way, which in a turn is
    /// not that of the center of gravity: as the nose goes round, the tail's pull down pushes it on, and the wing's lift behind the center holds it back. In a steady turn this only
    /// shares the drag out; what is left where it is not steady speeds the turning up, and is taken from either kind by its part.
    pub(super) fn drag_of_turning(&self, speed: f64) -> ([f64; STRIPS], f64) {
        let spun = &self.loads.spun;
        let parts = [spun[..WING].iter().sum::<f64>(), spun[WING..].iter().sum(), self.loads.spun_body];
        let (left, all) = (parts.iter().sum::<f64>(), parts.iter().map(|p| p.abs()).sum::<f64>().max(1e-12));
        let kept = parts.map(|p| (left * p.signum() / all - 1.0) / speed.max(0.3));
        (std::array::from_fn(|i| spun[i] * kept[(i >= WING) as usize]), parts[2] * kept[2])
    }

    pub fn seen(&self) -> Seen {
        let (s, m) = (&self.shape, &self.motion);
        let to_world = |p: DVec3| self.position + self.attitude * p;
        let through = m.attitude.inverse() * (m.velocity - self.looks[1][LOOKS - 1]);
        let way = through / through.length().max(1e-6);
        let up = (-DVec3::Z + way * way.z).normalize_or_zero();
        let square = |f: DVec3| f - way * f.dot(way);
        let (turned_strips, turned_body) = self.drag_of_turning(through.length());
        let mut out = Seen {
            strips: [SeenStrip::default(); STRIPS], body: vec![], lifts: [Acting::default(); 3], drag: Acting::default(), thrust: Acting::default(),
            weight: Acting { at: self.position, force: -DVec3::Z * s.mass * G }, way: self.attitude * way, up: self.attitude * up, drags: [0.0; 4],
            pressure: 0.5 * self.density * through.length_squared(),
        };
        // Of each of the three: its force, its moment as the places times the lift there, and the corners of the box that it fills
        let mut sums = [(DVec3::ZERO, DVec3::ZERO, [DVec3::MAX, DVec3::MIN]); 3];
        let mut dragged = DVec3::ZERO;
        let mut count = |k: usize, force: DVec3, at: DVec3, arm: DVec3, ends: [DVec3; 2]| {
            let (whole, turned, [low, high]) = &mut sums[k];
            *whole += square(force);
            *turned += at * force.dot(up) + arm;
            dragged -= at * force.dot(way);
            for e in ends {
                (*low, *high) = (low.min(e), high.max(e));
            }
        };
        for (i, strip) in s.strips.iter().enumerate() {
            let (at, turn, ..) = moved(&strip.piece, m);
            let (forward, normal) = (bent(strip.forward, turn), bent(strip.up, turn));
            let back = self.back(&strip.piece, strip.forward * strip.middle, strip.up, strip.air);
            let force = self.loads.forces[i] + back;
            let (sheet, drag) = (self.loads.sheets[i], turned_strips[i] - force.dot(way));
            let (edge, rear) = (at + forward * strip.edge, at + forward * (strip.edge - strip.chord));
            let side = if at.y < 0.0 { -1.0 } else { 1.0 };
            out.strips[i] = SeenStrip {
                at: to_world(at + forward * strip.quarter), rear: to_world(rear), outward: self.attitude * normal.cross(forward) * -side, width: strip.width, lift: self.attitude * square(force) / strip.width,
                profile: sheet / strip.width, induced: (drag - sheet) / strip.width, separated: self.loads.separated[i], upper: self.loads.normal[i] >= 0.0,
            };
            // The moment says how far forward of its piece a strip's lift acts
            let level = force.dot(normal);
            let arm = forward * (self.loads.turns[i] + strip.middle * back.dot(normal)) * if level.abs() > 1e-9 { force.dot(up) / level } else { 0.0 };
            count((i >= WING) as usize, force, at, arm, [edge, rear]);
            if i < WING {
                out.drags[0] += sheet;
                out.drags[1] += drag - sheet;
            } else {
                out.drags[2] += drag;
            }
        }
        for (k, stretch) in s.stretches.iter().enumerate() {
            let fixed = super::shape::Piece { at: stretch.at, modes: vec![] };
            let force = self.loads.stretches[k] + [DVec3::Y, DVec3::Z].map(|way| self.back(&fixed, DVec3::ZERO, way, stretch.area * stretch.length)).into_iter().sum::<DVec3>();
            let drag = turned_body * stretch.wet - force.dot(way);
            let ends = [0.5, -0.5].map(|f| stretch.at + DVec3::X * f * stretch.length);
            out.body.push(SeenStretch { ends: ends.map(to_world), lift: self.attitude * square(force) / stretch.length, drag: drag / stretch.length });
            out.drags[3] += drag;
            count(2, force, stretch.at, DVec3::ZERO, ends);
        }
        for (acting, (force, turned, [low, high])) in out.lifts.iter_mut().zip(sums) {
            let lift = force.dot(up);
            // Where nearly no lift is left of large parts both ways, a couple is: its place is then far off, and is held to the part itself
            let at = turned / if lift.abs() > 1e-6 { lift } else { 1e-6 };
            *acting = Acting { at: to_world(at.clamp(low, high)), force: self.attitude * force };
        }
        let drag: f64 = out.drags.iter().sum();
        out.drag = Acting { at: if drag > 1e-6 { to_world(dragged / drag) } else { self.position }, force: -out.way * drag };
        let power = &s.tables.header.power;
        let (pull, _) = self.motor.pull(power, through.dot(power.shaft()), self.density, self.throttle);
        out.thrust = Acting { at: to_world(s.body(DVec3::new(power.x, 0.0, power.axis_z))), force: self.attitude * power.shaft() * pull.thrust };
        out
    }

    /// How far behind the center of gravity the neutral point is, in straight flight at an indicated airspeed [m/s], and that over the mean chord: where the lift that
    /// a small turn of the nose adds acts, sticks held, once wing, wakes and film have followed it. None where the airplane finds no such flight.
    pub fn neutral(speed: f64) -> Option<(f64, f64)> {
        let (_, glide) = trim::at(1.225, speed, 0.0)?;
        let through = glide.motion.attitude.inverse() * glide.motion.velocity;
        let [more, less] = [1.0, -1.0].map(|degrees: f64| {
            let mut a = glide.clone();
            a.motion.velocity = a.motion.attitude * (glam::DQuat::from_rotation_y(-degrees.to_radians()) * through);
            a.settle(DVec3::ZERO);
            let force = DVec3::from_slice(&a.loads.ways[..3]);
            let flow = a.motion.attitude.inverse() * a.motion.velocity;
            (-force.dot(flow.cross(DVec3::Y).normalize()), a.loads.ways[4])
        });
        let behind = -(more.1 - less.1) / (more.0 - less.0);
        Some((behind, behind / glide.shape.chord))
    }
}

