//! What the air does to the airplane at one moment, by strips and stretches, and where its memory of the flow is heading.
//!
//! A strip's lift is its section's, from the tables, at the angle of attack that its flow makes with the memory of the past in it:
//!
//! - its own motion, three quarters down the chord, as Wagner has it: half at once, the rest as the vortex that it shed drifts away (R. T. Jones, NACA
//!   Rep. 681, 1940), and a gust, met by the leading edge first, as Kuessner has it (the same report);
//! - the flow that all strips' wakes induce there (`vortex.rs`);
//! - a separation that takes its time, by Kirchhoff's flow and two lags (Leishman and Beddoes, J. AHS 34(3), 1989, in the form of Hansen, Gaunaa and
//!   Madsen, Risoe-R-1354, 2004). In steady flow the tables' values come out exactly.
//!
//! Lift is normal to the flow at the quarter chord, wakes included, so the induced drag is the lift's own tilt. The air that a strip takes along (Theodorsen's
//! rho pi c^2 / 4) has its momentum in the equations of motion: `Shape::air` for what speeds up, here what turns.

use glam::{DQuat, DVec3};
use std::f64::consts::PI;

use super::power::Motor;
use super::shape::{Shape, FLEX, MEMORIES, PANEL, STEP, STRETCHES, STRIPS, WAYS, WING};
use super::tables::interpolate;
use super::vortex::add_flow;

/// What each strip remembers.
pub const LAGS: usize = 7 + MEMORIES;
const SHED: usize = 0; // Wagner's two, of its own normal flow [m/s]
const GUST: usize = 2; // Kuessner's two
const PRESSURE: usize = 4; // Of the separation's place: the pressure's lag, then the boundary layer's
const SEPARATION: usize = 5;
pub const AFT: usize = 6; // The aft section's turn [rad, trailing edge down], in 5 ms
pub const CIRCULATION: usize = 7; // Over each of `LENGTHS`
pub type Lags = [[f64; STRIPS]; LAGS];

/// Jones's fits: the share that comes late, and its rate per half chord flown.
const WAGNER: [(f64, f64); 2] = [(0.165, 0.0455), (0.335, 0.3)];
const KUESSNER: [(f64, f64); 2] = [(0.5, 0.13), (0.5, 1.0)];
/// Half chords (Hansen et al., table 2; measured at a hundred times the Reynolds number: here the laminar bubble's time is as uncertain as its place).
const PRESSURE_TIME: f64 = 1.7;
const SEPARATION_TIME: f64 = 3.0;
const AFT_TIME: f64 = 0.005;
pub const AFT_MOST: f64 = 0.174_533; // The design's bound on the flap model [rad]

/// What is integrated: the airplane's place and motion, its shape, and the flow's memory.
#[derive(Clone, Debug)]
pub struct Motion {
    pub position: DVec3,
    /// Of the center of gravity, world axes; and the rates, body axes.
    pub velocity: DVec3,
    pub attitude: DQuat,
    pub rates: DVec3,
    pub flex: [f64; FLEX],
    pub flexing: [f64; FLEX],
    pub lags: Lags,
}

/// The air around, as the strips meet it now.
#[derive(Clone, Debug)]
pub struct Around {
    pub density: f64,
    pub viscosity: f64,
    /// The wind that all of it shares, world axes; each strip's gust is over it (and at the tail holds the wing's wake).
    pub wind: DVec3,
    pub gusts: [DVec3; STRIPS],
    /// 0: ordinary air, n_crit 9; 1: very smooth, 11.
    pub smooth: f64,
}

/// The controls at the surfaces [rad, trailing edge down], left and right; the propeller; and which are whole of the wing's halves and the tail's panels.
#[derive(Clone, Copy, Debug)]
pub struct Setting {
    pub ruddervators: [f64; 2],
    pub motor: Motor,
    pub whole: [bool; 4],
}

#[derive(Clone, Debug)]
pub struct Loads {
    /// On each way of moving, body axes: of the air, without what the masses do.
    pub ways: [f64; WAYS],
    pub targets: Lags,
    /// [1/s]
    pub speeds: Lags,
    /// Forces, body axes: the wing's, the tail's, the body's (all that the air does but for thrust).
    pub wing: DVec3,
    pub tail: DVec3,
    pub body: DVec3,
    /// The wing's drag by its sections alone [N].
    pub profile: f64,
    /// Each strip's force along its half's normal [N] (without the part that its own acceleration makes), its angle of attack [rad], its lift
    /// coefficient, dynamic pressure and share of separated flow.
    pub normal: [f64; STRIPS],
    pub alpha: [f64; STRIPS],
    pub lift: [f64; STRIPS],
    pub pressure: [f64; STRIPS],
    pub separated: [f64; STRIPS],
    /// What the lifting line does to each strip's lift: the flow along its normal [m/s].
    pub downwash: [f64; STRIPS],
    /// For who looks at it (`seen.rs`): each strip's whole force, body axes [N], its section's drag alone [N] and its moment about its piece [N m]; and each
    /// stretch's force [N]. They add up to the wing's, the tail's and the body's.
    pub forces: [DVec3; STRIPS],
    pub sheets: [f64; STRIPS],
    pub turns: [f64; STRIPS],
    pub stretches: [DVec3; STRETCHES],
    /// The work of each strip's moment about the center of gravity, and of the body's, as the airplane turns [W].
    pub spun: [f64; STRIPS],
    pub spun_body: f64,
}

impl Default for Loads {
    fn default() -> Self {
        let none = [[0.0; STRIPS]; LAGS];
        Self {
            ways: [0.0; WAYS], targets: none, speeds: none, wing: DVec3::ZERO, tail: DVec3::ZERO, body: DVec3::ZERO, profile: 0.0, normal: [0.0; STRIPS],
            alpha: [0.0; STRIPS], lift: [0.0; STRIPS], pressure: [0.0; STRIPS], separated: [0.0; STRIPS], downwash: [0.0; STRIPS],
            forces: [DVec3::ZERO; STRIPS], sheets: [0.0; STRIPS], turns: [0.0; STRIPS], stretches: [DVec3::ZERO; STRETCHES], spun: [0.0; STRIPS], spun_body: 0.0,
        }
    }
}

impl Loads {
    /// A force and a moment at a place `arm` from a piece.
    pub fn push(&mut self, piece: &super::shape::Piece, at: DVec3, arm: DVec3, force: DVec3, moment: DVec3) {
        let m = (at + arm).cross(force) + moment;
        for k in 0..3 {
            self.ways[k] += force[k];
            self.ways[3 + k] += m[k];
        }
        let about = arm.cross(force) + moment;
        for mode in &piece.modes {
            self.ways[6 + mode.way] += mode.shift.dot(force) + mode.turn.dot(about);
        }
    }
}

/// `v` after a turn by the small vector `turn`, to its second order.
pub fn bent(v: DVec3, turn: DVec3) -> DVec3 {
    let once = turn.cross(v);
    (v + once + turn.cross(once) / 2.0).normalize()
}

/// Where a piece is and how it moves, body axes: its place, its turn, its velocity and its rates (over those of the whole).
pub fn moved(piece: &super::shape::Piece, m: &Motion) -> (DVec3, DVec3, DVec3, DVec3) {
    let mut out = (piece.at, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
    for mode in &piece.modes {
        let (x, v) = (m.flex[mode.way], m.flexing[mode.way]);
        out.0 += mode.shift * x;
        out.1 += mode.turn * x;
        out.2 += mode.shift * v;
        out.3 += mode.turn * v;
    }
    out
}

/// Kirchhoff's lift with the flow on over the share `f` of the chord, over that with all of it on.
fn kirchhoff(f: f64) -> f64 {
    ((1.0 + f.max(0.0).sqrt()) / 2.0).powi(2)
}

/// A cylinder's drag across the flow, below its drag crisis (White, Viscous Fluid Flow, eq. 3-225).
fn cylinder(reynolds: f64) -> f64 {
    1.0 + 10.0 / (reynolds * reynolds).max(1e-3).cbrt()
}

pub fn loads(shape: &Shape, m: &Motion, around: &Around, setting: &Setting, out: &mut Loads) {
    let to_body = m.attitude.inverse();
    let own = to_body * (m.velocity - around.wind); // Of the center of gravity through the air
    let rho = around.density;
    let power = &shape.tables.header.power;
    let (disc, shaft) = (shape.body(DVec3::new(power.x, 0.0, power.axis_z)), power.shaft());
    *out = Loads::default();

    // The lifting lines' downwash, from what the strips' circulations were
    let mut turn = [0.0; STRIPS];
    let mut seen = [0.0; STRIPS];
    let of = |r: std::ops::Range<usize>| std::array::from_fn(|k| &m.lags[CIRCULATION + k][r.clone()]);
    shape.wing.induced(of(0..WING), &mut turn[..WING], &mut seen[..WING]);
    shape.tail.induced(of(WING..STRIPS), &mut turn[WING..], &mut seen[WING..]);
    let mut from_tail = [0.0; WING];
    add_flow(&shape.tail_on_wing, &m.lags[CIRCULATION + 1][WING..], &mut from_tail);
    for (i, v) in from_tail.into_iter().enumerate() {
        turn[i] += v;
        seen[i] += v;
    }
    out.downwash = turn;

    for (i, s) in shape.strips.iter().enumerate() {
        let is_wing = i < WING;
        let (at, turned, velocity, rates) = moved(&s.piece, m);
        let (forward, up) = (bent(s.forward, turned), bent(s.up, turned));
        let rates = m.rates + rates;
        let base = own + m.rates.cross(at) + velocity;
        let mut gust = to_body * around.gusts[i];
        if setting.motor.stream > 0.01 && at.y.abs() < 0.16 {
            // In the propeller's stream, the mean of three places across the strip
            for f in [-1.0, 0.0, 1.0] {
                let p = at + s.axis * (f * s.width / 3.0) - disc;
                gust += setting.motor.stream_at(power, shaft, own.dot(shaft), p) / 3.0;
            }
        }
        let quarter = base + rates.cross(forward * s.quarter);
        let ahead = (quarter - gust).dot(forward); // The flow along the chord, from ahead
        let lifted = -quarter.dot(up); // And through it, from below, a quarter down the chord
        let camber = -(base + rates.cross(forward * s.control)).dot(up) + seen[i]; // Three quarters down it, where the flow must follow
        let from_gust = gust.dot(up);
        let speed = (ahead * ahead + (lifted + from_gust).powi(2)).sqrt().max(1e-3);
        let half_chords = 2.0 * speed / s.chord; // Flown a second

        let mut late = 0.0;
        for (k, (share, rate)) in WAGNER.into_iter().enumerate() {
            out.targets[SHED + k][i] = share * camber;
            out.speeds[SHED + k][i] = rate * half_chords;
            late += m.lags[SHED + k][i] - share * camber;
        }
        let mut arrived = 0.0;
        for (k, (share, rate)) in KUESSNER.into_iter().enumerate() {
            out.targets[GUST + k][i] = share * from_gust;
            out.speeds[GUST + k][i] = rate * half_chords;
            arrived += m.lags[GUST + k][i];
        }
        let alpha = (camber + late + arrived).atan2(ahead);
        let reynolds = rho * speed * s.chord / around.viscosity;
        let c = if is_wing {
            let sections = &shape.sections[s.section];
            let a = sections[0].at(m.lags[AFT][i], alpha, reynolds);
            if around.smooth > 0.0 {
                let b = sections[1].at(m.lags[AFT][i], alpha, reynolds);
                std::array::from_fn(|k| a[k] + around.smooth * (b[k] - a[k]))
            } else {
                a
            }
        } else {
            shape.tables.tail.at(s.moving * setting.ruddervators[(i >= WING + PANEL) as usize], alpha, reynolds)
        };
        let [static_lift, root_drag, static_moment, aft, attached, on] = c;

        // The separation takes its time; past a right angle there is none to speak of
        out.targets[PRESSURE][i] = on;
        out.speeds[PRESSURE][i] = half_chords / PRESSURE_TIME;
        out.targets[SEPARATION][i] = m.lags[PRESSURE][i];
        out.speeds[SEPARATION][i] = half_chords / SEPARATION_TIME;
        let f = m.lags[SEPARATION][i].clamp(0.0, 1.0);
        let mut lift = static_lift + attached * (kirchhoff(f) - kirchhoff(on));
        let drag = root_drag * root_drag;
        let mut drag = drag + (drag - 0.02).max(0.0) * ((on.sqrt() - f.sqrt()) / 2.0 - (on - f) / 4.0);
        let moment = static_moment + lift * 0.135 * (f - on); // The center of pressure moves back with the separation (Leishman and Beddoes, K1)
        if is_wing {
            drag += s.rib_drag / speed.max(0.3).sqrt() + s.step_drag;
        }
        let part = if is_wing { (i >= WING / 2) as usize } else { 2 + (i >= WING + PANEL) as usize };
        if !setting.whole[part] {
            (lift, drag) = (0.0, 0.3); // A broken panel trails and flutters
        }
        let q = 0.5 * rho * speed * speed;
        for k in 0..MEMORIES {
            out.targets[CIRCULATION + k][i] = 0.5 * speed * s.chord * lift;
            out.speeds[CIRCULATION + k][i] = speed / super::vortex::LENGTHS[k];
        }
        // The aft section yields to the pressure on it, as the design has it
        let yielded = -(s.aft_turn + s.aft_compliance * q * s.chord * s.chord * aft);
        out.targets[AFT][i] = yielded / (1.0 + (yielded / AFT_MOST).powi(4)).sqrt().sqrt();
        out.speeds[AFT][i] = 1.0 / AFT_TIME;

        // The lift is normal to the flow at the middle of the chord, with what the wakes turn it by: there the circulation and the air that goes along
        // share the force of a turning plate, and a plate that circles steadily takes no power (Milne-Thomson, Theoretical Hydrodynamics, sec. 9.53)
        let middle = base + rates.cross(forward * s.middle);
        let through = turn[i] + late + arrived - middle.dot(up);
        let length = (ahead * ahead + through * through).sqrt().max(1e-6);
        let along = (forward * ahead - up * through) / length;
        let across = (up * ahead + forward * through) / length;
        let sheet = q * s.chord * s.skin * drag;
        let mut force = across * (q * s.chord * s.width * lift) - along * sheet;
        let pitching = rates.dot(s.axis);
        // A plate that turns: a quarter of its lift's circulation sits half down the chord (Theodorsen, about the middle of the chord)
        let mut about = q * s.chord * s.chord * s.width * moment - rho * PI / 16.0 * speed * s.chord.powi(3) * pitching * s.width;
        about += force.dot(up) * s.quarter;
        // The momentum of the air that it takes along, as the strip turns under it
        let swing = rates.cross(up);
        let place = at + forward * s.middle;
        let turning = m.rates.cross(m.rates.cross(place)).dot(up) + middle.dot(swing);
        let taken = (up * turning + swing * middle.dot(up)) * (-rho * s.air);
        about += taken.dot(up) * s.middle;
        force += taken;
        // Munk's moment, but for its part about the strip's axis, which is in the section's own
        let across_it = forward * (rho * s.air * middle.dot(up) * middle.dot(s.axis));
        out.push(&s.piece, at, DVec3::ZERO, force, s.axis * about + across_it);
        out.spun[i] = (at.cross(force) + s.axis * about + across_it).dot(m.rates);
        if is_wing {
            out.wing += force;
            out.profile += sheet;
        } else {
            out.tail += force;
        }
        (out.alpha[i], out.lift[i], out.pressure[i], out.separated[i]) = (alpha, lift, q, 1.0 - f);
        out.normal[i] = force.dot(up);
        (out.forces[i], out.sheets[i], out.turns[i]) = (force, sheet, about);
    }

    // The pod and the boom: slender-body theory by stretches (Munk; Drela, Flight Vehicle Aerodynamics, sec. 6.5), the drag of a cylinder across the
    // flow (Allen and Perkins; Jorgensen), and friction along it by the design's own numbers
    let b = &shape.tables.header.body;
    let wind = to_body * (around.gusts[WING / 2 - 1] + around.gusts[WING / 2]) / 2.0; // The gust at the wing's root
    let mut whole = DVec3::ZERO;
    let mut about = DVec3::ZERO;
    for (k, s) in shape.stretches.iter().enumerate() {
        let v = own - wind + m.rates.cross(s.at); // Through the air
        let side = v.with_x(0.0);
        let across = side.length();
        // The cross-flow's momentum, by the area at either end and the flow there
        let rear = side + m.rates.cross(-DVec3::X * s.length / 2.0).with_x(0.0);
        let front = side * 2.0 - rear;
        let mut force = (rear * s.rear - front * s.front) * (-rho * shape.munk * v.x);
        let reynolds = rho * across * s.diameter / around.viscosity;
        force -= side * (0.5 * rho * across * s.diameter * s.length * shape.cross * cylinder(reynolds));
        let spin = m.rates.cross(m.rates.cross(s.at)) - m.rates.cross(own - wind + m.rates.cross(s.at));
        force -= spin.with_x(0.0) * (rho * s.area * s.length);
        whole += force;
        about += s.at.cross(force);
        out.stretches[k] = force;
    }
    let v = own - wind;
    let speed = v.length();
    let stream = setting.motor.stream * 0.8;
    let friction = interpolate(&b.friction_reynolds, &b.friction_area, rho * speed.max(0.2) / around.viscosity);
    let along = v.x + stream;
    let force = -DVec3::X * (0.5 * rho * along * along.abs().max(speed * 0.2) * friction);
    whole += force;
    about += (shape.stretches[shape.stretches.len() / 2].at).cross(force);
    for (k, s) in shape.stretches.iter().enumerate() {
        out.stretches[k] += force * s.wet;
    }
    for t in &shape.things {
        if t.folds && setting.motor.fold < 0.01 {
            continue;
        }
        let mut v = own - wind + m.rates.cross(t.at);
        if !t.folds {
            v.x += if t.at.x > -0.2 { setting.motor.stream } else { setting.motor.stream_at_tail } * 0.7;
        }
        let force = -v * (0.5 * rho * v.length() * t.area * if t.folds { setting.motor.fold } else { 1.0 });
        whole += force;
        about += t.at.cross(force);
        out.stretches[t.stretch] += force;
    }
    for k in 0..3 {
        out.ways[k] += whole[k];
        out.ways[3 + k] += about[k];
    }
    out.body = whole;
    out.spun_body = about.dot(m.rates);
}

/// The part of the way to its end that something goes in `z` of its own times: 1 - exp(-z), to the second order and never past the end.
pub fn share(z: f64) -> f64 {
    1.0 - 1.0 / (1.0 + z + z * z / 2.0)
}

/// The memory after the part `time` of a step.
pub fn remember(from: &Lags, loads: &Loads, time: f64) -> Lags {
    #[cfg(test)]
    let hurried = |k: usize| time * HURRY.with(|h| h.get()).min(if k < CIRCULATION { f64::INFINITY } else { 6.0 });
    #[cfg(not(test))]
    let hurried = |_| time;
    std::array::from_fn(|k| std::array::from_fn(|i| from[k][i] + (loads.targets[k][i] - from[k][i]) * share(loads.speeds[k][i] * hurried(k) * STEP)))
}

#[cfg(test)]
thread_local! {
    /// How much faster than it does the air forgets: for a test of what its memory changes.
    pub static HURRY: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
}
