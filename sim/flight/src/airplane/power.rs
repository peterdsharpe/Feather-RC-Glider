//! The motor and its cell, the propeller, and the stream behind it.
//!
//! The same first-order motor and propeller data as the design's (`feather.analysis.mission.powertrain`), with what that leaves out because it is steady:
//! the rotor's inertia, the cell's discharge, the blades' folding.

use glam::{DQuat, DVec3};
use std::f64::consts::PI;

use super::shape::STEP;
use super::tables::{interpolate, Power};

/// A lithium-polymer cell's open voltage by its charge left (a typical curve of cells at rest; the design's 3.7 V is its mean under use).
const CHARGE: [f64; 12] = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
const VOLTAGE: [f64; 12] = [3.27, 3.50, 3.61, 3.69, 3.73, 3.77, 3.80, 3.87, 3.95, 4.02, 4.11, 4.20];
/// Under load, where the ESC stops the motor to save the cell [V] (usual for one cell).
const CUTOFF: f64 = 3.0;
/// Below this speed [rad/s] the elastic folds the blades: two of 0.9 g, their mass 40 mm out, pull outward with less than its 0.5 mN m (judged) over
/// a hinge near the axis.
const FOLDS: f64 = 26.0;
const FOLD_TIME: f64 = 0.06;
/// Of both blades [m^2] (`feather.hardware`, at its folding propeller).
const BLADES: f64 = 10e-4;
/// Where the torque's change by a cross flow sits, over the diameter: by the elements of the blades in the CAD (`sim/tables/propeller.py`).
const SIDE_RADIUS: f64 = 0.29;

#[derive(Clone, Copy, Debug, Default)]
pub struct Motor {
    /// [rad/s], [rad]
    pub speed: f64,
    pub angle: f64,
    /// 0: blades out; 1: folded back along the pod.
    pub fold: f64,
    /// Taken from the cell [C].
    pub used: f64,
    /// Whether the ESC has cut the motor for an empty cell.
    pub cut: bool,
    /// The stream's speed over the airplane's far behind the propeller, as it is at the wing and as it has reached the tail [m/s].
    pub stream: f64,
    pub stream_at_tail: f64,
    /// The stream's turn, by the propeller's torque over its thrust's stream: the rate at which it spins [rad/s].
    pub spin: f64,
    // What the telemetry shows
    pub current: f64,
    pub voltage: f64,
}

/// What the propeller does to the airplane.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pull {
    pub thrust: f64,
    /// Of the air on the propeller, against its turning, and of the motor on it, its friction taken off [N m]: the airplane gets the second the other way.
    pub drag: f64,
    pub torque: f64,
}

pub fn open_voltage(left: f64) -> f64 {
    interpolate(&CHARGE, &VOLTAGE, left)
}

/// The charge left at which the open voltage is `volts`.
pub fn charge_at(volts: f64) -> f64 {
    interpolate(&VOLTAGE, &CHARGE, volts)
}

/// Of the rotor [kg m^2]: the blades, the hub with its spinner, the motor's bell (55% of its mass, at 6 mm).
pub fn inertia(p: &Power, fold: f64) -> f64 {
    let blades = p.blades_mass * (0.29 * p.diameter).powi(2) * (1.0 - fold) + p.blades_mass * (0.6 * p.spinner_radius).powi(2) * fold;
    blades + p.hub_mass * 0.5 * p.spinner_radius.powi(2) + 0.55 * p.motor_mass * 0.006f64.powi(2)
}

impl Power {
    /// The way that the propeller pulls, body axes.
    pub fn shaft(&self) -> DVec3 {
        DQuat::from_rotation_z(self.right) * DQuat::from_rotation_y(-self.down) * DVec3::X
    }
}

impl Motor {
    /// The thrust and the air's torque against the turning at an airspeed along the shaft, if it turned at `speed` [rad/s].
    fn blades(&self, p: &Power, along: f64, density: f64, speed: f64) -> (f64, f64) {
        let n = speed / (2.0 * PI);
        let d = p.diameter;
        let open = 1.0 - self.fold;
        // By the advance ratio; past the data in straight lines, written so that a stopped propeller has none
        let last = p.j.len() - 1;
        let of = |values: &[f64]| {
            let j = along / (n * d).max(1e-6);
            if j <= p.j[last] {
                interpolate(&p.j, values, j) * n * n
            } else {
                let slope = (values[last] - values[last - 1]) / (p.j[last] - p.j[last - 1]);
                (values[last] - slope * p.j[last]) * n * n + slope * along * n / d
            }
        };
        let thinner = (60.0 * n / p.data_rpm).clamp(0.0, 1.0).powf(p.reynolds_exponent);
        // Blades that stand, or nearly, are plates across the air: Hoerner's 1.1
        let stands = (1.0 - n * d * PI / along.abs().max(0.1)).clamp(0.0, 1.0);
        let thrust = open * (density * d.powi(4) * of(&p.ct) * thinner - stands * 0.55 * density * along * along.abs() * BLADES);
        let drag = open * density * d.powi(5) / (2.0 * PI) * of(&p.cp);
        (thrust, drag)
    }

    /// What the disc makes of air that crosses it, of each m/s of it: a force the way it blows [N s/m], as on a fin, and a moment about the axis along it [N s],
    /// for the blade that goes against it pulls more than the one that goes with it (the P-factor).
    ///
    /// By blade elements: a cross flow w adds w sin(psi) to a blade's own way through the air, a faster turning adds r. So the mean over a turn of the push's
    /// moment is w/2 times what the thrust gains with the turning, whatever the blades are, and that is in the propeller's data; likewise the force, by the torque.
    pub fn across(&self, p: &Power, along: f64, density: f64) -> (f64, f64) {
        if self.speed * p.diameter / 2.0 < along.abs().max(1.0) {
            return (0.0, 0.0); // It stops or stands
        }
        let h = 0.01 * self.speed;
        let ((more, drag_more), (less, drag_less)) = (self.blades(p, along, density, self.speed + h), self.blades(p, along, density, self.speed - h));
        ((drag_more - drag_less) / (4.0 * h) / (SIDE_RADIUS * p.diameter).powi(2), (more - less) / (4.0 * h))
    }

    /// The thrust and the torques at an airspeed along the shaft.
    pub fn pull(&self, p: &Power, along: f64, density: f64, throttle: f64) -> (Pull, f64) {
        let (thrust, drag) = self.blades(p, along, density, self.speed);
        let volts = open_voltage(1.0 - self.used / p.capacity);
        let duty = if self.cut { 0.0 } else { throttle };
        // The ESC has no brake: it never draws current back
        let current = ((duty * volts - self.speed / p.kv) / (p.resistance + duty * duty * p.battery_resistance)).max(0.0);
        // The friction takes no more than what turns, so that it can bring the rotor to rest within a step
        let turning = self.speed * inertia(p, self.fold) / STEP + current / p.kv - drag;
        let friction = (p.no_load_current / p.kv).min(turning.abs()) * turning.signum();
        (Pull { thrust, drag, torque: current / p.kv - friction }, current * duty)
    }

    /// `battery`: the motor's current from the cell. [A]
    pub fn advance(&mut self, p: &Power, pull: &Pull, battery: f64, [along, density, throttle]: [f64; 3]) {
        let dt = STEP;
        self.current = battery + p.avionics_current;
        self.voltage = open_voltage(1.0 - self.used / p.capacity) - self.current * p.battery_resistance;
        self.used = (self.used + self.current * dt).min(p.capacity);
        self.cut = (self.cut || self.voltage < CUTOFF) && throttle > 0.0;
        self.speed += (pull.torque - pull.drag) / inertia(p, self.fold) * dt;
        self.angle = (self.angle + self.speed * dt).rem_euclid(2.0 * PI);
        let target = if p.folding && self.speed.abs() < FOLDS { 1.0 } else { 0.0 };
        self.fold += (target - self.fold) * dt / FOLD_TIME;
        // Froude's stream, twice the disc's own far behind; what is at the tail left the disc earlier
        let disc = PI * p.diameter * p.diameter / 4.0;
        let at_disc = if pull.thrust > 0.0 { (along * along / 4.0 + pull.thrust / (2.0 * density * disc)).sqrt() - along / 2.0 } else { 0.0 };
        self.stream = 2.0 * at_disc;
        self.stream_at_tail += (self.stream - self.stream_at_tail) * (dt * (along.max(0.0) + self.stream) / 0.8).min(1.0);
        let r = p.diameter / 2.0;
        self.spin = if self.stream > 0.05 { 2.0 * pull.drag / (density * (along + at_disc).max(0.5) * PI * r.powi(4)) } else { 0.0 };
    }

    /// The stream's flow at a point `from` the disc's middle, body axes, blown back along the `shaft`.
    pub fn stream_at(&self, p: &Power, shaft: DVec3, along: f64, from: DVec3) -> DVec3 {
        let behind = -from.dot(shaft);
        let off = from + shaft * behind;
        let far = if behind > 0.4 { self.stream_at_tail } else { self.stream };
        if far < 0.01 || behind < 0.0 {
            return DVec3::ZERO;
        }
        let r = p.diameter / 2.0;
        let grown = 1.0 + behind / (behind * behind + r * r).sqrt(); // From once the disc's own to twice
        let excess = far / 2.0 * grown;
        let v = along.max(0.0);
        let narrow = r * ((v + far / 2.0) / (v + excess).max(0.1)).sqrt();
        // It mixes with the air outside: wider by a tenth of its way, as fully turbulent jets are by half their width in 0.11 of it (Pope, 2000), less
        // in a stream that moves too
        let wide = narrow + 0.1 * behind * excess / (excess + 2.0 * v).max(0.1);
        // An edge that is not sharp, where a stream of that width with a sharp one has as much area
        let inside = 1.0 / (1.0 + (off.length() / (0.909 * wide)).powi(6));
        // As it widens it keeps its momentum, and its turning: what the propeller gave it, by the integrals of that edge across the stream
        let share = (v + excess) * (narrow / wide).powi(2);
        let thinned = if excess > 1e-3 { (((v * v + 2.67 * excess * share).sqrt() - v) / (1.333 * excess)).min(1.0) } else { 1.0 };
        let turning = self.spin * (v + far / 2.0) * (r / wide).powi(4) / (1.65 * v + 0.55 * excess * thinned).max(0.1);
        (shaft.cross(off) * turning - shaft * excess * thinned) * inside
    }
}
