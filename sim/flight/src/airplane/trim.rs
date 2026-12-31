//! Steady flight by the same model: what a glide or a turn needs of the controls, for the page's diagrams and to start in flight.

use glam::{DQuat, DVec3};
use std::sync::{Arc, Mutex};

use super::forces::{Loads, loads};
use super::matrix::{Matrix, inverse, times};
use super::shape::Shape;
use super::{Airplane, Controls, Launch, attitude, power};
use crate::{Air, AirSample, G};

/// One steady flight. Angles [rad], elevator and rudder of the ruddervators [trailing edge down; right ones over left ones].
#[derive(Clone, Copy, Debug, Default)]
pub struct Steady {
    pub speed: f64,
    pub sink: f64,
    pub cl: f64,
    pub cd: f64,
    pub alpha: f64,
    pub beta: f64,
    pub elevator: f64,
    pub rudder: f64,
    pub bank: f64,
    /// Of the turn [m]; endless in straight flight.
    pub radius: f64,
}

/// Air of one density, at rest.
struct Still(AirSample);

impl Air for Still {
    fn at(&self, _p: DVec3, _t: f64) -> AirSample {
        self.0
    }
}

fn still(density: f64) -> Still {
    // The standard atmosphere's own temperature where it has this density
    let altitude = 288.15 / 0.0065 * (1.0 - (density / 1.225).powf(1.0 / 4.25588));
    Still(AirSample { density, ..crate::air::standard(altitude) })
}

/// What a trim turns: angle of attack, sideslip, path below the horizon, elevator, rudder, turn rate about the vertical.
type Unknowns = [f64; 6];

/// The forces and moments over the weight (and its arm, the mean chord) that are left over in that flight.
fn left_over(airplane: &mut Airplane, speed: f64, bank: f64, x: &Unknowns) -> Unknowns {
    let [alpha, beta, path, elevator, rudder, turn] = *x;
    // The attitude: the flow's direction in the body, at this bank about it, on this path
    let flow = DQuat::from_rotation_y(-alpha) * DQuat::from_rotation_z(beta); // From wind axes to body axes
    let wind = attitude(0.0, -path, bank);
    let m = &mut airplane.motion;
    m.attitude = (wind * flow.inverse()).normalize();
    m.velocity = wind * DVec3::X * speed;
    m.rates = m.attitude.inverse() * (-DVec3::Z * turn);
    airplane.ruddervators = [elevator - rudder, elevator + rudder];
    let body = m.attitude.inverse() * m.velocity;
    let acceleration = m.rates.cross(body);
    airplane.settle(acceleration);
    let mut out = std::mem::take(&mut airplane.loads);
    if airplane.throttle > 0.0 {
        let (pull, _) = airplane.motor.pull(&airplane.shape.tables.header.power, body.dot(airplane.shape.tables.header.power.shaft()), airplane.density, airplane.throttle);
        airplane.propel(&pull, &mut out);
    }
    let f = airplane.free(&out);
    airplane.loads = out;
    let s = &airplane.shape;
    let weight = s.mass * G;
    std::array::from_fn(|i| {
        let inert: f64 = (0..3).map(|k| (s.masses[i][k] + airplane.density * s.air[i][k]) * acceleration[k]).sum();
        (f[i] - inert) / if i < 3 { weight } else { weight * s.chord }
    })
}

/// Newton's method from `x`, with the slopes by small steps, those of the flight before it as long as they serve; None where it does not come to rest within
/// the ruddervators' travel.
fn solve(airplane: &mut Airplane, speed: f64, bank: f64, mut x: Unknowns, slopes: &mut Option<Matrix<6>>) -> Option<Unknowns> {
    let (mut before, mut last) = (f64::INFINITY, x);
    let mut fresh = false; // Whether the slopes are those of here
    for _ in 0..40 {
        let r = left_over(airplane, speed, bank, &x);
        let size = r.iter().map(|r| r * r).sum::<f64>().sqrt();
        if size < 2e-4 {
            let travel = airplane.shape.tables.header.servo.travel;
            return (x[3].abs() + x[4].abs() < travel && x[0].abs() < 0.5).then_some(x);
        }
        if size > before && fresh {
            // Over a jump of the lift: half the way
            x = std::array::from_fn(|k| (x[k] + last[k]) / 2.0);
            if (0..6).all(|k| (x[k] - last[k]).abs() < 1e-5) {
                return None;
            }
            continue;
        }
        fresh = slopes.is_none() || size > 0.4 * before;
        if fresh {
            let mut a = [[0.0; 6]; 6];
            for k in 0..6 {
                let h = [2e-3, 2e-3, 2e-3, 4e-3, 4e-3, 2e-2][k];
                let mut y = x;
                y[k] += h;
                let s = left_over(airplane, speed, bank, &y);
                for i in 0..6 {
                    a[i][k] = (s[i] - r[i]) / h;
                }
            }
            *slopes = Some(inverse(&a));
        }
        (before, last) = (size, x);
        let step = times(slopes.as_ref()?, &r);
        let most = [0.05, 0.05, 0.1, 0.1, 0.1, 0.5];
        let short = step.iter().zip(most).map(|(s, m)| m / s.abs().max(m)).fold(1.0, f64::min);
        for k in 0..6 {
            x[k] -= short * step[k];
        }
        if x.iter().any(|v| !v.is_finite()) {
            return None;
        }
    }
    None
}

fn steady(airplane: &Airplane, speed: f64, bank: f64, x: &Unknowns) -> Steady {
    let s = &airplane.shape;
    let q = 0.5 * airplane.density * speed * speed * s.area;
    let of_air = airplane.loads.wing + airplane.loads.tail + airplane.loads.body;
    let way = (airplane.motion.attitude.inverse() * airplane.motion.velocity) / speed;
    let drag = -of_air.dot(way);
    Steady {
        speed, bank, sink: speed * x[2].sin(), cl: (of_air + way * drag).length() / q, cd: drag / q, alpha: way.z.atan2(way.x), beta: way.y.asin(), elevator: x[3], rudder: x[4],
        radius: if x[5].abs() < 1e-6 { f64::INFINITY } else { speed * x[2].cos() / x[5].abs() },
    }
}

/// The gusts' mean square [m^2/s^2] in the design's two airs, as `Airplane::smooth` tells them apart.
const ORDINARY: f64 = 0.01;
const VERY_SMOOTH: f64 = 0.0;

fn at_rest(density: f64, speed: f64, roughness: f64) -> Airplane {
    let air = still(density);
    let mut airplane = Airplane::flying(DVec3::ZERO, DVec3::Y * speed, attitude(0.0, 0.0, 0.0), DVec3::ZERO, &air, 0.0);
    airplane.roughness = roughness;
    airplane
}

/// Steady flights at `bank` [rad] in air of `density` [kg/m^3], ordinary or very smooth, from just above the stall to three times as fast: at 60 speeds, the same
/// in both airs, but for those where none can be flown.
pub fn trimmed(density: f64, bank: f64, very_smooth: bool) -> Vec<Steady> {
    let lift = (density * 0.5 * reference().area).recip() * reference().mass * G / bank.cos();
    let (slow, fast) = ((lift / 1.05).sqrt(), 3.0 * (lift / 1.05).sqrt());
    let speeds: Vec<f64> = (0..60).map(|k| slow * (fast / slow).powf(k as f64 / 59.0)).collect();
    let mut airplane = at_rest(density, speeds[0], if very_smooth { VERY_SMOOTH } else { ORDINARY });
    let Some((start, first)) = [18, 21, 24, 15, 12, 30].into_iter().find_map(|k| Some((k, led_to(&mut airplane, speeds[k], bank)?))) else { return vec![] };
    let mut found = vec![];
    for order in [(start..60).collect::<Vec<_>>(), (0..start).rev().collect()] {
        let (mut x, mut slopes) = (first, None);
        let mut misses = 0;
        for k in order {
            // From the flight before, or past a jump of the lift by way of lesser banks
            match solve(&mut airplane, speeds[k], bank, x, &mut slopes).or_else(|| led_to(&mut airplane, speeds[k], bank)) {
                Some(y) => {
                    x = y;
                    misses = 0;
                    found.push(steady(&airplane, speeds[k], bank, &y));
                }
                None => (misses, slopes) = (misses + 1, None),
            }
            if misses > 10 {
                break;
            }
        }
    }
    found.sort_by(|a, b| a.speed.total_cmp(&b.speed));
    found
}

/// What a flight at a speed and a bank needs, by way of lesser banks: the steep ones are not found from afar.
fn led_to(airplane: &mut Airplane, speed: f64, bank: f64) -> Option<Unknowns> {
    let lift = airplane.shape.mass * G / (0.5 * airplane.density * speed * speed * airplane.shape.area);
    let mut x = [0.02 + 0.12 * lift, 0.0, 0.09, 0.09, 0.0, 0.0];
    let steps = 1 + (bank.abs() / 0.045).ceil() as usize;
    let mut slopes = None;
    for k in 0..steps {
        let bank = if steps == 1 { bank } else { bank * k as f64 / (steps - 1) as f64 };
        x[5] = G * bank.tan() / speed;
        x = solve(airplane, speed, bank, x, &mut slopes)?;
    }
    Some(x)
}

/// The same, and where lesser banks do not lead to it, by way of the same bank at another speed near by: in a steep turn single speeds are missed.
fn found(airplane: &mut Airplane, speed: f64, bank: f64) -> Option<Unknowns> {
    led_to(airplane, speed, bank).or_else(|| {
        [1.04, 1.08, 1.13, 0.96].into_iter().find_map(|share| {
            let mut x = led_to(airplane, speed * share, bank)?;
            for k in 1..=10 {
                x = solve(airplane, speed * (share + (1.0 - share) * k as f64 / 10.0), bank, x, &mut None)?;
            }
            Some(x)
        })
    })
}

/// The steady flight at a speed and a bank, in ordinary air.
pub fn at(density: f64, speed: f64, bank: f64) -> Option<(Steady, Airplane)> {
    of(at_rest(density, speed, ORDINARY), speed, bank)
}

/// The steady flight of this very airplane, in the air that it is in.
pub fn of(mut airplane: Airplane, speed: f64, bank: f64) -> Option<(Steady, Airplane)> {
    let x = found(&mut airplane, speed, bank)?;
    Some((steady(&airplane, speed, bank, &x), airplane))
}

/// The steady flight that is found from a guess: a steep turn has more than one.
#[cfg(test)]
pub fn from(density: f64, guess: &Steady) -> Option<(Steady, Airplane)> {
    let Steady { speed, bank, .. } = *guess;
    let mut airplane = at_rest(density, speed, ORDINARY);
    let x = [guess.alpha, guess.beta, 0.09, guess.elevator, guess.rudder, G * bank.tan() / speed];
    let x = solve(&mut airplane, speed, bank, x, &mut None)?;
    Some((steady(&airplane, speed, bank, &x), airplane))
}

/// The steady flight at a speed, a bank and a throttle, in ordinary air, the cell at its mean voltage; and the sticks that hold it, their servos' and rods'
/// give taken in. Under power the wings are not quite level in straight flight: `bank` 0 stands for the bank that does not turn.
pub fn held(density: f64, speed: f64, bank: f64, throttle: f64) -> Option<(Steady, Controls, Airplane)> {
    let glide = at_rest(density, speed, ORDINARY);
    let mut a = glide.clone();
    let mut lean = bank;
    // At full throttle at once, or, where that finds nothing, in ten steps of it
    let mut x = [1, 10].into_iter().find_map(|steps| {
        a = glide.clone();
        let mut x = None;
        for k in 1..=steps {
            a.power_up(speed, throttle * k as f64 / steps as f64);
            x = Some(match x {
                Some(x) => solve(&mut a, speed, lean, x, &mut None)?,
                None => found(&mut a, speed, lean)?,
            });
        }
        x
    })?;
    for _ in 0..8 {
        if bank != 0.0 || x[5].abs() < 1e-4 {
            break;
        }
        lean -= x[5] * speed * x[2].cos() / G;
        x = solve(&mut a, speed, lean, x, &mut None)?;
    }
    let servos = [0, 1].map(|side| a.ruddervators[side] - a.given_way(a.hinge_force(side)));
    a.servos = servos;
    let controls = Controls { elevator: Airplane::stick_for((servos[0] + servos[1]) / 2.0), rudder: (servos[1] - servos[0]) / 2.0 / super::RUDDER_THROW, throttle };
    Some((steady(&a, speed, lean, &x), controls, a))
}

impl Airplane {
    /// The motor as it turns after a while at this speed and throttle, its stream there, the cell at its mean voltage.
    fn power_up(&mut self, speed: f64, throttle: f64) {
        self.throttle = throttle;
        if throttle > 0.0 {
            let power = &self.shape.clone().tables.header.power;
            let used = power.capacity * (1.0 - power::charge_at(power.voltage));
            for _ in 0..3000 {
                self.motor.used = used;
                let (pull, battery) = self.motor.pull(power, speed, self.density, throttle);
                self.motor.advance(power, &pull, battery, [speed, self.density, throttle]);
            }
            self.motor.used = used;
        }
    }

    /// This airplane, as it flies now in still air, in another air and place: its nose turned by `turned`, `faster` by so much [m/s], and rolled about its
    /// way by `rolled` [rad, right wing down]; the flow has had the time to follow.
    pub fn taken_to(&self, position: DVec3, [turned, faster, rolled]: [f64; 3], air: &dyn Air, time: f64) -> Airplane {
        let m = &self.motion;
        let turn = DQuat::from_rotation_z(-turned) * DQuat::from_axis_angle(m.velocity.normalize_or_zero(), rolled);
        let velocity = turn * m.velocity * (1.0 + faster / m.velocity.length().max(1e-6));
        let mut out = Airplane::flying(position, velocity + air.at(position, time).velocity, turn * m.attitude, m.rates, air, time);
        (out.ruddervators, out.servos, out.motor, out.throttle) = (self.ruddervators, self.servos, self.motor, self.throttle);
        (out.roughness, out.ordinary) = (self.roughness, self.ordinary);
        out.settle(m.rates.cross(m.attitude.inverse() * m.velocity));
        out
    }
}

/// In flight at `launch`'s height, speed and heading, trimmed at that `bank` [rad]; None where that cannot be flown.
pub fn trimmed_at(launch: Launch, bank: f64, ground: &dyn crate::Ground, air: &dyn Air, time: f64) -> Option<Airplane> {
    let position = DVec3::new(0.0, 0.0, ground.height(0.0, 0.0) + launch.height);
    let sample = air.at(position, time);
    let (_, mut still) = at(sample.density, launch.speed, bank)?;
    still.roughness = 0.0;
    let mut out = still.taken_to(position, [launch.heading, 0.0, 0.0], air, time);
    out.servos = still.ruddervators;
    Some(out)
}

fn reference() -> Arc<Shape> {
    super::SHAPE.get().expect("the airplane's tables come first: flight::airplane::load").clone()
}

/// The most lift coefficient that the straight, trimmed airplane has, at the mean chord's Reynolds number of now: sought once for a few of them.
pub fn most_lift(shape: &Arc<Shape>, reynolds: f64) -> f64 {
    static FOUND: Mutex<Option<Vec<(f64, f64)>>> = Mutex::new(None);
    let _ = shape;
    let mut found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    let table = found.get_or_insert_with(|| [12e3, 25e3, 45e3, 100e3].map(|re| (re, sweep(re))).to_vec());
    let (x, y): (Vec<f64>, Vec<f64>) = table.iter().copied().unzip();
    super::tables::interpolate(&x, &y, reynolds)
}

/// The wing's greatest lift coefficient over the angle of attack in straight flight, at a Reynolds number, before it first falls by a twentieth.
fn sweep(reynolds: f64) -> f64 {
    let shape = reference();
    let density = 1.225;
    let mut airplane = at_rest(density, 2.4, ORDINARY);
    let speed = reynolds * airplane.viscosity / (density * shape.chord);
    let mut best = 0.0f64;
    for k in 0..14 {
        let alpha = (4.0 + k as f64).to_radians();
        let m = &mut airplane.motion;
        m.attitude = attitude(0.0, alpha, 0.0);
        m.velocity = DVec3::Y * speed;
        airplane.settle(DVec3::ZERO);
        let lift = (m_lift(&airplane) / (0.5 * density * speed * speed * shape.area)).max(0.0);
        if lift < 0.95 * best {
            break;
        }
        best = best.max(lift);
    }
    best
}

fn m_lift(airplane: &Airplane) -> f64 {
    let mut out = Loads::default();
    loads(&airplane.shape, &airplane.motion, &airplane.around(1.0, 1.0), &airplane.setting(), &mut out);
    (airplane.motion.attitude * (out.wing + out.tail + out.body)).z
}
