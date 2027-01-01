//! The airplane: a rigid body with a flexing wing and boom, in air that remembers it.
//!
//! What the numbers are is in `sim/tables/aero.py` (all from the design), how they move is here and in the files below. `sim/flight/VALIDATION.md` has the
//! checks against the design's own model.

mod contact;
mod flow;
mod forces;
mod matrix;
mod power;
mod seen;
mod shape;
mod tables;
mod trim;
mod vortex;
mod wake;

#[cfg(test)]
mod tests;

use std::sync::{Arc, OnceLock};

use glam::{DMat3, DQuat, DVec3};

pub use contact::Damage;
pub use flow::{ROUND, STATIONS, Wall, load as load_flow};
pub use seen::{Acting, Plan, Seen, SeenStretch, SeenStrip};
pub use shape::{HALF, PANEL, STRIPS, WING};
pub use trim::{Steady, held, trimmed, trimmed_at};

use crate::{Air, G, Ground, Telemetry};
use contact::Touches;
use forces::{Around, Loads, Motion, Setting, loads, moved, remember};
use matrix::{Matrix, times};
use power::{Motor, Pull};
use shape::{FLEX, STEP, Shape, WAYS};
use wake::{Front, RINGS, Wake};

/// The pilot's sticks, -1 to 1 (throttle 0 to 1): elevator, back positive; rudder, right positive. Let go, they hold the glide of least sink.
#[derive(Clone, Copy, Debug, Default)]
pub struct Controls {
    pub elevator: f64,
    pub rudder: f64,
    pub throttle: f64,
}

/// A throw from a runner's hand.
#[derive(Clone, Copy, Debug, Default)]
pub struct Launch {
    /// Hand height over the ground [m], airspeed (the run's and the arm's together) [m/s], pitch and heading [rad].
    pub height: f64,
    pub speed: f64,
    pub pitch: f64,
    pub heading: f64,
    /// What the hand gets wrong [rad]: a wing low (right positive), and the nose turned from the way it is thrown, right and up.
    pub bank: f64,
    pub turned: f64,
    pub raised: f64,
}

/// Where the airplane's parts are, for the renderer.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    /// Of the center of gravity, world axes; and the turn from body to world axes.
    pub position: DVec3,
    pub attitude: DQuat,
    /// The center of gravity in geometry axes [m].
    pub cg: DVec3,
    /// Ruddervators left and right [rad, trailing edge down].
    pub ruddervators: [f64; 2],
    /// Of the propeller [rad], its speed [rad/s], and its blades' fold [0 open, 1 folded along the pod].
    pub propeller_angle: f64,
    pub propeller_speed: f64,
    pub blade_fold: f64,
    /// The wing's bend [m, up] and twist [rad, nose up] at `WING_STATIONS` even steps from the left tip to the right, over its shape at rest.
    pub bend: [f32; WING_STATIONS],
    pub twist: [f32; WING_STATIONS],
    /// The boom's bend at the tail, up and to the right [m], and its twist there [rad, the right side down].
    pub boom: [f64; 3],
    /// Where the left and the right half of the wing have broken [0 at the root to 1 at the tip]; 1: whole.
    pub broken: [f64; 2],
    /// Whether the tail's left panel, its right one and the boom are broken.
    pub broken_tail: [bool; 3],
}

pub const WING_STATIONS: usize = 33;

impl Pose {
    /// At rest somewhere: nothing bent, nothing turned, the blades folded.
    pub fn still(position: DVec3, attitude: DQuat) -> Self {
        Self {
            position, attitude, cg: DVec3::ZERO, ruddervators: [0.0; 2], propeller_angle: 0.0, propeller_speed: 0.0, blade_fold: 1.0,
            bend: [0.0; WING_STATIONS], twist: [0.0; WING_STATIONS], boom: [0.0; 3], broken: [1.0; 2], broken_tail: [false; 3],
        }
    }
}

/// Steps between two looks at the air, and between two at the wing's wake.
const LOOK: u32 = 4;
const TRAIL: u32 = 8;
/// Where the air is looked at: along the wing's leading edge, on both panels of the tail, and at the center of gravity.
const LOOKS: usize = 12;
const ACROSS: usize = 9;
/// The wind that all of the airplane shares follows the air at its center of gravity in this time [s]; what is faster is a gust, which the wing feels as one.
const WIND_TIME: f64 = 0.5;
/// Of the sticks: how far the ruddervators go for all of either one [rad]; together they reach their stops at `Servo::travel`.
pub const ELEVATOR_THROW: f64 = 0.35;
pub const RUDDER_THROW: f64 = 0.35;

static SHAPE: OnceLock<Arc<Shape>> = OnceLock::new();
/// The ruddervators' trim at the design's speed of least sink, by this model [rad]: where the sticks' middles are set.
static NEUTRAL: OnceLock<f64> = OnceLock::new();

/// Reads the airplane's tables (`flight-tables.bin`), once, before the first `launched`.
pub fn load(tables: &[u8]) -> Result<(), String> {
    let shape = Shape::new(tables::Tables::read(tables)?);
    let speed = shape.tables.header.performance.speed;
    let _ = SHAPE.set(Arc::new(shape)); // A second load of the same file changes nothing
    let (glide, _) = trim::at(1.225, speed, 0.0).ok_or("the airplane of the tables finds no trim at its speed of least sink")?;
    let _ = NEUTRAL.set(glide.elevator);
    Ok(())
}

/// Works out ahead what the first telemetry needs, which takes a quarter of a second in a browser: the most lift that the wing has.
pub fn ready() {
    if let Some(shape) = SHAPE.get() {
        trim::most_lift(shape, 25e3);
    }
}

pub fn is_loaded() -> bool {
    SHAPE.get().is_some()
}

#[derive(Clone)]
pub struct Airplane {
    shape: Arc<Shape>,
    pub position: DVec3,
    pub velocity: DVec3,
    pub attitude: DQuat,
    pub time: f64,
    motion: Motion,
    /// The air where it is looked at: over the last look and the next.
    looks: [[DVec3; LOOKS]; 2],
    /// The shared wind, likewise; and at each strip what the wing's wake does there: at the tail itself, and everywhere by its image under the ground.
    wind: [DVec3; 2],
    wash: [[DVec3; STRIPS]; 2],
    /// The ground's plane below, a point of it and its normal, where it is near enough to turn the flow.
    floor: Option<(DVec3, DVec3)>,
    density: f64,
    viscosity: f64,
    /// The mean square of the gusts [m^2/s^2].
    roughness: f64,
    /// Whether it flies as in the design's ordinary air (n_crit 9) however still the air is: to be held against the design.
    pub ordinary: bool,
    wake: Wake,
    motor: Motor,
    /// The servos' places and the ruddervators' [rad, trailing edge down], left and right.
    servos: [f64; 2],
    ruddervators: [f64; 2],
    throttle: f64,
    touches: Touches,
    damage: Vec<Damage>,
    whole: [bool; 4],
    stiffness: [f64; FLEX],
    inverse: Matrix<WAYS>,
    inverse_density: f64,
    loads: Loads,
    /// By each way of moving: the center of gravity's, body axes, first.
    acceleration: [f64; WAYS],
    /// What the air that goes along with the airplane takes to be sped up [N], body axes.
    taken: DVec3,
    bending: f64,
    ticks: u32,
    /// Time asked for and not yet flown [s]: less than a step either way.
    owed: f64,
    launched_from: DVec3,
}

/// The attitude of a heading, pitch and bank [rad], body to world: heading from north, clockwise.
pub fn attitude(heading: f64, pitch: f64, bank: f64) -> DQuat {
    let level = DMat3::from_cols(DVec3::Y, DVec3::X, -DVec3::Z); // Heading north: forward y, right x, down -z
    DQuat::from_mat3(&level) * DQuat::from_rotation_z(heading) * DQuat::from_rotation_y(pitch) * DQuat::from_rotation_x(bank)
}

impl Airplane {
    /// As it leaves the pilot's hand: the air already flows about it as it does at that speed. Needs `load` first.
    pub fn launched(launch: Launch, ground: &dyn Ground, air: &dyn Air, time: f64) -> Self {
        let position = DVec3::new(0.0, 0.0, ground.height(0.0, 0.0) + launch.height);
        let velocity = attitude(launch.heading, launch.pitch, 0.0) * DVec3::X * launch.speed + air.at(position, time).velocity;
        let attitude = attitude(launch.heading + launch.turned, launch.pitch + launch.raised, launch.bank);
        Self::flying(position, velocity, attitude, DVec3::ZERO, air, time)
    }

    /// In flight at a place, with its velocity over the ground (world axes) and its rates (body axes), in the flow that they have had for long.
    pub fn flying(position: DVec3, velocity: DVec3, attitude: DQuat, rates: DVec3, air: &dyn Air, time: f64) -> Self {
        let shape = SHAPE.get().expect("the airplane's tables come first: flight::airplane::load").clone();
        let motion = Motion { position, velocity, attitude, rates, flex: [0.0; FLEX], flexing: [0.0; FLEX], lags: [[0.0; STRIPS]; forces::LAGS] };
        let sample = air.at(position, time);
        let trim = NEUTRAL.get().copied().unwrap_or(0.0);
        let stiffness = shape.stiffness;
        let mut out = Self {
            inverse: shape.inverse(sample.density, &stiffness), inverse_density: sample.density, stiffness,
            position, velocity, attitude, time, motion, looks: [[DVec3::ZERO; LOOKS]; 2], wind: [sample.velocity; 2], wash: [[DVec3::ZERO; STRIPS]; 2], floor: None,
            density: sample.density, viscosity: sample.viscosity, roughness: 0.0, ordinary: false, wake: Wake::default(), motor: Motor { fold: 1.0, ..Default::default() },
            servos: [trim; 2], ruddervators: [trim; 2], throttle: 0.0, touches: Touches::new(&shape), damage: vec![], whole: [true; 4], loads: Loads::default(),
            acceleration: [0.0; WAYS], taken: DVec3::ZERO, bending: 0.0, ticks: 0, owed: 0.0, launched_from: position, shape,
        };
        let looks = out.look(air, 0.0);
        out.looks = [looks; 2];
        out.settle(DVec3::ZERO);
        out
    }

    /// Where the air is looked at now, and what it does there `ahead` seconds from now, over the shared wind.
    fn look(&self, air: &dyn Air, ahead: f64) -> [DVec3; LOOKS] {
        let m = &self.motion;
        // The leading edge at a place between two strips' middles, counted as the strips are: the same on the left as on the right
        let edge = |along: f64| {
            let i = (along as usize).min(STRIPS - 2);
            let [a, b] = [i, i + 1].map(|i| self.shape.strips[i].piece.at + self.shape.strips[i].forward * self.shape.strips[i].edge);
            a + (b - a) * (along - i as f64)
        };
        let middle = (PANEL - 1) as f64 / 2.0;
        std::array::from_fn(|k| {
            let p = match k {
                0..ACROSS => edge(k as f64 / (ACROSS - 1) as f64 * (WING - 1) as f64),
                ACROSS => edge(WING as f64 + middle),
                _ if k == ACROSS + 1 => edge((WING + PANEL) as f64 + middle),
                _ => DVec3::ZERO,
            };
            air.at(m.position + m.attitude * p + m.velocity * ahead, self.time + ahead).velocity
        })
    }

    /// The air as the strips meet it, the part `f` of the way from the last look to the next, and `g` from the last wake to the next.
    fn around(&self, f: f64, g: f64) -> Around {
        let mix = |a: DVec3, b: DVec3, f: f64| a + (b - a) * f;
        let wind = mix(self.wind[0], self.wind[1], f);
        let looks: [DVec3; LOOKS] = std::array::from_fn(|k| mix(self.looks[0][k], self.looks[1][k], f) - wind);
        let gusts = std::array::from_fn(|i| {
            let air = if i < WING {
                let along = i as f64 / (WING - 1) as f64 * (ACROSS - 1) as f64;
                let k = (along as usize).min(ACROSS - 2);
                mix(looks[k], looks[k + 1], along - k as f64)
            } else {
                looks[ACROSS + (i >= WING + PANEL) as usize]
            };
            air + mix(self.wash[0][i], self.wash[1][i], g)
        });
        Around { density: self.density, viscosity: self.viscosity, wind, gusts, smooth: self.smooth() }
    }

    /// Where the air is between the design's two, by the gusts' rms: 0 at 0.1 m/s, ordinary air; 1 at none, very smooth (judged).
    fn smooth(&self) -> f64 {
        if self.ordinary { 0.0 } else { (1.0 - self.roughness.sqrt() / 0.1).clamp(0.0, 1.0) }
    }

    fn setting(&self) -> Setting {
        Setting { ruddervators: self.ruddervators, motor: self.motor, whole: self.whole }
    }

    /// The line that the wing's wake leaves from, and its circulation.
    fn front(&self) -> Front {
        let m = &self.motion;
        let circulation = |i: usize| m.lags[forces::CIRCULATION][i];
        let node = |k: usize| {
            let (strip, at) = self.shape.nodes[2 * k];
            let Some(strip) = strip else { return m.position + m.attitude * at };
            let s = &self.shape.strips[strip];
            let (_, turn, _, _) = moved(&s.piece, m);
            let shift = s.piece.modes.iter().fold(DVec3::ZERO, |sum, mode| sum + mode.shift * m.flex[mode.way]);
            m.position + m.attitude * (at + shift + turn.cross(at - s.piece.at))
        };
        let sink = |k: usize| {
            let i = (2 * k).clamp(1, WING - 1);
            let (a, b) = (&self.shape.strips[i - 1], &self.shape.strips[i]);
            m.attitude * (a.up * self.loads.downwash[i - 1] + b.up * self.loads.downwash[i]) / 2.0
        };
        Front {
            nodes: std::array::from_fn(node),
            circulation: std::array::from_fn::<_, RINGS, _>(|k| (circulation(2 * k) + circulation(2 * k + 1)) / 2.0),
            sink: std::array::from_fn(sink),
        }
    }

    /// The flow of the wing's wake at the strips, world axes: at the tail's, and, near the ground, that of its image under it at all of them.
    fn washed(&self, front: &Front) -> [DVec3; STRIPS] {
        let m = &self.motion;
        // At the middle of every second strip, and between them in straight lines
        let flow = |k: usize| {
            let (a, b) = (&self.shape.strips[2 * k], &self.shape.strips[2 * k + 1]);
            // A quarter down the chord, where the lift turns with the flow; at the tail, whose lift the flow half a chord on counts for too, between the two
            let place = |s: &shape::Strip| moved(&s.piece, m).0 + s.forward * if 2 * k < WING { s.quarter } else { (s.quarter + s.control) / 2.0 };
            let p = m.position + m.attitude * (place(a) + place(b)) / 2.0;
            let own = if 2 * k < WING { DVec3::ZERO } else { self.wake.at(p, front) };
            // An image of the wake is the wake as the point's own image sees it
            own + self.floor.map_or(DVec3::ZERO, |(on, normal)| {
                let mirrored = |v: DVec3| v - normal * (2.0 * v.dot(normal));
                mirrored(self.wake.at(on + mirrored(p - on), front))
            })
        };
        let mut out = [DVec3::ZERO; STRIPS];
        for (first, n) in [(0, WING), (WING, PANEL), (WING + PANEL, PANEL)] {
            if first < WING && self.floor.is_none() {
                continue;
            }
            let at: Vec<DVec3> = (0..n / 2).map(|k| flow(first / 2 + k)).collect();
            for i in 0..n {
                let along = (i as f64 - 0.5) / 2.0;
                let k = (along.floor().max(0.0) as usize).min(n / 2 - 2);
                let f = along - k as f64;
                out[first + i] = at[k] * (1.0 - f) + at[k + 1] * f;
            }
        }
        out
    }

    /// Finds the ground below, if the flow about the airplane reaches it: within two spans, where an image's part is under a hundredth of the downwash.
    fn feel(&mut self, ground: &dyn Ground) {
        let p = self.motion.position;
        let height = ground.height(p.x, p.y);
        self.floor = (p.z - height < 2.0 * self.shape.span && p.z > height).then(|| (p.with_z(height), ground.normal(p.x, p.y)));
    }

    /// Lets the flow and the flexing come to rest while the airplane flies on as it does: `acceleration` is its center of gravity's, body axes.
    fn settle(&mut self, acceleration: DVec3) {
        let mut out = Loads::default();
        for round in 0..120 {
            if round % 10 == 0 {
                self.trail();
                let wash = self.washed(&self.front());
                self.wash = [wash; 2];
            }
            let around = self.around(1.0, 1.0);
            loads(&self.shape, &self.motion, &around, &self.setting(), &mut out);
            let mut moving = 0.0f64;
            for (k, (lags, targets)) in self.motion.lags.iter_mut().zip(&out.targets).enumerate() {
                // The nearest wakes answer the most to each other: no faster than they can bear
                let part = [0.22, 0.35, 0.5].get(k.wrapping_sub(forces::CIRCULATION)).copied().unwrap_or(0.5);
                for (lag, target) in lags.iter_mut().zip(targets) {
                    moving = moving.max((target - *lag).abs());
                    *lag += part * (target - *lag);
                }
            }
            let pushed = self.free(&out);
            for i in 0..FLEX {
                let inert: f64 = (0..3).map(|k| (self.shape.masses[6 + i][k] + self.density * self.shape.air[6 + i][k]) * acceleration[k]).sum();
                self.motion.flex[i] += 0.35 * ((pushed[6 + i] - inert) / self.stiffness[i] - self.motion.flex[i]);
            }
            // At rest, and the wake has seen it
            if moving < 2e-7 && round % 10 >= 4 {
                break;
            }
        }
        self.loads = out;
    }

    /// A wake as a long steady flight leaves it: along the way that the airplane came.
    fn trail(&mut self) {
        let mut front = self.front();
        let m = &self.motion;
        let through = m.attitude.inverse() * (m.velocity - self.wind[1]);
        let speed = through.length().max(0.1);
        let nodes = front.nodes.map(|p| m.attitude.inverse() * (p - m.position));
        self.wake = Wake::default();
        let mut rows = vec![];
        let (mut place, mut turned) = (m.position, m.attitude);
        let step = wake::APART / 2.0;
        for k in 1..=(wake::REACH / step) as usize {
            let back = -step / speed;
            let half = turned * DQuat::from_scaled_axis(m.rates * back / 2.0);
            place += half * through * back;
            turned = (turned * DQuat::from_scaled_axis(m.rates * back)).normalize();
            if k % 2 == 0 && (k / 2 <= wake::FINE || (k / 2) % wake::COARSE == 0) {
                let age = k as f64 * step;
                let sunk = (age + (age * age + 0.04).sqrt() - 0.2) / speed; // The time, weighted as `Wake::advance` does
                rows.push((age, std::array::from_fn(|i| {
                    let p = place + turned * nodes[i];
                    (0..6).fold(p, |p, _| p + front.sink[i] * (sunk / 6.0 * wake::slowed(p, self.floor)))
                })));
            }
        }
        for (age, nodes) in rows.into_iter().rev() {
            front.nodes = nodes;
            self.wake.leave(&front, age);
        }
    }

    /// All that pushes, but the springs: the air, the weight, and what the turning masses ask for.
    fn free(&self, loads: &Loads) -> [f64; WAYS] {
        let (s, m) = (&self.shape, &self.motion);
        let mut f = loads.ways;
        let weight = m.attitude.inverse() * (-DVec3::Z * G);
        for (i, f) in f.iter_mut().enumerate() {
            *f += (0..3).map(|k| s.masses[i][k] * weight[k]).sum::<f64>();
        }
        let power = &s.tables.header.power;
        let rotor = power.shaft() * power::inertia(power, self.motor.fold) * self.motor.speed;
        let turning = m.rates.cross(s.inertia * m.rates + rotor);
        for k in 0..3 {
            f[3 + k] -= turning[k];
        }
        // Far bent or twisted, film and sheets go taut: the springs stiffen as the square of the way (judged; nothing in flight comes near)
        for i in 0..8 {
            let far = if i % 4 < 2 { 0.3 } else { 0.5 }; // [m], [rad]
            f[6 + i] -= s.stiffness[i] * m.flex[i] * (m.flex[i] / far).powi(2);
        }
        // What flexes is thrown outward by the turning, and as it moves in the turning airplane it is swung aside, which the whole airplane must take
        for lump in &s.lumps {
            let flexing: DVec3 = lump.piece.modes.iter().map(|mode| mode.shift * m.flexing[mode.way]).sum();
            let swung = m.rates.cross(flexing) * (2.0 * lump.mass);
            let taken = lump.piece.at.cross(swung);
            for k in 0..3 {
                f[k] -= swung[k];
                f[3 + k] -= taken[k];
            }
            let out = m.rates.cross(m.rates.cross(lump.piece.at)) * lump.mass + swung;
            for mode in &lump.piece.modes {
                f[6 + mode.way] -= mode.shift.dot(out);
            }
        }
        f
    }

    /// The accelerations that all that pushes makes, the springs' own half a step on (so that they cannot run away, and lose nothing).
    fn accelerations(&self, loads: &Loads) -> [f64; WAYS] {
        let mut f = self.free(loads);
        for i in 0..FLEX {
            let (x, v) = (self.motion.flex[i], self.motion.flexing[i]);
            f[6 + i] -= self.shape.damping[i] * v + self.stiffness[i] * (x + STEP / 2.0 * v);
        }
        times(&self.inverse, &f)
    }

    /// `from` a time `part` of a step later, at accelerations that hold over all of it.
    fn moved_on(from: &Motion, a: &[f64; WAYS], loads: &Loads, attitude: DQuat, part: f64) -> Motion {
        let dt = STEP * part;
        let velocity = from.velocity + attitude * DVec3::new(a[0], a[1], a[2]) * dt;
        let rates = from.rates + DVec3::new(a[3], a[4], a[5]) * dt;
        let flexing = std::array::from_fn(|i| from.flexing[i] + a[6 + i] * dt);
        Motion {
            position: from.position + (from.velocity + velocity) / 2.0 * dt,
            attitude: (from.attitude * DQuat::from_scaled_axis((from.rates + rates) / 2.0 * dt)).normalize(),
            flex: std::array::from_fn(|i| from.flex[i] + (from.flexing[i] + flexing[i]) / 2.0 * dt),
            lags: remember(&from.lags, loads, part),
            velocity, rates, flexing,
        }
    }

    /// Flies on by `dt` [s], in steps of its own.
    pub fn step(&mut self, dt: f64, controls: &Controls, air: &dyn Air, ground: &dyn Ground) {
        self.owed += dt;
        while self.owed > STEP / 2.0 {
            self.tick(controls, air, ground);
            self.owed -= STEP;
        }
        // Between two steps the picture moves on evenly
        self.position = self.motion.position + self.motion.velocity * self.owed;
        self.velocity = self.motion.velocity;
        self.attitude = self.motion.attitude * DQuat::from_scaled_axis(self.motion.rates * self.owed);
    }

    fn tick(&mut self, controls: &Controls, air: &dyn Air, ground: &dyn Ground) {
        self.steer(controls);
        self.fly(air, ground);
    }

    /// One step with the ruddervators and the throttle where they are.
    fn fly(&mut self, air: &dyn Air, ground: &dyn Ground) {
        if self.ticks.is_multiple_of(LOOK) {
            self.breathe(air);
        }
        if self.ticks.is_multiple_of(TRAIL) {
            let front = self.front();
            if self.ticks > 0 {
                let dt = TRAIL as f64 * STEP;
                self.wake.advance(&front, self.wind[1], (self.motion.velocity - self.wind[1]).length() * dt, dt, self.floor);
            }
            self.feel(ground);
            self.wash = [self.wash[1], self.washed(&front)];
            self.touches.near(&self.motion, ground);
        }

        let power = &self.shape.clone().tables.header.power;
        let along = (self.motion.attitude.inverse() * (self.motion.velocity - self.wind[1])).dot(power.shaft());
        let (pull, battery) = self.motor.pull(power, along, self.density, self.throttle);

        // The midpoint rule: a first look at the whole step gives its middle, and what pushes there makes the step
        let part = |ticks: u32, of: u32, f: f64| ((ticks % of) as f64 + f) / of as f64;
        let mut out = std::mem::take(&mut self.loads);
        let start = self.motion.clone();
        loads(&self.shape, &start, &self.around(part(self.ticks, LOOK, 0.0), part(self.ticks, TRAIL, 0.0)), &self.setting(), &mut out);
        self.propel(&pull, &mut out);
        self.touches.push(&self.shape, &start, ground, &self.inverse, &mut out);
        let a = self.accelerations(&out);
        self.motion = Self::moved_on(&start, &a, &out, start.attitude, 0.5);
        let middle = self.motion.attitude;
        loads(&self.shape, &self.motion, &self.around(part(self.ticks, LOOK, 0.5), part(self.ticks, TRAIL, 0.5)), &self.setting(), &mut out);
        self.propel(&pull, &mut out);
        self.touches.push(&self.shape, &self.motion, ground, &self.inverse, &mut out);
        let halfway = std::mem::replace(&mut self.motion, start.clone());
        // The springs from the step's start, everything else from its middle
        let mut f = {
            self.motion.attitude = halfway.attitude;
            self.motion.rates = halfway.rates;
            self.motion.flexing = halfway.flexing;
            self.free(&out)
        };
        for i in 0..FLEX {
            f[6 + i] -= self.shape.damping[i] * start.flexing[i] + self.stiffness[i] * (start.flex[i] + STEP / 2.0 * start.flexing[i]);
        }
        let a = times(&self.inverse, &f);
        self.motion = Self::moved_on(&start, &a, &out, middle, 1.0);
        self.touches.settle(&self.motion);

        self.motor.advance(power, &pull, battery, [along, self.density, self.throttle]);
        self.acceleration = a;
        self.taken = DVec3::from_array(std::array::from_fn(|k| -self.density * self.shape.air[k].iter().zip(&a).map(|(m, a)| m * a).sum::<f64>()));
        self.loads = out;
        self.strain(&a);
        self.time += STEP;
        self.ticks = self.ticks.wrapping_add(1);
    }

    /// The propeller's force and moment on the airplane, body axes, at its disc: along its shaft, and what comes of the air that crosses it.
    fn pulled(&self, pull: &Pull) -> (DVec3, DVec3) {
        let m = &self.motion;
        let power = &self.shape.tables.header.power;
        let shaft = power.shaft();
        let disc = self.shape.body(DVec3::new(power.x, 0.0, power.axis_z));
        let through = m.attitude.inverse() * (m.velocity - self.looks[1][LOOKS - 1]) + m.rates.cross(disc);
        let across = through - shaft * through.dot(shaft);
        let (force, moment) = self.motor.across(power, through.dot(shaft), self.density);
        (shaft * pull.thrust - across * force, -shaft * pull.torque - across * moment)
    }

    /// The propeller's push and turn at its disc.
    fn propel(&self, pull: &Pull, out: &mut Loads) {
        let power = &self.shape.tables.header.power;
        let disc = self.shape.body(DVec3::new(power.x, 0.0, power.axis_z));
        let (force, moment) = self.pulled(pull);
        out.push(&shape::Piece::default(), disc, DVec3::ZERO, force, moment);
    }

    /// Looks at the air a little ahead: at the next look the wing will be there.
    fn breathe(&mut self, air: &dyn Air) {
        let ahead = LOOK as f64 * STEP;
        let here = air.at(self.motion.position, self.time);
        (self.density, self.viscosity) = (here.density, here.viscosity);
        if (self.density / self.inverse_density - 1.0).abs() > 1e-3 {
            self.inverse = self.shape.inverse(self.density, &self.stiffness);
            self.inverse_density = self.density;
        }
        self.looks = [self.looks[1], self.look(air, ahead)];
        let center = self.looks[1][LOOKS - 1];
        let gust = center - self.wind[1];
        self.wind = [self.wind[1], self.wind[1] + gust * (ahead / WIND_TIME)];
        self.roughness += (gust.length_squared() - self.roughness) * (ahead / 2.0);
    }

    /// The servos go to where the sticks and the mix of the V-tail send them, as fast as they can against the air on the ruddervators.
    fn steer(&mut self, controls: &Controls) {
        let h = &self.shape.tables.header;
        let (servo, trim) = (&h.servo, NEUTRAL.get().copied().unwrap_or(0.0));
        let elevator = trim - controls.elevator * ELEVATOR_THROW;
        let rudder = controls.rudder * RUDDER_THROW;
        self.throttle = controls.throttle;
        for (side, sign) in [(0, -1.0), (1, 1.0)] {
            // Trailing edge down on the right and up on the left pushes the tail left: the nose goes right
            let asked = (elevator + sign * rudder).clamp(-servo.travel, servo.travel);
            let step = 2.0 * servo.travel / servo.steps;
            let asked = (asked / step).round() * step;
            let force = self.hinge_force(side);
            let way = asked - self.servos[side];
            // A linear servo slows evenly with its load, and stalls at its force
            let speed = servo.speed / servo.lever * (1.0 + (force * way.signum() - servo.friction) / servo.force).clamp(0.0, 1.5);
            self.servos[side] += way.clamp(-speed * STEP, speed * STEP);
            self.ruddervators[side] = self.servos[side] + self.given_way(force);
        }
    }

    /// What the air on a ruddervator (0 left, 1 right) pushes its rod with [N], trailing edge down positive, by the plate's theory.
    fn hinge_force(&self, side: usize) -> f64 {
        let h = &self.shape.tables.header;
        let strips = &self.shape.strips[WING + side * PANEL..][..PANEL];
        let moment: f64 = strips.iter().enumerate().map(|(k, s)| {
            let i = WING + side * PANEL + k;
            let flap = (1.0 - h.tail.hinge_fraction) * s.chord;
            let alpha = self.loads.alpha[i].clamp(-0.3, 0.3);
            -self.loads.pressure[i] * flap * flap * s.skin * s.moving * (h.servo.hinge_moment * self.ruddervators[side] + self.shape.hinge_by_alpha * alpha)
        }).sum();
        moment / h.servo.lever
    }

    /// How far a ruddervator is from its servo's place [rad]: the free play is taken up on the side that the air pushes to, and the rod gives.
    fn given_way(&self, force: f64) -> f64 {
        let servo = &self.shape.tables.header.servo;
        servo.play / 2.0 * (force / 0.01).clamp(-1.0, 1.0) + servo.compliance * force
    }

    /// The bending in the wing by what pushes on it and what its masses take, and what breaks.
    fn strain(&mut self, a: &[f64; WAYS]) {
        let shape = self.shape.clone();
        let w = &shape.tables.header.wing;
        let (center, spin) = (DVec3::new(a[0], a[1], a[2]), DVec3::new(a[3], a[4], a[5]));
        let weight = self.motion.attitude.inverse() * (-DVec3::Z * G);
        let mut worst = 0.0f64;
        for half in 0..2 {
            let (mut shear, mut moment) = (0.0, 0.0);
            let mut last = 1.0;
            for n in (0..HALF).rev() {
                let i = if half == 0 { HALF - 1 - n } else { HALF + n };
                let s = &shape.strips[i];
                let mut speeding = center - weight + spin.cross(s.piece.at) + self.motion.rates.cross(self.motion.rates.cross(s.piece.at));
                let mut air = center + spin.cross(s.piece.at);
                for mode in &s.piece.modes {
                    speeding += mode.shift * a[6 + mode.way];
                    air += mode.shift * a[6 + mode.way];
                }
                moment += shear * (last - s.eta) * w.half_span;
                last = s.eta;
                shear += self.loads.normal[i] - s.mass * speeding.dot(s.up) - self.density * s.air * air.dot(s.up);
                let carries = tables::interpolate(&w.eta, &w.moment_capacity, s.eta);
                if self.whole[half] && moment.abs() > carries && n < HALF - 2 {
                    self.break_wing(half, s.eta, moment.abs(), carries);
                }
            }
            moment += shear * last * w.half_span;
            worst = if moment.abs() > worst.abs() { moment } else { worst };
        }
        self.bending = worst / w.moment_limit[0];
        // Each panel of the tail, held by its root
        let limit = shape.tables.header.tail.root_moment_capacity;
        for panel in 0..2 {
            let first = WING + panel * PANEL;
            let moment: f64 = (first..first + PANEL).map(|i| self.loads.normal[i] * shape.strips[i].eta).sum::<f64>().abs() * shape.tables.header.tail.span;
            if self.whole[2 + panel] && moment > limit {
                self.whole[2 + panel] = false;
                self.damage.push(Damage { part: ["left tail panel", "right tail panel"][panel], place: 0.0, load: moment, limit, time: self.time });
            }
        }
        // The wing's mount, by what the wing's masses and the ground at its tips pull at it, against what the air holds
        let mut pull = DVec3::ZERO;
        let mut turn = 0.0;
        for (i, s) in shape.strips[..WING].iter().enumerate() {
            let taken = (weight - center - spin.cross(s.piece.at)) * s.mass + s.up * self.loads.normal[i] + self.touches.on_strip(i, s.up);
            pull += taken;
            turn += s.piece.at.cross(taken).z;
        }
        let mount = &shape.tables.header.mount;
        for (load, limit) in [(pull.x.abs(), mount.forward), (turn.abs(), mount.yaw)] {
            if load > limit && (self.whole[0] || self.whole[1]) && self.damage.iter().all(|d| d.part != "wing mount") {
                self.damage.push(Damage { part: "wing mount", place: 0.0, load, limit, time: self.time });
                (self.whole[0], self.whole[1]) = (false, false);
            }
        }
        // The boom, clamped behind the wing, under what its flexing says
        let t = &shape.tables.header.tail;
        let bent = (self.motion.flex[8].hypot(self.motion.flex[9])) * t.boom_stiffness * (t.x_hinge - t.x_clamp);
        if bent > t.boom_moment_capacity && self.damage.iter().all(|d| d.part != "tail boom") {
            self.damage.push(Damage { part: "tail boom", place: 0.0, load: bent, limit: t.boom_moment_capacity, time: self.time });
            (self.whole[2], self.whole[3]) = (false, false);
        }
    }

    fn break_wing(&mut self, half: usize, place: f64, load: f64, limit: f64) {
        self.whole[half] = false;
        self.damage.push(Damage { part: ["left wing", "right wing"][half], place, load, limit, time: self.time });
        for k in 0..2 {
            self.stiffness[4 * half + k] *= 0.02; // It hangs by its film
        }
        self.inverse = self.shape.inverse(self.density, &self.stiffness);
    }

    /// Along the wing from the left tip (-1) to the right one (1): the place, the section's angle of attack, and the one at which its lift falls off [rad].
    pub fn along_span(&self) -> Vec<[f64; 3]> {
        let mut out: Vec<[f64; 3]> = (0..WING)
            .map(|i| {
                let (s, side) = (&self.shape.strips[i], if i < HALF { -1.0 } else { 1.0 });
                let speed = (2.0 * self.loads.pressure[i] / self.density).sqrt();
                let reynolds = self.density * speed * s.chord / self.viscosity;
                let lift = |alpha: f64| self.shape.sections[s.section][0].at(self.motion.lags[forces::AFT][i], alpha, reynolds)[0];
                // The first angle after which a twentieth of the lift is lost: the small steps before it are the laminar bubble's
                let (mut stall, mut best) = (0.0, 0.0);
                for k in 8..90 {
                    let alpha = (k as f64 * 0.25).to_radians();
                    match lift(alpha) {
                        l if l > best => (stall, best) = (alpha, l),
                        l if l < 0.95 * best => break,
                        _ => {}
                    }
                }
                [side * s.eta, self.loads.alpha[i], stall]
            })
            .collect();
        out.sort_by(|a, b| a[0].total_cmp(&b[0]));
        out
    }

    /// How fast the nose turns up and to the right, in the airplane's own axes [deg/s]: what a gyro feels.
    pub fn turning(&self) -> [f64; 2] {
        [self.motion.rates.y.to_degrees(), self.motion.rates.z.to_degrees()]
    }

    /// The elevator stick that holds the ruddervators at an elevator angle [rad, trailing edge down].
    pub fn stick_for(elevator: f64) -> f64 {
        (NEUTRAL.get().copied().unwrap_or(0.0) - elevator) / ELEVATOR_THROW
    }

    /// What has broken, in order.
    pub fn damage(&self) -> &[Damage] {
        &self.damage
    }

    pub fn telemetry(&self, air: &dyn Air, ground: &dyn Ground) -> Telemetry {
        let m = &self.motion;
        let (s, h) = (&self.shape, &self.shape.tables.header);
        let sample = air.at(m.position, self.time);
        let weight = s.mass * G;
        let through = m.velocity - self.wind[1] - (self.looks[1][LOOKS - 1] - self.wind[1]);
        let body = m.attitude.inverse() * through;
        let speed = through.length().max(1e-6);
        let nose = m.attitude * DVec3::X;
        let right = m.attitude * DVec3::Y;
        let up = m.attitude * -DVec3::Z;
        let q = 0.5 * self.density * speed * speed;
        let of_air = self.loads.wing + self.loads.tail + self.loads.body + self.taken;
        let shaft = h.power.shaft();
        let (pull, _) = self.motor.pull(&h.power, body.dot(shaft), self.density, self.throttle);
        let (pulled, _) = self.pulled(&pull);
        let way = body / speed;
        let drag = -of_air.dot(way);
        let part = |force: DVec3| -force.dot(way);
        let lift_way = (-DVec3::Z - way * (-DVec3::Z).dot(way)).normalize_or_zero();
        let side_way = way.cross(lift_way);
        let wind = m.velocity - through;
        let ground_height = ground.height(m.position.x, m.position.y);
        let coefficient = 1.0 / (q * s.area);
        let felt = DVec3::from_slice(&self.acceleration[..3]) - m.attitude.inverse() * (-DVec3::Z * G);
        let angle = |v: f64| v.to_degrees().rem_euclid(360.0) as f32;
        let (turned, turned_body) = self.drag_of_turning(speed);
        let wing_drag = part(self.loads.wing) + turned[..WING].iter().sum::<f64>();
        let (tip_left, tip_right) = (self.bend_at(-1.0), self.bend_at(1.0));
        let most = trim::most_lift(s, self.density * speed * s.chord / self.viscosity);
        let stalled = |r: std::ops::Range<usize>| {
            let (sum, area) = r.fold((0.0, 0.0), |(a, b), i| (a + self.loads.separated[i] * s.strips[i].chord * s.strips[i].skin, b + s.strips[i].chord * s.strips[i].skin));
            (sum / area) as f32
        };
        Telemetry {
            time: self.time as f32,
            hour: 0.0,
            x: m.position.x as f32,
            y: m.position.y as f32,
            z: m.position.z as f32,
            height: (m.position.z - ground_height) as f32,
            above_launch: (m.position.z - self.launched_from.z) as f32,
            altitude: standard_altitude(sample.pressure) as f32,
            vx: m.velocity.x as f32,
            vy: m.velocity.y as f32,
            vz: m.velocity.z as f32,
            airspeed: speed as f32,
            indicated_airspeed: (speed * (self.density / 1.225).sqrt()) as f32,
            ground_speed: m.velocity.truncate().length() as f32,
            alpha: body.z.atan2(body.x).to_degrees() as f32,
            beta: (body.y / speed).clamp(-1.0, 1.0).asin().to_degrees() as f32,
            bank: (-right.z).atan2(up.z).to_degrees() as f32,
            pitch: nose.z.clamp(-1.0, 1.0).asin().to_degrees() as f32,
            heading: angle(nose.x.atan2(nose.y)),
            track: angle(m.velocity.x.atan2(m.velocity.y)),
            roll_rate: m.rates.x.to_degrees() as f32,
            pitch_rate: m.rates.y.to_degrees() as f32,
            yaw_rate: m.rates.z.to_degrees() as f32,
            load_forward: (felt.x / G) as f32,
            load_right: (felt.y / G) as f32,
            load_factor: (-felt.z / G) as f32,
            climb_rate: m.velocity.z as f32,
            air_climb: wind.z as f32,
            air_relative_climb: through.z as f32,
            energy_height: (m.position.z - self.launched_from.z + m.velocity.length_squared() / (2.0 * G)) as f32,
            energy_rate: ((of_air + pulled).dot(m.attitude.inverse() * m.velocity) / weight) as f32,
            drag_loss_rate: (-drag * speed / weight) as f32,
            thrust_gain_rate: (pulled.dot(body) / weight) as f32,
            air_gain_rate: ((of_air + pulled).dot(m.attitude.inverse() * wind) / weight) as f32,
            cl: (of_air.dot(lift_way) * coefficient) as f32,
            cd: (drag * coefficient) as f32,
            cy: (of_air.dot(side_way) * coefficient) as f32,
            cd_wing_profile: (self.loads.profile * coefficient) as f32,
            cd_induced: ((wing_drag - self.loads.profile) * coefficient) as f32,
            cd_tail: ((part(self.loads.tail) + turned[WING..].iter().sum::<f64>()) * coefficient) as f32,
            cd_body: ((part(self.loads.body) + turned_body) * coefficient) as f32,
            lift_to_drag: (of_air.dot(lift_way) / drag) as f32,
            lift: of_air.dot(lift_way) as f32,
            drag: drag as f32,
            thrust: pull.thrust as f32,
            weight: weight as f32,
            reynolds: (self.density * speed * s.chord / self.viscosity) as f32,
            stall_margin: (of_air.dot(lift_way) * coefficient / most) as f32,
            stalled_left: stalled(0..HALF),
            stalled_right: stalled(HALF..WING),
            ruddervator_left: self.ruddervators[0].to_degrees() as f32,
            ruddervator_right: self.ruddervators[1].to_degrees() as f32,
            throttle: self.throttle as f32,
            rpm: (self.motor.speed * 30.0 / std::f64::consts::PI) as f32,
            voltage: self.motor.voltage as f32,
            current: self.motor.current as f32,
            charge_used: (self.motor.used / 3.6) as f32,
            charge_left: (1.0 - self.motor.used / h.power.capacity) as f32,
            power: (self.motor.voltage * self.motor.current) as f32,
            bending_share: self.bending as f32,
            tip_left: tip_left.0 as f32,
            tip_right: tip_right.0 as f32,
            twist_left: tip_left.1.to_degrees() as f32,
            twist_right: tip_right.1.to_degrees() as f32,
            wind_x: wind.x as f32,
            wind_y: wind.y as f32,
            wind_z: wind.z as f32,
            density: self.density as f32,
            gust_rms: self.roughness.sqrt() as f32,
            smooth: self.smooth() as f32,
            phase: if !self.damage.is_empty() { 3.0 } else if self.touches.resting(m) { 2.0 } else { 1.0 },
            distance: m.position.distance(DVec3::Z * (ground.height(0.0, 0.0) + 1.7)) as f32, // From the pilot's eyes
        }
    }

    /// The wing's bend [m, up] and twist [rad, nose up] at a place from the left tip (-1) to the right one (1).
    fn bend_at(&self, place: f64) -> (f64, f64) {
        let w = &self.shape.tables.header.wing;
        let half = if place < 0.0 { 0 } else { 4 };
        let of = |values: &[Vec<f64>], first: usize| (0..2).map(|k| tables::interpolate(&w.eta, &values[k], place.abs()) * self.motion.flex[half + first + k]).sum::<f64>();
        (of(&w.bend, 0), of(&w.torsion, 2) * w.sweep.cos() - of(&w.bend_slope, 0) * w.sweep.sin())
    }

    pub fn pose(&self) -> Pose {
        let at = |k: usize| self.bend_at(k as f64 / (WING_STATIONS - 1) as f64 * 2.0 - 1.0);
        Pose {
            position: self.position,
            attitude: self.attitude,
            cg: self.shape.cg,
            ruddervators: self.ruddervators,
            propeller_angle: self.motor.angle + self.motor.speed * self.owed,
            propeller_speed: self.motor.speed,
            blade_fold: self.motor.fold,
            bend: std::array::from_fn(|k| at(k).0 as f32),
            twist: std::array::from_fn(|k| at(k).1 as f32),
            boom: std::array::from_fn(|k| self.motion.flex[shape::BOOM + k]),
            broken: ["left wing", "right wing"].map(|part| self.damage.iter().find(|d| d.part == part).map_or(1.0, |d| d.place)),
            broken_tail: ["left tail panel", "right tail panel", "tail boom"].map(|part| self.damage.iter().any(|d| d.part == part)),
        }
    }
}

/// The height above the sea [m] at which the standard atmosphere has this pressure [Pa].
fn standard_altitude(pressure: f64) -> f64 {
    288.15 / 0.0065 * (1.0 - (pressure / 101325.0).powf(1.0 / 5.25588))
}
