//! The airplane. For now a point that glides straight: the interface that the rest is built against.

use glam::{DMat3, DQuat, DVec3};

use crate::{Air, Ground, G, Telemetry};

/// The pilot's sticks, -1 to 1 (throttle 0 to 1): elevator, back positive; rudder, right positive.
#[derive(Clone, Copy, Debug, Default)]
pub struct Controls {
    pub elevator: f64,
    pub rudder: f64,
    pub throttle: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Launch {
    /// Hand height over the ground [m], airspeed along the nose [m/s], pitch and heading [rad].
    pub height: f64,
    pub speed: f64,
    pub pitch: f64,
    pub heading: f64,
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
}

pub const WING_STATIONS: usize = 33;

#[derive(Clone)]
pub struct Airplane {
    pub position: DVec3,
    pub velocity: DVec3,
    pub attitude: DQuat,
    pub time: f64,
}

/// The attitude of a heading, pitch and bank [rad], body to world: heading from north, clockwise.
pub fn attitude(heading: f64, pitch: f64, bank: f64) -> DQuat {
    let level = DMat3::from_cols(DVec3::Y, DVec3::X, -DVec3::Z); // Heading north: forward y, right x, down -z
    DQuat::from_mat3(&level) * DQuat::from_rotation_z(heading) * DQuat::from_rotation_y(pitch) * DQuat::from_rotation_x(bank)
}

impl Airplane {
    pub fn launched(launch: Launch, ground: &dyn Ground, air: &dyn Air, time: f64) -> Self {
        let position = DVec3::new(0.0, 0.0, ground.height(0.0, 0.0) + launch.height);
        let attitude = attitude(launch.heading, launch.pitch, 0.0);
        Self { position, velocity: attitude * DVec3::X * launch.speed + air.at(position, time).velocity, attitude, time }
    }

    pub fn step(&mut self, dt: f64, _controls: &Controls, air: &dyn Air, ground: &dyn Ground) {
        let wind = air.at(self.position, self.time).velocity;
        self.velocity = self.attitude * DVec3::new(2.37, 0.0, 0.18) + wind;
        self.position += self.velocity * dt;
        self.position.z = self.position.z.max(ground.height(self.position.x, self.position.y) + 0.05);
        self.time += dt;
    }

    pub fn telemetry(&self, air: &dyn Air, ground: &dyn Ground) -> Telemetry {
        let sample = air.at(self.position, self.time);
        let through = self.velocity - sample.velocity;
        Telemetry {
            time: self.time as f32,
            x: self.position.x as f32,
            y: self.position.y as f32,
            z: self.position.z as f32,
            height: (self.position.z - ground.height(self.position.x, self.position.y)) as f32,
            airspeed: through.length() as f32,
            energy_height: (self.position.z + self.velocity.length_squared() / (2.0 * G)) as f32,
            density: sample.density as f32,
            phase: 1.0,
            ..Default::default()
        }
    }

    pub fn pose(&self) -> Pose {
        Pose {
            position: self.position,
            attitude: self.attitude,
            cg: DVec3::new(0.104, 0.0, 0.0),
            ruddervators: [0.0; 2],
            propeller_angle: 0.0,
            propeller_speed: 0.0,
            blade_fold: 1.0,
            bend: [0.0; WING_STATIONS],
            twist: [0.0; WING_STATIONS],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attitudes_turn_as_a_pilot_says() {
        let close = |a: DVec3, b: DVec3| assert!((a - b).length() < 1e-12, "{a} is not {b}");
        close(attitude(0.0, 0.0, 0.0) * DVec3::X, DVec3::Y); // North
        close(attitude(std::f64::consts::FRAC_PI_2, 0.0, 0.0) * DVec3::X, DVec3::X); // East
        assert!((attitude(1.0, 0.2, 0.0) * DVec3::X).z > 0.0); // Nose up
        assert!((attitude(1.0, 0.0, 0.3) * DVec3::Y).z < 0.0); // Right wing down
    }
}
