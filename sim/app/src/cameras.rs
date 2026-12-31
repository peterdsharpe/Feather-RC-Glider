//! Where the picture is taken from.

use flight::{Ground, Pose};
use glam::{DQuat, DVec3};
use render::Camera;

#[derive(Clone, Copy, PartialEq, Debug)]
enum View {
    Pilot,
    Chase,
    Onboard,
    Orbit,
}

pub struct Cameras {
    view: View,
    /// How the pilot has turned the view [rad] and zoomed it.
    turn: [f64; 2],
    zoom: f64,
    heading: f64,
    cut: bool,
}

impl Default for Cameras {
    fn default() -> Self {
        Self { view: View::Chase, turn: [0.0; 2], zoom: 1.0, heading: f64::NAN, cut: true }
    }
}

impl Cameras {
    pub fn choose(&mut self, name: &str) {
        self.view = match name {
            "pilot" => View::Pilot,
            "onboard" => View::Onboard,
            "orbit" => View::Orbit,
            _ => View::Chase,
        };
        (self.turn, self.zoom, self.cut) = ([0.0; 2], 1.0, true);
    }
    pub fn look(&mut self, right: f64, up: f64, zoom: f64) {
        self.turn = [self.turn[0] + right, (self.turn[1] + up).clamp(-1.4, 1.4)];
        self.zoom = (self.zoom * zoom).clamp(0.2, 12.0);
    }
    pub fn cut(&mut self) {
        (self.cut, self.heading) = (true, f64::NAN);
    }

    pub fn at(&mut self, pose: &Pose, ground: &dyn Ground, dt: f64) -> Camera {
        let forward = pose.attitude * DVec3::X;
        let heading = forward.x.atan2(forward.y);
        if self.heading.is_nan() {
            self.heading = heading;
        }
        let behind = (heading - self.heading + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        self.heading += behind * (1.0 - (-dt / 0.6).exp());
        let around = |distance: f64, heading: f64, up: f64| {
            let (h, e) = (heading + self.turn[0], up - self.turn[1]);
            let from = pose.position - DVec3::new(h.sin() * e.cos(), h.cos() * e.cos(), -e.sin()) * distance;
            from.with_z(from.z.max(ground.height(from.x, from.y) + 0.15))
        };
        let mut camera = match self.view {
            View::Pilot => {
                let eye = DVec3::new(-0.4, -0.3, ground.height(-0.4, -0.3) + 1.7);
                Camera::looking(eye, pose.position, 0.75 / self.zoom)
            }
            View::Chase => Camera::looking(around(2.6 / self.zoom, self.heading, 0.18), pose.position, 0.8),
            View::Orbit => Camera::looking(around(1.8 / self.zoom, 2.2, 0.25), pose.position, 0.7),
            View::Onboard => {
                let eye = pose.position + pose.attitude * DVec3::new(-0.02, 0.0, -0.09);
                let body = DQuat::from_mat3(&glam::DMat3::from_cols(DVec3::Y, -DVec3::Z, -DVec3::X)); // Camera axes in the body's: right, up, back
                let mut c = Camera::looking(DVec3::X, DVec3::ZERO, 1.2 / self.zoom);
                c.position = eye;
                c.turn = pose.attitude * DQuat::from_rotation_z(self.turn[0]) * DQuat::from_rotation_y(self.turn[1]) * body;
                c.near = 0.02;
                c
            }
        };
        camera.cut = std::mem::take(&mut self.cut);
        camera
    }
}
