//! Where the picture is taken from.

use flight::{Ground, Pose};
use glam::{DMat3, DQuat, DVec3};
use render::Camera;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, PartialEq, Debug)]
enum View {
    Pilot,
    Chase,
    Onboard,
    Orbit,
}

/// Something that follows what it is told without a jolt: a critically damped spring.
#[derive(Clone, Copy)]
struct Follower {
    at: DVec3,
    rate: DVec3,
}

impl Follower {
    /// `quick`: the spring's own frequency [rad/s]. The exact solution, so that no frame is too long for it.
    fn follow(&mut self, target: DVec3, quick: f64, dt: f64) {
        let off = self.at - target;
        let (fade, j) = ((-quick * dt).exp(), (self.rate + off * quick) * dt);
        self.at = target + (off + j) * fade;
        self.rate = (self.rate - j * quick) * fade;
    }
}

/// The eyes of someone who stands behind the launch and to its right, where the pilot does not hide the airplane [m back, left, and over the ground].
const EYES: [f64; 3] = [3.2, -1.3, 1.68];
/// Where the pilot stands from his airplane, held out by his right hand [m back, left]: its tail passes beside his head.
const PILOT: [f64; 2] = [0.5, 0.34];

pub struct Cameras {
    view: View,
    /// How the pilot has turned the view [rad] and zoomed it.
    turn: [f64; 2],
    zoom: f64,
    /// Which way the airplane is thrown [rad], from the origin.
    heading: f64,
    /// Where the eyes look (a direction), what the chase camera hangs on, and which way is behind it (a direction).
    gaze: Follower,
    anchor: Follower,
    behind: Follower,
    size: f64,
    cut: bool,
    /// Of the camera, world axes [m, m/s]: where the sound is heard.
    pub position: DVec3,
    pub velocity: DVec3,
    pub right: DVec3,
}

impl Default for Cameras {
    fn default() -> Self {
        let none = Follower { at: DVec3::ZERO, rate: DVec3::ZERO };
        Self { view: View::Chase, turn: [0.0; 2], zoom: 1.0, heading: 0.0, gaze: none, anchor: none, behind: none, size: 1.0, cut: true, position: DVec3::ZERO, velocity: DVec3::ZERO, right: DVec3::X }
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
        self.zoom = (self.zoom * zoom).clamp(0.25, 12.0);
    }
    /// A new flight, from the origin toward a heading [rad].
    pub fn launched(&mut self, heading: f64) {
        (self.heading, self.cut) = (heading, true);
    }
    /// So far back from the launch and to its left, on the ground.
    fn behind_launch(&self, [back, left]: [f64; 2], ground: &dyn Ground) -> DVec3 {
        let (s, c) = self.heading.sin_cos();
        let (x, y) = (-back * s - left * c, -back * c + left * s);
        DVec3::new(x, y, ground.height(x, y))
    }
    /// The pilot's feet, and the way that he throws it.
    pub fn pilot(&self, ground: &dyn Ground) -> (DVec3, f64) {
        (self.behind_launch(PILOT, ground), self.heading)
    }

    /// `velocity`: the airplane's over the ground [m/s].
    pub fn at(&mut self, pose: &Pose, velocity: DVec3, ground: &dyn Ground, dt: f64) -> Camera {
        let cut = std::mem::take(&mut self.cut);
        let nose = pose.attitude * DVec3::X;
        // Which way it goes, level: by its path, or by its nose while it hardly moves
        let level = |v: DVec3| v.with_z(0.0);
        let course = (level(velocity) + level(nose) * 0.8).normalize_or(self.behind.at.normalize_or(DVec3::Y));
        let eyes = self.behind_launch([EYES[0], EYES[1]], ground) + DVec3::Z * EYES[2];
        let (toward, far) = ((pose.position - eyes).normalize_or(DVec3::Y), (pose.position - eyes).length().max(0.3));
        let size = (1.5 / far / 0.16).clamp(0.05, 0.75); // [rad] A sixth of the picture's height to the span
        if cut {
            self.gaze = Follower { at: toward, rate: DVec3::ZERO };
            self.anchor = Follower { at: pose.position, rate: velocity };
            self.behind = Follower { at: course, rate: DVec3::ZERO };
            self.size = size;
        }
        // Eyes that pursue what moves: nearly without lag at a steady rate, 0.2 s late at a change of it
        let passing = ((velocity - toward * velocity.dot(toward)) / far).clamp_length_max(1.5);
        self.gaze.follow(toward + passing * 0.32, 5.0, dt);
        self.anchor.follow(pose.position + velocity * (2.0 / 9.0), 9.0, dt);
        self.behind.follow(course, 2.2, dt);
        self.size = (self.size.ln() + (size.ln() - self.size.ln()) * (1.0 - (-dt / 1.2).exp())).exp();

        let around = |middle: DVec3, distance: f64, heading: f64, up: f64| {
            let (h, e) = (heading + self.turn[0], (up - self.turn[1]).clamp(-1.45, 1.45));
            let from = middle - DVec3::new(h.sin() * e.cos(), h.cos() * e.cos(), -e.sin()) * distance;
            let (floor, high) = (ground.height(from.x, from.y), 0.3);
            let over = from.z - floor; // Never under the grass, and no kink where it would have been
            from.with_z(floor + 0.5 * (over + high + ((over - high).powi(2) + 0.02).sqrt()))
        };
        let mut camera = match self.view {
            View::Pilot => {
                let fov = self.size / self.zoom; // As by glasses that keep the airplane at a size to see its attitude by
                let mut c = Camera::looking(eyes, eyes + self.gaze.at.normalize_or(toward) * far, fov.clamp(0.02, 1.2));
                c.turn = DQuat::from_rotation_z(-self.turn[0]) * c.turn * DQuat::from_rotation_x(self.turn[1]);
                c
            }
            View::Chase => {
                let back = self.behind.at.normalize_or(course);
                let from = around(self.anchor.at, 2.7 / self.zoom, back.x.atan2(back.y), 0.2);
                Camera::looking(from, self.anchor.at + back * 0.3 - DVec3::Z * (0.22 / self.zoom), 0.8) // Aimed low: the instruments are at the bottom
            }
            // As by a 28 mm lens at f/4 on 24 x 36 mm
            View::Orbit => Camera { aperture: 0.007, ..Camera::looking(around(pose.position, 1.9 / self.zoom, 2.2, 0.25), pose.position, 0.7) },
            View::Onboard => {
                let eye = pose.position + pose.attitude * render::airplane::ONBOARD;
                let body = DQuat::from_mat3(&DMat3::from_cols(DVec3::Y, -DVec3::Z, -DVec3::X)); // Camera axes in the body's: right, up, back
                let mut c = Camera::looking(DVec3::X, DVec3::ZERO, (1.2 / self.zoom).clamp(0.1, 1.9));
                c.position = eye;
                c.turn = pose.attitude * DQuat::from_rotation_z(self.turn[0]) * DQuat::from_rotation_y(self.turn[1]) * body;
                (c.near, c.focus) = (0.02, 100.0);
                c
            }
        };
        camera.cut = cut;
        let moved = camera.position - self.position;
        self.velocity = if cut || dt <= 0.0 { DVec3::ZERO } else { self.velocity.lerp(moved / dt, 0.3) };
        self.position = camera.position;
        self.right = camera.turn * DVec3::X;
        camera
    }
}

/// An angle as the short way round, from -PI to PI.
pub fn short(angle: f64) -> f64 {
    (angle + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight::{airplane::attitude, FlatGround};

    fn pose(position: DVec3, heading: f64) -> Pose {
        Pose::still(position, attitude(heading, 0.0, 0.0))
    }

    #[test]
    fn every_view_looks_at_the_airplane_from_over_the_ground() {
        for view in ["pilot", "chase", "orbit"] {
            let mut cameras = Cameras::default();
            cameras.choose(view);
            let v = DVec3::new(2.4, 0.0, -0.2);
            for i in 0..600 {
                let p = DVec3::new(4.0, 3.0, 2.1) + v * i as f64 / 60.0;
                let c = cameras.at(&pose(p, PI / 2.0), v, &FlatGround, 1.0 / 60.0);
                assert!(c.position.z > 0.29, "{view}: {}", c.position.z);
                let off = c.forward().angle_between(p - c.position);
                assert!(off < 0.16, "{view} looks {off} rad past it at {i}");
            }
        }
    }

    #[test]
    fn a_turn_does_not_jolt_the_chase() {
        let mut cameras = Cameras::default();
        let (mut last, mut jolt) = (None::<[DVec3; 2]>, 0.0f64);
        for i in 0..900 {
            let h = (i as f64 / 60.0 - 3.0).max(0.0) * 1.2; // From straight ahead into a turn at once
            let v = DVec3::new(h.sin(), h.cos(), 0.0) * 2.4;
            let c = cameras.at(&pose(DVec3::new(-(h.cos()) * 2.0, h.sin() * 2.0, 20.0), h), v, &FlatGround, 1.0 / 60.0);
            if let Some([a, b]) = last {
                if i > 185 {
                    jolt = jolt.max((c.position - 2.0 * a + b).length() * 3600.0);
                }
                last = Some([c.position, a]);
            } else {
                last = Some([c.position, c.position]);
            }
        }
        assert!(jolt < 60.0, "{jolt} m/s^2");
    }

    #[test]
    fn angles_go_the_short_way() {
        assert!((short(3.5 * PI) + PI / 2.0).abs() < 1e-12 && (short(-0.2) + 0.2).abs() < 1e-12);
    }
}
