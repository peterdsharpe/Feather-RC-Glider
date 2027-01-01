//! Feather's flight: the airplane as a rigid body with a flexing wing, the air it flies in and the ground it lands on.
//!
//! Axes. World: x east, y north, z up [m], its origin on the ground at the pilot's feet. Body: x forward, y right, z down, about the
//! center of gravity. Geometry (the design's and the CAD's): x aft, y right, z up, from the leading edge of the wing's root.
//! SI units and radians throughout; what the pilot reads is converted where it is shown.

pub mod air;
pub mod airplane;
pub mod ground;
pub mod gyro;
pub mod telemetry;

pub use air::{Air, AirSample, Weather};
pub use airplane::{Airplane, Controls, Damage, Launch, Pose, Steady};
pub use ground::{FlatGround, Ground, Surface};
pub use telemetry::Telemetry;

pub const G: f64 = 9.80665;

/// From body axes (forward, right, down) to geometry axes (aft, right, up), and back: the same turn of half a circle about y.
pub fn body_to_geometry(v: glam::DVec3) -> glam::DVec3 {
    glam::dvec3(-v.x, v.y, -v.z)
}
