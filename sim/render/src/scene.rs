//! What there is to see in one frame.

use flight::{Pose, Weather};
use glam::{DMat3, DQuat, DVec3};

/// Latitude of the site [rad]: Urnerboden, 46.89 N.
pub const LATITUDE: f64 = 0.81838;

pub struct Scene<'a> {
    /// [s], and since the last frame.
    pub time: f64,
    pub dt: f64,
    pub camera: Camera,
    pub weather: Weather,
    pub airplane: Pose,
    /// Where the pilot's feet are, and which way he throws it [rad].
    pub pilot: (DVec3, f64),
    /// The gusts' rms at 10 m [m/s], and the mean wind there, world axes [m/s].
    pub gust: f64,
    pub wind: DVec3,
    /// The wind near the ground round the camera: `WIND_MAP` squared values of x and y [m/s], row by row from the south-west corner at
    /// `wind_corner`, over `WIND_SIDE` metres. Empty: the last one stays.
    pub wind_map: Vec<[f32; 2]>,
    pub wind_corner: [f64; 2],
    /// The day's thermals, whose tops carry the cumulus: asked for only when the clouds' map is drawn.
    pub thermals: &'a dyn Fn() -> Vec<Thermal>,
    /// Drawn over the world: the air made visible, forces, trails.
    pub lines: Vec<Line>,
    /// What the air does to the airplane's surface, in colors on it.
    pub paint: Option<Paint>,
}

/// Colors for the airplane's own surface (shaders/airplane_paint.wgsl), and where its parts are, geometry axes [m].
#[derive(Clone, Debug)]
pub struct Paint {
    /// Places on the scale, `PAINT` texels: the wing's strips from the left tip to the right one, the tail's, each its upper side from the leading edge back, then its lower one; and round the body.
    pub texels: Vec<u8>,
    /// The scale's colors, sRGB.
    pub scale: [[u8; 4]; 256],
    /// At 17 even places from the root to the tip: the leading edge's x and the chord of the wing, and of the tail.
    pub plan: [[f32; 4]; 17],
    /// The wing's tip, y; the body's nose, x, and its length.
    pub reach: [f32; 3],
    /// A tail panel's cosine and sine of its dihedral, the hinge's z, and its span.
    pub tail: [f32; 4],
}
pub const PAINT: (u32, u32) = (64, 57);

/// How a line is drawn: in the world, behind what is nearer; over all else; or, at its first end and as wide as that, a mark that always faces the eye and is over all else: the
/// quartered disk of a center of gravity, or the ring of a neutral point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Form {
    #[default]
    World,
    Over,
    Center,
    Neutral,
}

/// A line of a width in pixels at each end, and an opacity [0 to 1]; its color linear, 1 as bright as the picture's white.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub from: DVec3,
    pub to: DVec3,
    pub color: [f32; 3],
    pub width: [f32; 2],
    /// How it moved since the last picture [m]: 0 for what stands in the world.
    pub moved: DVec3,
    pub opacity: [f32; 2],
    pub form: Form,
}

pub const WIND_MAP: u32 = 64;
pub const WIND_SIDE: f64 = 160.0;

#[derive(Clone, Copy, Debug)]
pub struct Thermal {
    /// Of its core at the ground, world axes [m]; how strong it is of a mean one's most [0 to about 1.5]; what the wind makes it lean [m per m of height].
    pub x: f64,
    pub y: f64,
    pub strength: f64,
    pub lean: [f64; 2],
    /// How high it reaches now [m over the ground], and a number of its own [0 to 1), by which some carry clouds.
    pub top: f64,
    pub chance: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: DVec3,
    /// From camera axes (x right, y up, z back) to world axes.
    pub turn: DQuat,
    /// Vertical field of view [rad].
    pub fov: f64,
    pub near: f64,
    /// The view jumped: nothing of the last frame is of use.
    pub cut: bool,
    /// Distance to what is in focus [m], and stops of exposure over what the picture asks for.
    pub focus: f64,
    pub stops: f64,
    /// Width of the lens's opening [m]; 0: all is sharp.
    pub aperture: f64,
}

impl Camera {
    pub fn looking(position: DVec3, at: DVec3, fov: f64) -> Self {
        let back = (position - at).normalize();
        let right = DVec3::Z.cross(back).normalize_or(DVec3::X);
        Self { position, turn: DQuat::from_mat3(&DMat3::from_cols(right, back.cross(right), back)), fov, near: 0.05, cut: false, focus: (at - position).length(), stops: 0.0, aperture: 0.0 }
    }
    pub fn forward(&self) -> DVec3 {
        self.turn * -DVec3::Z
    }
}

const TILT: f64 = 0.40909; // Of the equator to the ecliptic [rad]

/// The sun's longitude along the ecliptic [rad]: a circle, so at most 2 degrees off.
fn sun_longitude(day: f64) -> f64 {
    (0.98563 * (day - 173.0) + 90.0).to_radians()
}

/// From ecliptic longitude and latitude to the equator's axes: x to the vernal point, z to the pole.
fn from_ecliptic(longitude: f64, latitude: f64) -> DVec3 {
    let (l, b) = (longitude.sin_cos(), latitude.sin_cos());
    DVec3::new(b.1 * l.1, b.1 * l.0 * TILT.cos() - b.0 * TILT.sin(), b.1 * l.0 * TILT.sin() + b.0 * TILT.cos())
}

/// From the equator's axes to the world's at a local solar hour of a day of the year.
pub fn sky_turn(hour: f64, day: f64) -> DMat3 {
    let sun = from_ecliptic(sun_longitude(day), 0.0);
    let south = sun.y.atan2(sun.x) + (15.0 * (hour - 12.0)).to_radians(); // Right ascension of what stands in the south
    let (sl, cl) = LATITUDE.sin_cos();
    let row = |east: f64, toward: f64, pole: f64| DVec3::new(-east * south.sin() + toward * south.cos(), east * south.cos() + toward * south.sin(), pole);
    DMat3::from_cols(row(1.0, 0.0, 0.0), row(0.0, -sl, cl), row(0.0, cl, sl)).transpose()
}

/// Toward the sun, world axes, at a local solar hour of a day of the year.
pub fn sun_direction(hour: f64, day: f64) -> DVec3 {
    sky_turn(hour, day) * from_ecliptic(sun_longitude(day), 0.0)
}

/// Toward the moon, as it goes in 2027 (Meeus's largest terms: within 1.5 degrees).
pub fn moon_direction(hour: f64, day: f64) -> DVec3 {
    let d = 9860.5 + day + (hour - 0.6) / 24.0; // Since noon UT of 2000-01-01, the sun being 0.6 h ahead of UT here
    let turn = |start: f64, rate: f64| (start + rate * d).to_radians();
    let longitude = turn(218.316, 13.176396) + (6.289 * turn(134.963, 13.064993).sin()).to_radians();
    let latitude = (5.128 * turn(93.272, 13.229350).sin()).to_radians();
    let far = sky_turn(hour, day) * from_ecliptic(longitude, latitude);
    (far - DVec3::Z * 0.0166).normalize() // Seen from the ground, not from the Earth's middle
}

/// The moon's illuminance above the atmosphere [klx], by its phase (Allen 1976).
pub fn moon_light(hour: f64, day: f64) -> f64 {
    let from_full = (-sun_direction(hour, day).dot(moon_direction(hour, day))).clamp(-1.0, 1.0).acos().to_degrees();
    0.00032 * 10f64.powf(-0.4 * (0.026 * from_full + 4e-9 * from_full.powi(4)))
}

/// Toward what lights the land and casts its shadows, and its illuminance above the atmosphere [klx]: the sun, until even high clouds have lost it.
pub fn main_light(hour: f64, day: f64) -> (DVec3, f64) {
    let (sun, moon) = (sun_direction(hour, day), moon_direction(hour, day));
    if sun.z > -0.06 || moon.z < 0.0 { (sun, SUN) } else { (moon, moon_light(hour, day)) }
}
/// Illuminance of the sun above the atmosphere [klx].
pub const SUN: f64 = 128.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sun_stands_where_it_should() {
        let noon = sun_direction(12.0, 172.0);
        assert!((noon.z.asin().to_degrees() - (90.0 - 46.89 + 23.44)).abs() < 0.3 && noon.y < 0.0);
        assert!(sun_direction(8.0, 172.0).x > 0.0 && sun_direction(17.0, 172.0).x < 0.0); // East in the morning
        assert!(sun_direction(0.0, 172.0).z < 0.0);
        let pole = sky_turn(3.0, 40.0) * DVec3::Z;
        assert!((pole - DVec3::new(0.0, LATITUDE.cos(), LATITUDE.sin())).length() < 1e-9);
    }

    #[test]
    fn the_moon_is_new_and_full_when_it_was() {
        // 2027: new on July 4 at 3:02 UT, full on July 18 at 15:45 UT
        let apart = |day: f64, hour: f64| sun_direction(hour, day).dot(moon_direction(hour, day)).acos().to_degrees();
        assert!(apart(185.0, 3.6) < 8.0 && apart(199.0, 16.3) > 172.0, "{} {}", apart(185.0, 3.6), apart(199.0, 16.3));
        assert!(moon_light(16.3, 199.0) > 0.0002 && moon_light(3.6, 185.0) < 1e-6);
    }

    #[test]
    fn a_camera_looks_where_it_is_told() {
        let c = Camera::looking(DVec3::new(1.0, 2.0, 3.0), DVec3::new(4.0, 6.0, 3.5), 1.0);
        assert!((c.forward() - DVec3::new(3.0, 4.0, 0.5).normalize()).length() < 1e-12 && (c.turn * DVec3::Y).z > 0.9);
    }
}
