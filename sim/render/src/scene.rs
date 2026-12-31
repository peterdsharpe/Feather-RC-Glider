//! What there is to see in one frame.

use flight::{Pose, Weather};
use glam::{DMat3, DQuat, DVec3};

/// Latitude of the site [rad]: Urnerboden, 46.89 N.
pub const LATITUDE: f64 = 0.81838;

pub struct Scene {
    /// [s], and since the last frame.
    pub time: f64,
    pub dt: f64,
    pub camera: Camera,
    pub weather: Weather,
    pub airplane: Pose,
    /// The gusts' rms at 10 m [m/s], and the mean wind there, world axes [m/s].
    pub gust: f64,
    pub wind: DVec3,
    /// The wind near the ground round the camera: `WIND_MAP` squared values of x and y [m/s], row by row from the south-west corner at
    /// `wind_corner`, over `WIND_SIDE` metres. Empty: the last one stays.
    pub wind_map: Vec<[f32; 2]>,
    pub wind_corner: [f64; 2],
    /// The day's thermals, whose tops carry the cumulus.
    pub thermals: Vec<Thermal>,
    /// Drawn over the world: the air made visible, forces, trails.
    pub lines: Vec<Line>,
}

/// A line of a width in pixels at each end, and an opacity [0 to 1]; its color linear, 1 as bright as the picture's white.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub from: DVec3,
    pub to: DVec3,
    pub color: [f32; 3],
    pub width: [f32; 2],
    pub opacity: [f32; 2],
}

pub const WIND_MAP: u32 = 64;
pub const WIND_SIDE: f64 = 160.0;

#[derive(Clone, Copy, Debug)]
pub struct Thermal {
    /// Of its core at the ground, world axes [m]; radius [m]; how strong it is of its life's most [0 to 1]; what the wind makes it lean [m per m of height].
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub strength: f64,
    pub lean: [f64; 2],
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

/// Toward the sun, world axes, at a local solar hour of a day of the year.
pub fn sun_direction(hour: f64, day: f64) -> DVec3 {
    let declination = (0.39795 * (0.98563 * (day - 173.0)).to_radians().cos()).asin();
    let angle = (15.0 * (hour - 12.0)).to_radians(); // West of south
    let (sd, cd, sl, cl) = (declination.sin(), declination.cos(), LATITUDE.sin(), LATITUDE.cos());
    DVec3::new(-cd * angle.sin(), sd * cl - cd * sl * angle.cos(), sd * sl + cd * cl * angle.cos()).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sun_stands_where_it_should() {
        let noon = sun_direction(12.0, 172.0);
        assert!((noon.z.asin().to_degrees() - (90.0 - 46.89 + 23.44)).abs() < 0.3 && noon.y < 0.0);
        assert!(sun_direction(8.0, 172.0).x > 0.0 && sun_direction(17.0, 172.0).x < 0.0); // East in the morning
        assert!(sun_direction(0.0, 172.0).z < 0.0);
    }

    #[test]
    fn a_camera_looks_where_it_is_told() {
        let c = Camera::looking(DVec3::new(1.0, 2.0, 3.0), DVec3::new(4.0, 6.0, 3.5), 1.0);
        assert!((c.forward() - DVec3::new(3.0, 4.0, 0.5).normalize()).length() < 1e-12 && (c.turn * DVec3::Y).z > 0.9);
    }
}
