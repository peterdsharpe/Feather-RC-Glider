//! The air: wind, turbulence, thermals, and its density, at any place and time.

use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default)]
pub struct AirSample {
    /// The air's velocity over the ground [m/s], world axes.
    pub velocity: DVec3,
    /// [kg/m^3], [Pa s], [K], [Pa]
    pub density: f64,
    pub viscosity: f64,
    pub temperature: f64,
    pub pressure: f64,
}

pub trait Air {
    /// At `p` (world axes [m]) and time `t` [s since the flight's day began].
    fn at(&self, p: DVec3, t: f64) -> AirSample;
}

/// What the pilot chooses of the weather and the day. The page's panel edits this by its field names (JSON).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Weather {
    /// Local solar time [h], and the day of the year.
    pub hour: f64,
    pub day: f64,
    /// At 10 m over the meadow [m/s], and where it comes from [deg from north, clockwise].
    pub wind_speed: f64,
    pub wind_from: f64,
    /// 0: smooth air; 1: what the wind and the sun would make of it.
    pub turbulence: f64,
    /// 0: none; 1: what the sun would make of the day.
    pub thermals: f64,
    /// Of the sky [0 to 1], and the cloud base over the meadow [m].
    pub cloud_cover: f64,
    pub cloud_base: f64,
    /// Visibility [km].
    pub visibility: f64,
}

impl Default for Weather {
    fn default() -> Self {
        Self { hour: 10.5, day: 196.0, wind_speed: 1.0, wind_from: 240.0, turbulence: 1.0, thermals: 1.0, cloud_cover: 0.25, cloud_base: 1500.0, visibility: 60.0 }
    }
}

/// Still standard air over a field at `elevation` [m]: for tests, and until the weather is there.
pub struct StillAir {
    pub elevation: f64,
}

impl Air for StillAir {
    fn at(&self, p: DVec3, _t: f64) -> AirSample {
        standard(self.elevation + p.z)
    }
}

/// The standard atmosphere at a height above the sea [m], below 11 km.
pub fn standard(altitude: f64) -> AirSample {
    let temperature = 288.15 - 0.0065 * altitude;
    let pressure = 101325.0 * (temperature / 288.15).powf(5.25588);
    AirSample {
        velocity: DVec3::ZERO,
        density: pressure / (287.05 * temperature),
        viscosity: 1.458e-6 * temperature.powf(1.5) / (temperature + 110.4), // Sutherland
        temperature,
        pressure,
    }
}
