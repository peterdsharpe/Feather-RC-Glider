//! The air: wind, turbulence, thermals, and its density, at any place and time. `AIR.md` has the models, their sources, and their checks.

mod atmosphere;
mod day;
mod terrain;
mod thermals;
mod turbulence;
mod weather;

use glam::DVec3;

pub use atmosphere::Atmosphere;
pub use day::{sun_direction, Day};
pub use thermals::Thermal;
pub use weather::{Field, Weather};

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
    /// The velocity alone, for many places far apart: what a leaf that drifts there would do.
    fn drift(&self, p: DVec3, t: f64) -> DVec3 {
        self.at(p, t).velocity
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
