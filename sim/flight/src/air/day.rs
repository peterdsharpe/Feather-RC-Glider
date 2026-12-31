//! What the sun and the hour make of the air over the meadow: heat, the depth of the mixed layer, stability, temperature.

use glam::DVec3;

use super::{Weather, standard};
use crate::G;

/// Latitude of the site [rad], and von Karman's constant.
const LATITUDE: f64 = 0.81838;
pub const KAPPA: f64 = 0.4;
/// Roughness length of the meadow [m]: grass of 10 to 30 cm.
pub const MEADOW: f64 = 0.03;
/// A cubic metre of the valley's air warms by 1 K with this [J].
const HEAT_CAPACITY: f64 = 1050.0;

/// Toward the sun, world axes, at a local solar hour of a day of the year.
pub fn sun_direction(hour: f64, day: f64) -> DVec3 {
    let declination = (0.39795 * (0.98563 * (day - 173.0)).to_radians().cos()).asin();
    let angle = (15.0 * (hour - 12.0)).to_radians(); // West of south
    let (sd, cd, sl, cl) = (declination.sin(), declination.cos(), LATITUDE.sin(), LATITUDE.cos());
    DVec3::new(-cd * angle.sin(), sd * cl - cd * sl * angle.cos(), sd * sl + cd * cl * angle.cos()).normalize()
}

/// The sun's light [W/m^2] on a plane across it, and the sky's on a level one, under clouds.
pub fn light(sun: DVec3, cloud_cover: f64) -> (f64, f64) {
    if sun.z <= 0.0 {
        return (0.0, 0.0);
    }
    let clear = 1.0 - 0.75 * cloud_cover.powf(3.4); // Of all light at the ground (Kasten and Czeplak 1980)
    let beam = 1000.0 * 0.75f64.powf((1.0 / sun.z.max(0.03)).powf(0.678)); // Clear sky, 1,400 m up (Meinel)
    let direct = beam * (1.0 - cloud_cover);
    (direct, ((beam * sun.z + 90.0 * sun.z) * clear - direct * sun.z).max(0.0))
}

/// The heat that dry-ish meadow gives to the air [W/m^2] of the light that falls on it: about a quarter (the rest is reflected, evaporates
/// water, or warms the soil), less what it radiates to a clear sky. Over alpine valley floors in July 100 to 250 at midday are measured.
pub fn heat_flux(light: f64, cloud_cover: f64) -> f64 {
    0.27 * light - 30.0 * (1.0 - 0.7 * cloud_cover)
}

#[derive(Clone, Debug)]
pub struct Day {
    pub sun: DVec3,
    /// Into the air from level, unshaded ground [W/m^2]; negative at night.
    pub heat_flux: f64,
    /// Depth of the layer that the sun has mixed [m], and the convective velocity in it [m/s] (Deardorff).
    pub mixed_depth: f64,
    pub w_star: f64,
    /// Over the meadow: friction velocity [m/s], and one over the Obukhov length [1/m], positive in stable air.
    pub u_star: f64,
    pub inverse_obukhov: f64,
    /// Temperature [K], pressure [Pa], density and viscosity at every `TABLE_STEP` from `TABLE_BASE` over the meadow.
    table: Vec<[f64; 4]>,
    /// What stability takes from the logarithm of the wind's profile, at every `PSI_STEP` of the height's logarithm from `PSI_FROM`.
    psi: Vec<f64>,
}

const PSI_STEP: f64 = 0.1;
const PSI_FROM: f64 = -8.0;

const TABLE_STEP: f64 = 20.0;
const TABLE_BASE: f64 = -600.0;

impl Day {
    /// `elevation`: of the meadow over the sea [m].
    pub fn new(weather: &Weather, elevation: f64) -> Self {
        let cover = weather.cloud_cover.clamp(0.0, 1.0);
        let flux_at = |hour: f64| {
            let sun = sun_direction(hour, weather.day);
            let (direct, diffuse) = light(sun, cover);
            heat_flux(direct * sun.z + diffuse, cover)
        };
        let heat_flux = flux_at(weather.hour);

        // The layer that the morning's heat has mixed: it grows into air that is 8 K/km warmer than mixed air up to 300 m (the night's
        // inversion) and 4 K/km above, and draws in a fifth of its own heat from there
        let step = 0.1;
        let warmth = 1.4 / HEAT_CAPACITY * (0..(weather.hour / step) as usize).map(|i| flux_at(i as f64 * step).max(0.0) * step * 3600.0).sum::<f64>();
        let inversion = 0.5 * 0.008 * 300.0 * 300.0;
        let depth = if warmth < inversion { (2.0 * warmth / 0.008).sqrt() } else { (300.0f64.powi(2) + 2.0 * (warmth - inversion) / 0.004).sqrt() };
        // No higher than the ridges, over which the wind takes it away, nor than the clouds
        let mixed_depth = depth.clamp(30.0, 1500.0).min(weather.cloud_base.max(100.0));

        let kelvin = weather.temperature + 273.15;
        let buoyancy = |flux: f64| G / kelvin * flux / HEAT_CAPACITY; // [m^2/s^3]
        let w_star = if heat_flux > 0.0 { (buoyancy(heat_flux) * mixed_depth).cbrt() } else { 0.0 };

        // Friction and stability answer to one another. Under the sun the thermals' own inflow rubs too, a calm day's included; at night the
        // ground cannot take more heat than the wind brings down: the air is then as stable as turbulence survives in
        let speed = (weather.wind_speed.powi(2) + (0.6 * w_star).powi(2)).sqrt().max(0.05);
        let (mut u_star, mut inverse_obukhov) = (0.0, 0.0);
        for _ in 0..30 {
            u_star = 0.5 * (u_star + KAPPA * speed / profile(10.0, MEADOW, inverse_obukhov));
            let new = -KAPPA * buoyancy(heat_flux) / u_star.max(1e-3).powi(3);
            inverse_obukhov = 0.5 * (inverse_obukhov + new.clamp(-0.5, 0.05));
        }

        let night = ((-heat_flux) / 30.0).clamp(0.0, 1.0);
        let lapse = |z: f64| -> f64 {
            // [K/m] of cooling upward
            if heat_flux > 0.0 && z < mixed_depth { 0.0098 } else if z < 300.0 { 0.0018 } else { 0.0058 }
        };
        let near_ground = |z: f64| {
            // Over the temperature at 2 m [K]: the sun's hot skin of air, and the cold pool of a clear night
            let z = z.max(0.0);
            if heat_flux > 0.0 { 2.0 * heat_flux / 200.0 * ((-z / 8.0).exp() - 0.78) } else { 4.0 * night * (1.0 - (-z / 30.0).exp()) }
        };
        let pressure = standard(elevation).pressure;
        let n = ((3600.0 - TABLE_BASE) / TABLE_STEP) as usize;
        let mut column = vec![0.0; n];
        let zero = (-TABLE_BASE / TABLE_STEP) as usize;
        let height = |i: usize| TABLE_BASE + i as f64 * TABLE_STEP;
        column[zero] = kelvin;
        for i in zero + 1..n {
            column[i] = column[i - 1] - lapse(height(i) - 0.5 * TABLE_STEP) * TABLE_STEP;
        }
        for i in (0..zero).rev() {
            column[i] = column[i + 1] + lapse(0.0) * TABLE_STEP;
        }
        let scale = |i: usize, j: usize| (-G / (287.05 * 0.5 * (column[i] + column[j])) * (height(j) - height(i))).exp();
        let mut pressures = vec![pressure; n];
        for i in zero + 1..n {
            pressures[i] = pressures[i - 1] * scale(i - 1, i);
        }
        for i in (0..zero).rev() {
            pressures[i] = pressures[i + 1] * scale(i + 1, i);
        }
        let table = (0..n)
            .map(|i| {
                let t = column[i] + if i >= zero { near_ground(height(i)) } else { near_ground(0.0) };
                [t, pressures[i], pressures[i] / (287.05 * t), 1.458e-6 * t.powf(1.5) / (t + 110.4)] // Sutherland
            })
            .collect();
        Self { sun: sun_direction(weather.hour, weather.day), heat_flux, mixed_depth, w_star, u_star, inverse_obukhov, table, psi: (0..170).map(|i| psi((PSI_FROM + i as f64 * PSI_STEP).exp() * inverse_obukhov)).collect() }
    }

    /// Temperature [K], pressure [Pa], density [kg/m^3] and viscosity [Pa s] at a height over the meadow: between points 20 m apart (error below 1e-5).
    #[inline]
    pub fn state(&self, z: f64) -> [f64; 4] {
        let at = ((z - TABLE_BASE) / TABLE_STEP).clamp(0.0, (self.table.len() - 2) as f64);
        let (i, f) = (at as usize, at.fract());
        let (a, b) = (&self.table[i], &self.table[i + 1]);
        std::array::from_fn(|k| a[k] + f * (b[k] - a[k]))
    }

    /// The mean wind's shape over the height above ground of a roughness, times friction velocity over von Karman's constant.
    pub fn profile(&self, height: f64, roughness: f64) -> f64 {
        let (top, bottom) = ((height.max(0.0) + roughness).ln(), roughness.ln());
        let psi = |log: f64| {
            let u = ((log - PSI_FROM) / PSI_STEP).clamp(0.0, 168.0);
            let (i, f) = (u as usize, u.fract());
            self.psi[i] + f * (self.psi[i + 1] - self.psi[i])
        };
        top - bottom - psi(top) + psi(bottom)
    }
}

/// Monin and Obukhov's correction: Businger and Dyer in unstable air, Holtslag and De Bruin (1988) in stable; of the height over Obukhov's length.
fn psi(zeta: f64) -> f64 {
    if zeta < 0.0 {
        let x = (1.0 - 16.0 * zeta).sqrt().sqrt();
        2.0 * ((1.0 + x) / 2.0).ln() + ((1.0 + x * x) / 2.0).ln() - 2.0 * x.atan() + std::f64::consts::FRAC_PI_2
    } else {
        -(0.7 * zeta + 0.75 * (zeta - 14.3) * (-0.35 * zeta).exp() + 10.72)
    }
}

/// `Day::profile`, before there is a day.
fn profile(height: f64, roughness: f64, inverse_obukhov: f64) -> f64 {
    let height = height.max(0.0);
    ((height + roughness) / roughness).ln() - psi((height + roughness) * inverse_obukhov) + psi(roughness * inverse_obukhov)
}

/// The cube root of a positive number: in WebAssembly twice as quick as the library's.
#[inline]
pub fn cube_root(x: f64) -> f64 {
    (x.ln() / 3.0).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(hour: f64) -> Day {
        Day::new(&Weather { hour, cloud_cover: 0.1, cloud_base: 2500.0, ..Weather::default() }, 1349.0)
    }

    /// Rotach and Weigel (Riviera valley, MAP 1999, August) and other alpine valleys in summer: sensible heat 100 to 250 W/m^2 at noon over the
    /// floor, w* of 1 to 2 m/s, a mixed layer that is some hundred metres deep in the morning and reaches about the ridges after noon.
    #[test]
    fn the_day_is_a_july_day_in_the_alps() {
        let day = [6.0, 8.0, 10.0, 13.0, 16.0, 18.5, 22.0].map(at);
        for d in &day {
            println!("H {:4.0} W/m2, zi {:5.0} m, w* {:.2}, u* {:.3}, 1/L {:+.4}", d.heat_flux, d.mixed_depth, d.w_star, d.u_star, d.inverse_obukhov);
        }
        assert!(day[0].heat_flux < 40.0 && (30.0..250.0).contains(&day[0].mixed_depth));
        assert!((40.0..130.0).contains(&day[1].heat_flux) && (150.0..700.0).contains(&day[1].mixed_depth));
        assert!((100.0..250.0).contains(&day[3].heat_flux) && (1.4..2.4).contains(&day[3].w_star) && day[3].mixed_depth > 1000.0);
        assert!(day[6].w_star == 0.0 && day[6].inverse_obukhov > 0.0 && day[3].inverse_obukhov < 0.0);
    }

    #[test]
    fn the_air_stands_on_itself() {
        let d = at(12.0);
        let ([t, p, rho, _], [_, above, _, _]) = (d.state(0.0), d.state(100.0));
        assert!((rho - p / (287.05 * t)).abs() < 1e-12 && (1.0..1.1).contains(&rho), "{rho}");
        assert!(((p - above) / (rho * G * 100.0) - 1.0).abs() < 0.01);
        assert!(at(5.0).state(60.0)[0] > at(5.0).state(2.0)[0]); // The morning's inversion
    }

    #[test]
    fn the_wind_grows_with_height_as_measured() {
        let neutral = profile(10.0, 0.03, 0.0) / profile(1.0, 0.03, 0.0);
        assert!((neutral - (10.03f64 / 0.03).ln() / (1.03f64 / 0.03).ln()).abs() < 1e-9);
        let (sunny, night) = (profile(10.0, 0.03, -0.05) / profile(1.0, 0.03, -0.05), profile(10.0, 0.03, 0.05) / profile(1.0, 0.03, 0.05));
        for (h, rough) in [(0.0, 0.03), (0.2, 0.1), (3.0, 0.03), (15.0, 1.0)] {
            let day = at(12.0);
            assert!((day.profile(h, rough) - profile(h, rough, day.inverse_obukhov)).abs() < 0.002);
        }
        assert!(sunny < neutral && neutral < night && profile(0.0, 0.03, 0.05).abs() < 1e-12);
    }
}
