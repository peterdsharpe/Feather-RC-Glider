//! What the pilot chooses of the weather and the day.

use serde::{Deserialize, Serialize};

/// The page's panel edits this by its field names (JSON); `Weather::FIELDS` says what each is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    /// Over the meadow, at 2 m [deg C].
    pub temperature: f64,
    /// Another number, another air of the same kind.
    pub seed: f64,
}

/// A row of the page's panel.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Field {
    pub name: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub help: &'static str,
}

const fn field(name: &'static str, label: &'static str, unit: &'static str, range: [f64; 3], help: &'static str) -> Field {
    Field { name, label, unit, min: range[0], max: range[1], step: range[2], help }
}

impl Default for Weather {
    fn default() -> Self {
        Self {
            hour: 10.5,
            day: 196.0,
            wind_speed: 1.0,
            wind_from: 240.0,
            turbulence: 1.0,
            thermals: 1.0,
            cloud_cover: 0.25,
            cloud_base: 1500.0,
            visibility: 60.0,
            temperature: 17.0,
            seed: 1.0,
        }
    }
}

impl Weather {
    pub const FIELDS: &'static [Field] = &[
        field("hour", "Time of day", "h", [4.0, 21.0, 0.25], "Solar time: the sun stands in the south at 12. The clock in Urnerboden shows about 1 h 25 min more in summer."),
        field("day", "Day of the year", "", [90.0, 300.0, 1.0], "196 is the 15th of July: how high the sun climbs, and so how much it heats the ground."),
        field("wind_speed", "Wind", "m/s", [0.0, 8.0, 0.1], "The mean wind 10 m over the launch, but for the lee of trees and houses. Feather glides at 2.4 m/s: more wind than that carries it off."),
        field("wind_from", "Wind from", "deg", [0.0, 360.0, 5.0], "Clockwise from north. Along the valley is 65 (up from Linthal) or 245 (down from the Klausen pass)."),
        field("turbulence", "Turbulence", "", [0.0, 2.0, 0.05], "1 is what this wind and this sun would make; 0 is smooth air."),
        field("thermals", "Thermals", "", [0.0, 2.0, 0.05], "1 is what the sun would make of this day; 0 turns off thermals and the winds that the slopes make."),
        field("cloud_cover", "Clouds", "", [0.0, 1.0, 0.05], "The part of the sky they cover. Clouds take the sun from the ground, and so weaken the thermals."),
        field("cloud_base", "Cloud base", "m", [300.0, 3000.0, 50.0], "Over the meadow. Moist air has a low one; the thermals end there."),
        field("visibility", "Visibility", "km", [2.0, 150.0, 1.0], "How far one sees through the haze."),
        field("temperature", "Temperature", "deg C", [-10.0, 32.0, 1.0], "At 2 m over the meadow. Warm air is thinner: 10 degrees more make the glider fly and sink 2% faster."),
        field("seed", "Another day", "", [1.0, 99.0, 1.0], "Another number puts other gusts and thermals into the same weather."),
    ];

    /// Days to fly in, by the names pilots have for them; and what each teaches.
    pub fn presets() -> Vec<(&'static str, Weather, &'static str)> {
        let of = |hour, wind_speed, wind_from, cloud_cover, cloud_base, temperature| Weather { hour, wind_speed, wind_from, cloud_cover, cloud_base, temperature, ..Self::default() };
        vec![
            ("Dawn calm", of(5.5, 0.2, 245.0, 0.05, 2000.0, 7.0), "The air stands. The glider shows its own sink, and every error of the pilot's."),
            ("First thermals", of(8.5, 0.5, 65.0, 0.1, 1300.0, 13.0), "Small, narrow and gentle: turn tight, and stay low enough to land by the chair."),
            ("Strong midday", of(12.5, 1.0, 65.0, 0.35, 1700.0, 21.0), "Wide lift to the clouds, and sink between that a light glider must run from."),
            ("Evening glide", of(17.0, 0.4, 65.0, 0.15, 2000.0, 19.0), "The last sun on the meadow: the lift is weaker, wide and slow. In a quarter of an hour the shadow of the mountains is here."),
            ("Evening calm", of(18.5, 0.3, 245.0, 0.15, 2000.0, 16.0), "The valley lies in shadow and the air is smooth again: a glide from height takes as long as the glider is good."),
            ("Breezy", of(10.0, 3.0, 245.0, 0.5, 1500.0, 14.0), "As much wind as Feather can fly against: launch into it, and never let it get behind you."),
            ("Slope wind", of(11.5, 0.8, 65.0, 0.15, 1900.0, 20.0), "The sun draws the air up the slope north of the meadow: fly along the slope, not into it."),
            ("Overcast", of(11.0, 1.5, 245.0, 1.0, 900.0, 11.0), "Hardly any sun: weak, broken lift, and the wind's own gusts."),
            ("Foehn", of(14.0, 3.5, 285.0, 0.4, 2500.0, 24.0), "A wind from the south falls over the ridges and turns along the valley: sink, rotors and gusts. Not a day for 67 grams."),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_panel_has_every_field_and_the_presets_lie_in_it() {
        let names = |w: &Weather| serde_json::to_value(w).unwrap().as_object().unwrap().clone();
        let mut listed: Vec<_> = Weather::FIELDS.iter().map(|f| f.name.to_string()).collect();
        let mut held: Vec<_> = names(&Weather::default()).keys().cloned().collect();
        listed.sort();
        held.sort();
        assert_eq!(listed, held);
        for (name, weather, _) in Weather::presets() {
            for field in Weather::FIELDS {
                let v = names(&weather)[field.name].as_f64().unwrap();
                assert!((field.min..=field.max).contains(&v), "{name}: {} is {v}", field.name);
            }
        }
    }
}
