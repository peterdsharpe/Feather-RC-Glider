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
        field("day", "Day of the year", "", [90.0, 300.0, 1.0], "It sets how high the sun climbs, and so how much it heats the ground."),
        field("wind_speed", "Wind", "m/s", [0.0, 8.0, 0.1], "The mean wind 10 m above the launch point; it is weaker behind trees and houses. Feather glides at about 2.5 m/s: a stronger wind carries it away."),
        field("wind_from", "Wind from", "deg", [0.0, 360.0, 5.0], "Clockwise from north. Along the valley is 65 (up from Linthal) or 245 (down from the Klausen pass)."),
        field("turbulence", "Turbulence", "", [0.0, 2.0, 0.05], "1 is natural for this wind and this sun, 0 is smooth air."),
        field("thermals", "Thermals", "", [0.0, 2.0, 0.05], "1 is natural for this day. 0 turns off the thermals and the slope winds."),
        field("cloud_cover", "Clouds", "", [0.0, 1.0, 0.05], "The share of the sky that they cover. Clouds shade the ground, and so weaken the thermals."),
        field("cloud_base", "Cloud base", "m", [300.0, 3000.0, 50.0], "Height above the meadow. It is low in moist air, and the thermals end there."),
        field("visibility", "Visibility", "km", [2.0, 150.0, 1.0], "How far you can see through the haze."),
        field("temperature", "Temperature", "deg C", [-10.0, 32.0, 1.0], "At 2 m above the meadow. Warm air is thinner: with 10 degrees more, the glider flies and sinks 2% faster."),
        field("seed", "Other gusts", "", [1.0, 99.0, 1.0], "Each number gives other gusts and thermals, in the same weather."),
    ];

    /// Days to fly in, by the names pilots have for them; and what each teaches. The first is for the first flight.
    pub fn presets() -> Vec<(&'static str, Weather, &'static str)> {
        let of = |hour, wind_speed, wind_from, cloud_cover, cloud_base, temperature| Weather { hour, wind_speed, wind_from, cloud_cover, cloud_base, temperature, ..Self::default() };
        vec![
            ("Gentle morning", Weather { turbulence: 0.5, thermals: 0.3, ..of(7.5, 0.5, 65.0, 0.15, 1500.0, 17.0) }, "A little mist, a light breeze, and hardly a gust: good for first flights."),
            ("Dawn calm", of(5.5, 0.2, 245.0, 0.05, 2000.0, 7.0), "The air is still. The glider shows its own sink, and every mistake of its pilot."),
            ("First thermals", of(8.5, 0.5, 65.0, 0.1, 1300.0, 13.0), "The first thermals are small, narrow, and gentle: turn tightly."),
            ("Strong midday", of(12.5, 1.0, 65.0, 0.35, 1700.0, 21.0), "Wide lift up to the clouds, and strong sink between them: fly fast through it."),
            ("Evening glide", of(17.0, 0.4, 65.0, 0.15, 2000.0, 19.0), "The last sun on the meadow: the lift is weak, wide, and slow. In a quarter of an hour the mountains’ shadow arrives."),
            ("Evening calm", of(18.5, 0.3, 245.0, 0.15, 2000.0, 16.0), "The valley lies in shadow, and the air is smooth again: good for timing long glides."),
            ("Breezy", of(10.0, 3.0, 245.0, 0.5, 1500.0, 14.0), "As much wind as Feather can fly against: launch into it, and stay upwind of where you want to land."),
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
