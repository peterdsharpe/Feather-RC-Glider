//! Flights for `sim/tables/check.py` to hold against the design's own model: writes them as JSON.
//!
//!     gunzip -c sim/assets/flight-tables.bin.gz > /somewhere/flight-tables.bin
//!     cargo run --release -p flight --example check -- /somewhere/flight-tables.bin > flights.json

use flight::airplane::{self, trimmed, trimmed_at};
use flight::air::StillAir;
use flight::{Airplane, Controls, FlatGround, Launch, Steady};
use serde_json::{Value, json};

const SEA_LEVEL: f64 = 1.225;

fn polar(found: &[Steady]) -> Value {
    json!(found.iter().map(|s| json!({
        "speed": s.speed, "sink": s.sink, "CL": s.cl, "CD": s.cd, "alpha": s.alpha.to_degrees(), "elevator": s.elevator.to_degrees(),
        "rudder": s.rudder.to_degrees(), "beta": s.beta.to_degrees(), "radius": s.radius,
    })).collect::<Vec<_>>())
}

/// Flies on for some seconds and keeps what the telemetry says, `rate` times a second.
fn record(mut airplane: Airplane, controls: impl Fn(f64) -> Controls, seconds: f64, rate: f64) -> Value {
    let (air, ground) = (StillAir { elevation: -1000.0 }, FlatGround);
    let mut rows = vec![];
    for k in 0..(seconds * rate) as usize {
        let t = airplane.telemetry(&air, &ground);
        rows.push(json!([k as f64 / rate, t.airspeed, t.alpha, t.beta, t.pitch, t.bank, t.roll_rate, t.pitch_rate, t.yaw_rate, t.climb_rate, t.tip_right, t.twist_right, t.rpm, t.thrust, t.voltage, t.load_factor]));
        airplane.step(1.0 / rate, &controls(k as f64 / rate), &air, &ground);
    }
    json!(rows)
}

fn main() {
    let path = std::env::args().nth(1).expect("the tables' path, unzipped");
    airplane::load(&std::fs::read(path).expect("the tables")).expect("the tables");
    let turns: Vec<Value> = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0].iter().map(|b: &f64| json!({"bank": b, "polar": polar(&trimmed(SEA_LEVEL, b.to_radians()))})).collect();
    let (air, ground) = (StillAir { elevation: -1000.0 }, FlatGround);
    let trimmed = |speed: f64| trimmed_at(Launch { height: 1000.0, speed, pitch: 0.0, heading: 0.0 }, 0.0, &ground, &air, 0.0);
    let glide = trimmed(2.4).map(|a| record(a, |_| Controls::default(), 20.0, 60.0));
    println!("{}", json!({"polar": polar(&airplane::trimmed(SEA_LEVEL, 0.0)), "turns": turns, "glide": glide}));
}
