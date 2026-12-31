//! Steady flight by the flight model, straight and in turns, at the densities that the air over the valley has: for the page's diagrams. It takes
//! seconds for each, so it is done ahead.
//!
//!     gunzip -c sim/assets/flight-tables.bin.gz > tables.bin
//!     cargo run --release -p flight --example polars -- tables.bin > sim/assets/page-polars.json
//!
//! `polars[density][bank]` are rows of speed [m/s], sink [m/s], lift and drag coefficients, and the elevator stick (back positive).

use flight::{airplane::{self, trimmed}, Airplane};

fn main() {
    let path = std::env::args().nth(1).expect("the tables' path, unzipped");
    airplane::load(&std::fs::read(path).expect("the tables")).expect("the tables");
    let (densities, banks) = ([0.95, 1.05, 1.15], [0.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]);
    let round = |v: f64| (v * 1e4).round() / 1e4;
    let polars: Vec<Vec<Vec<[f64; 5]>>> = densities
        .iter()
        .map(|&density| banks.iter().map(|b: &f64| trimmed(density, b.to_radians()).iter().map(|s| [s.speed, s.sink, s.cl, s.cd, Airplane::stick_for(s.elevator)].map(round)).collect()).collect())
        .collect();
    println!("{}", serde_json::json!({ "densities": densities, "banks": banks, "polars": polars }));
}
