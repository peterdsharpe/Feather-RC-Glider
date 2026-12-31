//! Numbers of the air for `sim/world/wind_check.py`, which draws them: `cargo run --release --example air -- out.json`, from `sim/`.

use flight::air::Atmosphere;
use flight::{Air, FlatGround, Ground, Weather, ground::Terrain};
use glam::{DVec2, DVec3, dvec2, dvec3};
use serde_json::{Value, json};

fn asset(name: &str) -> Option<Vec<u8>> {
    // The Python beside unpacks what is packed
    std::fs::read(std::path::Path::new(&std::env::args().nth(2)?).join(name)).ok()
}

fn air(weather: Weather) -> Atmosphere {
    Atmosphere::new(&asset, ground().as_ref(), &weather, 1)
}

/// Without the valley: what the surface layer's own is.
fn flat(weather: Weather) -> Atmosphere {
    Atmosphere::new(&|_| None, &FlatGround, &weather, 1)
}

fn ground() -> Box<dyn Ground> {
    Terrain::read(&mut |name| asset(name)).map_or_else(|| Box::new(FlatGround) as _, |t| Box::new(t) as _)
}

/// A point that flies as Feather does: 2.4 m/s and 0.18 m/s of sink at sea level, more by the load factor to 3/2 in a turn, and by the thin air. Its pilot
/// feels what the air gives and does what gliders do: straight on through sink, a circle where it rises, wider where the lift grows and tighter where it
/// fails; and stays within 300 m of his box.
fn soar(air: &Atmosphere, ground: &dyn Ground, begin: f64, heading: f64, start: f64) -> [f64; 2] {
    const DT: f64 = 0.1;
    let thin = (1.225 / air.at(DVec3::ZERO, 0.0).density).sqrt();
    let (mut p, mut heading) = (dvec3(0.0, 0.0, start + ground.height(0.0, 0.0)), heading);
    let (mut lift, mut slow, mut circling, mut since) = (0.0, 0.0, false, 0.0);
    let (mut best, mut time) = (start, 0.0);
    while p.z > ground.height(p.x, p.y) && time < 1800.0 {
        let bank: f64 = if circling { (25.0 - 160.0f64 * (lift - slow)).clamp(8.0, 40.0) } else { 0.0 };
        let load: f64 = 1.0 / bank.to_radians().cos();
        let (speed, sink) = (2.45 * thin * load.sqrt(), 0.185 * thin * load.powf(1.5));
        let v = air.at(p, begin + time).velocity;
        p += (dvec3(heading.sin() * speed, heading.cos() * speed, -sink) + v) * DT;
        (lift, slow) = (lift + (v.z - lift) * DT / 0.8, slow + (v.z - slow) * DT / 4.0);
        since += DT;
        let home = -dvec2(p.x, p.y);
        if circling {
            heading += 9.81 * bank.to_radians().tan() / speed * DT;
            if slow < 0.0 && since > 15.0 || home.length() > 450.0 {
                (circling, since) = (false, 0.0);
            }
        } else {
            if home.length() > 300.0 {
                let want = home.x.atan2(home.y);
                let turn = (want - heading + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                heading += turn.clamp(-1.0 * DT, 1.0 * DT);
            }
            if lift > 0.3 && since > 6.0 && home.length() < 400.0 {
                (circling, since, slow) = (true, 0.0, lift);
            }
        }
        best = best.max(p.z - ground.height(0.0, 0.0));
        time += DT;
    }
    [time, best]
}

fn main() {
    let mut out = serde_json::Map::new();
    let ground = ground();
    let over = |x: f64, y: f64, h: f64| dvec3(x, y, ground.height(x, y) + h);
    let clear = |hour: f64| Weather { hour, cloud_cover: 0.1, cloud_base: 2500.0, ..Weather::default() };

    let days: Vec<Value> = (0..69)
        .map(|i| {
            let a = flight::air::Day::new(&clear(4.0 + 0.25 * i as f64), 1349.0);
            json!([4.0 + 0.25 * i as f64, a.heat_flux, a.mixed_depth, a.w_star, a.u_star, a.inverse_obukhov])
        })
        .collect();
    out.insert("day".into(), json!(days));

    // The wind and the gusts by height, of 2 m/s: at dawn, at noon, under clouds
    for (name, weather) in [("dawn", clear(5.0)), ("noon", clear(12.5)), ("overcast", Weather { cloud_cover: 1.0, hour: 7.0, ..clear(7.0) })] {
        let a = air(Weather { wind_speed: 2.0, ..weather });
        let rows: Vec<[f64; 3]> = (0..60).map(|i| 0.05 * 1.16f64.powi(i)).map(|h| [h, a.mean_wind(over(0.0, 0.0, h)).truncate().length(), a.gust_rms(over(0.0, 0.0, h))]).collect();
        out.insert(format!("profile {name}"), json!(rows));
    }

    // Lines along the wind through one moment: 0.25 m apart
    let a = flat(Weather { wind_speed: 4.0, wind_from: 270.0, thermals: 0.0, cloud_cover: 1.0, ..clear(6.0) });
    for z in [2.0, 10.0, 40.0] {
        let lines: Vec<Vec<[f32; 3]>> = (0..24)
            .map(|k| (0..4096).map(|i| a.at(dvec3(i as f64 * 0.25 - 512.0, k as f64 * 31.7 - 380.0, z), 137.0 * k as f64).velocity.as_vec3().to_array()).collect())
            .collect();
        out.insert(format!("line {z:.1}"), json!(lines));
        out.insert(format!("friction {z:.1}"), json!(a.day.u_star));
    }

    // What rises: 50 m up, and through a section
    let a = air(Weather { wind_speed: 1.0, ..clear(12.5) });
    let n = 161;
    let plan: Vec<f64> = (0..n * n).map(|i| a.updraft_at(over((i % n) as f64 * 10.0 - 800.0, (i / n) as f64 * 10.0 - 800.0, 50.0), 3000.0)).collect();
    let section: Vec<f32> = (0..n * 81).map(|i| a.at(over((i % n) as f64 * 10.0 - 800.0, 0.0, (i / n) as f64 * 5.0), 3000.0).velocity.z as f32).collect();
    out.insert("plan".into(), json!(plan));
    out.insert("section".into(), json!(section));

    // Allen's thermals and these, over the distance from the core, 40 m up: the mean round each that is in its prime
    let still = flat(Weather { wind_speed: 0.0, turbulence: 0.0, ..clear(12.5) });
    let mut rings = vec![[0.0; 2]; 60];
    for step in 0..60 {
        let t = 1000.0 + 211.0 * step as f64;
        for thermal in still.thermals(t).iter().filter(|h| h.top > 400.0 && h.strength > 0.5) {
            // Its core at that height: where it rises most
            let w = |x: f64, y: f64| still.updraft_at(dvec3(x, y, 40.0), t);
            let mut core = dvec2(thermal.x, thermal.y);
            for reach in [60.0, 30.0, 12.0, 5.0] {
                core = (0..25).map(|k| core + dvec2((k % 5 - 2) as f64, (k / 5 - 2) as f64) * reach / 2.0).max_by(|a, b| w(a.x, a.y).total_cmp(&w(b.x, b.y))).unwrap_or(core);
            }
            if w(core.x, core.y) < 0.1 * still.day.w_star {
                continue; // Its source is spent, and it has left this height
            }
            for (i, ring) in rings.iter_mut().enumerate() {
                for k in 0..8 {
                    let q = core + DVec2::from_angle(k as f64 * 0.785) * i as f64 * 2.0;
                    ring[0] += w(q.x, q.y);
                    ring[1] += 1.0;
                }
            }
        }
    }
    out.insert("rings".into(), json!(rings.iter().enumerate().map(|(i, r)| [2.0 * i as f64, r[0] / r[1]]).collect::<Vec<_>>()));
    out.insert("rings day".into(), json!([still.day.w_star, still.day.mixed_depth]));

    // How long and how high Feather would stay up from 60 m, by the hour, sent off along the valley, up and down in turns
    for hour in [6.0, 8.0, 10.0, 13.0, 16.0, 18.0] {
        let a = air(Weather { hour, wind_speed: 0.7, wind_from: 65.0, ..Weather::default() });
        let flights: Vec<[f64; 2]> = (0..40).map(|k| soar(&a, ground.as_ref(), 1000.0 + 311.0 * k as f64, (65.0 + 180.0 * (k % 2) as f64).to_radians(), 60.0)).collect();
        out.insert(format!("soar {hour}"), json!(flights));
    }
    let path = std::env::args().nth(1).unwrap_or("air.json".into());
    if let Err(e) = std::fs::write(&path, Value::Object(out).to_string()) {
        eprintln!("{path}: {e}");
    }
}
