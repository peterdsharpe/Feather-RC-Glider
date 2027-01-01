//! One design flown with the sticks held fixed: glides, the climb and a turn, in calm air and in wind, for `sim/tables/hands_off.py`, which makes its tables, judges
//! what comes out here, and says what each flight is for.
//!
//!     cargo run --release -p flight --example hands_off -- tables.bin 2.37 3.0 4.05 [65 65] > flights.json   # Speeds of the glide, the turn and the climb [m/s];
//!         and the sensitivities of the board's gyro in pitch and yaw (`flight::gyro`), 0 to 125: none, if they are not given

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use flight::air::{Atmosphere, StillAir};
use flight::airplane::{self, ELEVATOR_THROW, RUDDER_THROW, Steady, held};
use flight::{gyro, Air, Airplane, Controls, FlatGround, Launch, Telemetry, Weather};
use glam::DVec3;
use serde_json::{Value, json};

const SEA_LEVEL: f64 = 1.225;
const MINUTE: f64 = 60.0;
/// Samples a second: of the flights, and of the small disturbances that the slow modes are taken from (`check.poles` counts on this).
const RATE: f64 = 20.0;
const MODES_RATE: f64 = 240.0;
/// The speed of the best climb at 60% throttle, over that at full: 3.47 m/s to 4.05 by the first design's model.
const GENTLE: f64 = 0.86;
/// Winds of one strength: three at each eighth of the circle. (With eight in all, a change of the servo's give by a hundredth of a degree moved a count from 8 to 5.)
const SEEDS: u64 = 24;
const CALM: StillAir = StillAir { elevation: 0.0 };

/// Of the board's gyro.
static SENSITIVITY: OnceLock<[f64; 2]> = OnceLock::new();

struct State {
    name: &'static str,
    bank: f64,
    /// Where its flights begin [m]: a minute of sinking ends over 30 m.
    from: f64,
    trim: Option<(Steady, Controls, Airplane)>,
}

/// On by `dt` with the sticks held, and the gyro's work added to them in each of the board's frames.
fn on(a: &mut Airplane, dt: f64, sticks: &Controls, air: &dyn Air) {
    let sensitivity = SENSITIVITY.get().copied().unwrap_or_default();
    if sensitivity == [0.0; 2] {
        return a.step(dt, sticks, air, &FlatGround);
    }
    let frames = (dt * gyro::FRAMES).round().max(1.0);
    for _ in 0..frames as usize {
        a.step(dt / frames, &gyro::stabilized(sticks, sensitivity, a.turning()), air, &FlatGround);
    }
}

/// Flies for `seconds` with the sticks held, or until it is down.
fn fly(mut a: Airplane, controls: &Controls, air: &dyn Air, seconds: f64, rate: f64) -> Vec<Telemetry> {
    let mut out = vec![a.telemetry(air, &FlatGround)];
    for _ in 0..(seconds * rate).round() as usize {
        on(&mut a, 1.0 / rate, controls, air);
        let t = a.telemetry(air, &FlatGround);
        out.push(t);
        if is_down(&t) {
            break;
        }
    }
    out
}

/// A minute in a wind: under clouds and without thermals, the wind's own gusts; at sea level, the nose at another eighth of the circle to the wind for each seed.
fn in_wind(a: &Airplane, controls: &Controls, wind: f64, seed: u64, at: DVec3) -> Vec<Telemetry> {
    let weather = Weather { hour: 5.0, cloud_cover: 1.0, cloud_base: 2500.0, thermals: 0.0, temperature: 15.0, wind_speed: wind, wind_from: 0.0, ..Weather::default() };
    let sea = |name: &str| (name == "world.json").then(|| br#"{"origin": [0, 0, 0]}"#.to_vec());
    let air = Atmosphere::new(&sea, &FlatGround, &weather, 100 + seed);
    fly(a.taken_to(at, [(seed as f64 * 45.0).to_radians(), 0.0, 0.0], &air, 0.0), controls, &air, MINUTE, RATE)
}

fn is_down(t: &Telemetry) -> bool {
    t.phase > 1.5 || t.height < 1.0
}

fn wrapped(degrees: f64) -> f64 {
    (degrees + 180.0).rem_euclid(360.0) - 180.0
}

/// How far the airplane is from `trim`, over the flight: the rms and the worst of each, and the mean of the last ten seconds.
fn strays(flight: &[Telemetry], trim: &Telemetry, turning: f64) -> Value {
    let mut heading = 0.0;
    let mut before = flight[0].heading as f64;
    let rows: Vec<[f64; 4]> = flight.iter().map(|t| {
        heading += wrapped(t.heading as f64 - before) - if t.time > flight[0].time { turning / RATE } else { 0.0 };
        before = t.heading as f64;
        [(t.airspeed - trim.airspeed) as f64, (t.bank - trim.bank) as f64, (t.pitch - trim.pitch) as f64, heading]
    }).collect();
    let mean = |rows: &[[f64; 4]], k: usize| rows.iter().map(|r| r[k]).sum::<f64>() / rows.len() as f64;
    let rms: [f64; 4] = std::array::from_fn(|k| (rows.iter().map(|r| r[k] * r[k]).sum::<f64>() / rows.len() as f64).sqrt());
    let worst: [f64; 4] = std::array::from_fn(|k| rows.iter().map(|r| r[k]).max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap_or(0.0));
    let last = &rows[rows.len().saturating_sub((10.0 * RATE) as usize)..];
    let end: [f64; 4] = std::array::from_fn(|k| mean(last, k));
    // How much it still swings at the end
    let swing: [f64; 4] = std::array::from_fn(|k| (last.iter().map(|r| (r[k] - end[k]).powi(2)).sum::<f64>() / last.len() as f64).sqrt());
    // More than half of the wing stalled: a quarter always is, near the trailing edge (as in `app/src/assist.rs`); each spell of it [s]
    let mut spells = vec![0.0];
    for t in flight {
        match (t.stalled_left + t.stalled_right > 1.2, spells.last_mut()) {
            (true, Some(spell)) => *spell += 1.0 / RATE,
            (false, Some(spell)) if *spell > 0.0 => spells.push(0.0),
            _ => {}
        }
    }
    let of = |f: &dyn Fn(&Telemetry) -> f64| flight.iter().map(f).sum::<f64>() / flight.len() as f64;
    json!({"rms": rms, "worst": worst, "end": end, "swing": swing, "sink": -of(&|t| t.air_relative_climb as f64), "stalls": spells.iter().filter(|s| **s > 0.0).collect::<Vec<_>>(),
        "most_bank": flight.iter().map(|t| t.bank.abs()).fold(0.0, f32::max), "most_pitch": flight.iter().map(|t| t.pitch.abs()).fold(0.0, f32::max),
        "speeds": [flight.iter().map(|t| t.airspeed).fold(f32::MAX, f32::min), flight.iter().map(|t| t.airspeed).fold(0.0, f32::max)],
        "gusts": of(&|t| (t.gust_rms as f64).powi(2)).sqrt(), "wind": of(&|t| (t.wind_x as f64).hypot(t.wind_y as f64)),
        "lowest": flight.iter().map(|t| t.height).fold(f32::MAX, f32::min), "down": flight.last().is_some_and(is_down),
        "seconds": flight.last().map_or(0.0, |t| t.time - flight[0].time)})
}

/// Speed, angle of attack, pitch rate, pitch, sideslip, roll rate, yaw rate, bank.
fn row(t: &Telemetry) -> [f64; 8] {
    [t.airspeed, t.alpha, t.pitch_rate, t.pitch, t.beta, t.roll_rate, t.yaw_rate, t.bank].map(f64::from)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |k: usize| args.get(k).and_then(|a| a.parse::<f64>().ok()).expect("tables.bin and the speeds of the glide, the turn and the climb [m/s]");
    airplane::load(&std::fs::read(&args[0]).expect("the tables, unzipped")).expect("the tables");
    let (glide, turn, climb) = (number(1), number(2), number(3));
    let sensitivity = if args.len() > 4 { [number(4), number(5)] } else { [0.0; 2] };
    SENSITIVITY.set(sensitivity).expect("once");
    // At the speed, or at the nearest that has a steady flight: the sections' tables have small steps, over which single speeds have none
    let near = [1.0, 1.005, 0.995, 1.01, 0.99, 1.02, 0.98, 1.04];
    let state = |name, speed: f64, bank: f64, throttle, from| State { name, bank, from, trim: near.iter().find_map(|share| held(SEA_LEVEL, speed * share, bank.to_radians(), throttle)).map(|(s, c, mut a)| {
        a.ordinary = true;
        // In the turn the gyro works against the turning itself: the sticks are held farther into it
        let against = gyro::stabilized(&Controls::default(), sensitivity, a.turning());
        (s, Controls { elevator: c.elevator - against.elevator, rudder: c.rudder - against.rudder, ..c }, a)
    }) };
    let states = [state("glide", glide, 0.0, 0.0, 50.0), state("fast", 3.0, 0.0, 0.0, 50.0), state("climb", climb, 0.0, 1.0, 30.0),
        state("climb60", GENTLE * climb, 0.0, 0.6, 30.0), state("turn", turn, 25.0, 0.0, 50.0)];
    let slow = state("slow", 2.4, 0.0, 0.0, 50.0);

    // Every flight is a job of its own, for as many threads as there are
    type Job<'a> = Box<dyn Fn() -> (String, Value) + Send + Sync + 'a>;
    let mut jobs: Vec<Job> = vec![];
    for s in &states {
        let Some((steady, controls, a)) = &s.trim else { continue };
        let at = DVec3::Z * s.from;
        let in_trim = a.telemetry(&CALM, &FlatGround);
        let turning = if s.bank == 0.0 { 0.0 } else { (steady.speed * (1.0 - (steady.sink / steady.speed).powi(2)).sqrt() / steady.radius).to_degrees() };
        for (what, by, ordinary) in [("undisturbed", [0.0; 3], true), ("bank +5", [0.0, 0.0, 5.0], true), ("bank -5", [0.0, 0.0, -5.0], true), ("speed +0.3", [0.0, 0.3, 0.0], true),
            ("speed -0.3", [0.0, -0.3, 0.0], true), ("very smooth", [0.0; 3], false)] {
            jobs.push(Box::new(move || {
                let mut a = a.taken_to(at, [0.0, by[1], by[2].to_radians()], &CALM, 0.0);
                a.ordinary = ordinary;
                (format!("{}/calm/{what}", s.name), strays(&fly(a, controls, &CALM, MINUTE, RATE), &in_trim, turning))
            }));
        }
        // Small disturbances, over the same flight without any: what the slow modes are taken from
        jobs.push(Box::new(move || {
            let run = |faster: f64, rolled: f64| fly(a.taken_to(at, [0.0, faster, rolled.to_radians()], &CALM, 0.0), controls, &CALM, 9.0, MODES_RATE).iter().map(row).collect::<Vec<_>>();
            let still = run(0.0, 0.0);
            let runs = [[0.05, 0.0], [-0.05, 0.0], [0.0, 1.0], [0.0, -1.0]].map(|[f, r]| run(f, r));
            // As long as all are near the trim: where it diverges, not for long
            let near = |r: &[f64; 8]| (r[0] - in_trim.airspeed as f64).abs() < 0.3 && (r[3] - in_trim.pitch as f64).abs() < 6.0 && (r[7] - in_trim.bank as f64).abs() < 6.0;
            let n = runs.iter().chain([&still]).map(|r| r.iter().position(|r| !near(r)).unwrap_or(r.len())).min().unwrap_or(0);
            let runs = runs.map(|r| r[..n].iter().zip(&still).map(|(a, b)| std::array::from_fn::<f64, 8, _>(|k| a[k] - b[k])).collect::<Vec<_>>());
            (format!("{}/modes", s.name), json!(runs))
        }));
        // The motor on and off with the sticks where they are
        for throttle in match s.name {
            "glide" => vec![1.0, 0.6],
            "climb" | "climb60" => vec![0.0],
            _ => vec![],
        } {
            jobs.push(Box::new(move || {
                let flight = fly(a.taken_to(at, [0.0; 3], &CALM, 0.0), &Controls { throttle, ..*controls }, &CALM, 10.0, RATE);
                let mut out = strays(&flight, &in_trim, 0.0);
                out["after"] = json!([1, 2, 3, 5, 10].map(|k| flight.get(k * RATE as usize).map(row)));
                (format!("{}/motor {throttle}", s.name), out)
            }));
        }
        for (wind, seed) in [2.0, 4.0].into_iter().flat_map(|w| (0..SEEDS).map(move |k| (w, k))) {
            jobs.push(Box::new(move || (format!("{}/wind {wind}/{seed}", s.name), strays(&in_wind(a, controls, wind, seed, at), &in_trim, turning))));
        }
    }
    // The throttle set to 60% at once in the faster glide, the stick let go, with more and more of a mix to the elevator [deg, trailing edges down]: the glide's trim right,
    // or three and a half off either way; in wind; and with a pilot who keeps the heading by the rudder alone
    if let Some((_, glide, a)) = &states[1].trim {
        let at = DVec3::Z * states[1].from;
        let in_trim = a.telemetry(&CALM, &FlatGround);
        for mix in (0..=12).map(|k| k as f64 / 2.0) {
            let with = move |off: f64| Controls { elevator: glide.elevator - (mix + off).to_radians() / ELEVATOR_THROW, throttle: 0.6, ..*glide };
            for off in [-3.5, 0.0, 3.5] {
                jobs.push(Box::new(move || (format!("mix/{mix}/{off}"), strays(&fly(a.taken_to(at, [0.0; 3], &CALM, 0.0), &with(off), &CALM, MINUTE, RATE), &in_trim, 0.0))));
            }
            jobs.push(Box::new(move || {
                let mut a = a.taken_to(at, [0.0; 3], &CALM, 0.0);
                let mut flight = vec![in_trim];
                for k in 1..=(60.0 * MINUTE) as usize {
                    let t = a.telemetry(&CALM, &FlatGround);
                    let bank = (0.5 * wrapped(in_trim.heading as f64 - t.heading as f64)).clamp(-15.0, 15.0);
                    on(&mut a, 1.0 / 60.0, &Controls { rudder: (0.04 * (bank - t.bank as f64) - 0.015 * t.yaw_rate as f64).clamp(-1.0, 1.0), ..with(0.0) }, &CALM);
                    if k % 3 == 0 {
                        flight.push(a.telemetry(&CALM, &FlatGround));
                    }
                    if is_down(&t) {
                        break;
                    }
                }
                (format!("mix/{mix}/straight"), strays(&flight, &in_trim, 0.0))
            }));
            if let Some((_, _, climbing)) = &states[3].trim { // From the climb, whose cell is at its mean voltage: once it has settled
                jobs.push(Box::new(move || {
                    let flight = fly(climbing.taken_to(at, [0.0; 3], &CALM, 0.0), &with(0.0), &CALM, 1.5 * MINUTE, RATE);
                    (format!("mix/{mix}/half empty"), strays(&flight[flight.len() / 3..], &in_trim, 0.0))
                }));
            }
            for seed in 0..SEEDS {
                jobs.push(Box::new(move || (format!("mix/{mix}/wind 2/{seed}"), strays(&in_wind(a, &with(0.0), 2.0, seed, at), &in_trim, 0.0))));
            }
        }
    }
    // Ten degrees of rudder at once, the elevator held
    for s in [&slow, &states[1]] {
        let Some((_, controls, a)) = &s.trim else { continue };
        jobs.push(Box::new(move || {
            let step = Controls { rudder: controls.rudder + 10f64.to_radians() / RUDDER_THROW, ..*controls };
            let rows: Vec<_> = fly(a.taken_to(DVec3::Z * s.from, [0.0; 3], &CALM, 0.0), &step, &CALM, 5.0, RATE).iter().map(row).collect();
            (format!("{}/rudder", s.name), json!([0, 1, 2, 3, 5].map(|k| rows[k * RATE as usize])))
        }));
    }

    let (next, out) = (AtomicUsize::new(0), Mutex::new(serde_json::Map::new()));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            scope.spawn(|| while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                let (name, value) = job();
                out.lock().expect("no job fails with the lock").insert(name, value);
            });
        }
    });
    let trims: serde_json::Map<String, Value> = states.iter().map(|s| (s.name.to_string(), s.trim.as_ref().map_or(Value::Null, |(t, c, a)| {
        let shown = a.telemetry(&CALM, &FlatGround);
        json!({"speed": t.speed, "sink": t.sink, "bank": t.bank.to_degrees(), "pitch": shown.pitch, "alpha": t.alpha.to_degrees(), "beta": t.beta.to_degrees(),
            "elevator": t.elevator.to_degrees(), "rudder": t.rudder.to_degrees(), "stick": c.elevator, "stalled": shown.stalled_left + shown.stalled_right, "CL": t.cl})
    }))).collect();
    // The first power, from the hand: 45% with the motor running as it leaves the hand, mixed by 1 deg at 60%, for glide trims about 3 m/s
    let first: Vec<_> = [2.7, 3.0, 3.3, 3.5].into_iter().filter_map(|v| held(SEA_LEVEL, v, 0.0, 0.0)).flat_map(|(_, c, _)| [0f64, 5.0].map(|up| {
        let mut a = Airplane::launched(Launch { height: 1.8, speed: 3.0, pitch: up.to_radians(), ..Default::default() }, &FlatGround, &CALM, 0.0);
        a.ordinary = true;
        let flight = fly(a, &Controls { elevator: c.elevator - 0.75f64.to_radians() / ELEVATOR_THROW, rudder: 0.0, throttle: 0.45 }, &CALM, 20.0, RATE);
        let over = |f: fn(&Telemetry) -> f32, most: bool| flight.iter().skip(1).map(f).fold(if most { f32::MIN } else { f32::MAX }, if most { f32::max } else { f32::min });
        json!({"lowest": over(|t| t.height, false), "peak": over(|t| t.pitch, true), "slowest": over(|t| t.airspeed, false), "fastest": over(|t| t.airspeed, true), "rise": flight.last().map(|t| t.height - 1.8), "down": flight.last().is_some_and(is_down)})
    })).collect();
    // The elevator that trims 60% throttle, over speed [m/s, deg]: with more than its most, no steady flight is left
    let powered: Vec<_> = (0..16).filter_map(|k| held(SEA_LEVEL, 2.6 + 0.2 * k as f64, 0.0, 0.6)).map(|(s, _, _)| [s.speed, s.elevator.to_degrees()]).collect();
    println!("{}", json!({"trims": trims, "powered": powered, "first": first, "flights": *out.lock().expect("all jobs are done")}));
}
