//! The model against what is known: the design's own numbers, closed forms, and what cannot be otherwise.

use super::*;
use crate::air::{AirSample, StillAir, standard};
use crate::{FlatGround, Surface};

/// Sea level, high over it.
const HIGH: StillAir = StillAir { elevation: -1000.0 };

fn ready() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/flight-tables.bin.gz");
        let out = std::process::Command::new("gunzip").args(["-c", path]).output().expect("gunzip");
        load(&out.stdout).expect("sim/assets/flight-tables.bin.gz, from sim/tables/aero.py");
    });
}

fn gliding(speed: f64) -> Airplane {
    ready();
    trimmed_at(Launch { height: 1000.0, speed, pitch: 0.0, heading: 0.0 }, 0.0, &FlatGround, &HIGH, 0.0).expect("a trimmed glide")
}

fn fly(airplane: &mut Airplane, controls: Controls, seconds: f64) {
    for _ in 0..(seconds * 60.0).round() as usize {
        airplane.step(1.0 / 60.0, &controls, &HIGH, &FlatGround);
    }
}

#[test]
fn attitudes_turn_as_a_pilot_says() {
    let close = |a: DVec3, b: DVec3| assert!((a - b).length() < 1e-12, "{a} is not {b}");
    close(attitude(0.0, 0.0, 0.0) * DVec3::X, DVec3::Y); // North
    close(attitude(std::f64::consts::FRAC_PI_2, 0.0, 0.0) * DVec3::X, DVec3::X); // East
    assert!((attitude(1.0, 0.2, 0.0) * DVec3::X).z > 0.0); // Nose up
    assert!((attitude(1.0, 0.0, 0.3) * DVec3::Y).z < 0.0); // Right wing down
}

#[test]
fn polar() {
    ready();
    for s in trimmed(1.225, 0.0) {
        println!("{:.3} sink {:.4} cl {:.3} cd {:.4} alpha {:.2} elev {:.2} rud {:.3} beta {:.3}", s.speed, s.sink, s.cl, s.cd, s.alpha.to_degrees(), s.elevator.to_degrees(), s.rudder.to_degrees(), s.beta.to_degrees());
    }
}

#[test]
fn hands_off() {
    let mut a = gliding(2.4);
    for k in 0..60 {
        let t = a.telemetry(&HIGH, &FlatGround);
        println!("{:.2} V {:.3} al {:.2} th {:.2} bank {:.2} q {:.2} climb {:.3} tip {:.4} tw {:.2} n {:.2} cl {:.3} cdp {:.4} cdi {:.4} t {:.4} b {:.4}", k as f64 * 0.25, t.airspeed, t.alpha, t.pitch, t.bank, t.pitch_rate, t.climb_rate, t.tip_right, t.twist_right, t.load_factor, t.cl, t.cd_wing_profile, t.cd_induced, t.cd_tail, t.cd_body);
        fly(&mut a, Controls::default(), 0.25);
    }
}

fn show(a: &Airplane, ground: &dyn Ground) {
    let t = a.telemetry(&HIGH, ground);
    println!("{:.2} x {:.2} y {:.2} z {:.3} V {:.2} al {:.1} be {:.1} th {:.1} bank {:.1} hd {:.0} p {:.0} q {:.0} r {:.0} n {:.2} bend {:.2} tip {:.3} {:.3} rpm {:.0} T {:.3} fold {:.2} ph {} {:?}", t.time, t.x, t.y, t.z, t.airspeed, t.alpha, t.beta, t.pitch, t.bank, t.heading, t.roll_rate, t.pitch_rate, t.yaw_rate, t.load_factor, t.bending_share, t.tip_left, t.tip_right, t.rpm, t.thrust, a.motor.fold, t.phase, a.damage.first());
}

fn scenario(name: &str, mut a: Airplane, ground: &dyn Ground, seconds: f64, every: usize, controls: impl Fn(f64) -> Controls) {
    println!("--- {name}");
    for k in 0..(seconds * 60.0) as usize {
        if k % every == 0 {
            show(&a, ground);
        }
        a.step(1.0 / 60.0, &controls(k as f64 / 60.0), &HIGH, ground);
    }
    show(&a, ground);
}

#[test]
fn scenarios() {
    ready();
    let low = |speed: f64, pitch: f64, height: f64| Airplane::launched(Launch { height, speed, pitch, heading: 0.0 }, &FlatGround, &HIGH, 0.0);
    scenario("launch to landing", low(2.6, 0.0, 1.8), &FlatGround, 12.0, 20, |_| Controls::default());
    scenario("dive into the ground", low(5.0, -1.0, 4.0), &FlatGround, 3.0, 6, |_| Controls::default());
    scenario("full throttle", gliding(2.4), &FlatGround, 10.0, 20, |_| Controls { throttle: 1.0, ..Default::default() });
    scenario("rudder", gliding(2.6), &FlatGround, 8.0, 20, |_| Controls { rudder: 0.4, ..Default::default() });
    scenario("stall and spin", gliding(2.4), &FlatGround, 10.0, 20, |t| Controls { elevator: 1.0, rudder: if t > 1.0 { 1.0 } else { 0.0 }, ..Default::default() });
    scenario("inverted", {
        let mut a = gliding(3.0);
        a.motion.attitude *= DQuat::from_rotation_x(3.1);
        a
    }, &FlatGround, 5.0, 20, |_| Controls::default());
    scenario("tail slide", {
        let mut a = gliding(3.0);
        a.motion.attitude = attitude(0.0, 1.5, 0.0);
        a.motion.velocity = DVec3::Z * 1.0;
        a
    }, &FlatGround, 5.0, 12, |_| Controls::default());
    scenario("dive", {
        let mut a = gliding(3.0);
        a.motion.attitude = attitude(0.0, -1.5, 0.0);
        a
    }, &FlatGround, 5.0, 12, |_| Controls { elevator: -1.0, ..Default::default() });
}
