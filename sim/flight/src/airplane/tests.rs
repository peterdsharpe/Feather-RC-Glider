//! The model against what is known: the design's own numbers, closed forms, and what cannot be otherwise.

use super::*;
use crate::air::{AirSample, StillAir, standard};
use crate::FlatGround;

/// Sea level, high over it.
const HIGH: StillAir = StillAir { elevation: -1000.0 };

fn unzipped(name: &str) -> Vec<u8> {
    std::process::Command::new("gunzip").args(["-c", &format!("{}/../assets/{name}", env!("CARGO_MANIFEST_DIR"))]).output().expect("gunzip").stdout
}

fn ready() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        load(&unzipped("flight-tables.bin.gz")).expect("sim/assets/flight-tables.bin.gz, from sim/tables/aero.py");
    });
}

fn gliding(speed: f64) -> Airplane {
    ready();
    trimmed_at(Launch { height: 1000.0, speed, pitch: 0.0, heading: 0.0, ..Default::default() }, 0.0, &FlatGround, &HIGH, 0.0).expect("a trimmed glide")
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

/// The glide that the design found the best, and what it takes.
#[test]
fn glides_as_the_design_does() {
    let a = gliding(2.4);
    let p = &a.shape.tables.header.performance;
    let (glide, _) = trim::at(1.225, p.speed, 0.0).expect("a trim");
    assert!((glide.sink / p.sink_rate - 1.0).abs() < 0.03, "sinks {} m/s, not {}", glide.sink, p.sink_rate);
    assert!((glide.alpha.to_degrees() - p.alpha).abs() < 0.6, "at {} deg", glide.alpha.to_degrees());
    assert!((glide.elevator.to_degrees() - p.elevator).abs() < 2.5, "elevator {} deg", glide.elevator.to_degrees());
}

#[test]
fn stays_in_the_glide_that_it_is_trimmed_for() {
    let mut a = gliding(2.4);
    a.ruddervators = [*NEUTRAL.get().unwrap(); 2];
    let from = a.motion.position.z;
    for _ in 0..40 {
        fly(&mut a, Controls::default(), 1.0);
        a.roughness = 0.01; // Ordinary air, as the trim has it
    }
    let t = a.telemetry(&HIGH, &FlatGround);
    let sink = (from - a.motion.position.z) / 40.0;
    assert!((sink / a.shape.tables.header.performance.sink_rate - 1.0).abs() < 0.05 && t.bank.abs() < 0.1 && t.beta.abs() < 0.1, "sinks {sink} m/s, bank {}", t.bank);
}

/// Air of one density and velocity everywhere, but for a gust that begins at a place along y.
struct Even {
    density: f64,
    wind: DVec3,
    gust: DVec3,
    from: f64,
}

impl Air for Even {
    fn at(&self, p: DVec3, _t: f64) -> AirSample {
        AirSample { velocity: self.wind + if p.y > self.from { self.gust } else { DVec3::ZERO }, density: self.density, ..standard(0.0) }
    }
}

/// What the airplane has of energy [J], bent as it is, and of turning [N m s].
fn energy(a: &Airplane) -> (f64, DVec3) {
    let (m, s) = (&a.motion, &a.shape);
    let v = m.attitude.inverse() * m.velocity;
    let u: [f64; WAYS] = std::array::from_fn(|i| match i { 0..3 => v[i], 3..6 => m.rates[i - 3], _ => m.flexing[i - 6] });
    let p = times(&s.masses, &u);
    let moving = u.iter().zip(&p).map(|(a, b)| a * b).sum::<f64>() / 2.0;
    let sprung: f64 = m.flex.iter().zip(&a.stiffness).map(|(x, k)| k * x * x / 2.0).sum();
    // The springs that stiffen (`Airplane::free`), and that what is bent outward turns on a longer arm
    let taut: f64 = (0..8).map(|i| s.stiffness[i] * m.flex[i].powi(4) / 4.0 / if i % 4 < 2 { 0.3f64 } else { 0.5 }.powi(2)).sum();
    let longer: f64 = s.lumps.iter().map(|lump| {
        let of = |ways: &[f64; FLEX]| lump.piece.modes.iter().map(|mode| mode.shift * ways[mode.way]).sum::<DVec3>();
        let straight = v + m.rates.cross(lump.piece.at) + of(&m.flexing);
        lump.mass / 2.0 * ((straight + m.rates.cross(of(&m.flex))).length_squared() - straight.length_squared())
    }).sum();
    (moving + longer + sprung + taut + s.mass * G * m.position.z, m.attitude * DVec3::new(p[3], p[4], p[5]))
}

/// Thrown and turning where there is no air: what it has of energy and of turning stays, but for what its frame's damping takes.
#[test]
fn keeps_its_energy_and_its_turning_without_air() {
    ready();
    let empty = Even { density: 1e-9, wind: DVec3::ZERO, gust: DVec3::ZERO, from: 0.0 };
    let mut a = Airplane::flying(DVec3::Z * 1000.0, DVec3::new(3.0, 1.0, 20.0), attitude(0.3, 0.2, 0.1), DVec3::new(3.0, 2.0, 4.0), &empty, 0.0);
    for _ in 0..60 {
        a.step(1.0 / 60.0, &Controls::default(), &empty, &FlatGround); // The frame comes to rest
    }
    let (e0, h0) = energy(&a);
    let z0 = a.shape.mass * G * a.motion.position.z;
    for _ in 0..240 {
        a.step(1.0 / 60.0, &Controls::default(), &empty, &FlatGround);
    }
    let (e1, h1) = energy(&a);
    let moving = e0 - z0;
    println!("energy {:.3e} of the moving {moving:.3} J, turning {:.3e}", (e1 - e0) / moving, (h1 - h0).length() / h0.length());
    assert!((e1 - e0).abs() < 1e-3 * moving, "energy went from {e0} to {e1} J, of which {moving} moves");
    assert!((h1 - h0).length() < 5e-3 * h0.length(), "turning went from {h0} to {h1}");
}

/// What the telemetry says of the energy adds up to what the airplane does.
#[test]
fn accounts_for_its_energy() {
    ready();
    let air = Even { density: 1.1, wind: DVec3::new(2.0, 1.0, 0.0), gust: DVec3::new(0.3, -0.4, 0.6), from: 3.0 };
    let mut a = Airplane::launched(Launch { height: 50.0, speed: 3.0, pitch: 0.1, heading: 0.0, ..Default::default() }, &FlatGround, &air, 0.0);
    let height = |a: &Airplane| a.motion.position.z + a.motion.velocity.length_squared() / (2.0 * G);
    let (mut gained, from) = (0.0, height(&a));
    for k in 0..1920 {
        let t = a.telemetry(&air, &FlatGround);
        assert!((t.energy_rate - t.drag_loss_rate - t.thrust_gain_rate - t.air_gain_rate).abs() < 1e-4);
        a.step(STEP, &Controls { throttle: 0.4, elevator: if k > 900 { 0.3 } else { 0.0 }, rudder: 0.2 }, &air, &FlatGround);
        gained += a.telemetry(&air, &FlatGround).energy_rate as f64 * STEP;
    }
    let rose = height(&a) - from;
    println!("gained {gained:.4} m, rose {rose:.4} m");
    assert!((gained - rose).abs() < 0.01, "gained {gained} m by the account, {rose} m by its place and speed");
}

/// Gusts of eight waves 0.3 to 5 m long, 0.5 m/s rms, without divergence, that a steady wind carries along; seen in the mirror where `mirror` is -1.
struct Gusty {
    wind: DVec3,
    mirror: f64,
}

impl Air for Gusty {
    fn at(&self, p: DVec3, t: f64) -> AirSample {
        let mirror = DVec3::new(self.mirror, 1.0, 1.0);
        let p = p * mirror - self.wind * t;
        let gust: DVec3 = (0..8).map(|n| {
            let (n, longer) = (n as f64, 1.5f64.powi(n));
            let way = DVec3::new((n * 2.1).sin(), (n * 3.7).cos(), (n * 1.3).sin()).normalize();
            way.cross(DVec3::new(0.3, 0.5, 0.8)).normalize() * 0.35 * longer.powf(-0.33) * (way.dot(p) * 1.2 * longer + n).sin()
        }).sum();
        AirSample { velocity: (self.wind + gust) * mirror, density: 1.05, ..standard(1300.0) }
    }
}

/// Eight seconds of turning about in those gusts, frame by frame.
fn tossed(wind: DVec3, mirror: f64) -> Vec<Motion> {
    ready();
    let air = Gusty { wind, mirror };
    let mut a = Airplane::launched(Launch { height: 500.0, speed: 3.2, bank: mirror * 0.52, ..Default::default() }, &FlatGround, &air, 0.0);
    (0..480).map(|k| {
        a.step(1.0 / 60.0, &Controls { rudder: mirror * (0.3 + 0.5 * (k as f64 * 0.03).sin()), elevator: 0.3, throttle: 0.0 }, &air, &FlatGround);
        a.motion.clone()
    }).collect()
}

/// A gust on the left is a gust on the right in the mirror; and gusts that a wind carries along with the airplane are the same gusts.
#[test]
fn meets_gusts_the_same_in_the_mirror_and_in_a_wind() {
    let flown = tossed(DVec3::ZERO, 1.0);
    let wind = DVec3::new(3.0, -1.0, 0.0);
    for (k, ((a, m), w)) in flown.iter().zip(tossed(DVec3::ZERO, -1.0)).zip(tossed(wind, 1.0)).enumerate() {
        let mirrored = (a.position * DVec3::new(-1.0, 1.0, 1.0) - m.position).length() + (a.rates * DVec3::new(-1.0, 1.0, -1.0) - m.rates).length();
        let carried = (w.position - wind * (k + 1) as f64 / 60.0 - a.position).length();
        assert!(mirrored < 1e-9 && carried < 1e-8, "after {k} frames {mirrored:.1e} apart in the mirror, {carried:.1e} m in a wind");
    }
}

/// Flight in a steady wind is flight in still air, carried along.
#[test]
fn does_not_feel_a_steady_wind() {
    ready();
    let wind = DVec3::new(4.0, -3.0, 0.5);
    let [still, windy] = [DVec3::ZERO, wind].map(|wind| {
        let air = Even { density: 1.1, wind, gust: DVec3::ZERO, from: 0.0 };
        let mut a = Airplane::launched(Launch { height: 500.0, speed: 2.6, pitch: 0.0, heading: 0.5, ..Default::default() }, &FlatGround, &air, 0.0);
        for _ in 0..240 {
            a.step(1.0 / 60.0, &Controls { rudder: 0.5, elevator: 0.2, throttle: 0.0 }, &air, &FlatGround);
        }
        a
    });
    let apart = windy.motion.position - wind * 4.0 - still.motion.position;
    assert!(apart.length() < 1e-6 && windy.motion.attitude.dot(still.motion.attitude).abs() > 1.0 - 1e-9, "{apart} apart");
}

/// Left is right in the mirror.
#[test]
fn has_two_equal_sides() {
    ready();
    let [mut right, mut left] = [(); 2].map(|_| Airplane::launched(Launch { height: 500.0, speed: 2.5, pitch: 0.0, heading: 0.0, ..Default::default() }, &FlatGround, &HIGH, 0.0));
    for k in 0..300 {
        for (a, side) in [(&mut right, 1.0), (&mut left, -1.0)] {
            a.step(1.0 / 60.0, &Controls { rudder: side * if k < 150 { 0.8 } else { 0.0 }, elevator: 0.3, throttle: 0.0 }, &HIGH, &FlatGround);
        }
        let (r, l) = (&right.motion, &left.motion);
        let apart = (r.position * DVec3::new(-1.0, 1.0, 1.0) - l.position).length() + (r.rates * DVec3::new(-1.0, 1.0, -1.0) - l.rates).length();
        assert!(apart < 1e-9, "{apart} apart after {k} frames");
    }
}

/// The same flight twice is the same flight, and one taken up again from a copy goes on as it did.
#[test]
fn goes_on_from_a_copy() {
    let mut a = gliding(2.5);
    fly(&mut a, Controls { rudder: 0.7, elevator: 0.3, throttle: 0.5 }, 1.0);
    let mut b = a.clone();
    for a in [&mut a, &mut b] {
        fly(a, Controls { rudder: -0.4, elevator: 0.9, throttle: 1.0 }, 2.0);
    }
    assert_eq!(a.motion.position, b.motion.position);
    assert_eq!(a.motion.rates, b.motion.rates);
}

/// An elliptic wing of 2 pi sections that meets a sudden angle of attack: the lift grows as Jones found for a finite wing (NACA Rep. 681, 1940).
#[test]
fn a_finite_wings_lift_grows_as_jones_has_it() {
    use std::f64::consts::PI;
    for (aspect, share, rate) in [(6.0, 0.361, 0.381), (3.0, 0.283, 0.540)] {
        const N: usize = 28;
        let (span, root) = (1.5, 4.0 * 1.5 / (PI * aspect));
        let width = span / (N as f64 + 0.5);
        let chord = |y: f64| root * (1.0f64 - (2.0 * y / span).powi(2)).max(1e-4).sqrt();
        let strips: Vec<vortex::Strip> = (0..N).map(|k| {
            let y = (k as f64 + 0.5 - N as f64 / 2.0) * width;
            let c = chord(y);
            vortex::Strip { left: DVec3::new(0.0, y - width / 2.0, 0.0), right: DVec3::new(0.0, y + width / 2.0, 0.0), normal: -DVec3::Z, control: DVec3::new(-c / 2.0, y, 0.0), chord: c }
        }).collect();
        let line = vortex::Line::new(&strips, -DVec3::X);
        let (speed, alpha, dt) = (2.4, 0.05, 1e-3);
        let mut memory = [[0.0; N]; 3];
        let mut shed = [[0.0; N]; 2];
        let (mut turn, mut seen) = ([0.0; N], [0.0; N]);
        let mean = span / aspect;
        let mut history = vec![];
        for _ in 0..12000 {
            line.induced([&memory[0], &memory[1], &memory[2]], &mut turn, &mut seen);
            let mut lift = 0.0;
            for i in 0..N {
                let c = strips[i].chord;
                let flow = speed * alpha + seen[i];
                let late: f64 = (0..2).map(|k| shed[k][i] - [0.165, 0.335][k] * flow).sum();
                let g = 0.5 * c * 2.0 * PI * (flow + late);
                for (k, l) in vortex::LENGTHS.iter().enumerate() {
                    memory[k][i] += (g - memory[k][i]) * dt * speed / l;
                }
                for k in 0..2 {
                    shed[k][i] += ([0.165, 0.335][k] * flow - shed[k][i]) * dt * [0.0455, 0.3][k] * 2.0 * speed / c;
                }
                lift += 2.0 * g * width / (speed * span * mean) / alpha;
            }
            history.push(lift);
        }
        let whole = history[history.len() - 1];
        let helmbold = 2.0 * PI * aspect / (2.0 + (aspect * aspect + 4.0f64).sqrt());
        let mut most = 0.0f64;
        for (k, lift) in history.iter().enumerate() {
            let s = k as f64 * dt * speed * 2.0 / mean; // Half chords
            if s > 1.0 {
                most = most.max((lift / whole - (1.0 - share * (-rate * s).exp())).abs());
            }
        }
        println!("aspect ratio {aspect}: slope {whole:.3} (Helmbold {helmbold:.3}), {:.3} at once (Jones {:.3}), later {most:.3} apart at most", history[0] / whole, 1.0 - share);
        assert!((whole / helmbold - 1.0).abs() < 0.05); // Weissinger's one control point down the chord is a few percent short where the chord changes fast
        assert!(most < 0.06);
    }
}

/// What it does where no trim is: the most and the least of some seconds, for a pilot to judge.
#[test]
#[ignore = "for looking at"]
fn far_from_a_glide() {
    ready();
    let show = |name: &str, mut a: Airplane, ground: &dyn Ground, seconds: f64, controls: &dyn Fn(f64) -> Controls| {
        println!("--- {name}: s, height, airspeed, alpha, beta, pitch, bank, roll and yaw rates, load factor");
        for k in 0..=(seconds * 60.0) as usize {
            if k % (seconds * 60.0 / 16.0) as usize == 0 {
                let t = a.telemetry(&HIGH, ground);
                println!("{:5.1} {:6.2} {:5.2} {:6.1} {:6.1} {:6.1} {:6.1} {:5.0} {:5.0} {:5.2} {:?}", t.time, t.z, t.airspeed, t.alpha, t.beta, t.pitch, t.bank, t.roll_rate, t.yaw_rate, t.load_factor, a.damage.iter().map(|d| d.part).collect::<Vec<_>>());
            }
            a.step(1.0 / 60.0, &controls(k as f64 / 60.0), &HIGH, ground);
        }
    };
    let at = |attitude: DQuat, velocity: DVec3, rates: DVec3, height: f64| Airplane::flying(DVec3::Z * height, velocity, attitude, rates, &HIGH, 0.0);
    show("stick slowly back", gliding(2.6), &FlatGround, 8.0, &|t| Controls { elevator: (t / 4.0).min(1.0), ..Default::default() });
    show("full rudder at the stall, held", gliding(2.3), &FlatGround, 8.0, &|t| Controls { elevator: 1.0, rudder: if t > 0.3 { 1.0 } else { 0.0 }, ..Default::default() });
    show("on its back, stick forward", at(attitude(0.0, 0.05, 3.1), DVec3::Y * 3.0, DVec3::ZERO, 50.0), &FlatGround, 8.0, &|_| Controls { elevator: -0.6, ..Default::default() });
    show("tail first", at(attitude(0.0, 1.5, 0.0), DVec3::Z * 1.0, DVec3::ZERO, 50.0), &FlatGround, 3.0, &|_| Controls::default());
    show("a tip in tall grass", at(attitude(0.0, -0.05, 0.5), DVec3::new(0.0, 3.5, -0.2), DVec3::ZERO, 0.75), &Field(crate::Surface::LongGrass), 2.0, &|_| Controls::default());
}

/// The stability derivatives about the center of gravity in the trimmed glide at a speed, per radian and per usual reduced rate, from flows at rest a little to
/// either side: CLa, Cma, Cmq, CYb, Clb, Cnb, Clp, Cnp, Clr, Cnr.
fn derivatives(speed: f64) -> [f64; 10] {
    let (_, trimmed) = trim::at(1.225, speed, 0.0).expect("a trim");
    let s = &trimmed.shape;
    let q = 0.5 * 1.225 * speed * speed * s.area;
    let through = trimmed.motion.attitude.inverse() * trimmed.motion.velocity;
    // Lift, side force, and the three moments over q S and their arms, in stability axes
    let of = |turn: DQuat, rates: DVec3| {
        let mut a = trimmed.clone();
        let flow = turn * through;
        a.motion.velocity = a.motion.attitude * flow;
        let x = through.normalize();
        let axes = [x, DVec3::Y, x.cross(DVec3::Y)];
        a.motion.rates = (0..3).map(|k| axes[k] * rates[k]).sum();
        let speeding = a.motion.rates.cross(flow);
        a.settle(speeding);
        let f: [f64; 6] = std::array::from_fn(|i| a.loads.ways[i] - 1.225 * (0..3).map(|k| s.air[i][k] * speeding[k]).sum::<f64>());
        let (force, moment) = (DVec3::new(f[0], f[1], f[2]), DVec3::new(f[3], f[4], f[5]));
        let way = flow.normalize();
        [force.dot(-way.cross(DVec3::Y)) / q, force.y / q, moment.dot(axes[0]) / q / s.span, moment.y / q / s.chord, moment.dot(axes[2]) / q / s.span]
    };
    let slope = |h: f64, at: &dyn Fn(f64) -> [f64; 5]| -> [f64; 5] {
        let (more, less) = (at(h), at(-h));
        std::array::from_fn(|k| (more[k] - less[k]) / (2.0 * h))
    };
    let degree = 1f64.to_radians();
    let alpha = slope(degree, &|v| of(DQuat::from_rotation_y(-v), DVec3::ZERO));
    let beta = slope(degree, &|v| of(DQuat::from_rotation_z(v), DVec3::ZERO));
    // Each rate turns the flow at a tip or at the tail by about a degree, too: over more, the tail's slope is another
    let rate = |axis: DVec3, length: f64, h: f64| slope(h, &|v| of(DQuat::IDENTITY, axis * v * 2.0 * speed / length));
    let (p, pitch, r) = (rate(DVec3::X, s.span, 0.02), rate(DVec3::Y, s.chord, 0.003), rate(DVec3::Z, s.span, 0.02));
    [alpha[0], alpha[3], pitch[3], beta[1], beta[2], beta[4], p[2], p[4], r[2], r[4]]
}

/// The airplane of a glide with parts of it held as they are in that glide: all that bends and twists, only the wing's twist, or its aft section.
#[derive(Clone, Copy)]
struct Held {
    bends: bool,
    twist: bool,
    aft: bool,
}

const FREE: Held = Held { bends: false, twist: false, aft: false };
const FROZEN: Held = Held { bends: true, twist: true, aft: true };

fn held(glide: &Airplane, what: Held) -> Airplane {
    let mut a = glide.clone();
    let mut shape = Shape::new(tables::Tables::read(&unzipped("flight-tables.bin.gz")).expect("tables"));
    let stiff = |way: usize| if way < 8 && way % 4 >= 2 { what.twist } else { what.bends };
    // Its shape at rest becomes that of the glide, about which it hardly gives
    let flex = a.motion.flex;
    let turned = |piece: &mut shape::Piece| {
        let turn: DVec3 = piece.modes.iter().filter(|m| stiff(m.way)).map(|m| m.turn * flex[m.way]).sum();
        piece.at += piece.modes.iter().filter(|m| stiff(m.way)).map(|m| m.shift * flex[m.way]).sum::<DVec3>();
        DQuat::from_scaled_axis(turn)
    };
    for (i, s) in shape.strips.iter_mut().enumerate() {
        let turn = turned(&mut s.piece);
        (s.forward, s.up) = (turn * s.forward, turn * s.up);
        if what.aft && i < WING {
            let lag = a.motion.lags[forces::AFT][i];
            (s.aft_turn, s.aft_compliance) = (-lag / (1.0 - (lag / forces::AFT_MOST).powi(4)).powf(0.25), 0.0);
        }
    }
    for way in (0..FLEX).filter(|w| stiff(*w)) {
        a.motion.flex[way] = 0.0;
        shape.stiffness[way] *= 1e4;
        shape.damping[way] *= 1e2;
    }
    a.stiffness = shape.stiffness;
    a.inverse = shape.inverse(a.density, &a.stiffness);
    a.shape = Arc::new(shape);
    a
}

/// The steady turns at a speed and a bank that are found from guesses with less and more sideslip, the least sink first: the rudder can hold a turn, or the
/// dihedral can, in a sideslip that the rudder keeps up from the other side.
fn turns(speed: f64, bank: f64) -> Vec<Steady> {
    let mut found: Vec<Steady> = vec![];
    for (beta, rudder) in [(3.0, 4.0), (6.0, 7.0), (9.0, 9.0), (8.0, 14.0), (15.0, 5.0), (20.0, 0.0), (24.0, -7.0), (28.0, -13.0)] {
        let elevator = 5.0f64.to_radians() - 0.4 * bank;
        let guess = Steady { speed, bank, alpha: 0.09, beta: f64::to_radians(beta), rudder: f64::to_radians(rudder), elevator, ..Default::default() };
        if let Some((s, _)) = trim::from(1.225, &guess) && found.iter().all(|f| (f.beta - s.beta).abs() > 0.02) {
            found.push(s);
        }
    }
    found.sort_by(|a, b| a.sink.total_cmp(&b.sink));
    found
}

/// Writes flights for `sim/tables/check.py` to `FLIGHTS`: polars, turns, climbs, how small disturbances die out, with and without what the design's model leaves
/// out (the air's mass, its memory, the wing's giving way), and what becomes of a glide whose stick is let go.
#[test]
#[ignore = "writes a file for sim/tables/check.py"]
fn flights() {
    use serde_json::{Value, json};
    ready();
    let row = |s: &Steady| json!({"speed": s.speed, "sink": s.sink, "CL": s.cl, "CD": s.cd, "alpha": s.alpha.to_degrees(), "elevator": s.elevator.to_degrees(),
        "rudder": s.rudder.to_degrees(), "beta": s.beta.to_degrees()});
    let polar = |bank: f64, very_smooth: bool| trimmed(1.225, bank.to_radians(), very_smooth).iter().map(row).collect::<Vec<Value>>();
    // At the design's own speeds (its analysis's turn.csv), and at others of the steep ones
    let turns: Vec<Value> = [(5.0, 2.4511), (10.0, 2.5634), (15.0, 2.6329), (20.0, 2.8455), (25.0, 2.9946), (30.0, 3.1646), (35.0, 3.3669), (40.0, 3.6829)].iter()
        .map(|&(bank, speed)| {
            let at = |speed: f64| turns(speed, f64::to_radians(bank)).iter().map(row).collect::<Vec<_>>();
            let near = if bank > 27.0 { (-8..=8).map(|k| at(speed + 0.05 * k as f64)).collect() } else { vec![] };
            json!({"bank": bank, "at": at(speed), "near": near, "polar": polar(bank, false)})
        }).collect();
    let glides: Vec<Value> = [2.15, 2.25, 2.371, 2.6, 2.9, 3.3, 3.7, 4.2, 4.742].iter().filter_map(|&v| trim::at(1.225, v, 0.0)).map(|(s, a)| {
        let q = 0.5 * 1.225 * s.speed * s.speed * a.shape.area;
        let way = a.motion.attitude.inverse() * a.motion.velocity / s.speed;
        let up = DVec3::Y.cross(way);
        let of = |f: DVec3| json!([f.dot(up) / q, -f.dot(way) / q]);
        // Where the wing's lift is along the span and along the airplane [mm]: outward, and behind the root's leading edge
        let right = || (HALF..WING).map(|i| (&a.shape.strips[i], a.loads.normal[i]));
        let lift: f64 = right().map(|(_, f)| f).sum();
        let out = right().map(|(s, f)| f * s.eta).sum::<f64>() / lift * a.shape.tables.header.wing.half_span * 1e3;
        let behind = right().map(|(s, f)| f * (a.shape.cg.x - s.piece.at.x - s.forward.x * s.quarter)).sum::<f64>() / lift * 1e3;
        json!({"trim": row(&s), "wing": of(a.loads.wing), "tail": of(a.loads.tail), "body": of(a.loads.body), "wing_profile": a.loads.profile / q,
            "twist_tip": a.bend_at(1.0).1.to_degrees(), "tip": a.bend_at(1.0).0, "aft_root": a.motion.lags[forces::AFT][HALF].to_degrees(), "lift_out": out, "lift_behind": behind})
    }).collect();
    let glide = |speed: f64| {
        let (_, mut a) = trim::at(1.225, speed, 0.0).expect("a trim");
        a.motion.position.z = 1000.0;
        a
    };
    // Disturbed: each of six small ones, over the same flight without any
    let die_out = |start: Airplane| {
        let run = |push: &dyn Fn(&mut Airplane)| {
            let mut a = start.clone();
            push(&mut a);
            (0..2400).map(|_| {
                for _ in 0..4 {
                    a.roughness = 0.01;
                    a.fly(&HIGH, &FlatGround);
                }
                let v = a.motion.attitude.inverse() * a.motion.velocity;
                let (r, nose, right) = (a.motion.rates, a.motion.attitude * DVec3::X, a.motion.attitude * DVec3::Y);
                [v.x, v.z, r.y, nose.z.asin(), v.y, r.x, r.z, -right.z]
            }).collect::<Vec<[f64; 8]>>()
        };
        let still = run(&|_| {});
        let pushes: [&dyn Fn(&mut Airplane); 6] = [
            &|a| a.motion.velocity += a.motion.attitude * DVec3::X * 0.004, &|a| a.motion.velocity += a.motion.attitude * DVec3::Z * 0.004, &|a| a.motion.rates.y += 0.01,
            &|a| a.motion.velocity += a.motion.attitude * DVec3::Y * 0.01, &|a| a.motion.rates.x += 0.02, &|a| a.motion.rates.z += 0.01,
        ];
        json!(pushes.map(|p| run(p).iter().zip(&still).map(|(a, b)| std::array::from_fn::<f64, 8, _>(|k| a[k] - b[k]).to_vec()).collect::<Vec<_>>()))
    };
    let without_air = |mut a: Airplane| {
        let mut shape = Shape::new(tables::Tables::read(&unzipped("flight-tables.bin.gz")).expect("tables"));
        shape.air = [[0.0; WAYS]; WAYS];
        shape.strips.iter_mut().for_each(|s| (s.air, s.air_inertia) = (0.0, 0.0));
        a.inverse = shape.inverse(a.density, &a.stiffness);
        a.shape = Arc::new(shape);
        a
    };
    let mut modes = vec![];
    for speed in [2.371, 2.8, 3.5] {
        modes.push(json!({"speed": speed, "what": "", "runs": die_out(glide(speed))}));
        modes.push(json!({"speed": speed, "what": "the wing's shape held", "runs": die_out(held(&glide(speed), FROZEN))}));
    }
    modes.push(json!({"speed": 2.371, "what": "without the air's mass", "runs": die_out(without_air(glide(2.371)))}));
    forces::HURRY.with(|h| h.set(300.0));
    modes.push(json!({"speed": 2.371, "what": "without memory", "runs": die_out(glide(2.371))}));
    modes.push(json!({"speed": 2.371, "what": "without either", "runs": die_out(without_air(glide(2.371)))}));
    forces::HURRY.with(|h| h.set(1.0));
    // The elevator that each speed takes, and where a glide trimmed at 4.5 m/s goes in 60 s with the stick left there (the servos go to their nearest step, and
    // give), with parts of the wing held as at 3.3 m/s
    let stability: Vec<Value> = [("as it is", FREE), ("twist held", Held { twist: true, ..FREE }), ("aft section held", Held { aft: true, ..FREE }), ("both held", Held { twist: true, aft: true, ..FREE })].map(|(what, parts)| {
        let start = held(&glide(3.3), parts);
        let trims: Vec<Value> = [2.4, 2.8, 3.3, 3.5, 3.7, 4.0, 4.5, 5.0, 5.5].iter().filter_map(|&v| trim::of(start.clone(), v, 0.0)).map(|(s, a)| {
            // With what the ruddervators do to the moment about the center of gravity [1/rad], the trims' elevator says the margin from one to the next
            let moment = |more: f64| {
                let mut b = a.clone();
                b.ruddervators = b.ruddervators.map(|r| r + more);
                b.settle(DVec3::ZERO);
                b.loads.ways[4] / (0.5 * 1.225 * s.speed.powi(2) * b.shape.area * b.shape.chord)
            };
            let mut out = row(&s);
            out["Cm_elevator"] = json!((moment(0.01) - moment(-0.01)) / 0.02);
            out
        }).collect();
        let let_go = trim::of(start, 4.5, 0.0).map(|(_, mut a)| {
            a.motion.position.z = 1000.0;
            let controls = Controls { elevator: Airplane::stick_for(a.ruddervators[0]), ..Default::default() };
            (0..=60).map(|_| {
                let speed = a.motion.velocity.length();
                for _ in 0..960 {
                    a.roughness = 0.01;
                    a.tick(&controls, &HIGH, &FlatGround);
                }
                speed
            }).collect::<Vec<_>>()
        });
        json!({"what": what, "trims": trims, "let_go": let_go})
    }).into();
    let climbs: Vec<Value> = [(4.05, 1.0), (4.6, 1.0), (3.47, 0.6), (4.07, 0.6)].iter()
        .map(|&(v, throttle)| json!({"throttle": throttle, "of": climb(v, throttle, true), "without_stream": climb(v, throttle, false)})).collect();
    let shape = SHAPE.get().unwrap().clone();
    let slopes: Vec<Value> = [2.6, 3.3, 4.2].iter().map(|&v| json!({"speed": v, "of": derivatives(v)})).collect();
    let out = json!({"derivatives": slopes, "climbs": climbs, "most_lift": trim::most_lift(&shape, 24e3), "polar": polar(0.0, false), "smooth": polar(0.0, true), "turns": turns,
        "glides": glides, "modes": modes, "stability": stability});
    std::fs::write(std::env::var("FLIGHTS").expect("FLIGHTS: where to write"), out.to_string()).expect("written");
}

#[test]
#[ignore = "a stopwatch"]
fn takes_so_long() {
    let mut a = gliding(2.4);
    let clock = std::time::Instant::now();
    fly(&mut a, Controls { throttle: 0.5, ..Default::default() }, 10.0);
    println!("{:.3} ms a frame of 1/60 s", clock.elapsed().as_secs_f64() * 1000.0 / 600.0);
    let clock = std::time::Instant::now();
    let n = trimmed(1.07, 0.0, false).len();
    println!("{:.0} ms for a polar of {n}", clock.elapsed().as_secs_f64() * 1000.0);
    let clock = std::time::Instant::now();
    let mut sum = 0.0;
    for _ in 0..100 {
        sum += trim::most_lift(&a.shape, 25e3);
    }
    let time = |name: &str, n: usize, f: &mut dyn FnMut()| {
        let clock = std::time::Instant::now();
        (0..n).for_each(|_| f());
        println!("{:.2} us {name}", clock.elapsed().as_secs_f64() * 1e6 / n as f64);
    };
    let mut out = Loads::default();
    let around = a.around(0.5, 0.5);
    let setting = a.setting();
    time("loads", 5000, &mut || loads(&a.shape, &a.motion, &around, &setting, &mut out));
    time("around", 5000, &mut || { std::hint::black_box(a.around(0.3, 0.2)); });
    let front = a.front();
    time("washed", 1000, &mut || { std::hint::black_box(a.washed(&front)); });
    time("accelerations", 5000, &mut || { std::hint::black_box(a.accelerations(&out)); });
    time("remember", 5000, &mut || { std::hint::black_box(remember(&a.motion.lags, &out, 1.0)); });
    time("induced", 5000, &mut || { let g = [0.1; WING]; let (mut t, mut s) = ([0.0; WING], [0.0; WING]); a.shape.wing.induced([&g, &g, &g], &mut t, &mut s); std::hint::black_box(s); });
    time("section", 50000, &mut || { std::hint::black_box(a.shape.sections[3][0].at(-0.01, 0.1, 25e3)); });
    println!("{:.2} ms for the most lift ({:.3})", clock.elapsed().as_secs_f64() * 1000.0, sum / 100.0);
}

/// A climb at full power or less, the cell at the design's mean voltage, by a pilot who holds the nose where it gives the speed, once it has settled (two
/// minutes; without a hold on the nose it swings for longer): the mean of speed, climb rate, elevator, shaft speed and thrust over 20 s, and by how much the
/// climb rate still changes. `streams`: whether the propeller's stream blows over the airplane, of which the design's model has the drag.
fn climb(speed: f64, throttle: f64, streams: bool) -> [f64; 6] {
    let mut a = gliding(speed);
    let air = Even { density: 1.225, wind: DVec3::ZERO, gust: DVec3::ZERO, from: 0.0 }; // However high it climbs
    let power = &a.shape.clone().tables.header.power;
    let used = power.capacity * (1.0 - power::charge_at(power.voltage));
    let (mut nose, mut held) = (20.0 * throttle, 0.0f64);
    let mut rows = vec![];
    for k in 0..8400 {
        let t = a.telemetry(&air, &FlatGround);
        let off = t.airspeed as f64 - speed;
        nose += 0.02 * off;
        let low = nose + 6.0 * off - t.pitch as f64;
        held = (held + 0.0005 * low).clamp(-1.0, 1.0);
        let controls = Controls { elevator: held + 0.03 * low - 0.01 * t.pitch_rate as f64, rudder: -0.04 * t.bank as f64 - 0.01 * t.yaw_rate as f64, throttle };
        a.motor.used = used;
        a.roughness = 0.01;
        for _ in 0..16 {
            if !streams {
                (a.motor.stream, a.motor.stream_at_tail, a.motor.spin) = (0.0, 0.0, 0.0);
            }
            a.tick(&controls, &air, &FlatGround);
        }
        if k >= 7200 {
            rows.push([t.airspeed as f64, t.climb_rate as f64, (t.ruddervator_left as f64 + t.ruddervator_right as f64) / 2.0, t.rpm as f64, t.thrust as f64]);
        }
    }
    let mean: [f64; 5] = std::array::from_fn(|k| rows.iter().map(|r| r[k]).sum::<f64>() / rows.len() as f64);
    let spread = (rows.iter().map(|r| (r[1] - mean[1]).powi(2)).sum::<f64>() / rows.len() as f64).sqrt();
    [mean[0], mean[1], mean[2], mean[3], mean[4], spread]
}

/// The design's climbs (`feather.analysis.mission.climb`, by `sim/tables/reference.py`).
#[test]
fn climbs_as_the_design_does() {
    let design = 1.556;
    let [bare, blown] = [false, true].map(|streams| climb(4.05, 1.0, streams));
    println!("4.05 m/s, full throttle: design {design}, without the stream {bare:.3?}, with it {blown:.3?}");
    assert!(bare[5] < 0.005 && blown[5] < 0.005, "not settled");
    assert!(blown[1] < bare[1] && (blown[1] / design - 1.0).abs() < 0.08);
}

/// A motor that is cut in flight comes to rest, its blades fold, and nothing of it is left but their drag, whatever the last bit of its speed.
#[test]
fn glides_on_when_the_motor_is_cut() {
    for speed in [2.4, 2.6, 3.0] {
        let mut a = gliding(speed);
        fly(&mut a, Controls { throttle: 1.0, ..Default::default() }, 3.0);
        fly(&mut a, Controls::default(), 15.0);
        // Rounding may leave it turning backwards by the last bit
        a.motor.speed = -1e-17;
        fly(&mut a, Controls::default(), 0.1);
        assert!(a.motor.speed.abs() < 1e-9 && a.motor.fold > 0.99 && a.motion.velocity.is_finite(), "{:?}, {}", a.motor, a.motion.velocity);
    }
}

/// Behind the propeller, near and far, the stream carries the push and the turning that it was given, no more: its momentum and its angular momentum through a
/// plane across it, against the thrust (once the stream has its full speed) and the blades' torque.
#[test]
fn the_stream_carries_what_the_propeller_gives_it() {
    ready();
    let speed = 4.0;
    let (_, _, a) = trim::held(1.225, speed, 0.0, 1.0).expect("a climb");
    let p = &a.shape.tables.header.power;
    let (pull, _) = a.motor.pull(p, speed, 1.225, 1.0);
    for behind in [0.05, 0.2, 0.5, 0.8] {
        let (mut push, mut turn) = (0.0, 0.0);
        for k in 0..400 {
            let r = (k as f64 + 0.5) * 1e-3;
            let v = a.motor.stream_at(p, DVec3::X, speed, DVec3::new(-behind, r, 0.0));
            let flux = 1.225 * (speed - v.x) * std::f64::consts::TAU * r * 1e-3;
            (push, turn) = (push - flux * v.x, turn + flux * r * v.z);
        }
        println!("{behind} m behind: {:.2} of the thrust, {:.2} of the torque", push / pull.thrust, turn / pull.drag);
        assert!((turn / pull.drag - 1.0).abs() < 0.12 && (behind < 0.4 || (push / pull.thrust - 1.0).abs() < 0.12));
    }
}

/// The nose up, the blade that goes down on the right meets the air faster: it pulls more, and the nose goes left; slipping to the right, the upper one does, and
/// the nose goes down. (About the shaft, which the design cants down.) The disc is pushed as a fin is. As much as the thrust gains by turning faster, by the propeller's data; and nothing of it with the blades folded.
#[test]
fn a_propeller_at_an_angle_pulls_to_one_side() {
    ready();
    let (_, _, mut a) = trim::held(1.225, 2.6, 0.0, 0.3).expect("level flight under power");
    let speed = 2.6;
    let canted = DQuat::from_rotation_arc(DVec3::X, a.shape.tables.header.power.shaft()); // From the shaft's axes to the body's
    let at = |a: &mut Airplane, alpha: f64, beta: f64| {
        a.motion.rates = DVec3::ZERO;
        a.motion.attitude = DQuat::IDENTITY;
        a.motion.velocity = canted * DQuat::from_rotation_y(-alpha) * DQuat::from_rotation_z(beta) * DVec3::X * speed;
        a.looks = [[DVec3::ZERO; LOOKS]; 2];
        let (force, moment) = a.pulled(&power::Pull::default());
        (canted.inverse() * force, canted.inverse() * moment)
    };
    let ((up, left), (side, down)) = (at(&mut a, 0.1, 0.0), at(&mut a, 0.0, 0.1));
    assert!(left.z < 0.0 && up.z < 0.0 && left.y.abs() < 1e-12 && down.y < 0.0 && side.y < 0.0 && down.z.abs() < 1e-12, "{up} {left} {side} {down}");
    let p = &a.shape.clone().tables.header.power;
    let (n, d) = (a.motor.speed / std::f64::consts::TAU, p.diameter);
    let thrust = |n: f64| 1.225 * n * n * d.powi(4) * tables::interpolate(&p.j, &p.ct, speed * 0.1f64.cos() / (n * d)) * (60.0 * n / p.data_rpm).powf(p.reynolds_exponent);
    let known = (thrust(1.01 * n) - thrust(0.99 * n)) / (0.02 * a.motor.speed) / 2.0 * speed * 0.1f64.sin();
    println!("{:.2} N mm to the left at 0.1 rad, {:.0} rev/min; by the data {:.2}", -left.z * 1e3, 60.0 * n, known * 1e3);
    assert!((-left.z / known - 1.0).abs() < 0.03);
    (a.motor.speed, a.motor.fold) = (0.0, 1.0);
    assert!(at(&mut a, 0.1, 0.1).0.length() < 1e-9);
}

/// Once the motor turns evenly, it turns the airplane as hard as the air holds its propeller; and a motor cut comes to rest and then does nothing.
#[test]
fn the_motor_turns_the_airplane_as_the_air_turns_the_propeller() {
    let mut a = gliding(3.0);
    let pull = |a: &Airplane, throttle: f64| a.motor.pull(&a.shape.tables.header.power, 0.0, a.density, throttle).0;
    let mut motor = |throttle: f64, seconds: f64| {
        for _ in 0..(seconds / STEP) as usize {
            let now = pull(&a, throttle);
            a.motor.advance(&a.shape.tables.header.power, &now, 0.0, [0.0, a.density, throttle]);
        }
        (pull(&a, throttle), a.motor.speed)
    };
    let (on, speed) = motor(0.6, 5.0);
    assert!(speed > 100.0 && (on.torque / on.drag - 1.0).abs() < 1e-3, "{on:?} at {speed} rad/s");
    let (off, speed) = motor(0.0, 20.0);
    assert!(speed.abs() < 1e-9 && off.torque.abs() < 1e-9, "{off:?} at {speed} rad/s");
}

/// Near the ground, the image of the wake takes a part of the induced drag away: Wieselsberger's (NACA TM 77, 1922), for a wing of elliptic load.
#[test]
fn flies_easier_near_the_ground() {
    let high = gliding(2.4);
    let induced = |a: &Airplane| {
        let way = a.motion.attitude.inverse() * a.motion.velocity / a.motion.velocity.length();
        (-a.loads.wing.dot(way) - a.loads.profile) / (a.loads.wing.length().powi(2))
    };
    for height in [0.1, 0.2, 0.4] {
        let mut low = high.clone();
        // The mean height of the wing, whose tips stand higher than its root
        low.motion.position.z = height * low.shape.span - 0.06;
        low.feel(&FlatGround);
        low.settle(DVec3::ZERO);
        let less = 1.0 - induced(&low) / induced(&high);
        let known = (1.0 - 1.32 * height) / (1.05 + 7.4 * height);
        println!("{height} spans up: {less:.3} less, Wieselsberger {known:.3}");
        assert!((less - known).abs() < 0.08);
    }
}

/// A ground of one kind, with a hut on it.
struct Field(crate::Surface);

impl Ground for Field {
    fn height(&self, x: f64, _y: f64) -> f64 {
        0.1 * x
    }
    fn surface(&self, x: f64, y: f64) -> crate::Surface {
        if self.obstacle(x, y) > 0.0 { crate::Surface::Roof } else { self.0 }
    }
    fn obstacle(&self, x: f64, y: f64) -> f64 {
        if (4.0..8.0).contains(&y) && (3.0..9.0).contains(&x) { 3.0 } else { 0.0 }
    }
}

/// Thrown down in every way, it comes to rest, and never has more energy than it brought: on each kind of ground, on a slope, against a hut.
#[test]
fn comes_to_rest_wherever_it_falls() {
    use crate::Surface::*;
    ready();
    for surface in [Grass, LongGrass, Gravel, Asphalt, Water, Forest, Rock] {
        let field = Field(surface);
        for (k, bank) in [0.0, 1.2, -2.0, 3.1].into_iter().enumerate() {
            let way = attitude(k as f64, -0.6, bank);
            let mut a = Airplane::flying(DVec3::new(k as f64 * 2.0, 0.0, 2.5), way * DVec3::X * 5.0, way, DVec3::new(1.0, 0.0, 2.0), &HIGH, 0.0);
            let (first, mut most) = (energy(&a).0, f64::MIN);
            for _ in 0..600 {
                a.step(1.0 / 60.0, &Controls::default(), &HIGH, &field);
                most = most.max(energy(&a).0);
                assert!(a.motion.position.is_finite() && a.motion.rates.is_finite(), "lost on {surface:?}, banked {bank}");
            }
            let t = a.telemetry(&HIGH, &field);
            println!("{surface:?} {bank}: at {:.2} above the ground, {:.3} m/s, {:?}", t.height, a.motion.velocity.length(), a.damage.iter().map(|d| (d.part, (d.load / d.limit * 100.0).round())).collect::<Vec<_>>());
            assert!(most < first + 0.005, "energy rose from {first} to {most} J on {surface:?}, banked {bank}");
            assert!(a.motion.velocity.length() < 0.3, "still moves at {} m/s on {surface:?}, banked {bank}", a.motion.velocity.length());
        }
    }
}

#[test]
#[ignore = "for looking at"]
fn in_the_days_air() {
    ready();
    let files = |name: &str| std::process::Command::new("gunzip").args(["-c", &format!("{}/../assets/{name}.gz", env!("CARGO_MANIFEST_DIR"))]).output().ok().filter(|o| o.status.success()).map(|o| o.stdout);
    let ground = crate::ground::Terrain::read(&mut |n| files(n)).expect("the valley");
    for (wind, sun) in [(0.0, 0.0), (1.0, 1.0), (3.0, 1.0)] {
        let weather = crate::Weather { wind_speed: wind, thermals: sun, turbulence: sun, ..Default::default() };
        let air = crate::air::Atmosphere::new(&files, &ground, &weather, 1);
        let mut a = Airplane::launched(Launch { height: 60.0, speed: 2.4, pitch: 0.0, heading: 0.0, ..Default::default() }, &ground, &air, 0.0);
        let clock = std::time::Instant::now();
        for k in 0..3600 {
            if k % 300 == 0 {
                let t = a.telemetry(&air, &ground);
                println!("{:.0} s: {:.1} up, V {:.2} alpha {:.1} beta {:.1} bank {:.1} climb {:.2} air {:.2} n {:.2} gusts {:.2} wind {:.1} {:.1}", t.time, t.height, t.airspeed, t.alpha, t.beta, t.bank, t.climb_rate, t.air_climb, t.load_factor, t.gust_rms, t.wind_x, t.wind_y);
            }
            a.step(1.0 / 60.0, &Controls::default(), &air, &ground);
        }
        println!("{:.3} ms a frame", clock.elapsed().as_secs_f64() / 3.6);
    }
}

/// Where forty flights of 5 s are at their ends, twenty of them in gusts, with the sticks elsewhere in each second: written to `ENDS`, or if that is there already,
/// how far they are from it. Run with STEP at 1/3840 s, then as it is.
#[test]
#[ignore = "run at several STEPs, for VALIDATION.md"]
fn ends_up_here() {
    ready();
    let path = std::env::var("ENDS").expect("ENDS: where to write");
    let mut seed = 1u64;
    let mut stick = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    };
    let gusty = Gusty { wind: DVec3::ZERO, mirror: 1.0 };
    let ends: Vec<[f64; 3]> = (0..40).map(|n| {
        let air: &dyn Air = if n < 20 { &HIGH } else { &gusty };
        let mut a = Airplane::launched(Launch { height: 500.0, speed: 2.8 + 0.6 * stick(), bank: 0.3 * stick(), ..Default::default() }, &FlatGround, air, 0.0);
        for _ in 0..5 {
            let controls = Controls { elevator: 0.6 * stick(), rudder: 0.6 * stick(), throttle: stick().max(0.0) };
            (0..60).for_each(|_| a.step(1.0 / 60.0, &controls, air, &FlatGround));
        }
        a.motion.position.to_array()
    }).collect();
    let Ok(before) = std::fs::read(&path) else { return std::fs::write(path, serde_json::json!(ends).to_string()).expect("written") };
    let before: Vec<[f64; 3]> = serde_json::from_slice(&before).expect("ends");
    for (name, r) in [("still air", 0..20), ("gusts", 20..40)] {
        let mut apart: Vec<f64> = r.map(|k| DVec3::from(ends[k]).distance(DVec3::from(before[k])) * 1e3).collect();
        apart.sort_by(f64::total_cmp);
        println!("steps of 1/{:.0} s, {name}: apart by {:.1} mm in the middle flight, {:.1} in the worst of twenty", 1.0 / STEP, apart[10], apart[19]);
    }
}

/// A step gust on a wing that is held: the lift comes as Kuessner has it, and the tail feels the wing's change only once the air has come there from it.
#[test]
fn a_gust_comes_upon_the_wing_and_then_the_tail() {
    let mut a = gliding(3.3);
    a.roughness = 0.01;
    let speed = a.motion.velocity.length();
    let still = a.around(1.0, 1.0);
    let setting = a.setting();
    let (mut first, mut out) = (Loads::default(), Loads::default());
    loads(&a.shape, &a.motion, &still, &setting, &mut first);
    let up = a.motion.attitude * -DVec3::Z;
    let mut gusty = still.clone();
    gusty.gusts[..WING].iter_mut().for_each(|g| *g += up * 0.03);
    let middle = HALF;
    let (mut lifts, mut washes) = (vec![], vec![]);
    let start = a.motion.lags;
    let tail = |a: &Airplane| (a.washed(&a.front())[WING + 3]).dot(up);
    let before = tail(&a);
    for k in 0..1900 {
        loads(&a.shape, &a.motion, &gusty, &setting, &mut out);
        lifts.push(out.lift[middle] - first.lift[middle]);
        a.motion.lags = remember(&a.motion.lags, &out, 1.0);
        if k < 400 {
            // The downwash along the span held as it was, for the section's own answer
            a.motion.lags[forces::CIRCULATION..].copy_from_slice(&start[forces::CIRCULATION..]);
        }
        a.motion.position += a.motion.velocity * STEP;
        if k == 400 {
            washes.push(tail(&a) - before);
        }
        if k >= 400 && k % 8 == 0 {
            let front = a.front();
            a.wake.advance(&front, DVec3::ZERO, speed * 8.0 * STEP, 8.0 * STEP, None);
            washes.push(tail(&a) - before);
        }
    }
    let chord = a.shape.strips[middle].chord;
    let whole = lifts[399] / (1.0 - 0.5 * (-0.13 * 399.0 * STEP * 2.0 * speed / chord).exp());
    for k in [10, 30, 60, 120, 240] {
        let s = k as f64 * STEP * 2.0 * speed / chord;
        let known = 1.0 - 0.5 * (-0.13 * s).exp() - 0.5 * (-s).exp();
        println!("{s:.2} half chords: {:.3}, Kuessner {known:.3}", lifts[k] / whole);
        assert!((lifts[k] / whole - known).abs() < 0.08); // A little ahead: the gust's own separation comes later than its lift
    }
    // The tail stands half a meter behind the wing's trailing vortices
    let last = washes[washes.len() - 1];
    let at = |t: f64| washes[((t / (8.0 * STEP)) as usize).min(washes.len() - 1)] / last;
    println!("the wash at the tail, over its last ({last:.4} m/s): {:?}", [0.05, 0.1, 0.15, 0.2, 0.3, 0.5].map(|t| (at(t) * 100.0).round() / 100.0));
    assert!(at(0.05) < 0.4 && at(0.3) > 0.7);
}

/// As fast as it can fall, with power; and thrown about by gusts far stronger than any it would be flown in: every number stays one that can be.
#[test]
fn holds_together_as_numbers() {
    ready();
    struct Storm;
    impl Air for Storm {
        fn at(&self, p: DVec3, t: f64) -> AirSample {
            let turn = (p * 1.7 + DVec3::new(9.0, 7.0, 5.0) * t).to_array();
            AirSample { velocity: DVec3::from_array(turn.map(|v| 6.0 * v.sin())), ..standard(1300.0) }
        }
    }
    let down = attitude(0.0, -1.57, 0.0);
    let mut a = Airplane::flying(DVec3::Z * 900.0, down * DVec3::X * 8.0, down, DVec3::ZERO, &HIGH, 0.0);
    let mut b = Airplane::launched(Launch { height: 300.0, speed: 3.0, ..Default::default() }, &FlatGround, &Storm, 0.0);
    let (mut fast, mut shaken) = (0.0f64, 0.0f64);
    for k in 0..600 {
        // The nose held down
        let t = a.telemetry(&HIGH, &FlatGround);
        a.step(1.0 / 60.0, &Controls { elevator: (-0.05 * (t.pitch as f64 + 88.0) - 0.02 * t.pitch_rate as f64).clamp(-1.0, 1.0), throttle: 1.0, rudder: 0.0 }, &HIGH, &FlatGround);
        b.step(1.0 / 60.0, &Controls { elevator: (k as f64 * 0.1).sin(), rudder: (k as f64 * 0.07).cos(), throttle: 1.0 }, &Storm, &FlatGround);
        fast = fast.max(t.airspeed as f64);
        shaken = shaken.max(b.motion.rates.length());
        assert!(a.motion.velocity.length() < 30.0 && b.motion.velocity.length() < 30.0 && b.motion.rates.length() < 60.0, "{:?} {:?}", a.motion.velocity, b.motion);
    }
    println!("fell at {fast:.1} m/s, {:?}; shaken at {shaken:.1} rad/s, {:?}", a.damage.first(), b.damage.first());
}

/// In a steady glide what the telemetry says follows from each other and from the trim.
#[test]
fn tells_what_it_does() {
    let mut a = gliding(3.0);
    a.ordinary = true; // As the trim has it
    let (glide, _) = trim::at(1.225, 3.0, 0.0).expect("a trim");
    a.step(STEP, &Controls { elevator: Airplane::stick_for(glide.elevator), ..Default::default() }, &HIGH, &FlatGround);
    let t = a.telemetry(&HIGH, &FlatGround);
    let weight = a.shape.mass * G;
    for (name, told, known, within) in [
        ("airspeed", t.airspeed as f64, 3.0, 0.01), ("climb", t.climb_rate as f64, -glide.sink, 0.005), ("drag's loss", t.drag_loss_rate as f64, -glide.sink, 0.01),
        ("alpha", t.alpha as f64, glide.alpha.to_degrees(), 0.05), ("lift", t.lift as f64, weight * (glide.sink / 3f64).asin().cos(), 0.02 * weight), ("load factor", t.load_factor as f64, 1.0, 0.03),
        ("drag's parts", (t.cd_wing_profile + t.cd_induced + t.cd_tail + t.cd_body) as f64, t.cd as f64, 0.002), ("lift over drag", t.lift_to_drag as f64, (t.cl / t.cd) as f64, 1e-3),
        ("height", t.height as f64, 1000.0, 0.01), ("altitude", t.altitude as f64, 0.0, 1.0), ("ruddervator", t.ruddervator_left as f64, glide.elevator.to_degrees(), 1.0),
    ] {
        assert!((told - known).abs() < within, "{name}: {told}, not {known}");
    }
}

/// What the forces' view shows adds up to what the telemetry says: in a glide, in a climbing turn that it is thrown into, and in a stall. In the first two the pressure and the friction on the
/// surface are those of the strips' own lift and drag; in the stall the flow lags behind what the tables have at an angle of attack, and so does the lift.
#[test]
fn shows_all_of_its_forces() {
    let mut a = gliding(3.0);
    load_flow(&unzipped("flow-tables.bin.gz")).expect("sim/assets/flow-tables.bin.gz, from sim/tables/flow.py");
    let trim = Airplane::stick_for(a.ruddervators[0]);
    for (elevator, rudder, throttle, seconds, stalls) in [(trim, 0.0, 0.0, 1.0, false), (trim, 0.3, 0.6, 1.0, false), (0.95, 0.0, 0.0, 0.6, true)] {
        fly(&mut a, Controls { elevator, rudder, throttle }, seconds);
        let (t, seen) = (a.telemetry(&HIGH, &FlatGround), a.seen());
        let long = |s: &SeenStretch| s.ends[0].distance(s.ends[1]);
        let lift: f64 = seen.strips.iter().map(|s| s.lift.dot(seen.up) * s.width).chain(seen.body.iter().map(|s| s.lift.dot(seen.up) * long(s))).sum();
        let drag: f64 = seen.strips.iter().map(|s| (s.profile + s.induced) * s.width).chain(seen.body.iter().map(|s| s.drag * long(s))).sum();
        let parts: f64 = seen.lifts.iter().map(|l| l.force.dot(seen.up)).sum();
        for (what, shown, told) in [("lift", lift, t.lift), ("lift by parts", parts, t.lift), ("drag", drag, t.drag), ("drag by causes", seen.drags.iter().sum(), t.drag)] {
            assert!((shown - told as f64).abs() < 1e-5, "{what}: {shown} N, not {told}");
        }
        if stalls {
            break;
        }
        let (pressure, shear) = (a.wall(Wall::Pressure).unwrap(), a.wall(Wall::Shear).unwrap());
        let mean = |v: &[f32]| v.iter().sum::<f32>() as f64 / v.len() as f64;
        for (i, s) in a.shape.strips.iter().enumerate() {
            let p = &pressure[i * 2 * STATIONS..][..2 * STATIONS];
            let off = (mean(&p[STATIONS..]) - mean(&p[..STATIONS])) / a.loads.pressure[i] - a.loads.lift[i];
            let (skin, sheet) = (2.0 * mean(&shear[i * 2 * STATIONS..][..2 * STATIONS]), a.loads.sheets[i] / s.chord / s.skin);
            assert!(off.abs() < 0.08 && skin > 0.1 * sheet && skin < sheet, "strip {i} at {:.3} rad: cl off by {off}, {skin} Pa of friction in {sheet} of drag", a.loads.alpha[i]);
        }
        // The body's couple, which is all but nothing of its lift: by the pressure round it, and by its stretches (without the air that it takes along)
        let b = &a.shape.tables.header.body;
        let cells = 2 * STATIONS;
        let at = |k: f64| b.x[0] + (b.x[32] - b.x[0]) * (k / cells as f64).powi(2);
        let round = |k: usize| (0..ROUND - 1).map(|r| -pressure[(STRIPS + r) * cells + k] as f64 * (r as f64 / (ROUND - 1) as f64 * std::f64::consts::TAU).cos()).sum::<f64>() / (ROUND - 1) as f64 * std::f64::consts::TAU;
        let shown: f64 = (0..cells).map(|k| (at(k as f64 + 0.5) - a.shape.cg.x) * round(k) * (tables::interpolate(&b.x, &b.area, at(k as f64 + 0.5)) / std::f64::consts::PI).sqrt() * (at(k as f64 + 1.0) - at(k as f64))).sum();
        let told: f64 = a.shape.stretches.iter().zip(&a.loads.stretches).map(|(s, f)| s.at.x * f.z).sum();
        assert!((shown - told).abs() < 0.6 * told.abs(), "the body's couple: {shown} N m by its pressure, {told} by its stretches");
    }
}

/// In a turn the wing pays for its lift as in straight flight: by the square of it, and a little more as the wake is rolled round; and the tail does not pay for the wing.
#[test]
fn shares_the_drag_out_in_a_turn() {
    ready();
    let [(level, l), (turn, t)] = [0.0f64, 25.0].map(|bank| {
        let (_, _, a) = crate::airplane::held(1.225, 3.0, bank.to_radians(), 0.0).expect("a steady flight");
        let seen = a.seen();
        (seen.drags, seen.lifts[0].force.dot(seen.up))
    });
    println!("drag by causes [N]: {level:.4?} level, {turn:.4?} in the turn; the wing's lift {l:.3} and {t:.3} N");
    let more = turn[1] / level[1] / (t / l).powi(2);
    assert!((0.85..1.25).contains(&more) && turn[2] < 2.0 * level[2], "{more} times the lift's square");
}

/// The neutral point by small turns of the nose is the one of the derivatives.
#[test]
fn knows_its_neutral_point() {
    ready();
    for speed in [2.6, 3.3] {
        let [lift, pitch, ..] = derivatives(speed);
        let (_, share) = Airplane::neutral(speed).expect("a glide");
        assert!((share + pitch / lift).abs() < 0.01, "{share}, not {}", -pitch / lift);
    }
}
