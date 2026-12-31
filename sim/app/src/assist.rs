//! Help for whoever is learning: what lies between the pilot's sticks and the airplane's.

use flight::{Controls, Telemetry};

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Help {
    /// The sticks are the control surfaces.
    #[default]
    None,
    /// The sticks are the control surfaces, and what shakes the airplane is damped: slow rolls and swoops die out.
    Damped,
    /// The sideways stick asks for a bank and the other for a speed, and both are held.
    Held,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Assist {
    pub help: Help,
    /// The speed to hold with the stick let go [m/s].
    pub speed: f64,
    /// What the holding has found the airplane to need: pitch [deg], elevator and rudder [stick].
    learned: [f64; 3],
    /// The pitch of the last seconds [deg]: what a swoop is one from.
    level: Option<f64>,
    pub gains: Gains,
    /// The bank that is asked for now [deg].
    bank: f64,
    /// The throttle, which closes slowly: the nose has to come down with it.
    throttle: f64,
}

/// The most bank that the held stick asks for [deg], and how far it moves the speed to the slow side, where the stall is, and to the fast [m/s].
const BANK: f64 = 25.0;
/// How fast the bank asked for changes [deg/s]: a quick rudder at this speed slips more than it rolls, and stalls a wing.
const ROLL: f64 = 9.0;
/// The angle of attack from which the stick is eased forward [deg]: two less than the wing stalls at.
const ALPHA: f64 = 8.0;
const SLOWER: f64 = 0.15;
const FASTER: f64 = 1.3;

/// How strongly the holding acts. Found by a search over flights of the model: from a throw, after the motor, into turns and out of them.
#[derive(Clone, Copy, Debug)]
pub struct Gains(pub [f64; 11]);

impl Default for Gains {
    fn default() -> Self {
        Self([7.0, 1.5, 0.02, 0.15, 0.007, 0.012, 0.04, 8.0, 0.5, 9.0, 0.15])
    }
}

impl Assist {
    pub fn new(help: Help, speed: f64) -> Self {
        Self { help, speed, ..Default::default() }
    }

    /// The airplane's sticks from the pilot's, `dt` after the last ones. The gains were found by flying the model (the tests below).
    pub fn fly(&mut self, pilot: &Controls, t: &Telemetry, dt: f64) -> Controls {
        let (bank, pitch) = (t.bank as f64, t.pitch as f64);
        let (rolling, pitching) = (t.roll_rate as f64, t.pitch_rate as f64);
        match self.help {
            Help::None => *pilot,
            Help::Damped => {
                let level = self.level.get_or_insert(pitch);
                *level += (pitch - *level) * dt / 4.0;
                Controls {
                    elevator: (pilot.elevator - 0.004 * pitching - 0.006 * (pitch - *level)).clamp(-1.0, 1.0),
                    rudder: (pilot.rudder - 0.003 * rolling - 0.008 * bank * (1.0 - pilot.rudder.abs())).clamp(-1.0, 1.0),
                    ..*pilot
                }
            }
            Help::Held => {
                let g = self.gains.0;
                self.throttle += (pilot.throttle - self.throttle).clamp(-g[8] * dt, 1.5 * dt);
                let asked = self.speed - pilot.elevator * if pilot.elevator > 0.0 { SLOWER } else { FASTER };
                let speed = (asked + 0.8 * self.throttle + 0.3 * (bank.abs() / 10.0).min(1.0)) / bank.to_radians().cos().max(0.5).sqrt(); // A turn's lift takes more speed
                let off = (t.airspeed as f64 - speed).clamp(-0.8, 0.8);
                // Too fast: the nose comes up. By the pitch, and not by the elevator at once, since the airplane would swoop
                let nose = (1.6 - 5.0 * (speed - 2.5)).clamp(-9.0, 4.0) + 20.0 * self.throttle + g[0] * off + self.learned[0];
                self.bank += (pilot.rudder * BANK - self.bank).clamp(-g[9] * dt, g[9] * dt);
                let want = self.bank;
                let (nose, lean) = (nose - pitch, want - bank);
                if t.phase == 1.0 {
                    let grow = |v: &mut f64, rate: f64, most: f64| *v = (*v + rate * dt).clamp(-most, most);
                    grow(&mut self.learned[0], g[1] * off, 8.0);
                    grow(&mut self.learned[1], g[5] * nose.clamp(-10.0, 10.0), g[10]);
                    self.learned[2] -= self.learned[2] * dt / 3.0; // A turn that is over leaves nothing
                    grow(&mut self.learned[2], 0.01 * lean.clamp(-10.0, 10.0), 0.3);
                }
                Controls {
                    elevator: (self.learned[1] - 0.35 * self.throttle + (g[2] * nose).clamp(-g[3], g[3]) - g[4] * pitching - g[6] * (t.alpha as f64 - g[7]).clamp(0.0, 10.0)).clamp(-1.0, 1.0),
                    rudder: (self.learned[2] + 0.018 * want + 0.012 * lean - 0.004 * rolling).clamp(-1.0, 1.0),
                    throttle: self.throttle,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight::{airplane, air::StillAir, Airplane, FlatGround, Launch};

    const AIR: StillAir = StillAir { elevation: 1350.0 };

    fn start(height: f64, speed: f64) -> Airplane {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let out = std::process::Command::new("gunzip").args(["-c", concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/flight-tables.bin.gz")]).output().expect("gunzip");
            airplane::load(&out.stdout).expect("sim/assets/flight-tables.bin.gz");
        });
        Airplane::launched(Launch { height, speed, pitch: -0.05, heading: 1.0 }, &FlatGround, &AIR, 0.0)
    }

    /// Flies `seconds` with the pilot's sticks by time; the telemetry thirty times a second.
    fn fly(help: Help, mut a: Airplane, seconds: f64, pilot: impl Fn(f64) -> Controls) -> Vec<Telemetry> {
        let (dt, mut assist, mut out) = (1.0 / 60.0, Assist::new(help, 2.5), vec![]);
        for k in 0..(seconds * 60.0) as usize {
            let t = a.telemetry(&AIR, &FlatGround);
            let c = assist.fly(&pilot(k as f64 * dt), &t, dt);
            if std::env::var("SHOW").is_ok() && k % 30 == 0 {
                println!("{:5.1} V {:.2} bank {:6.1} pitch {:6.1} alpha {:5.1} beta {:5.1} e {:5.2} r {:5.2} z {:.2} st {:.1}", t.time, t.airspeed, t.bank, t.pitch, t.alpha, t.beta, c.elevator, c.rudder, t.height, t.stalled_left + t.stalled_right);
            }
            a.step(dt, &c, &AIR, &FlatGround);
            if k % 2 == 0 {
                out.push(t);
            }
        }
        out
    }

    fn cost(g: [f64; 11]) -> [f64; 5] {
        let stick = |elevator, rudder, throttle| Controls { elevator, rudder, throttle };
        type Pilot = Box<dyn Fn(f64) -> Controls>;
        let all: [(f64, f64, f64, Pilot); 5] = [
            (60.0, 3.4, 20.0, Box::new(move |_| stick(0.0, 0.0, 0.0))),
            (60.0, 2.6, 28.0, Box::new(move |s| stick(0.0, if (5.0..15.0).contains(&s) { 0.6 } else if (15.0..20.0).contains(&s) { -0.8 } else { 0.0 }, 0.0))),
            (60.0, 2.6, 22.0, Box::new(move |s| stick(1.0, if s > 8.0 { 1.0 } else { 0.0 }, 0.0))),
            (1.8, 2.6, 28.0, Box::new(move |s| stick(0.0, 0.0, if s > 0.5 && s < 13.0 { 1.0 } else { 0.0 }))),
            (60.0, 2.6, 24.0, Box::new(move |s| stick(if s < 6.0 { -1.0 } else if s < 14.0 { 0.0 } else { 0.7 }, 0.0, if s < 14.0 { 0.0 } else { 0.4 }))),
        ];
        std::array::from_fn(|i| {
            let (height, speed, seconds, pilot) = &all[i];
            let (dt, mut assist, mut a, mut sum) = (1.0 / 60.0, Assist::new(Help::Held, 2.5), start(*height, *speed), 0.0);
            assist.gains = Gains(g);
            for k in 0..(seconds * 60.0) as usize {
                let t = a.telemetry(&AIR, &FlatGround);
                let c = assist.fly(&pilot(k as f64 * dt), &t, dt);
                a.step(dt, &c, &AIR, &FlatGround);
                let calm = (t.pitch_rate as f64 / 20.0).powi(2) + (t.stalled_left as f64 + t.stalled_right as f64 - 0.6).max(0.0).powi(2);
                let low = if t.phase != 1.0 { 20.0 } else { 0.0 };
                sum += (calm + low + ((t.airspeed as f64 - 3.0).abs() - 1.5).max(0.0).powi(2)) * dt;
            }
            sum
        })
    }

    #[test]
    #[ignore]
    fn search() {
        let low: [f64; 11] = [1.0, 0.1, 0.004, 0.05, 0.001, 0.0, 0.0, 6.5, 0.12, 5.0, 0.05];
        let high: [f64; 11] = [12.0, 3.0, 0.06, 0.5, 0.02, 0.03, 0.1, 10.0, 0.7, 14.0, 0.4];
        let start_ = Gains::default().0;
        let best = std::sync::Mutex::new((cost(start_), start_));
        println!("start {:?}", best.lock().unwrap());
        let limit = std::time::Instant::now();
        std::thread::scope(|scope| {
            for thread in 0..3u64 {
                let best = &best;
                scope.spawn(move || {
                    let mut seed = 77 + thread * 1000;
                    let mut random = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as f64 / (1u64 << 31) as f64 };
                    let mut n = 0;
                    while limit.elapsed().as_secs() < 420 {
                        n += 1;
                        let from = best.lock().unwrap().1;
                        let wide = if n < 14 { 1.0 } else { 0.25 };
                        let g: [f64; 11] = std::array::from_fn(|i| {
                            if n < 14 || random() < 0.45 { let base = if n < 14 { (low[i] * high[i].max(1e-3)).max(1e-6).sqrt() } else { from[i] }; (base + wide * (random() - 0.5) * (high[i] - low[i])).clamp(low[i], high[i]) } else { from[i] }
                        });
                        let c = cost(g);
                        let total = |c: &[f64; 5]| c.iter().sum::<f64>();
                        let mut b = best.lock().unwrap();
                        if total(&c) < total(&b.0) {
                            println!("{:.0} s: {:.3} {:.2?} {:.4?}", limit.elapsed().as_secs_f64(), total(&c), c, g);
                            *b = (c, g);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn it_settles_at_the_speed_asked_for() {
        let t = fly(Help::Held, start(60.0, 3.2), 25.0, |_| Controls::default());
        for t in &t[15 * 30..] {
            assert!((t.airspeed - 2.5).abs() < 0.12 && t.bank.abs() < 3.0, "{} m/s at {} deg of bank after {} s", t.airspeed, t.bank, t.time);
        }
    }

    #[test]
    fn it_turns_as_asked_and_comes_back_level() {
        let t = fly(Help::Held, start(60.0, 2.6), 30.0, |s| Controls { rudder: if (5.0..18.0).contains(&s) { 0.55 } else { 0.0 }, ..Default::default() });
        for t in &t[13 * 30..18 * 30] {
            assert!((t.bank - 0.55 * BANK as f32).abs() < 5.0 && t.airspeed < 3.3, "{} deg at {} m/s after {} s", t.bank, t.airspeed, t.time);
        }
        assert!(t[27 * 30..].iter().all(|t| t.bank.abs() < 4.0));
    }

    #[test]
    fn full_sticks_do_not_stall_it() {
        let t = fly(Help::Held, start(60.0, 2.6), 25.0, |s| Controls { elevator: 1.0, rudder: if s > 8.0 { 1.0 } else { 0.0 }, throttle: 0.0 });
        assert!(t[5 * 30..].iter().all(|t| t.stalled_left + t.stalled_right < 1.2 && t.bank.abs() < 35.0));
    }

    #[test]
    fn it_climbs_on_the_motor() {
        let t = fly(Help::Held, start(1.8, 2.6), 25.0, |s| Controls { throttle: if s > 0.5 { 1.0 } else { 0.0 }, ..Default::default() });
        assert!(t[24 * 30].height > 20.0 && t.iter().all(|t| t.pitch < 50.0 && t.bank.abs() < 20.0), "{} m", t[24 * 30].height);
    }

    #[test]
    fn it_glides_again_after_the_motor() {
        let t = fly(Help::Held, start(1.8, 2.6), 35.0, |s| Controls { throttle: if s < 15.0 { 1.0 } else { 0.0 }, ..Default::default() });
        for t in &t[25 * 30..] {
            assert!((t.airspeed - 2.5).abs() < 0.2, "{} m/s after {} s", t.airspeed, t.time);
        }
    }

    #[test]
    fn damped_a_push_dies_out() {
        let t = fly(Help::Damped, start(60.0, 2.5), 25.0, |s| Controls { rudder: if (2.0..3.0).contains(&s) { 0.7 } else { 0.0 }, ..Default::default() });
        assert!(t[18 * 30..].iter().all(|t| t.bank.abs() < 8.0 && t.pitch.abs() < 15.0));
    }
}
