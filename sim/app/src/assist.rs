//! Help for whoever is learning: what lies between the pilot's sticks and the airplane's.
//!
//! One thing is there without any help, as the build steps have it set on the transmitter: the throttle is mixed to the elevator (`MIX`).
//!
//! The help moves the same sticks as the pilot, through the same servos, sixty times a second, by what a small flight controller can know: the attitude, heading
//! and rates (gyro and accelerometer), the load, the airspeed, the air's density, and the thrust, by the motor's speed and the airspeed.
//!
//! "Damped" is the stabilizer that the receiver's board can have (`GYRO`), as far as it is documented.
//!
//! "Held" has two loops, state feedbacks as a linear-quadratic regulator has them for the flight's own answers to small sticks at 2.4 to 4.5 m/s, then moved by a
//! search over flights in calm and rough air (`search` in the tests; to be run again for another design). The elevator holds a pitch, the known one of the
//! speed, bank and thrust and more or less of it by the error of the speed: so the nose comes down with the motor, and not after the speed is lost. The rudder
//! holds a bank, that of the stick, or with the stick let go the one that brings the heading back. How fast it banks is the airplane's own limit: the first
//! second of a turn is flown at full rudder.

use flight::{airplane::ELEVATOR_THROW, Controls, Telemetry};

/// The throttle's mix to the elevator at so much throttle, and even from none: trailing edges down by so much [deg]. The most that still climbs, the stick let go,
/// with the trim three and a half degrees off: `mix` of `sim/tables/hands_off.py`. Too little only lifts the nose; five degrees are a dive.
const MIX: f64 = 1.0;
const MIX_AT: f64 = 0.6;

/// The stabilizer of the receiver's board, SR3X, which its versions with a "-G" have: a gyro on three axes, whose elevator and rudder work against the turning
/// about theirs, before the mix of the V-tail. Each axis has a sensitivity of 0 to 125, and a switch on the transmitter chooses between none and two sets of them,
/// for which a seller of airplanes with this board starts with 45 and 65. Its settings have nothing for leveling, for keeping a heading, or for giving way to
/// the stick, so there is none of it here. What a sensitivity comes to is documented nowhere: here 100 is 0.61% of the stick's way for each deg/s, which is all
/// that FlightStab gives (github.com/noobee/FlightStab, a small stabilizer whose code is public).
/// Sources: Crossover-RX's "MXL-RX62E V3.0" and "Configuration Tool Instructions" (buzzardmodels.com), and MinimumRC's "Gyro Instruction".
const GYRO: f64 = 0.0061 / 100.0;

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Help {
    /// The sticks are the control surfaces, with the transmitter's mix.
    #[default]
    None,
    /// The same, and the board's gyro works against every turning.
    Damped,
    /// The sideways stick asks for a bank and the other for a speed, and both are held; let go, the heading is.
    Held,
}

/// Of the holding.
#[derive(Clone, Copy, Debug)]
struct Gains {
    /// Pitch for each m/s too fast [deg], and gathered over time [deg/s].
    speed: f64,
    speed_kept: f64,
    /// Elevator for each degree of pitch, and against each deg/s; and forward for each unit of lift coefficient over `MOST_LIFT`.
    pitch: f64,
    pitching: f64,
    lift: f64,
    /// Elevator forward for a thrust of the weight, and back for a bank of 30 deg.
    thrust: f64,
    turn: f64,
    /// Rudder for each degree of bank, against each deg/s of yaw over that of a clean turn, and gathered over time [1/s].
    bank: f64,
    yawing: f64,
    bank_kept: f64,
    /// Bank for each degree off the heading, and at the most [deg]; and how far the heading goes on for each degree of bank as the stick is let go.
    heading: f64,
    heading_most: f64,
    lead: f64,
    /// Speed over the one asked for: for each degree of bank and for each g of the load's swings [m/s]; and how fast it is given back [m/s^2].
    banked: f64,
    rough: f64,
    given_back: f64,
}

const HELD: Gains = Gains {
    speed: 12.0, speed_kept: 0.69, pitch: 0.16, pitching: 0.0064, lift: 0.64, thrust: 1.0, turn: 0.2, bank: 0.3, yawing: 0.015, bank_kept: 0.0054,
    heading: 0.3, heading_most: 4.0, lead: 0.21, banked: 0.032, rough: 2.5, given_back: 0.4,
};

/// The most bank that the held stick asks for [deg], and how far it moves the speed to the slow side, where the stall is, and to the fast [m/s].
const BANK: f64 = 28.0;
const SLOWER: f64 = 0.15;
const FASTER: f64 = 1.3;
/// The least speed that carries a turn, at no bank [m/s at sea level]; and the speed over the one asked for at full throttle, where the climb is the best [m/s].
const TURNS_FROM: f64 = 2.3;
const CLIMBS: f64 = 1.6;
/// How fast the throttle opens and closes [1/s].
const OPENS: f64 = 1.5;
const CLOSES: f64 = 0.8;
/// The lift coefficient from which the stick is eased forward (the wing has 1.01), and the speed at which the weight takes one of 1 at sea level, squared [m^2/s^2].
const MOST_LIFT: f64 = 0.92;
const LOADING: f64 = 4.22;

#[derive(Clone, Copy, Debug)]
pub struct Assist {
    pub help: Help,
    /// The speed to hold with the stick let go [m/s].
    pub speed: f64,
    /// The sensitivity of the board's gyro, 0 to 125.
    pub gyro: f64,
    gains: Gains,
    /// What the holding has found the airplane to need over what is known of it: pitch [deg] and rudder [stick].
    learned: [f64; 2],
    /// The heading to hold [deg], while the stick asks for no turn.
    heading: Option<f64>,
    /// The speed over the one asked for that turns and the motor take [m/s]: at once when they come, given back slowly.
    extra: f64,
    /// The mean square of the load's swings over some seconds [g^2]: how rough the air is.
    rough: f64,
    /// The throttle, which closes within a second or so.
    throttle: f64,
}

/// `angle` [deg] between -180 and 180.
fn wrapped(angle: f64) -> f64 {
    (angle + 180.0).rem_euclid(360.0) - 180.0
}

impl Assist {
    pub fn new(help: Help, speed: f64) -> Self {
        Self { help, speed, gyro: 65.0, gains: HELD, learned: [0.0; 2], heading: None, extra: 0.0, rough: 0.0, throttle: 0.0 }
    }

    /// The same help, as at the start of a flight.
    pub fn anew(&self) -> Self {
        Self { gyro: self.gyro, ..Self::new(self.help, self.speed) }
    }

    /// The airplane's sticks from the pilot's, `dt` after the last ones.
    pub fn fly(&mut self, pilot: &Controls, t: &Telemetry, dt: f64) -> Controls {
        let (bank, pitch, airspeed) = (t.bank as f64, t.pitch as f64, (t.airspeed as f64).max(1.0));
        let push = (t.thrust / t.weight) as f64;
        // The rates of a clean turn at this bank [deg/s]: only what is over them is to be damped
        let turning = (9.81 * bank.clamp(-40.0, 40.0).to_radians().tan() / airspeed).to_degrees();
        let pitching = t.pitch_rate as f64 - turning * bank.to_radians().sin();
        let yawing = t.yaw_rate as f64 - turning;
        // The transmitter's mix; the holding knows the thrust by itself
        let mixed = pilot.elevator - (MIX * pilot.throttle / MIX_AT).to_radians() / ELEVATOR_THROW;
        match self.help {
            Help::None => Controls { elevator: mixed.clamp(-1.0, 1.0), ..*pilot },
            Help::Damped => {
                let against = GYRO * self.gyro;
                Controls { elevator: (mixed - against * t.pitch_rate as f64).clamp(-1.0, 1.0), rudder: (pilot.rudder - against * t.yaw_rate as f64).clamp(-1.0, 1.0), ..*pilot }
            }
            Help::Held => self.hold(pilot, t, dt, [bank, pitch, airspeed, push, pitching, yawing]),
        }
    }

    fn hold(&mut self, pilot: &Controls, t: &Telemetry, dt: f64, [bank, pitch, airspeed, push, pitching, yawing]: [f64; 6]) -> Controls {
        let k = self.gains;
        let thin = (1.225 / t.density as f64).sqrt();
        let v = airspeed / thin; // At sea level's density, as the wing feels it
        let cos = bank.to_radians().cos().max(0.5);
        self.throttle += (pilot.throttle - self.throttle).clamp(-CLOSES * dt, OPENS * dt);

        // Sideways. With the motor's nose-high climb a turn is left with less bank
        let want = if pilot.rudder.abs() > 0.03 {
            self.heading = None;
            pilot.rudder * BANK * (1.0 - 0.35 * self.throttle)
        } else {
            let heading = t.heading as f64;
            let to = *self.heading.get_or_insert(heading + (k.lead * bank).clamp(-12.0, 12.0));
            (k.heading * wrapped(to - heading)).clamp(-k.heading_most, k.heading_most)
        };
        let lean = want - bank;

        // Lengthways: the speed, and the pitch that holds it, by the glide's slope or the climb's and the angle of attack that the lift takes
        let asked = (self.speed - pilot.elevator * if pilot.elevator > 0.0 { SLOWER } else { FASTER }) / thin;
        let turn = (TURNS_FROM + k.banked * bank.abs() - asked).max(0.0) * (bank.abs() / 5.0).min(1.0);
        self.extra = turn.max(CLIMBS * self.throttle.min(pilot.throttle)).max(self.extra - k.given_back * dt);
        self.rough += ((t.load_factor as f64 - 1.0 / cos).powi(2) - self.rough) * dt / 4.0;
        let off = v - asked - self.extra.max(k.rough * self.rough.sqrt());
        let left = push * (pilot.throttle / self.throttle.max(0.01)).min(1.0); // Of the thrust, once the throttle is where the pilot has it: the nose goes ahead of it
        let drag = (0.075 + 0.06 * (v - 3.2).max(0.0)) / cos; // Over the weight, by the polar
        let slope = (left - drag).clamp(-0.6, 0.6).asin().to_degrees() + (0.2 + 8.0 * (LOADING / (v * v) / cos).min(0.9)) * cos;
        let nose = (slope + (k.speed * off).clamp(-18.0, 18.0) + self.learned[0]).clamp(-30.0, 32.0 - 0.4 * bank.abs().min(60.0));
        let lift = t.load_factor as f64 * LOADING / (v * v);

        if t.phase == 1.0 {
            let grow = |v: &mut f64, rate: f64, most: f64| *v = (*v + rate * dt).clamp(-most, most);
            grow(&mut self.learned[0], k.speed_kept * off.clamp(-0.5, 0.5), 8.0);
            self.learned[1] -= self.learned[1] * dt / 4.0; // A turn that is over leaves nothing
            grow(&mut self.learned[1], k.bank_kept * lean.clamp(-8.0, 8.0), 0.3);
        }
        let firm = (3.2 / v).min(1.0); // The surfaces do more at speed
        let known = k.turn * (bank.abs().min(32.0) / 30.0).powi(2) - k.thrust * push - 0.05 * (v - 2.4);
        Controls {
            elevator: (known + (firm * k.pitch * (nose - pitch)).clamp(-1.0, 1.0) - firm * k.pitching * pitching - k.lift * (lift - MOST_LIFT).clamp(0.0, 0.5)).clamp(-1.0, 1.0),
            rudder: (self.learned[1] + 0.027 * want + firm * (k.bank * lean - k.yawing * yawing)).clamp(-1.0, 1.0),
            throttle: self.throttle,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flight::{air::{Atmosphere, StillAir}, airplane, ground::Terrain, Air, Airplane, FlatGround, Ground, Launch, Weather};

    const AIR: StillAir = StillAir { elevation: 1350.0 };
    const DT: f64 = 1.0 / 60.0;
    const TRIMMED: f64 = 3.0 * 1.066; // 3 m/s at sea level, in the air of `AIR`

    fn unzipped(name: &str) -> Option<Vec<u8>> {
        let path = format!("{}/../assets/{name}.gz", env!("CARGO_MANIFEST_DIR"));
        std::process::Command::new("gunzip").args(["-c", &path]).output().ok().filter(|o| o.status.success()).map(|o| o.stdout)
    }

    fn ready() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| airplane::load(&unzipped("flight-tables.bin").expect("sim/assets/flight-tables.bin.gz")).expect("tables"));
    }

    fn thrown(air: &dyn Air) -> Airplane {
        ready();
        Airplane::launched(Launch { height: 1.8, speed: 2.6, pitch: -0.05, heading: 1.0, ..Default::default() }, &FlatGround, air, 0.0)
    }

    fn gliding(speed: f64, air: &dyn Air) -> Airplane {
        ready();
        airplane::trimmed_at(Launch { height: 60.0, speed, heading: 1.0, ..Default::default() }, 0.0, &FlatGround, air, 0.0).expect("a glide")
    }

    /// Flies `seconds`, or to the ground, with the pilot's sticks by time; the telemetry of each frame. `late`: frames that the help's sticks take to arrive.
    fn fly_late(mut assist: Assist, late: usize, mut a: Airplane, air: &dyn Air, ground: &dyn Ground, seconds: f64, pilot: impl Fn(f64) -> Controls) -> Vec<Telemetry> {
        let mut out = vec![];
        let mut sent = std::collections::VecDeque::new();
        for k in 0..(seconds / DT) as usize {
            let t = a.telemetry(air, ground);
            sent.push_back(assist.fly(&pilot(k as f64 * DT), &t, DT));
            let c = if sent.len() > late { sent.pop_front() } else { sent.front().copied() }.unwrap_or_default();
            if std::env::var("SHOW").is_ok() && k % 30 == 0 {
                println!("{:5.1} V {:.2} bank {:6.1} heading {:6.1} pitch {:6.1} alpha {:5.1} beta {:5.1} e {:5.2} r {:5.2} z {:.2} st {:.1}", t.time, t.airspeed, t.bank, t.heading, t.pitch, t.alpha, t.beta, c.elevator, c.rudder, t.height, t.stalled_left + t.stalled_right);
            }
            a.step(DT, &c, air, ground);
            out.push(t);
            if t.phase > 1.5 {
                break;
            }
        }
        out
    }

    fn fly(help: Help, a: Airplane, seconds: f64, pilot: impl Fn(f64) -> Controls) -> Vec<Telemetry> {
        fly_late(Assist::new(help, 2.5), 0, a, &AIR, &FlatGround, seconds, pilot)
    }

    fn at(t: &[Telemetry], seconds: f64) -> &Telemetry {
        &t[((seconds / DT) as usize).min(t.len() - 1)]
    }

    /// The turn from one time to another [deg].
    fn turned(t: &[Telemetry], from: f64, to: f64) -> f64 {
        t[(from / DT) as usize..((to / DT) as usize).min(t.len())].windows(2).map(|w| wrapped((w[1].heading - w[0].heading) as f64)).sum()
    }

    /// The seconds in which more than half of the wing is stalled (a quarter always is, near the trailing edge), or it hardly flies.
    fn stalled(t: &[Telemetry]) -> f64 {
        t.iter().filter(|t| t.stalled_left + t.stalled_right > 1.2 || t.airspeed < 1.7).count() as f64 * DT
    }

    fn key(from: f64, to: f64, rudder: f64) -> impl Fn(f64) -> Controls {
        move |s| Controls { rudder: if (from..to).contains(&s) { rudder } else { 0.0 }, ..Default::default() }
    }

    fn motor(throttle: f64, until: f64) -> impl Fn(f64) -> Controls {
        move |s| Controls { throttle: if (0.5..until).contains(&s) { throttle } else { 0.0 }, ..Default::default() }
    }

    #[test]
    fn a_key_banks_at_once_and_let_go_the_heading_stays() {
        for side in [1.0, -1.0] {
            let t = fly(Help::Held, gliding(2.5, &AIR), 16.0, key(2.0, 5.0, side));
            let bank = [2.5, 3.0, 5.0, 7.0].map(|s| side * at(&t, s).bank as f64);
            let after = [6.0, 7.0, 11.0, 15.9].map(|s| side * turned(&t, 5.0, s));
            println!("bank after 0.5, 1, 3 s: {:.1?}, 2 s after it: {:.1}; the turn 1, 2, 6, 11 s after it: {after:.0?}; stalled {:.1} s", &bank[..3], bank[3], stalled(&t));
            assert!(bank[0] > 4.0 && bank[1] > 8.5 && bank[2] > 20.0 && bank[3].abs() < 5.0);
            assert!(after[1] < 60.0 && after[2].abs() < 15.0 && after[3].abs() < 15.0 && stalled(&t) == 0.0);
        }
    }

    /// Up and down the speeds that it is flown at, and in thick air and thin.
    #[test]
    fn a_held_key_holds_a_steep_turn() {
        for (speed, stick, elevation) in [(2.5, 0.0, 1350.0), (2.4, 1.0, 1350.0), (2.5, -1.0, 1350.0), (3.2, 0.0, 1350.0), (2.4, 0.0, 0.0), (2.6, 0.0, 2600.0)] {
            let air = StillAir { elevation };
            let t = fly_late(Assist::new(Help::Held, speed), 0, gliding(speed.max(2.5), &air), &air, &FlatGround, 26.0, |s| Controls { elevator: stick, ..key(3.0, 13.0, 1.0)(s) });
            let (turn, last) = (&t[(9.0 / DT) as usize..(13.0 / DT) as usize], t[t.len() - 1]);
            let [least, most] = [f32::min, f32::max].map(|f| turn.iter().map(|t| t.bank).reduce(f).unwrap());
            println!("{speed} m/s, stick {stick}, {elevation} m: bank {least:.1} to {most:.1} at {:.2} m/s, turn after it {:.0}, speed at last {:.2}, stalled {:.1} s", at(&t, 12.0).airspeed, turned(&t, 13.0, 25.9), last.airspeed, stalled(&t));
            assert!(least > 18.0 && // Full rudder has no more at 3.8 m/s
                 most < 32.0 && stalled(&t) < 0.1 && turned(&t, 13.0, 25.9).abs() < 20.0 && last.bank.abs() < 3.0);
            assert!((last.airspeed as f64 - speed + stick * if stick > 0.0 { SLOWER } else { FASTER }).abs() < 0.2);
        }
    }

    #[test]
    fn it_climbs_on_the_motor_and_glides_on_when_it_stops() {
        let t = fly(Help::Held, thrown(&AIR), 30.0, motor(1.0, 12.0));
        let slowest = t.iter().map(|t| t.airspeed).fold(9.0, f32::min);
        println!("up to {:.1} m; the slowest {slowest:.2} m/s; 6 s after the motor {:.2} m/s, at last {:.2}", at(&t, 13.0).height, at(&t, 18.0).airspeed, t[t.len() - 1].airspeed);
        assert!(at(&t, 13.0).height > 18.0 && t.iter().all(|t| t.pitch < 40.0 && t.bank.abs() < 8.0));
        assert!(slowest > 2.3 && (at(&t, 18.0).airspeed - 2.5).abs() < 0.35 && (t[t.len() - 1].airspeed - 2.5).abs() < 0.15 && stalled(&t) == 0.0);
        let t = fly(Help::Held, thrown(&AIR), 20.0, |s| Controls { rudder: key(4.0, 8.0, 1.0)(s).rudder, ..motor(1.0, 12.0)(s) });
        assert!(at(&t, 7.9).bank > 14.0 && t.iter().all(|t| t.bank.abs() < 32.0) && stalled(&t) == 0.0, "a turn on the motor: {} deg", at(&t, 7.9).bank);
    }

    /// The controller's margins: with half or twice of what it asks the surfaces for, or with its sticks 50 ms late, it still flies the same.
    #[test]
    fn it_has_margins() {
        for (name, gain, late) in [("half", 0.5, 0), ("twice", 2.0, 0), ("late", 1.0, 3)] {
            for speed in [2.4, 3.2, 4.2] {
                let mut assist = Assist::new(Help::Held, speed);
                let g = &mut assist.gains;
                for k in [&mut g.pitch, &mut g.pitching, &mut g.bank, &mut g.yawing] {
                    *k *= gain;
                }
                let t = fly_late(assist, late, gliding(speed.max(2.5), &AIR), &AIR, &FlatGround, 16.0, key(2.0, 4.0, 1.0));
                let shakes = t[(12.0 / DT) as usize..].iter().map(|t| t.pitch_rate.abs().max(t.roll_rate.abs())).fold(0.0, f32::max);
                println!("{name}, {speed} m/s: rates of {shakes:.1} deg/s at last, turn {:.0}", turned(&t, 4.0, 15.9));
                assert!(shakes < 3.0 && at(&t, 15.9).bank.abs() < 3.0 && stalled(&t) < 0.1);
            }
        }
    }

    /// What the gyro does, by its sensitivity: for a look.
    #[test]
    #[ignore = "prints"]
    fn gyro() {
        ready();
        let ground = Terrain::read(&mut |n| unzipped(n)).expect("the valley");
        for gyro in [0.0, 45.0, 65.0, 100.0, 125.0, 250.0, 500.0] {
            let with = |speed| Assist { gyro, ..Assist::new(Help::Damped, speed) };
            for (name, weather) in days() {
                let air = Atmosphere::new(&unzipped, &ground, &weather, 1);
                let flights = alone(with(2.5), &air, &ground, 8);
                let rms = |f: &dyn Fn(&Telemetry) -> f32| (flights.iter().flatten().map(|t| f(t).powi(2)).sum::<f32>() / flights.iter().map(Vec::len).sum::<usize>() as f32).sqrt();
                println!("gyro {gyro}, {name}: speed, rms, stalled s/min, off heading {:.2?}; rms bank {:.1}, pitch rate {:.1}, yaw rate {:.1}, sideslip {:.1}", kept(&flights), rms(&|t| t.bank), rms(&|t| t.pitch_rate), rms(&|t| t.yaw_rate), rms(&|t| t.beta));
            }
            for stick in [0.4, 0.7, 1.0] {
                let t = fly_late(with(2.5), 0, gliding(2.7, &AIR), &AIR, &FlatGround, 12.0, key(1.0, 9.0, stick));
                println!("  rudder {stick}: bank after 1, 2, 4, 8 s {:.0?}, yaw rate {:.0}, speed {:.2}", [2.0, 3.0, 5.0, 8.9].map(|s| at(&t, s).bank), at(&t, 8.9).yaw_rate, at(&t, 8.9).airspeed);
            }
            for speed in [2.7, 4.2, 6.0] {
                let t = fly_late(with(speed), 0, gliding(speed, &AIR), &AIR, &FlatGround, 8.0, |s| Controls { elevator: if (1.0..1.3).contains(&s) { 0.3 } else { 0.0 }, ..Default::default() });
                println!("  nudged at {speed}: pitch rate after 1, 2, 4 s {:.1?}", [2.0, 3.0, 5.0].map(|s| at(&t, s).pitch_rate));
            }
        }
    }

    fn days() -> Vec<(&'static str, Weather)> {
        Weather::presets().into_iter().filter(|p| ["First thermals", "Strong midday", "Breezy"].contains(&p.0)).map(|p| (p.0, p.1)).collect()
    }

    /// Flights from 40 m into the wind in the air of a day, hands off, but for the last meters.
    fn alone(assist: Assist, air: &Atmosphere, ground: &dyn Ground, flights: usize) -> Vec<Vec<Telemetry>> {
        (0..flights).map(|k| {
            let launch = Launch { height: 40.0, speed: 2.5, heading: air.weather().wind_from.to_radians(), ..Default::default() };
            let a = airplane::trimmed_at(launch, 0.0, ground, air, 100.0 + 173.0 * k as f64).expect("a glide");
            let mut t = fly_late(assist, 0, a, air, ground, 40.0, |_| Controls::default());
            t.retain(|t| t.height > 2.0);
            t
        }).collect()
    }

    /// Of such flights: the speed's mean and rms about it [m/s], the seconds stalled in a minute, and the heading's rms off the first [deg].
    fn kept(flights: &[Vec<Telemetry>]) -> [f64; 4] {
        let n = flights.iter().map(Vec::len).sum::<usize>() as f64;
        let mean = |f: &dyn Fn(&Telemetry) -> f64| flights.iter().flatten().map(f).sum::<f64>() / n;
        let speed = mean(&|t| t.airspeed as f64);
        let off = flights.iter().flat_map(|f| f.iter().map(|t| wrapped((t.heading - f[0].heading) as f64).powi(2))).sum::<f64>() / n;
        [speed, mean(&|t| (t.airspeed as f64 - speed).powi(2)).sqrt(), flights.iter().map(|f| stalled(f)).sum::<f64>() / n / DT * 60.0, off.sqrt()]
    }

    #[test]
    fn left_alone_in_rough_air_it_keeps_its_speed_and_its_way() {
        ready();
        let ground = Terrain::read(&mut |n| unzipped(n)).expect("the valley");
        for ((name, weather), [spread, stalls, away]) in days().into_iter().zip([[0.25, 0.5, 25.0], [0.35, 1.0, 40.0], [0.45, 2.0, 55.0]]) {
            let air = Atmosphere::new(&unzipped, &ground, &weather, 1);
            let of = |help: Help| kept(&alone(Assist::new(help, 2.5), &air, &ground, 6));
            let held = of(Help::Held);
            println!("{name}: speed, its rms, seconds stalled a minute, rms off the heading: Held {held:.2?}, Damped {:.2?}, alone {:.2?}", of(Help::Damped), of(Help::None));
            assert!(held[1] < spread && held[2] < stalls && held[3] < away);
        }
    }

    #[test]
    fn full_sticks_do_not_stall_it() {
        let t = fly(Help::Held, gliding(2.5, &AIR), 25.0, |s| Controls { elevator: 1.0, rudder: if s > 8.0 { 1.0 } else { 0.0 }, throttle: 0.0 });
        assert!(stalled(&t) == 0.0 && t.iter().all(|t| t.bank.abs() < 32.0));
    }

    /// The elevator of the glide at 3 m/s at sea level, for which the tab trims it outside "Held".
    fn trim() -> f64 {
        ready();
        airplane::held(1.0746, TRIMMED, 0.0, 0.0).expect("a glide").1.elevator
    }

    /// The swings of the pitch that a pull leaves, from the second one on: smaller, the more sensitive the gyro is; and at none it is the airplane alone.
    #[test]
    fn damped_a_pull_dies_out_sooner() {
        let elevator = trim();
        let swings = |help: Help, gyro: f64| {
            let t = fly_late(Assist { gyro, ..Assist::new(help, 2.5) }, 0, gliding(TRIMMED, &AIR), &AIR, &FlatGround, 14.0, |s| Controls { elevator: elevator + key(1.0, 1.5, 0.5)(s).rudder, ..Default::default() });
            (t[(5.0 / DT) as usize..].iter().map(|t| (t.pitch_rate as f64).powi(2)).sum::<f64>() * DT / 9.0).sqrt()
        };
        let [alone, none, low, high, most] = [(Help::None, 0.0), (Help::Damped, 0.0), (Help::Damped, 45.0), (Help::Damped, 65.0), (Help::Damped, 125.0)].map(|(h, g)| swings(h, g));
        println!("rms of the pitch rate, 4 to 13 s after a pull: alone {alone:.2} deg/s, gyro at 0 {none:.2}, 45 {low:.2}, 65 {high:.2}, 125 {most:.2}");
        assert!(none == alone && low < 0.8 * alone && high < low && most < high);
    }

    /// It knows nothing but rates, so it pushes against a turn too: the same stick banks the airplane less.
    #[test]
    fn damped_it_turns_less() {
        let elevator = trim();
        let bank = |help| at(&fly(help, gliding(TRIMMED, &AIR), 10.0, |s| Controls { elevator, ..key(1.0, 9.0, 0.5)(s) }), 8.9).bank;
        let [alone, damped] = [Help::None, Help::Damped].map(bank);
        println!("half a stick banks it {alone:.0} deg alone and {damped:.0} with the gyro");
        assert!(damped > 6.0 && damped < 0.9 * alone);
    }

    /// With nothing but the motor's key, from the throw on, and as it is let go: as alone, with the nose a little lower.
    #[test]
    fn damped_the_motor_alone_climbs() {
        let elevator = trim();
        let [alone, damped] = [Help::None, Help::Damped].map(|help| {
            let t = fly(help, thrown(&AIR), 40.0, |s| Controls { elevator, ..motor(MIX_AT, 20.0)(s) });
            let [pitch, bank] = [|t: &Telemetry| t.pitch, |t: &Telemetry| t.bank.abs()].map(|f| t.iter().map(f).fold(0.0, f32::max));
            println!("{help:?}: pitch {pitch:.0} deg at most, bank {bank:.0}, up to {:.1} m, the slowest {:.2} m/s, stalled {:.1} s, at last {:.2} m/s", at(&t, 21.0).height, t.iter().map(|t| t.airspeed).fold(9.0, f32::min), stalled(&t), t[t.len() - 1].airspeed);
            assert!(at(&t, 21.0).height > 12.0 && bank < 30.0 && stalled(&t) < 1.0 && (t[t.len() - 1].airspeed - 3.2).abs() < 0.4);
            pitch
        });
        assert!(damped < alone && alone < 42.0);
    }

    /// The transmitter's mix as the build steps have it, at sea level: trimmed for 3 m/s, the stick let go, the throttle set at once; and the trim three and a half degrees off. And what the mix is not to be.
    #[test]
    fn alone_it_climbs_with_the_mix_and_the_trim_off() {
        ready();
        let (_, glide, a) = airplane::held(1.225, 3.0, 0.0, 0.0).expect("a glide");
        let air = StillAir { elevation: 0.0 };
        let climb = |more: f64| fly_late(Assist::new(Help::None, 3.0), 0, a.taken_to(glam::DVec3::Z * 40.0, [0.0; 3], &air, 0.0), &air, &FlatGround, 31.0, |s| {
            Controls { elevator: glide.elevator - more.to_radians() / ELEVATOR_THROW, throttle: if s < 1.0 { 0.0 } else { MIX_AT }, ..glide }
        });
        for off in [-3.5, 0.0, 3.5] {
            let t = climb(off);
            let [pitch, fast] = [|t: &Telemetry| t.pitch, |t: &Telemetry| t.airspeed].map(|f| t.iter().map(f).fold(0.0, f32::max));
            println!("{off:+} deg: pitch {pitch:.0} deg at most, up to {fast:.1} m/s, from 40 m to {:.0}", t[t.len() - 1].height);
            assert!(t[t.len() - 1].height > 44.0 && pitch < 50.0 && fast < 7.1);
        }
        let t = climb(4.0); // With the trim exact, 4 deg of mix too much does the same
        assert!(t[t.len() - 1].height < 40.0, "it climbs with 5 deg, to {} m: the build steps are too careful", t[t.len() - 1].height);
    }

    /// What a pilot would hold against such gains, the less the better: in rough air the speed's swings, stalls, banks and wandering, and in calm air a turn that
    /// comes late, goes on after the key, stalls, or upsets the speed.
    fn faults(gains: Gains, airs: &[Atmosphere], ground: &dyn Ground) -> f64 {
        let with = |speed: f64| Assist { gains, ..Assist::new(Help::Held, speed) };
        let rough: f64 = airs.iter().map(|air| {
            let flights = alone(with(2.5), air, ground, 4);
            let [_, spread, stalls, away] = kept(&flights);
            let (n, banks) = flights.iter().flatten().fold((0.0, 0.0), |(n, b), t| (n + 1.0, b + (t.bank as f64).powi(2)));
            4.0 * spread + 0.5 * stalls + away / 30.0 + (banks / n).sqrt() / 6.0
        }).sum();
        let calm: f64 = [(2.5, 3.0, 1.0, 0.0), (2.5, 8.0, 1.0, 0.0), (3.3, 3.0, 0.5, 0.0), (2.4, 5.0, -1.0, 1.0)].iter().map(|&(speed, long, rudder, elevator)| {
            let t = fly_late(with(speed), 0, gliding(2.6, &AIR), &AIR, &FlatGround, long + 12.0, |s| Controls { elevator, ..key(2.0, 2.0 + long, rudder)(s) });
            let to = 2.0 + long;
            let short = |s: f64| (22.0 * rudder.abs() - at(&t, s).bank.abs() as f64).max(0.0);
            let last = turned(&t, to, to + 9.0).abs();
            short(3.0) / 15.0 + short(5.0) / 8.0 + turned(&t, to, to + 2.0).abs() / 60.0 + (last - 8.0).max(0.0) / 8.0 + at(&t, to + 2.0).bank.abs() as f64 / 6.0 + 2.0 * stalled(&t)
                + 5.0 * (at(&t, to + 9.0).airspeed - at(&t, 1.9).airspeed).abs() as f64 + (2.35 - t.iter().map(|t| t.airspeed as f64).fold(9.0, f64::min)).max(0.0) * 3.0
        }).sum();
        rough + calm
    }

    /// Looks for better gains than `HELD` for `SECONDS`, for another design: prints them, for a person to round and to put there if the other tests agree.
    #[test]
    #[ignore = "minutes of searching"]
    fn search() {
        type Of = fn(&mut Gains) -> &mut f64;
        const ALL: [Of; 16] = [
            |g| &mut g.speed, |g| &mut g.speed_kept, |g| &mut g.pitch, |g| &mut g.pitching, |g| &mut g.lift, |g| &mut g.thrust, |g| &mut g.turn, |g| &mut g.bank,
            |g| &mut g.yawing, |g| &mut g.bank_kept, |g| &mut g.heading, |g| &mut g.heading_most, |g| &mut g.lead, |g| &mut g.banked, |g| &mut g.rough, |g| &mut g.given_back,
        ];
        ready();
        let ground = Terrain::read(&mut |n| unzipped(n)).expect("the valley");
        let seconds = std::env::var("SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
        let end = std::time::Instant::now() + std::time::Duration::from_secs(seconds);
        let best = std::sync::Mutex::new((f64::INFINITY, HELD));
        std::thread::scope(|scope| for worker in 0..3u64 {
            let (ground, best) = (&ground, &best);
            scope.spawn(move || {
                let airs: Vec<_> = days().iter().map(|(_, w)| Atmosphere::new(&unzipped, ground, w, 1)).collect();
                let mut seed = 7919 * worker + 17;
                let mut random = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) as f64 / (1u64 << 31) as f64
                };
                let mut gains = HELD;
                while std::time::Instant::now() < end {
                    let faults = faults(gains, &airs, ground);
                    let mut best = best.lock().unwrap();
                    if faults < best.0 {
                        *best = (faults, gains);
                        println!("{faults:.3} {gains:?}");
                    }
                    gains = best.1;
                    for of in ALL {
                        if random() < 0.3 {
                            *of(&mut gains) *= (0.7 * (random() + random() - 1.0)).exp();
                        }
                    }
                    gains.pitch = gains.pitch.min(0.16); // For the margins' sake (`it_has_margins`)
                }
            });
        });
    }
}
