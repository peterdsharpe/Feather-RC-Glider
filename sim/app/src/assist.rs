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
    /// What the holding has found the airplane to need: elevator and rudder [stick].
    learned: [f64; 2],
}

/// The most bank that the held stick asks for [deg], and how far it moves the speed either way [m/s].
const BANK: f64 = 40.0;
const FASTER: f64 = 1.1;

impl Assist {
    pub fn new(help: Help, speed: f64) -> Self {
        Self { help, speed, learned: [0.0; 2] }
    }

    /// The airplane's sticks from the pilot's, `dt` after the last ones.
    pub fn fly(&mut self, pilot: &Controls, t: &Telemetry, dt: f64) -> Controls {
        let (bank, roll, yaw, pitch_rate) = (t.bank as f64, t.roll_rate as f64, t.yaw_rate as f64, t.pitch_rate as f64);
        let turning = yaw - 0.0; // [deg/s]
        match self.help {
            Help::None => *pilot,
            Help::Damped => Controls {
                elevator: (pilot.elevator - 0.004 * pitch_rate).clamp(-1.0, 1.0),
                rudder: (pilot.rudder - 0.004 * roll - 0.004 * bank * (1.0 - pilot.rudder.abs())).clamp(-1.0, 1.0),
                ..*pilot
            },
            Help::Held => {
                // Back is slower, as the sticks have it; less to the slow side, where the stall is
                let ask = pilot.elevator;
                let speed = self.speed - ask * if ask > 0.0 { 0.12 * self.speed } else { FASTER } + 0.35 * pilot.throttle;
                let off = (t.airspeed as f64 - speed).clamp(-1.0, 1.0);
                let want = pilot.rudder * BANK;
                let lean = want - bank;
                let flying = t.phase == 1.0;
                if flying {
                    self.learned[0] = (self.learned[0] + 0.25 * off * dt).clamp(-0.6, 0.6);
                    self.learned[1] = (self.learned[1] + 0.006 * lean.clamp(-20.0, 20.0) * dt).clamp(-0.5, 0.5);
                }
                Controls {
                    elevator: (self.learned[0] + 0.45 * off - 0.012 * pitch_rate).clamp(-1.0, 1.0),
                    rudder: (self.learned[1] + 0.022 * lean - 0.006 * roll + 0.0 * turning).clamp(-1.0, 1.0),
                    throttle: pilot.throttle,
                }
            }
        }
    }
}
