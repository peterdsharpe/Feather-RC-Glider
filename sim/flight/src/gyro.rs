//! The stabilizer on the receiver's board (Crossover-RX MXL-RX62E-G, whose stabilizer is called SR3X), as far as it is documented.
//!
//! A gyro on three axes, whose elevator and rudder work against the turning about theirs, before the board mixes them for the V-tail. Each axis has a sensitivity of
//! 0 to 125, and a switch on the transmitter chooses between none and two sets of them, for which a seller of airplanes with this board starts with 45 and 65. Its
//! settings have nothing for leveling, for keeping a heading, or for giving way to the stick, so there is none of it here. What a sensitivity comes to is documented
//! nowhere: here 100 is 0.61% of the stick's way for each deg/s, which is all that FlightStab gives (github.com/noobee/FlightStab, a small stabilizer whose code
//! is public).
//!
//! Sources: Crossover-RX, "MXL-RX62E V3.0" and "Configuration Tool Instructions" (buzzardmodels.com); MinimumRC, "Gyro Instruction".

use crate::Controls;

const PER_RATE: f64 = 0.0061 / 100.0;
/// The board sends its servos a signal so many times a second (it can be set to every 10 to 22 ms), and between two of them they keep the last.
pub const FRAMES: f64 = 60.0;
/// The higher of the two usual sensitivities.
pub const USUAL: f64 = 65.0;

/// What comes of the sticks, with a sensitivity each for the pitch and the yaw, at these rates [deg/s, nose up and nose right].
pub fn stabilized(sticks: &Controls, sensitivity: [f64; 2], rates: [f64; 2]) -> Controls {
    let add = |stick: f64, axis: usize| (stick - PER_RATE * sensitivity[axis] * rates[axis]).clamp(-1.0, 1.0);
    Controls { elevator: add(sticks.elevator, 0), rudder: add(sticks.rudder, 1), ..*sticks }
}
