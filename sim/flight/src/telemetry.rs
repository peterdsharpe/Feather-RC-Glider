//! What the flight tells the page each frame: one flat list of f32, its names beside it, so that the page reads it without copies.

macro_rules! telemetry {
    ($($(#[doc = $doc:literal])* $name:ident,)*) => {
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
        pub struct Telemetry { $($(#[doc = $doc])* pub $name: f32,)* }
        impl Telemetry {
            /// The names, in the order of the floats.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($name),)*];
        }
    };
}

telemetry! {
    /// Of the flight [s], and of the day [h, local solar].
    time, hour,
    /// Place, world axes [m]; height over the ground below, over the launch, and above the sea [m].
    x, y, z, height, above_launch, altitude,
    /// Over the ground, world axes [m/s].
    vx, vy, vz,
    /// Airspeed, indicated airspeed, ground speed [m/s].
    airspeed, indicated_airspeed, ground_speed,
    /// Angles of attack and sideslip, bank, pitch, heading, track [deg].
    alpha, beta, bank, pitch, heading, track,
    /// Body rates [deg/s], and accelerations over g (forward, right, and the load factor: 1 in level flight).
    roll_rate, pitch_rate, yaw_rate, load_forward, load_right, load_factor,
    /// Climb rate over the ground; what the air climbs at the airplane; the airplane's own sink through the air, up positive [m/s].
    climb_rate, air_climb, air_relative_climb,
    /// Specific energy over the launch point [m], its rate [m/s] (total-energy variometer), and the rate that drag alone takes [m/s]. The
    /// motor's power into the air over the weight [m/s].
    energy_height, energy_rate, drag_loss_rate, thrust_gain_rate,
    /// What the air gives by its gusts: the part of the energy rate that is neither drag nor thrust [m/s].
    air_gain_rate,
    /// Lift, drag and side force over q S; and the drag by cause: the wing's profile and induced drag, the tail's, the body's and the rest's.
    cl, cd, cy, cd_wing_profile, cd_induced, cd_tail, cd_body,
    lift_to_drag, lift, drag, thrust, weight,
    /// The section Reynolds number of the mean chord, and the lift over the most it could have at this speed.
    reynolds, stall_margin,
    /// Which part of the wing is stalled [0 to 1], left and right.
    stalled_left, stalled_right,
    /// The controls as they are at the surfaces: ruddervators left and right [deg, trailing edge down], throttle [0 to 1].
    ruddervator_left, ruddervator_right, throttle,
    /// The motor: shaft speed [rev/min], battery voltage, current [A], charge used [mAh], charge left [0 to 1], electric power [W].
    rpm, voltage, current, charge_used, charge_left, power,
    /// The wing: root bending moment over its limit, tip deflection [m, up] left and right, tip twist [deg] left and right.
    bending_share, tip_left, tip_right, twist_left, twist_right,
    /// Wind at the airplane, world axes [m/s]; density [kg/m^3]; turbulence, as the rms of the gusts [m/s].
    wind_x, wind_y, wind_z, density, gust_rms,
    /// Which of its two airs the wing meets: 0 ordinary, 1 very smooth, where the flow stays laminar for longer.
    smooth,
    /// 0 in the pilot's hand, 1 flying, 2 on the ground, 3 broken.
    phase,
    /// Distance from the pilot [m].
    distance,
}
