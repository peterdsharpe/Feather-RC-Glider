//! The design as `sim/tables/aero.py` writes it: a header of numbers, and the sections' coefficients by angle of attack over the full circle.

use serde::Deserialize;

/// Steps of the index over the full circle, so that an angle finds its place on the uneven axis at once.
const TURN: usize = 1440;

#[derive(Deserialize)]
pub struct Header {
    pub axes: Axes,
    pub reference: Reference,
    pub mass: Mass,
    pub wing: Wing,
    pub tail: Tail,
    pub servo: Servo,
    pub body: Body,
    pub power: Power,
    pub contacts: Vec<Contact>,
    pub mount: Mount,
    pub performance: Performance,
    tables: Vec<Shape>,
}

#[derive(Deserialize)]
struct Shape {
    name: String,
    shape: Vec<usize>,
    scale: f64,
}

/// Angles [rad].
#[derive(Deserialize)]
pub struct Axes {
    pub alpha: Vec<f64>,
    pub wing_reynolds: Vec<f64>,
    pub wing_eta: Vec<f64>,
    pub flex: Vec<f64>,
    pub n_crit: Vec<f64>,
    pub tail_reynolds: Vec<f64>,
    pub deflection: Vec<f64>,
}

#[derive(Deserialize)]
pub struct Reference {
    pub area: f64,
    pub chord: f64,
    pub span: f64,
}

/// Geometry axes; the inertia about the center of gravity, its products as in the tensor of `asb.MassProperties` (Ixy is the integral of -xy).
#[derive(Deserialize)]
pub struct Mass {
    pub mass: f64,
    pub cg: [f64; 3],
    pub inertia: [[f64; 3]; 3],
    /// Of each part [kg].
    pub parts: std::collections::HashMap<String, f64>,
}

/// The right half, by its stations `eta` from the root to the tip.
#[derive(Deserialize)]
pub struct Wing {
    pub half_span: f64,
    pub dihedral: f64,
    pub sweep: f64,
    pub x_spar: f64,
    pub eta: Vec<f64>,
    /// As the air sees it, and as built [m].
    pub chord: Vec<f64>,
    pub chord_built: Vec<f64>,
    pub x_le: Vec<f64>,
    pub twist: Vec<f64>,
    /// Per length [kg/m], its place over the chord, and its moment of inertia about its own center [kg m].
    pub mass: Vec<f64>,
    pub x_mass: Vec<f64>,
    pub inertia: Vec<f64>,
    /// The half wing's own shapes, 1 at the tip, by mode; their slopes along the spar [1/m]; and their stiffnesses [N/m], [N m/rad].
    pub bend: Vec<Vec<f64>>,
    pub bend_slope: Vec<Vec<f64>>,
    pub bend_stiffness: Vec<f64>,
    pub torsion: Vec<Vec<f64>>,
    pub torsion_stiffness: Vec<f64>,
    /// The aft section: turned by its film [rad, trailing edge up], and by the air [rad per N m/m].
    pub aft_turn: Vec<f64>,
    pub aft_compliance: Vec<f64>,
    /// The ribs' drag coefficient at 1 m/s, which goes as V^-1/2, and the open bottom's step's, which does not (older tables have it in the ribs').
    pub rib_drag: Vec<f64>,
    #[serde(default)]
    pub step_drag: Vec<f64>,
    /// The bending moment that breaks each station [N m], and the most that the design is flown to.
    pub moment_capacity: Vec<f64>,
    pub moment_limit: Vec<f64>,
}

#[derive(Deserialize)]
pub struct Tail {
    pub x_hinge: f64,
    pub z_hinge: f64,
    pub span: f64,
    pub dihedral: f64,
    pub incidence: f64,
    pub hinge_fraction: f64,
    pub moving_root: f64,
    /// Stations along a panel from the boom's axis [m], and the chords there.
    pub s: Vec<f64>,
    pub chord: Vec<f64>,
    pub areal_density: f64,
    pub mount_mass: f64,
    /// Of a panel at its root [N m].
    pub root_moment_capacity: f64,
    /// The boom, clamped at `x_clamp`: its stiffness at the tail [N/m], its shape under a load there, its slope at the tail [1/m], its twist's [N m/rad].
    pub x_clamp: f64,
    pub boom_stiffness: f64,
    pub boom_bend: Vec<f64>,
    pub boom_slope: f64,
    pub boom_torsion_stiffness: f64,
    pub boom_moment_capacity: f64,
}

#[derive(Deserialize)]
pub struct Servo {
    /// Either way [rad], and the rod's lever about the hinge [m].
    pub travel: f64,
    pub lever: f64,
    /// Of the ruddervator, free in its linkage [rad], and what it yields to the force in its rod [rad/N].
    pub play: f64,
    pub compliance: f64,
    /// Of the bent rod in its guides [N].
    pub friction: f64,
    /// -dCh/d(deflection) on the ruddervator's own chord squared [1/rad].
    pub hinge_moment: f64,
    pub steps: f64,
    pub speed: f64,
    pub force: f64,
}

/// The pod and the boom, station by station, and the small things in the air.
#[derive(Deserialize)]
pub struct Body {
    pub friction_reynolds: Vec<f64>,
    pub friction_area: Vec<f64>,
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    pub width: Vec<f64>,
    pub height: Vec<f64>,
    pub area: Vec<f64>,
    pub volume: f64,
    pub length: f64,
    /// Of the drag of an endless cylinder across the flow, how much a body of this length has (Jorgensen).
    pub crossflow: f64,
    pub items: Vec<Item>,
}

#[derive(Deserialize)]
pub struct Item {
    pub at: [f64; 3],
    pub area: f64,
    /// Whether it is the folded propeller's, which is gone while the blades turn.
    pub folds: bool,
}

#[derive(Deserialize)]
pub struct Power {
    pub axis_z: f64,
    pub x: f64,
    /// The shaft's tilt about the propeller's place, nose down and nose right [rad].
    #[serde(default)]
    pub down: f64,
    #[serde(default)]
    pub right: f64,
    /// [rad/s/V], [ohm], [A]
    pub kv: f64,
    pub resistance: f64,
    pub no_load_current: f64,
    pub avionics_current: f64,
    /// [C], [ohm], and the cell's mean voltage over a discharge.
    pub capacity: f64,
    pub battery_resistance: f64,
    pub voltage: f64,
    pub diameter: f64,
    #[serde(rename = "J")]
    pub j: Vec<f64>,
    #[serde(rename = "CT")]
    pub ct: Vec<f64>,
    #[serde(rename = "CP")]
    pub cp: Vec<f64>,
    pub data_rpm: f64,
    pub reynolds_exponent: f64,
    /// Whether its blades fold.
    pub folding: bool,
    pub blades_mass: f64,
    pub hub_mass: f64,
    pub motor_mass: f64,
    pub spinner_radius: f64,
}

#[derive(Deserialize)]
pub struct Contact {
    pub at: [f64; 3],
    pub kind: String,
}

/// What tears the wing off: its own push forward [N], and a turn about the vertical [N m].
#[derive(Deserialize)]
pub struct Mount {
    pub forward: f64,
    pub yaw: f64,
}

#[derive(Deserialize)]
pub struct Performance {
    pub speed: f64,
    #[cfg(test)]
    pub sink_rate: f64,
    #[cfg(test)]
    pub elevator: f64,
    #[cfg(test)]
    pub alpha: f64,
}

/// What a table holds at each place: lift, the root of the drag, the moment about the quarter chord, the aft section's moment about the spar; and
/// Kirchhoff's picture of the lift, for the time that a separation takes: the lift without it, and how far along the chord the flow stays on [0 to 1].
pub const CHANNELS: usize = 6;
pub type Coefficients = [f64; CHANNELS];

/// A family of sections: over a first axis (the aft section's flex, or the ruddervator's deflection), the angle of attack and the Reynolds number.
pub struct Sections {
    first: Vec<f64>,
    alpha: Vec<f64>,
    log_reynolds: Vec<f64>,
    index: Vec<u16>,
    values: Vec<[f32; CHANNELS]>,
}

/// The place of `x` on an axis, held to its ends: the cell, and how far through it.
pub fn place(axis: &[f64], x: f64) -> (usize, f64) {
    let i = axis.partition_point(|&a| a <= x).clamp(1, axis.len() - 1) - 1;
    (i, ((x - axis[i]) / (axis[i + 1] - axis[i])).clamp(0.0, 1.0))
}

pub fn interpolate(axis: &[f64], values: &[f64], x: f64) -> f64 {
    let (i, f) = place(axis, x);
    values[i] + f * (values[i + 1] - values[i])
}

impl Sections {
    /// `values`: of each first, angle and Reynolds number, four coefficients.
    fn new(first: &[f64], alpha: &[f64], reynolds: &[f64], values: impl Fn(usize, usize, usize) -> [f64; 4]) -> Self {
        let (n, r) = (alpha.len(), reynolds.len());
        let mut out = vec![[0f32; CHANNELS]; first.len() * n * r];
        for f in 0..first.len() {
            for k in 0..r {
                let of = |a: usize| values(f, a, k);
                let attached = Attached::new(alpha, |a| of(a)[0]);
                for a in 0..n {
                    let v = of(a);
                    let (lift, kept) = attached.at(alpha[a], v[0]);
                    out[(f * n + a) * r + k] = [v[0], v[1], v[2], v[3], lift, kept].map(|x| x as f32);
                }
            }
        }
        let index = (0..=TURN).map(|i| (place(alpha, (i as f64 / TURN as f64 * 2.0 - 1.0) * std::f64::consts::PI)).0 as u16).collect();
        Self { first: first.to_vec(), alpha: alpha.to_vec(), log_reynolds: reynolds.iter().map(|r| r.ln()).collect(), index, values: out }
    }

    /// The coefficients at an angle of attack from -pi to pi.
    pub fn at(&self, first: f64, alpha: f64, reynolds: f64) -> Coefficients {
        use std::f64::consts::PI;
        let mut a = self.index[(((alpha + PI) / (2.0 * PI) * TURN as f64) as usize).min(TURN)] as usize;
        while a + 2 < self.alpha.len() && self.alpha[a + 1] < alpha {
            a += 1;
        }
        let fa = ((alpha - self.alpha[a]) / (self.alpha[a + 1] - self.alpha[a])).clamp(0.0, 1.0);
        let (f, ff) = if self.first.len() == 1 { (0, 0.0) } else { place(&self.first, first) };
        let (k, fk) = place(&self.log_reynolds, reynolds.max(1.0).ln());
        let (n, r) = (self.alpha.len(), self.log_reynolds.len());
        let mut out = [0.0; CHANNELS];
        for (df, wf) in [(0, 1.0 - ff), (1, ff)] {
            if wf == 0.0 {
                continue;
            }
            let start = ((f + df) * n + a) * r + k;
            let cell = [(start, (1.0 - fa) * (1.0 - fk)), (start + 1, (1.0 - fa) * fk), (start + r, fa * (1.0 - fk)), (start + r + 1, fa * fk)];
            for (i, w) in cell {
                let v = &self.values[i];
                for c in 0..CHANNELS {
                    out[c] += wf * w * v[c] as f64;
                }
            }
        }
        out
    }
}

/// The lift that a section would have if the flow stayed on it: a sine through its angle of no lift, as steep as the steepest line from there to any lift
/// that it has within 12 degrees, so that the flow stays on over at most the whole chord (Hansen, Gaunaa and Madsen, Risoe-R-1354, 2004, sec. 2.1).
struct Attached {
    zero: f64,
    slope: f64,
}

impl Attached {
    fn new(alpha: &[f64], lift: impl Fn(usize) -> f64) -> Self {
        let near: Vec<usize> = (0..alpha.len()).filter(|&i| alpha[i].abs() < 0.21).collect();
        let mut zero = 0.0;
        for w in near.windows(2) {
            let (a, b) = (lift(w[0]), lift(w[1]));
            if a <= 0.0 && b > 0.0 {
                zero = alpha[w[0]] - a * (alpha[w[1]] - alpha[w[0]]) / (b - a);
            }
        }
        let slope = near.iter().filter(|&&i| (alpha[i] - zero).abs() > 0.05).map(|&i| lift(i) / (alpha[i] - zero).sin()).fold(4.0, f64::max);
        Self { zero, slope }
    }

    /// Without separation, and Kirchhoff's share of the chord ahead of it: lift = attached ((1 + sqrt f) / 2)^2.
    fn at(&self, alpha: f64, lift: f64) -> (f64, f64) {
        let attached = self.slope * (alpha - self.zero).sin();
        // Within a few degrees of no lift, the ratio of two small numbers says nothing: the flow is on
        let sure = (((alpha - self.zero).abs() - 0.02) / 0.04).clamp(0.0, 1.0);
        let root = (2.0 * (lift / attached.abs().max(1e-9) * attached.signum()).max(0.0).sqrt() - 1.0).clamp(0.0, 1.0);
        (attached, 1.0 - sure * (1.0 - root * root))
    }
}

pub struct Tables {
    pub header: Header,
    /// By n_crit, then by `wing_eta`.
    pub wing: Vec<Vec<Sections>>,
    pub tail: Sections,
}

impl Tables {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let short = || "the airplane's tables are cut short".to_string();
        let length = u32::from_le_bytes(bytes.get(..4).and_then(|b| b.try_into().ok()).ok_or_else(short)?) as usize;
        let header: Header = serde_json::from_slice(bytes.get(4..4 + length).ok_or_else(short)?).map_err(|e| format!("the airplane's tables: {e}"))?;
        let mut rest = bytes.get(4 + length..).ok_or_else(short)?;
        let mut found = std::collections::HashMap::new();
        for table in &header.tables {
            let n = table.shape.iter().product::<usize>() * 2;
            let values: Vec<f64> = rest.get(..n).ok_or_else(short)?.as_chunks().0.iter().map(|b| i16::from_le_bytes(*b) as f64 * table.scale).collect();
            found.insert(table.name.clone(), values);
            rest = &rest[n..];
        }
        let mut take = |name: &str| found.remove(name).ok_or_else(|| format!("the airplane's tables have no {name}"));
        let axes = &header.axes;
        let (n, r, e, f) = (axes.alpha.len(), axes.wing_reynolds.len(), axes.wing_eta.len(), axes.flex.len());
        let wing = [take("wing_cl")?, take("wing_cd")?, take("wing_cm")?, take("wing_aft")?];
        let wing = (0..axes.n_crit.len())
            .map(|i| {
                (0..e)
                    .map(|j| Sections::new(&axes.flex, &axes.alpha, &axes.wing_reynolds, |k, a, m| std::array::from_fn(|c| wing[c][((((i * e + j) * f + k) * n) + a) * r + m])))
                    .collect()
            })
            .collect();
        let tail = [take("tail_cl")?, take("tail_cd")?, take("tail_cm")?];
        let r = axes.tail_reynolds.len();
        let tail = Sections::new(&axes.deflection, &axes.alpha, &axes.tail_reynolds, |k, a, m| std::array::from_fn(|c| tail.get(c).map_or(0.0, |t| t[(k * n + a) * r + m])));
        Ok(Self { header, wing, tail })
    }

    /// The wing's section at a fraction of the half-span and a value of n_crit, of its own.
    pub fn section(&self, eta: f64, n_crit: usize) -> Sections {
        let axes = &self.header.axes;
        let (j, f) = place(&axes.wing_eta, eta);
        let (a, b) = (&self.wing[n_crit][j], &self.wing[n_crit][j + 1]);
        let values = a.values.iter().zip(&b.values).map(|(a, b)| std::array::from_fn(|c| a[c] + f as f32 * (b[c] - a[c]))).collect();
        Sections { first: a.first.clone(), alpha: a.alpha.clone(), log_reynolds: a.log_reynolds.clone(), index: a.index.clone(), values }
    }
}
