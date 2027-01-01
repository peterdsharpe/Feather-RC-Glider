//! The air's pressure and friction at each place of the surface, for who looks at it: the flight itself needs only their sums.
//!
//! Of the wing and the tail, from tables of the same sections that the flight has its lift and drag from (`sim/tables/flow.py`), at each strip's own angle of attack, speed and aft section
//! or ruddervator. Of the pod and the boom an estimate, in the terms of their loads in `forces.rs`: a slender body of revolution in a flow along it (sources on its axis) and across it (each
//! section a cylinder, without pressure regained behind it), and a laminar plate's friction, scaled to the drag that the body has.

use glam::DVec3;
use serde::Deserialize;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use super::forces;
use super::shape::{Shape, PANEL, STRIPS, WING};
use super::tables::{interpolate, place};
use super::{Airplane, LOOKS, SHAPE};

/// Places along each side of a section, from its leading edge, in the middles of even steps.
pub const STATIONS: usize = 32;
/// Places round the body: from its top by its right side to its top again.
pub const ROUND: usize = 17;
const ALONG: usize = 2 * STATIONS;

/// What is asked for, as the tables have it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wall {
    Pressure,
    Shear,
}

#[derive(Deserialize)]
struct Header {
    alpha: Vec<f64>,
    n_crit: Vec<f64>,
    stations: usize,
    scale: [f64; 2],
    wing_eta: Vec<f64>,
    flex: Vec<f64>,
    wing_reynolds: Vec<f64>,
    deflection: Vec<f64>,
    tail_reynolds: Vec<f64>,
}

/// Over n_crit's index, the place on the half span, the aft section's turn, the angle of attack and the logarithm of the Reynolds number: `ALONG` values each of the pressure, then of the shear.
struct Table {
    axes: [Vec<f64>; 5],
    values: [Vec<f32>; 2],
}

impl Table {
    fn add(&self, what: Wall, at: [f64; 5], times: f64, out: &mut [f32]) {
        let cells = [0, 1, 2, 3, 4].map(|k| if self.axes[k].len() > 1 { place(&self.axes[k], at[k]) } else { (0, 0.0) });
        for corner in 0..32 {
            let (mut index, mut weight) = (0, times);
            for (k, (cell, share)) in cells.iter().enumerate() {
                let up = corner >> k & 1;
                index = index * self.axes[k].len() + cell + up;
                weight *= if up == 1 { *share } else { 1.0 - share };
            }
            if weight != 0.0 {
                for (out, v) in out.iter_mut().zip(&self.values[what as usize][index * ALONG..][..ALONG]) {
                    *out += weight as f32 * v;
                }
            }
        }
    }
}

/// The body at each of the `ALONG` columns, closer together toward the nose.
struct Hull {
    /// Its radius's slope, as far as the flow is still on it behind its widest place (`Shape::new`); its surface's speed in a flow along it over that flow's; and its friction's share of
    /// the body's whole, for each m^2.
    columns: Vec<[f64; 3]>,
}

impl Hull {
    fn new(shape: &Shape) -> Self {
        let b = &shape.tables.header.body;
        let (first, length) = Self::reach(shape);
        let area = |x: f64| interpolate(&b.x, &b.area, x);
        let radius = |x: f64| (area(x) / PI).sqrt();
        let fine = |k: f64| first + length * (k / 400.0).powi(2);
        let mut columns: Vec<[f64; 3]> = (0..ALONG).map(|k| {
            let x = first + length * ((k as f64 + 0.5) / ALONG as f64).powi(2);
            let slope = (radius(x + 2e-3) - radius(x - 2e-3)) / 4e-3;
            let from = |at: f64, grown: f64| grown / (4.0 * PI) * (x - at) / ((x - at).powi(2) + radius(x).powi(2)).powf(1.5);
            let sources = from(first, b.area[0]) + (0..400).map(|k| from(fine(k as f64 + 0.5), area(fine(k as f64 + 1.0)) - area(fine(k as f64)))).sum::<f64>();
            let on = shape.stretches.iter().find(|s| (shape.body(DVec3::new(x, 0.0, 0.0)).x - s.at.x).abs() <= s.length / 2.0).filter(|s| s.area != s.front).map_or(1.0, |s| (s.rear - s.front) / (s.area - s.front) / 2.0);
            [slope * on, (1.0 + sources) / (1.0 + slope * slope).sqrt(), (x - first + 1e-3).powf(-0.5)]
        }).collect();
        let whole: f64 = (0..ALONG).map(|k| {
            let [a, b] = [k, k + 1].map(|k| first + length * (k as f64 / ALONG as f64).powi(2));
            columns[k][2] * TAU * radius((a + b) / 2.0) * (b - a)
        }).sum();
        columns.iter_mut().for_each(|c| c[2] /= whole);
        Self { columns }
    }

    /// Where the body begins, geometry axes, and how long it is [m].
    fn reach(shape: &Shape) -> (f64, f64) {
        let x = &shape.tables.header.body.x;
        (x[0], x[x.len() - 1] - x[0])
    }
}

struct Flow {
    wing: Table,
    tail: Table,
    hull: Hull,
}

static FLOW: OnceLock<Flow> = OnceLock::new();

/// Reads the surface's tables (`flow-tables.bin`), after the airplane's own.
pub fn load(bytes: &[u8]) -> Result<(), String> {
    let short = || "the surface's tables are cut short".to_string();
    let length = u32::from_le_bytes(bytes.get(..4).and_then(|b| b.try_into().ok()).ok_or_else(short)?) as usize;
    let h: Header = serde_json::from_slice(bytes.get(4..4 + length).ok_or_else(short)?).map_err(|e| format!("the surface's tables: {e}"))?;
    if h.stations != STATIONS {
        return Err(format!("the surface's tables have {} stations, not {STATIONS}", h.stations));
    }
    let mut rest = &bytes[4 + length..];
    let mut table = |axes: [Vec<f64>; 5]| -> Result<Table, String> {
        let n = axes.iter().map(Vec::len).product::<usize>() * ALONG;
        let mut take = |scale: f64| -> Result<Vec<f32>, String> {
            let (mine, others) = rest.split_at_checked(n).ok_or_else(short)?;
            rest = others;
            Ok(mine.iter().map(|&b| { let share = b as i8 as f32 / 127.0; share * share.abs() * scale as f32 }).collect())
        };
        Ok(Table { values: [take(h.scale[0])?, take(h.scale[1])?], axes })
    };
    let logs = |v: &[f64]| v.iter().map(|r| r.ln()).collect::<Vec<_>>();
    let wing = table([(0..h.n_crit.len()).map(|k| k as f64).collect(), h.wing_eta.clone(), h.flex.clone(), h.alpha.clone(), logs(&h.wing_reynolds)])?;
    let tail = table([vec![0.0], vec![0.0], h.deflection.clone(), h.alpha.clone(), logs(&h.tail_reynolds)])?;
    let hull = Hull::new(SHAPE.get().ok_or("the airplane's own tables come first")?);
    let _ = FLOW.set(Flow { wing, tail, hull });
    Ok(())
}

impl Airplane {
    /// The pressure over the air's own, or the friction along the surface, backward positive [Pa]: a row of each strip, its upper side from the leading edge back and then its lower one, and `ROUND` rows of
    /// the body, whose columns go back as the square of their number. None without its tables.
    pub fn wall(&self, what: Wall) -> Option<Vec<f32>> {
        let flow = FLOW.get()?;
        let (s, m, l) = (&self.shape, &self.motion, &self.loads);
        let mut out = vec![0f32; (STRIPS + ROUND) * ALONG];
        for (i, (strip, row)) in s.strips.iter().zip(out.as_chunks_mut::<ALONG>().0).enumerate() {
            let q = l.pressure[i];
            let reynolds = (2.0 * q * self.density).sqrt() * strip.chord / self.viscosity;
            let (table, smooth, eta, turn) = if i < WING {
                (&flow.wing, self.smooth(), strip.eta, m.lags[forces::AFT][i])
            } else {
                (&flow.tail, 0.0, 0.0, strip.moving * self.ruddervators[(i >= WING + PANEL) as usize])
            };
            table.add(what, [smooth, eta, turn, l.alpha[i], reynolds.max(1.0).ln()], q, row);
        }
        // The flow along the body, and across it: to the right and up
        let b = &s.tables.header.body;
        let own = m.attitude.inverse() * (m.velocity - self.looks[1][LOOKS - 1]);
        let (along, half) = (own.x + 0.8 * self.motor.stream, 0.5 * self.density);
        let friction = interpolate(&b.friction_reynolds, &b.friction_area, self.density * own.length().max(0.2) / self.viscosity);
        let (first, length) = Hull::reach(s);
        for (k, [slope, faster, rubs]) in flow.hull.columns.iter().enumerate() {
            let x = first + length * ((k as f64 + 0.5) / ALONG as f64).powi(2);
            let here = own + m.rates.cross(s.body(DVec3::new(x, 0.0, b.z[0])));
            let (right, up) = (-here.y, here.z);
            let across = right * right + up * up;
            for round in 0..ROUND {
                let (sin, cos) = (TAU * round as f64 / (ROUND - 1) as f64).sin_cos();
                let (with, by) = (right * sin + up * cos, right * cos - up * sin);
                out[(STRIPS + round) * ALONG + k] = half as f32 * match what {
                    Wall::Pressure => {
                        let ring = if with > 0.0 { -across } else { (across - 4.0 * by * by).max(-across) };
                        along * along - (along * faster + 2.0 * slope * with).powi(2) + ring
                    }
                    Wall::Shear => along * along * friction * rubs,
                } as f32;
            }
        }
        Some(out)
    }
}
