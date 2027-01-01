//! The airplane as the flight sees it, from its tables: strips of wing and tail, lumps of mass, stations of the body, and the ways in which it can move.
//!
//! It moves in 17 ways: 6 as a rigid body, 8 of the wing (each half in its two lowest bends and twists), 3 of the boom (up, sideways and twist at its tail).
//! Everything here is in body axes from the center of gravity, but where it says geometry axes.

use glam::{dvec3, DMat3, DVec3};
use std::f64::consts::PI;

use super::matrix::{inverse, Matrix};
use super::tables::{interpolate, Sections, Tables};
use super::vortex::{Line, Strip as Bound, LENGTHS};
use crate::body_to_geometry;

/// Strips of each half of the wing, and of each panel of the tail.
pub const HALF: usize = 14;
pub const PANEL: usize = 6;
pub const WING: usize = 2 * HALF;
pub const STRIPS: usize = WING + 2 * PANEL;
/// The most stretches that the pod and the boom can have.
pub const STRETCHES: usize = 16;
/// Ways to flex, and to move in all: the center of gravity's velocity, the rates, and those.
pub const FLEX: usize = 11;
pub const WAYS: usize = 6 + FLEX;
pub const BOOM: usize = 8; // The first of the boom's three

/// The seconds of a step.
pub const STEP: f64 = 1.0 / 960.0;
/// Of critical, of the structure alone: balsa and carbon under film (judged; 0.01 to 0.05 is usual of light glued frames).
const DAMPING: f64 = 0.03;

/// How one point moves with a way of flexing: `shift` per unit of it, and `turn` [rad].
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub way: usize,
    pub shift: DVec3,
    pub turn: DVec3,
}

/// A piece that moves as a rigid one: where it is at rest, and its modes.
#[derive(Clone, Debug, Default)]
pub struct Piece {
    pub at: DVec3,
    pub modes: Vec<Mode>,
}

impl Piece {
    /// What a point `arm` from it does with each mode.
    fn shifts(&self, arm: DVec3) -> impl Iterator<Item = (usize, DVec3)> + '_ {
        self.modes.iter().map(move |m| (m.way, m.shift + m.turn.cross(arm)))
    }
}

pub struct Strip {
    /// At the wing's spar, or the tail's hinge.
    pub piece: Piece,
    /// Its chord line's direction, forward; its normal, up in the wing and into the V in the tail; its axis, about which nose up is positive.
    pub forward: DVec3,
    pub up: DVec3,
    pub axis: DVec3,
    pub chord: f64,
    pub width: f64,
    /// Of the outermost too, which reaches past its lattice's edge to the tip.
    pub skin: f64,
    /// From its piece forward along the chord [m]: to the leading edge, a quarter, half and three quarters down it.
    pub edge: f64,
    pub quarter: f64,
    pub middle: f64,
    pub control: f64,
    /// The air that moves with it [kg per kg/m^3], and its moment of inertia about the middle of the chord [kg m^2 per kg/m^3].
    pub air: f64,
    pub air_inertia: f64,
    /// Which of the sections is its own.
    pub section: usize,
    /// The aft section's turn by its film, and by the air [rad per N m/m], or, of the tail, whether it is a ruddervator (1) or not (0).
    pub aft_turn: f64,
    pub aft_compliance: f64,
    pub moving: f64,
    pub rib_drag: f64,
    pub step_drag: f64,
    /// Where it is on its own half: 0 at the root, 1 at the tip.
    pub eta: f64,
    pub mass: f64,
    /// Of its mass, forward from its piece.
    pub mass_arm: f64,
}

pub struct Lump {
    pub piece: Piece,
    pub mass: f64,
}

/// A stretch of the pod or the boom.
pub struct Stretch {
    pub at: DVec3,
    pub length: f64,
    /// Its cross-section's area at its front and rear [m^2], times how much of its flow is still on it.
    pub front: f64,
    pub rear: f64,
    pub diameter: f64,
    pub area: f64,
    /// Of all the skin, its share.
    pub wet: f64,
}

/// A small thing in the air, by its drag area.
pub struct Thing {
    pub at: DVec3,
    pub area: f64,
    pub folds: bool,
    /// The stretch that it sits on.
    pub stretch: usize,
}

pub struct Shape {
    pub tables: Tables,
    pub strips: Vec<Strip>,
    /// By section of the wing, then n_crit.
    pub sections: Vec<Vec<Sections>>,
    pub wing: Line,
    pub tail: Line,
    /// What the tail's vortices do at the wing's strips, along their normals, per circulation.
    pub tail_on_wing: Vec<f64>,
    /// The wing's bound vortices' ends, left to right: `WING` + 1, with the strip whose piece they move with.
    pub nodes: Vec<(Option<usize>, DVec3)>,
    pub stretches: Vec<Stretch>,
    pub munk: f64,
    pub cross: f64,
    pub things: Vec<Thing>,
    pub lumps: Vec<Lump>,
    pub mass: f64,
    pub cg: DVec3,
    pub inertia: DMat3,
    pub masses: Matrix<WAYS>,
    pub air: Matrix<WAYS>,
    pub stiffness: [f64; FLEX],
    pub damping: [f64; FLEX],
    /// The moment about the hinge per angle of attack, on the ruddervator's own chord squared, as `Servo::hinge_moment` is per deflection.
    pub hinge_by_alpha: f64,
    /// The tail's end of the boom.
    pub tail_piece: Piece,
    pub area: f64,
    pub chord: f64,
    pub span: f64,
}

/// The air that a flat plate of finite span takes along, over a strip's of an endless one: Lamb's elliptic plate, 1 / E, of the same aspect ratio.
fn plate(aspect_ratio: f64) -> f64 {
    let slender = 4.0 / (PI * aspect_ratio); // The ellipse's axes, short over long
    let n = 400;
    let e = (0..n).map(|i| (1.0 - (1.0 - slender * slender) * ((i as f64 + 0.5) / n as f64 * PI / 2.0).sin().powi(2)).sqrt()).sum::<f64>() * PI / 2.0 / n as f64;
    1.0 / e
}

/// Adds a mass that moves as `row` (its velocity's three components per way) to a matrix.
fn add(matrix: &mut Matrix<WAYS>, row: &[f64; WAYS], mass: f64) {
    for i in 0..WAYS {
        if row[i] != 0.0 {
            for j in 0..WAYS {
                matrix[i][j] += mass * row[i] * row[j];
            }
        }
    }
}

/// The velocity along `along` of the point `arm` from a piece, by each way of moving.
pub fn row(piece: &Piece, arm: DVec3, along: DVec3) -> [f64; WAYS] {
    let mut out = [0.0; WAYS];
    let turned = (piece.at + arm).cross(along);
    (out[0], out[1], out[2]) = along.into();
    (out[3], out[4], out[5]) = turned.into();
    for (way, shift) in piece.shifts(arm) {
        out[6 + way] = shift.dot(along);
    }
    out
}

impl Shape {
    pub fn new(tables: Tables) -> Self {
        let h = &tables.header;
        let (w, t) = (&h.wing, &h.tail);
        let cg = DVec3::from(h.mass.cg);
        let body = |g: DVec3| body_to_geometry(g - cg); // The turn is its own inverse
        let turned = |g: DVec3| body_to_geometry(g);

        // The boom's three ways, at its tail
        let end = body(dvec3(t.x_hinge, 0.0, t.z_hinge));
        let boom = |at: DVec3, share: f64, slope: f64, twist: f64| {
            let arm = at - end;
            let turns = [-DVec3::Y * slope, -DVec3::Z * slope, DVec3::X * twist];
            let shifts = [-DVec3::Z * share, DVec3::Y * share, DVec3::ZERO];
            (0..3).map(|k| Mode { way: BOOM + k, shift: shifts[k] + turns[k].cross(arm), turn: turns[k] }).collect::<Vec<_>>()
        };

        let mut strips = Vec::with_capacity(STRIPS);
        let mut bound = Vec::with_capacity(STRIPS);
        let mut nodes = vec![];
        // The wing, from the left tip to the right one. Strips of one width, a quarter of one short of the tips, which gives the lattice's induced drag
        // nearly without error (Hough, 1973)
        let width = w.half_span / (HALF as f64 + 0.25);
        let at = |eta: f64, values: &[f64]| interpolate(&w.eta, values, eta);
        let (sin, cos) = w.dihedral.sin_cos();
        let spar_root = w.x_le[0] + w.x_spar * w.chord_built[0];
        // A point of the wing at rest: `eta` along the half on `side`, `x` behind its spar
        let on_wing = |side: f64, eta: f64, x: f64| {
            let y = eta * w.half_span;
            body(dvec3(spar_root + y * w.sweep.tan() + x, side * y * cos, y * sin))
        };
        for k in 0..WING {
            let (side, n) = if k < HALF { (-1.0, HALF - 1 - k) } else { (1.0, k - HALF) };
            let half = if side < 0.0 { 0 } else { 4 };
            let eta = (n as f64 + 0.5) * width / w.half_span;
            let chord = at(eta, &w.chord);
            let up_flat = turned(dvec3(0.0, -side * sin, cos));
            let outward = turned(dvec3(0.0, side * cos, sin));
            let along = turned(dvec3(w.sweep.sin(), side * cos * w.sweep.cos(), sin * w.sweep.cos())); // The spar, outward
            let twist = at(eta, &w.twist);
            let (forward, up) = (DVec3::X * twist.cos() + up_flat * twist.sin(), up_flat * twist.cos() - DVec3::X * twist.sin());
            let piece = |eta: f64| {
                let mut modes = vec![];
                for m in 0..2 {
                    modes.push(Mode { way: half + m, shift: up_flat * at(eta, &w.bend[m]), turn: along.cross(up_flat) * at(eta, &w.bend_slope[m]) });
                    modes.push(Mode { way: half + 2 + m, shift: DVec3::ZERO, turn: along * side * at(eta, &w.torsion[m]) });
                }
                Piece { at: on_wing(side, eta, 0.0), modes }
            };
            let quarter = |eta: f64| on_wing(side, eta, (0.25 - w.x_spar) * at(eta, &w.chord));
            let (inner, outer) = (n as f64 * width / w.half_span, (n + 1) as f64 * width / w.half_span);
            let ends = if side < 0.0 { (quarter(outer), quarter(inner)) } else { (quarter(inner), quarter(outer)) };
            bound.push(Bound { left: ends.0, right: ends.1, normal: up, control: on_wing(side, eta, (0.75 - w.x_spar) * chord), chord });
            // The strip outboard of each moves it; the root stays
            if k <= HALF {
                nodes.push(((k < HALF).then_some(k), ends.0));
            }
            if k >= HALF {
                nodes.push((Some(k), ends.1));
            }
            let skin = if n == HALF - 1 { 1.25 * width } else { width };
            strips.push(Strip {
                piece: piece(eta), forward, up, axis: outward * side, chord, width, skin,
                edge: w.x_spar * chord, quarter: (w.x_spar - 0.25) * chord, middle: (w.x_spar - 0.5) * chord, control: (w.x_spar - 0.75) * chord,
                air: 0.0, air_inertia: 0.0,
                section: n, aft_turn: at(eta, &w.aft_turn), aft_compliance: at(eta, &w.aft_compliance), moving: 0.0, rib_drag: at(eta, &w.rib_drag), step_drag: if w.step_drag.is_empty() { 0.0 } else { at(eta, &w.step_drag) }, eta,
                mass: at(eta, &w.mass) * skin, mass_arm: (w.x_spar - at(eta, &w.x_mass)) * at(eta, &w.chord_built),
            });
        }
        // The tail, from the left panel's tip to the right one's
        let width = t.span / (PANEL as f64 + 0.25);
        let (sin, cos) = t.dihedral.sin_cos();
        let (si, ci) = t.incidence.sin_cos();
        for k in 0..2 * PANEL {
            let (side, n) = if k < PANEL { (-1.0, PANEL - 1 - k) } else { (1.0, k - PANEL) };
            let s = (n as f64 + 0.5) * width;
            let chord = interpolate(&t.s, &t.chord, s);
            let aft = dvec3(ci, side * si * sin, -si * cos);
            let normal = dvec3(si, -side * ci * sin, ci * cos);
            let on = |s: f64, x: f64| body(dvec3(t.x_hinge, 0.0, t.z_hinge) + dvec3(0.0, side * cos, sin) * s + aft * x);
            let quarter = |s: f64| on(s, (0.25 - t.hinge_fraction) * interpolate(&t.s, &t.chord, s));
            let (inner, outer) = (n as f64 * width, (n + 1) as f64 * width);
            let ends = if side < 0.0 { (quarter(outer), quarter(inner)) } else { (quarter(inner), quarter(outer)) };
            let (forward, up) = (-turned(aft), turned(normal));
            bound.push(Bound { left: ends.0, right: ends.1, normal: up, control: on(s, (0.75 - t.hinge_fraction) * chord), chord });
            let at = on(s, 0.0);
            let skin = if n == PANEL - 1 { 1.25 * width } else { width };
            strips.push(Strip {
                piece: Piece { at, modes: boom(at, 1.0, t.boom_slope, 1.0) }, forward, up, axis: forward.cross(up), chord, width, skin,
                edge: t.hinge_fraction * chord, quarter: (t.hinge_fraction - 0.25) * chord, middle: (t.hinge_fraction - 0.5) * chord, control: (t.hinge_fraction - 0.75) * chord,
                air: 0.0, air_inertia: 0.0,
                section: HALF, aft_turn: 0.0, aft_compliance: 0.0, moving: ((outer - t.moving_root) / width).clamp(0.0, 1.0), rib_drag: 0.0, step_drag: 0.0, eta: s / t.span,
                mass: t.areal_density * chord * skin, mass_arm: (t.hinge_fraction - 0.5) * chord,
            });
        }
        // The air that goes along with them
        let of = |r: std::ops::Range<usize>, strips: &[Strip]| strips[r].iter().map(|s| s.skin * s.chord).sum::<f64>();
        let factors = [plate((2.0 * w.half_span).powi(2) / of(0..WING, &strips)), plate((2.0 * t.span).powi(2) / of(WING..STRIPS, &strips))];
        for (i, s) in strips.iter_mut().enumerate() {
            let k = factors[(i >= WING) as usize];
            s.air = k * PI * s.chord.powi(2) / 4.0 * s.width;
            s.air_inertia = k * PI * s.chord.powi(4) / 128.0 * s.width;
        }

        let aft = -DVec3::X;
        let tail_bound = bound.split_off(WING);
        let (wing, tail) = (Line::new(&bound, aft), Line::new(&tail_bound, aft));
        let mut tail_on_wing = vec![0.0; WING * 2 * PANEL];
        for (i, at) in bound.iter().enumerate() {
            for (j, of) in tail_bound.iter().enumerate() {
                let p = (at.left + at.right) / 2.0;
                let v = super::vortex::segment(p, of.left, of.right, 0.0) + super::vortex::ray(p, of.right, aft, 0.0) - super::vortex::ray(p, of.left, aft, 0.0);
                tail_on_wing[j * WING + i] = v.dot(at.normal);
            }
        }

        // The body, by stretches between its stations. Its flow stays on up to a place in its boat-tail (Hopkins, NACA RM A51C14, 1951, eq. 4, at the mean
        // station of the contraction, as AeroSandbox has it)
        let b = &h.body;
        let n = b.x.len();
        let (mut contraction, mut moment, mut expansion) = (0.0, 0.0, b.area[0]);
        for i in 0..n - 1 {
            let change = b.area[i + 1] - b.area[i];
            if change < 0.0 {
                contraction -= change;
                moment -= change * ((b.x[i] + b.x[i + 1]) / 2.0 - b.x[0]);
            } else {
                expansion += change;
            }
        }
        let length = b.x[n - 1] - b.x[0];
        let attached = b.x[0] + length - ((1.0 - 0.378) * length * contraction - 0.527 * moment) / expansion;
        // Every third station is enough for that, and the boom's two ends
        let kept: Vec<usize> = (0..n).filter(|i| i % 3 == 0 || *i + 2 >= n).collect();
        let wet: f64 = kept.windows(2).map(|w| (b.x[w[1]] - b.x[w[0]]) * (b.width[w[0]] + b.width[w[1]])).sum();
        let stretches = kept.windows(2)
            .map(|w| {
                let (i, j) = (w[0], w[1]);
                let (x0, x1) = (b.x[i], b.x[j]);
                let on = ((attached - x0) / (x1 - x0)).clamp(0.0, 1.0);
                Stretch {
                    at: body(dvec3((x0 + x1) / 2.0, 0.0, (b.z[i] + b.z[j]) / 2.0)), length: x1 - x0, front: b.area[i], rear: b.area[i] + on * (b.area[j] - b.area[i]),
                    diameter: (b.width[i] + b.width[j] + b.height[i] + b.height[j]) / 4.0, area: (b.area[i] + b.area[j]) / 2.0,
                    wet: (x1 - x0) * (b.width[i] + b.width[j]) / wet,
                }
            })
            .collect::<Vec<_>>();
        // Munk's apparent masses of an ellipsoid of revolution of the body's length and volume, across less along
        let slender = (PI / 6.0 * b.length.powi(3) / b.volume).sqrt();
        let e = (1.0 - 1.0 / slender.powi(2)).sqrt();
        let along = 2.0 * (1.0 - e * e) / e.powi(3) * (0.5 * ((1.0 + e) / (1.0 - e)).ln() - e);
        let across = 1.0 / (e * e) - (1.0 - e * e) / (2.0 * e.powi(3)) * ((1.0 + e) / (1.0 - e)).ln();
        let munk = across / (2.0 - across) - along / (2.0 - along);

        // The masses that flex: the wing's strips, the boom's lengths, the tail
        let mut lumps: Vec<Lump> = strips.iter().map(|s| Lump { piece: Piece { at: s.piece.at + s.forward * s.mass_arm, modes: s.piece.shifts(s.forward * s.mass_arm)
            .zip(&s.piece.modes).map(|((way, shift), m)| Mode { way, shift, turn: m.turn }).collect() }, mass: s.mass }).collect();
        let boom_mass = h.mass.parts.get("boom").copied().unwrap_or(0.0) / (t.x_hinge - h.body.x[0]);
        for k in 0..t.boom_bend.len() - 1 {
            let f = (k as f64 + 0.5) / (t.boom_bend.len() - 1) as f64;
            let share = (t.boom_bend[k] + t.boom_bend[k + 1]) / 2.0;
            let at = body(dvec3(t.x_clamp + f * (t.x_hinge - t.x_clamp), 0.0, t.z_hinge));
            // Only its shift: its slope moves no mass of its own
            let modes = [-DVec3::Z, DVec3::Y].iter().enumerate().map(|(k, d)| Mode { way: BOOM + k, shift: *d * share, turn: DVec3::ZERO }).collect();
            lumps.push(Lump { piece: Piece { at, modes }, mass: boom_mass * (t.x_hinge - t.x_clamp) / (t.boom_bend.len() - 1) as f64 });
        }
        lumps.push(Lump { piece: Piece { at: end, modes: boom(end, 1.0, t.boom_slope, 1.0) }, mass: t.mount_mass });

        let mut masses = [[0.0; WAYS]; WAYS];
        for lump in &lumps {
            for along in [DVec3::X, DVec3::Y, DVec3::Z] {
                add(&mut masses, &row(&lump.piece, DVec3::ZERO, along), lump.mass);
            }
        }
        for s in &strips[..WING] {
            // A section's own inertia about its center of mass
            let mut r = [0.0; WAYS];
            (r[3], r[4], r[5]) = s.axis.into();
            for m in &s.piece.modes {
                r[6 + m.way] = m.turn.dot(s.axis);
            }
            add(&mut masses, &r, at(s.eta, &w.inertia) * s.skin);
        }
        // As a rigid body, the whole airplane, exactly
        let g = &h.mass.inertia;
        let tensor = |i: usize, j: usize| g[i][j] * if (i == 1) != (j == 1) { -1.0 } else { 1.0 }; // Half a turn about y
        for (i, row) in masses.iter_mut().enumerate().take(6) {
            for (j, m) in row.iter_mut().enumerate().take(6) {
                *m = match (i, j) {
                    (0..3, 0..3) => h.mass.mass * (i == j) as u8 as f64,
                    (3.., 3..) => tensor(i - 3, j - 3),
                    _ => 0.0,
                };
            }
        }
        let inertia = DMat3::from_cols_array_2d(&std::array::from_fn(|j| std::array::from_fn(|i| tensor(i, j))));

        let mut air = [[0.0; WAYS]; WAYS];
        for s in &strips {
            add(&mut air, &row(&s.piece, s.forward * s.middle, s.up), s.air);
            let mut r = [0.0; WAYS];
            (r[3], r[4], r[5]) = s.axis.into();
            for m in &s.piece.modes {
                r[6 + m.way] = m.turn.dot(s.axis);
            }
            add(&mut air, &r, s.air_inertia);
        }
        for s in &stretches {
            for along in [DVec3::Y, DVec3::Z] {
                add(&mut air, &row(&Piece { at: s.at, modes: vec![] }, DVec3::ZERO, along), s.area * s.length);
            }
        }

        let mut stiffness = [0.0; FLEX];
        for half in 0..2 {
            for m in 0..2 {
                stiffness[4 * half + m] = w.bend_stiffness[m];
                stiffness[4 * half + 2 + m] = w.torsion_stiffness[m];
            }
        }
        stiffness[BOOM..].copy_from_slice(&[t.boom_stiffness, t.boom_stiffness, t.boom_torsion_stiffness]);
        let damping = std::array::from_fn(|i| 2.0 * DAMPING * (stiffness[i] * masses[6 + i][6 + i]).sqrt());

        // Each strip's own section, for the two values of n_crit
        let sections = (0..HALF).map(|n| (0..h.axes.n_crit.len()).map(|k| tables.section(strips[HALF + n].eta, k)).collect()).collect();
        let things = b.items.iter().map(|i| Thing { at: body(i.at.into()), area: i.area, folds: i.folds, stretch: kept.partition_point(|&k| b.x[k] <= i.at[0]).clamp(1, kept.len() - 1) - 1 }).collect();
        // A plate's load at an angle of attack, 4 a sqrt((1 - x) / x), about the hinge
        let n = 2000;
        let hinge_by_alpha = (0..n)
            .map(|i| {
                let x = t.hinge_fraction + (1.0 - t.hinge_fraction) * (i as f64 + 0.5) / n as f64;
                4.0 * ((1.0 - x) / x).sqrt() * (x - t.hinge_fraction)
            })
            .sum::<f64>()
            / n as f64
            / (1.0 - t.hinge_fraction);
        Self {
            wing, tail, tail_on_wing, nodes, stretches, munk,
            cross: b.crossflow,
            things, lumps, mass: h.mass.mass, cg, inertia, masses, air, stiffness, damping, hinge_by_alpha,
            tail_piece: Piece { at: end, modes: boom(end, 1.0, t.boom_slope, 1.0) },
            area: h.reference.area, chord: h.reference.chord, span: h.reference.span,
            strips, sections, tables,
        }
    }

    pub fn body(&self, geometry: DVec3) -> DVec3 {
        body_to_geometry(geometry - self.cg)
    }

    /// The inverse of all that must be sped up: the airplane, the air that goes with it at this density, and the springs over half a step.
    pub fn inverse(&self, density: f64, stiffness: &[f64; FLEX]) -> Matrix<WAYS> {
        let mut m = self.masses;
        for i in 0..WAYS {
            for j in 0..WAYS {
                m[i][j] += density * self.air[i][j];
            }
        }
        for i in 0..FLEX {
            m[6 + i][6 + i] += STEP / 2.0 * self.damping[i] + STEP * STEP / 4.0 * stiffness[i];
        }
        inverse(&m)
    }
}

/// How many lengths of wake there are.
pub const MEMORIES: usize = LENGTHS.len();
