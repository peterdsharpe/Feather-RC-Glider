//! The flow that vortices induce (Biot and Savart), and a lifting line's own wake in time.
//!
//! Wing and tail are each a lifting line: a chain of strips from left to right, each with its circulation, positive from left to right where it lifts
//! along the strip's normal. A strip's wake is a ring that lengthens at the airspeed: two legs from its edges and the vortex that it left behind when it
//! began. A change of circulation is therefore felt along the span only as its wake grows. The rest of the flow's memory is two-dimensional: the shed
//! vortex just behind each section, which is Wagner's (`forces.rs`), and is taken out here.

use glam::DVec3;
use std::f64::consts::PI;

/// Of a straight vortex from `a` to `b` with one unit of circulation, at `p`; `core2`: the square of its core's radius.
pub fn segment(p: DVec3, a: DVec3, b: DVec3, core2: f64) -> DVec3 {
    let (r1, r2, r0) = (p - a, p - b, b - a);
    let across = r1.cross(r2);
    let (l1, l2) = (r1.length(), r2.length());
    let below = across.length_squared() + core2 * r0.length_squared();
    if below < 1e-18 || l1 < 1e-9 || l2 < 1e-9 {
        return DVec3::ZERO;
    }
    across * (r0.dot(r1 / l1 - r2 / l2) / (4.0 * PI * below))
}

/// Of one that starts at `a` and runs along the unit vector `d` without end.
pub fn ray(p: DVec3, a: DVec3, d: DVec3, core2: f64) -> DVec3 {
    let r = p - a;
    let across = d.cross(r);
    let below = across.length_squared() + core2;
    if below < 1e-18 {
        return DVec3::ZERO;
    }
    across * ((1.0 + d.dot(r) / r.length().max(1e-9)) / (4.0 * PI * below))
}

/// The lengths of wake [m] over which a strip's wake is felt, as sums of 1 - exp(-s / length): fitted to the rings' own, pair by pair.
pub const LENGTHS: [f64; 3] = [0.04, 0.17, 0.7];

/// What the strips of one chain induce on each other, by the circulations as they were (`LENGTHS`).
pub struct Line {
    pub n: usize,
    /// The flow along each strip's normal per circulation of each, in the lifting line: what turns its lift. By length.
    pub turn: [Vec<f64>; LENGTHS.len()],
    /// What more each strip's camber line sees, three quarters down its chord, where the flow must follow it: the bound vortices' and the legs' over the
    /// chord, less the strip's own two-dimensional one, which its section's table has (Weissinger). At once with the shortest length.
    pub chordwise: Vec<f64>,
}

pub struct Strip {
    /// Of the bound vortex, a quarter down the chord, from left to right.
    pub left: DVec3,
    pub right: DVec3,
    pub normal: DVec3,
    /// Three quarters down the chord, in the middle of the strip.
    pub control: DVec3,
    pub chord: f64,
}

impl Line {
    /// `aft`: where the wake goes, a unit vector.
    pub fn new(strips: &[Strip], aft: DVec3) -> Self {
        let n = strips.len();
        let flat = |p: DVec3| p - aft * p.dot(aft); // As if unswept: Munk's stagger theorem, by which the drag is the same
        let mut turn: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; n * n]);
        let mut chordwise = vec![0.0; n * n];
        let lengths = [0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 6.0];
        for (i, at) in strips.iter().enumerate() {
            let middle = flat((at.left + at.right) / 2.0);
            for (j, of) in strips.iter().enumerate() {
                let (a, b) = (flat(of.left), flat(of.right));
                let ring = |s: f64| {
                    let back = aft * s;
                    let mut v = (segment(middle, b, b + back, 0.0) + segment(middle, b + back, a + back, 0.0) + segment(middle, a + back, a, 0.0)).dot(at.normal);
                    if i == j {
                        v += 1.0 / (2.0 * PI * s); // Less the shed vortex as Wagner has it, endless
                    }
                    v
                };
                let whole = (ray(middle, b, aft, 0.0) - ray(middle, a, aft, 0.0)).dot(at.normal);
                // Least squares over the lengths, whole at the end
                let e = |m: usize, s: f64| 1.0 - (-s / LENGTHS[m]).exp();
                let (mut aa, mut ab, mut bb, mut ar, mut br) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for s in lengths {
                    let (x, y, r) = (e(0, s) - e(2, s), e(1, s) - e(2, s), ring(s) - whole * e(2, s));
                    aa += x * x;
                    ab += x * y;
                    bb += y * y;
                    ar += x * r;
                    br += y * r;
                }
                let d = aa * bb - ab * ab;
                let (p, q) = ((ar * bb - br * ab) / d, (br * aa - ar * ab) / d);
                for (m, v) in [p, q, whole - p - q].into_iter().enumerate() {
                    turn[m][i * n + j] = v;
                }
                let horseshoe = segment(at.control, of.left, of.right, 0.0) + ray(at.control, of.right, aft, 0.0) - ray(at.control, of.left, aft, 0.0);
                let own = if i == j { 1.0 / (PI * at.chord) } else { 0.0 };
                chordwise[i * n + j] = horseshoe.dot(at.normal) + own - whole;
            }
        }
        Self { n, turn, chordwise }
    }

    /// The flow along the normals: (what turns the lift, what the angle of attack sees), from the circulations as they were, by length.
    pub fn induced(&self, circulation: [&[f64]; LENGTHS.len()], turn: &mut [f64], seen: &mut [f64]) {
        for i in 0..self.n {
            let row = i * self.n..(i + 1) * self.n;
            let sum = |a: &[f64], g: &[f64]| a[row.clone()].iter().zip(g).map(|(a, g)| a * g).sum::<f64>();
            turn[i] = (0..LENGTHS.len()).map(|m| sum(&self.turn[m], circulation[m])).sum();
            seen[i] = turn[i] + sum(&self.chordwise, circulation[0]);
        }
    }
}
