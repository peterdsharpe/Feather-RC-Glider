//! Heights on a square grid, from coarse to fine: each is foretold by a smooth surface through those that are there already, and what is then
//! missing is kept to within a tolerance, a larger one on steep ground, where no one sees it. Where the ground is smooth nothing is missing, so that it
//! stays smooth.

use crate::coder::{number, Coder, Model};

/// The first ones' distance [cells].
const WIDEST: usize = 64;

/// How far off any height may be: where it changes by up to `steep` over two cells, and where by more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    pub flat: u16,
    pub slope: u16,
    pub steep: u16,
}

/// `v`: rows of `n`, which the reader fills, and where the writer finds what the reader will get.
pub fn heights<C: Coder>(c: &mut C, n: usize, tolerance: Tolerance, v: &mut [u16]) {
    let (mut before, mut model) = (0, Model::NEW);
    for i in (0..n * n).step_by(WIDEST * n).flat_map(|row| (row..row + n).step_by(WIDEST)) {
        before = number(c, &mut model, 8, v[i] as i32 - before).wrapping_add(before);
        v[i] = before as u16;
    }
    let mut h = WIDEST / 2;
    while h > 0 {
        // The middles of the squares between those that are there, then those of the squares that these make, which stand on a corner
        for corners in [true, false] {
            let mut pass = Pass { n, h, tolerance, corners, models: [[Model::NEW; 8]; 8], off: vec![0; n / h + 2] };
            (if corners { h } else { 0 }..n).step_by(if corners { 2 * h } else { h }).for_each(|y| pass.row(c, v, y));
        }
        h /= 2;
    }
}

/// All those at a distance `h`, foretold from the four of a square's corners or sides.
struct Pass {
    n: usize,
    h: usize,
    tolerance: Tolerance,
    corners: bool,
    models: [[Model; 8]; 8],
    /// How much was missing in the row before.
    off: Vec<u32>,
}

impl Pass {
    /// (Never part of its caller, here and in the other files: a browser makes a function quick only for its next call.)
    #[inline(never)]
    fn row<C: Coder>(&mut self, c: &mut C, v: &mut [u16], y: usize) {
        let (n, h) = (self.n, self.h);
        // To one of each pair of them
        let (one, other) = if self.corners { (h * n + h, h * n - h) } else { (h, h * n) };
        let middle = 3 * h..n.saturating_sub(3 * h);
        let mut last = 0;
        for x in (if self.corners || y / h % 2 == 0 { h } else { 0 }..n).step_by(2 * h) {
            let i = y * n + x;
            let mut rise = 0;
            let [a, b, far_a, far_b] = if middle.contains(&x) && middle.contains(&y) {
                rise = [one, other].map(|d| v[i - d].abs_diff(v[i + d])).into_iter().max().unwrap_or(0) as usize;
                [one, other, 3 * one, 3 * other].map(|d| v[i - d] as i32 + v[i + d] as i32)
            } else {
                // Mirrored at the edge
                let to = |from: usize, d: isize| from.checked_add_signed(d * h as isize).filter(|q| *q < n).unwrap_or(from.wrapping_add_signed(-d * h as isize));
                let pair = |dx: isize, dy: isize| v[to(y, dy) * n + to(x, dx)] as i32 + v[to(y, -dy) * n + to(x, -dx)] as i32;
                let (a, b) = if self.corners { (pair(1, 1), pair(1, -1)) } else { (pair(1, 0), pair(0, 1)) };
                [a, b, a, b]
            };
            let tolerance = if rise > self.tolerance.steep as usize * h { self.tolerance.slope } else { self.tolerance.flat } as i32;
            let step = 2 * tolerance + 1;
            // A cubic along each
            let (bend_a, bend_b) = (a - far_a, b - far_b);
            let foretold = (8 * (a + b) + bend_a + bend_b + 16) >> 5;
            let rough = ((8 * (a - b) + bend_a - bend_b).unsigned_abs() / 16 + (bend_a.unsigned_abs() + bend_b.unsigned_abs()) / 4) / step as u32;
            let k = x / (2 * h);
            let around = last + (self.off[k] + self.off[k + 1]) / 2;
            let size = |v: u32| (32 - v.leading_zeros()).min(7) as usize;
            let fine = (29 - (around.max(rough / 2) | 7).leading_zeros()).min(8);
            let off = v[i] as i32 - foretold;
            let off = number(c, &mut self.models[size(rough)][size(around)], fine, if C::WRITES { (off + off.signum() * tolerance) / step } else { 0 });
            last = off.unsigned_abs();
            self.off[k] = last;
            v[i] = foretold.wrapping_add(off.wrapping_mul(step)).clamp(0, 65535) as u16; // (A broken file may say anything)
        }
    }
}
