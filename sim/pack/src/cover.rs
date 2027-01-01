//! What covers the ground, as `sim/world/cover.py` has it: a plane of kinds and three of bytes, most of which are their neighbors'.

use crate::coder::{number, Coder, Model};

/// Cells side by side that are as those of the row before, or not, by one symbol.
const RUN: usize = 32;

struct Plane {
    /// Whether the run to the west, and the one to the south, are not as those before them.
    runs: [[Model; 2]; 2],
    other: Vec<usize>,
    models: Vec<Model>,
    before: Vec<u8>,
}

/// `v`: rows of `n` numbers under 16, each a `kinds` of its own; or else of bytes that change evenly from cell to cell.
pub fn cover<C: Coder>(c: &mut C, n: usize, kinds: bool, v: &mut [u8]) {
    let mut plane = Plane { runs: [[Model::NEW; 2]; 2], other: vec![0; n.div_ceil(RUN)], models: vec![Model::NEW; 4096], before: vec![0; n] };
    for row in v.chunks_exact_mut(n) {
        plane.row(c, kinds, row);
        plane.before.copy_from_slice(row);
    }
}

impl Plane {
    #[inline(never)]
    fn row<C: Coder>(&mut self, c: &mut C, kinds: bool, row: &mut [u8]) {
        let (n, before) = (row.len(), &self.before);
        let mut west_other = 0;
        for (from, other) in (0..n).step_by(RUN).zip(&mut self.other) {
            let to = (from + RUN).min(n);
            *other = c.symbol(&mut self.runs[west_other][*other], (row[from..to] != before[from..to]) as usize) & 1;
            west_other = *other;
            if west_other == 0 {
                row[from..to].copy_from_slice(&before[from..to]);
                continue;
            }
            for x in from..to {
                let (south, southeast) = (before[x] as i32, before[(x + 1).min(n - 1)] as i32);
                let (west, southwest) = if x > 0 { (row[x - 1] as i32, before[x - 1] as i32) } else { (south, south) };
                if kinds {
                    row[x] = c.symbol(&mut self.models[((west << 4 | south) << 4 | southeast) as usize & 4095], row[x] as usize & 15) as u8;
                } else {
                    let size = |v: i32| (32 - v.unsigned_abs().leading_zeros()) as usize;
                    let context = (size(west - southwest) << 4 | size(south - southwest)) << 4 | size(southeast - south);
                    let foretold = (west + south - southwest).clamp(0, 255);
                    row[x] = (foretold + number(c, &mut self.models[context], 0, row[x] as i32 - foretold)).clamp(0, 255) as u8;
                }
            }
        }
    }
}
