//! Square planes of numbers, each close to the one before it: a place is foretold from the six around it that are there already, and from six of the
//! plane before, in shares that the writer finds by least squares.

use crate::coder::{number, Coder, Model};

const FROM: usize = 12;
const ONE: u32 = 12; // The shares are in 2^-12

struct Planes {
    n: usize,
    /// By how much was missing around.
    models: [Model; 24],
    before: Vec<i32>,
    shares: [i32; FROM],
    /// How much was missing in the row before.
    off: Vec<u32>,
}

/// `v`: planes of `n` by `n`.
pub fn planes<C: Coder>(c: &mut C, n: usize, v: &mut [i32]) {
    let mut p = Planes { n, models: [Model::NEW; 24], before: vec![0; n * n], shares: [0; FROM], off: vec![] };
    for plane in v.chunks_exact_mut(n * n) {
        if C::WRITES {
            let all = (0..n * n).map(|i| (p.around(&plane[..i], i % n, i / n).map(f64::from), plane[i] as f64));
            p.shares = fitted(all).map(|s| (s * (1 << ONE) as f64).round().clamp(-32768.0, 32767.0) as i32);
        }
        p.shares = p.shares.map(|s| c.plain(16, s as u32 & 0xffff) as i16 as i32);
        p.off = vec![0; n + 1];
        (0..n).for_each(|y| p.row(c, plane, y));
        p.before.copy_from_slice(plane);
    }
}

impl Planes {
    /// What a place is foretold from: `plane` is there as far as the place. At the edges others stand for those that are not.
    #[inline(always)]
    fn around(&self, plane: &[i32], x: usize, y: usize) -> [i32; FROM] {
        let (n, i) = (self.n, plane.len());
        let back = |d: usize| plane[i - d];
        let west = if x > 0 { back(1) } else if y > 0 { back(n) } else { 0 };
        let south = if y > 0 { back(n) } else { west };
        let (southwest, southeast) = if y > 0 { (back(n + (x > 0) as usize), back(n - (x + 1 < n) as usize)) } else { (west, west) };
        let (west2, south2) = (if x > 1 { back(2) } else { west }, if y > 1 { back(2 * n) } else { south });
        let (to_west, to_south, to_east, to_north) = ((x > 0) as usize, (y > 0) as usize * n, (x + 1 < n) as usize, (y + 1 < n) as usize * n);
        let under = [i, i - to_west, i - to_south, i - to_south - to_west, i + to_east, i + to_north].map(|i| self.before[i]);
        [west, south, southwest, southeast, west2, south2, under[0], under[1], under[2], under[3], under[4], under[5]]
    }

    #[inline(never)]
    fn row<C: Coder>(&mut self, c: &mut C, plane: &mut [i32], y: usize) {
        let mut off_west = 0;
        for x in 0..self.n {
            let i = y * self.n + x;
            let sum = self.around(&plane[..i], x, y).iter().zip(&self.shares).map(|(v, s)| *v as i64 * *s as i64).sum::<i64>();
            let foretold = ((sum + (1 << (ONE - 1))) >> ONE) as i32;
            let around = 2 * off_west + self.off[x] + self.off[x + 1];
            let half = |v: u32| (2 * v.ilog2() + (v >> (v.ilog2() - 1) & 1) + 2).min(23); // Two steps to each power of 2
            let size = if around < 8 { around } else { half(around) };
            let off = number(c, &mut self.models[size as usize], (size / 2).saturating_sub(6), plane[i].wrapping_sub(foretold));
            plane[i] = foretold.wrapping_add(off);
            off_west = off.unsigned_abs().min(1 << 20);
            self.off[x] = off_west;
        }
    }
}

/// The shares of `FROM` numbers whose sum comes closest to another, over all.
fn fitted(all: impl Iterator<Item = ([f64; FROM], f64)>) -> [f64; FROM] {
    let mut m = [[0.0; FROM + 1]; FROM];
    for (a, b) in all {
        for i in 0..FROM {
            (0..FROM).for_each(|j| m[i][j] += a[i] * a[j]);
            m[i][FROM] += a[i] * b;
        }
    }
    let most = (0..FROM).map(|i| m[i][i]).fold(1.0, f64::max);
    (0..FROM).for_each(|i| m[i][i] += 1e-7 * most);
    for i in 0..FROM {
        for j in i + 1..FROM {
            let f = m[j][i] / m[i][i];
            (i..=FROM).for_each(|k| m[j][k] -= f * m[i][k]);
        }
    }
    let mut out = [0.0; FROM];
    for i in (0..FROM).rev() {
        out[i] = (m[i][FROM] - (i + 1..FROM).map(|k| m[i][k] * out[k]).sum::<f64>()) / m[i][i];
    }
    out
}
