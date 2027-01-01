//! Rows of whole numbers, as of vertices and records: each foretold from rows before it, in the way that suits it best.

use std::collections::HashMap;

use crate::coder::{number, Coder, Model};

/// A way to foretell a row, by how far back it looks.
#[derive(Clone, Copy)]
struct Way(u8);

const BACK: u8 = 42;
/// A table uses so many of them.
const WAYS: usize = 6;
/// What a row's first symbol says: 2 * way, and 1 more if nothing is missing; or one of these.
const SAME: usize = 12; // As a row before it, whose distance follows
const ALONE: usize = 13; // Foretold by nothing
const TURNED: usize = 14; // Each number for itself is as one of `Table::turned`, or foretold by the row before

impl Way {
    #[inline(always)]
    fn foretell(self, before: impl Fn(usize) -> i32) -> i32 {
        let back = (self.0 % BACK) as usize + 1;
        match self.0 / BACK {
            0 => before(back),
            1 => before(back).wrapping_mul(2).wrapping_sub(before(2 * back)), // On from two such steps
            2 => before(1).wrapping_add(before(back)).wrapping_sub(before(back + 1)), // The fourth corner of a face
            _ => before(back).wrapping_neg(),
        }
    }
}

/// Bits of a number without its sign.
fn size(v: i32) -> u32 {
    32 - v.unsigned_abs().leading_zeros()
}

/// How a number that is missing is written: its size, by that of the one beside it, its leading bits, and the rest.
struct Missing {
    sizes: Vec<[Model; 6]>,
    leads: Vec<[Model; 17]>,
}

impl Missing {
    #[inline(always)]
    fn sizes(&self, said: usize, column: usize, beside: u32) -> (usize, usize) {
        (said * self.leads.len() + column, (beside as usize).div_ceil(3).min(5))
    }
    #[inline(always)]
    fn code(&mut self, c: &mut impl Coder, said: usize, column: usize, beside: &mut u32, value: i32) -> i32 {
        let (at, by) = self.sizes(said, column, *beside);
        *beside = c.symbol(&mut self.sizes[at][by], size(value).min(15) as usize) as u32;
        if *beside == 15 {
            *beside += c.plain(5, size(value).wrapping_sub(15) & 31);
        }
        if *beside == 0 {
            return 0;
        }
        let under = (*beside - 1).min(31); // Bits after the leading 1
        let lead = under.min(3);
        let whole = value.unsigned_abs();
        let top = c.symbol(&mut self.leads[column][(*beside as usize).min(16)], (whole >> (under - lead) << 1 & 15) as usize | (value < 0) as usize) as u32;
        let (mut out, mut left) = (1 << lead | top >> 1, under - lead);
        while left > 0 {
            let some = left.min(16);
            left -= some;
            out = out << some | c.plain(some, whole >> left & ((1 << some) - 1));
        }
        if top & 1 == 1 { (out as i32).wrapping_neg() } else { out as i32 }
    }
    fn cost(&self, said: usize, column: usize, beside: &mut u32, value: i32) -> f32 {
        let (at, by) = self.sizes(said, column, *beside);
        *beside = size(value);
        self.sizes[at][by].cost((*beside).min(15) as usize) + *beside as f32
    }
}

/// What one table tells of its rows for those beside it: what was said of each, an earlier row that is the same, and all its numbers.
pub struct Told {
    said: Vec<u8>,
    same: Vec<u32>,
    columns: usize,
    numbers: Vec<i32>,
}

struct Table<'a> {
    columns: usize,
    ways: [Way; WAYS],
    firsts: Vec<[Model; 16]>,
    missing: Missing,
    distances: [Model; 32],
    turns: Vec<[Model; 16]>,
    last: usize,
    last_distance: i32,
    last_turns: Vec<usize>,
    beside: Option<&'a Told>,
    /// What was said of each row, and which one is as it.
    said: Vec<u8>,
    same: Vec<u32>,
    /// For the writer: where each row was last.
    found: HashMap<Box<[i32]>, usize>,
}

/// `v`: rows of `columns` numbers. `beside`: what another table of as many rows gave, which goes together with this one.
pub fn rows<C: Coder>(c: &mut C, columns: usize, v: &mut [i32], beside: Option<&Told>) -> Told {
    let count = v.len() / columns;
    let ways = if C::WRITES { chosen(count, columns, v) } else { [0; WAYS] }.map(|w| Way(c.plain(8, w as u32) as u8 % (4 * BACK)));
    let mut table = Table {
        columns,
        ways,
        firsts: vec![[Model::NEW; 16]; 16],
        missing: Missing { sizes: vec![[Model::NEW; 6]; columns * 16], leads: vec![[Model::NEW; 17]; columns] },
        distances: [Model::NEW; 32],
        turns: vec![[Model::NEW; 16]; columns],
        last: ALONE,
        last_distance: 0,
        last_turns: vec![0; columns],
        beside,
        said: vec![0; count],
        same: vec![u32::MAX; count],
        found: HashMap::new(),
    };
    (0..count).step_by(256).for_each(|from| table.some(c, v, from..(from + 256).min(count)));
    Told { said: table.said, same: table.same, columns, numbers: v.to_vec() }
}

impl Table<'_> {
    #[inline(never)]
    fn some<C: Coder>(&mut self, c: &mut C, v: &mut [i32], which: std::ops::Range<usize>) {
        for i in which {
            let (past, rest) = v.split_at_mut(i * self.columns);
            self.row(c, past, &mut rest[..self.columns], i);
        }
    }

    #[inline(always)]
    fn foretold(&self, way: Way, past: &[i32], i: usize, k: usize) -> i32 {
        way.foretell(|back| if back <= i { past[(i - back) * self.columns + k] } else { 0 })
    }

    /// Numbers that a row may have again: of the one or two before it that are the same in the table beside, and its own there; each with either sign.
    #[inline(always)]
    fn turned(&self, past: &[i32], i: usize, which: usize) -> i32 {
        let Some(beside) = self.beside else { return 0 };
        let (of, k, sign) = (which / 2 / self.columns, which / 2 % self.columns, 1 - 2 * (which as i32 & 1));
        let earlier = |row: usize| Some(beside.same[row] as usize).filter(|j| *j < i);
        let number = match of {
            0 => earlier(i).map(|j| past[j * self.columns + k]),
            1 => earlier(i).and_then(earlier).map(|j| past[j * self.columns + k]),
            _ => beside.numbers.get(i * beside.columns + which / 2 - 2 * self.columns).copied(),
        };
        number.unwrap_or(0).wrapping_mul(sign)
    }
    fn turn(&self, past: &[i32], i: usize, value: i32) -> usize {
        let all = self.beside.map_or(0, |b| (4 * self.columns + 2 * b.columns).min(15));
        (0..all).find(|t| self.turned(past, i, *t) == value).unwrap_or(15)
    }

    /// What is best said of a row, by what it would cost; and the distance to one that is the same.
    fn best(&mut self, past: &[i32], row: &[i32], i: usize, context: usize) -> (usize, usize) {
        let all = 0..self.columns;
        let first = &self.firsts[self.last][context];
        let cost = |way: Option<Way>, said: usize| {
            let mut beside = 0;
            all.clone().map(|k| self.missing.cost(said, k, &mut beside, row[k].wrapping_sub(way.map_or(0, |w| self.foretold(w, past, i, k))))).sum::<f32>()
        };
        let mut best = (first.cost(ALONE) + cost(None, ALONE), ALONE, 0);
        let mut try_ = |cost: f32, said: usize, distance: usize| if cost < best.0 { best = (cost, said, distance) };
        for (w, way) in self.ways.iter().enumerate() {
            let none = all.clone().all(|k| row[k] == self.foretold(*way, past, i, k));
            try_(first.cost(2 * w + none as usize) + if none { 0.0 } else { cost(Some(*way), 2 * w) }, 2 * w + none as usize, 0);
        }
        if let Some(distance) = self.found.insert(row.into(), i).map(|j| i - j).filter(|d| *d < 4096) {
            try_(first.cost(SAME) + 6.0 + 0.5 * (distance as f32).log2(), SAME, distance);
        }
        if self.beside.is_some() && self.columns < 4 {
            let mut beside = 0;
            let cost = all.map(|k| {
                let turn = self.turn(past, i, row[k]);
                self.turns[k][self.last_turns[k]].cost(turn) + if turn < 15 { 0.0 } else { self.missing.cost(TURNED, k, &mut beside, row[k].wrapping_sub(self.foretold(Way(0), past, i, k))) }
            });
            try_(first.cost(TURNED) + cost.sum::<f32>(), TURNED, 0);
        }
        (best.1, best.2)
    }

    #[inline(always)]
    fn row<C: Coder>(&mut self, c: &mut C, past: &[i32], row: &mut [i32], i: usize) {
        let context = self.beside.map_or(0, |b| b.said[i] as usize & 15);
        let (said, distance) = if C::WRITES { self.best(past, row, i, context) } else { (0, 0) };
        let said = c.symbol(&mut self.firsts[self.last][context], said);
        let mut beside = 0;
        match said {
            TURNED => {
                for k in 0..self.columns {
                    let turn = if C::WRITES { self.turn(past, i, row[k]) } else { 0 };
                    let turn = c.symbol(&mut self.turns[k][self.last_turns[k]], turn);
                    self.last_turns[k] = turn;
                    row[k] = if turn < 15 {
                        self.turned(past, i, turn)
                    } else {
                        let foretold = self.foretold(Way(0), past, i, k);
                        foretold.wrapping_add(self.missing.code(c, TURNED, k, &mut beside, row[k].wrapping_sub(foretold)))
                    };
                }
            }
            SAME => {
                let distance = number(c, &mut self.distances[size(self.last_distance).min(31) as usize], 0, distance as i32);
                self.last_distance = distance;
                let from = i.wrapping_sub(distance as usize);
                if from < i {
                    self.same[i] = from as u32;
                    row.copy_from_slice(&past[from * self.columns..][..self.columns]);
                }
            }
            _ => {
                let way = self.ways.get(said / 2).copied();
                for k in 0..self.columns {
                    let foretold = way.map_or(0, |w| self.foretold(w, past, i, k));
                    let none = way.is_some() && said & 1 == 1;
                    row[k] = if none { foretold } else { foretold.wrapping_add(self.missing.code(c, said, k, &mut beside, row[k].wrapping_sub(foretold))) };
                }
            }
        }
        self.last = said;
        self.said[i] = said as u8;
    }
}

/// Of the ways, those with which the rows leave the least missing, one after another, by some of the rows.
fn chosen(rows: usize, columns: usize, v: &[i32]) -> [u8; WAYS] {
    let some: Vec<usize> = (0..rows).filter(|i| i / 500 % (rows / 50_000 + 1) == 0).collect();
    let cost = |way: u8, i: usize| {
        let missing = |k: usize| v[i * columns + k].wrapping_sub(Way(way).foretell(|back| if back <= i { v[(i - back) * columns + k] } else { 0 }));
        (0..columns).map(|k| 2 * size(missing(k)) as u8).sum::<u8>().saturating_add(1)
    };
    let costs: Vec<Vec<u8>> = (0..4 * BACK).map(|way| some.iter().map(|&i| cost(way, i)).collect()).collect();
    let mut best = vec![u8::MAX; some.len()];
    std::array::from_fn(|_| {
        let gain = |way: u8| costs[way as usize].iter().zip(&best).map(|(c, b)| b.saturating_sub(*c) as u64).sum::<u64>();
        let way = (0..4 * BACK).max_by_key(|way| gain(*way)).unwrap_or(0);
        best.iter_mut().zip(&costs[way as usize]).for_each(|(b, c)| *b = (*b).min(*c));
        way
    })
}
