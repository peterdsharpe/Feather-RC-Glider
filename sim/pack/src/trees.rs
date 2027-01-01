//! Places on a square grid in no order, and what stands at each: how many are in one half of a square, in one half of that, and so on.

use crate::coder::{number, Coder, Model};

/// A tree: its column and row among the survey's half metres, height and crown.
type Tree = [u16; 4];
/// Of the square [cells], as sim/world/trees.py has them.
const SIDE: u32 = 24000;
const BITS: u32 = 15;

/// `bytes`: a head of 8, then u16 x and y [side / 65536], u8 height and crown of each. The nearest to the middle comes first.
pub fn trees<C: Coder>(c: &mut C, count: usize, bytes: &mut [u8]) {
    let (head, records) = bytes.split_at_mut(8);
    head.iter_mut().for_each(|b| *b = c.plain(8, *b as u32) as u8);
    let records = records.as_chunks_mut::<6>().0;
    let mut all: Vec<Tree> = vec![];
    if C::WRITES {
        let cell = |low: u8, high: u8| ((u16::from_le_bytes([low, high]) as u32 * 2 * SIDE + 65535) >> 17) as u16; // As `place` has it from
        all = records.iter().map(|r| [cell(r[0], r[1]), cell(r[2], r[3]), r[4] as u16, r[5] as u16]).collect();
        all.sort_by_cached_key(|t| (0..BITS).rev().fold(0u32, |k, b| k << 2 | ((t[1] >> b & 1) << 1 | t[0] >> b & 1) as u32));
    }
    let mut trees = Trees { c, halves: vec![Model::NEW; 32 * 16], many: Model::NEW, kinds: [Model::NEW; 16], heights: vec![Model::NEW; 64], fine: vec![Model::NEW; 64], crowns: vec![Model::NEW; 4 * 32 * 2], last: [0; 3], out: Vec::with_capacity(count) };
    trees.part(&all, count, 2 * BITS, 0, 0);
    let mut out = trees.out;
    out.sort_by_cached_key(|t| ([t[0], t[1]].iter().map(|v| (2 * *v as i32 + 1 - SIDE as i32).pow(2) as u32).sum::<u32>(), t[1], t[0]));
    for (r, t) in records.iter_mut().zip(out) {
        let ([a, b], [c, d]) = (place(t[0]).to_le_bytes(), place(t[1]).to_le_bytes());
        *r = [a, b, c, d, t[2] as u8, t[3] as u8];
    }
}

/// The middle of a cell.
fn place(cell: u16) -> u16 {
    ((2 * cell as u32 + 1) * 65536 / (2 * SIDE)) as u16
}

struct Trees<'a, C> {
    c: &'a mut C,
    halves: Vec<Model>,
    many: Model,
    kinds: [Model; 16],
    heights: Vec<Model>,
    fine: Vec<Model>,
    crowns: Vec<Model>,
    last: [usize; 3], // The kinds of the last two, and the last one's height
    out: Vec<Tree>,
}

impl<C: Coder> Trees<'_, C> {
    /// `count` trees, of which the writer has `all`, in the part of the square whose places begin with what `x` and `y` have above the last `left` bits.
    fn part(&mut self, all: &[Tree], count: usize, left: u32, x: u16, y: u16) {
        if count == 0 {
            return;
        }
        if left == 0 {
            (0..count).for_each(|i| self.tree(all.get(i), x, y));
            return;
        }
        let (bit, row) = ((left - 1) / 2, left % 2 == 0);
        let first = all.partition_point(|t| t[row as usize] >> bit & 1 == 0);
        let first = if count < 16 { self.c.symbol(&mut self.halves[(left as usize) * 16 + count], first) } else { (count / 2).wrapping_add_signed(number(self.c, &mut self.many, count.ilog2() / 2, first as i32 - (count / 2) as i32) as isize) };
        let first = first.min(count);
        let (a, b) = all.split_at(first.min(all.len()));
        self.part(a, first, left - 1, x, y);
        self.part(b, count - first, left - 1, x | (!row as u16) << bit, y | (row as u16) << bit);
    }

    fn tree(&mut self, tree: Option<&Tree>, x: u16, y: u16) {
        let [_, _, height, crown] = tree.map_or([0; 4], |t| t.map(usize::from));
        let [a, b, tall] = self.last;
        let kind = self.c.symbol(&mut self.kinds[a * 4 + b], crown >> 5) & 3;
        let high = self.c.symbol(&mut self.heights[kind * 16 + (tall >> 4)], height >> 4);
        let height = high << 4 | self.c.symbol(&mut self.fine[kind * 16 + high], height & 15);
        let at = (kind * 32 + (height >> 3)) * 2;
        let most = self.c.symbol(&mut self.crowns[at], crown >> 1 & 15);
        let crown = kind << 5 | most << 1 | self.c.symbol(&mut self.crowns[at + 1], crown & 1);
        self.last = [kind, a, height];
        self.out.push([x, y, height as u16, crown as u16]);
    }
}
