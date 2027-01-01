//! The corners of a mesh's triangles: each goes on as the ones before it did, or is one of the last triangles', or the first that none had yet.

use crate::coder::{number, Coder, Model};

const FAR: usize = 15;

struct Corners {
    models: Vec<Model>,
    far: Vec<Model>,
    next: u32,
    /// The last triangles, the newest first, and what was said of the last two.
    past: [[u32; 3]; 5],
    said: [[usize; 3]; 2],
    /// Of the last far ones, by corner.
    sizes: [u32; 3],
}

pub fn corners<C: Coder>(c: &mut C, v: &mut [u32]) {
    let mut corners = Corners { models: vec![Model::NEW; 3 << 12], far: vec![Model::NEW; 3 * 32], next: 0, past: [[0; 3]; 5], said: [[0; 3]; 2], sizes: [0; 3] };
    v.as_chunks_mut::<3>().0.chunks_mut(256).for_each(|some| corners.some(c, some));
}

impl Corners {
    #[inline(never)]
    fn some<C: Coder>(&mut self, c: &mut C, triangles: &mut [[u32; 3]]) {
        for triangle in triangles {
            let (past, mut said) = (&mut self.past, [0; 3]);
            for k in 0..3 {
                let before = if k > 0 { said[k - 1] } else { self.said[0][2] };
                let model = &mut self.models[(((before << 4 | self.said[1][k]) << 4 | self.said[0][k]) * 3 + k).min((3 << 12) - 1)];
                let on = |a: u32, b: u32| a.wrapping_mul(2).wrapping_sub(b);
                let as_before = |way: usize| match way {
                    0 => on(past[1][k], past[3][k]),
                    1 => on(past[0][k], past[1][k]),
                    2 => self.next,
                    _ => past[(way - 3) / 3][way % 3],
                };
                let way = if C::WRITES { (0..FAR).find(|way| as_before(*way) == triangle[k]).unwrap_or(FAR) } else { 0 };
                let way = c.symbol(model, way);
                triangle[k] = if way < FAR {
                    as_before(way)
                } else {
                    let (from, size) = (if k > 0 { triangle[k - 1] } else { past[0][0] }, self.sizes[k]);
                    let off = number(c, &mut self.far[k * 32 + size as usize], size.saturating_sub(3), triangle[k].wrapping_sub(from) as i32);
                    self.sizes[k] = (32 - off.unsigned_abs().leading_zeros()).min(20);
                    from.wrapping_add(off as u32)
                };
                self.next = self.next.max(triangle[k].wrapping_add(1));
                said[k] = way;
            }
            self.said = [said, self.said[0]];
            past.copy_within(0..4, 1);
            past[0] = *triangle;
        }
    }
}
