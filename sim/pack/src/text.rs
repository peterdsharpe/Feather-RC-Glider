//! Bytes of no known order, each foretold by the one before it.

use crate::coder::{Coder, Model};

pub fn text<C: Coder>(c: &mut C, v: &mut [u8]) {
    let mut models = vec![[Model::NEW; 17]; 256];
    let mut last = 0;
    v.chunks_mut(1024).for_each(|some| last = part(c, &mut models, last, some));
}

#[inline(never)]
fn part<C: Coder>(c: &mut C, models: &mut [[Model; 17]], mut last: usize, v: &mut [u8]) -> usize {
    for v in v {
        let models = &mut models[last];
        let high = c.symbol(&mut models[16], *v as usize >> 4);
        last = high << 4 | c.symbol(&mut models[high], *v as usize & 15);
        *v = last as u8;
    }
    last
}
