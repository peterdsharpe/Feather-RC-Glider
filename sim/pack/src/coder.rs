//! Symbols of 0 to 15 under probabilities that follow what came (rANS as in Giesen, "Interleaved entropy coders", 2014, with his models of a nibble), and plain bits.

const BITS: u32 = 14;
const LOW: u32 = 1 << 16;

/// How likely each of 16 symbols is: where its share of 2^14 begins.
#[derive(Clone, Copy)]
#[repr(align(16))]
pub struct Model {
    begins: [i16; 16],
    seen: u16,
}

/// What `begins` goes toward after a symbol, which leaves the other ones 1 each.
const GOALS: [[i16; 16]; 16] = {
    let mut goals = [[0; 16]; 16];
    let mut i = 0;
    while i < 256 {
        let (symbol, k) = (i / 16, i % 16);
        goals[symbol][k] = if k > symbol { (1 << BITS) - 16 + k as i16 } else { k as i16 };
        i += 1;
    }
    goals
};
/// Which of them lie after the symbol: these go up, and are rounded up.
const AFTER: [[i16; 16]; 16] = {
    let mut after = [[0; 16]; 16];
    let mut i = 0;
    while i < 256 {
        after[i / 16][i % 16] = if i % 16 > i / 16 { -1 } else { 0 };
        i += 1;
    }
    after
};
/// By how many symbols a model has seen: quickly at first, then over the last hundred.
const RATES: [u8; 32] = [1, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7];

impl Model {
    pub const NEW: Self = Self { begins: [0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360], seen: 0 };

    #[inline(always)]
    fn share(&self, symbol: usize) -> (u32, u32) {
        let begin = self.begins[symbol & 15] as u32;
        (begin, if symbol & 15 == 15 { 1 << BITS } else { self.begins[(symbol & 15) + 1] as u32 } - begin)
    }
    #[inline(always)]
    fn learn(&mut self, symbol: usize) {
        let rate = RATES[self.seen as usize & 31];
        self.seen = (self.seen + 1).min(31);
        let up = (1i16 << rate) - 1;
        let (goals, after) = (&GOALS[symbol & 15], &AFTER[symbol & 15]);
        for k in 0..16 {
            self.begins[k] += (goals[k] - self.begins[k] + (after[k] & up)) >> rate;
        }
    }
    /// What a symbol would take [bits].
    pub fn cost(&self, symbol: usize) -> f32 {
        BITS as f32 - (self.share(symbol).1 as f32).log2()
    }
}

/// The reader and the writer go through the same steps: each gives back the value, which only the writer knows before.
pub trait Coder {
    const WRITES: bool;
    fn symbol(&mut self, model: &mut Model, value: usize) -> usize;
    /// Up to 16 bits that nothing foretells.
    fn plain(&mut self, bits: u32, value: u32) -> u32;
}

/// Reads what `Writer` wrote. From broken bytes, and past their end, come values without a sense.
pub struct Reader<'a> {
    state: u32,
    words: std::slice::Iter<'a, [u8; 2]>,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        let mut reader = Self { state: 0, words: bytes.as_chunks().0.iter() };
        reader.fill();
        reader.fill();
        reader
    }
    #[inline(always)]
    fn fill(&mut self) {
        if self.state < LOW {
            self.state = self.state << 16 | self.words.next().map_or(0, |w| u16::from_le_bytes(*w) as u32);
        }
    }
}

impl Coder for Reader<'_> {
    const WRITES: bool = false;
    #[inline(always)]
    fn symbol(&mut self, model: &mut Model, _: usize) -> usize {
        let at = self.state & ((1 << BITS) - 1);
        let below: i16 = model.begins.iter().map(|&b| (b <= at as i16) as i16).sum();
        let symbol = (below as usize).wrapping_sub(1) & 15;
        let (begin, share) = model.share(symbol);
        self.state = share * (self.state >> BITS) + at - begin;
        self.fill();
        model.learn(symbol);
        symbol
    }
    #[inline(always)]
    fn plain(&mut self, bits: u32, _: u32) -> u32 {
        let value = self.state & ((1 << bits) - 1);
        self.state >>= bits;
        self.fill();
        value
    }
}

/// Keeps what is to be written, since the last comes first.
#[derive(Default)]
pub struct Writer {
    steps: Vec<(u32, u32, u32)>, // Where a share begins, how large it is, of 2^ how many
}

impl Writer {
    pub fn finish(self) -> Vec<u8> {
        let (mut state, mut words) = (LOW, vec![]);
        for (begin, share, bits) in self.steps.into_iter().rev() {
            if state as u64 >= (share as u64) << (32 - bits) {
                words.push(state as u16);
                state >>= 16;
            }
            state = (state / share << bits) + state % share + begin;
        }
        words.extend([state as u16, (state >> 16) as u16]);
        words.iter().rev().flat_map(|w| w.to_le_bytes()).collect()
    }
}

impl Coder for Writer {
    const WRITES: bool = true;
    fn symbol(&mut self, model: &mut Model, value: usize) -> usize {
        let (begin, share) = model.share(value);
        self.steps.push((begin, share, BITS));
        model.learn(value);
        value
    }
    fn plain(&mut self, bits: u32, value: u32) -> u32 {
        self.steps.push((value, 1, bits));
        value
    }
}

/// A number about 0, whose size `model` foretells; its lowest `fine` bits as good as chance.
#[inline(always)]
pub fn number(coder: &mut impl Coder, model: &mut Model, fine: u32, value: i32) -> i32 {
    let z = (value << 1 ^ value >> 31) as u32;
    let mut high = z >> fine;
    let symbol = coder.symbol(model, match high { 0..12 => high as usize, 12..16 => 12, 16..32 => 13, 32..96 => 14, _ => 15 });
    high = match symbol {
        0..12 => symbol as u32,
        12 => 12 + coder.plain(2, high.wrapping_sub(12)),
        13 => 16 + coder.plain(4, high.wrapping_sub(16)),
        14 => 32 + coder.plain(6, high.wrapping_sub(32)),
        _ => coder.plain(16, high >> 16) << 16 | coder.plain(16, high & 0xffff),
    };
    let z = high << fine | if fine > 0 { coder.plain(fine, z & ((1 << fine) - 1)) } else { 0 };
    (z >> 1) as i32 ^ -((z & 1) as i32)
}
