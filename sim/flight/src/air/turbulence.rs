//! Gusts: a box of random eddies, free of divergence, of one range of sizes; the air is the sum of five copies of it, each four times as large as the
//! last, as strong at each height as the measured spectra of the surface layer ask, carried along by the wind and slowly changing.

use glam::{DVec3, dvec3};

use super::day::{Day, MEADOW};

/// Points along a side of the box, and how many of them the middle wavelength of its eddies takes.
const N: usize = 64;
const WAVE: f64 = 10.0;
/// Copies of the box; the middle wavelength of the smallest is 1.6 m, and a copy holds wavelengths of a quarter to four times its own.
pub const BANDS: usize = 5;
/// Those that are sampled at every call; the larger ones are smooth enough for `atmosphere`'s cells.
pub const FINE: usize = 2;

pub fn wavelength(band: usize) -> f64 {
    WAVE / PER_METRE[band]
}

/// Points of the box to a metre, by copy.
const PER_METRE: [f64; BANDS] = [WAVE / 1.6, WAVE / 6.4, WAVE / 25.6, WAVE / 102.4, WAVE / 409.6];
/// Logarithm of the smallest copy's middle wavelength.
const LOG_WAVELENGTH: f64 = 0.470_003_629_245_735_6;
/// A great many whole boxes.
const FAR: f64 = (N as i64 * (1 << 24)) as f64;

pub struct Turbulence {
    /// Two boxes of three components of rms 1, padded to four.
    boxes: [Vec<[f32; 4]>; 2],
    /// How fast the wind carries each copy [m/s], where it began [m], and how fast its two halves pass one another, which changes them [m/s].
    pub carried: [DVec3; BANDS],
    offsets: [DVec3; BANDS],
    pub churn: [f64; BANDS],
    spectra: Spectra,
}

/// A good and quick mixing of bits (splitmix64).
pub fn hash(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The `k`th of a seed's numbers, 0 to 1.
pub fn chance(seed: u64, k: u64) -> f64 {
    (hash(seed ^ hash(k)) >> 11) as f64 / (1u64 << 53) as f64
}

impl Turbulence {
    pub fn new(seed: u64) -> Self {
        // Waves with Kolmogorov's spectrum inside a window that falls to 0 at a quarter and four times the middle wavelength, so that the copies'
        // windows add up to 1. Each is across its own direction: no divergence. The real and the imaginary part are two boxes
        let mut waves = vec![vec![[0f32; 2]; N * N * N]; 3];
        let mut energy = 0.0;
        let signed = |i: usize| if i < N / 2 { i as f64 } else { i as f64 - N as f64 };
        let mut draws = 0;
        let mut gauss = || {
            draws += 1;
            let (a, b) = (chance(seed, 2 * draws), chance(seed, 2 * draws + 1));
            let (r, phi) = ((-2.0 * (1.0 - a).ln()).sqrt(), std::f64::consts::TAU * b);
            [r * phi.cos(), r * phi.sin()]
        };
        for index in 0..N * N * N {
            let k = dvec3(signed(index % N), signed(index / N % N), signed(index / (N * N)));
            let m = k.length();
            let x = (m * WAVE / N as f64).max(1e-9).log(4.0);
            if x.abs() >= 1.0 {
                continue;
            }
            let window = (std::f64::consts::FRAC_PI_2 * x).cos().powi(2);
            // What reading between the points will take from the wave is given to it beforehand
            let sinc = |v: f64| if v == 0.0 { 1.0 } else { (std::f64::consts::PI * v / N as f64).sin() / (std::f64::consts::PI * v / N as f64) };
            let kept = (sinc(k.x) * sinc(k.y) * sinc(k.z)).powi(2);
            let size = (m.powf(-5.0 / 3.0 - 2.0) * window).sqrt();
            let [a, b, c] = [gauss(), gauss(), gauss()];
            for part in 0..2 {
                let v = dvec3(a[part], b[part], c[part]);
                let across = (v - k * (v.dot(k) / (m * m))) * size;
                energy += across.length_squared();
                for (wave, value) in waves.iter_mut().zip(across.to_array()) {
                    wave[index][part] = (value / kept) as f32;
                }
            }
        }
        let scale = (3.0 / energy).sqrt() * std::f64::consts::SQRT_2; // Each of the two parts holds half of the energy
        let mut boxes = [vec![[0f32; 4]; N * N * N], vec![[0f32; 4]; N * N * N]];
        for (c, wave) in waves.iter_mut().enumerate() {
            transform(wave);
            for (index, value) in wave.iter().enumerate() {
                boxes[0][index][c] = value[0] * scale as f32;
                boxes[1][index][c] = value[1] * scale as f32;
            }
        }
        Self { boxes, carried: [DVec3::ZERO; BANDS], offsets: [DVec3::ZERO; BANDS], churn: [0.0; BANDS], spectra: Spectra::new() }
    }

    /// Other places in the same box: another day's gusts.
    pub fn begin(&mut self, seed: u64) {
        self.offsets = std::array::from_fn(|b| dvec3(chance(seed, 3 * b as u64), chance(seed, 3 * b as u64 + 1), chance(seed, 3 * b as u64 + 2)) * 1e4);
    }

    /// The eddies of one copy: each component of rms 1.
    #[inline]
    pub fn band(&self, band: usize, p: DVec3, t: f64) -> DVec3 {
        let per_metre = PER_METRE[band];
        let q = (p - self.carried[band] * t) * per_metre + self.offsets[band];
        let apart = dvec3(0.36, 0.48, 0.8) * (0.5 * self.churn[band] * t * per_metre);
        let (a, b) = (self.sample(0, q + apart), self.sample(1, q - apart));
        let s = std::f32::consts::FRAC_1_SQRT_2;
        dvec3(((a[0] + b[0]) * s) as f64, ((a[1] + b[1]) * s) as f64, ((a[2] + b[2]) * s) as f64)
    }

    #[inline]
    fn sample(&self, which: usize, q: DVec3) -> [f32; 4] {
        let q = q + DVec3::splat(FAR); // Not below 0, where cutting off the fraction would not be the floor
        let low = [q.x as i64, q.y as i64, q.z as i64];
        let f = dvec3(q.x - low[0] as f64, q.y - low[1] as f64, q.z - low[2] as f64).as_vec3();
        let [x, y, z] = low.map(|v| v as usize & (N - 1));
        let (x1, y1, z1) = ((x + 1) & (N - 1), (y + 1) & (N - 1), (z + 1) & (N - 1));
        let values: &[[f32; 4]; N * N * N] = self.boxes[which].as_slice().try_into().unwrap_or_else(|_| unreachable!());
        let row = |y: usize, z: usize| {
            let at = (z * N + y) * N;
            let (a, b) = (&values[at + x], &values[at + x1]);
            std::array::from_fn::<f32, 4, _>(|c| a[c] + f.x * (b[c] - a[c]))
        };
        let mix = |a: [f32; 4], b: [f32; 4], s: f32| std::array::from_fn::<f32, 4, _>(|c| a[c] + s * (b[c] - a[c]));
        mix(mix(row(y, z), row(y1, z), f.y), mix(row(y, z1), row(y1, z1), f.y), f.z)
    }
}

/// The Fourier transform of a box along all three axes, in place.
fn transform(values: &mut [[f32; 2]]) {
    let turns: Vec<[f32; 2]> = (0..N / 2).map(|i| (std::f64::consts::TAU * i as f64 / N as f64).sin_cos()).map(|(s, c)| [c as f32, s as f32]).collect();
    let bits = N.trailing_zeros();
    // Lines of eight side by side, for the cache's sake and the vector unit's
    const SIDE: usize = 8;
    let mut line = [[[0f32; SIDE]; 2]; N];
    for stride in [1, N, N * N] {
        let starts: Vec<usize> = (0..N * N * N).filter(|i| i / stride % N == 0).collect();
        for group in starts.as_chunks::<SIDE>().0 {
            for i in 0..N {
                let to = &mut line[(i as u32).reverse_bits() as usize >> (32 - bits)];
                for (s, start) in group.iter().enumerate() {
                    [to[0][s], to[1][s]] = values[start + i * stride];
                }
            }
            let mut half = 1;
            while half < N {
                for block in (0..N).step_by(2 * half) {
                    for i in 0..half {
                        let [c, s] = turns[i * (N / 2 / half)];
                        let (low, high) = line.split_at_mut(block + i + half);
                        let (a, b) = (&mut low[block + i], &mut high[0]);
                        for l in 0..SIDE {
                            let (re, im) = (b[0][l] * c - b[1][l] * s, b[0][l] * s + b[1][l] * c);
                            (b[0][l], b[1][l]) = (a[0][l] - re, a[1][l] - im);
                            a[0][l] += re;
                            a[1][l] += im;
                        }
                    }
                }
                half *= 2;
            }
            for (i, from) in line.iter().enumerate() {
                for (s, start) in group.iter().enumerate() {
                    values[start + i * stride] = [from[0][s], from[1][s]];
                }
            }
        }
    }
}

/// The energy of a copy by the logarithm of a length over its wavelength (`Turbulence::strengths` has the sources). In Kaimal's surface layer, over u*^2, by
/// the height: along the wind, across it, up. Under the sun, over w*^2: up, by the height; sideways, by the mixed layer's depth. Then the same for the
/// largest copy, with all that is larger.
struct Spectra {
    table: Vec<[f64; 2 * KINDS]>,
}

const KINDS: usize = 5;
const TABLE_FROM: f64 = -12.0;
const TABLE_STEP: f64 = 0.1;

impl Spectra {
    fn new() -> Self {
        let kind = |x: f64, a: f64, b: f64| a * x / (1.0 + b * x).powf(5.0 / 3.0);
        let energy = |x: f64| [kind(x, 40.4, 9.42), kind(x, 8.31, 3.56), 3.43 * x.powf(1.881) / (1.0 + 3.90 * x.powf(2.548)), kind(x, 8.2, 6.75), kind(x, 0.34, 1.09)];
        let row = |x: f64| {
            let larger = [0, 1, 2, 3].map(|k| energy(x / 4f64.powi(k)));
            std::array::from_fn(|c| if c < KINDS { larger[0][c] } else { larger.iter().map(|e| e[c - KINDS]).sum() })
        };
        Self { table: (0..240).map(|i| row((TABLE_FROM + i as f64 * TABLE_STEP).exp())).collect() }
    }

    #[inline]
    fn at(&self, log: f64, largest: bool) -> [f64; KINDS] {
        let u = ((log - TABLE_FROM) / TABLE_STEP).clamp(0.0, 238.0);
        let (i, f, c0) = (u as usize, u.fract(), KINDS * largest as usize);
        let (a, b) = (&self.table[i], &self.table[i + 1]);
        std::array::from_fn(|c| a[c0 + c] + f * (b[c0 + c] - a[c0 + c]))
    }
}

impl Turbulence {
    /// How strong each copy is at a place: the rms along the wind, across it and up [m/s].
    ///
    /// The wind's part: the spectra of Kaimal et al. (1972) over flat Kansas, which go by height over wavelength. The rms of a copy whose eddies have the
    /// wavelength L is sqrt(a x / (1 + b x)^(5/3)) u*, x = height / L (upward: a x^p / (1 + b x^(p + 2/3))); a, b and p are the least squares fit of the sum of the
    /// copies' one-dimensional spectra to Kaimal's (`wind_check.py` shows it). What is larger than the largest copy is in that one.
    ///
    /// The sun's part: the plumes and eddies of a mixed layer without wind, but for the thermals themselves. Up and down their energy is 1.4
    /// (z/zi)^(2/3) (1 - 0.8 z/zi)^2 w*^2 (Lenschow et al. 1980 measured 1.8, of which the thermals are the rest), most of it in waves some eight
    /// times as long as high; sideways 0.36 w*^2 at all heights (Kaimal et al. 1976), most of it in waves of the layer's depth and more. Both
    /// end in the inertial range of a dissipation of 0.5 w*^3 / zi, by which their two constants follow.
    pub fn strengths(&self, height: f64, friction: f64, wake: (f64, f64), w_star: f64, rising: f64, day: &Day) -> [[f64; 3]; BANDS] {
        // Stable air holds the eddies small; above the surface layer they grow no more, and fade toward the top of what the wind stirs
        let stirred = (0.25 * friction / 1.06e-4).clamp(40.0, 1200.0); // Coriolis' parameter at 47 N
        let h = height.max(0.05);
        let size = h / (1.0 + 4.0 * h * day.inverse_obukhov.max(0.0)) / (1.0 + h / 150.0);
        let own = friction * (1.0 - h / stirred).max(0.0);
        let deep = h / day.mixed_depth.max(1.0);
        let sun = w_star * (1.0 + 0.25 * rising) * (6.0 * (1.1 - deep)).clamp(0.0, 1.0);
        let (sun_up, sun_flat) = (sun * deep.cbrt() * (1.0 - 0.8 * deep).max(0.0), sun);
        // The grass stills the lowest metre
        let held = (h / MEADOW).ln_1p() / (1.0 / MEADOW).ln_1p();
        let free = if held < 1.0 { held * held } else { 1.0 };
        let (log, log_height, log_depth) = (size.ln(), h.ln(), day.mixed_depth.max(1.0).ln());
        std::array::from_fn(|band| {
            let (step, largest) = (LOG_WAVELENGTH + band as f64 * 4f64.ln(), band == BANDS - 1);
            let [along, across, up, ..] = self.spectra.at(log - step, largest);
            let (plumes, wide) = if sun > 0.0 { (self.spectra.at(log_height - step, largest)[3], self.spectra.at(log_depth - step, largest)[4]) } else { (0.0, 0.0) };
            let (plumes, wide) = (sun_up * sun_up * plumes, sun_flat * sun_flat * wide);
            let behind = if wake.0 > 0.0 { wake.0.powi(2) * 0.5 * (-0.5 * (wavelength(band) / wake.1).ln().powi(2)).exp() } else { 0.0 };
            [own * own * along + wide + behind, own * own * across + wide + behind, own * own * up + plumes + behind].map(|v| (v * free).sqrt())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_box_is_random_even_and_free_of_divergence() {
        let begin = std::time::Instant::now();
        let turbulence = Turbulence::new(7);
        println!("made in {:.0} ms", begin.elapsed().as_secs_f64() * 1e3);
        let n = (N * N * N) as f32;
        for values in &turbulence.boxes {
            for c in 0..3 {
                let (mean, square) = values.iter().fold((0.0, 0.0), |(m, s), v| (m + v[c] / n, s + v[c] * v[c] / n));
                assert!(mean.abs() < 0.01 && (0.9..1.3).contains(&square), "{mean} {square}"); // Over 1: what reading between the points takes
            }
            // Central differences of the divergence against those of one gradient, at the points
            let at = |x: usize, y: usize, z: usize| values[((z % N) * N + y % N) * N + x % N];
            let (mut divergence, mut gradient) = (0.0, 0.0);
            for i in 0..N * N * N {
                let (x, y, z) = (i % N + N, i / N % N + N, i / (N * N) + N);
                let d = [at(x + 1, y, z)[0] - at(x - 1, y, z)[0], at(x, y + 1, z)[1] - at(x, y - 1, z)[1], at(x, y, z + 1)[2] - at(x, y, z - 1)[2]];
                divergence += (d[0] + d[1] + d[2]).powi(2);
                gradient += d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            }
            assert!(divergence / gradient < 0.06, "{}", divergence / gradient);
        }
    }
}
