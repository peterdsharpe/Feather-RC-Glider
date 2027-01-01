//! Trees grown by rule: Norway spruces with their hanging branchlets, larches, sycamore maples and green alders, each at three levels of
//! detail; and the sprays of needles and leaves that their cards show, as meshes to be drawn into textures once (trees.rs).
//! Measures from forestry's tables and photographs of subalpine spruces: a crown almost to the ground, a tenth to an eighth as wide as high.

use std::f32::consts::{PI, TAU};

use glam::{vec3, Vec3};

/// As the vertex of shaders/trees.wgsl. The unsigned and signed bytes stand for 0 to 1 and -1 to 1.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub p: [f32; 3],
    /// Of the card or the bark; and how open to the sky it is.
    n: [i8; 4],
    /// Along the card, from its stem; and how much it swings.
    along: [i8; 4],
    /// Out of the crown: what a whole bough's leaves face; and how much lighter or darker this card is.
    puff: [i8; 4],
    uv: [u16; 2],
    /// The spray's layer (shaders/trees.wgsl), when it swings, spare.
    what: [u8; 4],
}

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// Layers of the sprays, and beyond them the barks.
pub const SPRAYS: usize = 8;
const SPRUCE: u8 = 0; // A branchlet; the next layer has a whole branch
const MAPLE: u8 = 2;
const LARCH: u8 = 4;
const ALDER: u8 = 6;
const BARK: u8 = 8; // Of conifers; the next is of maples

/// A spray's width over its length in its picture.
pub const SPRAY_WIDE: [f32; SPRAYS] = [0.62, 0.56, 1.0, 1.0, 0.62, 0.56, 1.0, 1.0];

struct Dice(u32);
impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747796405).wrapping_add(2891336453);
        let v = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277803737);
        ((v >> 22) ^ v) as f32 / u32::MAX as f32
    }
    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.roll()
    }
}

fn round(turn: f32, up: f32) -> Vec3 {
    vec3(turn.cos() * up.cos(), turn.sin() * up.cos(), up.sin())
}
fn bytes(v: Vec3, w: f32) -> [i8; 4] {
    let v = v.normalize_or(Vec3::Z);
    [v.x, v.y, v.z, w].map(|x| (x.clamp(-1.0, 1.0) * 127.0).round() as i8)
}

/// What all vertices of a card share.
struct Look {
    layer: u8,
    open: f32,
    swing: f32,
    puff: Vec3,
    shade: f32,
    phase: f32,
}

impl Mesh {
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, p: Vec3, n: Vec3, along: Vec3, uv: [f32; 2], open: f32, swing: f32, l: &Look) {
        self.vertices.push(Vertex {
            p: p.to_array(),
            n: bytes(n, open),
            along: bytes(along, swing),
            puff: bytes(l.puff, l.shade),
            uv: uv.map(|v| (v.clamp(0.0, 1.0) * 65535.0) as u16),
            what: [l.layer, (l.phase * 255.0) as u8, 0, 0],
        });
    }

    /// Puts what is outermost, as its openness tells, first: from every side it is drawn before most of what it hides.
    fn outside_in(&mut self) {
        let mut quads: Vec<[u32; 6]> = self.indices.as_chunks().0.to_vec();
        quads.sort_by_key(|q| std::cmp::Reverse(self.vertices[q[5] as usize].n[3]));
        self.indices = quads.concat();
    }

    /// A spray's card along a line of points, `half` as wide to each side at its middle; `fold`: how far the edges hang below the middle [m].
    fn card(&mut self, line: &[Vec3], side: Vec3, fold: Vec3, l: &Look, inner: f32) {
        let columns: &[f32] = if fold == Vec3::ZERO { &[-1.0, 1.0] } else { &[-1.0, 0.0, 1.0] };
        let (rows, k) = (line.len(), columns.len());
        let first = self.vertices.len() as u32;
        for (i, &p) in line.iter().enumerate() {
            let t = i as f32 / (rows - 1) as f32;
            let along = (line[(i + 1).min(rows - 1)] - line[i.max(1) - 1]).normalize_or(Vec3::Z);
            for &c in columns {
                let edge = side + fold * c.signum() * if c == 0.0 { 0.0 } else { 1.0 };
                let across = if c == 0.0 { side } else { edge };
                let n = across.cross(along);
                self.push(p + side * c + fold * c.abs(), n, along, [0.5 + 0.5 * c, t], l.open * (inner + (1.0 - inner) * t), l.swing * (0.4 + 0.6 * t), l);
            }
        }
        for i in 0..rows as u32 - 1 {
            for j in 0..k as u32 - 1 {
                let a = first + i * k as u32 + j;
                let b = a + k as u32;
                self.indices.extend([a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }

    /// A trunk, a limb or a twig: a tube along points with radii.
    fn tube(&mut self, line: &[(Vec3, f32)], sides: usize, layer: u8, open: f32, swing: (f32, f32)) {
        let first = self.vertices.len() as u32;
        let mut run = 0.0;
        for (i, &(p, r)) in line.iter().enumerate() {
            let along = (line[(i + 1).min(line.len() - 1)].0 - line[i.max(1) - 1].0).normalize_or(Vec3::Z);
            let x = along.cross(if along.x.abs() > 0.9 { Vec3::Y } else { Vec3::X }).normalize();
            let y = along.cross(x);
            if i > 0 {
                run += (p - line[i - 1].0).length();
            }
            for k in 0..=sides {
                let a = TAU * k as f32 / sides as f32;
                let n = x * a.cos() + y * a.sin();
                let t = i as f32 / (line.len() - 1) as f32;
                let l = Look { layer, open, swing: 0.0, puff: n, shade: 0.0, phase: 0.0 };
                // Bark's uv: once round, and metres / 16
                self.push(p + n * r, n, along, [k as f32 / sides as f32, run / 16.0], open, swing.0 + (swing.1 - swing.0) * t, &l);
            }
        }
        let k = sides as u32 + 1;
        for i in 0..line.len() as u32 - 1 {
            for j in 0..sides as u32 {
                let a = first + i * k + j;
                self.indices.extend([a, a + 1, a + k + 1, a, a + k + 1, a + k]);
            }
        }
    }
}

pub struct Tree {
    /// [m]
    pub height: f32,
    pub radius: f32,
    /// Near to far.
    pub levels: [Mesh; 2],
}

struct Conifer {
    height: f32,
    radius: f32,
    seed: u32,
    layer: u8,
    /// Whorls a metre, how far the branchlets hang [0 to 1], how far the branches rise at the bottom of the crown [rad], where the living crown begins.
    whorls: f32,
    hang: f32,
    rise: f32,
    base: f32,
    /// How much less it has on one side; how much higher it was before the storm broke its top (1: it did not).
    lee: f32,
    whole: f32,
    /// How soon the crown has its full width: 1 at its foot, a cone; 3 at a third of the way down, a column. And how uneven its outline is [0 to 1].
    column: f32,
    ragged: f32,
}

fn conifer(c: &Conifer) -> Tree {
    let mut levels = <[Mesh; 2]>::default();
    let mut d = Dice(c.seed * 7919 + 13);
    let (h, r) = (c.height, c.radius);
    let bow = round(d.roll() * TAU, 0.0) * h * 0.006;
    let middle = |z: f32| bow * (PI * z / h).sin();
    let trunk = |z: f32| 0.012 * h * (1.0 - 0.97 * (z / h).max(0.0)).powf(0.9) * (1.0 + 0.5 * (-z.max(0.0) / 0.5).exp()) + 0.004;
    for (m, (rows, sides)) in levels.iter_mut().zip([(16, 9), (7, 5)]) {
        let line: Vec<_> = (0..=rows).map(|i| -1.0 + (h + 0.9) * (i as f32 / rows as f32).powf(1.2)).map(|z| (middle(z), trunk(z))).collect();
        m.tube(&line, sides, BARK, 0.35, (0.0, 0.0));
    }
    let mut z = h - 0.12;
    let mut turn = d.roll() * TAU;
    let mut ring = 0;
    // One side of a tree has less than the other: its neighbor's shade, the wind
    let lee = d.roll() * TAU;
    // Where others stood close, or snow and stones have broken it, its boughs are short; between those a few reach far out
    let gaps: Vec<_> = (0..(c.ragged * h * 0.9) as usize).map(|_| (d.between(0.12, 0.92) * h, d.roll() * TAU, d.between(0.03, 0.09) * h, d.between(0.5, 1.2))).collect();
    let mut tier = 1.0;
    while z > c.base * h {
        let x = (h * c.whole - z) / (h * (c.whole - c.base)); // 0 at the top, 1 at the crown's foot
        let count = if ring % 2 == 0 { 5 + (d.roll() * 2.0) as usize } else { 3 + (d.roll() * 2.0) as usize };
        // A year's whorl is stronger or weaker than the last: the outline goes in steps
        tier = 0.45 * tier + 0.55 * (1.0 + c.ragged * d.between(-0.75, 0.55));
        for i in 0..count {
            let a = turn + TAU * (i as f32 + d.between(-0.25, 0.25)) / count as f32;
            let reach = (c.column * x).min(1.0).powf(0.8) * (1.0 - 0.18 * ((x - 0.75) / 0.25).max(0.0)) + 0.035;
            let mut long = r * reach * d.between(0.72, 1.12) * (1.0 - c.lee * (a - lee).cos());
            if ring % 2 == 1 {
                long *= d.between(0.45, 0.8);
            }
            if x > 0.12 {
                long *= tier;
                for &(at, around, tall, wide) in &gaps {
                    let off = ((a - around + PI).rem_euclid(TAU) - PI) / wide;
                    long *= 1.0 - 0.6 * (-((z - at) / tall).powi(2) - off * off).exp();
                }
                if d.roll() < 0.10 * c.ragged {
                    long *= 1.35;
                }
            }
            if d.roll() < 0.05 {
                long *= 0.4; // Broken by snow
            }
            let long = long.max(0.12);
            let up = 0.75 * (1.0 - x).powf(2.0) + c.rise * x.sqrt() + d.between(-0.09, 0.09);
            let sag = (0.55 * c.hang + 0.1) * x.sqrt();
            // The branch: down by its weight, its tip up to the light
            let foot = middle(z) + Vec3::Z * z + round(a, 0.0) * trunk(z) * 0.5;
            let mut line = [(foot, 0.0f32); 6];
            for k in 1..6 {
                let t = k as f32 / 5.0;
                let e = up - sag * (1.9 * t - 1.5 * t * t);
                line[k] = (line[k - 1].0 + round(a, e) * long / 5.0, t);
            }
            let at = |t: f32| {
                let s = (t * 5.0).min(4.999);
                line[s as usize].0.lerp(line[s as usize + 1].0, s.fract())
            };
            let side = round(a + PI / 2.0, 0.0);
            let out = |p: Vec3| (vec3(p.x, p.y, 0.0) / r * 1.2 + Vec3::Z * (0.25 + 0.5 * (1.0 - x))).normalize();
            let shade = d.between(-0.5, 0.5);
            let phase = d.roll();
            // Inside the crown it is dark, and under its skirts darker
            let open = |t: f32| (0.5 + 0.5 * (t * reach / reach.max(0.4)).powf(1.2)) * (1.0 - 0.2 * x);
            let twig: Vec<_> = (0..6).step_by(1).map(|k| (line[k].0, 0.0035 + 0.0085 * long * (1.0 - k as f32 / 5.0))).collect();
            levels[0].tube(&twig, 3, BARK, 0.3, (0.0, 0.7));
            let pairs = ((long - 0.1) / 0.17).ceil().max(1.0) as usize;
            for k in 0..pairs {
                for s in [-1.0, 1.0] {
                    let t = (0.10 + 0.90 * (k as f32 + 0.5 + 0.35 * s) / pairs as f32).min(0.99);
                    let l = (0.40 * long * (1.0 - t) + 0.24 + 0.25 * c.hang * x).min(1.0) * d.between(0.7, 1.25);
                    let hang = (c.hang * (1.15 - 0.75 * t) * x.sqrt() + d.between(-0.1, 0.15)).max(0.0);
                    let ahead = at((t + 0.1).min(1.0)) - at((t - 0.1).max(0.0));
                    let dir = (ahead.normalize_or(round(a, 0.0)) * d.between(0.6, 0.9) + side * s).normalize();
                    let end = (dir * (1.0 - 0.8 * hang).max(0.1) - Vec3::Z * hang * 1.5).normalize();
                    let p = at(t);
                    let line = [p, p + (dir + end).normalize() * l * 0.5, p + (dir + end).normalize() * l * 0.5 + (end - Vec3::Z * 0.2 * hang).normalize() * l * 0.5];
                    // Rolled about its own line, so that a branch is a thick brush from the side too
                    let flat = dir.cross(Vec3::Z).normalize_or(side);
                    let roll = (0.35 + 0.75 * d.roll()) * if d.roll() < 0.5 { -1.0 } else { 1.0 };
                    let across = (flat * roll.cos() + dir.cross(flat) * roll.sin()).normalize();
                    let look = Look { layer: c.layer, open: open(t), swing: 0.25 + 0.75 * t, puff: out(p + end * l), shade: shade * 0.6 + d.between(-0.4, 0.4), phase };
                    let half = across * l * SPRAY_WIDE[c.layer as usize] * 0.5;
                    // From afar one of six, larger, each a branch with twigs of its own
                    if (2 * k + usize::from(s > 0.0) + i) % 6 == 0 {
                        let look = Look { layer: c.layer + 1, ..look };
                        levels[1].card(&[line[0], line[2] + (line[2] - line[0]) * 0.8], half * 2.2, Vec3::ZERO, &look, 0.75);
                    }
                    if l > 0.4 { levels[0].card(&line, half, Vec3::ZERO, &look, 0.75) } else { levels[0].card(&[line[0], line[2]], half, Vec3::ZERO, &look, 0.75) }
                }
            }
            let p = at(0.88);
            let tip = (at(1.0) - at(0.8)).normalize_or(round(a, 0.3));
            let look = Look { layer: c.layer, open: open(1.0), swing: 1.0, puff: out(p), shade: shade + 0.3, phase };
            let l = (0.25 * long).clamp(0.18, 0.5);
            for m in &mut levels {
                m.card(&[p, p + tip * l], side * l * 0.31, Vec3::ZERO, &look, 0.9);
            }
        }
        turn += 2.1;
        ring += 1;
        z -= 0.5 / c.whorls * d.between(0.8, 1.2) * (0.55 + 0.45 * (x * 3.0).min(1.0));
    }
    // Below, the dead branches of its youth
    let mut z = c.base * h;
    while z > 0.05 * h && c.base > 0.1 {
        let (a, long) = (d.roll() * TAU, r * d.between(0.15, 0.5));
        let foot = middle(z) + Vec3::Z * z;
        let line = [(foot, 0.018), (foot + round(a, -0.15) * long * 0.6, 0.011), (foot + round(a + 0.15, -0.45) * long, 0.004)];
        levels[0].tube(&line, 3, BARK, 0.3, (0.0, 0.5));
        levels[1].tube(&[line[0], line[2]], 3, BARK, 0.3, (0.0, 0.5));
        z -= d.between(0.12, 0.4);
    }
    // The leader
    for m in levels.iter_mut().filter(|_| c.whole == 1.0) {
        for k in 0..2 {
            let side = round(PI / 2.0 * k as f32, 0.0) * 0.13;
            let p = Vec3::Z * (h - 0.45);
            m.card(&[p, p + Vec3::Z * 0.5], side, Vec3::ZERO, &Look { layer: c.layer, open: 1.0, swing: 0.5, puff: Vec3::Z, shade: 0.3, phase: 0.0 }, 1.0);
        }
    }
    levels.iter_mut().for_each(Mesh::outside_in);
    Tree { height: h, radius: r, levels }
}

struct Broadleaf {
    height: f32,
    radius: f32,
    seed: u32,
    layer: u8,
    /// Stems from the ground; boughs; where the crown begins; length of a spray [m].
    stems: usize,
    boughs: usize,
    base: f32,
    spray: f32,
}

fn broadleaf(b: &Broadleaf) -> Tree {
    let mut levels = <[Mesh; 2]>::default();
    let mut d = Dice(b.seed * 104729 + 5);
    let (h, r) = (b.height, b.radius);
    let foot = |i: usize| if b.stems == 1 { Vec3::ZERO } else { round(TAU * i as f32 / b.stems as f32, 0.0) * 0.12 * r };
    let thick = 0.016 * h + 0.01;
    // The crown is made of boughs: lumps of leaves at the ends of limbs, over an egg
    let mut lumps = vec![];
    for i in 0..b.boughs {
        let t = (i as f32 + 0.5) / b.boughs as f32;
        let a = i as f32 * 2.39996 + d.between(-0.3, 0.3);
        let lift = 1.0 - 1.25 * t; // From the top down
        let across = (1.0 - (lift * 0.92).powi(2)).max(0.0).sqrt();
        let size = r * d.between(0.20, 0.46) * if i == 0 { 1.1 } else { 1.0 };
        let center = vec3(0.0, 0.0, h * (b.base + 1.0) / 2.0) + vec3(a.cos() * across * (r - size * 0.75), a.sin() * across * (r - size * 0.75), lift * (h * (1.0 - b.base) / 2.0 - size * 0.6));
        lumps.push((center, size));
    }
    if b.stems == 1 {
        for (m, (rows, sides)) in levels.iter_mut().zip([(10, 10), (5, 6)]) {
            let line: Vec<_> = (0..=rows).map(|i| i as f32 / rows as f32).map(|t| (vec3((t * 5.0).sin() * 0.012 * h, (t * 4.0).cos() * 0.01 * h, -1.0 + t * (0.8 * h + 1.0)), thick * (1.0 - 0.8 * t) * (1.0 + 0.6 * (-(t * h - 1.0).max(0.0) / 0.5).exp()))).collect();
            m.tube(&line, sides, BARK + 1, 0.4, (0.0, 0.0));
        }
    }
    for (i, &(center, size)) in lumps.iter().enumerate() {
        let start = if b.stems == 1 { Vec3::Z * (center.z * 0.72 - size * 0.3).clamp(0.2 * h, 0.75 * h) } else { foot(i % b.stems) - Vec3::Z * 0.3 };
        let bend = vec3(0.0, 0.0, -0.12 * (center - start).length());
        let limb = |t: f32| start.lerp(center, t) + bend * (PI * t).sin();
        let line: Vec<_> = (0..=5).map(|k| k as f32 / 5.0).map(|t| (limb(t), thick * (0.42 - 0.34 * t) * if b.stems == 1 { 1.0 } else { 1.6 })).collect();
        levels[0].tube(&line, 6, BARK + 1, 0.35, (0.0, 0.3));
        levels[1].tube(&[line[0], line[2], line[5]], 4, BARK + 1, 0.35, (0.0, 0.3));
        for k in 0..9 {
            let p = limb(0.35 + 0.65 * k as f32 / 8.0);
            let e = center + round(k as f32 * 2.39996, d.between(-0.6, 1.0)) * size * 0.8;
            levels[0].tube(&[(p, thick * 0.1), (p.lerp(e, 0.5) + Vec3::Z * 0.05 * size, thick * 0.06), (e, 0.006)], 3, BARK + 1, 0.3, (0.2, 0.7));
        }
        let shade = d.between(-0.5, 0.5);
        // Leaves lie over a lump like tiles, facing the light; how many: by the area they must hide
        for (level, spray, layer) in [(0, b.spray, b.layer), (1, b.spray * 1.9, b.layer + 1)] {
            let spray = spray.min(size * 1.1);
            let count = ([4.4, 4.6][level] * 4.0 * PI * size * size / (spray * spray)).clamp(10.0, 700.0) as usize;
            for k in 0..count {
                let u = round(k as f32 * 2.39996, (1.0 - 1.85 * (k as f32 + 0.5) / count as f32).asin());
                let deep = d.between(0.55, 1.22) * (1.0 + 0.16 * (3.0 * u.x + 7.0 * u.y + i as f32).sin() * (5.0 * u.z).cos());
                let p = center + u * size * deep;
                let whole = ((p - vec3(0.0, 0.0, h * (b.base + 1.0) / 2.0)) * vec3(1.0 / r, 1.0 / r, 2.0 / (h * (1.0 - b.base)))).length();
                let swirl = vec3(d.between(-1.0, 1.0), d.between(-1.0, 1.0), d.between(-1.0, 0.3));
                let n = (u + swirl * [0.85, 0.55][level] + Vec3::Z * 0.55).normalize();
                let along = (n.cross(swirl.cross(n)) + (Vec3::Z * -0.5 + u) * 0.6).normalize();
                let along = (along - n * along.dot(n)).normalize();
                let side = along.cross(n) * spray * 0.5;
                let look = Look {
                    layer,
                    open: (0.16 + 0.84 * (whole - 0.25).clamp(0.0, 0.75) / 0.75) * (0.68 + 0.32 * u.z) * (0.45 + 0.55 * deep),
                    swing: 0.5 + 0.5 * deep,
                    puff: u + Vec3::Z * 0.25,
                    shade: shade + d.between(-0.5, 0.5),
                    phase: d.roll(),
                };
                let q = p - along * spray * 0.5;
                if level == 0 {
                    let droop = -Vec3::Z * 0.10 * spray;
                    levels[level].card(&[q, p + along * 0.05 * spray, p + along * spray * 0.5 + droop], side, if b.stems == 1 { Vec3::ZERO } else { n * -0.16 * spray }, &look, 0.9);
                } else {
                    levels[level].card(&[q, p + along * spray * 0.5], side, Vec3::ZERO, &look, 0.9);
                }
            }
        }
    }
    levels.iter_mut().for_each(Mesh::outside_in);
    Tree { height: h, radius: r, levels }
}

/// The trees that stand for all, as shaders/trees.wgsl chooses among them by kind and height.
pub fn trees() -> Vec<Tree> {
    let spruce = |height, radius, seed, hang, base, column, ragged| conifer(&Conifer { height, radius, seed, layer: SPRUCE, whorls: if height > 12.0 { 1.7 } else { 2.9 }, hang, rise: -0.22, base, lee: 0.17, whole: 1.0, column, ragged });
    vec![
        spruce(29.0, 3.1, 1, 0.95, 0.05, 2.3, 0.7),
        spruce(26.0, 2.9, 2, 0.75, 0.10, 1.5, 0.5),
        spruce(18.0, 2.6, 3, 0.7, 0.03, 1.5, 0.55),
        spruce(16.0, 2.0, 4, 0.45, 0.05, 2.4, 0.6),
        spruce(9.0, 1.8, 5, 0.35, 0.02, 1.4, 0.45),
        spruce(4.0, 1.0, 6, 0.15, 0.015, 1.3, 0.3),
        broadleaf(&Broadleaf { height: 17.0, radius: 5.6, seed: 7, layer: MAPLE, stems: 1, boughs: 34, base: 0.14, spray: 0.62 }),
        broadleaf(&Broadleaf { height: 13.0, radius: 4.0, seed: 8, layer: MAPLE, stems: 1, boughs: 27, base: 0.16, spray: 0.55 }),
        broadleaf(&Broadleaf { height: 7.5, radius: 2.3, seed: 9, layer: MAPLE, stems: 1, boughs: 19, base: 0.14, spray: 0.45 }),
        conifer(&Conifer { height: 23.0, radius: 3.0, seed: 10, layer: LARCH, whorls: 1.1, hang: 0.45, rise: 0.05, base: 0.16, lee: 0.2, whole: 1.0, column: 1.75, ragged: 0.5 }),
        broadleaf(&Broadleaf { height: 2.6, radius: 1.7, seed: 11, layer: ALDER, stems: 6, boughs: 9, base: 0.12, spray: 0.34 }),
        broadleaf(&Broadleaf { height: 1.7, radius: 1.3, seed: 12, layer: ALDER, stems: 5, boughs: 7, base: 0.10, spray: 0.30 }),
        // One that the storm has had, and one that grew up in the shade of others
        conifer(&Conifer { height: 25.0, radius: 2.9, seed: 13, layer: SPRUCE, whorls: 1.5, hang: 0.9, rise: -0.25, base: 0.20, lee: 0.36, whole: 1.14, column: 2.0, ragged: 0.9 }),
        conifer(&Conifer { height: 17.0, radius: 1.7, seed: 14, layer: SPRUCE, whorls: 1.4, hang: 0.6, rise: -0.2, base: 0.26, lee: 0.40, whole: 1.0, column: 2.8, ragged: 0.9 }),
    ]
}

// ---- The sprays: what a card's picture shows, x from -1 to 1 across, y from -1 at the stem to 1, z toward the viewer

/// Place, normal, albedo (linear) and how much light comes through.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Dab {
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub color: [f32; 4],
}

#[derive(Default)]
struct Drawing {
    dabs: Vec<Dab>,
    dice: u32,
}

impl Drawing {
    fn triangle(&mut self, p: [Vec3; 3], n: [Vec3; 3], c: [Vec3; 3], through: f32) {
        for k in 0..3 {
            self.dabs.push(Dab { p: p[k].to_array(), n: n[k].normalize_or(Vec3::Z).to_array(), color: [c[k].x, c[k].y, c[k].z, through] });
        }
    }
    fn stroke(&mut self, a: Vec3, b: Vec3, wide: (f32, f32), color: Vec3) {
        let s = (b - a).cross(Vec3::Z).normalize_or(Vec3::X);
        let (n, m) = (Vec3::Z - s * 0.8, Vec3::Z + s * 0.8);
        self.triangle([a - s * wide.0, a + s * wide.0, b + s * wide.1], [n, m, m], [color; 3], 0.0);
        self.triangle([a - s * wide.0, b + s * wide.1, b - s * wide.1], [n, m, n], [color; 3], 0.0);
    }
    fn roll(&mut self) -> f32 {
        let mut d = Dice(self.dice);
        let v = d.roll();
        self.dice = d.0;
        v
    }

    /// A needled twig: `scale` picture units a metre. `long` needles [m], `step` between them along the twig [m].
    #[allow(clippy::too_many_arguments)]
    fn needles(&mut self, a: Vec3, b: Vec3, scale: f32, long: f32, thick: f32, step: f32, colors: (Vec3, Vec3)) {
        let along = (b - a).normalize_or(Vec3::Y);
        let side = along.cross(Vec3::Z).normalize_or(Vec3::X);
        self.stroke(a, b, (0.0022 * scale, 0.0012 * scale), vec3(0.11, 0.07, 0.04));
        let n = ((b - a).length() / scale / step) as usize;
        for i in 0..n {
            let t = (i as f32 + self.roll()) / n as f32;
            let turn = PI * (self.roll() * 1.3 - 0.15); // Round the upper side, and the edges
            let round = side * turn.cos() + Vec3::Z * turn.sin() * 0.7;
            let l = long * scale * (0.7 + 0.5 * self.roll()) * (1.0 - 0.45 * (t - 0.75).max(0.0) / 0.25);
            let root = a.lerp(b, t) + Vec3::Z * 0.001 * scale;
            let tip = root + (round + along * 0.75).normalize() * l;
            let w = (tip - root).cross(Vec3::Z).normalize_or(side) * thick * scale * 0.5;
            let c = colors.0.lerp(colors.1, (t * t * 0.7 + 0.5 * self.roll() - 0.1).clamp(0.0, 1.0)) * (0.75 + 0.25 * turn.sin());
            self.triangle([root - w, root + w, tip], [round + Vec3::Z * 0.6; 3], [c * 0.8, c * 0.8, c * 1.1], 0.35);
        }
    }

    /// A conifer's spray: an axis with side twigs, `long` [m]; `depth` 2 for a whole branch, whose twigs have twigs.
    #[allow(clippy::too_many_arguments)]
    fn spray(&mut self, a: Vec3, dir: Vec3, long: f32, scale: f32, depth: usize, needle: (f32, f32, f32), colors: (Vec3, Vec3)) {
        let b = a + dir * long * scale;
        let side = dir.cross(Vec3::Z).normalize_or(Vec3::X);
        if depth > 0 {
            self.stroke(a, b, (0.006 * scale * long.sqrt(), 0.002 * scale), vec3(0.10, 0.065, 0.04));
            let gap = if depth == 2 { 0.105 } else { 0.042 } * long.sqrt().max(0.5);
            let count = (long / gap) as usize;
            for i in 0..count {
                let t = (i as f32 + 0.6) / count as f32;
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                let shape = (1.0 - t).powf(0.75) * (0.45 + 0.55 * (t * 5.0).min(1.0));
                let l = long * (0.36 * shape + 0.035) * (0.8 + 0.4 * self.roll());
                let up = Vec3::Z * (0.12 * (self.roll() - 0.6));
                let angle = 0.95 + 0.3 * (self.roll() - 0.5);
                self.spray(a.lerp(b, t) + up * 0.05, (dir * angle.cos() + side * s * angle.sin() + up).normalize(), l, scale, depth - 1, needle, colors);
            }
        }
        self.needles(if depth > 0 { a.lerp(b, 0.25) } else { a }, b, scale, needle.0, needle.1, needle.2, colors);
    }

    /// A leaf by its outline over (0, 0) to (0, 1): half its points, from the stem to the tip.
    fn leaf(&mut self, at: Vec3, dir: Vec3, face: Vec3, size: f32, outline: &[[f32; 2]], color: Vec3) {
        let n = (face - dir * face.dot(dir)).normalize_or(Vec3::Z);
        let x = dir.cross(n);
        let put = |p: [f32; 2]| at + (x * p[0] + dir * p[1] - n * (0.35 * p[0] * p[0] + 0.12 * p[1] * p[1])) * size;
        let heart = put([0.0, 0.32]);
        for s in [-1.0, 1.0] {
            let turned = n + x * s * 0.3;
            for w in outline.windows(2) {
                let (p, q) = ([w[0][0] * s, w[0][1]], [w[1][0] * s, w[1][1]]);
                self.triangle([heart, put(p), put(q)], [n, turned + x * p[0], turned + x * q[0]], [color * 1.25, color, color * 0.95], 0.55);
            }
        }
        self.stroke(at - dir * size * 0.5, at + dir * size * 0.03, (size * 0.018, size * 0.018), vec3(0.16, 0.10, 0.05));
        self.stroke(at + n * 0.004, put([0.0, 0.85]) + n * 0.004, (size * 0.014, size * 0.006), color * 1.7);
    }

    /// Leaves on twigs all over a round spray.
    fn leaves(&mut self, count: usize, size: f32, outline: &[[f32; 2]], colors: (Vec3, Vec3)) {
        // Along seven twigs that fan out, so that the outline is ragged
        let twig = |k: usize| {
            let a = PI * (0.5 + 0.17 * (k as f32 - 3.0));
            let long = [1.35, 1.6, 1.45, 1.85, 1.5, 1.7, 1.3][k];
            vec3(0.0, -0.95, 0.0) + vec3(a.cos() * 0.62 * long, a.sin() * long, 0.0)
        };
        let foot = vec3(0.0, -1.0, -0.4);
        for k in 0..7 {
            self.stroke(foot, twig(k) * 0.95 - Vec3::Z * 0.3, (0.009, 0.004), vec3(0.09, 0.085, 0.045));
        }
        for i in 0..count {
            // From behind to the front
            let t = (i as f32 + 0.5) / count as f32;
            let end = twig(i % 7);
            let along = 0.22 + 0.72 * self.roll();
            let off = size * 0.55 * if self.roll() < 0.5 { -1.0 } else { 1.0 };
            let way = (end - foot.with_z(0.0)).normalize();
            let at = foot.with_z(0.0).lerp(end, along) + vec3(-way.y, way.x, 0.0) * off + Vec3::Z * (-0.45 + 0.9 * t);
            let at = at.clamp(Vec3::splat(-0.98 + size * 0.5), Vec3::splat(0.98 - size * 0.5));
            let b = way.y.atan2(way.x) + off.signum() * (0.5 + 0.7 * self.roll());
            let dir = vec3(b.cos(), b.sin(), -0.5 * self.roll()).normalize();
            let face = vec3(self.roll() - 0.5, self.roll() - 0.3, 1.1);
            let c = colors.0.lerp(colors.1, self.roll()) * (0.55 + 0.45 * t);
            let s = size * (0.65 + 0.5 * self.roll());
            self.leaf(at - dir * s * 0.4, dir, face, s, outline, c);
        }
    }
}

const MAPLE_LEAF: &[[f32; 2]] = &[[0.0, 0.0], [0.16, -0.06], [0.42, 0.02], [0.30, 0.16], [0.46, 0.26], [0.60, 0.52], [0.40, 0.50], [0.22, 0.52], [0.24, 0.72], [0.12, 0.84], [0.0, 1.0]];
const ALDER_LEAF: &[[f32; 2]] = &[[0.0, 0.0], [0.24, 0.10], [0.38, 0.32], [0.38, 0.55], [0.26, 0.80], [0.0, 1.0]];

/// Each layer's drawing; and the color between its leaves, for the edges of its mips.
pub fn sprays() -> Vec<(Vec<Dab>, Vec3)> {
    // Spruce needles reflect some 3, 5 and 2 % (dark green, bluish by their wax), July's new shoots twice that; larch and maple more
    let spruce = (vec3(0.023, 0.039, 0.017), vec3(0.054, 0.083, 0.027));
    let larch = (vec3(0.050, 0.092, 0.030), vec3(0.085, 0.140, 0.040));
    let maple = (vec3(0.030, 0.055, 0.018), vec3(0.049, 0.081, 0.024));
    let alder = (vec3(0.034, 0.063, 0.020), vec3(0.057, 0.090, 0.027));
    let start = vec3(0.0, -0.98, 0.0);
    (0..SPRAYS)
        .map(|layer| {
            let mut d = Drawing { dice: layer as u32 * 977 + 3, ..Default::default() };
            let mean = match layer {
                0 => {
                    d.spray(start, Vec3::Y, 0.56, 1.96 / 0.58, 1, (0.0155, 0.0026, 0.00055), spruce);
                    spruce
                }
                1 => {
                    d.spray(start, Vec3::Y, 2.4, 1.96 / 2.45, 2, (0.024, 0.0085, 0.0024), spruce);
                    spruce
                }
                4 => {
                    d.spray(start, Vec3::Y, 0.56, 1.96 / 0.58, 1, (0.024, 0.0022, 0.0011), larch);
                    larch
                }
                5 => {
                    d.spray(start, Vec3::Y, 2.4, 1.96 / 2.45, 2, (0.030, 0.008, 0.0045), larch);
                    larch
                }
                2 => {
                    d.leaves(34, 0.36, MAPLE_LEAF, maple);
                    maple
                }
                3 => {
                    d.leaves(130, 0.19, MAPLE_LEAF, maple);
                    maple
                }
                6 => {
                    d.leaves(56, 0.29, ALDER_LEAF, alder);
                    alder
                }
                _ => {
                    d.leaves(230, 0.12, ALDER_LEAF, alder);
                    alder
                }
            };
            // The picture's width shows less than its height of narrow sprays
            for v in &mut d.dabs {
                v.p[0] /= SPRAY_WIDE[layer];
            }
            (d.dabs, (mean.0 + mean.1) / 2.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_fill_their_size() {
        for (i, t) in trees().iter().enumerate() {
            let top = t.levels[0].vertices.iter().map(|v| v.p[2]).fold(0.0, f32::max);
            let wide = t.levels[0].vertices.iter().map(|v| v.p[0].hypot(v.p[1])).fold(0.0, f32::max);
            let counts = t.levels.each_ref().map(|m| m.indices.len() / 3);
            println!("{i}: {top:.1} of {} m, {wide:.1} of {} m, triangles {counts:?}", t.height, t.radius);
            assert!((top / t.height - 1.0).abs() < 0.27 && (0.8..1.85).contains(&(wide / t.radius)));
            assert!(counts[0] < 70_000 && counts[1] < 13_000);
        }
    }

    #[test]
    fn sprays_stay_in_their_picture() {
        for (i, (dabs, _)) in sprays().iter().enumerate() {
            let out = dabs.iter().filter(|d| d.p[0].abs() > 1.0 || d.p[1].abs() > 1.0).count();
            println!("{i}: {} triangles, {out} corners out", dabs.len() / 3);
            assert!(dabs.len() / 3 < 150_000 && out * 40 < dabs.len());
        }
    }
}
