//! The meadow's flowers and seed heads as small meshes, each close by, from some metres and from afar, by their real measures.

use std::f32::consts::{PI, TAU};

use glam::{vec3, Vec3};

pub const KINDS: usize = 10;

/// As the vertex of shaders/heads.wgsl: place [m, from the stem's tip, z along it], normal, and the albedo's square root with how much light
/// comes through [unorm8].
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub color: [u8; 4],
}

#[derive(Default)]
struct Mesh(Vec<Vertex>);

/// Linear albedo, and the share of light that comes through.
type Color = (f32, f32, f32, f32);

fn mix(a: Color, b: Color, t: f32) -> Color {
    let m = |a: f32, b: f32| a + (b - a) * t;
    (m(a.0, b.0), m(a.1, b.1), m(a.2, b.2), m(a.3, b.3))
}

/// A number that looks random, from 0 to 1.
fn chance(i: usize, salt: usize) -> f32 {
    let v = ((i * 73 + salt * 151 + 17) as f32 * 12.9898).sin() * 43758.547;
    v - v.floor()
}

/// A direction out from the axis, and its elevation over the plane across it.
fn out(turn: f32, up: f32) -> Vec3 {
    vec3(turn.cos() * up.cos(), turn.sin() * up.cos(), up.sin())
}

impl Mesh {
    fn triangle(&mut self, p: [Vec3; 3], n: [Vec3; 3], c: [Color; 3]) {
        for k in 0..3 {
            let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let (c, n) = (c[k], n[k].normalize_or(Vec3::Z));
            self.0.push(Vertex { p: p[k].to_array(), n: n.to_array(), color: [b(c.0.sqrt()), b(c.1.sqrt()), b(c.2.sqrt()), b(c.3)] });
        }
    }
    fn quad(&mut self, p: [Vec3; 4], n: [Vec3; 4], c: [Color; 4]) {
        for t in [[0, 1, 2], [0, 2, 3]] {
            self.triangle(t.map(|i| p[i]), t.map(|i| n[i]), t.map(|i| c[i]));
        }
    }

    /// Petals round the axis: from radius `r` to `long` further out, `wide` at their widest, rising from the angle `low` to `high` [rad].
    #[allow(clippy::too_many_arguments)]
    fn petals(&mut self, count: usize, rows: usize, r: f32, long: f32, wide: f32, low: f32, high: f32, base: Color, end: Color) {
        for i in 0..count {
            let turn = TAU * (i as f32 + 0.3 * chance(i, 1)) / count as f32;
            let side = vec3(-turn.sin(), turn.cos(), 0.0);
            let up = 0.2 * (chance(i, 2) - 0.5);
            let mut p = out(turn, low) * r;
            let mut last: Option<(Vec3, f32, Vec3, Color)> = None;
            for k in 0..=rows {
                let t = k as f32 / rows as f32;
                let along = out(turn, low + (high - low) * t + up);
                let half = wide / 2.0 * (0.35 + 0.65 * (PI * (t * 0.86 + 0.06)).sin().powf(0.7)) * if k == rows { 0.55 } else { 1.0 };
                let n = along.cross(side) * -1.0;
                let c = mix(base, end, t);
                if let Some((q, h, m, d)) = last {
                    self.quad([q - side * h, q + side * h, p + side * half, p - side * half], [m - side * 0.4, m + side * 0.4, n + side * 0.4, n - side * 0.4], [d, d, c, c]);
                }
                last = Some((p, half, n, c));
                p += along * long / rows as f32;
            }
        }
    }

    /// A body of revolution about the axis: heights and radii.
    fn turned(&mut self, sides: usize, profile: &[(f32, f32)], color: Color) {
        for w in profile.windows(2) {
            let ((z0, r0), (z1, r1)) = (w[0], w[1]);
            for i in 0..sides {
                let (a, b) = (out(TAU * i as f32 / sides as f32, 0.0), out(TAU * (i + 1) as f32 / sides as f32, 0.0));
                let lean = Vec3::Z * (r0 - r1) / (z1 - z0).abs().max(1e-5);
                self.quad([a * r0 + Vec3::Z * z0, b * r0 + Vec3::Z * z0, b * r1 + Vec3::Z * z1, a * r1 + Vec3::Z * z1], [a + lean, b + lean, b + lean, a + lean], [color; 4]);
            }
        }
    }

    /// Small leaves or florets that stand on a surface: `n` of them, each at a place, pointing somewhere, long and wide.
    fn scales(&mut self, count: usize, at: impl Fn(usize) -> (Vec3, Vec3, f32, f32), color: impl Fn(usize) -> (Color, Color)) {
        for i in 0..count {
            let (p, along, long, wide) = at(i);
            let side = along.cross(if along.z.abs() > 0.95 { Vec3::X } else { Vec3::Z }).normalize() * wide / 2.0;
            let (a, b) = color(i);
            let (m, e) = (p + along * long * 0.55, p + along * long);
            let n = side.cross(along).normalize() * 0.5 + (p.normalize_or(Vec3::Z) + along) * 0.5;
            self.triangle([p, m - side, m + side], [n; 3], [a, mix(a, b, 0.5), mix(a, b, 0.5)]);
            self.triangle([m - side, e, m + side], [n; 3], [mix(a, b, 0.5), b, mix(a, b, 0.5)]);
        }
    }
}

/// Evenly over a ball: the i-th of n directions.
fn sunflower(i: usize, n: usize) -> Vec3 {
    let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
    out(i as f32 * 2.39996, z.asin())
}

const YELLOW: Color = (0.78, 0.50, 0.012, 0.35);
const GREEN: Color = (0.13, 0.20, 0.05, 0.6);
const WHITE: Color = (0.72, 0.72, 0.68, 0.45);

/// One kind's mesh, `near` with all it has. The kinds as shaders/grass_place.wgsl chooses them.
fn head(kind: usize, near: bool) -> Mesh {
    let mut m = Mesh::default();
    let pick = |a: usize, b: usize| if near { a } else { b };
    match kind {
        // Meadow buttercup
        0 => {
            m.petals(5, pick(3, 1), 0.001, 0.0125, 0.012, 0.35, 1.0, (0.62, 0.42, 0.01, 0.3), YELLOW);
            m.turned(pick(7, 3), &[(0.0, 0.003), (0.003, 0.0032), (0.0045, 0.001)], (0.55, 0.45, 0.03, 0.2));
        }
        // Red clover
        1 => {
            let n = pick(70, 7);
            m.scales(
                n,
                |i| {
                    let d = sunflower(i, n);
                    (d * 0.0045 + Vec3::Z * 0.008, (d + Vec3::Z * 0.45).normalize(), 0.0105, if near { 0.0032 } else { 0.015 })
                },
                |i| ((0.60, 0.62, 0.52, 0.5), mix((0.64, 0.58, 0.55, 0.5), (0.74, 0.71, 0.66, 0.5), chance(i, 3))),
            );
            m.petals(3, pick(3, 1), 0.001, 0.02, 0.011, -0.1, -0.3, GREEN, GREEN);
        }
        // Oxeye daisy
        2 => {
            m.petals(pick(21, 6), pick(3, 1), 0.006, 0.0145, if near { 0.0052 } else { 0.012 }, 0.1, -0.12, WHITE, (0.78, 0.78, 0.76, 0.45));
            m.turned(pick(10, 5), &[(0.0, 0.0075), (0.002, 0.0072), (0.0038, 0.004), (0.0042, 0.0)], (0.70, 0.42, 0.02, 0.1));
        }
        // Wood cranesbill
        3 => {
            m.petals(5, pick(3, 1), 0.001, 0.0145, 0.0125, 0.45, 0.15, (0.62, 0.55, 0.68, 0.5), (0.31, 0.14, 0.50, 0.5));
            m.scales(pick(10, 2), |i| (Vec3::ZERO, out(i as f32 * TAU / 10.0, 1.1), 0.007, 0.0012), |_| ((0.4, 0.25, 0.5, 0.3), (0.2, 0.1, 0.35, 0.3)));
        }
        // Cow parsley and hogweed: umbels of umbels
        4 => {
            let rays = pick(13, 5);
            for i in 0..rays {
                let r = 0.043 * ((i as f32 + 0.4) / rays as f32).sqrt();
                let turn = i as f32 * 2.39996;
                let top = vec3(turn.cos() * r, turn.sin() * r, 0.034 - 7.0 * r * r);
                let bottom = Vec3::Z * -0.012;
                let side = vec3(-turn.sin(), turn.cos(), 0.0) * 0.0006;
                if near {
                    m.quad([bottom - side, bottom + side, top + side, top - side], [out(turn, 0.0); 4], [GREEN; 4]);
                }
                let n = pick(8, 1);
                for k in 0..n {
                    let s = 0.0085 * ((k as f32 + 0.3) / n as f32).sqrt() * if near { 1.0 } else { 0.4 };
                    let a = k as f32 * 2.39996 + turn;
                    let c = top + vec3(a.cos() * s, a.sin() * s, 0.003 * chance(i * 9 + k, 4));
                    let h = if near { 0.0027 } else { 0.017 };
                    let (x, y) = (vec3((a * 2.0).cos(), (a * 2.0).sin(), 0.15) * h, vec3(-(a * 2.0).sin(), (a * 2.0).cos(), -0.1) * h);
                    let n = Vec3::Z + out(a, 0.0) * 0.35;
                    m.quad([c - x, c - y, c + x, c + y], [n; 4], [WHITE; 4]);
                }
            }
        }
        // Dandelion clock: a ball of parachutes
        5 => {
            let n = pick(90, 12);
            let grey = (0.42, 0.41, 0.38, 0.9);
            m.scales(pick(n, 0), |i| (sunflower(i, n) * 0.003, sunflower(i, n), 0.017, 0.0005), |_| ((0.25, 0.18, 0.10, 0.2), grey));
            for i in 0..n {
                let d = sunflower(i, n);
                let x = d.cross(vec3(0.3, 0.2, 0.9)).normalize();
                let y = d.cross(x);
                let h = if near { 0.0042 } else { 0.0135 };
                for k in 0..pick(3, 1) {
                    let a = k as f32 * PI / 3.0 + i as f32;
                    let s = (x * a.cos() + y * a.sin()) * h;
                    let w = (y * a.cos() - x * a.sin()) * if near { 0.0006 } else { h };
                    let c = d * 0.0185;
                    m.quad([c - s, c - w, c + s, c + w], [d; 4], [grey; 4]);
                }
            }
        }
        // Timothy and meadow foxtail: a dense, soft cylinder
        6 => {
            let body = (0.17, 0.19, 0.095, 0.3);
            m.turned(pick(7, 3), &[(-0.004, 0.001), (0.002, 0.003), (0.05, 0.0031), (0.058, 0.001)], body);
            m.scales(
                pick(120, 0),
                |i| {
                    let z = 0.056 * (i as f32 + 0.5) / 120.0;
                    let d = out(i as f32 * 2.39996, 0.0);
                    (d * 0.0025 + Vec3::Z * z, (d + Vec3::Z * 1.1).normalize(), 0.0046, 0.0017)
                },
                |i| (body, mix((0.24, 0.23, 0.14, 0.5), (0.22, 0.13, 0.13, 0.5), chance(i, 5))),
            );
        }
        // Panicles of meadow grass, bent and quaking grass: a loose, reddish cloud of spikelets
        7 => {
            let n = pick(110, 8);
            m.turned(3, &[(-0.01, 0.0006), (0.12, 0.0002)], (0.25, 0.19, 0.10, 0.2));
            for i in 0..n {
                let z = 0.11 * (i as f32 + 0.5) / n as f32;
                let along = out(i as f32 * 2.39996, 0.55 + 0.4 * chance(i, 6));
                let reach = (0.034 * (1.0 - z / 0.12) + 0.004) * (0.35 + 0.65 * chance(i, 7));
                let tip = Vec3::Z * z + along * reach;
                if near {
                    let side = along.cross(Vec3::Z).normalize() * 0.00016;
                    m.triangle([Vec3::Z * z - side, Vec3::Z * z + side, tip], [Vec3::Z; 3], [(0.25, 0.19, 0.10, 0.3); 3]);
                }
                let c = mix((0.26, 0.24, 0.12, 0.7), (0.22, 0.15, 0.11, 0.7), chance(i, 8));
                let s = if near { 1.15 } else { 4.0 };
                m.scales(1, |_| (tip, (along + vec3(0.0, 0.0, -0.3 + chance(i, 9))).normalize(), 0.0042 * s, 0.0015 * s), |_| (c, c));
            }
        }
        // Rough hawkbit and its like
        8 => {
            m.petals(pick(17, 7), pick(2, 1), 0.002, 0.0135, if near { 0.0036 } else { 0.010 }, 0.35, 0.10, YELLOW, YELLOW);
            m.petals(pick(12, 0), 2, 0.001, 0.008, 0.003, 0.9, 0.55, (0.72, 0.44, 0.01, 0.35), YELLOW);
            m.turned(pick(6, 3), &[(-0.009, 0.0015), (-0.004, 0.0042), (0.001, 0.003)], GREEN);
        }
        // Sorrel: a rusty spike of small discs
        _ => {
            let n = pick(150, 8);
            m.turned(3, &[(-0.02, 0.0009), (0.15, 0.0003)], (0.22, 0.09, 0.05, 0.2));
            m.scales(
                n,
                |i| {
                    // In whorls on the stalk
                    let z = 0.15 * ((i as f32 + 0.5) / n as f32 * 13.0 + 0.6 * chance(i, 4)).floor() / 13.0 + 0.006 * chance(i, 5);
                    let d = out(i as f32 * 2.39996, 0.3);
                    let s = if near { 1.15 } else { 4.4 };
                    (Vec3::Z * z + d * (0.001 + 0.006 * (1.0 - z / 0.16) * chance(i, 1)), (d + Vec3::Z * (chance(i, 2) - 0.6)).normalize(), 0.0028 * s, 0.0026 * s)
                },
                |i| {
                    let c = mix((0.22, 0.075, 0.045, 0.6), (0.19, 0.13, 0.06, 0.6), chance(i, 3));
                    (c, c)
                },
            );
        }
    }
    m
}

/// What stands for a head that is a few pixels large: two cards, one across its axis and one along it, each as large as the head looks from there, in its mean color.
fn speck(m: &Mesh) -> Mesh {
    let (mut all, mut middle, mut color, mut over, mut beside) = (0.0, Vec3::ZERO, [0.0; 4], 0.0, 0.0);
    for t in m.0.as_chunks::<3>().0 {
        let p = t.map(|v| Vec3::from(v.p));
        let area = (p[1] - p[0]).cross(p[2] - p[0]) / 2.0;
        let a = area.length();
        all += a;
        middle += a * (p[0] + p[1] + p[2]) / 3.0;
        color = std::array::from_fn(|k| color[k] + a * t[1].color[k] as f32 / 255.0);
        // Petals show from both sides; and those round an axis turn, in the mean over all sides, 2 / pi of their area to one that looks
        over += area.z.abs();
        beside += area.x.hypot(area.y) * 2.0 / PI;
    }
    let (middle, [r, g, b, through]) = (middle / all, color.map(|c| c / all));
    let c = (r * r, g * g, b * b, through);
    let mut out = Mesh::default();
    for (size, up) in [(over, Vec3::Y), (beside, Vec3::Z)] {
        let (x, y) = (Vec3::X * size.sqrt() / 2.0, up * size.sqrt() / 2.0);
        out.quad([middle - x - y, middle + x - y, middle + x + y, middle - x + y], [Vec3::Z; 4], [c; 4]);
    }
    out
}

/// All meshes in one list, and for each kind, from near to far, its first vertex and how many.
pub fn meshes() -> (Vec<Vertex>, Vec<[u32; 2]>) {
    let (mut all, mut parts) = (vec![], vec![]);
    for kind in 0..KINDS {
        let (near, far) = (head(kind, true), head(kind, false));
        let speck = speck(&far);
        for Mesh(mesh) in [near, far, speck] {
            parts.push([all.len() as u32, mesh.len() as u32]);
            all.extend(mesh);
        }
    }
    (all, parts)
}

#[cfg(test)]
mod tests {
    #[test]
    fn heads_have_their_size() {
        let (all, parts) = super::meshes();
        for (i, [first, count]) in parts.iter().enumerate() {
            let mesh = &all[*first as usize..(first + count) as usize];
            let reach = mesh.iter().map(|v| v.p.iter().map(|x| x * x).sum::<f32>().sqrt()).fold(0.0, f32::max);
            assert!((0.004..0.17).contains(&reach) && *count > 0 && count % 3 == 0, "{i}: {reach} m, {count}");
            assert!(*count < [2300, 130, 13][i % 3], "{i}: {count} vertices");
        }
    }
}
