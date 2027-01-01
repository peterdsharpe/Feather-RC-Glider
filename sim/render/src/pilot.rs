//! The pilot (sim/world/pilot.py): close by with skin, eyes and hair that are lit in a pass of their own (shaders/pilot_look.wgsl), from afar as a few
//! thousand plain triangles. He watches his glider: the eyes go first, then the head, then the shoulders, and the feet last; he blinks, breathes, and
//! shifts his weight now and then.

use glam::{DMat4, DVec2, DVec3, Mat4, Vec3, Vec4};

use crate::{
    frame::{Frame, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source},
    props::{sides_of, within},
    renderer::Level,
    Assets,
};

pub const SHADERS: &[Source] = &[OPAQUE, SHADOW, LOOK];
const OPAQUE: Source = wgsl!("common.wgsl", "pilot.wgsl", "pilot_surface.wgsl", "pilot_opaque.wgsl");
const SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "pilot.wgsl", "pilot_shadow.wgsl");
const LOOK: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "pilot.wgsl", "pilot_surface.wgsl", "pilot_look.wgsl");

const VERTEX: usize = 32;
/// Of a card of hair in the file: points on its middle line, and bytes in all (`hair` in sim/world/pilot_hair.py). And the skull's middle from between his eyes [m].
const POINTS: usize = 6;
const CARD: usize = 6 * POINTS + 6;
const SKULL: Vec3 = Vec3::new(0.0, -0.085, 0.030);
const HAIR: u8 = 8;
/// How near he must be for his finer mesh [m]: farther off, the coarse one's edges are some 2 pixels long.
const FINE: f32 = 11.0;
/// And for the light of his skin and hair.
const LOOKED_AT: f32 = 8.0;
/// The same at the low level.
const FINE_LOW: f32 = 6.0;
const LOOKED_AT_LOW: f32 = 1.2;
/// His eyes over the ground, and how near the camera may come to them before he is not drawn [m].
const EYES: f64 = 1.66;
const INSIDE: f32 = 0.22;
/// He carries his head a little bowed, as in nearly all of his photos, and looks out from under his brows [rad].
const BOWED: f64 = 0.11;

/// As in shaders/pilot.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stance {
    body: Mat4,
    head: Vec4,
    eyes: Vec4,
    sway: Vec4,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    now: Stance,
    before: Stance,
    neck: Vec4,
    eye: [Vec4; 2],
}

/// Triangles of a kind: the first index, and how many.
type Range = (u32, u32);

/// What is in the file: clothes and things, skin and eyes, hair, lashes, lenses, and all of him from afar.
struct Parts<'a> {
    vertices: &'a [u8],
    indices: &'a [u8],
    ranges: [Range; 6],
    neck: Vec4,
    eye: [Vec4; 2],
    cards: &'a [[u8; CARD]],
}

/// As in the file (`packed` in sim/world/pilot.py).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    place: [i16; 4],
    normal: [i8; 4],
    uv: [u16; 2],
    tint: [u8; 4],
    what: [u8; 4],
    moved: [i16; 4],
}

/// The cards' vertices, two at each of their points, and triangles; `first`: the number of the first vertex.
fn strips(cards: &[[u8; CARD]], skull: Vec3, first: u32) -> (Vec<Vertex>, Vec<u32>) {
    let (mut vertices, mut indices) = (Vec::with_capacity(cards.len() * 2 * POINTS), Vec::with_capacity(cards.len() * 6 * (POINTS - 1)));
    for card in cards {
        let line: [Vec3; POINTS] = std::array::from_fn(|i| Vec3::from_array(std::array::from_fn(|k| i16::from_le_bytes([card[6 * i + 2 * k], card[6 * i + 2 * k + 1]]) as f32 / 32767.0 * 2.0)));
        let [width, tilt, own, layer, loose, turns] = std::array::from_fn(|k| card[6 * POINTS + k]);
        let half = width as f32 / 255.0 * 0.01;
        let (s, c) = ((tilt as f32 / 255.0 - 0.5) * std::f32::consts::TAU).sin_cos();
        let shade = 0.85 + 0.3 * own as f32 / 255.0;
        let tint = [0.0108, 0.0080, 0.0068].map(|v: f32| ((v * shade).sqrt() * 255.0).round() as u8);
        let base = first + vertices.len() as u32;
        for (i, p) in line.iter().enumerate() {
            let v = i as f32 / (POINTS - 1) as f32;
            let way = (line[(i + 1).min(POINTS - 1)] - line[i.saturating_sub(1)]).normalize_or(Vec3::NEG_Z);
            let up = (*p - skull).normalize_or(Vec3::Z);
            let flat = way.cross(up).normalize_or(Vec3::X);
            let across = flat * c + flat.cross(way) * s;
            // They shine as one head of hair, not each for itself
            let normal = across.cross(way) * 0.45 + up * 0.55;
            for side in [-1.0, 1.0] {
                let place = *p + across * (side * half * (1.0 - 0.88 * v * v));
                let small = |v: Vec3, scale: f32| v.to_array().map(|x| (x * scale).clamp(-32767.0, 32767.0).round() as i16);
                let [x, y, z] = small(place, 32767.0 / 2.0);
                let n = (normal + across * (side * 0.22)).normalize_or(up).to_array().map(|x| (x * 127.0).round() as i8);
                let w = small(way - up * (0.7 * way.dot(up)), 32767.0); // For its gloss as if it lay flat, so that one card's goes on in the next one's
                vertices.push(Vertex {
                    place: [x, y, z, 0],
                    normal: [n[0], n[1], n[2], 0],
                    uv: [if side > 0.0 { 65535 } else { 0 }, (v * 65535.0) as u16],
                    tint: [tint[0], tint[1], tint[2], 77 + (layer as u32 * 178 / 255) as u8],
                    what: [HAIR, turns, loose, own],
                    moved: [w[0], w[1], w[2], 0],
                });
            }
        }
        for i in 0..POINTS as u32 - 1 {
            let a = base + 2 * i;
            indices.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
        }
    }
    (vertices, indices)
}

fn read(file: &[u8]) -> Option<Parts<'_>> {
    let number = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (vertices, indices) = (number(0)? as usize * VERTEX, number(4)? as usize * 4);
    let table = 12 + vertices + indices;
    let mut ranges = [(0, 0); 6];
    for (i, r) in ranges.iter_mut().enumerate() {
        *r = (number(table + 8 * i)?, number(table + 8 * i + 4)?);
    }
    let four = |k: usize| Some(Vec4::from_array([0, 1, 2, 3].map(|j| number(table + 48 + 16 * k + 4 * j).map(f32::from_bits))[..].iter().copied().collect::<Option<Vec<_>>>()?.try_into().ok()?));
    Some(Parts { vertices: file.get(12..12 + vertices)?, indices: file.get(12 + vertices..table)?, ranges, neck: four(0)?, eye: [four(1)?, four(2)?], cards: file.get(table + 100..)?.as_chunks().0 })
}

/// An angle as the short way round, from -PI to PI.
fn short(a: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

/// A number from 0 to 1 that belongs to a whole one.
fn chance(i: f64, salt: f64) -> f64 {
    ((i * 12.9898 + salt * 78.233).sin() * 43758.5453).rem_euclid(1.0)
}
/// Goes slowly to and fro between -1 and 1, never the same way twice.
fn wander(t: f64, salt: f64) -> f64 {
    let (i, f) = (t.floor(), t.rem_euclid(1.0));
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    2.0 * (chance(i, salt) * (1.0 - u) + chance(i + 1.0, salt) * u) - 1.0
}

/// Something that goes to where it is told without a jolt: a critically damped spring.
#[derive(Clone, Copy, Default)]
struct Turning {
    at: f64,
    rate: f64,
}
impl Turning {
    fn follow(&mut self, target: f64, quick: f64, dt: f64) {
        let off = self.at - target;
        let (fade, j) = ((-quick * dt).exp(), (self.rate + off * quick) * dt);
        self.at = target + (off + j) * fade;
        self.rate = (self.rate - j * quick) * fade;
    }
}

/// How he stands and where he looks. Angles [rad], to the right and up.
#[derive(Clone, Copy, Default)]
struct Manner {
    /// His own time [s], and when he looks elsewhere or blinks next.
    time: f64,
    looks: f64,
    blinks: f64,
    count: f64,
    /// What he looks at while the glider is in his hand.
    thing: usize,
    /// Where his feet point, from the north; how far the shoulders are turned against them, and the head against those.
    feet: f64,
    stepping: bool,
    shoulders: Turning,
    head: [Turning; 2],
    eyes: [f64; 2],
}

/// What he looks at before the launch, by how often: the glider's nose, its wing, its tail, the air that he will throw it into, the far slopes, his sticks.
const THINGS: [f64; 6] = [0.26, 0.20, 0.08, 0.22, 0.16, 0.08];

impl Manner {
    /// `glider`: its middle; `throws`: the way that he will; `eyes`: his own, all in the world's axes [m].
    fn on(&mut self, glider: DVec3, nose: DVec3, throws: f64, eyes: DVec3, dt: f64, anew: bool) {
        self.time += dt;
        let held = (glider - eyes).length() < 2.0;
        if self.time >= self.looks || anew {
            self.count += 1.0;
            let mut left = chance(self.count, 1.0);
            self.thing = THINGS.iter().position(|share| { left -= share; left < 0.0 }).unwrap_or(0);
            self.looks = self.time + 1.1 + 3.2 * chance(self.count, 2.0).powi(2);
        }
        let ahead = DVec3::new(throws.sin(), throws.cos(), 0.0);
        let side = nose.cross(DVec3::Z).normalize_or(DVec3::X);
        let at = if held {
            match self.thing {
                0 => glider + nose * 0.16,
                1 => glider + side * 0.28,
                2 => glider - nose * 0.35,
                3 => eyes + ahead * 20.0 + DVec3::Z * 2.0,
                4 => eyes + (ahead + side * (chance(self.count, 3.0) - 0.5)) * 60.0 + DVec3::Z * 3.0,
                _ => eyes + ahead * 0.33 - DVec3::Z * 0.50,
            }
        } else {
            glider
        };
        let toward = at - eyes;
        let (to, up) = (toward.x.atan2(toward.y), toward.z.atan2(toward.x.hypot(toward.y)));
        // An eye does not rest: small jumps several times a second
        let jump = (self.time * 2.3).floor();
        let up = (up + 0.006 * (chance(jump, 5.0) - 0.5)).clamp(-0.9, 1.1);
        let to = to + 0.008 * (chance(jump, 4.0) - 0.5);
        let faces = if held { throws } else { to };
        let off = short(faces - self.feet);
        self.stepping = off.abs() > if self.stepping { 0.05 } else { 0.75 };
        let whole = if anew { f64::MAX } else { dt };
        if anew {
            self.feet = faces;
        } else if self.stepping {
            self.feet += off.clamp(-1.3 * dt, 1.3 * dt) * (off.abs() * 4.0).min(1.0);
        }
        let quick = if anew { 1e6 } else { 1.0 };
        let dt = if anew { 1.0 } else { dt };
        let apart = short(to - self.feet);
        self.shoulders.follow((0.45 * apart).clamp(-0.45, 0.45), 2.2 * quick, dt);
        let left = short(to - self.feet - self.shoulders.at);
        // What is only a little aside he sees with his eyes alone
        let share = |a: f64, free: f64| a.signum() * (a.abs() - free).max(0.0);
        self.head[0].follow((share(left, 0.10) * 0.92).clamp(-1.05, 1.05), 4.5 * quick, dt);
        self.head[1].follow((share(up, 0.06) * 0.85 - BOWED).clamp(-0.60, 0.60), 4.5 * quick, dt);
        for (k, want) in [left, up].into_iter().enumerate() {
            let want = (want - self.head[k].at).clamp([-0.55, -0.30][k], [0.55, 0.38][k]);
            self.eyes[k] += (want - self.eyes[k]).clamp(-9.0 * whole.min(1.0), 9.0 * whole.min(1.0));
        }
        if self.time > self.blinks + 0.25 {
            self.blinks = self.time + 1.6 + 5.2 * chance(self.count + self.time.floor(), 6.0).powf(1.5);
        }
    }

    /// From his feet's place to rel.
    fn stance(&self, feet: DVec3, eye: DVec3) -> Stance {
        let t = self.time;
        // Lids fall in a tenth of a second and rise in two; they follow a look up or down, too
        let since = t - self.blinks;
        let blink = if (0.0..0.10).contains(&since) { (since / 0.08).min(1.0) } else if (0.10..0.25).contains(&since) { 1.0 - ((since - 0.10) / 0.15).powf(0.7) } else { 0.0 };
        let lids = (-0.5 * self.eyes[1]).clamp(-0.20, 0.12);
        let lids = lids + (1.0 - lids) * blink;
        // He breathes some 14 times a minute, not evenly
        let breath = 0.0035 * ((t * 1.47 + 0.9 * wander(t * 0.11, 7.0)).sin() + 0.2 * (t * 2.94).sin()) * (1.0 + 0.3 * wander(t * 0.07, 8.0));
        // Now and then his weight goes over to the other leg; the rest is the unrest of any man who stands
        let leg = (2.2 * wander(t * 0.09, 9.0)).tanh();
        let sway = DVec2::new(0.016 * leg + 0.003 * wander(t * 0.55, 10.0), 0.005 * wander(t * 0.13, 11.0) + 0.003 * wander(t * 0.47, 12.0));
        let head = [self.head[0].at + 0.012 * wander(t * 0.31, 13.0), self.head[1].at + 0.010 * wander(t * 0.37, 14.0), 0.035 * wander(t * 0.12, 15.0) - 0.05 * self.head[0].at + 0.01 * leg];
        let body = DMat4::from_translation(feet - eye) * DMat4::from_rotation_z(-self.feet);
        let eyes = self.eyes.map(|a| a as f32);
        Stance {
            body: body.as_mat4(),
            head: Vec4::new(head[0] as f32, head[1] as f32, head[2] as f32, lids as f32),
            eyes: Vec4::new(eyes[0], eyes[1], eyes[0], eyes[1]),
            sway: sway.as_vec2().extend(self.shoulders.at as f32).extend(breath as f32),
        }
    }
}

/// What this frame shows of him.
#[derive(Clone, Copy, Default)]
struct Show {
    seen: bool,
    fine: bool,
    /// With the light of skin, eyes and hair.
    looked_at: bool,
    /// Its shadow from the finer mesh, in the nearest cascade.
    sharp: bool,
    shades: [bool; 4],
}

pub struct Pilot {
    /// For the G-buffer: clothes and things, skin and eyes, hair and lashes.
    opaque: [wgpu::RenderPipeline; 3],
    shadow: wgpu::RenderPipeline,
    skin: wgpu::RenderPipeline,
    hair: wgpu::RenderPipeline,
    lens: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    shadow_group: wgpu::BindGroup,
    ranges: [Range; 6],
    fixed: (Vec4, [Vec4; 2]),
    manner: Manner,
    before: Option<(Stance, DVec3)>,
    show: Show,
}

pub const FILES: [&str; 4] = ["pilot.bin", "pilot-skin.avif", "pilot-skin-shape.avif", "pilot-cloth.avif"];

impl Pilot {
    /// None without his files.
    pub fn new(gpu: &Gpu, layouts: &Layouts, assets: &mut Assets) -> Option<Self> {
        let file = assets.take("pilot.bin")?;
        let parts = read(&file)?;
        let pictures = [("pilot-skin.avif", true), ("pilot-skin-shape.avif", false), ("pilot-cloth.avif", false)];
        let pictures = pictures.map(|(name, srgb)| assets.take_picture(name).map(|p| gpu.picture(name, &p, srgb)));
        let [Some(color), Some(shape), Some(cloth)] = &pictures else { return None };
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout = gpu.layout("pilot", both, &[bind::UNIFORM, bind::TEXTURE, bind::TEXTURE, bind::TEXTURE]);
        let plain = gpu.layout("pilot's stance", both, &[bind::UNIFORM]);
        let uniform = gpu.empty_buffer("pilot", size_of::<Uniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let views = [color, shape, cloth].map(view);
        let mut all = vec![uniform.as_entire_binding()];
        all.extend(views.iter().map(wgpu::BindingResource::TextureView));
        let group = gpu.group("pilot", &layout, &all);
        let shadow_group = gpu.group("pilot's stance", &plain, &all[..1]);
        // His hair last, its hull first of it
        let skull = (parts.eye[0].truncate() + parts.eye[1].truncate()) / 2.0 + SKULL;
        let (strands, strand_indices) = strips(parts.cards, skull, (parts.vertices.len() / VERTEX) as u32);
        let vertices = [parts.vertices, bytemuck::cast_slice(&strands)].concat();
        let hull = parts.ranges[2];
        let (from, to) = (hull.0 as usize * 4, (hull.0 + hull.1) as usize * 4);
        let indices = [parts.indices, &parts.indices[from..to], bytemuck::cast_slice(&strand_indices)].concat();
        let mut ranges = parts.ranges;
        ranges[2] = ((parts.indices.len() / 4) as u32, hull.1 + strand_indices.len() as u32);
        let attributes = wgpu::vertex_attr_array![0 => Snorm16x4, 1 => Snorm8x4, 2 => Unorm16x2, 3 => Unorm8x4, 4 => Unorm8x4, 5 => Snorm16x4];
        let buffer = Some(wgpu::VertexBufferLayout { array_stride: VERTEX as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes });
        let draw = |label, source, layouts: &[&wgpu::BindGroupLayout], vs, fs, into| {
            gpu.draw(Draw { label, source, layouts, vs, fs, buffers: std::slice::from_ref(&buffer), into, ..Default::default() })
        };
        Some(Self {
            opaque: ["fs", "fs_bare", "fs_hair"].map(|fs| draw("pilot", OPAQUE, &[&layouts.land, &layout], "vs", Some(fs), Into::Opaque)),
            shadow: draw("pilot's shadow", SHADOW, &[&layouts.plain, &layouts.cascade, &plain], "vs", None, Into::Shadow),
            skin: draw("pilot's skin", LOOK, &[&layouts.world, &layout], "vs", Some("fs"), Into::MovingGlass),
            hair: draw("pilot's hair", LOOK, &[&layouts.world, &layout], "vs_hair", Some("fs_hair"), Into::MovingGlass),
            lens: draw("pilot's glasses", LOOK, &[&layouts.world, &layout], "vs", Some("fs_lens"), Into::MovingGlass),
            vertices: gpu.buffer("pilot", &vertices, wgpu::BufferUsages::VERTEX),
            indices: gpu.buffer("pilot's indices", &indices, wgpu::BufferUsages::INDEX),
            uniform,
            group,
            shadow_group,
            ranges,
            fixed: (parts.neck, parts.eye),
            manner: Manner::default(),
            before: None,
            show: Show::default(),
        })
    }

    fn take(&self, pass: &mut wgpu::RenderPass) {
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
    }
    fn some(&self, pass: &mut wgpu::RenderPass, which: &[usize]) {
        for &k in which {
            let (first, count) = self.ranges[k];
            pass.draw_indexed(first..first + count, 0, 0..1);
        }
    }
}

impl Layer for Pilot {
    fn name(&self) -> &'static str {
        "pilot"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        let scene = frame.scene;
        let (feet, throws) = scene.pilot;
        let camera = scene.camera.position;
        let nose = scene.airplane.attitude * DVec3::X;
        self.manner.on(scene.airplane.position, nose, throws, feet + DVec3::Z * EYES, scene.dt, scene.camera.cut);
        let now = self.manner.stance(feet, camera);
        let (mut before, from) = self.before.replace((now, camera)).filter(|_| !scene.camera.cut).unwrap_or((now, camera));
        before.body.w_axis += (from - camera).as_vec3().extend(0.0); // As seen from where the camera is now
        let uniform = Uniform { now, before, neck: self.fixed.0, eye: self.fixed.1 };
        frame.gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let (low, high) = ((feet - DVec3::new(0.7, 0.7, 0.1)).as_vec3(), (feet + DVec3::new(0.7, 0.7, 2.0)).as_vec3());
        let eye = camera.as_vec3();
        let far = (low - eye).max(eye - high).max(Vec3::ZERO).length();
        let inside = (eye - (feet + DVec3::Z * EYES).as_vec3()).length() < INSIDE;
        let modest = frame.quality.level == Level::Low;
        let fine = far < if modest { FINE_LOW } else { FINE };
        self.show = Show {
            seen: !inside && within(&sides_of(&frame.globals.view_proj_plain), eye, low, high),
            fine,
            sharp: fine && !modest,
            looked_at: far < if modest { LOOKED_AT_LOW } else { LOOKED_AT } && fine,
            shades: frame.globals.cascades.map(|c| within(&sides_of(&c), eye, low, high)),
        };
        // From afar he is thinner than a texel of the farthest shadows
        self.show.shades[3] = false;
    }
    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        if !self.show.shades[cascade] || self.show.seen && cascade > 2 {
            return;
        }
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(2, &self.shadow_group, &[]);
        self.take(pass);
        self.some(pass, if self.show.sharp && cascade == 0 { &[0, 1, 2] } else { &[5] });
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        if self.show.seen {
            pass.set_bind_group(1, &self.group, &[]);
            self.take(pass);
            let parts: &[(usize, &[usize])] = if self.show.fine { &[(0, &[0]), (1, &[1]), (2, &[2, 3])] } else { &[(0, &[5])] };
            for (pipeline, which) in parts {
                pass.set_pipeline(&self.opaque[*pipeline]);
                self.some(pass, which);
            }
        }
    }
    fn glass(&self, pass: &mut wgpu::RenderPass) {
        if self.show.seen && self.show.looked_at {
            pass.set_bind_group(1, &self.group, &[]);
            self.take(pass);
            for (pipeline, which) in [(&self.skin, &[1][..]), (&self.hair, &[2, 3]), (&self.lens, &[4])] {
                pass.set_pipeline(pipeline);
                self.some(pass, which);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Half a minute of a glider that flies a circle round him, and up: what he does in each frame.
    fn watched(mut each: impl FnMut(&Manner, f64)) {
        let (mut manner, eyes) = (Manner::default(), DVec3::new(0.0, 0.0, EYES));
        for i in 0..1800 {
            let a = i as f64 / 60.0 * 0.35;
            let glider = DVec3::new(25.0 * a.sin(), 25.0 * a.cos(), 4.0 + a);
            manner.on(glider, DVec3::X, 0.0, eyes, 1.0 / 60.0, i == 0);
            let toward = glider - eyes;
            let (to, up) = (toward.x.atan2(toward.y), toward.z.atan2(toward.x.hypot(toward.y)));
            let off = short(manner.feet + manner.shoulders.at + manner.head[0].at + manner.eyes[0] - to).hypot(manner.head[1].at + manner.eyes[1] - up);
            each(&manner, off);
        }
    }

    #[test]
    fn his_eyes_stay_on_the_glider() {
        let mut worst: f64 = 0.0;
        watched(|_, off| worst = worst.max(off));
        assert!(worst < 0.05, "{worst} rad");
    }

    #[test]
    fn he_moves_without_a_jolt_and_blinks_now_and_then() {
        let (mut last, mut blinks, mut shut) = (None::<[f64; 3]>, 0, false);
        watched(|m, _| {
            let now = [m.feet, m.shoulders.at, m.head[0].at];
            if let Some(last) = last.replace(now) {
                let step = now.iter().zip(last).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(step < 0.05, "{step} rad in a frame");
            }
            assert!(m.head[0].at.abs() < 1.1 && m.eyes[0].abs() < 0.6);
            let lids = m.stance(DVec3::ZERO, DVec3::ZERO).head.w;
            assert!((-0.25..=1.0).contains(&lids), "{lids}");
            blinks += (lids > 0.9 && !shut) as u32;
            shut = lids > 0.9;
        });
        assert!((4..=16).contains(&blinks), "{blinks} blinks in half a minute");
    }

    #[test]
    fn a_file_that_ends_early_is_no_file() {
        assert!(read(&[0; 11]).is_none() && read(&[1; 64]).is_none());
    }
}
