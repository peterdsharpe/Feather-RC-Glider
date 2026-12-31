//! The boulders of the meadow and of the stream's banks: places and sizes from the aerial picture (sim/world/stones.py), shapes grown here.
//! Drawn by squares of the land, in each the largest first, so that those too small to be seen are left out by the count alone.

use glam::{Vec3, Vec4};

use crate::{
    frame::{Frame, Layer, Layouts},
    gpu::{bind, wgsl, Draw, Gpu, Into, Source},
    props::{sides_of, within},
    renderer::Level,
    terrain::Materials,
    Assets,
};

pub const SHADERS: &[Source] = &[OPAQUE, SHADOW];
const OPAQUE: Source = wgsl!("common.wgsl", "world.wgsl", "materials.wgsl", "stones.wgsl", "stones_opaque.wgsl");
const SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "stones.wgsl", "stones_shadow.wgsl");

const SHAPES: usize = 7;
/// Side of a square [m].
const SQUARE: f32 = 64.0;
/// Where a square's largest stone is this many pixels wide the finer meshes begin, from the coarsest up.
const FINER: [f32; 2] = [14.0, 60.0];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stone {
    place: [f32; 4],
    turn: [f32; 4],
    shape: u32,
}

struct Square {
    first: u32,
    /// Widths of its stones, falling [m].
    sizes: Vec<f32>,
    low: Vec3,
    high: Vec3,
}

/// Which of the meshes, and which of the stones.
type Drawn = (usize, std::ops::Range<u32>);

pub struct Stones {
    opaque: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    materials: wgpu::BindGroup,
    indices: wgpu::Buffer,
    stones: wgpu::Buffer,
    /// Of each mesh, the coarsest first.
    meshes: [std::ops::Range<u32>; 3],
    squares: Vec<Square>,
    seen: Vec<Drawn>,
    shades: [Vec<Drawn>; 3],
}

/// Numbers by chance, 0 to 1, the same each time.
struct Dice(u32);
impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = (self.0 ^ (self.0 >> 15)).wrapping_mul(0x2c1b3c6d);
        ((x ^ (x >> 12)) >> 8) as f32 / 16777216.0
    }
    fn way(&mut self) -> Vec3 {
        let (z, a) = (2.0 * self.roll() - 1.0, std::f32::consts::TAU * self.roll());
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), r * a.sin(), z)
    }
}

/// A ball of triangles split in four `times` times; the places of a coarser one are the first of a finer one. Its corners, and the indices of each step from the first split on.
fn ball(times: usize) -> (Vec<Vec3>, Vec<Vec<u32>>) {
    let g = 0.5 * (1.0 + 5f32.sqrt());
    let mut places: Vec<Vec3> = [[-1.0, g, 0.0], [1.0, g, 0.0], [-1.0, -g, 0.0], [1.0, -g, 0.0], [0.0, -1.0, g], [0.0, 1.0, g], [0.0, -1.0, -g], [0.0, 1.0, -g], [g, 0.0, -1.0], [g, 0.0, 1.0], [-g, 0.0, -1.0], [-g, 0.0, 1.0]]
        .map(|p| Vec3::from_array(p).normalize())
        .to_vec();
    let mut faces: Vec<u32> = vec![
        0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
    ];
    let mut steps = vec![];
    for _ in 0..times {
        let mut halves = std::collections::HashMap::new();
        let mut half = |a: u32, b: u32| {
            *halves.entry((a.min(b), a.max(b))).or_insert_with(|| {
                places.push((places[a as usize] + places[b as usize]).normalize());
                places.len() as u32 - 1
            })
        };
        faces = faces.as_chunks::<3>().0.iter().flat_map(|&[a, b, c]| {
            let [d, e, f] = [half(a, b), half(b, c), half(c, a)];
            [a, d, f, d, b, e, f, e, c, d, e, f]
        }).collect();
        steps.push(faces.clone());
    }
    (places, steps)
}

/// A boulder: a block split along a dozen planes, its edges worn round, with beds and dents. Of each direction its place and how hollow it is there, and its normal.
fn boulder(ways: &[Vec3], dice: &mut Dice) -> Vec<Vec4> {
    let planes: Vec<Vec3> = (0..14).map(|_| dice.way() / (0.58 + 0.42 * dice.roll())).collect();
    let waves: Vec<(Vec3, f32, f32)> = (0..10).map(|k| (dice.way() * (2.5 + 1.3 * k as f32), 6.3 * dice.roll(), 0.034 / (1.0 + 0.30 * k as f32))).collect();
    let bed = dice.way().lerp(Vec3::Z, 0.7).normalize();
    let hollow = |d: Vec3| waves.iter().map(|(w, turn, size)| size * (w.dot(d) + turn).sin()).sum::<f32>();
    let place = |d: Vec3| {
        // The planes' nearest, softly: the higher the power, the sharper the edges
        let cut = planes.iter().map(|n| n.dot(d).max(0.0).powi(26)).sum::<f32>() + 0.8f32.powi(26);
        d * cut.powf(-1.0 / 26.0) * (1.0 - hollow(d) + 0.018 * (23.0 * bed.dot(d)).sin())
    };
    let places: Vec<Vec3> = ways.iter().map(|d| place(*d)).collect();
    let (low, high) = places.iter().fold((places[0], places[0]), |(l, h), p| (l.min(*p), h.max(*p)));
    let (middle, wide) = (0.5 * (low + high), (high - low).truncate().max_element());
    let scale = Vec3::new(1.0 / wide, 1.0 / wide, 1.0 / (high.z - low.z));
    ways.iter()
        .zip(&places)
        .flat_map(|(d, p)| {
            let a = d.any_orthonormal_vector() * 0.03;
            let b = d.cross(a);
            let n = (place((*d + a).normalize()) - place((*d - a).normalize())).cross(place((*d + b).normalize()) - place((*d - b).normalize()));
            [((*p - middle) * scale).extend((hollow(*d) * 11.0).clamp(0.0, 1.0)), (n / scale).normalize().extend(0.0)]
        })
        .collect()
}

impl Stones {
    pub fn new(gpu: &Gpu, layouts: &Layouts, materials: &Materials, assets: &mut Assets) -> Self {
        let mut dice = Dice(7);
        let (ways, steps) = ball(3);
        let shapes: Vec<Vec4> = (0..SHAPES).flat_map(|_| boulder(&ways, &mut dice)).collect();
        let mut meshes = [0..0, 0..0, 0..0];
        let mut indices: Vec<u32> = vec![];
        for (mesh, step) in meshes.iter_mut().zip(&steps) {
            *mesh = indices.len() as u32..(indices.len() + step.len()) as u32;
            indices.extend(step);
        }
        // Rows of x, y, width and turn, the largest first
        let file = assets.take("world-stones.bin").unwrap_or_default();
        let mut stones: Vec<((i32, i32), Stone)> = file
            .as_chunks::<16>()
            .0
            .iter()
            .map(|row| {
                let [x, y, wide, turn] = bytemuck::pod_read_unaligned::<[f32; 4]>(row);
                let ground = |x: f32, y: f32| assets.ground.as_deref().map_or(0.0, |g| flight::Ground::height(g, x as f64, y as f64)) as f32;
                // On a slope its lower side must not stand in the air
                let r = 0.4 * wide;
                let z = ground(x, y).min(0.5 * (ground(x, y) + [(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)].map(|(a, b)| ground(x + a, y + b)).into_iter().fold(f32::MAX, f32::min)));
                let stone = Stone { place: [x, y, z, wide], turn: [turn.sin(), turn.cos(), 0.5 + 0.35 * dice.roll(), dice.roll()], shape: (dice.roll() * SHAPES as f32) as u32 * 2 * ways.len() as u32 };
                (((x / SQUARE).floor() as i32, (y / SQUARE).floor() as i32), stone)
            })
            .collect();
        stones.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.place[3].total_cmp(&a.1.place[3])));
        let mut squares: Vec<Square> = vec![];
        for (i, some) in stones.chunk_by(|a, b| a.0 == b.0).scan(0, |at, some| Some((std::mem::replace(at, *at + some.len()), some))) {
            let bounds = some.iter().map(|(_, s)| (Vec3::from_slice(&s.place), s.place[3])).fold((Vec3::MAX, Vec3::MIN), |(l, h), (p, w)| (l.min(p - w), h.max(p + w)));
            squares.push(Square { first: i as u32, sizes: some.iter().map(|(_, s)| s.place[3]).collect(), low: bounds.0, high: bounds.1 });
        }
        let stones: Vec<Stone> = stones.into_iter().map(|(_, s)| s).collect();
        let layout = gpu.layout("stones", wgpu::ShaderStages::VERTEX, &[bind::READ]);
        let shapes = gpu.buffer("stones' shapes", bytemuck::cast_slice(&shapes), wgpu::BufferUsages::STORAGE);
        let group = gpu.group("stones", &layout, &[shapes.as_entire_binding()]);
        let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Uint32];
        let buffer = Some(wgpu::VertexBufferLayout { array_stride: size_of::<Stone>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &attributes });
        let draw = |label, source, layouts: &[&wgpu::BindGroupLayout], fs, into| {
            gpu.draw(Draw { label, source, layouts, fs, buffers: std::slice::from_ref(&buffer), cull: Some(wgpu::Face::Back), into, ..Default::default() })
        };
        let none = [<Stone as bytemuck::Zeroable>::zeroed()];
        Self {
            opaque: draw("stones", OPAQUE, &[&layouts.land, &layout, &materials.layout], Some("fs"), Into::Opaque),
            shadow: draw("stones' shadow", SHADOW, &[&layouts.plain, &layouts.cascade, &layout], None, Into::Shadow),
            group,
            materials: materials.group.clone(),
            indices: gpu.buffer("stones' indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            stones: gpu.buffer("stones", bytemuck::cast_slice(if stones.is_empty() { &none } else { &stones }), wgpu::BufferUsages::VERTEX),
            meshes,
            squares,
            seen: vec![],
            shades: Default::default(),
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass, drawn: &[Drawn]) {
        pass.set_vertex_buffer(0, self.stones.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (mesh, some) in drawn {
            pass.draw_indexed(self.meshes[*mesh].clone(), 0, some.clone());
        }
    }
}

impl Layer for Stones {
    fn name(&self) -> &'static str {
        "stones"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        let eye = frame.scene.camera.position.as_vec3();
        let low = frame.quality.level == Level::Low;
        let pixel = 2.0 * frame.globals.lens.x / frame.globals.size.y;
        let sides = sides_of(&frame.globals.view_proj_plain);
        let cascades = frame.globals.cascades.map(|m| sides_of(&m));
        self.seen.clear();
        self.shades.iter_mut().for_each(Vec::clear);
        for s in &self.squares {
            let far = (s.low - eye).max(eye - s.high).max(Vec3::ZERO).length();
            // Stones of at least `least`, by the mesh that the largest of them asks for at a size of `one` on the picture
            let some = |least: f32, one: f32| {
                let count = s.sizes.partition_point(|w| *w > least) as u32;
                let mesh = FINER.iter().filter(|f| s.sizes[0] > **f * one).count();
                (count > 0).then_some((mesh - usize::from(low && mesh > 0), s.first..s.first + count))
            };
            if within(&sides, eye, s.low, s.high) {
                self.seen.extend(some(if low { 2.5 } else { 1.3 } * pixel * far, pixel * far));
            }
            for (k, shades) in self.shades.iter_mut().enumerate() {
                let texel = frame.globals.cascade_texel[k];
                if far < 1.3 * crate::renderer::CASCADES[k] as f32 + 10.0 && within(&cascades[k], eye, s.low, s.high) {
                    shades.extend(some(2.5 * texel, 2.0 * texel));
                }
            }
        }
    }
    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        let Some(drawn) = self.shades.get(cascade) else { return };
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(2, &self.group, &[]);
        self.draw(pass, drawn);
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.opaque);
        pass.set_bind_group(1, &self.group, &[]);
        pass.set_bind_group(2, &self.materials, &[]);
        self.draw(pass, &self.seen);
    }
}
