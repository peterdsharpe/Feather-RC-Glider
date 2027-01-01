//! The ground: heights and colors of the valley in four squares, one within the other (sim/world/layers.py), drawn as tiles that are finer the
//! nearer they are and go over into one another; the materials near by; and the mountains' shadow.

use std::collections::HashMap;

use flight::Ground as _;
use glam::{DVec3, Vec2, Vec3, Vec4, Vec4Swizzles};

use crate::{
    assets::Picture,
    frame::{Frame, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, HDR},
    renderer::{begin, Level},
    Assets,
};

pub const SHADERS: &[Source] = &[GROUND, NORMALS, COARSE, SHADE];
const GROUND: Source = wgsl!("common.wgsl", "world.wgsl", "materials.wgsl", "meadow.wgsl", "ground.wgsl", "ground_low.wgsl", "terrain.wgsl");
const NORMALS: Source = wgsl!("terrain_normals.wgsl");
const COARSE: Source = wgsl!("terrain_coarse.wgsl");
const SHADE: Source = wgsl!("common.wgsl", "terrain_shade.wgsl");

/// Layers of the materials' arrays, as in shaders/materials.wgsl; files `world-<name>-color.avif` and `-shape.avif`.
const MATERIALS: [&str; 15] =
    ["grass", "soil", "gravel", "rock", "scree", "asphalt", "forest", "snow", "cliff", "planks", "grey", "slate", "shingle", "plaster", "clumps"];

/// The finest tiles' side [m], and squares along any tile's, at the low level and at the others (terrain.wgsl).
const FINEST: f64 = 16.0;
const SQUARES: [u32; 2] = [16, 32];
/// How many of its sides away a tile is still drawn: under 4.2 one begins to go over into the next before its neighbor has come to it (the test below).
const REACH: f64 = 4.5;
/// Of the largest tiles, nine of which cover the widest square, over the finest.
const LEVELS: u32 = 11;
/// West and south edge of the middle one of the nine [m]: half a tile from the origin, and on the finest heights.
const CORNER: f64 = -16384.0 + 0.25;

/// What every pass can read of the ground (shaders/world.wgsl).
pub struct Textures {
    pub height: [wgpu::Texture; 2],
    pub color: [wgpu::Texture; 2],
    pub cover: wgpu::Texture,
    pub shade: wgpu::Texture,
    pub open: wgpu::Texture,
    pub meadow: wgpu::Texture,
}

impl Textures {
    /// The maps from the files, plain ones for those that are not there.
    pub fn new(gpu: &Gpu, level: Level, assets: &mut Assets) -> Self {
        let height = [0, 1].map(|k| heights(gpu, assets.ground.as_deref().and_then(|g| g.layers().get(k))));
        let color = [0, 1].map(|k| picture_or(gpu, level, assets.take_picture(&format!("world-color-{k}.avif"))));
        let cover = match assets.ground.as_deref().map(|g| g.cover()).filter(|c| !c.is_empty()) {
            Some(bytes) => {
                let side = (bytes.len() / 4).isqrt() as u32;
                let t = gpu.target("ground cover", (side, side), wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::COPY_DST);
                gpu.write(&t, 0, 0, bytes);
                t
            }
            None => plain(gpu, "ground cover", wgpu::TextureFormat::Rgba8Unorm, &[1, 255, 255, 0]),
        };
        let side = if level == Level::Low { 768 } else { 1536 };
        let made = wgpu::TextureUsages::STORAGE_BINDING;
        Self {
            height,
            color,
            cover,
            shade: gpu.texture("ground shade", (side, side, 2), wgpu::TextureDimension::D2, 1, HDR, made | wgpu::TextureUsages::TEXTURE_BINDING),
            meadow: crate::grass::clumps(gpu),
            open: gpu.target("ground open", (side, side), wgpu::TextureFormat::Rgba8Unorm, made),
        }
    }
}

/// The materials near by, colors and shapes, for the ground and what is built of them.
pub struct Materials {
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
}

impl Materials {
    pub fn new(gpu: &Gpu, level: Level, assets: &mut Assets) -> Self {
        let mut array = |kind: &str, srgb| {
            let pictures: Vec<_> = MATERIALS.iter().filter_map(|name| assets.take_picture(&format!("world-{name}-{kind}.avif"))).collect();
            if pictures.len() == MATERIALS.len() {
                gpu.squeezed(lighter(gpu, level, gpu.pictures("materials", &pictures.iter().collect::<Vec<_>>(), srgb)))
            } else {
                let format = if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
                plain(gpu, "materials", format, &[128, 128, 128, 128])
            }
        };
        let textures = [array("color", true), array("shape", false)];
        let views = textures.each_ref().map(|t| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }));
        let layout = gpu.layout("materials", wgpu::ShaderStages::FRAGMENT, &[bind::ARRAY; 2]);
        let group = gpu.group("materials", &layout, &views.each_ref().map(wgpu::BindingResource::TextureView));
        Self { layout, group }
    }
}

/// A texture of one texel.
fn plain(gpu: &Gpu, label: &str, format: wgpu::TextureFormat, texel: &[u8]) -> wgpu::Texture {
    let t = gpu.target(label, (1, 1), format, wgpu::TextureUsages::COPY_DST);
    gpu.write(&t, 0, 0, texel);
    t
}

fn picture_or(gpu: &Gpu, level: Level, picture: Option<Picture>) -> wgpu::Texture {
    picture.map_or_else(|| plain(gpu, "ground", wgpu::TextureFormat::Rgba8UnormSrgb, &[62, 84, 38, 255]), |p| gpu.squeezed(lighter(gpu, level, gpu.picture("ground", &p, true))))
}

/// At the low level a texture without its largest mip, a quarter of the memory.
fn lighter(gpu: &Gpu, level: Level, picture: wgpu::Texture) -> wgpu::Texture {
    if level > Level::Low || picture.mip_level_count() < 3 {
        return picture;
    }
    let (w, h, layers) = (picture.width() / 2, picture.height() / 2, picture.depth_or_array_layers());
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let small = gpu.texture("half", (w, h, layers), wgpu::TextureDimension::D2, picture.mip_level_count() - 1, picture.format(), usage);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for mip in 0..small.mip_level_count() {
        let size = wgpu::Extent3d { width: (w >> mip).max(1), height: (h >> mip).max(1), depth_or_array_layers: layers };
        let at = |texture, mip_level| wgpu::TexelCopyTextureInfo { texture, mip_level, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All };
        encoder.copy_texture_to_texture(at(&picture, mip + 1), at(&small, mip), size);
    }
    gpu.queue.submit([encoder.finish()]);
    picture.destroy();
    small
}

/// Heights with their mips, each the mean of four; one flat texel if there are none.
fn heights(gpu: &Gpu, layer: Option<&flight::ground::Heights>) -> wgpu::Texture {
    let Some(layer) = layer else { return plain(gpu, "ground height", wgpu::TextureFormat::R32Float, &[0; 4]) };
    let mut n = layer.cells;
    let mips = 7.min(n.ilog2());
    let t = gpu.texture(
        "ground height",
        (n as u32, n as u32, 1),
        wgpu::TextureDimension::D2,
        mips,
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    gpu.write(&t, 0, 0, bytemuck::cast_slice(&layer.values));
    let mut values = std::borrow::Cow::Borrowed(&layer.values);
    for mip in 1..mips {
        let half = n / 2;
        let mut next = Vec::with_capacity(half * half);
        for y in 0..half {
            let (a, b) = (&values[2 * y * n..][..2 * half], &values[(2 * y + 1) * n..][..2 * half]);
            next.extend(a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0).map(|(a, b)| (a[0] + a[1] + b[0] + b[1]) / 4.0));
        }
        gpu.write(&t, mip, 0, bytemuck::cast_slice(&next));
        (values, n) = (std::borrow::Cow::Owned(next), half);
    }
    t
}

/// A tile of the ground as `Tile` in terrain.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Tile {
    corner: [f32; 2],
    step: f32,
    reach: f32,
    over: f32,
    spare: f32,
}

const MOST_TILES: usize = 4096;

/// How the tiles are drawn: at the low level, or at the others.
struct Look {
    pipeline: wgpu::RenderPipeline,
    indices: wgpu::Buffer,
    count: u32,
}

impl Look {
    fn new(gpu: &Gpu, layouts: [&wgpu::BindGroupLayout; 3], low: bool) -> Self {
        let n = SQUARES[!low as usize];
        let across = n + 1;
        let indices: Vec<u16> = (0..n * n)
            .flat_map(|i| {
                let a = (i / n) * across + i % n;
                // The diagonal turns from square to square, so that a slope has no grain
                let [b, c, d] = [a + 1, a + across, a + across + 1];
                if (i / n + i % n) % 2 == 0 { [a, b, d, a, d, c] } else { [a, b, c, b, d, c] }
            })
            .map(|i| i as u16)
            .collect();
        let (vs, fs) = if low { ("vs_low", "fs_low") } else { ("vs", "fs") };
        Self {
            pipeline: gpu.draw(Draw { label: "ground", source: GROUND, layouts: &layouts, vs, fs: Some(fs), cull: Some(wgpu::Face::Back), ..Default::default() }),
            indices: gpu.buffer("tiles' indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            count: indices.len() as u32,
        }
    }
}

pub struct Terrain {
    /// Of the low level, which a flight may have to fall back to at once, and of the others, made when it is first asked for.
    looks: [Option<Look>; 2],
    /// Which of them this frame is drawn in.
    look: usize,
    layouts: [wgpu::BindGroupLayout; 3],
    group: wgpu::BindGroup,
    materials: wgpu::BindGroup,
    tiles: wgpu::Buffer,
    count: u32,
    /// Lowest and highest of the ground on a tile, by level and place: found once.
    spans: HashMap<(u32, i32, i32), (f32, f32)>,
    heights: Option<std::rc::Rc<flight::ground::Terrain>>,
    shade: Shade,
}

impl Terrain {
    pub fn new(gpu: &Gpu, layouts: &Layouts, level: Level, shared: &Textures, materials: &Materials, assets: &mut Assets) -> Self {
        let ground = assets.ground.clone();
        let layer = |k: usize| ground.as_deref().and_then(|g| g.layers().get(k));
        let far = [2, 3].map(|k| heights(gpu, layer(k)));
        let color = [2, 3].map(|k| picture_or(gpu, level, assets.take_picture(&format!("world-color-{k}.avif"))));
        let all = [&shared.height[0], &shared.height[1], &far[0], &far[1]];
        let normals: Vec<_> = all.iter().enumerate().map(|(k, t)| lighter(gpu, level, normals(gpu, t, layer(k).map_or(1.0, |l| l.half as f32)))).collect();
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let mut types = vec![(0, both, bind::READ), (1, wgpu::ShaderStages::VERTEX, bind::EXACT), (2, wgpu::ShaderStages::VERTEX, bind::EXACT)];
        types.extend((3..9).map(|i| (i, both, bind::TEXTURE)));
        types.push((9, wgpu::ShaderStages::FRAGMENT, bind::READ));
        let layout = gpu.layout_of("ground", &types);
        let tiles = gpu.empty_buffer("tiles", (MOST_TILES * size_of::<Tile>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let views: Vec<_> = far.iter().chain(&normals).chain(&color).map(view).collect();
        let mut resources = vec![tiles.as_entire_binding()];
        resources.extend(views.iter().map(wgpu::BindingResource::TextureView));
        let road = gpu.buffer("road", bytemuck::cast_slice(&through_road(assets).unwrap_or(vec![1e6; 4])), wgpu::BufferUsages::STORAGE);
        resources.push(road.as_entire_binding());
        let group = gpu.group("ground", &layout, &resources);

        let shade = Shade::new(gpu, layouts, shared, &all);
        let layouts = [layouts.land.clone(), layout, materials.layout.clone()];
        let look = (level > Level::Low) as usize;
        let looks = [true, false].map(|low| (low || look == 1).then(|| Look::new(gpu, layouts.each_ref(), low)));
        Self {
            looks,
            look,
            layouts,
            group,
            materials: materials.group.clone(),
            tiles,
            count: 0,
            spans: HashMap::new(),
            heights: ground,
            shade,
        }
    }
}

/// The axis of the road through the valley, as sim/world/cover.py has it (`through_road` in shaders/ground.wgsl).
fn through_road(assets: &Assets) -> Option<Vec<f32>> {
    let text = std::str::from_utf8(assets.get("world.json")?).ok()?;
    let (_, list) = text.split_once("\"road\": [")?;
    list.split_once(']')?.0.split(',').map(|v| v.trim().parse().ok()).collect()
}

/// The lowest and highest of the ground on a tile.
fn span(ground: &flight::ground::Terrain, level: u32, x: i32, y: i32) -> (f32, f32) {
    let side = side(level);
    let (mut low, mut high) = (f64::MAX, f64::MIN);
    for i in 0..81 {
        let h = ground.height((x as f64 + (i % 9) as f64 / 8.0) * side + CORNER, (y as f64 + (i / 9) as f64 / 8.0) * side + CORNER);
        (low, high) = (low.min(h), high.max(h));
    }
    let slack = 0.25 * (high - low) + 1.0; // What stands between the places looked at
    ((low - slack) as f32, (high + slack) as f32)
}

/// The tiles to draw: a tile is split in four where any of it is nearer than the reach of the next finer level. `over`: height of the eye over the
/// ground; `sides`: planes that what is seen lies within; `span`: lowest and highest of a tile.
fn choose(eye: DVec3, over: f64, detail: f64, squares: u32, sides: &[Vec4], mut span: impl FnMut(u32, i32, i32) -> (f32, f32)) -> Vec<Tile> {
    let mut found: Vec<(f64, Tile)> = vec![];
    let mut open: Vec<(u32, i32, i32)> = (0..9).map(|i| (LEVELS, i % 3 - 1, i / 3 - 1)).collect();
    while let Some((level, x, y)) = open.pop() {
        let s = side(level);
        let (west, south) = (x as f64 * s + CORNER, y as f64 * s + CORNER);
        let (low, high) = span(level, x, y);
        let least = Vec3::new((west - eye.x) as f32, (south - eye.y) as f32, low - eye.z as f32);
        let most = Vec3::new(least.x + s as f32, least.y + s as f32, high - eye.z as f32);
        if sides.iter().any(|p| p.dot(Vec3::select(p.xyz().cmpgt(Vec3::ZERO), most, least).extend(1.0)) < 0.0) {
            continue;
        }
        let out = |v: f64, from: f64| (from - v).max(v - from - s).max(0.0);
        let near = DVec3::new(out(eye.x, west), out(eye.y, south), over).length();
        if level > 0 && near < reach(level - 1, detail) {
            open.extend((0..4).map(|i| (level - 1, 2 * x + (i & 1), 2 * y + (i >> 1))));
        } else if found.len() < MOST_TILES {
            found.push((near, Tile { corner: [west as f32, south as f32], step: (s / squares as f64) as f32, reach: reach(level, detail) as f32, over: over as f32, spare: 0.0 }));
        }
    }
    // The nearest first: what they hide is then not painted
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.into_iter().map(|t| t.1).collect()
}

/// Side of a tile of a level [m].
fn side(level: u32) -> f64 {
    FINEST * (1u32 << level) as f64
}
/// To what distance a level is drawn [m].
fn reach(level: u32, detail: f64) -> f64 {
    side(level) * detail
}

impl Layer for Terrain {
    fn name(&self) -> &'static str {
        "terrain"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        self.look = (frame.quality.level > Level::Low) as usize;
        self.looks[self.look].get_or_insert_with(|| Look::new(frame.gpu, self.layouts.each_ref(), self.look == 0));
        let eye = frame.scene.camera.position;
        let under = self.heights.as_deref().map_or(0.0, |g| g.height(eye.x, eye.y));
        // A long lens sees farther tiles larger
        let detail = REACH * (0.45 / (frame.scene.camera.fov / 2.0).tan()).clamp(1.0, 3.0);
        let rows = frame.globals.view_proj_plain.transpose();
        let sides = [rows.w_axis + rows.x_axis, rows.w_axis - rows.x_axis, rows.w_axis + rows.y_axis, rows.w_axis - rows.y_axis];
        let (heights, spans) = (&self.heights, &mut self.spans);
        let tiles = choose(eye, eye.z - under, detail, SQUARES[self.look], &sides, |level, x, y| {
            heights.as_deref().map_or((0.0, 0.0), |g| *spans.entry((level, x, y)).or_insert_with(|| span(g, level, x, y)))
        });
        self.count = tiles.len() as u32;
        frame.gpu.queue.write_buffer(&self.tiles, 0, bytemuck::cast_slice(&tiles));
        self.shade.prepare(frame);
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        let Some(look) = &self.looks[self.look] else { return };
        pass.set_pipeline(&look.pipeline);
        pass.set_bind_group(1, &self.group, &[]);
        pass.set_bind_group(2, &self.materials, &[]);
        pass.set_index_buffer(look.indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..look.count, 0, 0..self.count);
    }
}

/// Slopes east and north of a square of heights, with mips: what the ground's normals are made of.
fn normals(gpu: &Gpu, heights: &wgpu::Texture, half: f32) -> wgpu::Texture {
    let n = heights.width();
    let slopes = gpu.texture(
        "ground slopes",
        (n, n, 1),
        wgpu::TextureDimension::D2,
        n.ilog2() + 1,
        wgpu::TextureFormat::Rg16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let cell = Vec2::splat(2.0 * half / n as f32);
    fill(gpu, NORMALS, &[&view(heights)], &slopes, bytemuck::bytes_of(&[cell, cell]));
    gpu.mips(&slopes);
    slopes
}

/// Draws one pass over the first mip and layer of a texture from others, with sixteen bytes of numbers.
fn fill(gpu: &Gpu, source: Source, from: &[&wgpu::TextureView], to: &wgpu::Texture, numbers: &[u8]) {
    let mut types = vec![bind::UNIFORM];
    types.extend(from.iter().map(|_| bind::EXACT));
    let layout = gpu.layout("fill", wgpu::ShaderStages::FRAGMENT, &types);
    let pipeline = gpu.draw(Draw { label: "fill", source, layouts: &[&layout], into: Into::Target(to.format()), ..Default::default() });
    let uniform = gpu.buffer("fill", numbers, wgpu::BufferUsages::UNIFORM);
    let mut resources = vec![uniform.as_entire_binding()];
    resources.extend(from.iter().map(|v| wgpu::BindingResource::TextureView(v)));
    let group = gpu.group("fill", &layout, &resources);
    for layer in 0..to.depth_or_array_layers() {
        let target = to.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = begin(&mut encoder, "fill", &[(&target, true)], None);
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, layer..layer + 1);
        }
        gpu.queue.submit([encoder.finish()]);
    }
}

/// The mountains' shadow over the valley, made anew as the sun moves on, and the sky's share that they leave.
struct Shade {
    sun: wgpu::ComputePipeline,
    some: wgpu::ComputePipeline,
    open: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    side: u32,
    light: Option<DVec3>,
    /// Slices of it that still have the light of before.
    left: u32,
}

/// How far the sun goes before its shadows are made anew [rad]: a tenth of its disc.
const SUN_MOVES: f64 = 0.0009;
/// Slices that it is made in, one a frame, as long as the sun only creeps; as in shaders/terrain_shade.wgsl.
const SLICES: u32 = 16;

impl Shade {
    fn new(gpu: &Gpu, layouts: &Layouts, shared: &Textures, heights: &[&wgpu::Texture; 4]) -> Self {
        // Heights that can be filtered, coarse ones, of the second to the fourth square
        let coarse = gpu.texture(
            "coarse heights",
            (1536, 1536, 3),
            wgpu::TextureDimension::D2,
            8,
            wgpu::TextureFormat::R16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let views = [1, 2, 3].map(|k| view(heights[k]));
        fill(gpu, COARSE, &views.each_ref(), &coarse, &[0; 16]);
        gpu.mips(&coarse);
        let storage = wgpu::TextureViewDimension::D2Array;
        let types = [bind::ARRAY, bind::storage(HDR, storage), bind::storage(wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureViewDimension::D2)];
        let layout = gpu.layout("shade", wgpu::ShaderStages::COMPUTE, &types);
        let array = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(storage), ..Default::default() });
        let (from, to, open) = (array(&coarse), array(&shared.shade), view(&shared.open));
        let group = gpu.group("shade", &layout, &[&from, &to, &open].map(wgpu::BindingResource::TextureView));
        let pipeline = |entry| gpu.compute("shade", SHADE, &[&layouts.plain, &layout], entry);
        Self { sun: pipeline("sun"), some: pipeline("some"), open: pipeline("open"), group, side: shared.open.width(), light: None, left: 0 }
    }

    fn prepare(&mut self, frame: &mut Frame) {
        let light = frame.globals.light.xyz().as_dvec3();
        let moved = self.light.map_or(f64::MAX, |l| l.distance(light));
        if moved > SUN_MOVES {
            self.left = SLICES;
            self.light = Some(light);
        }
        // The slice goes by the frame's number, which begins anew where the view jumps
        if self.left > 0 && frame.scene.camera.cut {
            self.left = SLICES;
        }
        if self.left == 0 {
            return;
        }
        let mut pass = frame.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mountains' shadow"), timestamp_writes: None });
        pass.set_bind_group(0, frame.plain, &[]);
        pass.set_bind_group(1, &self.group, &[]);
        let groups = self.side.div_ceil(8);
        if moved == f64::MAX {
            pass.set_pipeline(&self.open);
            pass.dispatch_workgroups(groups, groups, 1);
        }
        if moved > 20.0 * SUN_MOVES {
            pass.set_pipeline(&self.sun);
            pass.dispatch_workgroups(groups, groups, 2);
            self.left = 0;
        } else {
            pass.set_pipeline(&self.some);
            pass.dispatch_workgroups(groups, groups.div_ceil(SLICES), 2);
            self.left -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_land_once_and_go_over_into_one_another() {
        for (eye, over) in [(DVec3::new(3.0, -8.0, 1.7), 1.7), (DVec3::new(-740.0, 1210.0, 900.0), 420.0)] {
            let tiles = choose(eye, over, REACH, 32, &[], |_, _, _| (0.0, 100.0));
            let area: f64 = tiles.iter().map(|t| (t.step as f64 * 32.0).powi(2)).sum();
            assert!((area / (3.0 * side(LEVELS)).powi(2) - 1.0).abs() < 1e-9 && tiles.len() < 1500, "{}", tiles.len());
            let at = |x: f32, y: f32| tiles.iter().find(|t| (0.0..t.step * 32.0).contains(&(x - t.corner[0])) && (0.0..t.step * 32.0).contains(&(y - t.corner[1])));
            for t in &tiles {
                let s = t.step * 32.0;
                for (x, y) in [(-0.1, 0.3 * s), (s + 0.1, 0.7 * s), (0.4 * s, -0.1), (0.6 * s, s + 0.1)] {
                    let (x, y) = (t.corner[0] + x, t.corner[1] + y);
                    let Some(beside) = at(x, y).filter(|b| b.step > t.step) else { continue };
                    // Where a coarser one begins, this one has its form
                    let far = ((x as f64 - eye.x).powi(2) + (y as f64 - eye.y).powi(2) + over * over).sqrt() as f32;
                    assert!(beside.step == 2.0 * t.step && far > 0.98 * t.reach && far < 0.8 * beside.reach, "{far} of {}", t.reach);
                }
            }
        }
    }
}
