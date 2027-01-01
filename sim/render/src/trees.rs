//! The valley's trees: where the survey saw them (sim/world/trees.py), grown by trees_grow.rs, as meshes near by and as pictures of those from
//! afar, chosen by the GPU (shaders/trees_cull.wgsl).

use glam::{UVec4, Vec4};

use crate::{
    frame::{Frame, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, DEPTH, NUMBERED},
    trees_grow::{self, Dab, Vertex, SPRAYS},
    renderer::Level,
    Assets,
};

pub const SHADERS: &[Source] = &[SPRAY, CULL, MESH, MESH_SHADOW, BAKE, FAR, FAR_SHADOW];
const SPRAY: Source = wgsl!("spray.wgsl");
const CULL: Source = wgsl!("common.wgsl", "world.wgsl", "trees.wgsl", "trees_cull.wgsl");
const MESH: Source = wgsl!("common.wgsl", "world.wgsl", "trees.wgsl", "trees_mesh.wgsl", "trees_look.wgsl", "trees_opaque.wgsl");
const MESH_SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "trees.wgsl", "trees_mesh.wgsl", "trees_shadow.wgsl");
const BAKE: Source = wgsl!("bake_common.wgsl", "trees.wgsl", "trees_mesh.wgsl", "trees_bake.wgsl");
const FAR: Source = wgsl!("common.wgsl", "world.wgsl", "trees.wgsl", "trees_look.wgsl", "trees_far.wgsl", "trees_far_opaque.wgsl");
const FAR_SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "trees.wgsl", "trees_far.wgsl", "trees_far_shadow.wgsl");

// As in shaders/trees.wgsl
const KINDS: usize = 14;
const FRAMES: u32 = 8;
const LEVELS: usize = 2;
const BINS: usize = 80;
const SPRAY_SIDE: u32 = 1024;
const INSTANCE: u64 = 16;
/// Room for instances: a level's of each kind, the pictures from afar as shaders/trees_cull.wgsl sorts them, and those of the cascades.
const NEAR_ROOM: [u32; LEVELS] = [300, 2500];
const FAR_ROOM: [u32; 7] = [15_000, 20_000, 10_000, 40_000, 100_000, 200_000, 200_000];
const NEAR_SHADOW_ROOM: [u32; 2] = [100, 700];
const FAR_SHADOW_ROOM: [u32; 4] = [100, 2_000, 30_000, 300_000];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Forest {
    place: Vec4,
    view: Vec4,
    shapes: [Vec4; KINDS],
    bins: [UVec4; BINS],
}

/// What the pictures of sprays and of trees from afar are drawn with: asked for ahead of its use, as in terrain.rs.
pub struct Tools {
    sprays: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    afar: wgpu::RenderPipeline,
}

const CORNER: wgpu::VertexBufferLayout = wgpu::VertexBufferLayout {
    array_stride: size_of::<Vertex>() as u64,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Snorm8x4, 3 => Snorm8x4, 4 => Unorm16x2, 5 => Uint8x4],
};

impl Tools {
    pub fn new(gpu: &Gpu) -> Self {
        let dab = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4];
        let layout = gpu.layout("trees from afar", wgpu::ShaderStages::VERTEX_FRAGMENT, &[bind::SAMPLER, bind::UNIFORM, bind::ARRAY, bind::ARRAY, bind::UNIFORM]);
        Self {
            sprays: picture_pipeline(gpu, "sprays", SPRAY, &[], wgpu::VertexBufferLayout { array_stride: size_of::<Dab>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &dab }),
            afar: picture_pipeline(gpu, "trees from afar", BAKE, &[&layout], CORNER),
            layout,
        }
    }
}

pub struct Trees {
    forest: Forest,
    count: u32,
    uniform: wgpu::Buffer,
    counts: wgpu::Buffer,
    /// What `counts` begins each frame with: an indexed draw's five numbers a bin.
    zero: Vec<[u32; 5]>,
    instances: wgpu::Buffer,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    numbers: wgpu::Buffer,
    cull: wgpu::ComputePipeline,
    cull_group: wgpu::BindGroup,
    /// `Into::Depth`, and `Into::Seen`.
    near: [wgpu::RenderPipeline; 2],
    near_shadow: wgpu::RenderPipeline,
    round: wgpu::RenderPipeline,
    small: wgpu::RenderPipeline,
    far_shadow: wgpu::RenderPipeline,
    near_group: wgpu::BindGroup,
    far_group: wgpu::BindGroup,
}

/// Two pictures drawn at once, albedo and normal, with their mips; `drawn` twice as wide and high as they are kept.
struct Pictures {
    /// The normals are kept half as fine when there are many pictures.
    coarser: u32,
    color: wgpu::Texture,
    normal: wgpu::Texture,
    drawn: [wgpu::Texture; 2],
    depth: wgpu::Texture,
    /// By how many mips the drawn ones are larger.
    finer: u32,
}

impl Pictures {
    fn new(gpu: &Gpu, label: &str, (w, h): (u32, u32), layers: u32, finer: u32, coarser: u32, mips: u32) -> Self {
        use wgpu::{TextureDimension::D2, TextureFormat::*, TextureUsages as U};
        let kept = |format, by: u32| gpu.texture(label, (w >> by, h >> by, layers), D2, mips - by, format, U::TEXTURE_BINDING | U::COPY_DST);
        let (big_w, big_h) = (w << finer, h << finer);
        let drawn = |format| gpu.texture(label, (big_w, big_h, 1), D2, mips + finer, format, U::TEXTURE_BINDING | U::COPY_SRC | U::RENDER_ATTACHMENT);
        let depth = gpu.texture(label, (big_w, big_h, 1), D2, 1, DEPTH, U::RENDER_ATTACHMENT);
        Self { coarser, color: kept(Rgba8UnormSrgb, 0), normal: kept(Rgba8Unorm, coarser), drawn: [drawn(Rgba8UnormSrgb), drawn(Rgba8Unorm)], depth, finer }
    }

    /// Draws one layer on a ground of `clear` (without cover), makes its mips, keeps them.
    fn layer(&self, gpu: &Gpu, layer: u32, clear: glam::Vec3, draw: impl FnOnce(&mut wgpu::RenderPass)) {
        let first = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { mip_level_count: Some(1), ..Default::default() });
        let (color, normal) = (first(&self.drawn[0]), first(&self.drawn[1]));
        let ground = |r, g, b, a| wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let on = |view, load| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pictures"),
                color_attachments: &[on(&color, ground(clear.x as f64, clear.y as f64, clear.z as f64, 0.0)), on(&normal, ground(0.5, 0.5, 0.5, 0.5))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view(&self.depth),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        for (big, kept, by) in [(&self.drawn[0], &self.color, 0), (&self.drawn[1], &self.normal, self.coarser)] {
            gpu.mips(big);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for mip in 0..kept.mip_level_count() {
                let at = |texture, mip_level, z| wgpu::TexelCopyTextureInfo { texture, mip_level, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All };
                let size = kept.size().mip_level_size(mip, wgpu::TextureDimension::D2);
                encoder.copy_texture_to_texture(at(big, mip + self.finer + by, 0), at(kept, mip, layer), wgpu::Extent3d { depth_or_array_layers: 1, ..size });
            }
            gpu.queue.submit([encoder.finish()]);
        }
    }
}

impl Pictures {
    /// All layers are there: both pictures as they are kept, squeezed. What they were drawn into is freed at once: it is half of all the memory that the start takes.
    fn done(self, gpu: &Gpu) -> [wgpu::TextureView; 2] {
        self.drawn.iter().chain([&self.depth]).for_each(wgpu::Texture::destroy);
        [self.color, self.normal].map(|t| gpu.squeezed(t).create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }))
    }
}

/// A pipeline that draws into `Pictures`.
fn picture_pipeline(gpu: &Gpu, label: &str, source: Source, layouts: &[&wgpu::BindGroupLayout], buffer: wgpu::VertexBufferLayout) -> wgpu::RenderPipeline {
    let module = gpu.shader(source);
    let layouts: Vec<_> = layouts.iter().map(|&l| Some(l)).collect();
    let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &layouts, immediate_size: 0 });
    let targets = [wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rgba8Unorm].map(|format| Some(format.into()));
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(buffer)] },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Greater), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &targets }),
        multiview_mask: None,
        cache: None,
    })
}

/// Step of a foot's height [m], and what stands for the lowest [m].
const STEP: f32 = 0.05;
const LOWEST: f32 = -1000.0;

/// The surveyed trees: how many, the side of their square, and the records as `tree_of` in shaders/trees.wgsl reads them: place, and the foot's height.
fn read(assets: &mut Assets) -> Option<(u32, f32, Vec<u8>)> {
    let bytes = assets.take("plants-trees.bin")?;
    let side = f32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?);
    let ground = assets.ground.as_deref();
    let records: Vec<[u8; 8]> = bytes.get(8..)?.as_chunks::<6>().0.iter().filter_map(|&[x0, x1, y0, y1, height, crown]| {
        let [x, y] = [[x0, x1], [y0, y1]].map(|v| (u16::from_le_bytes(v) as f64 / 65536.0 - 0.5) * side as f64);
        // The survey takes a steeple for a spruce: none stand on a roof, on the road or in the stream
        let free = ground.is_none_or(|g| !matches!(flight::Ground::surface(g, x, y), flight::Surface::Roof | flight::Surface::Asphalt | flight::Surface::Water));
        let [z0, z1] = (((ground.map_or(0.0, |g| flight::Ground::height(g, x, y)) as f32 - LOWEST) / STEP).round() as u16).to_le_bytes();
        free.then_some([x0, x1, y0, y1, z0, z1, height, crown])
    }).collect();
    Some((records.len() as u32, side, records.into_flattened()))
}

impl Trees {
    /// Grown before the survey is there, and the ground that it stands on: none without these.
    pub async fn new(gpu: &Gpu, layouts: &Layouts, tools: Tools, level: Level, assets: &mut Assets) -> Result<Option<Self>, String> {
        use wgpu::{BufferUsages as U, ShaderStages as S, VertexStepMode};
        let grown = trees_grow::trees();

        // The meshes in one buffer, and each bin's draw
        let (mut vertices, mut indices, mut meshes) = (vec![], vec![], vec![]);
        for level in (0..LEVELS).flat_map(|l| grown.iter().map(move |t| &t.levels[l])) {
            meshes.push([level.indices.len() as u32, 0, indices.len() as u32, vertices.len() as u32, 0]);
            vertices.extend_from_slice(&level.vertices);
            indices.extend_from_slice(&level.indices);
        }
        let card = [4, 0, 0, 0, 0];
        let mut zero = meshes.clone();
        zero.extend([ROUND; 2]);
        let small = zero.len()..zero.len() + FAR_ROOM.len() - 2;
        zero.extend([[0, 1, 0, 0, 0]; FAR_ROOM.len() - 2]);
        for _ in 0..NEAR_SHADOW_ROOM.len() {
            zero.extend_from_slice(&meshes[KINDS..]);
        }
        zero.extend([card; FAR_SHADOW_ROOM.len()]);
        let mut rooms: Vec<u32> = NEAR_ROOM.iter().flat_map(|&r| [r; KINDS]).collect();
        rooms.extend(FAR_ROOM);
        rooms.extend(NEAR_SHADOW_ROOM.iter().flat_map(|&r| [r; KINDS]));
        rooms.extend(FAR_SHADOW_ROOM);
        let mut bins = [UVec4::ZERO; BINS];
        let mut all = 0;
        for (bin, &room) in bins.iter_mut().zip(&rooms) {
            *bin = UVec4::new(all, room, 0, 0);
            all += room;
        }
        for bin in small.clone() {
            zero[bin][2] = 6 * bins[bin].x;
        }
        let numbers = gpu.numbers(small.map(|bin| 6 * (bins[bin].x + bins[bin].y)).max().unwrap_or(0));
        let mut shapes = [Vec4::ZERO; KINDS];
        for (s, t) in shapes.iter_mut().zip(&grown) {
            let reach = |f: fn(&Vertex) -> f32| t.levels[0].vertices.iter().map(f).fold(0.0, f32::max);
            *s = Vec4::new(t.height, t.radius, reach(|v| v.p[2]), reach(|v| v.p[0].hypot(v.p[1])));
        }
        let mut forest = Forest { place: Vec4::ZERO, view: Vec4::ZERO, shapes, bins };
        let uniform = gpu.buffer("forest", bytemuck::bytes_of(&forest), U::UNIFORM | U::COPY_DST);
        let vertices = gpu.buffer("trees", bytemuck::cast_slice(&vertices), U::VERTEX);
        let indices = gpu.buffer("trees", bytemuck::cast_slice(&indices), U::INDEX);
        let counts = gpu.empty_buffer("trees' counts", zero.len() as u64 * 20, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let instances = gpu.empty_buffer("trees drawn", all as u64 * INSTANCE, U::STORAGE | U::VERTEX);

        // The sprays' pictures
        let texture = wgpu::BindingResource::TextureView;
        let sprays = Pictures::new(gpu, "sprays", (SPRAY_SIDE, SPRAY_SIDE), SPRAYS as u32, 1, 0, SPRAY_SIDE.ilog2() + 1);
        for (i, (dabs, mean)) in trees_grow::sprays().iter().enumerate() {
            let buffer = gpu.buffer("spray", bytemuck::cast_slice(dabs), U::VERTEX);
            sprays.layer(gpu, i as u32, *mean, |pass| {
                pass.set_pipeline(&tools.sprays);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..dabs.len() as u32, 0..1);
            });
        }
        let spray_views = sprays.done(gpu);

        // The trees' pictures from afar
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() });
        // A frame's width, half its height [px]
        let frame = if level == Level::Low { 64 } else { 160 };
        let far = Pictures::new(gpu, "trees from afar", (frame * FRAMES, 2 * frame * FRAMES), KINDS as u32, 1, 1, 6);
        for (i, mesh) in meshes[..KINDS].iter().enumerate() {
            let shape = gpu.buffer("shape", bytemuck::cast_slice(&[i as u32, 0, 0, 0]), U::UNIFORM);
            let group = gpu.group(
                "trees from afar",
                &tools.layout,
                &[wgpu::BindingResource::Sampler(&sampler), uniform.as_entire_binding(), texture(&spray_views[0]), texture(&spray_views[1]), shape.as_entire_binding()],
            );
            far.layer(gpu, i as u32, glam::vec3(0.04, 0.065, 0.02), |pass| {
                pass.set_pipeline(&tools.afar);
                pass.set_bind_group(0, &group, &[]);
                pass.set_vertex_buffer(0, vertices.slice(..));
                pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(mesh[2]..mesh[2] + mesh[0], mesh[3] as i32, 0..FRAMES * FRAMES);
            });
        }
        let far_views = far.done(gpu);

        assets.need_ground().await?;
        let Some((count, side, records)) = read(assets) else { return Ok(None) };
        forest.place = Vec4::new(side, LOWEST, STEP, count as f32);
        let trees = gpu.buffer("trees' places", &records, U::STORAGE);

        let cull_layout = gpu.layout("trees' choice", S::COMPUTE, &[bind::UNIFORM, bind::READ, bind::WRITE, bind::WRITE]);
        let layout = gpu.layout("trees", S::VERTEX_FRAGMENT, &[bind::UNIFORM, bind::READ, bind::ARRAY, bind::ARRAY, bind::READ]);
        let group = |views: &[wgpu::TextureView; 2]| {
            let of = wgpu::BindingResource::TextureView;
            gpu.group("trees", &layout, &[uniform.as_entire_binding(), trees.as_entire_binding(), of(&views[0]), of(&views[1]), instances.as_entire_binding()])
        };
        let placed = |first| [(first, wgpu::VertexFormat::Uint32, 0), (first + 1, wgpu::VertexFormat::Float32, 4), (first + 2, wgpu::VertexFormat::Float32x2, 8)].map(|(shader_location, format, offset)| wgpu::VertexAttribute { shader_location, format, offset });
        let (placed_near, placed_far) = (placed(6), placed(0));
        let instance = |attributes| Some(wgpu::VertexBufferLayout { array_stride: INSTANCE, step_mode: VertexStepMode::Instance, attributes });
        let near_buffers = [Some(CORNER), instance(&placed_near)];
        let far_buffers = [instance(&placed_far), NUMBERED];
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let into = Into::Shadow;
        let opaque = [&layouts.land, &layout];
        let shadow = [&layouts.plain, &layouts.cascade, &layout];
        Ok(Some(Self {
            forest,
            count,
            cull: gpu.compute("trees' choice", CULL, &[&layouts.land, &cull_layout], "main"),
            cull_group: gpu.group("trees' choice", &cull_layout, &[uniform.as_entire_binding(), trees.as_entire_binding(), counts.as_entire_binding(), instances.as_entire_binding()]),
            near: [("fs_depth", Into::Depth), ("fs", Into::Seen)].map(|(fs, into)| gpu.draw(Draw { label: "trees", source: MESH, layouts: &opaque, buffers: &near_buffers, fs: Some(fs), into, ..Default::default() })),
            near_shadow: gpu.draw(Draw { label: "trees' shadows", source: MESH_SHADOW, layouts: &shadow, buffers: &near_buffers, into, ..Default::default() }),
            small: gpu.draw(Draw { label: "small trees", source: FAR, layouts: &opaque, buffers: &[None, NUMBERED], vs: "vs_small", ..Default::default() }),
            round: gpu.draw(Draw { label: "round trees", source: FAR, layouts: &opaque, buffers: &far_buffers, vs: "vs_round", ..Default::default() }),
            far_shadow: gpu.draw(Draw { label: "trees' shadows afar", source: FAR_SHADOW, layouts: &shadow, buffers: &far_buffers, topology: strip, into, ..Default::default() }),
            near_group: group(&spray_views),
            far_group: group(&far_views),
            uniform,
            counts,
            zero,
            instances,
            vertices,
            indices,
            numbers,
        }))
    }

    /// Bins one after another: meshes, or pictures from afar.
    fn draw(&self, pass: &mut wgpu::RenderPass, group: u32, pipeline: &wgpu::RenderPipeline, meshes: bool, bins: std::ops::Range<usize>) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(group, if meshes { &self.near_group } else { &self.far_group }, &[]);
        if meshes {
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        } else {
            pass.set_vertex_buffer(1, self.numbers.slice(..));
        }
        for bin in bins {
            let b = self.forest.bins[bin];
            let instances = self.instances.slice(b.x as u64 * INSTANCE..(b.x + b.y) as u64 * INSTANCE);
            pass.set_vertex_buffer(u32::from(meshes), instances);
            if meshes {
                pass.draw_indexed_indirect(&self.counts, bin as u64 * 20);
            } else {
                pass.draw_indirect(&self.counts, bin as u64 * 20);
            }
        }
    }
}

const FAR_BIN: usize = LEVELS * KINDS;
const SHADOW_BIN: usize = FAR_BIN + FAR_ROOM.len();
/// As vs_round of shaders/trees_far_opaque.wgsl counts its corners.
const ROUND: [u32; 5] = [4 * 5 * 6, 0, 0, 0, 0];

impl Layer for Trees {
    fn name(&self) -> &'static str {
        "trees"
    }

    fn prepare(&mut self, frame: &mut Frame) {
        let g = frame.globals;
        let near = match frame.quality.level {
            Level::Low => 2.2,
            Level::Medium => 1.6,
            Level::High => 1.3,
            Level::Ultra => 0.6,
        };
        self.forest.view = Vec4::new(g.size.y / (2.0 * g.lens.x), 750.0 * near, 460.0 * near, if frame.quality.level == Level::Low { 0.0 } else { 2.0 });
        frame.gpu.queue.write_buffer(&self.uniform, 0, &bytemuck::bytes_of(&self.forest)[..32]);
        frame.gpu.queue.write_buffer(&self.counts, 0, bytemuck::cast_slice(&self.zero));
        let mut pass = frame.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("trees"), timestamp_writes: None });
        pass.set_bind_group(0, frame.land, &[]);
        pass.set_bind_group(1, &self.cull_group, &[]);
        pass.set_pipeline(&self.cull);
        pass.dispatch_workgroups(64, self.count.div_ceil(4096), 1);
    }

    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        if cascade < self.forest.view.w as usize {
            let near = SHADOW_BIN + cascade * KINDS;
            self.draw(pass, 2, &self.near_shadow, true, near..near + KINDS);
        } else {
            let far = SHADOW_BIN + 2 * KINDS + cascade;
            self.draw(pass, 2, &self.far_shadow, false, far..far + 1);
        }
    }

    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        for near in &self.near {
            self.draw(pass, 1, near, true, 0..FAR_BIN);
        }
        self.draw(pass, 1, &self.round, false, FAR_BIN..FAR_BIN + 2);
        self.draw(pass, 1, &self.small, false, FAR_BIN + 2..SHADOW_BIN);
    }
}
