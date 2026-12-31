//! The meadow's grass and flowers. The GPU places, culls and bends them (shaders/grass_place.wgsl), then draws what it counted.

use glam::{Mat4, Vec4};

use crate::{
    airplane::to_world,
    frame::{Frame, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, HDR},
    renderer::Level,
    grass_heads::{meshes, Vertex, KINDS},
};

pub const SHADERS: &[Source] = &[LEAN, PLACE, BLADES, FAR_BLADES, BLADES_SHADOW, HEADS, HEADS_SHADOW];
const LEAN: Source = wgsl!("common.wgsl", "world.wgsl", "meadow.wgsl", "grass_lean.wgsl");
const PLACE: Source = wgsl!("common.wgsl", "world.wgsl", "meadow.wgsl", "grass_place.wgsl");
const BLADES: Source = wgsl!("common.wgsl", "world.wgsl", "meadow.wgsl", "grass.wgsl", "grass_opaque.wgsl");
const FAR_BLADES: Source = wgsl!("common.wgsl", "world.wgsl", "meadow.wgsl", "grass.wgsl", "grass_opaque.wgsl", "grass_far.wgsl");
const BLADES_SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "grass.wgsl", "grass_shadow.wgsl");
const HEADS: Source = wgsl!("common.wgsl", "heads.wgsl", "heads_opaque.wgsl");
const HEADS_SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "heads.wgsl", "heads_shadow.wgsl");

// As in shaders/grass_place.wgsl
const LEVELS: u32 = 8;
const TILES: u32 = 48;
const TILE_ROOM: u64 = 16384;
const BLADE_ROOM: [u64; 4] = [50_000, 150_000, 300_000, 60_000];
const HEAD_ROOM: u64 = 12_000;
const BLADE_BYTES: u64 = 48;
const HEAD_BYTES: u64 = 48;
/// Vertices of a blade's strip, two a row: near to far, and for the shadow.
const BLADE_VERTICES: [u32; 4] = [14, 8, 0, 8];
/// The bin of the far ones: they are single triangles, drawn without instances, of which each would cost as much as many vertices.
const FAR: usize = 2;
const LEAN_TEXELS: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    airplane: Mat4,
    feet: Vec4,
    reach: Vec4,
    far: Vec4,
}

pub struct Grass {
    lean: wgpu::ComputePipeline,
    choose: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    lean_groups: [wgpu::BindGroup; 2],
    tile_group: wgpu::BindGroup,
    count_group: wgpu::BindGroup,
    place_groups: [wgpu::BindGroup; 2],
    params: wgpu::Buffer,
    tile_count: wgpu::Buffer,
    counts: wgpu::Buffer,
    /// What `counts` begins each frame with.
    zero: Vec<[u32; 4]>,
    blades: wgpu::Buffer,
    heads: wgpu::Buffer,
    meshes: wgpu::Buffer,
    opaque: [wgpu::RenderPipeline; 2],
    far: wgpu::RenderPipeline,
    far_group: wgpu::BindGroup,
    shadow: [wgpu::RenderPipeline; 2],
    frame: usize,
}

impl Grass {
    pub fn new(gpu: &Gpu, layouts: &Layouts) -> Self {
        use wgpu::{BufferUsages as U, ShaderStages, VertexStepMode};
        let compute = ShaderStages::COMPUTE;
        let lean_layout = gpu.layout("lean", compute, &[bind::TEXTURE, bind::storage(HDR, wgpu::TextureViewDimension::D2)]);
        let tile_layout = gpu.layout("grass tiles", compute, &[bind::UNIFORM, bind::WRITE]);
        let count_layout = gpu.layout("grass tiles' count", compute, &[bind::WRITE]);
        let place_layout = gpu.layout("grass", compute, &[bind::WRITE, bind::WRITE, bind::WRITE, bind::TEXTURE]);
        let lean = [0, 1].map(|_| view(&gpu.target("lean", (LEAN_TEXELS, LEAN_TEXELS), HDR, wgpu::TextureUsages::STORAGE_BINDING)));
        let texture = wgpu::BindingResource::TextureView;

        let (vertices, parts) = meshes();
        let mut zero: Vec<[u32; 4]> = BLADE_VERTICES.iter().map(|&n| [n, 0, 0, 0]).collect();
        zero[FAR] = [0, 1, 3 * BLADE_ROOM[..FAR].iter().sum::<u64>() as u32, 0];
        zero.extend(parts.iter().map(|&[first, count]| [count, 0, first, 0]));
        let made = U::STORAGE | U::VERTEX;
        let params = gpu.empty_buffer("grass", size_of::<Params>() as u64, U::UNIFORM | U::COPY_DST);
        let tiles = gpu.empty_buffer("grass tiles", TILE_ROOM * 16, U::STORAGE);
        let tile_count = gpu.empty_buffer("grass tiles' count", 16, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let counts = gpu.empty_buffer("grass counts", zero.len() as u64 * 16, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let blades = gpu.empty_buffer("blades", BLADE_ROOM.iter().sum::<u64>() * BLADE_BYTES, made);
        let heads = gpu.empty_buffer("flowers", 2 * KINDS as u64 * HEAD_ROOM * HEAD_BYTES, made);

        let blade = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Unorm8x4, 3 => Float16x2, 4 => Float16x2, 5 => Unorm8x4];
        let blade = [Some(wgpu::VertexBufferLayout { array_stride: BLADE_BYTES, step_mode: VertexStepMode::Instance, attributes: &blade })];
        let head = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x2, 3 => Unorm8x4, 4 => Float32];
        let mesh = wgpu::vertex_attr_array![5 => Float32x3, 6 => Float32x3, 7 => Unorm8x4];
        let head = [
            Some(wgpu::VertexBufferLayout { array_stride: HEAD_BYTES, step_mode: VertexStepMode::Instance, attributes: &head }),
            Some(wgpu::VertexBufferLayout { array_stride: size_of::<Vertex>() as u64, step_mode: VertexStepMode::Vertex, attributes: &mesh }),
        ];
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let opaque = |source, buffers, topology| gpu.draw(Draw { label: "grass", source, layouts: &[&layouts.world], buffers, topology, ..Default::default() });
        let shadow = |source, buffers, topology| {
            gpu.draw(Draw { label: "grass's shadow", source, layouts: &[&layouts.plain, &layouts.cascade], fs: None, buffers, topology, into: Into::Shadow, ..Default::default() })
        };
        let list = wgpu::PrimitiveTopology::TriangleList;
        let far_layout = gpu.layout("far blades", ShaderStages::VERTEX, &[bind::READ]);
        let far_group = gpu.group("far blades", &far_layout, &[blades.as_entire_binding()]);
        Self {
            far: gpu.draw(Draw { label: "far blades", source: FAR_BLADES, vs: "vs_far", layouts: &[&layouts.world, &far_layout], ..Default::default() }),
            far_group,
            lean: gpu.compute("lean", LEAN, &[&layouts.world, &lean_layout], "main"),
            choose: gpu.compute("grass tiles", PLACE, &[&layouts.world, &tile_layout, &count_layout], "choose"),
            place: gpu.compute("grass", PLACE, &[&layouts.world, &tile_layout, &place_layout], "place"),
            lean_groups: [0, 1].map(|k| gpu.group("lean", &lean_layout, &[texture(&lean[k]), texture(&lean[1 - k])])),
            tile_group: gpu.group("grass tiles", &tile_layout, &[params.as_entire_binding(), tiles.as_entire_binding()]),
            count_group: gpu.group("grass tiles' count", &count_layout, &[tile_count.as_entire_binding()]),
            place_groups: [0, 1].map(|k: usize| gpu.group("grass", &place_layout, &[counts.as_entire_binding(), blades.as_entire_binding(), heads.as_entire_binding(), texture(&lean[1 - k])])),
            params,
            tile_count,
            counts,
            zero,
            blades,
            heads,
            meshes: gpu.buffer("flowers", bytemuck::cast_slice(&vertices), U::VERTEX),
            opaque: [opaque(BLADES, &blade, strip), opaque(HEADS, &head, list)],
            shadow: [shadow(BLADES_SHADOW, &blade, strip), shadow(HEADS_SHADOW, &head, list)],
            frame: 0,
        }
    }

    /// Draws some bins of the blades, and the flowers near by or all.
    fn draw(&self, pass: &mut wgpu::RenderPass, pipelines: &[wgpu::RenderPipeline; 2], bins: std::ops::Range<usize>, far_heads: bool) {
        pass.set_pipeline(&pipelines[0]);
        let skip = crate::knob(4) as u32; // KNOB
        for i in bins {
            if skip >> i & 1 == 1 { continue; } // KNOB
            let at = BLADE_ROOM[..i].iter().sum::<u64>();
            pass.set_vertex_buffer(0, self.blades.slice(at * BLADE_BYTES..(at + BLADE_ROOM[i]) * BLADE_BYTES));
            pass.draw_indirect(&self.counts, i as u64 * 16);
        }
        pass.set_pipeline(&pipelines[1]);
        pass.set_vertex_buffer(1, self.meshes.slice(..));
        if skip >> 4 & 1 == 1 { return; } // KNOB
        for i in (0..2 * KINDS).step_by(if far_heads { 1 } else { 2 }) {
            let from = i as u64 * HEAD_ROOM * HEAD_BYTES;
            pass.set_vertex_buffer(0, self.heads.slice(from..from + HEAD_ROOM * HEAD_BYTES));
            pass.draw_indirect(&self.counts, (BLADE_ROOM.len() + i) as u64 * 16);
        }
    }
}

impl Layer for Grass {
    fn name(&self) -> &'static str {
        "grass"
    }

    fn prepare(&mut self, frame: &mut Frame) {
        let pose = &frame.scene.airplane;
        let g = frame.globals;
        // To what distance every blade is there [m], and where the last ones end
        let (blades, end) = match frame.quality.level {
            Level::Low => (1.3, 120.0),
            Level::Medium => (1.6, 200.0),
            Level::High => (2.2, 300.0),
            Level::Ultra => (3.5, 400.0),
        };
        let params = Params {
            airplane: to_world(pose).inverse().as_mat4(),
            feet: Vec4::new(-0.4, -0.3, 0.32, 1.0),
            reach: Vec4::new(0.023, blades, 0.16, 5.0 * blades),
            far: Vec4::new(end, g.size.y / (2.0 * g.lens.x), 0.35 * end, 0.0),
        };
        let queue = &frame.gpu.queue;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.tile_count, 0, bytemuck::cast_slice(&[0u32, 1, 1, 0]));
        queue.write_buffer(&self.counts, 0, bytemuck::cast_slice(&self.zero));
        let k = self.frame % 2;
        self.frame += 1;
        let mut pass = frame.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grass"), timestamp_writes: None });
        pass.set_bind_group(0, frame.world, &[]);
        pass.set_pipeline(&self.lean);
        pass.set_bind_group(1, &self.lean_groups[k], &[]);
        pass.dispatch_workgroups(LEAN_TEXELS / 8, LEAN_TEXELS / 8, 1);
        pass.set_pipeline(&self.choose);
        pass.set_bind_group(1, &self.tile_group, &[]);
        pass.set_bind_group(2, &self.count_group, &[]);
        pass.dispatch_workgroups(TILES / 8, TILES / 8, LEVELS * 2);
        pass.set_pipeline(&self.place);
        pass.set_bind_group(2, &self.place_groups[k], &[]);
        pass.dispatch_workgroups_indirect(&self.tile_count, 0);
    }

    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        if cascade == 0 {
            self.draw(pass, &self.shadow, 3..4, false);
        }
    }

    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        self.draw(pass, &self.opaque, 0..FAR, true);
        if crate::knob(4) as u32 >> 2 & 1 == 0 { // KNOB
        pass.set_pipeline(&self.far);
        pass.set_bind_group(1, &self.far_group, &[]);
        pass.draw_indirect(&self.counts, FAR as u64 * 16);
        } // KNOB
    }
}
