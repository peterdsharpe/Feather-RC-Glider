//! The device, and short ways to make what every pass needs.

use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
    task::{Poll, Waker},
};

use wgpu::util::DeviceExt;

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Of the G-buffer (shaders/common.wgsl): albedo and occlusion; normal, roughness and kind; metal, through and coat; motion.
pub const GBUFFER: [wgpu::TextureFormat; 4] = [
    wgpu::TextureFormat::Rgba8UnormSrgb,
    wgpu::TextureFormat::Rgb10a2Unorm,
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rg16Float,
];

macro_rules! wgsl {
    ($($name:literal),* $(,)?) => { &[$(($name, include_str!(concat!("../../shaders/", $name)))),*] };
}
pub(crate) use wgsl;

/// A shader: its files, in any order, as one module (WGSL has no imports).
pub type Source = &'static [(&'static str, &'static str)];

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Of the canvas.
    pub screen: wgpu::TextureFormat,
    /// What textures are made with (`tool`), by shader and format, and what squeezes them, by format: made once.
    tools: Kept<(Source, wgpu::TextureFormat), wgpu::RenderPipeline>,
    squeeze: Kept<wgpu::TextureFormat, wgpu::ComputePipeline>,
}
type Kept<K, P> = RefCell<HashMap<K, (wgpu::BindGroupLayout, P)>>;

/// The vertex's number, as `@location(15)`: for what is drawn by `draw_indirect`, in place of `@builtin(vertex_index)`, with which Intel's driver
/// (UHD Graphics, Chrome on Windows) hung in 4 of 11 starts, and without it in none of 70. For the builtin, Chrome has to hand the shader each
/// draw's first vertex, which on Direct3D 12 the GPU writes into the root constants from the indirect buffer; that this is what the driver fails on
/// is a guess.
pub const NUMBERED: Option<wgpu::VertexBufferLayout> =
    Some(wgpu::VertexBufferLayout { array_stride: 4, step_mode: wgpu::VertexStepMode::Vertex, attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 0, shader_location: 15 }] });

/// What a pipeline draws into.
#[derive(Clone, Copy)]
pub enum Into {
    /// The G-buffer, with depth.
    Opaque,
    /// The G-buffer's depth alone, and then what of the same shapes has that depth: where many lie over one another, each pixel is written once.
    Depth,
    Seen,
    /// The shadow map: depth only, unless `fs` (for cut-out leaves).
    Shadow,
    /// Over the lit picture, tested against its depth, premultiplied.
    Glass,
    /// The same, and its motion into the G-buffer's.
    MovingGlass,
    /// A picture of the layer's own, HDR with depth and 4 samples a texel: opaque, or over it as `Glass`.
    Own { glass: bool },
    /// A whole target of its own, no depth.
    Target(wgpu::TextureFormat),
    Targets(&'static [wgpu::TextureFormat]),
}

pub struct Draw<'a> {
    pub label: &'a str,
    pub source: Source,
    pub layouts: &'a [&'a wgpu::BindGroupLayout],
    pub vs: &'a str,
    pub fs: Option<&'a str>,
    pub buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    pub topology: wgpu::PrimitiveTopology,
    pub cull: Option<wgpu::Face>,
    pub into: Into,
    /// The shader's `override`s that are not as it has them.
    pub set: &'a [(&'a str, f64)],
}

impl Default for Draw<'_> {
    fn default() -> Self {
        Self {
            label: "",
            source: &[],
            layouts: &[],
            vs: "vs",
            fs: Some("fs"),
            buffers: &[],
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull: None,
            into: Into::Opaque,
            set: &[],
        }
    }
}

impl Gpu {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, screen: wgpu::TextureFormat) -> Self {
        Self { device, queue, screen, tools: Default::default(), squeeze: Default::default() }
    }

    /// A shader that fills a whole target of a format from what it reads, and its bindings' layout.
    pub fn tool(&self, source: Source, bindings: &[wgpu::BindingType], format: wgpu::TextureFormat) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let make = || {
            let label = source[0].0;
            let layout = self.layout(label, wgpu::ShaderStages::FRAGMENT, bindings);
            let pipeline = self.draw(Draw { label, source, layouts: &[&layout], into: Into::Target(format), ..Default::default() });
            (layout, pipeline)
        };
        self.tools.borrow_mut().entry((source, format)).or_insert_with(make).clone()
    }
    /// What squeezes textures into a format of blocks.
    pub(crate) fn squeezer(&self, format: wgpu::TextureFormat, make: impl FnOnce() -> (wgpu::BindGroupLayout, wgpu::ComputePipeline)) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        self.squeeze.borrow_mut().entry(format).or_insert_with(make).clone()
    }

    /// Waits until all that was asked of the GPU until now is done, pipelines compiled too.
    pub fn done(&self) -> impl Future<Output = ()> + 'static {
        let state = Arc::new(Mutex::new((false, None::<Waker>)));
        let done = state.clone();
        self.queue.on_submitted_work_done(move || {
            let mut state = done.lock().unwrap_or_else(PoisonError::into_inner);
            state.0 = true;
            if let Some(waker) = state.1.take() {
                waker.wake();
            }
        });
        std::future::poll_fn(move |context| {
            let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
            state.1 = Some(context.waker().clone());
            if state.0 { Poll::Ready(()) } else { Poll::Pending }
        })
    }

    pub fn shader(&self, source: Source) -> wgpu::ShaderModule {
        let (label, text) = join(source);
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&label), source: wgpu::ShaderSource::Wgsl(text.into()) })
    }

    pub fn draw(&self, d: Draw) -> wgpu::RenderPipeline {
        let module = self.shader(d.source);
        let layout = self.pipeline_layout(d.label, d.layouts);
        let compiled = wgpu::PipelineCompilationOptions { constants: d.set, ..Default::default() };
        let plain = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
        let targets: Vec<_> = match d.into {
            Into::Opaque | Into::Seen => GBUFFER.iter().map(|&f| plain(f)).collect(),
            Into::Depth => GBUFFER.iter().map(|&format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::empty() })).collect(),
            Into::Shadow => vec![],
            Into::Glass | Into::MovingGlass => vec![
                Some(wgpu::ColorTargetState { format: HDR, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: GBUFFER[3], blend: None, write_mask: if matches!(d.into, Into::MovingGlass) { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() } }),
            ],
            Into::Own { glass } => vec![Some(wgpu::ColorTargetState { format: HDR, blend: glass.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            Into::Target(f) => vec![plain(f)],
            Into::Targets(all) => all.iter().map(|&f| plain(f)).collect(),
        };
        let depth = |write, compare, bias| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(compare), stencil: Default::default(), bias };
        let depth_stencil = match d.into {
            Into::Seen => Some(depth(false, wgpu::CompareFunction::Equal, Default::default())),
            Into::Opaque | Into::Depth | Into::Own { glass: false } => Some(depth(true, wgpu::CompareFunction::GreaterEqual, Default::default())),
            Into::Glass | Into::MovingGlass | Into::Own { glass: true } => Some(depth(false, wgpu::CompareFunction::GreaterEqual, Default::default())),
            Into::Shadow => Some(depth(true, wgpu::CompareFunction::LessEqual, wgpu::DepthBiasState { constant: 1, slope_scale: 1.5, clamp: 0.0 })),
            Into::Target(_) | Into::Targets(_) => None,
        };
        self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(d.label),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some(d.vs), compilation_options: Default::default(), buffers: d.buffers },
            primitive: wgpu::PrimitiveState { topology: d.topology, cull_mode: d.cull, ..Default::default() },
            depth_stencil,
            multisample: wgpu::MultisampleState { count: if matches!(d.into, Into::Own { .. }) { 4 } else { 1 }, ..Default::default() },
            fragment: d.fs.map(|fs| wgpu::FragmentState { module: &module, entry_point: Some(fs), compilation_options: compiled.clone(), targets: &targets }),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn compute(&self, label: &str, source: Source, layouts: &[&wgpu::BindGroupLayout], entry: &str) -> wgpu::ComputePipeline {
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&self.pipeline_layout(label, layouts)),
            module: &self.shader(source),
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn pipeline_layout(&self, label: &str, layouts: &[&wgpu::BindGroupLayout]) -> wgpu::PipelineLayout {
        let layouts: Vec<_> = layouts.iter().map(|&l| Some(l)).collect();
        self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &layouts, immediate_size: 0 })
    }

    /// A bind group layout, its bindings numbered in order.
    pub fn layout(&self, label: &str, stages: wgpu::ShaderStages, types: &[wgpu::BindingType]) -> wgpu::BindGroupLayout {
        self.layout_of(label, &types.iter().enumerate().map(|(i, &ty)| (i as u32, stages, ty)).collect::<Vec<_>>())
    }
    /// The same of single bindings: number, stages that see it, type.
    pub fn layout_of(&self, label: &str, bindings: &[(u32, wgpu::ShaderStages, wgpu::BindingType)]) -> wgpu::BindGroupLayout {
        let entries: Vec<_> = bindings.iter().map(|&(binding, visibility, ty)| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }).collect();
        self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
    }

    pub fn group(&self, label: &str, layout: &wgpu::BindGroupLayout, resources: &[wgpu::BindingResource]) -> wgpu::BindGroup {
        let entries: Vec<_> = resources.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
    }

    pub fn buffer(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage })
    }

    /// The numbers from 0 to `n`, for `NUMBERED`.
    pub fn numbers(&self, n: u32) -> wgpu::Buffer {
        self.buffer("numbers", bytemuck::cast_slice(&(0..n).collect::<Vec<_>>()), wgpu::BufferUsages::VERTEX)
    }

    pub fn empty_buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
    }

    /// An empty 2D texture that passes draw to or compute, and later ones read.
    pub fn target(&self, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
        self.texture(label, (size.0, size.1, 1), wgpu::TextureDimension::D2, 1, format, usage | wgpu::TextureUsages::TEXTURE_BINDING)
    }

    pub fn texture(&self, label: &str, size: (u32, u32, u32), dimension: wgpu::TextureDimension, mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: size.2.max(1) },
            mip_level_count: mips,
            sample_count: 1,
            dimension,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// Bytes to one mip level and layer of a texture.
    pub fn write(&self, texture: &wgpu::Texture, mip: u32, layer: u32, bytes: &[u8]) {
        let size = texture.size().mip_level_size(mip, texture.dimension());
        let block = texture.format().block_dimensions();
        let across = size.width.div_ceil(block.0) * texture.format().block_copy_size(None).unwrap_or(4);
        let depth = if texture.dimension() == wgpu::TextureDimension::D3 { size.depth_or_array_layers } else { 1 };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(across), rows_per_image: Some(size.height.div_ceil(block.1)) },
            wgpu::Extent3d { width: size.width.next_multiple_of(block.0), height: size.height.next_multiple_of(block.1), depth_or_array_layers: depth },
        );
    }
}

pub fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

/// Binding types, short.
pub mod bind {
    use wgpu::{BindingType, BufferBindingType, StorageTextureAccess, TextureFormat, TextureSampleType, TextureViewDimension};

    pub const UNIFORM: BindingType = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
    pub const UNIFORM_AT: BindingType = BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None };
    pub const READ: BindingType = BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
    pub const WRITE: BindingType = BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None };
    pub const TEXTURE: BindingType = texture(TextureViewDimension::D2);
    pub const VOLUME: BindingType = texture(TextureViewDimension::D3);
    pub const ARRAY: BindingType = texture(TextureViewDimension::D2Array);
    pub const DEPTH: BindingType = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2, multisampled: false };
    pub const DEPTH_SAMPLES: BindingType = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2, multisampled: true };
    pub const DEPTH_ARRAY: BindingType = BindingType::Texture { sample_type: TextureSampleType::Depth, view_dimension: TextureViewDimension::D2Array, multisampled: false };
    /// Not filtered: 32-bit floats.
    pub const EXACT: BindingType = BindingType::Texture { sample_type: TextureSampleType::Float { filterable: false }, view_dimension: TextureViewDimension::D2, multisampled: false };
    pub const INTEGERS: BindingType = BindingType::Texture { sample_type: TextureSampleType::Uint, view_dimension: TextureViewDimension::D2, multisampled: false };
    pub const SAMPLER: BindingType = BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
    /// For what is not filtered: depth too.
    pub const NEAREST: BindingType = BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering);
    pub const COMPARISON: BindingType = BindingType::Sampler(wgpu::SamplerBindingType::Comparison);

    pub const fn texture(view_dimension: TextureViewDimension) -> BindingType {
        BindingType::Texture { sample_type: TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false }
    }
    pub const fn storage(format: TextureFormat, view_dimension: TextureViewDimension) -> BindingType {
        BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format, view_dimension }
    }
}

/// The files of a shader as one text, and its name.
pub fn join(source: Source) -> (String, String) {
    let text = source.iter().map(|(name, text)| format!("// ==== {name}\n{text}\n")).collect();
    (source.last().map_or(String::new(), |(name, _)| name.to_string()), text)
}
