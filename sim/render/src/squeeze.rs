//! Pictures a quarter of their size on the GPU, and quicker to read: BC7, made there from what the browser has decoded.

use crate::gpu::{bind, wgsl, Gpu, Source};

pub const SHADERS: &[Source] = &[SQUEEZE];
const SQUEEZE: Source = wgsl!("squeeze.wgsl");

impl Gpu {
    /// What such an RGBA8 texture is kept as: BC7, unless the GPU has no such format or the sides are no multiples of four.
    pub fn kept_as(&self, format: wgpu::TextureFormat, (width, height): (u32, u32)) -> wgpu::TextureFormat {
        let squeezed = match format {
            wgpu::TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm => wgpu::TextureFormat::Bc7RgbaUnorm,
            _ => return format,
        };
        if self.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) && width % 4 == 0 && height % 4 == 0 { squeezed } else { format }
    }

    pub(crate) fn squeezing(&self, format: wgpu::TextureFormat) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        self.squeezer(format, || {
            let layout = self.layout("squeeze", wgpu::ShaderStages::COMPUTE, &[bind::EXACT, bind::WRITE]);
            let pipeline = self.compute("squeeze", SQUEEZE, &[&layout], if format == wgpu::TextureFormat::Bc7RgbaUnormSrgb { "color" } else { "plain" });
            (layout, pipeline)
        })
    }

    /// An RGBA8 texture with all its mips and layers as it is best kept.
    pub fn squeezed(&self, texture: wgpu::Texture) -> wgpu::Texture {
        let format = self.kept_as(texture.format(), (texture.width(), texture.height()));
        if format == texture.format() {
            return texture;
        }
        let size = (texture.width(), texture.height(), texture.depth_or_array_layers());
        let small = self.texture("squeezed", size, wgpu::TextureDimension::D2, texture.mip_level_count(), format, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        self.keep(texture, &small, 0);
        small
    }

    /// Puts an RGBA8 texture into the layers of another from one on, and frees it. `into` has the format of `kept_as`, and fewer mips if its sides are
    /// smaller.
    pub fn keep(&self, texture: wgpu::Texture, into: &wgpu::Texture, first_layer: u32) {
        let (width, height, mips) = (into.width(), into.height(), into.mip_level_count());
        let larger = texture.mip_level_count() - mips;
        let to = |mip: u32, layer: u32| wgpu::TexelCopyTextureInfo { texture: into, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: first_layer + layer }, aspect: wgpu::TextureAspect::All };
        let extent = |width, height| wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        if into.format() == texture.format() {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for (layer, mip) in (0..texture.depth_or_array_layers()).flat_map(|layer| (0..mips).map(move |mip| (layer, mip))) {
                let from = wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: mip + larger, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All };
                encoder.copy_texture_to_texture(from, to(mip, layer), extent((width >> mip).max(1), (height >> mip).max(1)));
            }
            self.queue.submit([encoder.finish()]);
            return texture.destroy();
        }
        let (layout, pipeline) = self.squeezing(into.format());
        let row = |width: u32| (width.div_ceil(4) * 16).next_multiple_of(256);
        let size = row(width) as u64 * height.div_ceil(4) as u64;
        let blocks = self.empty_buffer("blocks", size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        for layer in 0..texture.depth_or_array_layers() {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for mip in 0..mips {
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip + larger,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let group = self.group("squeeze", &layout, &[wgpu::BindingResource::TextureView(&view), blocks.as_entire_binding()]);
                let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(w.div_ceil(32), h.div_ceil(32), 1);
                }
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo { buffer: &blocks, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row(w)), rows_per_image: Some(h.div_ceil(4)) } },
                    to(mip, layer),
                    extent(w.next_multiple_of(4), h.next_multiple_of(4)),
                );
            }
            self.queue.submit([encoder.finish()]);
        }
        texture.destroy();
        blocks.destroy();
    }
}
