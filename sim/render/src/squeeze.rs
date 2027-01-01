//! Pictures a quarter of their size on the GPU, and quicker to read: BC7, made there from what the browser has decoded.

use crate::gpu::{bind, wgsl, Gpu, Source};

pub const SHADERS: &[Source] = &[SQUEEZE];
const SQUEEZE: Source = wgsl!("squeeze.wgsl");

impl Gpu {
    /// An RGBA8 texture with all its mips and layers as BC7; as it is where the GPU has no such format or its sides are no multiples of four.
    pub fn squeezed(&self, texture: wgpu::Texture) -> wgpu::Texture {
        let (format, entry) = match texture.format() {
            wgpu::TextureFormat::Rgba8UnormSrgb => (wgpu::TextureFormat::Bc7RgbaUnormSrgb, "color"),
            wgpu::TextureFormat::Rgba8Unorm => (wgpu::TextureFormat::Bc7RgbaUnorm, "plain"),
            _ => return texture,
        };
        let (width, height, layers) = (texture.width(), texture.height(), texture.depth_or_array_layers());
        if !self.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) || width % 4 != 0 || height % 4 != 0 {
            return texture;
        }
        let small = self.texture("squeezed", (width, height, layers), wgpu::TextureDimension::D2, texture.mip_level_count(), format, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let layout = self.layout("squeeze", wgpu::ShaderStages::COMPUTE, &[bind::EXACT, bind::WRITE]);
        let pipeline = self.compute("squeeze", SQUEEZE, &[&layout], entry);
        let row = |width: u32| (width.div_ceil(4) * 16).next_multiple_of(256);
        let size = row(width) as u64 * height.div_ceil(4) as u64;
        let blocks = self.empty_buffer("blocks", size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        for layer in 0..layers {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for mip in 0..texture.mip_level_count() {
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip,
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
                    wgpu::TexelCopyTextureInfo { texture: &small, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width: w.next_multiple_of(4), height: h.next_multiple_of(4), depth_or_array_layers: 1 },
                );
            }
            self.queue.submit([encoder.finish()]);
        }
        texture.destroy();
        blocks.destroy();
        small
    }
}
