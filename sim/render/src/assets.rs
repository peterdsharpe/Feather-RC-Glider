//! Files that the page has loaded, by name (sim/README.md): pictures decoded by the browser, everything else as bytes.

use std::collections::HashMap;

use crate::gpu::Gpu;

/// A picture as the browser decoded it (createImageBitmap, alpha not premultiplied, no color conversion).
#[cfg(target_arch = "wasm32")]
pub type Picture = web_sys::ImageBitmap;
#[cfg(not(target_arch = "wasm32"))]
pub enum Picture {}

#[derive(Default)]
pub struct Assets {
    bytes: HashMap<String, Vec<u8>>,
    pictures: HashMap<String, Picture>,
    /// The valley's heights, as the flight has them.
    pub ground: Option<std::rc::Rc<flight::ground::Terrain>>,
}

impl Assets {
    pub fn put(&mut self, name: &str, bytes: Vec<u8>) {
        self.bytes.insert(name.to_string(), bytes);
    }
    pub fn put_picture(&mut self, name: &str, picture: Picture) {
        self.pictures.insert(name.to_string(), picture);
    }
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.bytes.get(name).map(Vec::as_slice)
    }
    /// Takes one out, to free its memory once it is on the GPU.
    pub fn take(&mut self, name: &str) -> Option<Vec<u8>> {
        self.bytes.remove(name)
    }
    pub fn take_picture(&mut self, name: &str) -> Option<Picture> {
        self.pictures.remove(name)
    }
}

impl Gpu {
    /// A picture as a texture with all its mips: `srgb` for colors, not for normals and other numbers.
    pub fn picture(&self, label: &str, picture: &Picture, srgb: bool) -> wgpu::Texture {
        self.pictures(label, &[picture], srgb)
    }

    /// Pictures of one size as the layers of an array.
    #[cfg(target_arch = "wasm32")]
    pub fn pictures(&self, label: &str, pictures: &[&Picture], srgb: bool) -> wgpu::Texture {
        let (w, h) = (pictures[0].width(), pictures[0].height());
        let format = if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let texture = self.texture(label, (w, h, pictures.len() as u32), wgpu::TextureDimension::D2, w.max(h).ilog2() + 1, format, usage);
        for (i, picture) in pictures.iter().enumerate() {
            self.queue.copy_external_image_to_texture(
                &wgpu::CopyExternalImageSourceInfo { source: wgpu::ExternalImageSource::ImageBitmap((*picture).clone()), origin: wgpu::Origin2d::ZERO, flip_y: false },
                wgpu::CopyExternalImageDestInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: i as u32 },
                    aspect: wgpu::TextureAspect::All,
                    color_space: wgpu::PredefinedColorSpace::Srgb,
                    premultiplied_alpha: false,
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        self.mips(&texture);
        texture
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn pictures(&self, _label: &str, pictures: &[&Picture], _srgb: bool) -> wgpu::Texture {
        match *pictures[0] {}
    }

    /// Fills every mip of every layer of a 2D texture from its first, each the mean of the one before. It needs RENDER_ATTACHMENT and TEXTURE_BINDING.
    pub fn mips(&self, texture: &wgpu::Texture) {
        use crate::gpu::{bind, Draw, Into};
        let layout = self.layout("mips", wgpu::ShaderStages::FRAGMENT, &[bind::TEXTURE, bind::SAMPLER]);
        let pipeline = self.draw(Draw { label: "mips", source: MIPS[0], layouts: &[&layout], into: Into::Target(texture.format()), ..Default::default() });
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for layer in 0..texture.depth_or_array_layers() {
            let view = |mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            };
            for mip in 1..texture.mip_level_count() {
                let group = self.group("mips", &layout, &[wgpu::BindingResource::TextureView(&view(mip - 1)), wgpu::BindingResource::Sampler(&sampler)]);
                let mut pass = crate::renderer::begin(&mut encoder, "mips", &[(&view(mip), true)], None);
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        self.queue.submit([encoder.finish()]);
    }
}

pub const MIPS: &[crate::gpu::Source] = &[crate::gpu::wgsl!("mips.wgsl")];
