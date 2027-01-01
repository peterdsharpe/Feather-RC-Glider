//! Files that the page has loaded, by name (sim/README.md): pictures decoded by the browser, everything else as bytes.

use std::collections::HashMap;

use crate::gpu::{bind, Gpu};

/// A picture as the browser decoded it (createImageBitmap, alpha not premultiplied, no color conversion).
#[cfg(target_arch = "wasm32")]
pub type Picture = web_sys::ImageBitmap;
#[cfg(not(target_arch = "wasm32"))]
pub enum Picture {}

#[derive(Default)]
pub struct Assets {
    /// Those that are still to come: a Map of names to promises, of Uint8Arrays or ImageBitmaps.
    #[cfg(target_arch = "wasm32")]
    coming: js_sys::Map,
    bytes: HashMap<String, Vec<u8>>,
    pictures: HashMap<String, Picture>,
    /// The valley's heights, as the flight has them.
    pub ground: Option<std::rc::Rc<flight::ground::Terrain>>,
}

impl Assets {
    #[cfg(target_arch = "wasm32")]
    pub fn coming(files: js_sys::Map) -> Self {
        Self { coming: files, ..Default::default() }
    }
    /// Waits until these files are here; those that the page does not have are left out. What a file's promise was rejected with comes back.
    #[cfg(target_arch = "wasm32")]
    pub async fn need(&mut self, names: &[impl AsRef<str>]) -> Result<(), String> {
        use wasm_bindgen::{JsCast, JsValue};
        for name in names.iter().map(AsRef::as_ref) {
            let key = JsValue::from_str(name);
            if !self.coming.has(&key) {
                continue;
            }
            let file = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&self.coming.get(&key))).await;
            self.coming.delete(&key);
            let file = file.map_err(|e| e.as_string().unwrap_or_else(|| String::from(js_sys::Error::from(e).message())))?;
            match file.dyn_into::<web_sys::ImageBitmap>() {
                Ok(picture) => drop(self.pictures.insert(name.to_string(), picture)),
                Err(bytes) => drop(self.bytes.insert(name.to_string(), js_sys::Uint8Array::new(&bytes).to_vec())),
            }
        }
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn need(&mut self, _names: &[impl AsRef<str>]) -> Result<(), String> {
        Ok(())
    }
    /// The same of the ground's files, and reads them: `ground` is then there, if they are.
    pub async fn need_ground(&mut self) -> Result<(), String> {
        self.need(&["world-heights-0.bin", "world-heights-1.bin", "world-heights-2.bin", "world-heights-3.bin", "world-cover.bin", "plants-trees.bin"]).await?;
        self.ground = flight::ground::Terrain::read(&mut |name| if name.starts_with("world") { self.bytes.remove(name) } else { self.bytes.get(name).cloned() }).map(std::rc::Rc::new);
        Ok(())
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
        self.pieces(label, std::slice::from_ref(picture), srgb)
    }

    /// The same of one in square pieces, as many across as up, row by row.
    #[cfg(target_arch = "wasm32")]
    pub fn pieces(&self, label: &str, pieces: &[Picture], srgb: bool) -> wgpu::Texture {
        let (across, w, h) = (pieces.len().isqrt() as u32, pieces[0].width(), pieces[0].height());
        let format = if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let texture = self.texture(label, (across * w, across * h, 1), wgpu::TextureDimension::D2, (across * w.max(h)).ilog2() + 1, format, usage);
        for (i, piece) in (0..).zip(pieces) {
            self.queue.copy_external_image_to_texture(
                &wgpu::CopyExternalImageSourceInfo { source: wgpu::ExternalImageSource::ImageBitmap(piece.clone()), origin: wgpu::Origin2d::ZERO, flip_y: false },
                wgpu::CopyExternalImageDestInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: i % across * w, y: i / across * h, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                    color_space: wgpu::PredefinedColorSpace::Srgb,
                    premultiplied_alpha: false,
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            piece.close(); // Its memory, which is the browser's
        }
        self.mips(&texture);
        texture
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn pieces(&self, _label: &str, pieces: &[Picture], _srgb: bool) -> wgpu::Texture {
        match pieces[0] {}
    }

    /// Fills every mip of every layer of a 2D texture from its first, each the mean of the one before. It needs RENDER_ATTACHMENT and TEXTURE_BINDING.
    pub fn mips(&self, texture: &wgpu::Texture) {
        let (layout, pipeline) = self.tool(MIPS[0], &MIPS_READ, texture.format());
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
pub const MIPS_READ: [wgpu::BindingType; 2] = [bind::TEXTURE, bind::SAMPLER];
