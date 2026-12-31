//! One frame, from the scene to the canvas.

use glam::{DMat3, DMat4, DQuat, DVec3, DVec4, Mat4, Vec4, Vec4Swizzles};

use crate::{
    airlines::AirLines,
    airplane::Airplane,
    frame::{Frame, Globals, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, DEPTH, GBUFFER, HDR},
    scene::{self, main_light, moon_direction, moon_light, sun_direction, WIND_MAP, WIND_SIDE},
    sky::{self, Sky},
    terrain::{self, Terrain},
    times::Times,
    Assets, Scene,
};

pub const SHADERS: &[Source] = &[LIGHTING, OCCLUSION, TEMPORAL, POST];
const LIGHTING: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "lighting.wgsl");
const OCCLUSION: Source = wgsl!("common.wgsl", "world.wgsl", "occlusion.wgsl");
const TEMPORAL: Source = wgsl!("common.wgsl", "world.wgsl", "temporal.wgsl");
const POST: Source = wgsl!("common.wgsl", "world.wgsl", "post.wgsl");

/// To what distance each shadow cascade goes [m]: the first for the airplane close by, millimetres to a texel.
pub const CASCADES: [f64; 4] = [6.0, 45.0, 300.0, 2500.0];

/// How much detail: `Low` is for an integrated GPU, `High` for a good one, `Ultra` for pictures.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    Low,
    Medium,
    High,
    Ultra,
}

impl Level {
    pub fn named(name: &str) -> Self {
        match name {
            "low" => Self::Low,
            "medium" => Self::Medium,
            "ultra" => Self::Ultra,
            _ => Self::High,
        }
    }
    fn shadow_size(self) -> u32 {
        [1024, 1536, 2048, 4096][self as usize]
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Quality {
    pub level: Level,
    /// Side of the picture as rendered over the canvas's.
    pub scale: f32,
    /// If over 0, the GPU time that a frame may take [ms]: `scale` is then the most, and goes down to keep to it.
    pub budget: f32,
}

impl Default for Quality {
    fn default() -> Self {
        Self { level: Level::High, scale: 1.0, budget: 0.0 }
    }
}

/// The textures of the light and the air (shaders/world.wgsl), each filled by a part of its own.
pub struct Shared {
    pub transmittance: wgpu::Texture,
    pub sky_view: wgpu::Texture,
    pub sky_light: wgpu::Buffer,
    pub aerial: wgpu::Texture,
    pub shadow: wgpu::Texture,
    pub cloud_shadow: wgpu::Texture,
    pub clouds: wgpu::Texture,
    pub cloud_span: wgpu::Texture,
    pub sky_dome: wgpu::Texture,
    pub wind: wgpu::Texture,
    pub ground: terrain::Textures,
}

impl Shared {
    fn new(gpu: &Gpu, quality: Quality, assets: &mut Assets) -> Self {
        use wgpu::{TextureDimension::D3, TextureUsages as U};
        let made = U::STORAGE_BINDING | U::RENDER_ATTACHMENT | U::COPY_DST;
        Self {
            transmittance: gpu.target("transmittance", (256, 64), HDR, made),
            sky_view: gpu.target("sky view", (256, 192), HDR, made),
            sky_light: gpu.empty_buffer("sky light", 9 * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            aerial: gpu.texture("aerial", sky::AERIAL, D3, 1, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_DST),
            shadow: shadow_map(gpu, quality.level),
            cloud_shadow: gpu.target("cloud shadow", (sky::SHADOW_SIDE, sky::SHADOW_SIDE), HDR, made),
            clouds: gpu.target("clouds", sky::CLOUDS, HDR, U::COPY_DST),
            cloud_span: gpu.target("cloud span", sky::CLOUDS, HDR, U::COPY_DST),
            sky_dome: gpu.texture("sky dome", (sky::DOME_SIDE, sky::DOME_SIDE, 1), wgpu::TextureDimension::D2, sky::DOME_MIPS, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING),
            wind: gpu.target("wind", (WIND_MAP, WIND_MAP), wgpu::TextureFormat::Rg16Float, U::COPY_DST),
            ground: terrain::Textures::new(gpu, quality.level, assets),
        }
    }
}

fn shadow_map(gpu: &Gpu, level: Level) -> wgpu::Texture {
    let side = level.shadow_size();
    gpu.texture("shadow", (side, side, 4), wgpu::TextureDimension::D2, 1, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING)
}

fn cascade_views(shadow: &wgpu::Texture) -> Vec<wgpu::TextureView> {
    let layer = |i| wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: i, array_layer_count: Some(1), ..Default::default() };
    (0..4).map(|i| shadow.create_view(&layer(i))).collect()
}

/// The first bindings of group 0, the same in every pass.
struct Fixed {
    globals: wgpu::Buffer,
    samplers: [wgpu::Sampler; 4],
    noise: wgpu::TextureView,
}

impl Fixed {
    fn resources(&self) -> Vec<wgpu::BindingResource<'_>> {
        let mut all = vec![self.globals.as_entire_binding()];
        all.extend(self.samplers.iter().map(wgpu::BindingResource::Sampler));
        all.push(wgpu::BindingResource::TextureView(&self.noise));
        all
    }
}

/// The views of what group 0 has beyond the fixed ones, in the order of shaders/world.wgsl, but for the shadow map.
fn world_views(shared: &Shared) -> ([wgpu::TextureView; 15], wgpu::TextureView) {
    let s = shared;
    let shadow = s.shadow.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let g = &s.ground;
    let all = [
        &s.transmittance, &s.sky_view, &s.aerial, &s.cloud_shadow, &s.wind, &g.height[0], &s.clouds, &s.cloud_span, &s.sky_dome, &g.height[1], &g.color[0], &g.color[1], &g.cover, &g.shade,
        &g.open,
    ];
    (all.map(view), shadow)
}

fn world_resources<'a>(fixed: &'a Fixed, shared: &'a Shared, (views, shadow): &'a ([wgpu::TextureView; 15], wgpu::TextureView)) -> Vec<wgpu::BindingResource<'a>> {
    let mut all = fixed.resources();
    let mut views = views.iter().map(wgpu::BindingResource::TextureView);
    all.extend(views.by_ref().take(2));
    all.push(shared.sky_light.as_entire_binding());
    all.extend(views.by_ref().take(1));
    all.push(wgpu::BindingResource::TextureView(shadow));
    all.extend(views);
    all
}

fn world_group(gpu: &Gpu, layouts: &Layouts, fixed: &Fixed, shared: &Shared) -> wgpu::BindGroup {
    gpu.group("world", &layouts.world, &world_resources(fixed, shared, &world_views(shared)))
}

/// The picture's own textures, at the size it is rendered, and the history at the canvas's.
struct Targets {
    size: (u32, u32),
    out: (u32, u32),
    gbuffer: [wgpu::TextureView; 4],
    depth: wgpu::TextureView,
    occlusion: wgpu::TextureView,
    lit: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    lighting: wgpu::BindGroup,
    occluding: wgpu::BindGroup,
    temporal: [wgpu::BindGroup; 2],
    post: [wgpu::BindGroup; 2],
}

struct Last {
    view_proj: DMat4,
    eye: DVec3,
    jitter: [f32; 2],
}

pub struct Renderer {
    pub gpu: Gpu,
    pub shared: Shared,
    pub layouts: Layouts,
    pub layers: Vec<Box<dyn Layer>>,
    quality: Quality,
    /// Of the picture as rendered over the canvas's: `quality.scale`, or less to keep to the budget.
    scale: f32,
    fixed: Fixed,
    times: Times,
    detail: bool,
    plain: wgpu::BindGroup,
    world: wgpu::BindGroup,
    cascade_buffer: wgpu::Buffer,
    cascade_group: wgpu::BindGroup,
    cascade_views: Vec<wgpu::TextureView>,
    picture_layouts: [wgpu::BindGroupLayout; 4],
    lighting: wgpu::RenderPipeline,
    occlusion: wgpu::RenderPipeline,
    temporal: wgpu::RenderPipeline,
    post: wgpu::RenderPipeline,
    targets: Targets,
    frame: u64,
    last: Option<Last>,
}

impl Renderer {
    pub fn new(gpu: Gpu, out: (u32, u32), quality: Quality, assets: &mut Assets) -> Self {
        let all = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let shared = Shared::new(&gpu, quality, assets);
        let common = [bind::UNIFORM, bind::SAMPLER, bind::SAMPLER, bind::SAMPLER, bind::COMPARISON, bind::TEXTURE];
        let light = [
            bind::TEXTURE, bind::TEXTURE, bind::READ, bind::VOLUME, bind::DEPTH_ARRAY, bind::TEXTURE, bind::TEXTURE, bind::EXACT, bind::TEXTURE, bind::TEXTURE, bind::TEXTURE,
            bind::EXACT, bind::TEXTURE, bind::TEXTURE, bind::TEXTURE, bind::ARRAY, bind::TEXTURE,
        ];
        let types = [&common[..], &light[..]].concat();
        let layouts = Layouts {
            plain: gpu.layout("plain", all, &common),
            world: gpu.layout("world", all, &types),
            cascade: gpu.layout("cascade", wgpu::ShaderStages::VERTEX, &[bind::UNIFORM_AT]),
        };
        let globals = gpu.empty_buffer("globals", size_of::<Globals>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let sampler = |label, filter: bool, address, compare, anisotropy| {
            let (f, m) = if filter { (wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Linear) } else { (wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Nearest) };
            gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: f,
                min_filter: f,
                mipmap_filter: m,
                compare,
                anisotropy_clamp: anisotropy,
                ..Default::default()
            })
        };
        let (clamp, repeat) = (wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::Repeat);
        let samplers = [
            sampler("clamp", true, clamp, None, 1),
            sampler("repeat", true, repeat, None, 8),
            sampler("point", false, clamp, None, 1),
            sampler("shadow", true, clamp, Some(wgpu::CompareFunction::LessEqual), 1),
        ];
        let noise = gpu.target("blue noise", (64, 64), wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::COPY_DST);
        gpu.write(&noise, 0, 0, include_bytes!("blue_noise.bin"));
        let fixed = Fixed { globals, samplers, noise: view(&noise) };
        let plain = gpu.group("plain", &layouts.plain, &fixed.resources());
        let world = world_group(&gpu, &layouts, &fixed, &shared);

        let cascade_buffer = gpu.empty_buffer("cascades", 4 * 256, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let cascade_group = gpu.group(
            "cascades",
            &layouts.cascade,
            &[wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &cascade_buffer, offset: 0, size: std::num::NonZeroU64::new(80) })],
        );
        let cascade_views = cascade_views(&shared.shadow);

        let fragment = wgpu::ShaderStages::FRAGMENT;
        let picture_layouts = [
            gpu.layout("lighting", fragment, &[bind::TEXTURE, bind::TEXTURE, bind::TEXTURE, bind::DEPTH, bind::TEXTURE]),
            gpu.layout("occlusion", fragment, &[bind::DEPTH, bind::TEXTURE]),
            gpu.layout("temporal", fragment, &[bind::TEXTURE, bind::TEXTURE, bind::TEXTURE, bind::DEPTH]),
            gpu.layout("post", fragment, &[bind::TEXTURE]),
        ];
        let screen = gpu.screen;
        let pass = |label, source, layout, format| gpu.draw(Draw { label, source, layouts: &[&layouts.world, layout], into: Into::Target(format), ..Default::default() });
        let lighting = pass("lighting", LIGHTING, &picture_layouts[0], HDR);
        let occlusion = pass("occlusion", OCCLUSION, &picture_layouts[1], wgpu::TextureFormat::R8Unorm);
        let temporal = pass("temporal", TEMPORAL, &picture_layouts[2], HDR);
        let post = pass("post", POST, &picture_layouts[3], screen);
        let sky = Sky::new(&gpu, &layouts, &types, world_resources(&fixed, &shared, &world_views(&shared)), &shared, assets);
        let layers: Vec<Box<dyn Layer>> = vec![
            Box::new(sky),
            Box::new(Terrain::new(&gpu, &layouts, quality.level, &shared.ground, assets)),
            Box::new(Airplane::new(&gpu, &layouts)),
            Box::new(crate::grass::Grass::new(&gpu, &layouts)),
            Box::new(AirLines::new(&gpu, &layouts)),
        ];
        let targets = Targets::new(&gpu, &picture_layouts, out, quality.scale);
        let times = Times::new(&gpu);
        Self {
            gpu, shared, layouts, layers, quality, scale: quality.scale, fixed, times, detail: false, plain, world, cascade_buffer, cascade_group, cascade_views, picture_layouts, lighting, occlusion, temporal, post,
            targets, frame: 0, last: None,
        }
    }

    pub fn resize(&mut self, out: (u32, u32), scale: f32) {
        self.quality.scale = scale;
        self.scale = scale;
        self.targets = Targets::new(&self.gpu, &self.picture_layouts, out, scale);
        self.last = None;
    }

    pub fn set_quality(&mut self, quality: Quality) {
        let before = std::mem::replace(&mut self.quality, quality);
        if quality.level != before.level {
            self.shared.shadow = shadow_map(&self.gpu, quality.level);
            self.cascade_views = cascade_views(&self.shared.shadow);
            self.world = world_group(&self.gpu, &self.layouts, &self.fixed, &self.shared);
        }
        if quality.scale != before.scale || quality.budget != before.budget {
            self.resize(self.targets.out, quality.scale);
        }
    }

    /// Follows the budget: by steps of an eighth of the pixels, once the times of the last size are out of the mean.
    fn keep_to_budget(&mut self) {
        let budget = self.quality.budget as f64;
        if budget <= 0.0 || self.times.read < 30 {
            return;
        }
        let step = 0.875f32.sqrt();
        let scale = if self.times.frame > budget {
            (self.scale * step).max(0.5)
        } else if self.times.frame < budget * 0.75 {
            (self.scale / step).min(self.quality.scale)
        } else {
            self.scale
        };
        self.times.read = 0;
        if scale != self.scale {
            self.scale = scale;
            self.targets = Targets::new(&self.gpu, &self.picture_layouts, self.targets.out, scale);
            self.last = None;
        }
    }

    pub fn times(&mut self) -> String {
        self.detail = true;
        format!("{}, at {} x {}", self.times.text(), self.targets.size.0, self.targets.size.1)
    }

    pub fn render(&mut self, scene: &Scene, screen: &wgpu::TextureView) {
        self.keep_to_budget();
        let globals = self.globals_of(scene);
        self.gpu.queue.write_buffer(&self.fixed.globals, 0, bytemuck::bytes_of(&globals));
        for (i, m) in globals.cascades.iter().enumerate() {
            let mut bytes = [0u8; 80];
            bytes[..64].copy_from_slice(bytemuck::bytes_of(m));
            bytes[64..].copy_from_slice(bytemuck::bytes_of(&Vec4::new(i as f32, 0.0, 0.0, 0.0)));
            self.gpu.queue.write_buffer(&self.cascade_buffer, i as u64 * 256, &bytes);
        }
        if !scene.wind_map.is_empty() {
            let halves: Vec<[u16; 2]> = scene.wind_map.iter().map(|v| v.map(half)).collect();
            self.gpu.write(&self.shared.wind, 0, 0, bytemuck::cast_slice(&halves));
        }
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.times.mark(&mut encoder, "start");
        for layer in &mut self.layers {
            layer.prepare(&mut Frame { gpu: &self.gpu, scene, globals: &globals, plain: &self.plain, world: &self.world, quality: self.quality, encoder: &mut encoder });
            if self.detail {
                self.times.mark(&mut encoder, &format!("{} prepares", layer.name()));
            }
        }
        for (i, depth) in self.cascade_views.iter().enumerate() {
            let mut pass = begin(&mut encoder, "shadow", &[], Some((depth, Depth::Clear(1.0))));
            pass.set_bind_group(0, &self.plain, &[]);
            pass.set_bind_group(1, &self.cascade_group, &[i as u32 * 256]);
            for layer in &self.layers {
                layer.shadow(&mut pass, i);
            }
        }
        self.times.mark(&mut encoder, "shadows");
        let t = &self.targets;
        // In one pass, or in one for each layer, to tell their times apart
        let colors = t.gbuffer.each_ref();
        for (i, some) in self.layers.chunks(if self.detail { 1 } else { self.layers.len() }).enumerate() {
            let first = i == 0;
            {
                let mut pass = begin(&mut encoder, "opaque", &colors.map(|v| (v, first)), Some((&t.depth, if first { Depth::Clear(0.0) } else { Depth::Keep })));
                pass.set_bind_group(0, &self.world, &[]);
                for layer in some {
                    layer.opaque(&mut pass);
                }
            }
            self.times.mark(&mut encoder, if self.detail { some[0].name() } else { "opaque" });
        }
        let full = |encoder: &mut wgpu::CommandEncoder, times: &mut Times, label, pipeline, group, target| {
            let mut pass = begin(encoder, label, &[(target, true)], None);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.world, &[]);
            pass.set_bind_group(1, group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            times.mark(encoder, label);
        };
        full(&mut encoder, &mut self.times, "occlusion", &self.occlusion, &t.occluding, &t.occlusion);
        full(&mut encoder, &mut self.times, "lighting", &self.lighting, &t.lighting, &t.lit);
        {
            let mut pass = begin(&mut encoder, "glass", &[(&t.lit, false)], Some((&t.depth, Depth::Read)));
            pass.set_bind_group(0, &self.world, &[]);
            for layer in &self.layers {
                layer.glass(&mut pass);
            }
        }
        self.times.mark(&mut encoder, "glass");
        let k = (self.frame % 2) as usize;
        full(&mut encoder, &mut self.times, "temporal", &self.temporal, &t.temporal[k], &t.history[k]);
        full(&mut encoder, &mut self.times, "post", &self.post, &t.post[k], screen);
        self.times.end(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        self.times.submitted();
        self.frame += 1;
    }

    fn globals_of(&mut self, scene: &Scene) -> Globals {
        let c = &scene.camera;
        let (w, h) = (self.targets.size.0 as f64, self.targets.size.1 as f64);
        let aspect = self.targets.out.0 as f64 / self.targets.out.1 as f64;
        let view = DMat4::from_quat(c.turn.inverse());
        let proj = projection(c.fov, aspect, c.near);
        if c.cut {
            self.last = None;
            self.frame = 0;
        }
        let samples = 16;
        let i = self.frame % samples + 1;
        let jitter = DVec4::new((halton(i, 2) - 0.5) * 2.0 / w, (halton(i, 3) - 0.5) * 2.0 / h, 0.0, 0.0);
        let plain = proj * view;
        let jittered = DMat4::from_translation(jitter.xyz()) * plain;
        let last = self.last.replace(Last { view_proj: plain, eye: c.position, jitter: [jitter.x as f32, jitter.y as f32] });
        let (before, eye_before, jitter_before) = last.map_or((plain, c.position, [0.0; 2]), |l| (l.view_proj, l.eye, l.jitter));
        let sun = sun_direction(scene.weather.hour, scene.weather.day);
        let (light, power) = main_light(scene.weather.hour, scene.weather.day);
        let night = (-sun.z * 6.0).clamp(0.0, 1.0);
        let stops = 15.0 - 13.0 * night - c.stops - 3.0 * (1.0 - (sun.z * 4.0).clamp(0.0, 1.0)) * (1.0 - night);
        let mut cascades = [Mat4::IDENTITY; 4];
        let mut texels = [0.0f32; 4];
        for k in 0..4 {
            let near = if k == 0 { c.near } else { CASCADES[k - 1] * 0.9 };
            let (m, texel) = cascade(c.position, c.turn, c.fov, aspect, near, CASCADES[k], light, self.quality.level.shadow_size() as f64);
            cascades[k] = m.as_mat4();
            texels[k] = texel as f32;
        }
        let four = |v: DVec3, w: f64| Vec4::new(v.x as f32, v.y as f32, v.z as f32, w as f32);
        Globals {
            view_proj: jittered.as_mat4(),
            inv_view_proj: jittered.inverse().as_mat4(),
            view_proj_plain: plain.as_mat4(),
            prev_view_proj: before.as_mat4(),
            view: view.as_mat4(),
            eye: four(c.position, c.position.z + 1350.0),
            eye_moved: four(c.position - eye_before, scene.dt),
            sun: four(sun, scene::SUN),
            moon: four(moon_direction(scene.weather.hour, scene.weather.day), moon_light(scene.weather.hour, scene.weather.day)),
            size: Vec4::new(w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32),
            out_size: Vec4::new(self.targets.out.0 as f32, self.targets.out.1 as f32, 1.0 / self.targets.out.0 as f32, 1.0 / self.targets.out.1 as f32),
            jitter: Vec4::new(jitter.x as f32, jitter.y as f32, jitter_before[0], jitter_before[1]),
            lens: Vec4::new((c.fov / 2.0).tan() as f32, aspect as f32, c.near as f32, (1000.0 / (1.2 * 2f64.powf(stops))) as f32),
            clock: Vec4::new((scene.time % 4096.0) as f32, (self.frame % 65536) as f32, scene.weather.hour as f32, scene.weather.day as f32),
            wind: Vec4::new(scene.wind.x as f32, scene.wind.y as f32, scene.gust as f32, WIND_SIDE as f32),
            weather: Vec4::new(scene.weather.cloud_cover as f32, scene.weather.cloud_base as f32, scene.weather.visibility as f32 * 1000.0, sun.z.asin() as f32),
            wind_map: Vec4::new(scene.wind_corner[0] as f32, scene.wind_corner[1] as f32, 0.0, 0.0),
            cascades,
            cascade_far: Vec4::from_array(CASCADES.map(|v| v as f32)),
            cascade_texel: Vec4::from_array(texels),
            light: four(light, power),
        }
    }
}

/// From rel to a shadow cascade's clip space, about the slice of the view between two distances: a sphere, so that it does not breathe as the view
/// turns, moved by whole texels, so that edges do not crawl. And the size of a texel [m].
#[allow(clippy::too_many_arguments)]
fn cascade(eye: DVec3, turn: DQuat, fov: f64, aspect: f64, near: f64, far: f64, light: DVec3, texels: f64) -> (DMat4, f64) {
    let t = (fov / 2.0).tan();
    let k = 1.0 + t * t * (1.0 + aspect * aspect);
    let middle = ((near + far) / 2.0 * k).min(far);
    let radius = ((far - middle).powi(2) + far * far * (k - 1.0)).sqrt().max(((middle - near).powi(2) + near * near * (k - 1.0)).sqrt());
    let radius = (radius * 16.0).ceil() / 16.0;
    let texel = 2.0 * radius / texels;
    let center = eye + turn * DVec3::new(0.0, 0.0, -middle);
    let right = DVec3::Y.cross(light).normalize_or(DVec3::X);
    let up = light.cross(right);
    let snap = |v: f64| (v / texel).floor() * texel;
    let (x, y) = (snap(center.dot(right)), snap(center.dot(up)));
    let back = radius + (radius * 4.0).clamp(60.0, 1500.0); // Toward the sun: what stands outside the view and throws its shadow into it
    let depth = back + radius;
    // z: 0 at `back` toward the light, 1 at `radius` past the center
    let rows = DMat3::from_cols(right / radius, up / radius, -light / depth).transpose();
    let shift = DVec3::new((eye.dot(right) - x) / radius, (eye.dot(up) - y) / radius, (back - (eye - center).dot(light)) / depth);
    (DMat4::from_translation(shift) * DMat4::from_mat3(rows), texel)
}

impl Targets {
    fn new(gpu: &Gpu, layouts: &[wgpu::BindGroupLayout; 4], out: (u32, u32), scale: f32) -> Self {
        let out = (out.0.max(8), out.1.max(8));
        let size = (((out.0 as f32 * scale) as u32).max(8), ((out.1 as f32 * scale) as u32).max(8));
        let draw = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let target = |label, size, format| view(&gpu.target(label, size, format, draw));
        let gbuffer = GBUFFER.map(|f| target("gbuffer", size, f));
        let depth = target("depth", size, DEPTH);
        let occlusion = target("occlusion", size, wgpu::TextureFormat::R8Unorm);
        let lit = target("lit", size, HDR);
        let history = [target("history", out, HDR), target("history", out, HDR)];
        let t = wgpu::BindingResource::TextureView;
        let lighting = gpu.group("lighting", &layouts[0], &[t(&gbuffer[0]), t(&gbuffer[1]), t(&gbuffer[2]), t(&depth), t(&occlusion)]);
        let occluding = gpu.group("occlusion", &layouts[1], &[t(&depth), t(&gbuffer[1])]);
        let temporal = [1, 0].map(|k: usize| gpu.group("temporal", &layouts[2], &[t(&lit), t(&history[k]), t(&gbuffer[3]), t(&depth)]));
        let post = [0, 1].map(|k: usize| gpu.group("post", &layouts[3], &[t(&history[k])]));
        Self { size, out, gbuffer, depth, occlusion, lit, history, lighting, occluding, temporal, post }
    }
}

/// What a pass does with its depth at the start: clears it to a value, goes on with what is there, or only tests against it.
#[derive(Clone, Copy)]
pub enum Depth {
    Clear(f32),
    Keep,
    Read,
}

/// A pass into `colors` (cleared, or else kept) and a depth.
pub fn begin<'e>(encoder: &'e mut wgpu::CommandEncoder, label: &str, colors: &[(&wgpu::TextureView, bool)], depth: Option<(&wgpu::TextureView, Depth)>) -> wgpu::RenderPass<'e> {
    let attachments: Vec<_> = colors
        .iter()
        .map(|&(view, clear)| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
            })
        })
        .collect();
    encoder
        .begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &attachments,
            depth_stencil_attachment: depth.map(|(view, start)| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: match start {
                    Depth::Clear(v) => Some(wgpu::Operations { load: wgpu::LoadOp::Clear(v), store: wgpu::StoreOp::Store }),
                    Depth::Keep => Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    Depth::Read => None,
                },
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
        .forget_lifetime()
}

/// Camera axes to clip space: depth 1 at the near plane, 0 at infinity.
fn projection(fov: f64, aspect: f64, near: f64) -> DMat4 {
    let f = 1.0 / (fov / 2.0).tan();
    DMat4::from_cols(DVec4::X * (f / aspect), DVec4::Y * f, -DVec4::W, DVec4::Z * near)
}

fn halton(mut i: u64, base: u64) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f64;
        r += f * (i % base) as f64;
        i /= base;
    }
    r
}

/// A half float's bits.
pub fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 112;
    if e <= 0 {
        return sign; // Too small to matter
    }
    if e >= 31 {
        return sign | 0x7bff;
    }
    sign | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_parse() {
        for source in crate::shaders() {
            let (name, text) = crate::gpu::join(source);
            let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
        }
    }

    #[test]
    fn a_cascade_holds_its_slice_and_moves_by_whole_texels() {
        let c = crate::Camera::looking(DVec3::new(300.0, -20.0, 40.0), DVec3::new(0.0, 0.0, 10.0), 0.9);
        let light = DVec3::new(0.5, -0.4, 0.6).normalize();
        let (m, texel) = cascade(c.position, c.turn, c.fov, 1.78, 6.0, 45.0, light, 2048.0);
        let t = (c.fov / 2.0).tan();
        for d in [6.0, 45.0] {
            for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                let p = m.project_point3(c.turn * DVec3::new(sx * t * 1.78 * d, sy * t * d, -d));
                assert!(p.x.abs() <= 1.0 + 1e-3 && p.y.abs() <= 1.0 + 1e-3 && (0.0..=1.0).contains(&p.z), "{p}");
            }
        }
        let point = DVec3::new(290.0, -20.0, 38.0);
        let at = |eye: DVec3| cascade(eye, c.turn, c.fov, 1.78, 6.0, 45.0, light, 2048.0).0.project_point3(point - eye);
        let moved = (at(c.position) - at(c.position + DVec3::new(0.37, 0.11, 0.05))) * 1024.0;
        assert!((moved.x - moved.x.round()).abs() < 1e-6 && (moved.y - moved.y.round()).abs() < 1e-6 && texel > 0.0, "{moved}");
    }

    #[test]
    fn halves() {
        assert_eq!([half(1.0), half(-2.0), half(0.5), half(65504.0), half(0.0)], [0x3c00, 0xc000, 0x3800, 0x7bff, 0]);
    }
}
