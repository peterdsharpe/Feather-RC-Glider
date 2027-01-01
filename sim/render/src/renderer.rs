//! One frame, from the scene to the canvas.

use glam::{DMat3, DMat4, DQuat, DVec3, DVec4, Mat4, Vec4, Vec4Swizzles};

use crate::{
    airlines::AirLines,
    airplane::Airplane,
    eye::Eye,
    frame::{Frame, Globals, Layer, Layouts},
    gpu::{bind, view, Gpu, DEPTH, HDR},
    picture::{Picture, Targets},
    scene::{self, main_light, moon_direction, moon_light, sun_direction, WIND_MAP, WIND_SIDE},
    sky::{self, Sky},
    props::Props,
    terrain::{self, Materials, Terrain},
    times::Times,
    Assets, Scene,
};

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
}

impl Default for Quality {
    fn default() -> Self {
        Self { level: Level::High, scale: 1.0 }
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
    fn new(gpu: &Gpu, quality: Quality) -> Self {
        use wgpu::{TextureDimension::D3, TextureUsages as U};
        let sizes = sky::sizes(quality.level);
        let made = U::STORAGE_BINDING | U::RENDER_ATTACHMENT | U::COPY_DST;
        Self {
            transmittance: gpu.target("transmittance", (256, 64), HDR, made),
            sky_view: gpu.target("sky view", (256, sky::VIEW_ROWS), HDR, made),
            sky_light: gpu.empty_buffer("sky light", 9 * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM),
            aerial: gpu.texture("aerial", sizes.aerial, D3, 1, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_DST),
            shadow: shadow_map(gpu, quality.level),
            cloud_shadow: gpu.target("cloud shadow", (sizes.shadow, sizes.shadow), HDR, made),
            clouds: gpu.target("clouds", sizes.clouds, HDR, U::COPY_DST),
            cloud_span: gpu.target("cloud span", sizes.clouds, HDR, U::COPY_DST),
            sky_dome: gpu.texture("sky dome", (sky::DOME_SIDE, sky::DOME_SIDE, 1), wgpu::TextureDimension::D2, sky::DOME_MIPS, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING),
            wind: gpu.target("wind", (WIND_MAP, WIND_MAP), wgpu::TextureFormat::Rg16Float, U::COPY_DST),
            ground: terrain::Textures::new(gpu, quality.level, crate::grass::clumps(gpu)),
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
fn world_views(shared: &Shared) -> ([wgpu::TextureView; 16], wgpu::TextureView) {
    let s = shared;
    let shadow = s.shadow.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let g = &s.ground;
    let all = [
        &s.transmittance, &s.sky_view, &s.aerial, &s.cloud_shadow, &s.wind, &g.height[0], &s.clouds, &s.cloud_span, &s.sky_dome, &g.height[1], &g.color[0], &g.color[1], &g.cover, &g.shade,
        &g.open, &g.meadow,
    ];
    (all.map(view), shadow)
}

fn world_resources<'a>(fixed: &'a Fixed, shared: &'a Shared, (views, shadow): &'a ([wgpu::TextureView; 16], wgpu::TextureView)) -> Vec<wgpu::BindingResource<'a>> {
    let mut all = fixed.resources();
    let mut views = views.iter().map(wgpu::BindingResource::TextureView);
    all.extend(views.by_ref().take(2));
    all.push(shared.sky_light.as_entire_binding());
    all.extend(views.by_ref().take(1));
    all.push(wgpu::BindingResource::TextureView(shadow));
    all.extend(views);
    all
}

/// The bindings of `Layouts::world` and of `Layouts::land` beyond the fixed ones, and the stages that see the latter's.
const WORLD: [u32; 10] = [6, 7, 8, 9, 10, 11, 14, 15, 16, 21];
const LAND: [(u32, wgpu::ShaderStages); 8] = {
    const PLACE: wgpu::ShaderStages = wgpu::ShaderStages::VERTEX.union(wgpu::ShaderStages::COMPUTE);
    const ALL: wgpu::ShaderStages = PLACE.union(wgpu::ShaderStages::FRAGMENT);
    [(12, wgpu::ShaderStages::COMPUTE), (13, PLACE), (17, PLACE), (18, ALL), (19, ALL), (20, ALL), (22, ALL), (23, wgpu::ShaderStages::COMPUTE)]
};

/// The groups of both.
fn world_groups(gpu: &Gpu, layouts: &Layouts, fixed: &Fixed, shared: &Shared) -> [wgpu::BindGroup; 2] {
    let views = world_views(shared);
    let all = world_resources(fixed, shared, &views);
    let group = |label, layout, some: &mut dyn Iterator<Item = u32>| {
        let entries: Vec<_> = (0..6).chain(some).map(|i| wgpu::BindGroupEntry { binding: i, resource: all[i as usize].clone() }).collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
    };
    [group("world", &layouts.world, &mut WORLD.into_iter()), group("land", &layouts.land, &mut LAND.into_iter().map(|b| b.0))]
}

/// A shadow cascade as it was last drawn.
#[derive(Clone, Copy)]
struct Drawn {
    matrix: DMat4,
    texel: f64,
    depth: f64,
    eye: DVec3,
    light: DVec3,
}

#[derive(Clone, Copy)]
struct Last {
    view_proj: DMat4,
    eye: DVec3,
    jitter: [f32; 2],
    exposure: f64,
    turn: DQuat,
    airplane: DVec3,
    sun: DVec3,
}

impl Last {
    /// Whether anything can have moved by some 4 pixels since: the view's turn, the ground 2 m off, or the airplane.
    fn moves_on(&self, scene: &Scene, height: f64) -> bool {
        let c = &scene.camera;
        let moved = c.position - self.eye;
        let past = (scene.airplane.position - self.airplane - moved).length() / (scene.airplane.position - c.position).length().max(0.3);
        let angle = c.turn.angle_between(self.turn) + (moved.length() / 2.0).max(past);
        angle > 4.0 * 2.0 * (c.fov / 2.0).tan() / height
    }
}

/// Cosine of how far the sun moves between two frames only when the hour is set anew: 3 degrees, or 12 minutes.
const ANOTHER_HOUR: f64 = 0.9986;

pub struct Renderer {
    pub gpu: Gpu,
    pub shared: Shared,
    pub layouts: Layouts,
    pub layers: Vec<Box<dyn Layer>>,
    quality: Quality,
    fixed: Fixed,
    times: Times,
    detail: bool,
    plain: wgpu::BindGroup,
    world: wgpu::BindGroup,
    land: wgpu::BindGroup,
    cascade_buffer: wgpu::Buffer,
    cascade_group: wgpu::BindGroup,
    cascade_views: Vec<wgpu::TextureView>,
    drawn: [Option<Drawn>; 4],
    /// Which of them this frame draws.
    due: [bool; 4],
    picture: Picture,
    targets: Targets,
    eye: Eye,
    /// The scene stands still, and while the view does too, the frames are averaged without end: a picture as sharp and as smooth as it can be.
    pub still: bool,
    frame: u64,
    last: Option<Last>,
}

/// Told how much is done, 0 to 1, of something long; while it is waited for the browser may go on, and an error ends what goes on.
pub type Tell<'a> = &'a dyn Fn(f64) -> std::pin::Pin<Box<dyn Future<Output = Result<(), String>> + 'a>>;

impl Renderer {
    /// Made while its files still come (`Assets::need`): first what needs none, before all the pipelines that the rest is
    /// made with, and the slowest ones. `tell`: how much of it is done, 0 to 1;
    /// an error of its, as of a file, ends it. `meanwhile` is called when only the land's files are waited for. What is asked of the GPU may still be going
    /// on when this is done.
    pub async fn new(gpu: Gpu, out: (u32, u32), quality: Quality, assets: &mut Assets, tell: Tell<'_>, meanwhile: impl FnOnce()) -> Result<Self, String> {
        // Each step is done twice: here, and some time later on the GPU, which is not waited for until nothing else is left to do
        const STEPS: f64 = 7.0;
        let mut asked: Vec<std::pin::Pin<Box<dyn Future<Output = ()>>>> = vec![];
        let mut breathe = async || {
            asked.push(Box::pin(gpu.done()));
            tell(asked.len() as f64 / STEPS / 2.0).await
        };
        let all = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let common = [bind::UNIFORM, bind::SAMPLER, bind::SAMPLER, bind::NEAREST, bind::COMPARISON, bind::TEXTURE];
        let light = [
            bind::TEXTURE, bind::TEXTURE, bind::UNIFORM, bind::VOLUME, bind::DEPTH_ARRAY, bind::TEXTURE, bind::TEXTURE, bind::EXACT, bind::TEXTURE, bind::TEXTURE, bind::TEXTURE,
            bind::EXACT, bind::TEXTURE, bind::TEXTURE, bind::TEXTURE, bind::ARRAY, bind::TEXTURE, bind::TEXTURE,
        ];
        let types = [&common[..], &light[..]].concat();
        let layouts = Layouts {
            plain: gpu.layout("plain", all, &common),
            world: gpu.layout_of("world", &(0..6).chain(WORLD).map(|i| (i, all, types[i as usize])).collect::<Vec<_>>()),
            land: gpu.layout_of("land", &(0..6).map(|i| (i, all)).chain(LAND).map(|(i, stages)| (i, stages, types[i as usize])).collect::<Vec<_>>()),
            cascade: gpu.layout("cascade", wgpu::ShaderStages::VERTEX_FRAGMENT, &[bind::UNIFORM_AT]),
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

        let cascade_buffer = gpu.empty_buffer("cascades", 4 * 256, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let cascade_group = gpu.group(
            "cascades",
            &layouts.cascade,
            &[wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &cascade_buffer, offset: 0, size: std::num::NonZeroU64::new(80) })],
        );

        let level = quality.level;
        terrain::tools(&gpu);
        let tools = crate::trees::Tools::new(&gpu);
        let materials = Materials::new(&gpu, level);
        let begun = terrain::Begun::new(&gpu, &layouts, level, &materials);
        let eye = Eye::new(&gpu);
        let mut picture = Picture::new(&gpu, &layouts);
        picture.set_low(&gpu, &layouts, level == Level::Low);
        breathe().await?;
        let shared = Shared::new(&gpu, quality);
        let [world, land] = world_groups(&gpu, &layouts, &fixed, &shared);
        let cascade_views = cascade_views(&shared.shadow);
        assets.need(&["sky-moon.jpg", "sky-milkyway.jpg"]).await?;
        let sky = Sky::new(&gpu, &layouts, &types, world_resources(&fixed, &shared, &world_views(&shared)), &shared, level, assets);
        breathe().await?;
        let (grass, lines) = (crate::grass::Grass::new(&gpu, &layouts, level), AirLines::new(&gpu, &layouts));
        assets.need(&["model-feather.bin", "model-balsa.webp"]).await?;
        let airplane = Airplane::new(&gpu, &layouts, assets);
        assets.need(&crate::pilot::FILES).await?;
        let pilot = crate::pilot::Pilot::new(&gpu, &layouts, assets);
        breathe().await?;
        meanwhile();
        let trees = crate::trees::Trees::new(&gpu, &layouts, tools, level, assets).await?;
        breathe().await?;
        assets.need(&["world.json"]).await?;
        assets.ground.as_deref().inspect(|ground| shared.ground.fill(&gpu, ground));
        let ground = Terrain::new(&gpu, begun, level, &shared.ground, &materials, assets);
        breathe().await?;
        assets.need(&["world-props.bin", "world-stones.bin"]).await?;
        let props = Props::new(&gpu, &layouts, &materials, assets);
        let stones = crate::stones::Stones::new(&gpu, &layouts, &materials, assets);
        breathe().await?;
        materials.fill(&gpu, assets).await?;
        breathe().await?;
        for (step, done) in (1..).zip(asked) {
            done.await;
            tell((STEPS + step as f64) / STEPS / 2.0).await?;
        }
        ground.fill(&gpu, &shared.ground, assets).await?;
        // As they are drawn: the ground last, as most of it is hidden by what stands on it
        let mut layers: Vec<Box<dyn Layer>> = vec![Box::new(sky), Box::new(props)];
        layers.extend(pilot.map(|p| Box::new(p) as _));
        layers.extend([Box::new(stones) as _, Box::new(airplane) as _, Box::new(grass) as _, Box::new(lines) as Box<dyn Layer>]);
        layers.extend(trees.map(|t| Box::new(t) as _));
        layers.push(Box::new(ground));
        let targets = picture.targets(&gpu, &eye, out, quality.scale, None);
        let times = Times::new(&gpu);
        Ok(Self {
            gpu, shared, layouts, layers, quality, fixed, times, detail: false, plain, world, land, cascade_buffer, cascade_group, cascade_views, drawn: [None; 4], due: [true; 4], picture, targets, eye, still: false, frame: 0, last: None,
        })
    }

    pub fn resize(&mut self, out: (u32, u32), scale: f32) {
        self.quality.scale = scale;
        self.targets = self.picture.targets(&self.gpu, &self.eye, out, scale, Some(&self.targets));
        self.times.begin_anew();
    }

    pub fn set_quality(&mut self, quality: Quality) {
        let before = std::mem::replace(&mut self.quality, quality);
        if quality.level != before.level {
            self.shared.shadow = shadow_map(&self.gpu, quality.level);
            self.cascade_views = cascade_views(&self.shared.shadow);
            self.drawn = [None; 4];
            self.picture.set_low(&self.gpu, &self.layouts, quality.level == Level::Low);
            [self.world, self.land] = world_groups(&self.gpu, &self.layouts, &self.fixed, &self.shared);
        }
        if quality.level != before.level || quality.scale != before.scale {
            self.resize(self.targets.out, quality.scale);
        }
    }

    /// What each frame took on the GPU [ms], of those that have arrived since the last call, all drawn at this quality. Empty where it does not tell.
    pub fn took(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.times.fresh)
    }
    pub fn tells(&self) -> bool {
        self.times.told()
    }
    pub fn quality(&self) -> Quality {
        self.quality
    }
    /// The picture as rendered [px].
    pub fn size(&self) -> (u32, u32) {
        self.targets.size
    }

    pub fn times(&mut self) -> String {
        self.detail = true;
        format!("{}, at {} x {}", self.times.text(), self.targets.size.0, self.targets.size.1)
    }

    pub fn render(&mut self, scene: &Scene, screen: &wgpu::TextureView) {
        let last = self.last;
        let globals = self.globals_of(scene);
        let lens = self.quality.level > Level::Low && (scene.camera.aperture > 0.0 || last.is_some_and(|l| l.moves_on(scene, self.targets.out.1 as f64)));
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
            layer.prepare(&mut Frame { gpu: &self.gpu, scene, globals: &globals, plain: &self.plain, world: &self.world, land: &self.land, quality: self.quality, encoder: &mut encoder, times: self.detail.then_some(&mut self.times) });
            if self.detail {
                self.times.mark(&mut encoder, &format!("{} prepares", layer.name()));
            }
        }
        for (i, depth) in self.cascade_views.iter().enumerate().filter(|&(i, _)| self.due[i]) {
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
                pass.set_bind_group(0, &self.land, &[]);
                for layer in some {
                    layer.opaque(&mut pass);
                }
            }
            self.times.mark(&mut encoder, if self.detail { some[0].name() } else { "opaque" });
        }
        let k = (self.frame % 2) as usize;
        self.picture.light(&mut encoder, &mut self.times, &self.world, t, k);
        {
            let mut pass = begin(&mut encoder, "glass", &[(&t.lit, false), (&t.gbuffer[3], false)], Some((&t.depth, Depth::Read)));
            pass.set_bind_group(0, &self.world, &[]);
            for layer in &self.layers {
                layer.glass(&mut pass);
            }
        }
        self.times.mark(&mut encoder, "glass");
        self.picture.finish(&mut encoder, &mut self.times, &self.world, t, k, lens, &mut self.eye, screen);
        self.times.end(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        self.times.submitted();
        self.eye.send();
        self.frame += 1;
    }

    fn globals_of(&mut self, scene: &Scene) -> Globals {
        let c = &scene.camera;
        let (w, h) = (self.targets.size.0 as f64, self.targets.size.1 as f64);
        let aspect = self.targets.out.0 as f64 / self.targets.out.1 as f64;
        let view = DMat4::from_quat(c.turn.inverse());
        let proj = projection(c.fov, aspect, c.near);
        let sun = sun_direction(scene.weather.hour, scene.weather.day);
        // Pictures under another light are of no use either: brought to dusk's exposure, noon would shine through it for a second
        if c.cut || self.last.is_some_and(|l| l.sun.dot(sun) < ANOTHER_HOUR) {
            self.last = None;
            self.frame = 0;
        }
        let averaged = (self.targets.averaged.0 as f64, self.targets.averaged.1 as f64);
        // As many places as it takes for each pixel of what is averaged to be met by eight; of a still picture, a new one each time
        let samples = if self.still { 1024 } else { (8.0 / (w * h / (averaged.0 * averaged.1)).min(1.0)).ceil() as u64 };
        let i = self.frame % samples + 1;
        let jitter = DVec4::new((halton(i, 2) - 0.5) * 2.0 / w, (halton(i, 3) - 0.5) * 2.0 / h, 0.0, 0.0);
        let plain = proj * view;
        let jittered = DMat4::from_translation(jitter.xyz()) * plain;
        let (light, power) = main_light(scene.weather.hour, scene.weather.day);
        let (exposure, night, white) = self.eye.adapt(scene.dt, c.cut, sun, c.stops);
        let now = Last { view_proj: plain, eye: c.position, jitter: [jitter.x as f32, jitter.y as f32], exposure, turn: c.turn, airplane: scene.airplane.position, sun };
        let before = self.last.replace(now).unwrap_or(now);
        let still = self.still && plain == before.view_proj && c.position == before.eye;
        let gain = night_gain(sun.z); // Of all light, for the half floats' sake (shaders/common.wgsl)
        // What the last frame saw is as bright in this one's exposure as that has changed; if the hour was moved, light and exposure went together
        let brighter = if self.eye.fresh > 0 { 1.0 } else { exposure / before.exposure };
        let mut cascades = [Mat4::IDENTITY; 4];
        let mut texels = [0.0f32; 4];
        let mut depths = [0.0f32; 4];
        for k in 0..4 {
            // The far two by turns: what moves out there moves by less than their texels in a few frames. At the low level the three far ones, one
            // to a frame; the nearest is always drawn, as the airplane would else stand in its own last shadow
            let turns = if self.quality.level == Level::Low { [(1, 0), (3, 0), (6, 1), (6, 4)] } else { [(1, 0), (1, 0), (2, 0), (4, 1)] };
            let due = self.frame % turns[k].0 == turns[k].1;
            let stands = self.drawn[k].filter(|d| !due && !c.cut && d.light.dot(light) > 0.999999);
            let drawn = stands.unwrap_or_else(|| {
                let near = if k == 0 { c.near } else { CASCADES[k - 1] * 0.9 };
                let (matrix, texel, depth) = cascade(c.position, c.turn, c.fov, aspect, near, CASCADES[k], light, self.quality.level.shadow_size() as f64);
                Drawn { matrix, texel, depth, eye: c.position, light }
            });
            self.due[k] = stands.is_none();
            self.drawn[k] = Some(drawn);
            cascades[k] = (drawn.matrix * DMat4::from_translation(c.position - drawn.eye)).as_mat4();
            texels[k] = drawn.texel as f32;
            depths[k] = drawn.depth as f32;
        }
        let four = |v: DVec3, w: f64| Vec4::new(v.x as f32, v.y as f32, v.z as f32, w as f32);
        Globals {
            view_proj: jittered.as_mat4(),
            inv_view_proj: jittered.inverse().as_mat4(),
            view_proj_plain: plain.as_mat4(),
            prev_view_proj: before.view_proj.as_mat4(),
            view: view.as_mat4(),
            eye: four(c.position, c.position.z + 1350.0),
            eye_moved: four(c.position - before.eye, scene.dt),
            sun: four(sun, scene::SUN * gain),
            moon: four(moon_direction(scene.weather.hour, scene.weather.day), moon_light(scene.weather.hour, scene.weather.day) * gain),
            size: Vec4::new(w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32),
            out_size: Vec4::new(averaged.0 as f32, averaged.1 as f32, 1.0 / averaged.0 as f32, 1.0 / averaged.1 as f32),
            jitter: Vec4::new(jitter.x as f32, jitter.y as f32, before.jitter[0], before.jitter[1]),
            lens: Vec4::new((c.fov / 2.0).tan() as f32, aspect as f32, c.near as f32, (exposure / gain) as f32),
            clock: Vec4::new((scene.time % 4096.0) as f32, (self.frame % 65536) as f32, scene.weather.hour as f32, scene.weather.day as f32),
            wind: Vec4::new(scene.wind.x as f32, scene.wind.y as f32, scene.gust as f32, WIND_SIDE as f32),
            weather: Vec4::new(scene.weather.cloud_cover as f32, scene.weather.cloud_base as f32, scene.weather.visibility as f32 * 1000.0, sun.z.asin() as f32),
            wind_map: Vec4::new(scene.wind_corner[0] as f32, scene.wind_corner[1] as f32, gain as f32, (0..4).map(|k| (self.due[k] as u32) << k).sum::<u32>() as f32),
            cascades,
            cascade_far: Vec4::from_array(CASCADES.map(|v| v as f32)),
            cascade_texel: Vec4::from_array(texels),
            cascade_depth: Vec4::from_array(depths),
            light: four(light, power * gain),
            picture: Vec4::new(self.quality.level as u8 as f32, still as u8 as f32, night as f32, c.aperture as f32),
            focus: Vec4::new(c.focus as f32, brighter as f32, (h / self.targets.out.1 as f64) as f32, if self.quality.level == Level::Low { 4.0 } else { 2.0 }),
            white: white.as_vec3().extend(1.0),
        }
    }
}

/// What light is multiplied by while the sun is so far down: 1 by day, 2^14 from the end of the nautical twilight on.
fn night_gain(sun: f64) -> f64 {
    let x = ((-sun - 0.05) / 0.23).clamp(0.0, 1.0);
    (14.0 * x * x * (3.0 - 2.0 * x)).exp2()
}

/// From rel to a shadow cascade's clip space, about the slice of the view between two distances: a sphere, so that it does not breathe as the view
/// turns, moved by whole texels, so that edges do not crawl. And the size of a texel, and the depth [m].
#[allow(clippy::too_many_arguments)]
fn cascade(eye: DVec3, turn: DQuat, fov: f64, aspect: f64, near: f64, far: f64, light: DVec3, texels: f64) -> (DMat4, f64, f64) {
    let t = (fov / 2.0).tan();
    let k = 1.0 + t * t * (1.0 + aspect * aspect);
    let middle = ((near + far) / 2.0 * k).min(far);
    let radius = ((far - middle).powi(2) + far * far * (k - 1.0)).sqrt().max(((middle - near).powi(2) + near * near * (k - 1.0)).sqrt());
    // The far ones stay for up to 4 frames, in which the view may turn by some degrees
    let radius = (radius * if near > 40.0 { 1.06 } else { 1.0 } * 16.0).ceil() / 16.0;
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
    (DMat4::from_translation(shift) * DMat4::from_mat3(rows), texel, depth)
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

    /// `gpu::NUMBERED` says why.
    #[test]
    fn what_the_gpu_counts_is_drawn_without_builtin_numbers() {
        for source in crate::grass::SHADERS.iter().chain(crate::trees::SHADERS) {
            let (name, text) = crate::gpu::join(source);
            let once = name == "trees_bake.wgsl"; // Drawn in the start alone, as many as the processor says
            assert!(once || !text.contains("vertex_index") && !text.contains("instance_index"), "{name}");
        }
    }

    #[test]
    fn a_cascade_holds_its_slice_and_moves_by_whole_texels() {
        let c = crate::Camera::looking(DVec3::new(300.0, -20.0, 40.0), DVec3::new(0.0, 0.0, 10.0), 0.9);
        let light = DVec3::new(0.5, -0.4, 0.6).normalize();
        let (m, texel, _) = cascade(c.position, c.turn, c.fov, 1.78, 6.0, 45.0, light, 2048.0);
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
