//! The sky: the air's tables, clouds and their shadows, the light of all of it on the land, and the night's lights. What it makes, other shaders
//! read by shaders/atmosphere.wgsl.

use glam::{DVec2, DVec3, Mat4, Vec4};
use wgpu::{BindingResource, BindingType, ShaderStages, StorageTextureAccess, TextureUsages as U, TextureViewDimension::*};

use crate::{
    clouds::{self, Named},
    frame::{Frame, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, HDR},
    renderer::{Level, Shared},
    scene, Assets, Scene,
};

pub const SHADERS: &[Source] = &[TABLES, NOISE, MAP, PICTURE, DOME, NIGHT];
const TABLES: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "sky_tables.wgsl");
const NOISE: Source = wgsl!("common.wgsl", "clouds_noise.wgsl");
const MAP: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "clouds.wgsl", "clouds_map.wgsl");
const PICTURE: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "clouds.wgsl", "clouds_picture.wgsl");
const DOME: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "clouds.wgsl", "sky_dome.wgsl");
const NIGHT: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "sky_night.wgsl");

pub const DOME_SIDE: u32 = 256;
pub const DOME_MIPS: u32 = 6;
const MAP_SIDE: u32 = 512;
/// The clouds' map, the dome, the depths and the clouds' shadows are redrawn in this many frames: in half a second a cloud goes a few metres.
const STEPS: u32 = 32;
const NOISE_SIDE: u32 = 128;
/// Rows of the sky's table, and how many of them are made anew a frame.
pub const VIEW_ROWS: u32 = 192;
const VIEW_ROWS_A_FRAME: u32 = 8;
/// Directions of the skyline; a fourth of them is looked along a frame.
const SKYLINE: u32 = 512;

/// The sizes of what a small GPU has coarser.
pub struct Sizes {
    /// The picture's clouds, whatever its own size.
    pub clouds: (u32, u32),
    pub aerial: (u32, u32, u32),
    /// Side of the map of their shadows.
    pub shadow: u32,
    /// Voxels of their optical depth toward the light, over the map and the slab.
    depths: (u32, u32, u32),
}
pub fn sizes(level: Level) -> Sizes {
    if level == Level::Low {
        Sizes { clouds: (640, 360), aerial: (64, 36, 32), shadow: 512, depths: (128, 128, 16) }
    } else {
        Sizes { clouds: (1280, 720), aerial: (96, 54, 40), shadow: 1024, depths: (256, 256, 24) }
    }
}

/// A compute pass: its pipeline and both its groups.
struct Pass {
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
}

impl Pass {
    fn run(&self, pass: &mut wgpu::ComputePass, x: u32, y: u32, z: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[0], &[]);
        pass.set_bind_group(1, &self.groups[1], &[]);
        pass.dispatch_workgroups(x, y, z);
    }
}

/// Group 0 as shaders/world.wgsl has it, by binding: a pass that makes one of the light's textures binds only those that it reads.
struct Maker<'a> {
    gpu: &'a Gpu,
    world: Vec<(BindingType, BindingResource<'a>)>,
}

type Own<'a> = (u32, BindingType, BindingResource<'a>);

impl Maker<'_> {
    fn group(&self, label: &str, some: &[Own]) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
        let layout: Vec<_> = some.iter().map(|b| wgpu::BindGroupLayoutEntry { binding: b.0, visibility: ShaderStages::COMPUTE, ty: b.1, count: None }).collect();
        let layout = self.gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &layout });
        let entries: Vec<_> = some.iter().map(|b| wgpu::BindGroupEntry { binding: b.0, resource: b.2.clone() }).collect();
        let group = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: &layout, entries: &entries });
        (layout, group)
    }
    /// `reads`: what it reads of the light's textures, by binding. `own`: its group 1.
    fn pass(&self, source: Source, entry: &str, reads: &[u32], own: &[Own]) -> Pass {
        let shared: Vec<Own> = (0..6).chain(reads.iter().copied()).map(|i| (i, self.world[i as usize].0, self.world[i as usize].1.clone())).collect();
        let (a, b) = (self.group(entry, &shared), self.group(entry, own));
        Pass { pipeline: self.gpu.compute(entry, source, &[&a.0, &b.0], entry), groups: [a.1, b.1] }
    }
}

const OUT: BindingType = BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format: HDR, view_dimension: D2 };
const OUT_DEEP: BindingType = BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format: HDR, view_dimension: D3 };

const OUT_BYTES: BindingType = BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba8Unorm, view_dimension: D3 };

/// As `Clouds` in shaders/clouds.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cloudy {
    drift: Vec4,
    rows: Vec4,
    slab: Vec4,
    made: Vec4,
}

/// As `Night` in shaders/sky_night.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NightLights {
    turn: Mat4,
    moon_right: Vec4,
    moon_up: Vec4,
}

pub struct Sky {
    sizes: Sizes,
    cloudy: wgpu::Buffer,
    named: wgpu::Buffer,
    /// How far the wind has carried the clouds [m].
    drift: DVec2,
    map: Pass,
    /// Those of the clear air, for its visibility.
    clear: [Pass; 2],
    sky_view: Pass,
    aerial: Pass,
    shadow: Pass,
    depths: Pass,
    skyline: Pass,
    trace: Pass,
    resolve: Pass,
    /// The picture's clouds of this frame, on their way to `Shared::clouds` and `cloud_span`, which hold the last frame's until then.
    next: [wgpu::Texture; 2],
    clouds: [wgpu::Texture; 2],
    dome: Pass,
    blur: Vec<Pass>,
    light: Pass,
    night: Night,
    /// The weather that the tables and maps were made for: when it changes they are made whole again.
    made_for: Option<[f64; 5]>,
    frame: u32,
}

impl Sky {
    /// `types` and `resources`: group 0 of every pass, in order.
    pub fn new(gpu: &Gpu, layouts: &Layouts, types: &[BindingType], resources: Vec<BindingResource>, shared: &Shared, level: Level, assets: &mut Assets) -> Self {
        let sizes = sizes(level);
        let make = Maker { gpu, world: types.iter().copied().zip(resources).collect() };
        let t = BindingResource::TextureView;
        let cloudy = gpu.empty_buffer("clouds", size_of::<Cloudy>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let map_view = view(&gpu.target("cloud map", (MAP_SIDE, MAP_SIDE), HDR, U::STORAGE_BINDING));
        let named = gpu.empty_buffer("clouds with names", size_of::<Named>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let noise = view(&gpu.texture("cloud noise", (NOISE_SIDE, NOISE_SIDE, NOISE_SIDE), wgpu::TextureDimension::D3, 1, wgpu::TextureFormat::Rgba8Unorm, U::STORAGE_BINDING | U::TEXTURE_BINDING));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let groups = NOISE_SIDE / 4;
        make.pass(NOISE, "make", &[], &[(0, OUT_BYTES, t(&noise))]).run(&mut encoder.begin_compute_pass(&Default::default()), groups, groups, groups);
        gpu.queue.submit([encoder.finish()]);

        let multiple = view(&gpu.target("multiple", (32, 32), HDR, U::STORAGE_BINDING));
        let [transmittance, sky_view, aerial, shadow] = [&shared.transmittance, &shared.sky_view, &shared.aerial, &shared.cloud_shadow].map(view);
        let table = (0, bind::TEXTURE, t(&multiple));
        let clear = [
            make.pass(TABLES, "transmittance", &[], &[(1, OUT, t(&transmittance))]),
            make.pass(TABLES, "scatter_again", &[6], &[(1, OUT, t(&multiple))]),
        ];
        let sky_view = make.pass(TABLES, "sky_view", &[6, 11, 21], &[table.clone(), (1, OUT, t(&sky_view)), (4, bind::UNIFORM, cloudy.as_entire_binding())]);
        let aerial = make.pass(TABLES, "aerial", &[6, 8, 11, 21], &[table, (2, OUT_DEEP, t(&aerial)), (3, bind::VOLUME, t(&noise))]);

        // What every pass that sees clouds binds, and then what it makes
        let seen: [Own; 3] = [(0, bind::UNIFORM, cloudy.as_entire_binding()), (1, bind::TEXTURE, t(&map_view)), (2, bind::VOLUME, t(&noise))];
        let map = make.pass(MAP, "map", &[], &[(0, bind::UNIFORM, cloudy.as_entire_binding()), (1, bind::UNIFORM, named.as_entire_binding()), (3, OUT, t(&map_view))]);
        let depth_view = view(&gpu.texture("cloud depth", sizes.depths, wgpu::TextureDimension::D3, 1, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING));
        let depth: [Own; 1] = [(7, bind::VOLUME, t(&depth_view))];
        let depths = make.pass(PICTURE, "depths", &[], &[&seen[..], &[(8, OUT_DEEP, t(&depth_view))]].concat());
        let shadow = make.pass(PICTURE, "shadow", &[], &[&seen[..], &[(3, OUT, t(&shadow))]].concat());
        let traced = ["clouds traced", "their span"].map(|label| view(&gpu.target(label, (sizes.clouds.0 / 2, sizes.clouds.1 / 2), HDR, U::STORAGE_BINDING)));
        let next = ["clouds", "their span"].map(|label| gpu.target(label, sizes.clouds, HDR, U::STORAGE_BINDING | U::COPY_SRC));
        let next_views = next.each_ref().map(view);
        let lines = gpu.empty_buffer("skyline", SKYLINE as u64 * 4, wgpu::BufferUsages::STORAGE);
        let skyline = make.pass(DOME, "skyline", &[13, 17], &[(0, bind::UNIFORM, cloudy.as_entire_binding()), (7, bind::WRITE, lines.as_entire_binding())]);
        let trace = make.pass(PICTURE, "trace", &[6, 7, 8, 9, 14], &[&seen[..], &depth[..], &[(3, OUT, t(&traced[0])), (4, OUT, t(&traced[1])), (9, bind::READ, lines.as_entire_binding())]].concat());
        let resolve = make.pass(
            PICTURE,
            "resolve",
            &[14, 15],
            &[(0, bind::UNIFORM, cloudy.as_entire_binding()), (3, OUT, t(&next_views[0])), (4, OUT, t(&next_views[1])), (5, bind::TEXTURE, t(&traced[0])), (6, bind::TEXTURE, t(&traced[1]))],
        );

        let level = |i| shared.sky_dome.create_view(&wgpu::TextureViewDescriptor { base_mip_level: i, mip_level_count: Some(1), ..Default::default() });
        let levels: Vec<_> = (0..DOME_MIPS).map(level).collect();
        let open = view(&gpu.target("sky without mountains", (DOME_SIDE / 8, DOME_SIDE / 8), HDR, U::STORAGE_BINDING));
        let dome = make.pass(DOME, "dome", &[6, 7, 8, 11, 13, 17, 18, 19, 21], &[&seen[..], &depth[..], &[(3, OUT, t(&levels[0])), (6, OUT, t(&open))]].concat());
        let blur = levels.windows(2).map(|l| make.pass(DOME, "blur", &[], &[(3, OUT, t(&l[1])), (4, bind::TEXTURE, t(&l[0]))])).collect();
        let light = make.pass(DOME, "light", &[6, 7], &[(0, bind::UNIFORM, cloudy.as_entire_binding()), (4, bind::TEXTURE, t(&open)), (5, bind::WRITE, shared.sky_light.as_entire_binding())]);
        let night = Night::new(gpu, layouts, assets);
        Self {
            sizes, cloudy, named, drift: DVec2::ZERO, map, clear, sky_view, aerial, shadow, depths, skyline, trace, resolve, next, clouds: [shared.clouds.clone(), shared.cloud_span.clone()], dome, blur, light, night,
            made_for: None, frame: 0,
        }
    }
}


impl Layer for Sky {
    fn name(&self) -> &'static str {
        "sky"
    }

    fn prepare(&mut self, frame: &mut Frame) {
        let (scene, gpu) = (frame.scene, frame.gpu);
        let w = &scene.weather;
        let weather = [w.visibility, w.cloud_cover, w.cloud_base, w.hour, w.day];
        // A clock that runs moves the light slowly enough for the parts to follow in their turns
        let same = |m: [f64; 5]| (m[3] - w.hour).abs() < 0.05 && [0, 1, 2, 4].iter().all(|&i| m[i] == weather[i]);
        let whole = scene.camera.cut || !self.made_for.is_some_and(same);
        self.drift += scene.wind.truncate() * 2.0 * scene.dt; // Twice the wind at 10 m, up there
        let (low, high) = clouds::slab(scene);
        // At the low setting what changes slowly is seen to in turns, a fourth of it a frame
        let low_setting = frame.quality.level == Level::Low;
        let pause = if low_setting && !whole { 4 } else { 1 };
        let turn = |k: u32| self.frame % pause == k % pause;
        let part = if whole { 1 } else if low_setting { STEPS / 2 } else { STEPS };
        let row = |side: u32| (self.frame / pause % part * side / part) as f32;
        let view_row = if whole { 0 } else { self.frame / pause * VIEW_ROWS_A_FRAME % VIEW_ROWS };
        let line = if whole { 0 } else { self.frame % 4 * SKYLINE / 4 };
        let sheet = ((w.cloud_cover - 0.5) / 0.5).clamp(0.0, 1.0);
        let cloudy = Cloudy {
            drift: Vec4::new(self.drift.x as f32, self.drift.y as f32, (scene.time * 0.7) as f32, row(MAP_SIDE)),
            rows: Vec4::new(row(DOME_SIDE), row(self.sizes.depths.1), row(self.sizes.shadow), if low_setting { 40.0 } else { 60.0 }),
            slab: Vec4::new(low as f32, high as f32, sheet as f32, (0.2 + 1.2 * w.cloud_cover).min(0.9) as f32),
            made: Vec4::new(if whole { 1.0 } else { 0.0 }, view_row as f32, line as f32, if low_setting { 1.0 } else { 0.0 }),
        };
        gpu.queue.write_buffer(&self.cloudy, 0, bytemuck::bytes_of(&cloudy));
        gpu.queue.write_buffer(&self.named, 0, bytemuck::bytes_of(&clouds::named(w, &scene.thermals, scene.wind.truncate(), scene.time)));
        self.night.prepare(gpu, scene);

        let mut step = |label: &str, work: &dyn Fn(&mut wgpu::ComputePass)| {
            work(&mut frame.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None }));
            if let Some(times) = &mut frame.times {
                times.mark(frame.encoder, label);
            }
        };
        if self.made_for.is_none_or(|m| m[0] != w.visibility) {
            step("clear air", &|pass| {
                self.clear[0].run(pass, 256 / 8, 64 / 8, 1);
                self.clear[1].run(pass, 32 / 8, 32 / 8, 1);
            });
        }
        if turn(0) {
            step("map", &|pass| self.map.run(pass, MAP_SIDE / 8, MAP_SIDE / 8 / part, 1));
            step("shadow", &|pass| self.shadow.run(pass, self.sizes.shadow / 8, self.sizes.shadow / 8 / part, 1));
        }
        if turn(1) {
            let (x, y, z) = self.sizes.depths;
            step("depths", &|pass| self.depths.run(pass, x / 8, y / 8 / part, z));
        }
        if turn(2) {
            step("sky view", &|pass| self.sky_view.run(pass, 256 / 8, if whole { VIEW_ROWS } else { VIEW_ROWS_A_FRAME } / 8, 1));
        }
        if turn(3) {
            for _ in 0..if whole { 3 } else { 1 } { // The land's light and the sky's feed one another
                step("dome", &|pass| self.dome.run(pass, DOME_SIDE / 8, DOME_SIDE / 8 / part, 1));
                step("blur", &|pass| {
                    for (i, blur) in self.blur.iter().enumerate() {
                        let n = (DOME_SIDE >> (i + 1)) / 8;
                        blur.run(pass, n, n, 1);
                    }
                });
                step("light", &|pass| self.light.run(pass, 1, 1, 1));
            }
        }
        step("aerial", &|pass| self.aerial.run(pass, self.sizes.aerial.0 / 8, self.sizes.aerial.1.div_ceil(8), 1));
        step("skyline", &|pass| self.skyline.run(pass, SKYLINE / 64 / if whole { 1 } else { 4 }, 1, 1));
        let (x, y) = (self.sizes.clouds.0 / 16, self.sizes.clouds.1.div_ceil(16));
        step("trace", &|pass| self.trace.run(pass, x, y, 1));
        step("resolve", &|pass| self.resolve.run(pass, x, y, 1));
        for (from, to) in self.next.iter().zip(&self.clouds) {
            frame.encoder.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), from.size());
        }
        if whole {
            self.made_for = Some(weather);
        }
        self.frame += 1;
    }

    fn glass(&self, pass: &mut wgpu::RenderPass) {
        self.night.draw(pass);
    }
}

/// The moon, the stars and the Milky Way (shaders/sky_night.wgsl).
struct Night {
    lights: wgpu::Buffer,
    group: wgpu::BindGroup,
    stars: wgpu::RenderPipeline,
    moon: wgpu::RenderPipeline,
    milky_way: wgpu::RenderPipeline,
    count: u32,
    moon_picture: bool,
    /// Whether each is over the horizon and to be seen: stars, moon, Milky Way.
    show: [bool; 3],
}

impl Night {
    fn new(gpu: &Gpu, layouts: &Layouts, assets: &mut Assets) -> Self {
        let layout = gpu.layout("night", ShaderStages::VERTEX_FRAGMENT, &[bind::UNIFORM, bind::READ, bind::TEXTURE, bind::TEXTURE]);
        let stars: Vec<[f32; 8]> = include_bytes!("stars.bin")
            .as_chunks()
            .0
            .iter()
            .map(|b: &[u8; 16]| {
                let [ra, dec, magnitude, color] = std::array::from_fn(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]));
                let light = 2.54e-9 * 10f32.powf(-0.4 * magnitude); // 2.54 microlux at magnitude 0
                let [r, g, b] = star_color(color);
                [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin(), light, r, g, b, 0.0]
            })
            .collect();
        let buffer = gpu.buffer("stars", bytemuck::cast_slice(&stars), wgpu::BufferUsages::STORAGE);
        let lights = gpu.empty_buffer("night", size_of::<NightLights>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let black = gpu.target("none", (1, 1), wgpu::TextureFormat::Rgba8Unorm, U::COPY_DST);
        gpu.write(&black, 0, 0, &[0, 0, 0, 255]);
        let mut picture = |name: &str| assets.take_picture(name).map(|p| gpu.picture(name, &p, true));
        let (moon, milky_way) = (picture("sky-moon.jpg"), picture("sky-milkyway.jpg"));
        let views = [view(moon.as_ref().unwrap_or(&black)), view(milky_way.as_ref().unwrap_or(&black))];
        let group = gpu.group("night", &layout, &[lights.as_entire_binding(), buffer.as_entire_binding(), BindingResource::TextureView(&views[0]), BindingResource::TextureView(&views[1])]);
        let draw = |label, vs, fs| gpu.draw(Draw { label, source: NIGHT, layouts: &[&layouts.world, &layout], vs, fs: Some(fs), into: Into::Glass, ..Default::default() });
        Self {
            lights,
            group,
            stars: draw("stars", "star", "star_light"),
            moon: draw("moon", "moon", "moon_light"),
            milky_way: draw("milky way", "whole", "milky_light"),
            count: stars.len() as u32,
            moon_picture: moon.is_some(),
            show: [false; 3],
        }
    }

    fn prepare(&mut self, gpu: &Gpu, scene: &Scene) {
        let (hour, day) = (scene.weather.hour, scene.weather.day);
        let turn = scene::sky_turn(hour, day);
        let (sun, moon) = (scene::sun_direction(hour, day), scene::moon_direction(hour, day));
        let right = moon.cross(turn.z_axis).normalize_or(DVec3::X); // The moon's north is within 25 degrees of the sky's
        let up = right.cross(moon);
        let four = |v: DVec3, w: f32| v.as_vec3().extend(w);
        let lights = NightLights { turn: Mat4::from_mat3(turn.as_mat3()), moon_right: four(right, if self.moon_picture { 1.0 } else { 0.0 }), moon_up: four(up, 0.0) };
        gpu.queue.write_buffer(&self.lights, 0, bytemuck::bytes_of(&lights));
        self.show = [sun.z < -0.02, moon.z > -0.01 && scene::moon_light(hour, day) > 0.0, sun.z < -0.17];
    }

    fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_bind_group(1, &self.group, &[]);
        for (pipeline, vertices, count, show) in [(&self.milky_way, 3, 1, self.show[2]), (&self.stars, 6, self.count, self.show[0]), (&self.moon, 6, 1, self.show[1])] {
            if show {
                pass.set_pipeline(pipeline);
                pass.draw(0..vertices, 0..count);
            }
        }
    }
}

/// Linear sRGB of luminance 1 for a star's B-V: a black body's of its temperature (Ballesteros 2012), as fitted by a line in each color.
fn star_color(bv: f32) -> [f32; 3] {
    let t = 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62));
    let x = (6500.0 / t.clamp(2500.0, 30000.0) - 1.0).clamp(-0.6, 1.6);
    let c = [1.0 + 0.85 * x, 1.0 - 0.1 * x, (1.0 - 0.75 * x).max(0.05)];
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    c.map(|v| v.max(0.0) / l)
}
