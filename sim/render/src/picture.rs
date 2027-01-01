//! From the G-buffer to the screen: the passes over the whole picture, and the textures between them.

use crate::{
    eye::Eye,
    frame::Layouts,
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, DEPTH, GBUFFER, HDR},
    renderer::begin,
    times::Times,
};
use wgpu::{BindingResource::TextureView as T, TextureFormat::R32Float};

pub const SHADERS: &[Source] = &[DEPTHS, OCCLUSION, SETTLE, LIGHTING, TEMPORAL, LENS, GLARE, METER, POST];
const DEPTHS: Source = wgsl!("common.wgsl", "depths.wgsl");
const OCCLUSION: Source = wgsl!("common.wgsl", "occlusion.wgsl");
const SETTLE: Source = wgsl!("common.wgsl", "settle.wgsl");
const LIGHTING: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "screen.wgsl", "lighting.wgsl");
const TEMPORAL: Source = wgsl!("common.wgsl", "temporal.wgsl");
const LENS: Source = wgsl!("common.wgsl", "lens.wgsl");
const GLARE: Source = wgsl!("common.wgsl", "glare.wgsl");
const METER: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "meter.wgsl");
const POST: Source = wgsl!("common.wgsl", "post.wgsl");

/// Sizes of the half-size depth, and of the glare: from a quarter of the canvas down to 1/128.
const DEPTH_MIPS: u32 = 5;
const GLARE_SIZES: usize = 6;
/// Which size of the glare is counted for the exposure.
const METERED: usize = 2;

/// A pass over the whole of its targets.
struct Step {
    label: &'static str,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl Step {
    #[allow(clippy::too_many_arguments)]
    fn new(gpu: &Gpu, layouts: &Layouts, label: &'static str, source: Source, fs: &str, set: &[(&str, f64)], bindings: &[wgpu::BindingType], targets: &'static [wgpu::TextureFormat]) -> Self {
        let layout = gpu.layout(label, wgpu::ShaderStages::FRAGMENT, bindings);
        let pipeline = gpu.draw(Draw { label, source, layouts: &[&layouts.world, &layout], fs: Some(fs), into: Into::Targets(targets), set, ..Default::default() });
        Self { label, layout, pipeline }
    }
    fn group(&self, gpu: &Gpu, resources: &[wgpu::BindingResource]) -> wgpu::BindGroup {
        gpu.group(self.label, &self.layout, resources)
    }
    fn run(&self, encoder: &mut wgpu::CommandEncoder, world: &wgpu::BindGroup, group: &wgpu::BindGroup, targets: &[&wgpu::TextureView]) {
        let colors: Vec<_> = targets.iter().map(|&t| (t, true)).collect();
        let mut pass = begin(encoder, self.label, &colors, None);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, world, &[]);
        pass.set_bind_group(1, group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The steps that the low level has simple ones for.
struct Main {
    lighting: Step,
    temporal: Step,
    post: Step,
}

impl Main {
    fn new(gpu: &Gpu, layouts: &Layouts, set: &[(&str, f64)]) -> Self {
        use bind::{DEPTH, TEXTURE};
        Self {
            lighting: Step::new(gpu, layouts, "lighting", LIGHTING, "fs", set, &[TEXTURE, TEXTURE, TEXTURE, DEPTH, bind::ARRAY, TEXTURE], &[HDR]),
            temporal: Step::new(gpu, layouts, "temporal", TEMPORAL, "fs", set, &[TEXTURE, TEXTURE, TEXTURE, DEPTH], &[HDR]),
            post: Step::new(gpu, layouts, "post", POST, "fs", set, &[TEXTURE; 3], screen(gpu)),
        }
    }
}

/// What only the levels over the low one need: made when the first of them is asked for, as an integrated card takes two seconds to compile it.
struct Full {
    main: Main,
    lens: Step,
}

/// The format of what is shown, as a pass's only target.
fn screen(gpu: &Gpu) -> &'static [wgpu::TextureFormat] {
    match gpu.screen {
        wgpu::TextureFormat::Rgba8Unorm => &[wgpu::TextureFormat::Rgba8Unorm],
        wgpu::TextureFormat::Rgba16Float => &[wgpu::TextureFormat::Rgba16Float],
        _ => &[wgpu::TextureFormat::Bgra8Unorm],
    }
}

pub struct Picture {
    /// The low level: for graphics in a processor, whose memory is slow. What is averaged over time has the size of the picture as rendered, not of
    /// the canvas, light from around is looked for at a quarter of it, and the `simple` steps take the place of the `full` ones.
    low: bool,
    depths_first: Step,
    depths_next: Step,
    occlusion: Step,
    settle: Step,
    simple: Main,
    full: Option<Full>,
    glare_first: Step,
    glare_down: Step,
    glare_up: Step,
    stretch: Step,
    meter_layout: wgpu::BindGroupLayout,
    meter: wgpu::ComputePipeline,
}

/// The textures of a size of the picture, and the passes' groups of them. Where there are two, the frames take turns: one is the last frame's.
pub struct Targets {
    /// Of the picture as rendered, and of the canvas.
    pub size: (u32, u32),
    pub out: (u32, u32),
    /// Of what is averaged over time.
    pub averaged: (u32, u32),
    pub gbuffer: [wgpu::TextureView; 4],
    pub depth: wgpu::TextureView,
    pub lit: wgpu::TextureView,
    depths: Vec<wgpu::TextureView>,
    raw: [wgpu::TextureView; 2],
    around: [[wgpu::TextureView; 2]; 2],
    history: [wgpu::TextureView; 2],
    seen: wgpu::TextureView,
    down: Vec<wgpu::TextureView>,
    up: Vec<wgpu::TextureView>,
    metered: (u32, u32),
    depths_groups: Vec<wgpu::BindGroup>,
    occlusion_group: wgpu::BindGroup,
    settle_groups: [wgpu::BindGroup; 2],
    lighting_groups: [wgpu::BindGroup; 2],
    temporal_groups: [wgpu::BindGroup; 2],
    lens_groups: Option<[wgpu::BindGroup; 2]>,
    /// By where the picture then is: in one of the two histories, or past the lens.
    glare_first: [wgpu::BindGroup; 3],
    glare_groups: Vec<wgpu::BindGroup>,
    up_groups: Vec<wgpu::BindGroup>,
    post_groups: [wgpu::BindGroup; 3],
    /// At the low level: what the screen shows, at the size as rendered; there it is drawn out over the canvas.
    shown: wgpu::TextureView,
    stretch_group: wgpu::BindGroup,
    meter_group: wgpu::BindGroup,
}

impl Picture {
    pub fn new(gpu: &Gpu, layouts: &Layouts) -> Self {
        use bind::{DEPTH, EXACT, TEXTURE};
        let step = |label, source, fs: &str, bindings: &[wgpu::BindingType], targets| Step::new(gpu, layouts, label, source, fs, &[], bindings, targets);
        let meter_layout = gpu.layout("meter", wgpu::ShaderStages::COMPUTE, &[bind::WRITE, TEXTURE]);
        Self {
            low: true,
            depths_first: step("depths", DEPTHS, "first", &[DEPTH], &[R32Float]),
            depths_next: step("depths", DEPTHS, "next", &[DEPTH, EXACT], &[R32Float]),
            occlusion: step("around", OCCLUSION, "fs", &[EXACT, TEXTURE, TEXTURE], &[HDR, HDR]),
            settle: step("around, settled", SETTLE, "fs", &[TEXTURE; 5], &[HDR, HDR]),
            simple: Main::new(gpu, layouts, &[("SIMPLE", 1.0)]),
            full: None,
            glare_first: step("glare", GLARE, "first", &[TEXTURE], &[HDR]),
            glare_down: step("glare", GLARE, "down", &[TEXTURE], &[HDR]),
            glare_up: step("glare", GLARE, "up", &[TEXTURE, TEXTURE], &[HDR]),
            stretch: step("stretch", POST, "stretch", &[TEXTURE], screen(gpu)),
            meter: gpu.compute("meter", METER, &[&layouts.world, &meter_layout], "count"),
            meter_layout,
        }
    }

    /// At the low level from now on, or at one over it: then the targets are others too.
    pub fn set_low(&mut self, gpu: &Gpu, layouts: &Layouts, low: bool) {
        self.low = low;
        if !low && self.full.is_none() {
            self.full = Some(Full { main: Main::new(gpu, layouts, &[]), lens: Step::new(gpu, layouts, "lens", LENS, "fs", &[], &[bind::TEXTURE, bind::TEXTURE, bind::DEPTH], &[HDR]) });
        }
    }
    fn main(&self) -> &Main {
        self.full.as_ref().filter(|_| !self.low).map_or(&self.simple, |full| &full.main)
    }

    /// `kept`: the targets before, whose last frames go on being used if the canvas has the same size.
    pub fn targets(&self, gpu: &Gpu, eye: &Eye, out: (u32, u32), scale: f32, kept: Option<&Targets>) -> Targets {
        let out = (out.0.max(8), out.1.max(8));
        let size = (((out.0 as f32 * scale) as u32).max(8), ((out.1 as f32 * scale) as u32).max(8));
        let draw = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let target = |label, size, format| view(&gpu.target(label, size, format, draw));
        let halved = |size: (u32, u32), n: u32| ((size.0 >> n).max(1), (size.1 >> n).max(1));
        let gbuffer = GBUFFER.map(|f| target("gbuffer", size, f));
        let depth = target("depth", size, DEPTH);
        let lit = target("lit", size, HDR);
        let averaged = if self.low { size } else { out };
        let half = halved(size, if self.low { 2 } else { 1 });
        let mips = DEPTH_MIPS.min(half.0.min(half.1).ilog2() + 1);
        let depths_texture = gpu.texture("depths", (half.0, half.1, 1), wgpu::TextureDimension::D2, mips, R32Float, draw | wgpu::TextureUsages::TEXTURE_BINDING);
        let depths: Vec<_> = (0..mips).map(|i| depths_texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: i, mip_level_count: Some(1), ..Default::default() })).collect();
        let raw = [target("around", half, HDR), target("around, open", half, HDR)];
        let both_around = [0, 1].map(|_| gpu.texture("around, settled", (half.0, half.1, 2), wgpu::TextureDimension::D2, 1, HDR, draw | wgpu::TextureUsages::TEXTURE_BINDING));
        let around = both_around.each_ref().map(|t| {
            [0, 1].map(|i| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: i, array_layer_count: Some(1), ..Default::default() }))
        });
        let (history, seen) = match kept {
            Some(k) if k.averaged == averaged => (k.history.clone(), k.seen.clone()),
            _ => ([target("history", averaged, HDR), target("history", averaged, HDR)], target("seen", averaged, HDR)),
        };
        let sizes: Vec<_> = (2..GLARE_SIZES as u32 + 2).map(|n| halved(averaged, n)).collect();
        let down: Vec<_> = sizes.iter().map(|&s| target("glare", s, HDR)).collect();
        let up: Vec<_> = sizes[..GLARE_SIZES - 1].iter().map(|&s| target("glare, summed", s, HDR)).collect();

        let shown = target("shown", if self.low { size } else { (1, 1) }, gpu.screen);
        let g = &gbuffer;
        let all_depths = view(&depths_texture);
        let mut depths_groups = vec![self.depths_first.group(gpu, &[T(&depth)])];
        depths_groups.extend(depths[..depths.len() - 1].iter().map(|finer| self.depths_next.group(gpu, &[T(&depth), T(finer)])));
        let glare_groups = (1..GLARE_SIZES).map(|i| self.glare_down.group(gpu, &[T(&down[i - 1])])).collect();
        let pictures = [&history[0], &history[1], &seen];
        let up_groups = (0..GLARE_SIZES - 1).map(|i| self.glare_up.group(gpu, &[T(&down[i]), T(up.get(i + 1).unwrap_or(&down[GLARE_SIZES - 1]))])).collect();
        Targets {
            occlusion_group: self.occlusion.group(gpu, &[T(&all_depths), T(&g[1]), T(&down[0])]),
            settle_groups: [1, 0].map(|last: usize| self.settle.group(gpu, &[T(&raw[0]), T(&raw[1]), T(&around[last][0]), T(&around[last][1]), T(&g[3])])),
            lighting_groups: [0, 1].map(|k: usize| self.simple.lighting.group(gpu, &[T(&g[0]), T(&g[1]), T(&g[2]), T(&depth), T(&view(&both_around[k])), T(&history[1 - k])])),
            temporal_groups: [1, 0].map(|last: usize| self.simple.temporal.group(gpu, &[T(&lit), T(&history[last]), T(&g[3]), T(&depth)])),
            lens_groups: self.full.as_ref().map(|full| [0, 1].map(|k: usize| full.lens.group(gpu, &[T(&history[k]), T(&g[3]), T(&depth)]))),
            glare_first: pictures.map(|p| self.glare_first.group(gpu, &[T(p)])),
            post_groups: pictures.map(|p| self.simple.post.group(gpu, &[T(p), T(&up[0]), T(&g[3])])),
            stretch_group: self.stretch.group(gpu, &[T(&shown)]),
            meter_group: gpu.group("meter", &self.meter_layout, &[eye.meter.as_entire_binding(), T(&down[METERED])]),
            metered: sizes[METERED],
            size, out, averaged, gbuffer, depth, lit, depths, raw, around, history, seen, shown, down, up, depths_groups, glare_groups, up_groups,
        }
    }

    /// What surrounds each point, and the light on all that is opaque. `k`: whose turn it is of the two.
    pub fn light(&self, encoder: &mut wgpu::CommandEncoder, times: &mut Times, world: &wgpu::BindGroup, t: &Targets, k: usize) {
        for (i, (group, target)) in t.depths_groups.iter().zip(&t.depths).enumerate() {
            if i == 0 { &self.depths_first } else { &self.depths_next }.run(encoder, world, group, &[target]);
        }
        self.occlusion.run(encoder, world, &t.occlusion_group, &t.raw.each_ref());
        self.settle.run(encoder, world, &t.settle_groups[k], &t.around[k].each_ref());
        times.mark(encoder, "around");
        self.main().lighting.run(encoder, world, &t.lighting_groups[k], &[&t.lit]);
        times.mark(encoder, "lighting");
    }

    /// From the lit picture to the screen. `lens`: something is out of focus, or moves enough for the shutter to show.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(&self, encoder: &mut wgpu::CommandEncoder, times: &mut Times, world: &wgpu::BindGroup, t: &Targets, k: usize, lens: bool, eye: &mut Eye, screen: &wgpu::TextureView) {
        self.main().temporal.run(encoder, world, &t.temporal_groups[k], &[&t.history[k]]);
        times.mark(encoder, "temporal");
        let lens = self.full.as_ref().zip(t.lens_groups.as_ref()).filter(|_| lens);
        let picture = if lens.is_some() { 2 } else { k };
        if let Some((full, groups)) = lens {
            full.lens.run(encoder, world, &groups[k], &[&t.seen]);
            times.mark(encoder, "lens");
        }
        self.glare_first.run(encoder, world, &t.glare_first[picture], &[&t.down[0]]);
        for (group, target) in t.glare_groups.iter().zip(&t.down[1..]) {
            self.glare_down.run(encoder, world, group, &[target]);
        }
        for (group, target) in t.up_groups.iter().zip(&t.up).rev() {
            self.glare_up.run(encoder, world, group, &[target]);
        }
        times.mark(encoder, "glare");
        encoder.clear_buffer(&eye.meter, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("meter"), timestamp_writes: None });
            pass.set_pipeline(&self.meter);
            pass.set_bind_group(0, world, &[]);
            pass.set_bind_group(1, &t.meter_group, &[]);
            pass.dispatch_workgroups(t.metered.0.div_ceil(8), t.metered.1.div_ceil(8), 1);
        }
        eye.copy(encoder);
        self.main().post.run(encoder, world, &t.post_groups[picture], &[if self.low { &t.shown } else { screen }]);
        if self.low {
            self.stretch.run(encoder, world, &t.stretch_group, &[screen]);
        }
        times.mark(encoder, "post");
    }
}
