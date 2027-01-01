//! Lines in the world that only a simulator can show: the air's motion, forces, the flight's trail (shaders/airlines.wgsl).

use bytemuck::{Pod, Zeroable};

use crate::{
    frame::{Frame, Layer, Layouts},
    gpu::{bind, wgsl, Draw, Gpu, Into, Source},
    scene::Line,
};

pub const SHADERS: &[Source] = &[LINES];
const LINES: Source = wgsl!("common.wgsl", "airlines.wgsl");
const MOST: usize = 8192;

/// As `Line` in the shader: ends relative to the camera [m] with their widths [px], colors with their opacities.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Drawn {
    ends: [[f32; 4]; 2],
    colors: [[f32; 4]; 2],
    /// And its form.
    moved: [f32; 4],
}

pub struct AirLines {
    pipeline: wgpu::RenderPipeline,
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    count: u32,
}

impl AirLines {
    pub fn new(gpu: &Gpu, layouts: &Layouts) -> Self {
        let layout = gpu.layout("air lines", wgpu::ShaderStages::VERTEX, &[bind::READ]);
        let buffer = gpu.empty_buffer("air lines", (MOST * size_of::<Drawn>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let group = gpu.group("air lines", &layout, &[buffer.as_entire_binding()]);
        let pipeline = gpu.draw(Draw { label: "air lines", source: LINES, layouts: &[&layouts.world, &layout], into: Into::MovingGlass, ..Default::default() });
        Self { pipeline, buffer, group, count: 0 }
    }
}

impl Layer for AirLines {
    fn name(&self) -> &'static str {
        "air lines"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        let eye = frame.scene.camera.position;
        let end = |p: glam::DVec3, width: f32| (p - eye).as_vec3().extend(width).to_array();
        let color = |c: [f32; 3], opacity: f32| [c[0], c[1], c[2], opacity];
        let drawn: Vec<Drawn> = frame
            .scene
            .lines
            .iter()
            .take(MOST)
            .map(|l: &Line| Drawn { ends: [end(l.from, l.width[0]), end(l.to, l.width[1])], colors: [color(l.color, l.opacity[0]), color(l.color, l.opacity[1])], moved: l.moved.as_vec3().extend(l.form as u32 as f32).to_array() })
            .collect();
        self.count = drawn.len() as u32;
        if self.count > 0 {
            frame.gpu.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&drawn));
        }
    }
    fn glass(&self, pass: &mut wgpu::RenderPass) {
        if self.count > 0 {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(1, &self.group, &[]);
            pass.draw(0..6, 0..self.count);
        }
    }
}
