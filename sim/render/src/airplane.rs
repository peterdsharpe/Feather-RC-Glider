//! The airplane as its CAD has it, where the flight puts it.

use glam::{DMat4, DVec3, Mat4};

use crate::{
    frame::{Frame, Layer, Layouts},
    gpu::{bind, wgsl, Draw, Gpu, Into, Source},
};

pub const SHADERS: &[Source] = &[OPAQUE, SHADOW];
const OPAQUE: Source = wgsl!("common.wgsl", "airplane.wgsl", "airplane_opaque.wgsl");
const SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "airplane.wgsl", "airplane_shadow.wgsl");

pub struct Airplane {
    opaque: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    part: wgpu::Buffer,
    group: wgpu::BindGroup,
    before: Option<DMat4>,
}

/// From geometry axes (x aft, y right, z up, from the root's leading edge) to world axes.
pub fn to_world(pose: &flight::Pose) -> DMat4 {
    let flip = DMat4::from_scale(DVec3::new(-1.0, 1.0, -1.0));
    DMat4::from_rotation_translation(pose.attitude, pose.position) * flip * DMat4::from_translation(-pose.cg)
}

impl Airplane {
    pub fn new(gpu: &Gpu, layouts: &Layouts) -> Self {
        let layout = gpu.layout("airplane", wgpu::ShaderStages::VERTEX, &[bind::UNIFORM]);
        let part = gpu.empty_buffer("airplane", 128, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let group = gpu.group("airplane", &layout, &[part.as_entire_binding()]);
        Self {
            opaque: gpu.draw(Draw { label: "airplane", source: OPAQUE, layouts: &[&layouts.world, &layout], ..Default::default() }),
            shadow: gpu.draw(Draw { label: "airplane's shadow", source: SHADOW, layouts: &[&layouts.plain, &layouts.cascade, &layout], fs: None, into: Into::Shadow, ..Default::default() }),
            part,
            group,
            before: None,
        }
    }
}

impl Layer for Airplane {
    fn name(&self) -> &'static str {
        "airplane"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        let now = to_world(&frame.scene.airplane);
        let before = self.before.replace(now).unwrap_or(now);
        let rel = |m: DMat4| (DMat4::from_translation(-frame.scene.camera.position) * m).as_mat4();
        let parts: [Mat4; 2] = [rel(now), rel(before)];
        frame.gpu.queue.write_buffer(&self.part, 0, bytemuck::cast_slice(&parts));
    }
    fn shadow(&self, pass: &mut wgpu::RenderPass, _cascade: usize) {
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(2, &self.group, &[]);
        pass.draw(0..72, 0..1);
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.opaque);
        pass.set_bind_group(1, &self.group, &[]);
        pass.draw(0..72, 0..1);
    }
}
