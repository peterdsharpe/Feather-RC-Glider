//! The ground.

use crate::{
    frame::{Layer, Layouts},
    gpu::{wgsl, Draw, Gpu, Source},
};

pub const SHADERS: &[Source] = &[GROUND];
const GROUND: Source = wgsl!("common.wgsl", "world.wgsl", "terrain.wgsl");

pub struct Terrain {
    ground: wgpu::RenderPipeline,
}

impl Terrain {
    pub fn new(gpu: &Gpu, layouts: &Layouts) -> Self {
        Self { ground: gpu.draw(Draw { label: "ground", source: GROUND, layouts: &[&layouts.world], ..Default::default() }) }
    }
}

impl Layer for Terrain {
    fn name(&self) -> &'static str {
        "terrain"
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.ground);
        pass.draw(0..64 * 64 * 6, 0..1);
    }
}
