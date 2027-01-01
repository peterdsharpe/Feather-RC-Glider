//! What the passes of one frame share: the globals, and the bind groups that every shader has as its group 0.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec4};

use crate::{gpu::Gpu, times::Times, Quality, Scene};

/// As `Globals` in shaders/common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Globals {
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
    pub view_proj_plain: Mat4,
    pub prev_view_proj: Mat4,
    pub view: Mat4,
    pub eye: Vec4,
    pub eye_moved: Vec4,
    pub sun: Vec4,
    pub moon: Vec4,
    pub size: Vec4,
    pub out_size: Vec4,
    pub jitter: Vec4,
    pub lens: Vec4,
    pub clock: Vec4,
    pub wind: Vec4,
    pub weather: Vec4,
    pub wind_map: Vec4,
    pub cascades: [Mat4; 4],
    pub cascade_far: Vec4,
    pub cascade_texel: Vec4,
    pub cascade_depth: Vec4,
    pub light: Vec4,
    pub picture: Vec4,
    pub focus: Vec4,
    pub white: Vec4,
}

pub struct Layouts {
    /// Group 0 of passes that make the light's textures: the globals, samplers and noise (shaders/common.wgsl).
    pub plain: wgpu::BindGroupLayout,
    /// Group 0 of passes with lit colors: those, and the light and air (shaders/world.wgsl).
    pub world: wgpu::BindGroupLayout,
    /// Group 0 of the opaque pass and of what decides where things stand: those, and the terrain and the wind (shaders/world.wgsl). Not one with
    /// `world`, as WebGPU promises only 16 textures to a stage.
    pub land: wgpu::BindGroupLayout,
    /// Group 1 of shadow passes: the cascade's matrix (shaders/shadow_view.wgsl), at a dynamic offset.
    pub cascade: wgpu::BindGroupLayout,
}

/// Handed to every layer once a frame, ahead of the draws.
pub struct Frame<'a> {
    pub gpu: &'a Gpu,
    pub scene: &'a Scene<'a>,
    pub globals: &'a Globals,
    /// How much detail the viewer's machine can have; it may change from one frame to the next.
    pub quality: Quality,
    pub plain: &'a wgpu::BindGroup,
    pub world: &'a wgpu::BindGroup,
    pub land: &'a wgpu::BindGroup,
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// For a layer that tells the times of its own passes apart, while anyone asks for them.
    pub times: Option<&'a mut Times>,
}

/// Something that stands in the world. In every pass that it is given, group 0 is set (`Layouts::land` in the opaque one, `world` in that of the glass; in shadow
/// passes `plain`, and group 1 the cascade); a layer's own groups start at 1, in shadow passes at 2.
pub trait Layer {
    fn name(&self) -> &'static str;
    /// Uploads, culling, compute.
    fn prepare(&mut self, _frame: &mut Frame) {}
    fn shadow(&self, _pass: &mut wgpu::RenderPass, _cascade: usize) {}
    fn opaque(&self, _pass: &mut wgpu::RenderPass) {}
    /// Over the lit picture, whose colors are `exposed` (shaders/common.wgsl). A pipeline `Into::MovingGlass` also says how it moved, as the G-buffer does, at `@location(1)`: what is nearly
    /// all that is seen at its place (film before the sky) needs it to stay sharp in motion.
    fn glass(&self, _pass: &mut wgpu::RenderPass) {}
}
