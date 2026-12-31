//! Feather's world on the screen, by WebGPU. `Renderer` owns the frame: the light, the shadows, the G-buffer, the picture's making. What
//! stands in the world are `Layer`s, each in a file of its own.

pub mod airplane;
pub mod assets;
pub mod frame;
pub mod gpu;
pub mod grass;
mod grass_heads;
pub mod trees;
mod trees_grow;
pub mod renderer;
pub mod scene;
pub mod terrain;

pub use assets::Assets;
pub use renderer::Renderer;
pub use scene::{Camera, Scene, Thermal};

/// Every shader of the crate, for the test that parses them without a browser.
pub fn shaders() -> Vec<gpu::Source> {
    [renderer::SHADERS, assets::MIPS, terrain::SHADERS, airplane::SHADERS, grass::SHADERS, trees::SHADERS].concat()
}
