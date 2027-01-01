//! Feather's world on the screen, by WebGPU. `Renderer` owns the frame: the light, the shadows, the G-buffer, the picture's making. What
//! stands in the world are `Layer`s, each in a file of its own.

pub mod airlines;
pub mod airplane;
mod airplane_mesh;
pub mod assets;
pub mod clouds;
pub mod eye;
pub mod frame;
pub mod gpu;
pub mod grass;
mod grass_heads;
pub mod picture;
pub mod pilot;
pub mod probe;
pub mod trees;
mod trees_grow;
pub mod props;
pub mod renderer;
pub mod scene;
pub mod sky;
pub mod squeeze;
pub mod stones;
pub mod terrain;
pub mod times;

pub use assets::Assets;
pub use renderer::{Level, Quality, Renderer, Tell};
pub use scene::{Camera, Scene, Thermal};

/// Every shader of the crate, for the test that parses them without a browser.
pub fn shaders() -> Vec<gpu::Source> {
    [
        picture::SHADERS,
        probe::SHADERS,
        assets::MIPS,
        sky::SHADERS,
        terrain::SHADERS,
        props::SHADERS,
        pilot::SHADERS,
        stones::SHADERS,
        squeeze::SHADERS,
        airplane::SHADERS,
        grass::SHADERS,
        trees::SHADERS,
        airlines::SHADERS,
    ]
    .concat()
}
