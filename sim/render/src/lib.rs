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
pub mod trees;
mod trees_grow;
pub mod props;
pub mod renderer;
pub mod scene;
pub mod sky;
pub mod squeeze;
pub mod terrain;
pub mod times;

pub static KNOBS: [std::sync::atomic::AtomicU32; 16] = [const { std::sync::atomic::AtomicU32::new(0) }; 16]; // KNOB
pub fn grow() -> usize { trees_grow::trees().len() } // KNOB
pub fn draw_sprays() -> usize { trees_grow::sprays().len() } // KNOB
pub fn knob(i: usize) -> f32 { f32::from_bits(KNOBS[i].load(std::sync::atomic::Ordering::Relaxed)) } // KNOB

pub use assets::Assets;
pub use renderer::{Level, Quality, Renderer};
pub use scene::{Camera, Scene, Thermal};

/// Every shader of the crate, for the test that parses them without a browser.
pub fn shaders() -> Vec<gpu::Source> {
    [
        picture::SHADERS,
        assets::MIPS,
        sky::SHADERS,
        terrain::SHADERS,
        props::SHADERS,
        squeeze::SHADERS,
        airplane::SHADERS,
        grass::SHADERS,
        trees::SHADERS,
        airlines::SHADERS,
    ]
    .concat()
}
