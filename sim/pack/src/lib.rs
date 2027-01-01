//! The simulator's files, smaller than zipped: what each holds is known (`layouts.rs`), so that each number is foretold from those near it in the land
//! or on the mesh, and only what is then missing is written (`coder.rs`). What comes back is the same to the last bit, but for the land's heights,
//! which are as they were to within a tolerance, and a mesh's vertices, which are in another order. The reader and the writer are the same lines: see `coder::Coder`.
//!
//! ```bash
//! cargo run --release -p pack -- world/out/*.bin assets # From sim/: to assets/*.pack; of a .pack, the .bin again
//! ```

mod coder;
mod corners;
mod cover;
mod file;
mod heights;
mod layouts;
mod planes;
mod rows;
mod text;
mod trees;
#[cfg(target_arch = "wasm32")]
mod worker;

pub use file::unpack;
pub use layouts::pack;
