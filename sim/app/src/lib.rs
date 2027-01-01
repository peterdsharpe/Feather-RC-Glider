//! The simulator for the page. What needs no browser is apart from what does, for `cargo test`.

pub mod assist;
pub mod cameras;
pub mod forces;
pub mod pace;
pub mod shown;
#[cfg(target_arch = "wasm32")]
mod simulator;
