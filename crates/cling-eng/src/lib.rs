//! Speech to text on an ordinary processor, in pure Rust, with Cohere's Transcribe 2.0 and Transcribe 2.0 Nano.
//!
//! Nothing to use yet: `context/plan.md` in the repository says how far it is.
#![deny(unsafe_op_in_unsafe_fn)]

mod batch;
mod boundary;
mod config;
mod decoder;
mod encoder;
mod engine;
mod error;
mod frontend;
mod kernel;
#[cfg(test)]
mod made_up;
mod maths;
mod memory;
mod model;
#[cfg(test)]
mod private;
mod product;
mod team;
mod text;
mod times;
pub mod wav;
mod weights;

pub use engine::{Engine, Heard, Info, Options, Spent, Word};
pub use error::Error;
pub use kernel::KernelChoice;
pub use team::cores;

/// The name of the kernel that a choice comes to on this processor and in this build: `asm`, `plain-avx` or `plain`.
pub fn kernel_name(choice: KernelChoice) -> Result<&'static str, Error> {
    engine::kernel(choice).map(|k| k.name())
}
