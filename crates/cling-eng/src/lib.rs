//! Speech to text on an ordinary processor, in pure Rust, with Cohere's open models Transcribe 2.0 and Transcribe 2.0 Nano.
//!
//! Recordings go in; out come the text, how certain the model was, and when each word was said.
//!
//! ```no_run
//! use cling_eng::{wav, Engine, Options};
//!
//! # fn main() -> Result<(), cling_eng::Error> {
//! // a folder with the model as it was published
//! let mut engine = Engine::open("cohere-transcribe-2.0-nano", Options::default())?;
//! // one channel, 16,000 samples a second, from -1 to 1
//! let sound = wav::read(&std::fs::read("recording.wav").map_err(cling_eng::Error::Io)?)?;
//! for heard in engine.hear(&[&sound])? {
//!     println!("{} ({:.0}% certain)", heard.text, heard.certainty * 100.0);
//!     for word in &heard.words {
//!         println!("{:6.2} s  {}", word.start as f64 / 100.0, word.text);
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! - **Hand over many recordings at once** if you have them. They are worked on side by side, which is much faster than one by one.
//! - English, word for word. The models know more, which isn't built yet.
//! - Results don't depend on the number of threads, on the kernel, or on what other recordings are in the same call, but for the last digits
//!   of [`Heard::certainty`].
//! - The feature `asm`, on by default, adds a kernel in assembly for x86-64 processors with AVX. Without it all is plain Rust, with the same
//!   results.
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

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
