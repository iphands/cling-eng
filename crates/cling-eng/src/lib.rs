//! Speech to text on an ordinary processor, in pure Rust, with Cohere's Transcribe 2.0 and Transcribe 2.0 Nano.
//!
//! Nothing to use yet: `context/plan.md` in the repository says how far it is.
#![deny(unsafe_op_in_unsafe_fn)]

#[allow(dead_code)] // until a model is loaded
mod config;
mod error;
mod kernel;
mod maths;
mod memory;
#[cfg(test)]
mod private;
mod product;
mod team;
#[allow(dead_code)]
mod weights;

pub use error::Error;
