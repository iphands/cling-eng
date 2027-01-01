#![forbid(unsafe_code)]

use std::fmt;

/// What can go wrong. After any of these the engine can be used again.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The model's files are missing, damaged, or of some other model.
    Model(String),
    /// A recording that can't be used.
    Audio(String),
    /// There isn't enough memory.
    Memory,
    /// What the system said when a file couldn't be read, threads couldn't be started, or this processor lacks what was asked for.
    Io(std::io::Error),
    /// A mistake in this library.
    Internal(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Model(why) | Error::Audio(why) => f.write_str(why),
            Error::Memory => f.write_str("there is not enough memory"),
            Error::Io(e) => e.fmt(f),
            Error::Internal(why) => write!(f, "a mistake in cling-eng: {why}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}
