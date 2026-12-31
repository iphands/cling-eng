//! The command `cling`. Nothing to use yet: `context/plan.md` says how far it is.
#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    eprintln!("cling {}: nothing to run yet", env!("CARGO_PKG_VERSION"));
    ExitCode::from(2)
}
