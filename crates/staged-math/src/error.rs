//! Numerical and contract errors without an unconditional execution dependency.
mod diagnostic;
pub use diagnostic::{Error, ErrorKind, Result};
