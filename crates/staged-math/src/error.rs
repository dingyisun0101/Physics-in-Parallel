//! Numerical and contract errors without an unconditional execution dependency.
mod diagnostic;
mod ownership;
pub use diagnostic::{Error, ErrorKind, Result};
pub use ownership::OperationFailure;
