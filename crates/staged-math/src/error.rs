//! Numerical and contract errors without an unconditional execution dependency.
mod diagnostic;
#[cfg(any(test, feature = "deferred"))]
mod ownership;
pub use diagnostic::{Error, ErrorKind, Result};
#[cfg(any(test, feature = "deferred"))]
pub use ownership::OperationFailure;
