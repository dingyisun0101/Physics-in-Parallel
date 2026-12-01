//! Exact token descriptors; parsing does not fill machine numerical state.
mod cartesian;
mod descriptor;
#[doc(hidden)]
pub use descriptor::valid_token;
pub use descriptor::{Literal, Scalar};
