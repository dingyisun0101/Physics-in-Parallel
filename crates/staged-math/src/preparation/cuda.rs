//! CUDA implementations and placement, never part of the public math grammar.
mod kernels;
mod real;
#[cfg(all(test, feature = "tensor"))]
mod tests;
pub(super) use real::{component, input};
