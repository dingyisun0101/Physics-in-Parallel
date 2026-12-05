//! Tensor declaration and deferred operation boundaries.
mod consuming;
mod operations;
use super::{Storage, TensorObservation, TensorState};
pub use operations::{Tensor, TensorUpdate, TensorViewMut};
