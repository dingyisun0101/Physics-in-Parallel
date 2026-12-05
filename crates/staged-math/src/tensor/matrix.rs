//! Matrix roles and operations over the shared tensor implementation.
mod definition;
mod metrics;
#[cfg(feature = "algorithms")]
use super::native_transpose;
use super::{Tensor, TensorUpdate, Vector, algebra, ranked, ranked_operations};
pub use definition::{Matrix, MatrixObservation, MatrixState, MatrixUpdate, PreparedMatrix};
