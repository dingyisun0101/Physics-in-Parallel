//! Vector roles and operations over the shared tensor implementation.
mod definition;
mod metrics;
use super::{Matrix, Tensor, ranked, ranked_operations};
pub use definition::{PreparedVector, Vector, VectorObservation, VectorState, VectorUpdate};
