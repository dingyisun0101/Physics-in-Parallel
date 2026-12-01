//! Mathematical index sets, immutable definitions and explicit access views.
#![doc = include_str!("../docs/TENSOR-PROOFS.md")]
#![doc = include_str!("../docs/CONTAINER-PROOFS.md")]
mod definition;
mod matrix;
mod prepare;
mod ranked;
mod state;
mod vector;
pub use crate::domain::{Axis, Index, IndexSet, Selection};
pub use definition::{Tensor, TensorUpdate, TensorViewMut};
pub use matrix::{Matrix, MatrixObservation, MatrixState, MatrixUpdate, PreparedMatrix};
pub use prepare::{BindingReport, ObjectBinding, PreparedTensor};
pub use state::{ReadyTensorView, ReadyTensorViewMut, TensorObservation, TensorState};
pub use vector::{PreparedVector, Vector, VectorObservation, VectorState, VectorUpdate};
