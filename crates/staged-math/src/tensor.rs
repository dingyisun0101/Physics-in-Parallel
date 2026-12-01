//! Mathematical index sets, immutable definitions and explicit access views.
#![doc = include_str!("../docs/TENSOR-PROOFS.md")]
mod definition;
mod prepare;
mod state;
pub use crate::domain::{Axis, Index, IndexSet, Selection};
pub use definition::{Tensor, TensorUpdate, TensorViewMut};
pub use prepare::{BindingReport, ObjectBinding, PreparedTensor};
pub use state::{ReadyTensorView, ReadyTensorViewMut, TensorObservation, TensorState};
