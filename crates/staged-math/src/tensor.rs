//! Mathematical index sets, immutable definitions and explicit access views.
#![doc = include_str!("../docs/TENSOR-PROOFS.md")]
mod axis;
mod definition;
mod prepare;
mod selection;
mod state;
pub use axis::{Axis, Index, IndexSet};
pub use definition::{Tensor, TensorUpdate, TensorViewMut};
pub use prepare::{BindingReport, ObjectBinding, PreparedTensor};
pub use selection::Selection;
pub use state::{ReadyTensorView, ReadyTensorViewMut, TensorObservation, TensorState};
