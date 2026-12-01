//! Mathematical binding and lowering into the existing compute lifecycle.
mod bounds;
mod compiled;
mod element;
mod layout;
mod plan;
pub(super) mod runtime;
pub use plan::{BindingReport, ObjectBinding, PreparedTensor};
