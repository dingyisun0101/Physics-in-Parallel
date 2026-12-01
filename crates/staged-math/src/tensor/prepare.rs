//! Mathematical binding and lowering into the existing compute lifecycle.
mod plan;
pub(super) mod runtime;
pub use plan::{BindingReport, ObjectBinding, PreparedTensor};
