//! Advanced interoperability with already represented native scalar values.
//!
//! Ordinary mathematical objects start with `Scalar::declare()` and optionally
//! constrain representation afterward. This independent native API executes
//! immediately for an existing numerical ABI or custom kernel. Its value has no
//! graph, runtime mode flag or dependency on compute/tensors.
mod value;
pub use value::ScalarValue;
