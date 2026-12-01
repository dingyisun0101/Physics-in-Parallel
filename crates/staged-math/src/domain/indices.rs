//! Logical argument labels shared by mathematical object signatures.
mod axis;
#[cfg(feature = "tensor")]
mod selection;
#[cfg(feature = "serde")]
mod serialization;
pub use axis::{Axis, Index, IndexSet};
pub(crate) use axis::{compatible_axes, validate_axes};
#[cfg(feature = "tensor")]
pub(crate) use selection::ResolvedSelection;
#[cfg(feature = "tensor")]
pub use selection::Selection;
