//! Logical argument labels shared by mathematical object signatures.
mod argument;
mod axis;
mod progression;
#[cfg(feature = "tensor")]
mod selection;
pub(crate) use progression::Positions;
#[cfg(feature = "serde")]
mod serialization;
pub use argument::AxisSelector;
pub use axis::{Axis, Index, IndexSet};
pub(crate) use axis::{compatible_axes, validate_axes};
#[cfg(feature = "tensor")]
pub(crate) use selection::ResolvedSelection;
#[cfg(feature = "tensor")]
pub use selection::Selection;
