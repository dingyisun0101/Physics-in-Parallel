//! Mathematical kinds independent of storage widths and device placement.
#[cfg(feature = "deferred")]
mod indices;
mod kinds;
#[cfg(feature = "deferred")]
pub(crate) use indices::Positions;
#[cfg(feature = "tensor")]
pub(crate) use indices::ResolvedSelection;
#[cfg(feature = "tensor")]
pub use indices::Selection;
#[cfg(feature = "deferred")]
pub use indices::{Axis, Index, IndexSet};
#[cfg(feature = "deferred")]
pub(crate) use indices::{compatible_axes, validate_axes};
pub use kinds::{
    Boolean, Complex, Domain, EmbedsInto, FieldDomain, Integer, NumericDomain,
    OrderedNumericDomain, Real,
};
