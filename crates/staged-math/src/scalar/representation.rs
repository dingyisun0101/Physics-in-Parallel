//! Static scalar capabilities; all dispatch is resolved by representation type.
pub(super) mod primitives;
pub use primitives::{IntegerArithmetic, Representation, ScalarArithmetic, ScalarDivision};
