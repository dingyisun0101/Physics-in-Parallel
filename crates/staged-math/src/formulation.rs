//! Mathematical fields compose through the existing coupled-object and transition contracts.
mod field;
#[cfg(feature = "serde")]
mod persistence;
pub use field::{Field, FieldBuilder, FieldState, PreparedField};
