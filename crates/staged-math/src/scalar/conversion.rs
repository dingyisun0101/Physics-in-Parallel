//! Explicit conversions preserve source ownership on numerical failure.
mod numeric;
pub use numeric::{ConversionFailure, ExplicitConversion};
