//! Ordered coordinate maps use the qualified matrix/factorization implementations.
//!
//! Spaces use ordered component labels. Axis names identify local tensor arguments;
//! they do not establish physical frame identity, a metric, orientation, or units.
//! Endomorphisms may therefore use the same space for source/target while their
//! coefficient matrix uses distinct row/column argument names.
mod basis;
mod map;
#[cfg(feature = "serde")]
mod persistence;
mod validation;
pub use basis::{Basis, BasisState, PreparedBasis};
pub use map::{LinearMap, LinearMapState, PreparedLinearMap};
