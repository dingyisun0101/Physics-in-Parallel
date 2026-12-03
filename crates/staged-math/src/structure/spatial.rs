//! Nonperiodic cell-linked candidate pairs; physical distance laws remain with their owner.
mod definition;
mod kernel;
mod native;
#[cfg(feature = "serde")]
mod persistence;
mod real;
pub use definition::{PreparedSpatialIndex, SpatialIndex, SpatialIndexState};
pub use native::{NativeSpatialIndex, SpatialIndexError};
pub use real::SpatialReal;
