//! A Cartesian product of mathematical index sets with explicit periodic adjacency.
mod definition;
#[cfg(feature = "serde")]
mod serialization;
pub use definition::CartesianLattice;
