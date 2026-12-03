//! Exact nonnegative Integer mass selection with explicit indexed randomness.
#![doc = include_str!("../../docs/EXACT-SAMPLING.md")]
mod native;
mod order;
pub use native::NativeWeightedIndex;
pub use order::SamplingCoordinates;
