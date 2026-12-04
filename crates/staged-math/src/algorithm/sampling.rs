//! Exact nonnegative Integer mass selection with explicit indexed randomness.
#![doc = include_str!("../../docs/EXACT-SAMPLING.md")]
mod cache;
mod distribution;
mod mass;
mod native;
mod observation;
mod order;
#[cfg(feature = "serde")]
mod persistence;
mod primitive;
mod result;
#[cfg(feature = "serde")]
mod selection_io;
mod state;
mod tree;
pub use cache::DistributionSummary;
pub use distribution::{PreparedWeightedDistribution, WeightedDistribution};
pub use native::NativeWeightedIndex;
pub use observation::DistributionObservation;
pub use order::SamplingCoordinates;
pub use result::{PreparedSampledIndex, SampledIndex, SampledIndexState};
pub use state::WeightedDistributionState;
