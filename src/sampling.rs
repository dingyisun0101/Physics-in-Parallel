//! Generic sampling data structures independent of geometry and RNG ownership.

mod counts;
mod shuffle;
mod weighted;

pub use counts::{CountPlacementError, counts_from_frequencies, fill_with_counts};
pub(crate) use shuffle::shuffle_slice_indexed;
pub use weighted::{DynamicWeightedIndex, DynamicWeightedIndexError};
