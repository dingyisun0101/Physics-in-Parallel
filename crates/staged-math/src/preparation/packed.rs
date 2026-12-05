//! Canonical owners, transactional outputs and typed structured kernels.
mod data;
mod output;
pub(super) use data::PackedData;
pub(super) use output::produce;
#[cfg(feature = "cpu")]
pub(super) use output::produce_zeroed;
#[cfg(feature = "cpu")]
pub(super) use output::{check_background, reflection_failure};
#[cfg(feature = "cpu")]
pub(super) use output::{map_canonical, map_structural_zeros};
pub(super) mod canonical;
#[cfg(feature = "cpu")]
pub(super) mod product;
#[cfg(feature = "cpu")]
mod resident;
#[cfg(feature = "cpu")]
pub(super) use resident::PackedValue;
