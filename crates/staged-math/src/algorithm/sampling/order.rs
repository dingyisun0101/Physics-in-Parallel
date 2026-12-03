//! Exact integer range reduction keeps the established 64-bit indexed mapping and extends mass to u128.
use crate::{Error, ErrorKind, Result, algorithm::random::IndexedRng};
use num_traits::PrimInt;

/// Explicit sequence coordinates for one indexed sampling request, independent of numeric dtype.
/// Equal RNG identities and coordinates replay the same draw; no stream state advances implicitly.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct SamplingCoordinates {
    /// Evolution iteration, supplied explicitly by the application.
    pub iteration: u64,
    /// Purpose identity, optionally obtained from `random::domain` and a descriptive name.
    pub stream: u64,
    /// Request's item identity within that purpose and iteration.
    pub item: u64,
    /// Request's component identity; scalar uses commonly choose zero explicitly.
    pub component: u64,
}

/// Draws directly in the fixed Integer mass type; no weight or probability passes through a float.
pub(super) fn random_order<C: PrimInt>(
    random: &IndexedRng,
    coordinates: SamplingCoordinates,
    total: C,
) -> Result<C> {
    if total <= C::zero() {
        return Err(Error::new(
            ErrorKind::Domain,
            "weighted sampling requires a strictly positive total Integer mass",
        ));
    }
    let upper = total.to_u128().ok_or_else(|| {
        Error::new(
            ErrorKind::Overflow,
            "weighted sampling mass exceeds the supported u128 integer range",
        )
    })?;
    let order = random.integer_below(
        coordinates.iteration,
        coordinates.stream,
        coordinates.item,
        coordinates.component,
        upper,
    )?;
    C::from(order).ok_or_else(|| {
        Error::new(
            ErrorKind::Overflow,
            "sampled order exceeds its fixed Integer mass representation",
        )
    })
}
