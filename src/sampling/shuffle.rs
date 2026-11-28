//! Indexed in-place permutation used by PiP-owned scientific containers.

use crate::rng::{IndexedRng, ResolvedRng, RngError};

use crate::rng::domains::INDEXED_SHUFFLE as DOMAIN_INDEXED_SHUFFLE;

/// Applies an unbiased Fisher-Yates permutation and returns resolved RNG provenance.
pub(crate) fn shuffle_slice_indexed<T>(
    values: &mut [T],
    rng: ResolvedRng,
) -> Result<ResolvedRng, RngError> {
    shuffle_slice_indexed_at(values, rng, 0, DOMAIN_INDEXED_SHUFFLE)
}

/// Shared Fisher-Yates implementation with explicit stream coordinates.
pub(crate) fn shuffle_slice_indexed_at<T>(
    values: &mut [T],
    rng: ResolvedRng,
    step: u64,
    domain: u64,
) -> Result<ResolvedRng, RngError> {
    let key = IndexedRng::new(rng)?;
    for (draw, upper) in (2..=values.len()).rev().enumerate() {
        let selected = key
            .uniform_index(step, domain, draw as u64, 0, upper)
            .expect("Fisher-Yates upper bound is positive");
        values.swap(upper - 1, selected);
    }
    Ok(key.resolved_rng())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_shuffle_replays_and_preserves_the_multiset() {
        let source: Vec<usize> = (0..128).map(|index| index % 7).collect();
        let mut first = source.clone();
        let mut second = source.clone();
        let rng = ResolvedRng::new(41, crate::rng::RngMethod::IndexedSplitMix64);
        let resolved = shuffle_slice_indexed(&mut first, rng).unwrap();
        assert_eq!(resolved.seed(), 41);
        shuffle_slice_indexed(&mut second, rng).unwrap();
        assert_eq!(first, second);
        assert_ne!(first, source);

        let mut expected = source;
        let mut actual = first;
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }
}
