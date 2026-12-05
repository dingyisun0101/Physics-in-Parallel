//! Ordered reductions may omit implicit positive zeros, never stored entries or reflections.
use super::{element::Element, general::failure, runtime::ReadValues};
use crate::domain::Axis;

/// A complete sum retains logical order and replays failures at original coordinates.
/// Starting at positive zero makes omitted implicit zeros neutral even for signed zeros.
pub(super) fn summation<R: Element>(
    source: &ReadValues<'_, R>,
    axes: &[Axis],
) -> staged_compute::Result<R> {
    let zero = R::parse_literal("0").map_err(failure)?;
    if R::SUM_CHECK_AT_END {
        let sum = native_summation(source, zero);
        if sum.validate().is_ok() {
            return Ok(sum);
        }
    }
    checked_summation(source, axes, zero)
}

/// Keeping the successful slice fold separate prevents diagnostic closure captures
/// from spilling its accumulator each unrolled group. No reassociation is allowed.
#[inline(never)]
fn native_slice_summation<R: Element>(entries: &[R], zero: R) -> R {
    entries
        .iter()
        .fold(zero, |sum, &entry| sum.native_addition(entry))
}

/// Contiguous dense values use the same native loop; aliases retain their logical cursor.
fn native_summation<R: Element>(source: &ReadValues<'_, R>, zero: R) -> R {
    #[cfg(feature = "cpu")]
    if let Some((_, entries)) = source.canonical_full() {
        return native_slice_summation(entries, zero);
    }
    #[cfg(feature = "sparse")]
    if let Some(entries) = source.sparse_full() {
        return entries
            .iter()
            .fold(zero, |sum, (_, value)| sum.native_addition(*value));
    }
    if let Some(entries) = source.contiguous() {
        native_slice_summation(entries, zero)
    } else {
        source
            .iter()
            .fold(zero, |sum, entry| sum.native_addition(entry))
    }
}

/// Integer execution and immutable field replay report the first invalid original entry.
fn checked_summation<R: Element>(
    source: &ReadValues<'_, R>,
    axes: &[Axis],
    zero: R,
) -> staged_compute::Result<R> {
    let mut sum = zero;
    let mut accumulate = |ordinal, entry| -> staged_compute::Result<()> {
        sum = sum.checked_addition(entry).map_err(|error| {
            failure(super::diagnostic::at_local_entry::<R>(
                error,
                "summation partial sum",
                ordinal,
                axes,
            ))
        })?;
        Ok(())
    };
    #[cfg(feature = "cpu")]
    if let Some((support, entries)) = source.canonical_full() {
        for (ordinal, &entry) in support.positions().zip(entries) {
            accumulate(ordinal, entry)?;
        }
        return Ok(sum);
    }
    #[cfg(feature = "sparse")]
    if let Some(entries) = source.sparse_full() {
        for &(ordinal, value) in entries {
            accumulate(ordinal, value)?;
        }
        return Ok(sum);
    }
    for (ordinal, entry) in source.iter().enumerate() {
        accumulate(ordinal, entry)?;
    }
    Ok(sum)
}

/// The smaller complete nonreflected support bounds all possible nonzero products.
/// Mixed supports read the other operand at the same logical position; aliases and
/// reflected-only pairs retain the ordinary logical traversal in their caller.
#[cfg(feature = "cpu")]
pub(super) fn canonical_pairing<R: Element>(
    left: &ReadValues<'_, R>,
    right: &ReadValues<'_, R>,
    mut accumulate: impl FnMut(usize, R, R) -> staged_compute::Result<()>,
) -> Option<staged_compute::Result<()>> {
    let left_entries = left.canonical_full();
    let right_entries = right.canonical_full();
    if let (Some((left_support, left)), Some((right_support, right))) =
        (left_entries, right_entries)
        && left_support == right_support
    {
        return Some((|| {
            for ((ordinal, &left), &right) in left_support.positions().zip(left).zip(right) {
                accumulate(ordinal, left, right)?;
            }
            Ok(())
        })());
    }
    if let Some((support, entries)) = left_entries
        && right_entries.is_none_or(|(_, right)| entries.len() <= right.len())
    {
        return Some((|| {
            for (ordinal, &left) in support.positions().zip(entries) {
                accumulate(ordinal, left, right.get(ordinal))?;
            }
            Ok(())
        })());
    }
    right_entries.map(|(support, entries)| {
        for (ordinal, &right) in support.positions().zip(entries) {
            accumulate(ordinal, left.get(ordinal), right)?;
        }
        Ok(())
    })
}
