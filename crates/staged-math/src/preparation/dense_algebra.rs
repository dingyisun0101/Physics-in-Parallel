//! Full contiguous owners avoid mathematical index decoding inside native loops.
use super::{element::Element, general::failure, runtime::ResidentStorage};
use crate::{domain::Axis, object::Storage};
use staged_compute::KernelContext;

/// A tensor product has no contracted or matched arguments; native order is the
/// Cartesian concatenation of the two source orders. Each product starts at +0.
pub(super) fn tensor_product<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    left: &[R],
    right: &[R],
) -> staged_compute::Result<ResidentStorage> {
    let zero = R::parse_literal("0").map_err(failure)?;
    ResidentStorage::native::<R>(context, axes, |values| {
        for (row, &a) in left.iter().enumerate() {
            if R::VALIDATE_REAL_BATCH {
                if let Some(valid) = R::real_product_batch(right, &[], Some(a), values) {
                    if valid {
                        continue;
                    }
                } else {
                    let mut valid = true;
                    values.extend(right.iter().map(|&b| {
                        let value = zero.native_addition(a.real_binary_candidate::<{
                            crate::object::BinaryArithmetic::Multiplication as u8
                        }>(b));
                        valid &= value.storage_is_finite();
                        value
                    }));
                    if valid {
                        continue;
                    }
                }
                // The complete candidate remains private; replay only a failed
                // row to retain the original first mathematical diagnostic.
                for (column, &b) in right.iter().enumerate() {
                    a.multiplication(b)
                        .and_then(|v| zero.checked_addition(v))
                        .map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "tensor product",
                                row * right.len() + column,
                                axes,
                            ))
                        })?;
                }
                unreachable!("nonfinite product must fail checked replay");
            }
            for (column, &b) in right.iter().enumerate() {
                values.push(
                    a.multiplication(b)
                        .and_then(|v| zero.checked_addition(v))
                        .map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "tensor product",
                                row * right.len() + column,
                                axes,
                            ))
                        })?,
                );
            }
        }
        Ok(())
    })
}
/// A consecutive source block is copied across prefix arguments, with each
/// stored value repeated over suffix arguments. Names remain frontend metadata.
pub(super) fn broadcast<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    source: &[R],
    prefix: usize,
    suffix: usize,
) -> staged_compute::Result<ResidentStorage> {
    ResidentStorage::native::<R>(context, axes, |values| {
        for _ in 0..prefix {
            if suffix == 1 {
                values.extend_from_slice(source);
            } else {
                for &value in source {
                    values.resize(values.len() + suffix, value);
                }
            }
        }
        Ok(())
    })
}
/// Consecutive contracted arguments form prefix/term/suffix blocks. Native
/// fields update independent suffix components in each term's original order.
#[allow(
    clippy::too_many_arguments,
    reason = "one prepared contraction signature"
)]
pub(super) fn reduction<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    input_axes: &[Axis],
    source: &[R],
    outputs: usize,
    terms: usize,
    suffix: usize,
) -> staged_compute::Result<ResidentStorage> {
    macro_rules! run {
        ($k:expr,$c:expr) => {
            reduction_rows::<R, $k, $c>(context, axes, input_axes, source, outputs, terms, suffix)
        };
    }
    match (suffix, terms) {
        (1, 2) => run!(2, 1),
        (1, 3) => run!(3, 1),
        (1, 4) => run!(4, 1),
        (1, 8) => run!(8, 1),
        (2, _) => run!(0, 2),
        (3, _) => run!(0, 3),
        (4, _) => run!(0, 4),
        (8, _) => run!(0, 8),
        _ => run!(0, 0),
    }
}
/// Zero const cardinality retains arbitrary runtime sizes, including empty sets.
#[allow(
    clippy::too_many_arguments,
    reason = "one prepared contraction signature"
)]
fn reduction_rows<R: Element, const TERMS: usize, const SUFFIX: usize>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    input_axes: &[Axis],
    source: &[R],
    outputs: usize,
    terms: usize,
    suffix: usize,
) -> staged_compute::Result<ResidentStorage> {
    let terms = if TERMS == 0 { terms } else { TERMS };
    let suffix = if SUFFIX == 0 { suffix } else { SUFFIX };
    let zero = R::parse_literal("0").map_err(failure)?;
    ResidentStorage::native::<R>(context, axes, |values| {
        if terms == 0 {
            values.resize(outputs, zero);
            return Ok(());
        }
        if R::SUM_CHECK_AT_END {
            if suffix == 1 {
                values.extend(source.chunks_exact(terms).map(|row| {
                    row.iter()
                        .fold(zero, |sum, &value| sum.native_addition(value))
                }));
            } else {
                values.resize(outputs, zero);
                for (input, output) in source
                    .chunks_exact(terms * suffix)
                    .zip(values.chunks_exact_mut(suffix))
                {
                    for row in input.chunks_exact(suffix) {
                        for (sum, &value) in output.iter_mut().zip(row) {
                            *sum = sum.native_addition(value);
                        }
                    }
                }
            }
            if values
                .iter()
                .fold(true, |valid, value| valid & value.storage_is_finite())
            {
                return Ok(());
            }
            values.clear();
        }
        // Replay in mathematical output order, so parallel suffix accumulation
        // cannot change the first reported failing input coordinate.
        for output in 0..outputs {
            let mut sum = zero;
            for term in 0..terms {
                let ordinal = (output / suffix * terms + term) * suffix + output % suffix;
                sum = sum.checked_addition(source[ordinal]).map_err(|error| {
                    failure(super::diagnostic::at_local_entry::<R>(
                        error,
                        "summation partial sum",
                        ordinal,
                        input_axes,
                    ))
                })?;
            }
            values.push(sum);
        }
        Ok(())
    })
}
/// Only explicit Dense destinations select these kernels; Sparse and compact
/// destinations retain canonical streaming and support validation.
pub(super) fn dense(storage: Storage) -> bool {
    storage == Storage::Dense
}
