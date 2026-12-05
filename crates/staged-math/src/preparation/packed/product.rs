//! Structural support bounds contractions without expanding implicit matrix zeros.
use crate::{
    domain::Axis,
    object::{PackedLayout, Storage},
    preparation::{
        element::Element,
        general::failure,
        runtime::{ReadValues, ResidentStorage},
    },
};
use staged_compute::KernelContext;
use std::ops::Range;

/// Independent field products cannot hide overflow through subsequent cancellation.
/// A non-short-circuit predicate permits vectorized validation before publication.
fn validate_single_products<R: Element>(
    values: &[R],
    axes: &[Axis],
    position: impl Fn(usize) -> usize,
) -> staged_compute::Result<()> {
    if values
        .iter()
        .copied()
        .fold(true, |valid, value| valid & value.storage_is_finite())
    {
        return Ok(());
    }
    let first = values
        .iter()
        .copied()
        .position(|value| !value.storage_is_finite())
        .expect("failed native finiteness reduction");
    Err(failure(
        crate::preparation::diagnostic::at_local_entry::<R>(
            crate::Error::new(
                crate::ErrorKind::Overflow,
                "single product overflowed the selected representation",
            ),
            "structured contraction",
            position(first),
            axes,
        ),
    ))
}

/// Exact-size native slices let Vec initialize its reserved output directly.
/// Fields fuse their finiteness reduction with the fill; integers keep checked
/// arithmetic and never reach the field-only protocol's infallible branch.
fn append_single_products<R: Element>(
    values: &mut Vec<R>,
    left: &[R],
    right: &[R],
    zero: R,
    axes: &[Axis],
    position: impl Fn(usize) -> usize,
) -> staged_compute::Result<()> {
    if left.len() != right.len() {
        return Err(failure(crate::Error::new(
            crate::ErrorKind::Indices,
            "canonical product input cardinalities differ",
        )));
    }
    if let Some(valid) = R::real_product_batch(left, right, None, values) {
        if !valid {
            validate_single_products(values, axes, position)?;
        }
        return Ok(());
    }
    if R::SINGLE_PRODUCT_CHECK_AT_END {
        let mut finite = true;
        values.extend(
            left.iter()
                .copied()
                .zip(right.iter().copied())
                .map(|(left, right)| {
                    let term = left
                        .product_for_final_validation(right)
                        .expect("sealed infallible single-field-product protocol");
                    let value = zero.native_addition(term);
                    finite &= value.storage_is_finite();
                    value
                }),
        );
        if !finite {
            validate_single_products(values, axes, position)?;
        }
    } else {
        for (entry, (left, right)) in left.iter().copied().zip(right.iter().copied()).enumerate() {
            let term = left.product_for_final_validation(right).map_err(|error| {
                failure(crate::preparation::diagnostic::at_local_entry::<R>(
                    error,
                    "canonical product",
                    position(entry),
                    axes,
                ))
            })?;
            values.push(zero.native_addition(term));
        }
    }
    Ok(())
}

/// Intersects the two mathematical support constraints in contracted-index order.
fn interval(storage: Option<Storage>, position: usize, inner: usize, column: bool) -> Range<usize> {
    match (storage, column) {
        (Some(Storage::Diagonal), _) => position..position + 1,
        (Some(Storage::UpperTriangular), false) | (Some(Storage::LowerTriangular), true) => {
            position.min(inner)..inner
        }
        (Some(Storage::StrictUpperTriangular), false)
        | (Some(Storage::StrictLowerTriangular), true) => (position + 1).min(inner)..inner,
        (Some(Storage::LowerTriangular), false) | (Some(Storage::UpperTriangular), true) => {
            0..(position + 1).min(inner)
        }
        (Some(Storage::StrictLowerTriangular), false)
        | (Some(Storage::StrictUpperTriangular), true) => 0..position.min(inner),
        _ => 0..inner,
    }
}
/// A closed support proof permits skipping implicit result zeros, not merely input zeros.
fn preserves(output: Storage, left: Storage, right: Storage) -> bool {
    let upper = |storage| {
        matches!(
            storage,
            Storage::Diagonal | Storage::UpperTriangular | Storage::StrictUpperTriangular
        )
    };
    let lower = |storage| {
        matches!(
            storage,
            Storage::Diagonal | Storage::LowerTriangular | Storage::StrictLowerTriangular
        )
    };
    match output {
        Storage::Diagonal => left == Storage::Diagonal && right == Storage::Diagonal,
        Storage::UpperTriangular => upper(left) && upper(right),
        Storage::StrictUpperTriangular => {
            upper(left)
                && upper(right)
                && (left == Storage::StrictUpperTriangular
                    || right == Storage::StrictUpperTriangular)
        }
        Storage::LowerTriangular => lower(left) && lower(right),
        Storage::StrictLowerTriangular => {
            lower(left)
                && lower(right)
                && (left == Storage::StrictLowerTriangular
                    || right == Storage::StrictLowerTriangular)
        }
        _ => false,
    }
}
/// Only full identity-order compact operands supply proofs; all other mappings use the general kernel.
#[allow(clippy::too_many_arguments)]
pub(in crate::preparation) fn try_product<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    storage: Storage,
    left: &[usize],
    right: &[usize],
    contracted: &[usize],
    a: &ReadValues<'_, R>,
    b: &ReadValues<'_, R>,
) -> Option<staged_compute::Result<ResidentStorage>> {
    let matrix = left == [0, 2] && right == [2, 1] && axes.len() == 2;
    let vector = left == [0, 1] && right == [1] && axes.len() == 1;
    if (!matrix && !vector) || contracted.len() != 1 {
        return None;
    }
    let a_support = a.canonical_full().map(|(support, _)| support.storage());
    let b_support = b.canonical_full().map(|(support, _)| support.storage());
    if a_support.is_none() && b_support.is_none() {
        return None;
    }
    let inner = contracted[0];
    let columns = if matrix { axes[1].len() } else { 1 };
    let length = match crate::domain::validate_axes(axes) {
        Ok(length) => length,
        Err(error) => return Some(Err(failure(error))),
    };
    let diagonal_left = a
        .canonical_full()
        .filter(|(support, _)| support.storage() == Storage::Diagonal)
        .map(|(_, values)| values);
    let diagonal_right = b
        .canonical_full()
        .filter(|(support, _)| support.storage() == Storage::Diagonal)
        .map(|(_, values)| values);
    if matrix
        && storage == Storage::Diagonal
        && let (Some(left), Some(right)) = (diagonal_left, diagonal_right)
    {
        return Some((|| {
            let zero = R::parse_literal("0").map_err(failure)?;
            super::produce(context, storage, axes, |output| {
                append_single_products(
                    &mut output.data.values,
                    left,
                    right,
                    zero,
                    axes,
                    |entry| entry * (axes[1].len() + 1),
                )?;
                output.next = length;
                Ok(())
            })
        })());
    }
    if vector
        && storage == Storage::Dense
        && let Some(diagonal) = diagonal_left
    {
        return Some((|| {
            let zero = R::parse_literal("0").map_err(failure)?;
            ResidentStorage::native::<R>(context, axes, |values| {
                if let Some(right) = b.contiguous() {
                    return append_single_products(values, diagonal, right, zero, axes, |entry| {
                        entry
                    });
                }
                let mut append = |entry, left: R, right: R| {
                    let term = left.product_for_final_validation(right).map_err(|error| {
                        failure(crate::preparation::diagnostic::at_local_entry::<R>(
                            error,
                            "diagonal matrix-vector product",
                            entry,
                            axes,
                        ))
                    })?;
                    values.push(zero.native_addition(term));
                    Ok::<(), staged_compute::Error>(())
                };
                for (entry, left) in diagonal.iter().copied().enumerate() {
                    append(entry, left, b.get(entry))?;
                }
                validate_single_products(values, axes, |entry| entry)
            })
        })());
    }
    let proof = if matrix && let (Some(left), Some(right)) = (a_support, b_support) {
        preserves(storage, left, right)
    } else {
        false
    };
    let support = if proof {
        match PackedLayout::new(storage, axes) {
            Ok(support) => Some(support),
            Err(error) => return Some(Err(failure(error))),
        }
    } else {
        None
    };
    Some((|| {
        let zero = R::parse_literal("0").map_err(failure)?;
        let evaluate = |position: usize| -> staged_compute::Result<R> {
            let row = position / columns;
            let column = position % columns;
            let left = interval(a_support, row, inner, false);
            let right = if matrix {
                interval(b_support, column, inner, true)
            } else {
                0..inner
            };
            let mut sum = zero;
            for component in left.start.max(right.start)..left.end.min(right.end) {
                let term = a
                    .get(row * inner + component)
                    .multiplication(b.get(component * columns + column))
                    .map_err(|error| {
                        failure(crate::preparation::diagnostic::at_local_entry::<R>(
                            error,
                            "structured contraction",
                            position,
                            axes,
                        ))
                    })?;
                sum = sum.checked_addition(term).map_err(|error| {
                    failure(crate::preparation::diagnostic::at_local_entry::<R>(
                        error,
                        "structured contraction",
                        position,
                        axes,
                    ))
                })?;
            }
            Ok(sum)
        };
        produce_native!(R, context, storage, axes, |values| {
            if let Some(support) = support {
                values.resize_checked(length, zero)?;
                for position in support.positions() {
                    values.set_checked(position, evaluate(position)?)?;
                }
            } else {
                for position in 0..length {
                    values.push_checked(evaluate(position)?)?;
                }
            }
            Ok(())
        })
    })())
}
