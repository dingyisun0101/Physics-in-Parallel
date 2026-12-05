//! Matrix-shaped contractions avoid general tensor coordinate decoding.
//! Sparse products use one admitted row accumulator, never a dense matrix copy.
use super::{
    element::Element,
    general::failure,
    runtime::{ReadValues, ResidentStorage},
};
use crate::{domain::Axis, object::Storage};
use staged_compute::KernelContext;

/// Retains increasing contracted-index arithmetic order. Fields validate each
/// completed dot product: overflow in any finite product or prefix cannot be
/// hidden by subsequent finite additions. Integers keep checked prefixes.
#[inline]
pub(super) fn accumulate<R: Element>(sum: R, a: R, b: R) -> crate::Result<R> {
    if R::SUM_CHECK_AT_END {
        Ok(sum.native_addition(a.product_for_final_validation(b)?))
    } else {
        sum.checked_addition(a.multiplication(b)?)
    }
}
pub(super) fn checked_result<R: Element>(
    value: R,
    entry: usize,
    axes: &[Axis],
) -> staged_compute::Result<R> {
    if !value.storage_is_finite() {
        return Err(failure(super::diagnostic::at_local_entry::<R>(
            crate::Error::new(
                crate::ErrorKind::Overflow,
                "matrix contraction overflowed the selected representation",
            ),
            "matrix contraction",
            entry,
            axes,
        )));
    }
    Ok(value)
}

/// Recognizes only an ordinary matrix action or full-owner sparse matrix product;
/// every alias or unsupported shape retains the general contraction path.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_product<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    storage: Storage,
    left: &[usize],
    right: &[usize],
    contracted: &[usize],
    a: &ReadValues<'_, R>,
    b: &ReadValues<'_, R>,
) -> Option<staged_compute::Result<ResidentStorage>> {
    if contracted.len() != 1 {
        return None;
    }
    let inner = contracted[0];
    let zero = R::storage_default();
    if left == [0, 1] && right == [1] && axes.len() == 1 {
        if let (Some(a), Some(b)) = (a.contiguous(), b.contiguous()) {
            return Some((|| {
                produce_native!(R, context, storage, axes, |values| {
                    for row in 0..axes[0].len() {
                        let mut sum = zero;
                        for (a, b) in a[row * inner..(row + 1) * inner].iter().zip(b) {
                            sum = accumulate(sum, *a, *b).map_err(failure)?;
                        }
                        values.push_checked(checked_result(sum, row, axes)?)?;
                    }
                    Ok(())
                })
            })());
        }
        #[cfg(feature = "sparse")]
        if let Some(entries) = a.sparse_full() {
            let mut position = 0;
            return Some((|| {
                produce_native!(R, context, storage, axes, |values| {
                    values.reserve_hint(axes[0].len().min(entries.len()));
                    if let Some(b) = b.contiguous() {
                        for row in 0..axes[0].len() {
                            let mut sum = zero;
                            while position < entries.len() && entries[position].0 / inner == row {
                                let (index, value) = entries[position];
                                sum = accumulate(sum, value, b[index % inner]).map_err(failure)?;
                                position += 1;
                            }
                            values.push_checked(checked_result(sum, row, axes)?)?;
                        }
                    } else {
                        for row in 0..axes[0].len() {
                            let mut sum = zero;
                            while position < entries.len() && entries[position].0 / inner == row {
                                let (index, value) = entries[position];
                                sum = accumulate(sum, value, b.get(index % inner))
                                    .map_err(failure)?;
                                position += 1;
                            }
                            values.push_checked(checked_result(sum, row, axes)?)?;
                        }
                    }
                    Ok(())
                })
            })());
        }
    }
    #[cfg(feature = "sparse")]
    if left == [0, 2]
        && right == [2, 1]
        && axes.len() == 2
        && R::SUM_CHECK_AT_END
        && let (Some(a), Some(b)) = (a.sparse_full(), b.sparse_full())
    {
        let columns = axes[1].len();
        return Some((|| {
            let length = crate::domain::validate_axes(axes).map_err(failure)?;
            if length == 0 || inner == 0 || a.is_empty() || b.is_empty() {
                return produce_native!(R, context, storage, axes, |values| {
                    values.resize_checked(length, zero)?;
                    Ok(())
                });
            }
            let row_slots = inner.checked_add(1).ok_or_else(|| {
                failure(crate::Error::new(
                    crate::ErrorKind::Overflow,
                    "sparse row pointer count overflow",
                ))
            })?;
            let bytes = columns
                .checked_mul(std::mem::size_of::<R>() + 2 * std::mem::size_of::<usize>())
                .and_then(|n| {
                    row_slots
                        .checked_mul(std::mem::size_of::<usize>())
                        .and_then(|rows| n.checked_add(rows))
                })
                .ok_or_else(|| {
                    failure(crate::Error::new(
                        crate::ErrorKind::Overflow,
                        "sparse product workspace overflow",
                    ))
                })?;
            if columns <= INLINE_SPARSE_AXIS && inner <= INLINE_SPARSE_AXIS {
                let inline_bytes = std::mem::size_of::<[R; INLINE_SPARSE_AXIS]>()
                    + std::mem::size_of::<[usize; 3 * INLINE_SPARSE_AXIS + 1]>();
                match context.allocate_host(inline_bytes, || Ok(())) {
                    Ok(_admission) => {
                        return inline_sparse_product(context, axes, storage, inner, a, b);
                    }
                    Err(error) if error.phase() == staged_compute::Phase::Resource => {}
                    Err(error) => return Err(error),
                }
            }
            let _admission = context.allocate_host(bytes, || Ok(()))?;
            let mut indices = vec![0usize; row_slots + 2 * columns];
            let mut row_values = vec![zero; columns];
            let (right_rows, tail) = indices.split_at_mut(row_slots);
            let (visited, touched) = tail.split_at_mut(columns);
            sparse_product(
                context,
                axes,
                storage,
                inner,
                a,
                b,
                SparseWorkspace {
                    right_rows,
                    row_values: &mut row_values,
                    visited,
                    touched,
                },
            )
        })());
    }
    None
}

/// Two bounded stack arrays avoid heap scratch on the measured small sparse
/// shapes. Larger axes keep admitted heap workspaces; this is not a format change.
#[cfg(feature = "sparse")]
const INLINE_SPARSE_AXIS: usize = 64;
/// Exact-size borrowed scratch; the caller retains its complete resource lease.
#[cfg(feature = "sparse")]
struct SparseWorkspace<'a, R> {
    /// CSR right-row prefixes, with one sentinel.
    right_rows: &'a mut [usize],
    /// One native accumulator per result column.
    row_values: &'a mut [R],
    /// Row-generation stamps avoid clearing every accumulator per row.
    visited: &'a mut [usize],
    /// Unique touched columns, sorted only over their initialized prefix.
    touched: &'a mut [usize],
}
/// This separate stack frame is entered only after the full inline payload is
/// admitted. A rejected inline reservation falls back to exact-size heap scratch.
#[cfg(feature = "sparse")]
#[inline(never)]
fn inline_sparse_product<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    storage: Storage,
    inner: usize,
    a: &[(usize, R)],
    b: &[(usize, R)],
) -> staged_compute::Result<ResidentStorage> {
    let columns = axes[1].len();
    let zero = R::storage_default();
    let mut indices = [0usize; 3 * INLINE_SPARSE_AXIS + 1];
    let mut row_values = [zero; INLINE_SPARSE_AXIS];
    let (right_rows, tail) = indices[..inner + 1 + 2 * columns].split_at_mut(inner + 1);
    let (visited, touched) = tail.split_at_mut(columns);
    sparse_product(
        context,
        axes,
        storage,
        inner,
        a,
        b,
        SparseWorkspace {
            right_rows,
            row_values: &mut row_values[..columns],
            visited,
            touched,
        },
    )
}
/// CSR row accumulation retains increasing contracted indices and canonical
/// sorted publication, using the same implementation for inline and heap scratch.
#[cfg(feature = "sparse")]
fn sparse_product<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    storage: Storage,
    inner: usize,
    a: &[(usize, R)],
    b: &[(usize, R)],
    work: SparseWorkspace<'_, R>,
) -> staged_compute::Result<ResidentStorage> {
    let columns = axes[1].len();
    let length = crate::domain::validate_axes(axes).map_err(failure)?;
    let zero = R::storage_default();
    // Canonical ordinals are sorted. Build the same CSR prefixes with one
    // forward scan, retaining empty rows and avoiding per-entry division.
    work.right_rows[0] = 0;
    let mut right_position = 0;
    for row in 0..inner {
        let end = (row + 1) * columns;
        while right_position < b.len() && b[right_position].0 < end {
            right_position += 1;
        }
        work.right_rows[row + 1] = right_position;
    }
    let mut position = 0;
    produce_native!(R, context, storage, axes, |values| {
        values.reserve_hint(a.len().saturating_add(b.len()).min(length));
        while position < a.len() {
            let row = a[position].0 / inner;
            let row_start = row * inner;
            let row_end = row_start + inner;
            let mut touched_count = 0;
            // Canonical ordinals are sorted and lie inside the validated input shape.
            // One row division suffices; subsequent offsets are exact differences.
            while position < a.len() && a[position].0 < row_end {
                let (index, value) = a[position];
                let contracted = index - row_start;
                let right_start = contracted * columns;
                for &(index, right_value) in
                    &b[work.right_rows[contracted]..work.right_rows[contracted + 1]]
                {
                    let column = index - right_start;
                    if work.visited[column] != row + 1 {
                        work.visited[column] = row + 1;
                        work.row_values[column] = zero;
                        work.touched[touched_count] = column;
                        touched_count += 1;
                    }
                    work.row_values[column] =
                        accumulate(work.row_values[column], value, right_value).map_err(failure)?;
                }
                position += 1;
            }
            work.touched[..touched_count].sort_unstable();
            for &column in &work.touched[..touched_count] {
                let ordinal = row * columns + column;
                let value = checked_result(work.row_values[column], ordinal, axes)?;
                if !value.is_storage_default() {
                    values.resize_checked(ordinal, zero)?;
                    values.push_checked(value)?;
                }
            }
        }
        values.resize_checked(length, zero)?;
        Ok(())
    })
}
