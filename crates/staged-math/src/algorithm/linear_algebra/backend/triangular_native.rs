//! Complete native owners share guarded structural facts and direct substitution.
use super::matrix_profile::{LOWER, NONZERO_DIAGONAL, UPPER, profile};
use super::{Field, failure, native::source_norm};
use crate::{
    Error, ErrorKind,
    object::Storage,
    preparation::{
        runtime::{ReadValues, ResidentStorage},
        value::{ObjectMetadata, ResidentValue},
    },
};
use nalgebra::ComplexField;
use staged_compute::KernelContext;
/// Ineligible aliases and result formats keep the general storage-aware solver.
pub(super) fn try_solve<R: Field>(
    context: &KernelContext<'_>,
    inputs: &[&ResidentValue],
    output: &ObjectMetadata,
    upper: bool,
) -> Option<staged_compute::Result<ResidentStorage>> {
    if output.storage != Storage::Dense {
        return None;
    }
    let a = match inputs[0].storage.read::<R>(context) {
        Ok(value) => value,
        Err(error) => return Some(Err(error)),
    };
    let b = match inputs[1].storage.read::<R>(context) {
        Ok(value) => value,
        Err(error) => return Some(Err(error)),
    };
    let rows = inputs[0].metadata.axes[0].len();
    let columns = inputs[1]
        .metadata
        .axes
        .get(1)
        .map_or(1, crate::domain::Axis::len);
    if let (Some(a_values), Some(b_values)) = (a.contiguous(), b.contiguous()) {
        return Some((|| {
            validate(&a, rows, upper, inputs[0])?;
            dense(
                context, &a, &b, a_values, b_values, rows, columns, upper, output,
            )
        })());
    }
    #[cfg(feature = "sparse")]
    if let Some(entries) = a.sparse_full() {
        return Some((|| {
            validate(&a, rows, upper, inputs[0])?;
            sparse(context, entries, &b, rows, columns, upper, output)
        })());
    }
    None
}
/// A failed qualification replays the original row-first diagnostic. No invalid
/// structure or singular diagonal becomes acceptable through cached metadata.
fn validate<R: Field>(
    source: &ReadValues<'_, R>,
    rows: usize,
    upper: bool,
    operator: &ResidentValue,
) -> staged_compute::Result<()> {
    let zero = R::parse_literal("0").map_err(failure)?;
    let required = if upper { UPPER } else { LOWER };
    let flags = profile(source, rows).flags;
    if flags & (required | NONZERO_DIAGONAL) == required | NONZERO_DIAGONAL {
        return Ok(());
    }
    for row in 0..rows {
        if source.get(row * rows + row) == zero {
            return Err(failure(crate::preparation::kernel_entry_error::<R>(
                Error::new(
                    ErrorKind::Domain,
                    "singular triangular system: zero diagonal",
                ),
                "triangular solve",
                row * rows + row,
                &operator.metadata.axes,
            )));
        }
        let outside = if upper { 0..row } else { row + 1..rows };
        for column in outside {
            if source.get(row * rows + column) != zero {
                return Err(failure(crate::preparation::kernel_entry_error::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        "operator has a nonzero value outside its declared triangle",
                    ),
                    "triangular solve",
                    row * rows + column,
                    &operator.metadata.axes,
                )));
            }
        }
    }
    Ok(())
}
/// One vector view per right-hand side borrows the row-major coefficient owner
/// as its column-major transpose. Output is filled in its original logical order.
#[allow(
    clippy::too_many_arguments,
    reason = "one qualified native solve signature"
)]
fn dense<R: Field>(
    context: &KernelContext<'_>,
    a_source: &ReadValues<'_, R>,
    b_source: &ReadValues<'_, R>,
    a: &[R],
    b: &[R],
    rows: usize,
    columns: usize,
    upper: bool,
    output: &ObjectMetadata,
) -> staged_compute::Result<ResidentStorage> {
    if rows == 0 || columns == 0 {
        return ResidentStorage::native::<R>(context, &output.axes, |_| Ok(()));
    }
    let bytes = rows
        .checked_mul(columns)
        .and_then(|entries| entries.checked_mul(size_of::<R>()))
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "triangular residual workspace overflow",
            ))
        })?;
    let _workspace = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
    let a_norm = source_norm(a_source)?;
    let b_norm = source_norm(b_source)?;
    let transposed = nalgebra::DMatrixView::from_slice(a, rows, rows);
    ResidentStorage::native::<R>(context, &output.axes, |values| {
        values.extend_from_slice(b);
        let band = profile(a_source, rows);
        if band.narrow(rows) {
            for step in 0..rows {
                let row = if upper { rows - 1 - step } else { step };
                let range = if upper {
                    row + 1..rows.min(row.saturating_add(band.upper_bandwidth).saturating_add(1))
                } else {
                    row.saturating_sub(band.lower_bandwidth)..row
                };
                for column in 0..columns {
                    let mut sum = R::from_real(R::dimension(0));
                    for component in range.clone() {
                        sum = sum.native_addition(
                            a[row * rows + component]
                                .product_for_final_validation(values[component * columns + column])
                                .map_err(failure)?,
                        );
                    }
                    values[row * columns + column] = b[row * columns + column]
                        .subtraction(sum)
                        .and_then(|value| value.division(a[row * rows + row]))
                        .map_err(failure)?;
                }
            }
        } else {
            if columns == 1 {
                let mut x = nalgebra::DVectorViewMut::from_slice(values, rows);
                let solved = if upper {
                    transposed.tr_solve_lower_triangular_mut(&mut x)
                } else {
                    transposed.tr_solve_upper_triangular_mut(&mut x)
                };
                if !solved {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "singular triangular system",
                    )));
                }
            } else {
                for column in 0..columns {
                    let mut x = nalgebra::MatrixViewMut::<
                        R,
                        nalgebra::Dyn,
                        nalgebra::Const<1>,
                        nalgebra::Dyn,
                        nalgebra::Dyn,
                    >::from_slice_with_strides_mut(
                        &mut values[column..], rows, columns, 1
                    );
                    let solved = if upper {
                        transposed.tr_solve_lower_triangular_mut(&mut x)
                    } else {
                        transposed.tr_solve_upper_triangular_mut(&mut x)
                    };
                    if !solved {
                        return Err(failure(Error::new(
                            ErrorKind::Domain,
                            "singular triangular system",
                        )));
                    }
                }
            }
        }
        if !values
            .iter()
            .fold(true, |valid, value| valid & value.storage_is_finite())
        {
            return Err(failure(Error::new(
                ErrorKind::NonFinite,
                "triangular substitution produced a nonfinite value",
            )));
        }
        let zero = R::parse_literal("0").map_err(failure)?;
        let one = R::parse_literal("1").map_err(failure)?;
        let mut residual = vec![zero; rows * columns];
        if band.narrow(rows) {
            for row in 0..rows {
                let start = row.saturating_sub(band.lower_bandwidth);
                let end = rows.min(row.saturating_add(band.upper_bandwidth).saturating_add(1));
                for column in 0..columns {
                    let mut sum = zero;
                    for component in start..end {
                        sum = sum.native_addition(
                            a[row * rows + component]
                                .product_for_final_validation(values[component * columns + column])
                                .map_err(failure)?,
                        );
                    }
                    residual[column * rows + row] = sum
                        .subtraction(b[row * columns + column])
                        .map_err(failure)?;
                }
            }
        } else {
            if columns == 1 {
                let x = nalgebra::DVectorView::from_slice(values, rows);
                let mut result = nalgebra::DVectorViewMut::from_slice(&mut residual, rows);
                result.gemv_tr(one, &transposed, &x, zero);
                for row in 0..rows {
                    result[row] -= b[row];
                }
            } else {
                for column in 0..columns {
                    let x = nalgebra::MatrixView::<
                        R,
                        nalgebra::Dyn,
                        nalgebra::Const<1>,
                        nalgebra::Dyn,
                        nalgebra::Dyn,
                    >::from_slice_with_strides(
                        &values[column..], rows, columns, 1
                    );
                    let mut result = nalgebra::DVectorViewMut::from_slice(
                        &mut residual[column * rows..(column + 1) * rows],
                        rows,
                    );
                    result.gemv_tr(one, &transposed, &x, zero);
                    for row in 0..rows {
                        result[row] -= b[row * columns + column];
                    }
                }
            }
        }
        let scale = a_norm * super::scaled_norm(values.iter().copied()).map_err(failure)? + b_norm;
        let norm = super::scaled_norm(residual.iter().copied()).map_err(failure)?;
        let tolerance = R::epsilon() * R::dimension(rows) * R::dimension(64);
        if !scale.is_finite() || !norm.is_finite() || norm > tolerance * scale {
            return Err(failure(Error::new(
                ErrorKind::Inexact,
                "triangular solution failed the scaled residual check",
            )));
        }
        Ok(())
    })
}
/// Sorted row records make substitution and its existing rowwise backward-error
/// check O(stored entries times right-hand-side count), including zero backgrounds.
#[cfg(feature = "sparse")]
#[allow(
    clippy::too_many_arguments,
    reason = "one qualified sparse solve signature"
)]
fn sparse<R: Field>(
    context: &KernelContext<'_>,
    entries: &[(usize, R)],
    right: &ReadValues<'_, R>,
    rows: usize,
    columns: usize,
    upper: bool,
    output: &ObjectMetadata,
) -> staged_compute::Result<ResidentStorage> {
    let zero = R::parse_literal("0").map_err(failure)?;
    ResidentStorage::native::<R>(context, &output.axes, |values| {
        values.resize(rows * columns, zero);
        let mut position = if upper { entries.len() } else { 0 };
        for step in 0..rows {
            let row = if upper { rows - 1 - step } else { step };
            let begin;
            let end;
            if upper {
                end = position;
                while position > 0 && entries[position - 1].0 >= row * rows {
                    position -= 1;
                }
                begin = position;
            } else {
                begin = position;
                while position < entries.len() && entries[position].0 < (row + 1) * rows {
                    position += 1;
                }
                end = position;
            }
            let records = &entries[begin..end];
            let diagonal = records
                .iter()
                .find(|(index, _)| *index == row * rows + row)
                .map(|(_, value)| *value)
                .expect("qualified nonzero diagonal");
            for column in 0..columns {
                let mut sum = zero;
                for &(index, coefficient) in records {
                    let component = index - row * rows;
                    if component != row {
                        sum = sum.native_addition(
                            coefficient
                                .product_for_final_validation(values[component * columns + column])
                                .map_err(failure)?,
                        );
                    }
                }
                values[row * columns + column] = right
                    .get(row * columns + column)
                    .subtraction(sum)
                    .and_then(|value| value.division(diagonal))
                    .map_err(failure)?;
            }
        }
        let tolerance = R::epsilon() * R::dimension(rows.max(1)) * R::dimension(64);
        let mut position = 0;
        for row in 0..rows {
            let begin = position;
            while position < entries.len() && entries[position].0 < (row + 1) * rows {
                position += 1;
            }
            for column in 0..columns {
                let mut sum = zero;
                let rhs = right.get(row * columns + column);
                let mut scale = rhs.modulus();
                for &(index, coefficient) in &entries[begin..position] {
                    let value = values[(index - row * rows) * columns + column];
                    sum = sum.native_addition(
                        coefficient
                            .product_for_final_validation(value)
                            .map_err(failure)?,
                    );
                    scale += coefficient.modulus() * value.modulus();
                }
                let residual = sum.subtraction(rhs).map_err(failure)?.modulus();
                if !scale.is_finite()
                    || !residual.is_finite()
                    || residual > tolerance.clone() * scale
                {
                    return Err(failure(Error::new(
                        ErrorKind::Inexact,
                        "triangular solution failed the rowwise scaled residual check",
                    )));
                }
            }
        }
        Ok(())
    })
}
