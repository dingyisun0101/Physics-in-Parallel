//! Ordered grouped contractions use native slices, with no Cartesian decoding.
use super::{
    contraction_shape::ContractionShape, element::Element, general::failure,
    runtime::ResidentStorage,
};
use crate::{domain::Axis, object::BinaryArithmetic};
use staged_compute::KernelContext;
/// Common component counts are selected outside numerical loops. The inner
/// eight-entry specialization is shared with ordinary short vector workloads.
pub(super) fn product<R: Element>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    left: &[R],
    right: &[R],
    shape: ContractionShape,
) -> staged_compute::Result<ResidentStorage> {
    macro_rules! run {
        ($columns:expr) => {
            if shape.inner == 8 {
                rows::<R, $columns, 8>(context, axes, left, right, shape)
            } else {
                rows::<R, $columns, 0>(context, axes, left, right, shape)
            }
        };
    }
    match shape.columns {
        2 => run!(2),
        3 => run!(3),
        4 => run!(4),
        8 => run!(8),
        _ => run!(0),
    }
}
/// Each accumulator starts at +0 and visits terms in declared contraction order.
fn rows<R: Element, const C: usize, const K: usize>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    left: &[R],
    right: &[R],
    shape: ContractionShape,
) -> staged_compute::Result<ResidentStorage> {
    let columns = if C == 0 { shape.columns } else { C };
    let inner = if K == 0 { shape.inner } else { K };
    let zero = R::parse_literal("0").map_err(failure)?;
    ResidentStorage::native::<R>(context, axes, |values| {
        if inner == 0 || shape.batches == 0 || shape.rows == 0 || columns == 0 {
            values.resize(crate::domain::validate_axes(axes).map_err(failure)?, zero);
            return Ok(());
        }
        if R::VALIDATE_REAL_BATCH {
            values.resize(shape.batches * shape.rows * columns, zero);
            for batch in 0..shape.batches {
                let a = &left[batch * shape.rows * inner..(batch + 1) * shape.rows * inner];
                let b = &right[batch * inner * columns..(batch + 1) * inner * columns];
                let output =
                    &mut values[batch * shape.rows * columns..(batch + 1) * shape.rows * columns];
                for (source, result) in a.chunks_exact(inner).zip(output.chunks_exact_mut(columns))
                {
                    for (term, &a) in source.iter().enumerate() {
                        let b = &b[term * columns..(term + 1) * columns];
                        for column in 0..columns {
                            result[column] = result[column]
                                .native_addition(a.real_binary_candidate::<{
                                BinaryArithmetic::Multiplication as u8
                            }>(
                                b[column]
                            ));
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
        for batch in 0..shape.batches {
            for row in 0..shape.rows {
                for column in 0..columns {
                    let mut sum = zero;
                    for term in 0..inner {
                        let a = left[(batch * shape.rows + row) * inner + term];
                        let b = right[(batch * inner + term) * columns + column];
                        sum = sum
                            .checked_addition(a.multiplication(b).map_err(failure)?)
                            .map_err(failure)?;
                    }
                    values.push(sum);
                }
            }
        }
        Ok(())
    })
}
