//! Contiguous vectors share guarded native norms without per-element address decoding.
use super::arithmetic::Arithmetic;
use super::{
    element::Element,
    general::failure,
    metric::{Component, Metric, Normalizable},
    runtime::ResidentStorage,
};
use crate::{Error, ErrorKind, domain::Axis};
use staged_compute::KernelContext;

/// Returns a same-precision ordinary square sum only when no individually tiny
/// term is lost and the complete result is normal. Exceptional scales use the
/// existing scaled recurrence, including zero and representable subnormal norms.
#[inline(always)]
fn direct<R: Metric>(row: &[R]) -> Option<R::Real> {
    if row.len() > 256 {
        let squared = super::metric::squared_slice(row);
        let safe = row
            .iter()
            .fold(true, |safe, value| safe & value.safe_square_source());
        return (safe && squared.is_normal()).then_some(squared);
    }
    let mut sum = R::Real::zero();
    let mut safe = true;
    for &value in row {
        sum = sum.native_addition(value.squared_candidate());
        safe &= value.safe_square_source();
    }
    (safe && sum.is_normal()).then_some(sum)
}
/// Positive scaled terms avoid intermediate range loss; output overflow is an
/// explicit error in the source's real component precision.
#[inline]
fn norm<R: Metric>(row: &[R]) -> crate::Result<R::Real> {
    if let Some(sum) = direct(row) {
        return Ok(sum.sqrt());
    }
    scaled(row)
}
/// Rare exceptional scales keep their stack state and diagnostics out of the
/// vectorizable ordinary-scale row kernel.
#[cold]
#[inline(never)]
fn scaled<R: Metric>(row: &[R]) -> crate::Result<R::Real> {
    let mut norm = super::scaled_norm::ScaledNorm::new();
    for &value in row {
        norm.push(value.magnitude()?)?;
    }
    norm.finish()
}
/// Common component counts are specialized outside row loops. Other counts
/// use the same algorithm with runtime row length; no representation changes.
pub(super) fn norms<R: Metric>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    source: &[R],
    components: usize,
    squared: bool,
    qualified: bool,
) -> staged_compute::Result<ResidentStorage> {
    if squared {
        dispatch_norms::<R, true>(context, axes, source, components, qualified)
    } else {
        dispatch_norms::<R, false>(context, axes, source, components, qualified)
    }
}
/// Component cardinality and the mathematical result are selected once before rows.
fn dispatch_norms<R: Metric, const SQUARED: bool>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    source: &[R],
    components: usize,
    qualified: bool,
) -> staged_compute::Result<ResidentStorage> {
    match components {
        2 => norm_rows::<R, 2, SQUARED>(context, axes, source, components, qualified),
        3 => norm_rows::<R, 3, SQUARED>(context, axes, source, components, qualified),
        4 => norm_rows::<R, 4, SQUARED>(context, axes, source, components, qualified),
        8 => norm_rows::<R, 8, SQUARED>(context, axes, source, components, qualified),
        _ => norm_rows::<R, 0, SQUARED>(context, axes, source, components, qualified),
    }
}
/// Native slice chunks have exact component cardinality, so no logical coordinate
/// division, source vtable or repeated metadata validation enters the inner loop.
fn norm_rows<R: Metric, const COMPONENTS: usize, const SQUARED: bool>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    source: &[R],
    components: usize,
    qualified: bool,
) -> staged_compute::Result<ResidentStorage> {
    let components = if COMPONENTS == 0 {
        components
    } else {
        COMPONENTS
    };
    ResidentStorage::native::<R::Real>(context, axes, |values| {
        if components == 0 {
            values.resize(
                crate::domain::validate_axes(axes).map_err(failure)?,
                R::Real::zero(),
            );
            return Ok(());
        }
        let mut valid = true;
        if qualified {
            values.extend(source.chunks_exact(components).map(|row| {
                let sum = if components > 256 {
                    super::metric::squared_slice(row)
                } else {
                    row.iter().fold(R::Real::zero(), |sum, value| {
                        sum.native_addition(value.squared_candidate())
                    })
                };
                if SQUARED { sum } else { sum.sqrt() }
            }));
            valid = values
                .iter()
                .fold(true, |valid, value| valid & value.valid_real_candidate());
        } else {
            values.extend(source.chunks_exact(components).map(|row| {
                let sum = if components > 256 {
                    super::metric::squared_slice(row)
                } else {
                    row.iter().fold(R::Real::zero(), |sum, value| {
                        sum.native_addition(value.squared_candidate())
                    })
                };
                let safe = row
                    .iter()
                    .fold(true, |safe, value| safe & value.safe_square_source());
                let value = if SQUARED { sum } else { sum.sqrt() };
                valid &= safe & value.valid_real_candidate();
                value
            }));
        }
        if !valid {
            repair_rows(source, components, SQUARED, values)?;
        }
        Ok(())
    })
}
/// Whole contiguous rows normalize directly into an unpublished owner. Tiny and
/// extreme rows retain component scaling; zero vectors report their ordinal.
pub(super) fn normalize<R: Normalizable>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    source: &[R],
    components: usize,
    vectors: usize,
) -> staged_compute::Result<ResidentStorage> {
    match components {
        2 => normalize_rows::<R, 2>(context, axes, source, components, vectors),
        3 => normalize_rows::<R, 3>(context, axes, source, components, vectors),
        4 => normalize_rows::<R, 4>(context, axes, source, components, vectors),
        8 => normalize_rows::<R, 8>(context, axes, source, components, vectors),
        _ => normalize_rows::<R, 0>(context, axes, source, components, vectors),
    }
}
/// Only completed valid rows are appended; an error drops the whole private
/// candidate, preserving supplied destinations and the original source owner.
fn normalize_rows<R: Normalizable, const COMPONENTS: usize>(
    context: &KernelContext<'_>,
    axes: &[Axis],
    source: &[R],
    components: usize,
    vectors: usize,
) -> staged_compute::Result<ResidentStorage> {
    let components = if COMPONENTS == 0 {
        components
    } else {
        COMPONENTS
    };
    ResidentStorage::native::<R>(context, axes, |values| {
        if components == 0 {
            if vectors > 0 {
                return Err(zero_vector(1));
            }
            return Ok(());
        }
        for (ordinal, row) in source.chunks_exact(components).enumerate() {
            if let Some(sum) = direct(row) {
                let divisor = sum.sqrt();
                // Division is preserved for non-power-of-two norms, including
                // correctly rounded 3/5; no approximate reciprocal is substituted.
                values.extend(row.iter().map(|value| value.divide_bounded(divisor)));
            } else {
                let mut scale = R::Real::zero();
                for &value in row {
                    let component = value.component_scale();
                    if component > scale {
                        scale = component;
                    }
                }
                if scale == R::Real::zero() {
                    return Err(zero_vector(ordinal + 1));
                }
                let mut norm = super::scaled_norm::ScaledNorm::new();
                for &value in row {
                    norm.push(value.divide_bounded(scale).magnitude().map_err(failure)?)
                        .map_err(failure)?;
                }
                let divisor = norm.finish().map_err(failure)?;
                values.extend(
                    row.iter()
                        .map(|value| value.divide_bounded(scale).divide_bounded(divisor)),
                );
            }
        }
        Ok(())
    })
}
/// Mathematical vector ordinals are one-based, independently of source labels.
fn zero_vector(ordinal: usize) -> staged_compute::Error {
    failure(Error::new(
        ErrorKind::Domain,
        format!("cannot normalize zero vector at logical vector ordinal {ordinal}"),
    ))
}

/// The whole candidate remains private until every source range and result is
/// qualified. Exceptional rows are recomputed in original mathematical order.
#[cold]
#[inline(never)]
fn repair_rows<R: Metric>(
    source: &[R],
    components: usize,
    squared: bool,
    values: &mut [R::Real],
) -> staged_compute::Result<()> {
    for (destination, row) in values.iter_mut().zip(source.chunks_exact(components)) {
        let value = norm(row).map_err(failure)?;
        *destination = if squared {
            if let Some(sum) = direct(row) {
                sum
            } else {
                value.multiplication(value).map_err(failure)?
            }
        } else {
            value
        };
    }
    Ok(())
}
