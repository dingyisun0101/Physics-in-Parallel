//! Shared Fourier shape, admission and native publication without logical index decoding.
use super::{ComplexValue, Error, ErrorKind, KernelElement, ObjectMetadata, Result};
use crate::object::Storage;
use staged_compute::KernelContext;
/// Empty Cartesian batches do not need otherwise unused, potentially huge strides.
pub(super) fn batch_shape(input: &ObjectMetadata, axis: usize) -> Result<(usize, usize)> {
    if crate::domain::validate_axes(&input.axes)? == 0 {
        return Ok((0, 0));
    }
    Ok((
        crate::domain::validate_axes(&input.axes[axis + 1..])?,
        crate::domain::validate_axes(&input.axes[..axis])?,
    ))
}

/// Shared conservative planner allowance, including immutable caches and planning temporaries.
pub(super) fn planning_memory_bytes<R>(length: usize) -> Result<usize> {
    length
        .checked_mul(size_of::<ComplexValue<R>>())
        .and_then(|bytes| bytes.checked_mul(128))
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "Fourier plan admission overflows"))
}

/// Dense publication copies a validated native slice in bulk. Other explicit
/// formats keep their canonical streaming checks and signed-zero semantics.
pub(super) fn publish<R: KernelElement>(
    context: &KernelContext<'_>,
    output: &ObjectMetadata,
    values: &[R],
) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
    if output.storage == Storage::Dense {
        crate::preparation::runtime::ResidentStorage::native::<R>(context, &output.axes, |result| {
            result.extend_from_slice(values);
            Ok(())
        })
    } else {
        crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
            Ok(values[ordinal])
        })
    }
}
