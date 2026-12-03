//! Fourier descriptors, ranked adapters and typed kernels have separate private scopes.
mod complex;
mod descriptor;
mod ranked;
mod real;
use super::{FourierNormalization, FourierReal, NativeRealFourierPlan};
use crate::{
    CodomainDestination, Error, ErrorKind, NewObject, Result, ResultWriter, ThisObject,
    domain::{Axis, Complex, DomainKind, DomainSet, Real},
    object::{BindingRelation, InferredDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelArithmetic, KernelElement, kernel_failure as failure,
        value::ObjectMetadata,
    },
    scalar::ComplexValue,
    tensor::{Tensor, TensorState, TensorUpdate},
};

use descriptor::{FourierDomains, FourierPrimitive, definition, ready, ready_for_destination};
use real::kernel;

/// Empty Cartesian batches do not need otherwise unused, potentially huge strides.
fn batch_shape(input: &ObjectMetadata, axis: usize) -> Result<(usize, usize)> {
    if crate::domain::validate_axes(&input.axes)? == 0 {
        return Ok((0, 0));
    }
    Ok((
        crate::domain::validate_axes(&input.axes[axis + 1..])?,
        crate::domain::validate_axes(&input.axes[..axis])?,
    ))
}

/// Shared conservative planner allowance, including immutable caches and planning temporaries.
fn planning_memory_bytes<R>(length: usize) -> Result<usize> {
    length
        .checked_mul(size_of::<ComplexValue<R>>())
        .and_then(|bytes| bytes.checked_mul(128))
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "Fourier plan admission overflows"))
}
