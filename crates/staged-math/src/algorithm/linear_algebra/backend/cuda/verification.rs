//! Existing scaled residual policy, computed with native GPU objects and tiny observations.
use super::{field::Field, kernels};
use crate::{
    Error, ErrorKind,
    object::{Primitive, Storage},
    preparation::{
        KernelElement, MetricPrimitive, device, kernel_failure as failure,
        runtime::ResidentStorage,
        value::{ObjectMetadata, ResidentValue},
    },
};
use cubecl::prelude::*;
use staged_compute::{Buffer, BufferAccess, KernelContext};
pub(super) fn structure<R: Field>(
    context: &KernelContext<'_>,
    matrix: &Buffer,
    n: usize,
    triangular: bool,
    upper: bool,
) -> staged_compute::Result<()> {
    if n == 0 {
        return Ok(());
    }
    let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
    // SAFETY: the private row-major source contains exactly n² native entries;
    // each lane checks one declared coordinate and only status is modified.
    unsafe {
        context.launch_access(
            &[
                BufferAccess::read(matrix, 0..matrix.byte_len()),
                BufferAccess::modify(&status, 0..4),
            ],
            |client, handles| {
                kernels::validate::launch::<R::Component>(
                    client,
                    CubeCount::Static((n * n).div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(
                        handles[0].clone(),
                        matrix.byte_len() / size_of::<R::Component>(),
                    ),
                    BufferArg::from_raw_parts(handles[1].clone(), 1),
                    n,
                    R::COMPLEX,
                    triangular,
                    upper,
                );
                Ok(())
            },
        )?;
    }
    let bytes = context.read(&status)?;
    let status = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
    if status != u32::MAX {
        return Err(failure(Error::new(
            ErrorKind::Domain,
            if status % 4 == 2 {
                "singular triangular system: zero diagonal"
            } else if triangular {
                "operator has a nonzero value outside its declared triangle"
            } else {
                "Cholesky factorization requires an exactly Hermitian operator"
            },
        )));
    }
    Ok(())
}
pub(super) fn norm<R: Field>(
    context: &KernelContext<'_>,
    source: &ResidentValue,
) -> staged_compute::Result<R::Component> {
    let output = ObjectMetadata {
        axes: Vec::new().into(),
        representation: std::any::type_name::<R::Component>(),
        storage: Storage::Dense,
        integer_bounds: None,
    };
    let kernel = MetricPrimitive {
        reduction: true,
        squared: false,
        maximum: false,
    }
    .cuda_lower(&output, std::slice::from_ref(&source.metadata))
    .map_err(failure)?
    .ok_or_else(|| {
        failure(Error::new(
            ErrorKind::Execution,
            "native residual norm provider is missing",
        ))
    })?;
    let storage = kernel.run(context, &[source])?;
    let snapshot = storage.snapshot(context)?;
    Ok(snapshot.native_values::<R::Component>().map_err(failure)?[0])
}
pub(super) fn solution<R: Field>(
    context: &KernelContext<'_>,
    original: &ResidentValue,
    rhs: &ResidentValue,
    result: &ResidentValue,
    original_norm: Option<R::Component>,
) -> staged_compute::Result<()> {
    let n = original.metadata.axes[0].len();
    let product = device::matrix_product(
        &result.metadata,
        &[original.metadata.clone(), result.metadata.clone()],
        n,
    )
    .map_err(failure)?
    .ok_or_else(|| {
        failure(Error::new(
            ErrorKind::Execution,
            "native residual product provider is missing",
        ))
    })?;
    let product = ResidentValue {
        metadata: result.metadata.clone(),
        storage: product.run(context, &[original, result])?,
    };
    let subtract = crate::preparation::BinaryPrimitive {
        operation: crate::object::BinaryArithmetic::Subtraction,
        scalar_right: false,
    }
    .cuda_lower(
        &result.metadata,
        &[product.metadata.clone(), rhs.metadata.clone()],
    )
    .map_err(failure)?
    .ok_or_else(|| {
        failure(Error::new(
            ErrorKind::Execution,
            "native residual subtraction provider is missing",
        ))
    })?;
    let residual = ResidentValue {
        metadata: result.metadata.clone(),
        storage: subtract.run(context, &[&product, rhs])?,
    };
    let a_norm = if let Some(norm) = original_norm {
        norm
    } else {
        norm::<R>(context, original)?
    };
    let scale = a_norm * norm::<R>(context, result)? + norm::<R>(context, rhs)?;
    let residual_norm = norm::<R>(context, &residual)?;
    let tolerance = <R::Component as Float>::EPSILON
        * R::Component::parse_literal(&n.to_string()).map_err(failure)?
        * R::Component::parse_literal("64").map_err(failure)?;
    if crate::scalar::Representation::validate(scale).is_err()
        || crate::scalar::Representation::validate(residual_norm).is_err()
        || residual_norm > tolerance * scale
    {
        return Err(failure(Error::new(
            ErrorKind::Inexact,
            "solution failed the scaled residual check",
        )));
    }
    Ok(())
}
/// Converts storage only for an explicitly supplied non-dense destination.
pub(super) fn destination<R: Field>(
    context: &KernelContext<'_>,
    storage: ResidentStorage,
    output: &ObjectMetadata,
) -> staged_compute::Result<ResidentStorage> {
    if output.storage == Storage::Dense {
        return Ok(storage);
    }
    let values = storage.read::<R>(context)?;
    crate::preparation::produce_values(context, output.storage, &output.axes, |entry| {
        Ok(values.get(entry))
    })
}
/// Dense RHS values borrow directly; only an explicitly non-dense RHS needs a
/// temporary dense working vector/matrix, leaving its mathematical owner intact.
pub(super) enum DenseRightHandSide<'a> {
    Borrowed(&'a ResidentValue),
    Owned(ResidentValue),
}
impl std::ops::Deref for DenseRightHandSide<'_> {
    type Target = ResidentValue;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(value) => value,
            Self::Owned(value) => value,
        }
    }
}
pub(super) fn dense_rhs<'a, R: Field>(
    context: &KernelContext<'_>,
    rhs: &'a ResidentValue,
) -> staged_compute::Result<DenseRightHandSide<'a>> {
    if rhs.metadata.storage == Storage::Dense {
        return Ok(DenseRightHandSide::Borrowed(rhs));
    }
    let source = rhs.storage.read::<R>(context)?;
    let storage = ResidentStorage::native::<R>(context, &rhs.metadata.axes, |values| {
        values.extend(source.iter());
        Ok(())
    })?;
    let mut metadata = rhs.metadata.clone();
    metadata.storage = Storage::Dense;
    Ok(DenseRightHandSide::Owned(ResidentValue {
        metadata,
        storage,
    }))
}
