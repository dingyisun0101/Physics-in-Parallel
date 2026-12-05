//! Typed checked launch adapters; upstream handles remain inside unsafe scopes.
use super::{
    device::{self, DeviceElement},
    elementwise_kernels as kernels,
};
use crate::{
    Error, ErrorKind, Result,
    object::{BinaryArithmetic, PreparedPrimitive, UnaryArithmetic},
    preparation::{diagnostic::at_local_entry, general::failure, value::ObjectMetadata},
};
use cubecl::prelude::*;
use staged_compute::{BufferAccess, Phase};
/// Admits dense f32/f64 arithmetic without registering unsupported representations.
pub(super) fn supported(output: &ObjectMetadata, inputs: &[ObjectMetadata]) -> bool {
    output.storage == crate::object::Storage::Dense
        && inputs.iter().all(|i| {
            i.storage == crate::object::Storage::Dense && i.representation == output.representation
        })
        && matches!(output.representation, "f32" | "f64")
        && output
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.len()))
            .is_some_and(|n| n <= u32::MAX as usize / 16)
}
/// Optional real binary provider; unsupported mathematical meanings stay native CPU.
pub(in crate::preparation) fn binary(
    operation: BinaryArithmetic,
    scalar: bool,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<super::PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return super::complex::binary(operation, scalar, output, inputs);
    }
    if operation as u32 > 3 {
        return Ok(None);
    }
    Ok(Some(
        if output.representation == "f32" {
            lower::<f32>(Some(operation as u32), 0, scalar, output)
        } else {
            lower::<f64>(Some(operation as u32), 0, scalar, output)
        }
        .into(),
    ))
}
/// Optional real unary provider; Boolean and complex capabilities are registered separately.
pub(in crate::preparation) fn unary(
    operation: UnaryArithmetic,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<super::PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return super::complex::unary(operation, output, inputs);
    }
    if operation as u32 == 8 {
        return Ok(None);
    }
    Ok(Some(
        if output.representation == "f32" {
            lower::<f32>(None, operation as u32, false, output)
        } else {
            lower::<f64>(None, operation as u32, false, output)
        }
        .into(),
    ))
}
/// An independent copy uses the identity unary kernel and preserves every native bit.
pub(in crate::preparation) fn copy(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<super::PreparedCudaPrimitive>> {
    super::transport::lower_copy(output, inputs, None, false)
}
/// Launches only prevalidated registered native components; errors precede publication.
fn lower<R>(
    binary: Option<u32>,
    unary: u32,
    scalar: bool,
    output: &ObjectMetadata,
) -> PreparedPrimitive
where
    R: DeviceElement + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
{
    let axes = output.axes.clone();
    let length = axes.iter().map(|a| a.len()).product::<usize>();
    Box::new(move |context, inputs| {
        let (left, left_map) = device::input::<R>(context, inputs[0])?;
        let map = context.upload(u32::as_bytes(&left_map))?;
        let output = context.allocate(length.checked_mul(size_of::<R>()).ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "device result byte count overflows")
        })?)?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        // SAFETY: metadata proved native representation, cardinality and descriptor
        // ranges; each output lane is exclusive, all accesses declared, and every
        // partial result stays private until the status read has succeeded.
        unsafe {
            if let Some(operation) = binary {
                let (right, right_map) = device::input::<R>(context, inputs[1])?;
                let right_map = context.upload(u32::as_bytes(&right_map))?;
                context.launch_access(
                    &[
                        BufferAccess::read(&left, 0..left.byte_len()),
                        BufferAccess::read(&right, 0..right.byte_len()),
                        BufferAccess::read(&map, 0..map.byte_len()),
                        BufferAccess::read(&right_map, 0..right_map.byte_len()),
                        BufferAccess::overwrite(&output, 0..output.byte_len()),
                        BufferAccess::modify(&status, 0..4),
                    ],
                    |client, handles| {
                        kernels::binary::launch::<R>(
                            client,
                            CubeCount::Static(length.max(1).div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                left.byte_len() / size_of::<R>(),
                            ),
                            BufferArg::from_raw_parts(
                                handles[1].clone(),
                                right.byte_len() / size_of::<R>(),
                            ),
                            BufferArg::from_raw_parts(handles[2].clone(), left_map.len()),
                            BufferArg::from_raw_parts(handles[3].clone(), right_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[4].clone(), length),
                            BufferArg::from_raw_parts(handles[5].clone(), 1),
                            operation,
                            scalar,
                        );
                        Ok(())
                    },
                )?;
            } else if length != 0 {
                context.launch_access(
                    &[
                        BufferAccess::read(&left, 0..left.byte_len()),
                        BufferAccess::read(&map, 0..map.byte_len()),
                        BufferAccess::overwrite(&output, 0..output.byte_len()),
                        BufferAccess::modify(&status, 0..4),
                    ],
                    |client, handles| {
                        kernels::unary::launch::<R>(
                            client,
                            CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                left.byte_len() / size_of::<R>(),
                            ),
                            BufferArg::from_raw_parts(handles[1].clone(), left_map.len()),
                            BufferArg::from_raw_parts(handles[2].clone(), length),
                            BufferArg::from_raw_parts(handles[3].clone(), 1),
                            InputScalar::new(
                                R::parse_literal("-0").map_err(failure)?,
                                R::elem_type_native(),
                            ),
                            unary,
                        );
                        Ok(())
                    },
                )?;
            }
        }
        let status = context.read(&status)?;
        let status = u32::from_ne_bytes(status[..4].try_into().unwrap());
        if status != u32::MAX {
            let code = status % 16;
            let entry = (status / 16) as usize;
            let error = Error::new(
                if matches!(code, 2 | 3) {
                    ErrorKind::Domain
                } else {
                    ErrorKind::Overflow
                },
                match code {
                    2 => "square root requires a nonnegative real argument",
                    3 => "division requires a nonzero divisor",
                    _ => "CUDA arithmetic produced a nonfinite result",
                },
            );
            return Err(failure(if length == 0 {
                error
            } else {
                at_local_entry::<R>(error, "CUDA elementwise operation", entry, &axes)
            }));
        }
        Ok(device::output::<R>(output, &axes))
    })
}
