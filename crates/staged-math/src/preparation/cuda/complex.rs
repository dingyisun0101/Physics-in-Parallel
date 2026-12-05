//! Whole-object complex precision dispatch; kernels operate on native components.
use super::{
    PreparedCudaPrimitive, complex_kernels as kernels,
    device::{self, DeviceElement},
};
use crate::{
    Error, ErrorKind, Result,
    object::{BinaryArithmetic, PreparedPrimitive, Storage, UnaryArithmetic},
    preparation::{diagnostic::at_local_entry, general::failure, value::ObjectMetadata},
    scalar::ComplexValue,
};
use cubecl::prelude::*;
use staged_compute::BufferAccess;
fn supported(output: &ObjectMetadata, inputs: &[ObjectMetadata]) -> bool {
    output.storage == Storage::Dense
        && inputs
            .iter()
            .all(|m| m.storage == Storage::Dense && m.representation == output.representation)
        && (output.representation == std::any::type_name::<ComplexValue<f32>>()
            || output.representation == std::any::type_name::<ComplexValue<f64>>())
        && output
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.len()))
            .is_some_and(|n| n <= u32::MAX as usize / 16)
}
pub(super) fn binary(
    operation: BinaryArithmetic,
    scalar: bool,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return super::integer::binary(operation, scalar, output, inputs);
    }
    if operation as u32 > 3 {
        return Ok(None);
    }
    Ok(Some(
        if output.representation == std::any::type_name::<ComplexValue<f32>>() {
            lower::<f32>(Some(operation as u32), 0, scalar, output)
        } else {
            lower::<f64>(Some(operation as u32), 0, scalar, output)
        }
        .into(),
    ))
}
pub(super) fn unary(
    operation: UnaryArithmetic,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return super::integer::unary(operation, output, inputs);
    }
    if !matches!(
        operation,
        UnaryArithmetic::Negation | UnaryArithmetic::Conjugation | UnaryArithmetic::SquareRoot
    ) {
        return Ok(None);
    }
    Ok(Some(
        if output.representation == std::any::type_name::<ComplexValue<f32>>() {
            lower::<f32>(None, operation as u32, false, output)
        } else {
            lower::<f64>(None, operation as u32, false, output)
        }
        .into(),
    ))
}
fn lower<R>(
    binary: Option<u32>,
    unary: u32,
    scalar: bool,
    output: &ObjectMetadata,
) -> PreparedPrimitive
where
    R: DeviceElement + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
    ComplexValue<R>: DeviceElement,
{
    let axes = output.axes.clone();
    let length = axes.iter().map(|a| a.len()).product::<usize>();
    Box::new(move |context, inputs| {
        let (left, left_map) = device::input::<ComplexValue<R>>(context, inputs[0])?;
        let left_map = context.upload(u32::as_bytes(&left_map))?;
        let output = context.allocate(length * size_of::<ComplexValue<R>>())?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        // SAFETY: a registered repr(C) complex value has exactly two native
        // float components. Maps address complete complex entries, output lanes
        // are disjoint, and no unchecked owner escapes the private status gate.
        unsafe {
            if let Some(operation) = binary {
                let (right, right_map) = device::input::<ComplexValue<R>>(context, inputs[1])?;
                let right_map = context.upload(u32::as_bytes(&right_map))?;
                context.launch_access(
                    &[
                        BufferAccess::read(&left, 0..left.byte_len()),
                        BufferAccess::read(&right, 0..right.byte_len()),
                        BufferAccess::read(&left_map, 0..left_map.byte_len()),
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
                            BufferArg::from_raw_parts(handles[2].clone(), left_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[3].clone(), right_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[4].clone(), length * 2),
                            BufferArg::from_raw_parts(handles[5].clone(), 1),
                            InputScalar::new(<R as Float>::MIN_POSITIVE, R::elem_type_native()),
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
                        BufferAccess::read(&left_map, 0..left_map.byte_len()),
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
                            BufferArg::from_raw_parts(handles[1].clone(), left_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[2].clone(), length * 2),
                            BufferArg::from_raw_parts(handles[3].clone(), 1),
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
            let error = Error::new(
                match code {
                    3 => ErrorKind::Domain,
                    5 => ErrorKind::Inexact,
                    _ => ErrorKind::Overflow,
                },
                match code {
                    3 => "complex division requires a nonzero divisor",
                    5 => "complex division intermediate underflow could be amplified",
                    _ => "CUDA complex arithmetic produced a nonfinite component or intermediate",
                },
            );
            return Err(failure(if length == 0 {
                error
            } else {
                at_local_entry::<ComplexValue<R>>(
                    error,
                    "complex arithmetic",
                    (status / 16) as usize,
                    &axes,
                )
            }));
        }
        Ok(device::output::<ComplexValue<R>>(output, &axes))
    })
}
