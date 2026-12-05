//! Static native integer dispatch preserves the owner representation on every path.
use super::super::{
    PreparedCudaPrimitive,
    device::{self, DeviceElement},
};
use super::kernels;
use crate::{
    Error, ErrorKind, Result,
    object::{BinaryArithmetic, PreparedPrimitive, Storage, UnaryArithmetic},
    preparation::{diagnostic::at_local_entry, general::failure, value::ObjectMetadata},
};
use cubecl::prelude::*;
use staged_compute::BufferAccess;
fn supported(output: &ObjectMetadata, inputs: &[ObjectMetadata]) -> bool {
    output.storage == Storage::Dense
        && inputs
            .iter()
            .all(|m| m.storage == Storage::Dense && m.representation == output.representation)
        && output
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.len()))
            .is_some_and(|n| n <= u32::MAX as usize / 16)
}
/// Pointer-sized integers use the same-width CUDA integer layout, never an index dtype.
pub(in crate::preparation::cuda) fn binary(
    operation: BinaryArithmetic,
    scalar: bool,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return Ok(None);
    }
    select(output, Some(operation as u32), 0, scalar)
}
pub(in crate::preparation::cuda) fn unary(
    operation: UnaryArithmetic,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return Ok(None);
    }
    select(output, None, operation as u32, false)
}
fn select(
    output: &ObjectMetadata,
    binary: Option<u32>,
    unary: u32,
    scalar: bool,
) -> Result<Option<PreparedCudaPrimitive>> {
    macro_rules! native {($($r:ty=>$i:ty,$signed:expr),*)=>{$(if output.representation==std::any::type_name::<$r>() {return Ok(Some(lower::<$r,$i>(binary,unary,scalar,$signed,output,<$r>::MIN as $i,<$r>::MAX as $i).into()));})*};}
    native!(i8=>i8,true,i16=>i16,true,i32=>i32,true,i64=>i64,true,isize=>i64,true,u8=>u8,false,u16=>u16,false,u32=>u32,false,u64=>u64,false,usize=>u64,false);
    if output.representation == "bool" {
        return Ok(Some(
            lower::<bool, u8>(binary, unary, scalar, false, output, 0, 1).into(),
        ));
    }
    Ok(None)
}
fn lower<
    R: DeviceElement,
    I: DeviceElement + Int + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
>(
    binary: Option<u32>,
    unary: u32,
    scalar: bool,
    signed: bool,
    output: &ObjectMetadata,
    minimum: I,
    maximum: I,
) -> PreparedPrimitive {
    let axes = output.axes.clone();
    let length = axes.iter().map(|a| a.len()).product::<usize>();
    assert_eq!(size_of::<R>(), size_of::<I>());
    Box::new(move |context, inputs| {
        let (left, left_map) = device::input::<R>(context, inputs[0])?;
        let left_map = context.upload(u32::as_bytes(&left_map))?;
        let output = context.allocate(length * size_of::<R>())?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        // SAFETY: registration proves equal native widths, including pointer-sized
        // host integers. Arithmetic tests its bounds before computing; every lane
        // owns one result. Boolean bytes remain exactly 0 or 1.
        unsafe {
            if let Some(operation) = binary {
                let (right, right_map) = device::input::<R>(context, inputs[1])?;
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
                        kernels::binary::launch::<I>(
                            client,
                            CubeCount::Static(length.max(1).div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                left.byte_len() / size_of::<I>(),
                            ),
                            BufferArg::from_raw_parts(
                                handles[1].clone(),
                                right.byte_len() / size_of::<I>(),
                            ),
                            BufferArg::from_raw_parts(handles[2].clone(), left_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[3].clone(), right_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[4].clone(), length),
                            BufferArg::from_raw_parts(handles[5].clone(), 1),
                            InputScalar::new(minimum, I::elem_type_native()),
                            InputScalar::new(maximum, I::elem_type_native()),
                            operation,
                            scalar,
                            signed,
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
                        kernels::unary::launch::<I>(
                            client,
                            CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                left.byte_len() / size_of::<I>(),
                            ),
                            BufferArg::from_raw_parts(handles[1].clone(), left_map.byte_len() / 4),
                            BufferArg::from_raw_parts(handles[2].clone(), length),
                            BufferArg::from_raw_parts(handles[3].clone(), 1),
                            InputScalar::new(minimum, I::elem_type_native()),
                            InputScalar::new(maximum, I::elem_type_native()),
                            unary,
                            signed,
                        );
                        Ok(())
                    },
                )?;
            }
        }
        let bytes = context.read(&status)?;
        let status = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
        if status != u32::MAX {
            let error = Error::new(
                if status % 16 == 3 {
                    ErrorKind::Domain
                } else {
                    ErrorKind::Overflow
                },
                if status % 16 == 3 {
                    "integer division requires a nonzero divisor"
                } else {
                    "integer arithmetic exceeds the fixed representation"
                },
            );
            return Err(failure(at_local_entry::<R>(
                error,
                "integer arithmetic",
                (status / 16) as usize,
                &axes,
            )));
        }
        Ok(device::output::<R>(output, &axes))
    })
}
