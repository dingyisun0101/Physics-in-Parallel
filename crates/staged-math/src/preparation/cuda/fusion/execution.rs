//! Homogeneous real chains allocate one checked result and no numerical intermediates.
use super::super::{
    PreparedCudaPrimitive,
    device::{self, DeviceElement},
};
use super::{kernels, planning::Stage};
use crate::{
    Error, ErrorKind,
    object::{BinaryArithmetic, ElementwiseMeaning, PreparedPrimitive},
    preparation::{diagnostic::at_entry, general::failure, value::ObjectMetadata},
};
use cubecl::prelude::*;
use staged_compute::BufferAccess;
pub(super) fn gpu(output: &ObjectMetadata, stages: Vec<Stage>) -> PreparedCudaPrimitive {
    let work = stages.len().saturating_mul(4);
    let execute = if output.representation == "f32" {
        lower::<f32>(output, stages)
    } else {
        lower::<f64>(output, stages)
    };
    PreparedCudaPrimitive::from(execute).with_work(work)
}
fn lower<R>(output: &ObjectMetadata, stages: Vec<Stage>) -> PreparedPrimitive
where
    R: DeviceElement + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
{
    let axes = output.axes.clone();
    let length = axes.iter().map(|a| a.len()).product::<usize>();
    let program = stages
        .iter()
        .flat_map(|stage| match stage.meaning {
            ElementwiseMeaning::Unary(op) => [op as u32, 0, 0],
            ElementwiseMeaning::ScalarBinary(op) => {
                [op as u32, 1, stage.parameter.unwrap() as u32 - 1]
            }
        })
        .collect::<Vec<_>>();
    Box::new(move |context, inputs| {
        let _parameters = context.allocate_host(
            inputs.len().saturating_sub(1).max(1) * size_of::<R>(),
            || Ok(()),
        )?;
        let mut parameters = Vec::with_capacity(inputs.len().saturating_sub(1).max(1));
        for value in &inputs[1..] {
            let source = value.storage.read::<R>(context)?;
            parameters.push(source.get(0));
        }
        if parameters.is_empty() {
            parameters.push(R::parse_literal("0").map_err(failure)?);
        }
        if length == 0 {
            for stage in &stages {
                if matches!(
                    stage.meaning,
                    ElementwiseMeaning::ScalarBinary(BinaryArithmetic::Division)
                ) && parameters[stage.parameter.unwrap() - 1]
                    == R::parse_literal("0").map_err(failure)?
                {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "scalar division requires a nonzero divisor",
                    )));
                }
            }
            return Ok(device::output::<R>(context.allocate(0)?, &axes));
        }
        let (source, mapping) = device::input::<R>(context, inputs[0])?;
        let mapping = context.upload(u32::as_bytes(&mapping))?;
        let parameters = context.upload(R::native_bytes(&parameters))?;
        let program = context.upload(u32::as_bytes(&program))?;
        let output = context.allocate(length * size_of::<R>())?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        // SAFETY: preparation proved all source/result axes and representations
        // equal. Program words come from closed mathematical enums, scalar slots
        // are prevalidated and each lane owns one output. Every intermediate is
        // checked before the final owner is published, with stage-first ordering.
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&source, 0..source.byte_len()),
                    BufferAccess::read(&mapping, 0..mapping.byte_len()),
                    BufferAccess::read(&parameters, 0..parameters.byte_len()),
                    BufferAccess::read(&program, 0..program.byte_len()),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::modify(&status, 0..4),
                ],
                |client, handles| {
                    kernels::evaluate::launch::<R>(
                        client,
                        CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(
                            handles[0].clone(),
                            source.byte_len() / size_of::<R>(),
                        ),
                        BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[2].clone(),
                            parameters.byte_len() / size_of::<R>(),
                        ),
                        BufferArg::from_raw_parts(handles[3].clone(), program.byte_len() / 4),
                        BufferArg::from_raw_parts(handles[4].clone(), length),
                        BufferArg::from_raw_parts(handles[5].clone(), 1),
                        InputScalar::new(
                            R::parse_literal("-0").map_err(failure)?,
                            R::elem_type_native(),
                        ),
                        stages.len(),
                    );
                    Ok(())
                },
            )?;
        }
        let bytes = context.read(&status)?;
        let status = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
        if status != u32::MAX {
            let stage = &stages[(status / 16) as usize / length];
            let entry = (status / 16) as usize % length;
            let code = status % 16;
            let error = Error::new(
                if matches!(code, 2 | 3) {
                    ErrorKind::Domain
                } else {
                    ErrorKind::Overflow
                },
                match code {
                    2 => "square root requires a nonnegative real argument",
                    3 => "scalar division requires a nonzero divisor",
                    _ => "pointwise chain produced a nonfinite intermediate",
                },
            );
            return Err(failure(at_entry::<R>(
                error,
                stage.object,
                stage.name,
                entry,
                &axes,
            )));
        }
        Ok(device::output::<R>(output, &axes))
    })
}
