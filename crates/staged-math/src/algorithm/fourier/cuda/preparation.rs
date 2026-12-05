//! Native real/complex cuFFT plans with explicit scratch and mathematical scaling.
use super::kernels;
use crate::preparation::device::{LibraryHandle as Handle, library_error as backend};
use crate::preparation::{
    PreparedCudaPrimitive,
    device::{self, NativeElement as DeviceElement},
};
use crate::{
    Error, ErrorKind, Result,
    algorithm::fourier::FourierNormalization,
    object::{PreparedPrimitive, Storage},
    preparation::{kernel_failure as failure, value::ObjectMetadata},
    scalar::ComplexValue,
};
use cubecl::prelude::*;
use cudarc::cufft::{result, sys as fft};
use staged_compute::{BufferAccess, CudaLibrary};
use std::sync::Mutex;
/// Only formats and dimensions admitted by this native provider are registered.
pub(in crate::algorithm::fourier) fn prepare(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    axis: usize,
    length: usize,
    inverse: bool,
    normalization: FourierNormalization,
) -> Result<Option<PreparedCudaPrimitive>> {
    if output.storage != Storage::Dense
        || inputs.iter().any(|i| i.storage != Storage::Dense)
        || length > i32::MAX as usize
        || output
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.len()))
            .is_none_or(|n| n > u32::MAX as usize / 2)
    {
        return Ok(None);
    }
    let double = inputs[0].representation == "f64"
        || inputs[0].representation == std::any::type_name::<ComplexValue<f64>>();
    let complex_source = inputs[0].representation != if double { "f64" } else { "f32" };
    let real_result = output.representation == if double { "f64" } else { "f32" };
    let execute = if double {
        lower::<f64>(
            output,
            &inputs[0],
            axis,
            length,
            inverse,
            normalization,
            complex_source,
            real_result,
        )?
    } else {
        lower::<f32>(
            output,
            &inputs[0],
            axis,
            length,
            inverse,
            normalization,
            complex_source,
            real_result,
        )?
    };
    Ok(Some(
        PreparedCudaPrimitive::from(execute)
            .requiring(CudaLibrary::Fourier)
            .with_work(10 * length.ilog2() as usize + 1),
    ))
}
unsafe fn destroy(handle: usize) {
    let _ = unsafe { result::destroy(handle as _) };
}
#[expect(
    clippy::too_many_arguments,
    reason = "One validated transform signature lowered once before execution."
)]
fn lower<R>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
    axis: usize,
    length: usize,
    inverse: bool,
    normalization: FourierNormalization,
    complex_source: bool,
    real_result: bool,
) -> Result<PreparedPrimitive>
where
    R: DeviceElement + Float + CubeElement + CubePrimitive<WithScalar<bool> = bool>,
    ComplexValue<R>: DeviceElement,
{
    let order: Vec<_> = (0..input.axes.len())
        .filter(|&i| i != axis)
        .chain(std::iter::once(axis))
        .collect();
    let source_axes: Vec<_> = order.iter().map(|&i| input.axes[i].clone()).collect();
    let result_axes = output.axes.clone();
    let result_length = output.axes[axis].len();
    let input_length = input.axes[axis].len();
    let inverse_arguments: Vec<_> = (0..order.len())
        .map(|i| order.iter().position(|&axis| axis == i).unwrap())
        .collect();
    let mapping = device::frame_mapping(&result_axes, &order);
    let Some(mapping) = mapping else {
        return Err(Error::new(
            ErrorKind::Representation,
            "Fourier layout exceeds CUDA's supported native address range",
        ));
    };
    let count = crate::domain::validate_axes(&result_axes)?;
    let batches = count.checked_div(result_length).unwrap_or(0);
    if batches > i32::MAX as usize {
        return Err(Error::new(
            ErrorKind::Representation,
            "Fourier batch count exceeds the native provider range",
        ));
    }
    let double = size_of::<R>() == 8;
    let half = length / 2 + 1;
    let native_result_length = if !complex_source { half } else { length };
    let kind = match (double, complex_source, real_result) {
        (false, false, _) => fft::cufftType::CUFFT_R2C,
        (true, false, _) => fft::cufftType::CUFFT_D2Z,
        (false, true, true) => fft::cufftType::CUFFT_C2R,
        (true, true, true) => fft::cufftType::CUFFT_Z2D,
        (false, true, false) => fft::cufftType::CUFFT_C2C,
        (true, true, false) => fft::cufftType::CUFFT_Z2Z,
    };
    let native_result_length = if real_result {
        length
    } else {
        native_result_length
    };
    let scale = match normalization {
        FourierNormalization::Unnormalized => R::parse_literal("1")?,
        FourierNormalization::Inverse if !inverse => R::parse_literal("1")?,
        _ => {
            let n = R::parse_literal(&length.to_string())?;
            let denominator = if normalization == FourierNormalization::Unitary {
                n.square_root()?
            } else {
                n
            };
            R::parse_literal("1")?.division(denominator)?
        }
    };
    let plans = Mutex::new(Vec::<(Handle, usize)>::new());
    Ok(Box::new(move |context, inputs| {
        if count == 0 {
            let output = context.allocate(0)?;
            return Ok(if real_result {
                device::output::<R>(output, &result_axes)
            } else {
                device::output::<ComplexValue<R>>(output, &result_axes)
            });
        }
        // Even destructive C2R plans receive a private device copy. The source's
        // aliases and canonical half-spectrum remain unchanged on every exit.
        let packed = if complex_source {
            device::frame_copy::<ComplexValue<R>>(
                context,
                inputs[0],
                &source_axes,
                &inverse_arguments,
                false,
            )?
        } else {
            device::frame_copy::<R>(context, inputs[0], &source_axes, &inverse_arguments, false)?
        };
        let source = if complex_source {
            device::native_buffer::<ComplexValue<R>>(&packed)?
        } else {
            device::native_buffer::<R>(&packed)?
        };
        if real_result {
            let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
            unsafe {
                context.launch_access(
                    &[
                        BufferAccess::read(&source, 0..source.byte_len()),
                        BufferAccess::modify(&status, 0..4),
                    ],
                    |client, handles| {
                        kernels::hermitian::launch::<R>(
                            client,
                            CubeCount::Static(batches.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                source.byte_len() / size_of::<R>(),
                            ),
                            BufferArg::from_raw_parts(handles[1].clone(), 1),
                            input_length,
                            length.is_multiple_of(2),
                        );
                        Ok(())
                    },
                )?;
            }
            let bytes = context.read(&status)?;
            if u32::from_ne_bytes(bytes[..4].try_into().unwrap()) != u32::MAX {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "real inverse Fourier transform requires real DC and even-length Nyquist coefficients",
                )));
            }
        }
        let mut plans = plans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Planning allocates no automatic FFT workspace. Its exact scratch size
        // is queried before the compute layer admits the execution allocation.
        let index = unsafe {
            context.launch_cuda_access(&[], |_, _| {
                if let Some(index) = plans
                    .iter()
                    .position(|(plan, _)| plan.is_current().unwrap_or(false))
                {
                    return Ok(index);
                }
                let mut work = 0usize;
                let plan = Handle::new(
                    || {
                        let handle = result::create().map_err(backend)?;
                        let prepare = (|| {
                            fft::cufftSetAutoAllocation(handle, 0)
                                .result()
                                .map_err(backend)?;
                            let mut n = length as i32;
                            let mut input_embed = input_length as i32;
                            let mut output_embed = native_result_length as i32;
                            fft::cufftMakePlanMany(
                                handle,
                                1,
                                &mut n,
                                &mut input_embed,
                                1,
                                input_length as i32,
                                &mut output_embed,
                                1,
                                native_result_length as i32,
                                kind,
                                batches as i32,
                                &mut work,
                            )
                            .result()
                            .map_err(backend)
                        })();
                        if let Err(error) = prepare {
                            let _ = result::destroy(handle);
                            return Err(error);
                        }
                        Ok(handle as usize)
                    },
                    destroy,
                )?;
                plans.push((plan, work));
                Ok(plans.len() - 1)
            })?
        };
        let scratch = context.allocate(plans[index].1)?;
        let native_output = context.allocate(
            batches * native_result_length * size_of::<R>() * if real_result { 1 } else { 2 },
        )?;
        unsafe {
            context.launch_cuda_access(
                &[
                    BufferAccess::modify(&source, 0..source.byte_len()),
                    BufferAccess::overwrite(&native_output, 0..native_output.byte_len()),
                    BufferAccess::overwrite(&scratch, 0..scratch.byte_len()),
                ],
                |addresses, stream| {
                    let handle = plans[index].0.value as fft::cufftHandle;
                    fft::cufftSetStream(handle, stream as _)
                        .result()
                        .map_err(backend)?;
                    fft::cufftSetWorkArea(handle, addresses[2] as _)
                        .result()
                        .map_err(backend)?;
                    let direction = if inverse { 1 } else { -1 };
                    match (double, complex_source, real_result) {
                        (false, false, _) => {
                            fft::cufftExecR2C(handle, addresses[0] as _, addresses[1] as _)
                        }
                        (true, false, _) => {
                            fft::cufftExecD2Z(handle, addresses[0] as _, addresses[1] as _)
                        }
                        (false, true, true) => {
                            fft::cufftExecC2R(handle, addresses[0] as _, addresses[1] as _)
                        }
                        (true, true, true) => {
                            fft::cufftExecZ2D(handle, addresses[0] as _, addresses[1] as _)
                        }
                        (false, true, false) => fft::cufftExecC2C(
                            handle,
                            addresses[0] as _,
                            addresses[1] as _,
                            direction,
                        ),
                        (true, true, false) => fft::cufftExecZ2Z(
                            handle,
                            addresses[0] as _,
                            addresses[1] as _,
                            direction,
                        ),
                    }
                    .result()
                    .map_err(backend)
                },
            )?;
        }
        let output = context.allocate(count * size_of::<R>() * if real_result { 1 } else { 2 })?;
        let mapping = context.upload(u32::as_bytes(&mapping))?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&native_output, 0..native_output.byte_len()),
                    BufferAccess::read(&mapping, 0..mapping.byte_len()),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::modify(&status, 0..4),
                ],
                |client, handles| {
                    kernels::publish::launch::<R>(
                        client,
                        CubeCount::Static(count.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(
                            handles[0].clone(),
                            native_output.byte_len() / size_of::<R>(),
                        ),
                        BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[2].clone(),
                            output.byte_len() / size_of::<R>(),
                        ),
                        BufferArg::from_raw_parts(handles[3].clone(), 1),
                        InputScalar::new(scale, R::elem_type_native()),
                        native_result_length,
                        result_length,
                        real_result,
                        !complex_source && result_length == length,
                    );
                    Ok(())
                },
            )?;
        }
        let bytes = context.read(&status)?;
        if u32::from_ne_bytes(bytes[..4].try_into().unwrap()) != u32::MAX {
            return Err(failure(Error::new(
                ErrorKind::Overflow,
                "Fourier transform produced a nonfinite component",
            )));
        }
        Ok(if real_result {
            device::output::<R>(output, &result_axes)
        } else {
            device::output::<ComplexValue<R>>(output, &result_axes)
        })
    }))
}
