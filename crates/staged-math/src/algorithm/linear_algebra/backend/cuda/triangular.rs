//! Triangular solves validate structure and residuals around native cuBLAS TRSM.
use super::{field::Field, verification};
use crate::{
    Result,
    object::{PreparedPrimitive, Storage},
    preparation::{
        PreparedCudaPrimitive, device,
        value::{ObjectMetadata, ResidentValue},
    },
};
use staged_compute::{BufferAccess, CudaLibrary};
use std::sync::Mutex;
const WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
unsafe fn destroy(handle: usize) {
    let _ = unsafe { cudarc::cublas::result::destroy_handle(handle as _) };
}
pub(in crate::algorithm::linear_algebra::backend) fn prepare(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    upper: bool,
) -> Result<Option<PreparedCudaPrimitive>> {
    if output.storage != Storage::Dense
        || inputs.iter().any(|i| i.storage != Storage::Dense)
        || inputs[0].axes[0].len() > i32::MAX as usize
        || crate::domain::validate_axes(&inputs[0].axes)? > u32::MAX as usize / 4
    {
        return Ok(None);
    }
    let n = inputs[0].axes[0].len();
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {return Ok(Some(PreparedCudaPrimitive::from(lower::<$r>(output,upper)).requiring(CudaLibrary::Blas).with_workspace(WORKSPACE_BYTES).with_work(n.saturating_mul(2))));})*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
fn lower<R: Field>(output: &ObjectMetadata, upper: bool) -> PreparedPrimitive {
    let output = output.clone();
    let handles = Mutex::new(Vec::<device::LibraryHandle>::new());
    Box::new(move |context, inputs| {
        let n = inputs[0].metadata.axes[0].len();
        let columns = inputs[1].metadata.axes.get(1).map_or(1, |a| a.len());
        if n == 0 || columns == 0 {
            return Ok(device::output::<R>(context.allocate(0)?, &output.axes));
        }
        let original = ResidentValue {
            metadata: inputs[0].metadata.clone(),
            storage: device::frame_copy::<R>(
                context,
                inputs[0],
                &inputs[0].metadata.axes,
                &[0, 1],
                false,
            )?,
        };
        verification::structure::<R>(
            context,
            &device::native_buffer::<R>(&original.storage)?,
            n,
            true,
            upper,
        )?;
        let operator = device::frame_copy::<R>(
            context,
            &original,
            &[
                original.metadata.axes[1].clone(),
                original.metadata.axes[0].clone(),
            ],
            &[1, 0],
            false,
        )?;
        let operator = device::native_buffer::<R>(&operator)?;
        let rhs_axes = if inputs[1].metadata.axes.len() == 1 {
            inputs[1].metadata.axes.to_vec()
        } else {
            vec![
                inputs[1].metadata.axes[1].clone(),
                inputs[1].metadata.axes[0].clone(),
            ]
        };
        let order = if inputs[1].metadata.axes.len() == 1 {
            vec![0]
        } else {
            vec![1, 0]
        };
        let storage = device::frame_copy::<R>(context, inputs[1], &rhs_axes, &order, false)?;
        let rhs = device::native_buffer::<R>(&storage)?;
        let workspace = context.allocate(WORKSPACE_BYTES)?;
        let mut handles = handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: structure and diagonal were checked on the original values;
        // column-major operator/RHS are independent compact native owners. TRSM
        // overwrites only its private RHS under the admitted workspace limit.
        unsafe {
            context.launch_cuda_access(
                &[
                    BufferAccess::read(&operator, 0..operator.byte_len()),
                    BufferAccess::modify(&rhs, 0..rhs.byte_len()),
                    BufferAccess::overwrite(&workspace, 0..workspace.byte_len()),
                ],
                |addresses, stream| {
                    let index = if let Some(index) =
                        handles.iter().position(|h| h.is_current().unwrap_or(false))
                    {
                        index
                    } else {
                        handles.push(device::LibraryHandle::new(
                            || {
                                cudarc::cublas::result::create_handle()
                                    .map(|h| h as usize)
                                    .map_err(device::library_error)
                            },
                            destroy,
                        )?);
                        handles.len() - 1
                    };
                    let handle = handles[index].value;
                    cudarc::cublas::result::set_stream(handle as _, stream as _)
                        .map_err(device::library_error)?;
                    cudarc::cublas::sys::cublasSetWorkspace_v2(
                        handle as _,
                        addresses[2] as _,
                        WORKSPACE_BYTES,
                    )
                    .result()
                    .map_err(device::library_error)?;
                    cudarc::cublas::sys::cublasSetMathMode(
                        handle as _,
                        cudarc::cublas::sys::cublasMath_t::CUBLAS_PEDANTIC_MATH,
                    )
                    .result()
                    .map_err(device::library_error)?;
                    R::triangular(
                        handle,
                        n as i32,
                        columns as i32,
                        addresses[0],
                        addresses[1],
                        upper,
                    )
                },
            )?;
        }
        let mut packed_metadata = inputs[1].metadata.clone();
        packed_metadata.axes = rhs_axes.into();
        let packed = ResidentValue {
            metadata: packed_metadata,
            storage,
        };
        let result = ResidentValue {
            metadata: output.clone(),
            storage: device::frame_copy::<R>(context, &packed, &output.axes, &order, false)?,
        };
        device::check_finite::<R::Component>(
            context,
            &device::native_buffer::<R>(&result.storage)?,
            &output.axes,
            R::COMPLEX,
            "triangular solve",
        )?;
        verification::solution::<R>(context, &original, inputs[1], &result, None)?;
        Ok(result.storage)
    })
}
