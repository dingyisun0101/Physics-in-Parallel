//! Row-major dense products use cuBLAS directly, with native-precision arithmetic.
use super::super::{
    PreparedCudaPrimitive,
    device::{self, DeviceElement},
    transport, validation,
};
use super::resource::{Handle, backend};
use crate::{
    Result,
    object::{PreparedPrimitive, Storage},
    preparation::value::ObjectMetadata,
    scalar::ComplexValue,
};
use cudarc::cublas::{result, sys as blas};
use staged_compute::{BufferAccess, CudaLibrary};
use std::sync::Mutex;
/// A fixed admitted workspace avoids unbounded cuBLAS scratch allocation.
const WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
trait Field: DeviceElement {
    type Component: DeviceElement
        + cubecl::prelude::Float
        + cubecl::prelude::CubeElement
        + cubecl::prelude::CubePrimitive<WithScalar<bool> = bool>;
    const TYPE: blas::cudaDataType;
    const COMPUTE: blas::cublasComputeType_t;
    const COMPLEX: bool;
}
macro_rules! fields {
    ($r:ty,$real:ident,$complex:ident,$compute:ident) => {
        impl Field for $r {
            type Component = $r;
            const TYPE: blas::cudaDataType = blas::cudaDataType::$real;
            const COMPUTE: blas::cublasComputeType_t = blas::cublasComputeType_t::$compute;
            const COMPLEX: bool = false;
        }
        impl Field for ComplexValue<$r> {
            type Component = $r;
            const TYPE: blas::cudaDataType = blas::cudaDataType::$complex;
            const COMPUTE: blas::cublasComputeType_t = blas::cublasComputeType_t::$compute;
            const COMPLEX: bool = true;
        }
    };
}
fields!(f32, CUDA_R_32F, CUDA_C_32F, CUBLAS_COMPUTE_32F_PEDANTIC);
fields!(f64, CUDA_R_64F, CUDA_C_64F, CUBLAS_COMPUTE_64F_PEDANTIC);
/// Registered only for matrix provider contracts which already permit blocked sums.
pub(crate) fn matrix_product(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    inner: usize,
) -> Result<Option<PreparedCudaPrimitive>> {
    if output.storage != Storage::Dense
        || inputs
            .iter()
            .any(|m| m.storage != Storage::Dense || m.representation != output.representation)
        || output
            .axes
            .iter()
            .chain(inputs.iter().flat_map(|m| m.axes.iter()))
            .any(|a| a.len() > i32::MAX as usize)
    {
        return Ok(None);
    }
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {return Ok(Some(PreparedCudaPrimitive::from(lower::<$r>(output,inner)).requiring(CudaLibrary::Blas).with_workspace(WORKSPACE_BYTES).with_work(inner.saturating_mul(2)).with_cpu_rate(20e9)));})*};}
    select!(f32, f64, ComplexValue<f32>, ComplexValue<f64>);
    Ok(None)
}
unsafe fn destroy(handle: usize) {
    let _ = unsafe { result::destroy_handle(handle as _) };
}
fn lower<R: Field>(output: &ObjectMetadata, inner: usize) -> PreparedPrimitive {
    let axes = output.axes.clone();
    let rows = axes[0].len();
    let columns = axes.get(1).map_or(1, |a| a.len());
    let cache = Mutex::new(Vec::<Handle>::new());
    Box::new(move |context, inputs| {
        let (left, left_offset) = transport::contiguous::<R>(context, inputs[0])?;
        let (right, right_offset) = transport::contiguous::<R>(context, inputs[1])?;
        let length = rows * columns;
        let output = context.allocate(length * size_of::<R>())?;
        if length == 0 {
            return Ok(device::output::<R>(output, &axes));
        }
        if inner == 0 {
            validation::zero::<R::Component>(context, &output)?;
            return Ok(device::output::<R>(output, &axes));
        }
        let workspace = context.allocate(WORKSPACE_BYTES)?;
        let one = R::parse_literal("1").map_err(crate::preparation::general::failure)?;
        let zero = R::parse_literal("0").map_err(crate::preparation::general::failure)?;
        let mut handles = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: both inputs are compact native rows, all extents and leading
        // dimensions were checked. Cᵀ = Bᵀ Aᵀ writes one independent result.
        // The admitted workspace and all operands stay pinned through completion.
        unsafe {
            context.launch_cuda_access(
                &[
                    BufferAccess::read(
                        &left,
                        left_offset..left_offset + rows * inner * size_of::<R>(),
                    ),
                    BufferAccess::read(
                        &right,
                        right_offset..right_offset + inner * columns * size_of::<R>(),
                    ),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::overwrite(&workspace, 0..workspace.byte_len()),
                ],
                |addresses, stream| {
                    let index = handles.iter().position(|h| h.is_current().unwrap_or(false));
                    let index = match index {
                        Some(index) => index,
                        None => {
                            handles.push(Handle::new(
                                || result::create_handle().map(|h| h as usize).map_err(backend),
                                destroy,
                            )?);
                            handles.len() - 1
                        }
                    };
                    let handle = handles[index].value as blas::cublasHandle_t;
                    result::set_stream(handle, stream as _).map_err(backend)?;
                    blas::cublasSetWorkspace_v2(handle, addresses[3] as _, WORKSPACE_BYTES)
                        .result()
                        .map_err(backend)?;
                    blas::cublasSetMathMode(handle, blas::cublasMath_t::CUBLAS_PEDANTIC_MATH)
                        .result()
                        .map_err(backend)?;
                    result::gemm_ex(
                        handle,
                        blas::cublasOperation_t::CUBLAS_OP_N,
                        blas::cublasOperation_t::CUBLAS_OP_N,
                        columns as i32,
                        rows as i32,
                        inner as i32,
                        (&one as *const R).cast(),
                        addresses[1] as _,
                        R::TYPE,
                        columns as i32,
                        addresses[0] as _,
                        R::TYPE,
                        inner as i32,
                        (&zero as *const R).cast(),
                        addresses[2] as _,
                        R::TYPE,
                        columns as i32,
                        R::COMPUTE,
                        blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                    .map_err(backend)
                },
            )?;
        }
        validation::check::<R::Component>(
            context,
            &output,
            &axes,
            R::COMPLEX,
            "matrix multiplication",
        )?;
        Ok(device::output::<R>(output, &axes))
    })
}
