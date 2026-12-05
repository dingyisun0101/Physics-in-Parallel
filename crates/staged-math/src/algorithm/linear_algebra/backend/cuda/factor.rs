//! Reusable native Cholesky factors retain independent source and factor buffers.
use super::super::native::{
    FactorMetadata, FactorPayload, FactorSummary, FactorValue, Method, Piece,
};
use super::{field::Field, kernels, verification};
use crate::{
    Error, ErrorKind, Result,
    object::{PreparedPrimitive, Storage},
    preparation::{
        PreparedCudaPrimitive, device, kernel_failure as failure,
        runtime::ResidentStorage,
        value::{NativeSnapshot, ObjectMetadata, ResidentValue},
    },
};
use cubecl::prelude::*;
use staged_compute::{Buffer, BufferAccess, CudaLibrary, KernelContext};
use std::sync::{Arc, Mutex, OnceLock};
unsafe fn destroy(handle: usize) {
    let _ = unsafe { cudarc::cusolver::result::dn_destroy(handle as _) };
}
struct Cholesky<R: Field> {
    original: ResidentValue,
    factors: Buffer,
    handle: Mutex<device::LibraryHandle>,
    norm: OnceLock<R::Component>,
}
pub(in crate::algorithm::linear_algebra::backend) fn prepare(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    metadata: FactorMetadata,
) -> Result<Option<PreparedCudaPrimitive>> {
    if metadata.method != Method::Cholesky
        || inputs[0].storage != Storage::Dense
        || output.storage != Storage::Dense
        || inputs[0].axes[0].len() > i32::MAX as usize
        || crate::domain::validate_axes(&inputs[0].axes)? > u32::MAX as usize / 4
    {
        return Ok(None);
    }
    let length = crate::domain::validate_axes(&output.axes)?;
    let n = inputs[0].axes[0].len();
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {
        let execute:PreparedPrimitive=Box::new(move|context,inputs|Ok(ResidentStorage::from_run_snapshot(factor::<$r>(context,inputs[0],&metadata)?,length)));
        return Ok(Some(PreparedCudaPrimitive::from(execute).requiring(CudaLibrary::Solver).requiring(CudaLibrary::Blas).with_work(n.div_ceil(3))));
    })*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
pub(in crate::algorithm::linear_algebra::backend) fn one_shot(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    method: Method,
    maximum_iterations: usize,
    least_squares: bool,
) -> Result<Option<PreparedCudaPrimitive>> {
    if method != Method::Cholesky
        || least_squares
        || inputs.iter().any(|i| i.storage != Storage::Dense)
        || output.storage != Storage::Dense
        || crate::domain::validate_axes(&inputs[0].axes)? > u32::MAX as usize / 4
    {
        return Ok(None);
    }
    // Unsupported storage/algorithms retain CPU execution without constructing
    // owned CUDA factor metadata on every immediate solve.
    let metadata = FactorMetadata {
        source: inputs[0].clone(),
        method,
        maximum_iterations,
    };
    let expected = output.clone();
    let n = inputs[0].axes[0].len();
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {
        let execute:PreparedPrimitive=Box::new(move|context,inputs|{let factor=factor::<$r>(context,inputs[0],&metadata)?;factor.payload.solve(context,inputs[1],&expected,false)});
        return Ok(Some(PreparedCudaPrimitive::from(execute).requiring(CudaLibrary::Solver).requiring(CudaLibrary::Blas).with_work(n.saturating_mul(n))));
    })*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
fn factor<R: Field>(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &FactorMetadata,
) -> staged_compute::Result<FactorValue> {
    let n = source.metadata.axes[0].len();
    let original = ResidentValue {
        metadata: source.metadata.clone(),
        storage: device::frame_copy::<R>(context, source, &source.metadata.axes, &[0, 1], false)?,
    };
    let buffer = device::native_buffer::<R>(&original.storage)?;
    verification::structure::<R>(context, &buffer, n, false, false)?;
    let transposed_axes = [
        source.metadata.axes[1].clone(),
        source.metadata.axes[0].clone(),
    ];
    let packed = device::frame_copy::<R>(context, &original, &transposed_axes, &[1, 0], false)?;
    let factors = device::native_buffer::<R>(&packed)?;
    let mut handle = None;
    let mut length = 0;
    // SAFETY: the complete compact operator is private and column-major. The
    // workspace query reads a pinned native address under the owned context.
    unsafe {
        context.launch_cuda_access(
            &[BufferAccess::read(&factors, 0..factors.byte_len())],
            |addresses, _| {
                let created = device::LibraryHandle::new(
                    || {
                        cudarc::cusolver::result::dn_create()
                            .map(|h| h as usize)
                            .map_err(device::library_error)
                    },
                    destroy,
                )?;
                if n != 0 {
                    length = R::factor_workspace(created.value, n as i32, addresses[0])?;
                }
                handle = Some(created);
                Ok(())
            },
        )?;
    }
    let handle = handle.unwrap();
    if length < 0 {
        return Err(failure(Error::new(
            ErrorKind::Execution,
            "Cholesky provider returned a negative workspace size",
        )));
    }
    if n != 0 {
        let workspace = context.allocate(length as usize * size_of::<R>())?;
        let info = context.upload(i32::as_bytes(&[0]))?;
        unsafe {
            context.launch_cuda_access(
                &[
                    BufferAccess::modify(&factors, 0..factors.byte_len()),
                    BufferAccess::overwrite(&workspace, 0..workspace.byte_len()),
                    BufferAccess::overwrite(&info, 0..4),
                ],
                |addresses, stream| {
                    cudarc::cusolver::result::dn_set_stream(handle.value as _, stream as _)
                        .map_err(device::library_error)?;
                    R::factor(
                        handle.value,
                        n as i32,
                        addresses[0],
                        addresses[1],
                        length,
                        addresses[2],
                    )
                },
            )?;
        }
        let bytes = context.read(&info)?;
        let info = i32::from_ne_bytes(bytes[..4].try_into().unwrap());
        if info != 0 {
            return Err(failure(Error::new(
                if info > 0 {
                    ErrorKind::Domain
                } else {
                    ErrorKind::Execution
                },
                format!(
                    "matrix is not positive definite in the selected precision (Cholesky info {info})"
                ),
            )));
        }
        device::check_finite::<R::Component>(
            context,
            &factors,
            &source.metadata.axes,
            R::COMPLEX,
            "Cholesky factorization",
        )?;
    }
    Ok(FactorValue {
        metadata: metadata.clone(),
        payload: Arc::new(Cholesky::<R> {
            original,
            factors,
            handle: Mutex::new(handle),
            norm: OnceLock::new(),
        }),
    })
}
impl<R: Field> FactorPayload for Cholesky<R> {
    fn buffers(&self) -> Vec<Buffer> {
        let mut buffers = self.original.storage.buffers();
        buffers.push(self.factors.clone());
        buffers
    }
    fn source_snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.original.storage.snapshot(context)
    }
    fn summary(
        &self,
        _: &KernelContext<'_>,
        metadata: &FactorMetadata,
    ) -> staged_compute::Result<FactorSummary> {
        let n = metadata.source.axes[0].len();
        Ok(FactorSummary {
            algorithm: metadata.method.name(),
            rows: n,
            columns: n,
            numerical_rank: Some(n),
            representation: metadata.source.representation,
        })
    }
    fn matrix(
        &self,
        context: &KernelContext<'_>,
        piece: Piece,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<ResidentStorage> {
        context.on_target(staged_compute::ExecutionTarget::Gpu, |context| {
            #[cfg(feature = "structures")]
            if matches!(piece, Piece::Original) {
                return verification::destination::<R>(
                    context,
                    device::frame_copy::<R>(context, &self.original, &output.axes, &[0, 1], false)?,
                    output,
                );
            }
            if !matches!(piece, Piece::Lower) {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "requested factor component does not belong to Cholesky factorization",
                )));
            }
            let n = self.original.metadata.axes[0].len();
            let result = context.allocate(n * n * size_of::<R>())?;
            if n != 0 {
                unsafe {
                    context.launch_access(
                        &[
                            BufferAccess::read(&self.factors, 0..self.factors.byte_len()),
                            BufferAccess::overwrite(&result, 0..result.byte_len()),
                        ],
                        |client, handles| {
                            kernels::lower::launch::<R::Component>(
                                client,
                                CubeCount::Static((n * n).div_ceil(256) as u32, 1, 1),
                                CubeDim::new_1d(256),
                                BufferArg::from_raw_parts(
                                    handles[0].clone(),
                                    self.factors.byte_len() / size_of::<R::Component>(),
                                ),
                                BufferArg::from_raw_parts(
                                    handles[1].clone(),
                                    result.byte_len() / size_of::<R::Component>(),
                                ),
                                n,
                                R::COMPLEX,
                            );
                            Ok(())
                        },
                    )?;
                }
            }
            verification::destination::<R>(
                context,
                device::output::<R>(result, &output.axes),
                output,
            )
        })
    }
    fn solve(
        &self,
        context: &KernelContext<'_>,
        rhs: &ResidentValue,
        output: &ObjectMetadata,
        least_squares: bool,
    ) -> staged_compute::Result<ResidentStorage> {
        if least_squares {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "Cholesky factors solve square systems, not least-squares problems",
            )));
        }
        context.on_target(staged_compute::ExecutionTarget::Gpu, |context| {
            let n = self.original.metadata.axes[0].len();
            let columns = rhs.metadata.axes.get(1).map_or(1, |a| a.len());
            if n == 0 || columns == 0 {
                return verification::destination::<R>(
                    context,
                    device::output::<R>(context.allocate(0)?, &output.axes),
                    output,
                );
            }
            let rhs = super::verification::dense_rhs::<R>(context, rhs)?;
            let packed_axes = if rhs.metadata.axes.len() == 1 {
                rhs.metadata.axes.to_vec()
            } else {
                vec![rhs.metadata.axes[1].clone(), rhs.metadata.axes[0].clone()]
            };
            let order = if rhs.metadata.axes.len() == 1 {
                vec![0]
            } else {
                vec![1, 0]
            };
            let packed = device::frame_copy::<R>(context, &rhs, &packed_axes, &order, false)?;
            let result = device::native_buffer::<R>(&packed)?;
            let info = context.upload(i32::as_bytes(&[0]))?;
            let handle = self
                .handle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            unsafe {
                context.launch_cuda_access(
                    &[
                        BufferAccess::read(&self.factors, 0..self.factors.byte_len()),
                        BufferAccess::modify(&result, 0..result.byte_len()),
                        BufferAccess::overwrite(&info, 0..4),
                    ],
                    |addresses, stream| {
                        cudarc::cusolver::result::dn_set_stream(handle.value as _, stream as _)
                            .map_err(device::library_error)?;
                        R::solve(
                            handle.value,
                            n as i32,
                            columns as i32,
                            addresses[0],
                            addresses[1],
                            addresses[2],
                        )
                    },
                )?;
            }
            let bytes = context.read(&info)?;
            if i32::from_ne_bytes(bytes[..4].try_into().unwrap()) != 0 {
                return Err(failure(Error::new(
                    ErrorKind::Execution,
                    "Cholesky solve provider rejected the bound system",
                )));
            }
            let mut packed_metadata = rhs.metadata.clone();
            packed_metadata.axes = packed_axes.into();
            let packed = ResidentValue {
                metadata: packed_metadata,
                storage: packed,
            };
            let mut result_metadata = output.clone();
            result_metadata.storage = Storage::Dense;
            let result = ResidentValue {
                metadata: result_metadata,
                storage: device::frame_copy::<R>(context, &packed, &output.axes, &order, false)?,
            };
            device::check_finite::<R::Component>(
                context,
                &device::native_buffer::<R>(&result.storage)?,
                &output.axes,
                R::COMPLEX,
                "Cholesky solve",
            )?;
            let original_norm = if let Some(norm) = self.norm.get() {
                *norm
            } else {
                let norm = verification::norm::<R>(context, &self.original)?;
                let _ = self.norm.set(norm);
                norm
            };
            verification::solution::<R>(
                context,
                &self.original,
                &rhs,
                &result,
                Some(original_norm),
            )?;
            verification::destination::<R>(context, result.storage, output)
        })
    }
}
