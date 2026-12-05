//! Closed native field registry for the legacy cuSOLVER/cuBLAS scalar interfaces.
use crate::preparation::device::{NativeField, library_error};
use cudarc::{cublas::sys as blas, cusolver::sys as solver};
use staged_compute::Result;
pub(super) trait Field: NativeField {
    unsafe fn factor_workspace(handle: usize, n: i32, matrix: u64) -> Result<i32>;
    unsafe fn factor(
        handle: usize,
        n: i32,
        matrix: u64,
        workspace: u64,
        length: i32,
        status: u64,
    ) -> Result<()>;
    unsafe fn solve(
        handle: usize,
        n: i32,
        columns: i32,
        matrix: u64,
        rhs: u64,
        status: u64,
    ) -> Result<()>;
    unsafe fn triangular(
        handle: usize,
        n: i32,
        columns: i32,
        matrix: u64,
        rhs: u64,
        upper: bool,
    ) -> Result<()>;
}
macro_rules! native {
    ($r:ty,$workspace:ident,$factor:ident,$solve:ident,$triangular:ident) => {
        impl Field for $r {
            unsafe fn factor_workspace(handle: usize, n: i32, matrix: u64) -> Result<i32> {
                let mut length = 0;
                unsafe {
                    solver::$workspace(
                        handle as _,
                        solver::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                        n,
                        matrix as _,
                        n,
                        &mut length,
                    )
                }
                .result()
                .map_err(library_error)?;
                Ok(length)
            }
            unsafe fn factor(
                handle: usize,
                n: i32,
                matrix: u64,
                workspace: u64,
                length: i32,
                status: u64,
            ) -> Result<()> {
                unsafe {
                    solver::$factor(
                        handle as _,
                        solver::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                        n,
                        matrix as _,
                        n,
                        workspace as _,
                        length,
                        status as _,
                    )
                }
                .result()
                .map_err(library_error)
            }
            unsafe fn solve(
                handle: usize,
                n: i32,
                columns: i32,
                matrix: u64,
                rhs: u64,
                status: u64,
            ) -> Result<()> {
                unsafe {
                    solver::$solve(
                        handle as _,
                        solver::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                        n,
                        columns,
                        matrix as _,
                        n,
                        rhs as _,
                        n,
                        status as _,
                    )
                }
                .result()
                .map_err(library_error)
            }
            unsafe fn triangular(
                handle: usize,
                n: i32,
                columns: i32,
                matrix: u64,
                rhs: u64,
                upper: bool,
            ) -> Result<()> {
                let one = <$r as crate::preparation::KernelElement>::parse_literal("1")
                    .map_err(crate::preparation::kernel_failure)?;
                unsafe {
                    blas::$triangular(
                        handle as _,
                        blas::cublasSideMode_t::CUBLAS_SIDE_LEFT,
                        if upper {
                            blas::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER
                        } else {
                            blas::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER
                        },
                        blas::cublasOperation_t::CUBLAS_OP_N,
                        blas::cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
                        n,
                        columns,
                        (&one as *const $r).cast(),
                        matrix as _,
                        n,
                        rhs as _,
                        n,
                    )
                }
                .result()
                .map_err(library_error)
            }
        }
    };
}
native!(
    f32,
    cusolverDnSpotrf_bufferSize,
    cusolverDnSpotrf,
    cusolverDnSpotrs,
    cublasStrsm_v2
);
native!(
    f64,
    cusolverDnDpotrf_bufferSize,
    cusolverDnDpotrf,
    cusolverDnDpotrs,
    cublasDtrsm_v2
);
native!(
    crate::scalar::ComplexValue<f32>,
    cusolverDnCpotrf_bufferSize,
    cusolverDnCpotrf,
    cusolverDnCpotrs,
    cublasCtrsm_v2
);
native!(
    crate::scalar::ComplexValue<f64>,
    cusolverDnZpotrf_bufferSize,
    cusolverDnZpotrf,
    cusolverDnZpotrs,
    cublasZtrsm_v2
);
