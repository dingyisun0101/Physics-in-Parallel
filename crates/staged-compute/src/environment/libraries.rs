//! Optional CUDA numerical libraries are capabilities, never implicit dependencies on CPU.
use crate::ExecutionContext;
/// Established optional numerical provider, hidden behind our mathematical APIs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaLibrary {
    /// Dense BLAS products and actions.
    Blas,
    /// Dense decompositions and system solutions.
    Solver,
    /// Real and complex discrete Fourier transforms.
    Fourier,
    /// Compressed sparse linear algebra.
    Sparse,
}
/// Availability of one optional runtime in the current process's loader environment.
#[derive(Clone, Debug)]
pub struct CudaLibraryStatus {
    /// Numerical provider family.
    pub library: CudaLibrary,
    /// Whether its native runtime library can be loaded.
    pub available: bool,
    /// Stable native library name, useful when configuring the environment.
    pub name: &'static str,
}
impl ExecutionContext {
    /// The execution path reads cached capability flags without allocating a report.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_library_available(&self, library: CudaLibrary) -> bool {
        self.inner.gpu.is_some()
            && availability()[match library {
                CudaLibrary::Blas => 0,
                CudaLibrary::Solver => 1,
                CudaLibrary::Fourier => 2,
                CudaLibrary::Sparse => 3,
            }]
    }
    /// Inspects optional numerical runtimes only when a GPU is already admitted.
    /// CPU contexts return an empty list and never load any CUDA library.
    /// Availability does not imply every operation/format has a qualified provider.
    pub fn cuda_libraries(&self) -> Vec<CudaLibraryStatus> {
        #[cfg(feature = "cuda")]
        if self.inner.gpu.is_some() {
            let flags = availability();
            return [
                (CudaLibrary::Blas, "cuBLAS"),
                (CudaLibrary::Solver, "cuSOLVER"),
                (CudaLibrary::Fourier, "cuFFT"),
                (CudaLibrary::Sparse, "cuSPARSE"),
            ]
            .into_iter()
            .zip(flags)
            .map(|((library, name), available)| CudaLibraryStatus {
                library,
                name,
                available: *available,
            })
            .collect();
        }
        Vec::new()
    }
}

/// One process-level probe shared by diagnostic reports and allocation-free dispatch.
#[cfg(feature = "cuda")]
fn availability() -> &'static [bool; 4] {
    static AVAILABLE: std::sync::OnceLock<[bool; 4]> = std::sync::OnceLock::new();
    AVAILABLE.get_or_init(|| {
        // SAFETY: these probes only open/close the native dynamic libraries;
        // no symbols are called and no device address is accessed.
        unsafe {
            [
                cudarc::cublas::sys::is_culib_present(),
                cudarc::cusolver::sys::is_culib_present(),
                cudarc::cufft::sys::is_culib_present(),
                cudarc::cusparse::sys::is_culib_present(),
            ]
        }
    })
}
