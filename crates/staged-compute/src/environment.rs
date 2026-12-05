//! Process-visible hardware and backend diagnostics, without resource admission.
#[cfg(feature = "cuda")]
mod cuda;
mod inspection;
mod libraries;
pub use libraries::{CudaLibrary, CudaLibraryStatus};
mod report;

pub use report::{
    BackendDiagnostic, BackendStatus, ComputeEnvironment, CpuInfo, DeviceId, GpuInfo,
};
