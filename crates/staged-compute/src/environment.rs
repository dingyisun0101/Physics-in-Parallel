//! Process-visible hardware and backend diagnostics, without resource admission.
#[cfg(feature = "cuda")]
mod cuda;
mod inspection;
mod report;

pub use report::{
    BackendDiagnostic, BackendStatus, ComputeEnvironment, CpuInfo, DeviceId, GpuInfo,
};
