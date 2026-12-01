//! Execution lifecycle supplied by our backend-independent compute crate.
pub use staged_compute::{
    ComputeEnvironment, CpuResources, DeviceId, ExecutionContext, ExecutionMode, ExecutionReport,
    ExecutionTarget,
};
