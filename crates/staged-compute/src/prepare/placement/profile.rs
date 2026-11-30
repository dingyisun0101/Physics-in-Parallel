//! Conservative placement from owner-supplied implementation estimates.
use crate::{DeviceId, ExecutionTarget};
use std::time::Duration;

/// Kernel storage format, distinct from a mathematical owner's precision policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarFormat {
    /// Signed eight-bit integer.
    Int8,
    /// Signed sixteen-bit integer.
    Int16,
    /// Signed thirty-two-bit integer.
    Int32,
    /// Signed sixty-four-bit integer.
    Int64,
    /// Unsigned eight-bit integer.
    Uint8,
    /// Unsigned sixteen-bit integer.
    Uint16,
    /// Unsigned thirty-two-bit integer.
    Uint32,
    /// Unsigned sixty-four-bit integer.
    Uint64,
    /// IEEE binary32.
    Float32,
    /// IEEE binary64.
    Float64,
}

/// Backend-independent kernel capabilities exposed to implementation authors.
#[derive(Clone, Debug)]
pub struct DeviceCapabilities {
    /// Selected hardware identity.
    pub device: DeviceId,
    /// Supported kernel scalar formats; this does not describe throughput.
    pub scalar_formats: Vec<ScalarFormat>,
    /// Maximum units in one workgroup.
    pub max_workgroup_size: u32,
    /// Maximum shared bytes in one workgroup.
    pub max_shared_memory_bytes: usize,
}

/// A portable implementation's predicted complete cost for the planned region.
///
/// The implementation owner supplies measured/modelled costs and their provenance.
/// GPU cost must include launch, relevant cold compilation, transfers and expected
/// observations/reuse. Unknown costs use `ExecutionProfile::Cpu` conservatively.
#[derive(Clone, Debug)]
pub struct ImplementationEstimate {
    /// Complete estimated CPU duration.
    pub cpu: Duration,
    /// Complete estimated GPU duration, including crossings and startup when relevant.
    pub gpu: Duration,
    /// Conservative peak device payload needed by this implementation.
    pub gpu_memory_bytes: usize,
    /// Kernel formats required without implicit representation conversion.
    pub formats: Vec<ScalarFormat>,
    /// Human-readable provenance, recorded in the prepared plan.
    pub provenance: String,
}

/// Implementation-author declaration; end users do not select placement per object.
#[derive(Clone, Debug, Default)]
pub enum ExecutionProfile {
    /// Numerical work without a qualified GPU implementation or cost estimate.
    #[default]
    Cpu,
    /// Host control/materialization with no authoritative backend storage access.
    Control,
    /// One implementation controller valid on either backend under these estimates.
    Portable(ImplementationEstimate),
}

/// Explainable placement of one connected initialization/retained-state group.
#[derive(Clone, Debug)]
pub struct PlacementReport {
    /// Target fixed for this prepared group.
    pub target: ExecutionTarget,
    /// Reason for selecting or rejecting GPU execution.
    pub reason: String,
    /// Sum of the declared CPU estimates, when all numerical nodes are portable.
    pub estimated_cpu: Duration,
    /// Sum of declared GPU estimates, including owner-described crossings.
    pub estimated_gpu: Duration,
    /// Provenance of estimates used in this decision.
    pub estimate_sources: Vec<String>,
}
