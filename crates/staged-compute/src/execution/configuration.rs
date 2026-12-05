use crate::{
    BackendDiagnostic, BackendStatus, ComputeEnvironment, CpuResources, DeviceId, Error,
    ExecutionContext, Phase, ResourceLease, Result,
};
use std::sync::Arc;

/// Numerical placement policy, independent from a value's representation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExecutionMode {
    /// Use native CPU and CubeCL CPU implementations only.
    #[default]
    Cpu,
    /// Let preparation choose among admitted CPU and GPU implementations.
    Mixed,
}

/// Accepted configuration and live staged payload usage.
#[derive(Clone, Debug)]
pub struct ExecutionReport {
    /// Cumulative physical transfer and synchronization accounting.
    pub transfers: TransferReport,
    /// Actual backend launch callbacks, including checked vendor calls. Native
    /// Rust CPU loops are not backend launches; this never infers GPU work from mode.
    pub gpu_launches: u64,
    /// Requested placement policy.
    pub mode: ExecutionMode,
    /// Accepted process-visible CPU capacity.
    pub cpu_capacity: usize,
    /// Selected accelerator identity, if any.
    pub gpu: Option<DeviceId>,
    /// Reason mixed mode has no eligible accelerator.
    pub gpu_diagnostic: Option<BackendDiagnostic>,
    /// Charged live CPU payload, excluding upstream caches and snapshots.
    pub cpu_resident_bytes: usize,
    /// Charged live GPU payload, excluding upstream caches and driver overhead.
    pub gpu_resident_bytes: usize,
}

/// Actual CPU/GPU traffic; values are cumulative for this context.
#[derive(Clone, Debug, Default)]
pub struct TransferReport {
    /// Host-to-device copy count.
    pub uploads: u64,
    /// Host-to-device payload bytes.
    pub upload_bytes: u64,
    /// Device-to-host copy count.
    pub downloads: u64,
    /// Device-to-host payload bytes.
    pub download_bytes: u64,
    /// Host reads served by a current cached region.
    pub cache_hits: u64,
    /// Wall time spent establishing checked completion, in nanoseconds.
    pub synchronization_ns: u64,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct TransferMetrics {
    pub(super) gpu_launches: std::sync::atomic::AtomicU64,
    pub(super) uploads: std::sync::atomic::AtomicU64,
    pub(super) upload_bytes: std::sync::atomic::AtomicU64,
    pub(super) downloads: std::sync::atomic::AtomicU64,
    pub(super) download_bytes: std::sync::atomic::AtomicU64,
    pub(super) cache_hits: std::sync::atomic::AtomicU64,
    pub(super) synchronization_ns: std::sync::atomic::AtomicU64,
}

/// Optional execution settings; all defaults are local to the resulting context.
#[derive(Default)]
pub struct ExecutionContextBuilder {
    mode: ExecutionMode,
    cpu: Option<CpuResources>,
    lease: Option<Arc<dyn ResourceLease>>,
    gpu: Option<DeviceId>,
    gpu_memory_limit: Option<usize>,
    require_gpu: bool,
}

impl ExecutionContextBuilder {
    /// Selects CPU-only or mixed automatic placement.
    pub fn mode(mut self, mode: ExecutionMode) -> Self {
        self.mode = mode;
        self
    }
    /// Accepts caller-owned CPU admission; this does not establish exclusivity.
    pub fn cpu_resources(mut self, resources: CpuResources) -> Self {
        self.cpu = Some(resources);
        self
    }
    /// Retains caller-owned combined admission through every resident allocation.
    pub fn resource_lease(mut self, lease: Arc<dyn ResourceLease>) -> Self {
        self.lease = Some(lease);
        self
    }
    /// Restricts mixed execution to this stable GPU identity.
    pub fn gpu_device(mut self, device: DeviceId) -> Self {
        self.gpu = Some(device);
        self
    }
    /// Limits charged device payload; upstream caches and overhead are excluded.
    pub fn gpu_memory_limit_bytes(mut self, bytes: usize) -> Self {
        self.gpu_memory_limit = Some(bytes);
        self
    }
    /// Requires an initialized accelerator; individual operations may still use CPU.
    pub fn require_gpu(mut self) -> Self {
        self.require_gpu = true;
        self
    }

    /// Initializes eligible runtimes, without filling or executing a model.
    pub fn build(self) -> Result<ExecutionContext> {
        if self.mode == ExecutionMode::Cpu
            && (self.gpu.is_some() || self.require_gpu || self.gpu_memory_limit.is_some())
        {
            return Err(Error::new(
                Phase::Resource,
                "GPU settings require mixed execution",
            ));
        }
        if self.gpu == Some(DeviceId::Cpu) {
            return Err(Error::new(
                Phase::Resource,
                "gpu_device requires a GPU identity",
            ));
        }
        if self.gpu_memory_limit == Some(0) {
            return Err(Error::new(
                Phase::Resource,
                "GPU payload budget must be positive",
            ));
        }
        let resources = match self.cpu {
            Some(resources) => resources,
            None => CpuResources::process()?,
        };
        let mut context = ExecutionContext::cpu_with_resources(resources, self.lease)?;
        if self.mode == ExecutionMode::Cpu {
            return Ok(context);
        }
        let environment = ComputeEnvironment::inspect();
        let candidates = environment
            .gpus
            .into_iter()
            .filter(|gpu| self.gpu.as_ref().is_none_or(|id| *id == gpu.id))
            .collect::<Vec<_>>();
        let diagnostic = match environment.cuda {
            BackendStatus::Detected => Some(
                self.gpu
                    .map(BackendDiagnostic::RequestedDeviceUnavailable)
                    .unwrap_or(BackendDiagnostic::NoDevice),
            ),
            BackendStatus::Unavailable(reason) => Some(reason),
        };
        let inner = Arc::get_mut(&mut context.inner).expect("new context has one owner");
        inner.mode = self.mode;
        #[cfg(feature = "cuda")]
        let diagnostic = {
            let mut failures = Vec::new();
            for info in candidates {
                let identity = info.id.to_string();
                match crate::backend::Cuda::new(info, self.gpu_memory_limit) {
                    Ok(gpu) => {
                        inner.gpu = Some(Arc::new(gpu));
                        break;
                    }
                    Err(error) => failures.push(format!("{identity}: {error}")),
                }
            }
            if inner.gpu.is_some() {
                None
            } else if failures.is_empty() {
                diagnostic
            } else {
                Some(BackendDiagnostic::InitializationFailure(
                    failures.join("; "),
                ))
            }
        };
        #[cfg(not(feature = "cuda"))]
        let _ = candidates;
        if self.require_gpu && diagnostic.is_some() {
            return Err(Error::new(
                Phase::Backend,
                format!("required GPU unavailable: {diagnostic:?}"),
            ));
        }
        inner.gpu_diagnostic = diagnostic;
        Ok(context)
    }
}

impl ExecutionContext {
    /// Starts optional local configuration without inspecting hardware.
    pub fn builder() -> ExecutionContextBuilder {
        ExecutionContextBuilder::default()
    }
    /// Creates a standalone CPU/GPU context with automatic placement and CPU fallback.
    pub fn mixed() -> Result<Self> {
        Self::builder().mode(ExecutionMode::Mixed).build()
    }
    /// Reports accepted resources and fallback reasons, without executing work.
    pub fn report(&self) -> ExecutionReport {
        #[cfg(feature = "cuda")]
        let (gpu, gpu_resident_bytes) = self
            .inner
            .gpu
            .as_ref()
            .map(|gpu| {
                (
                    Some(gpu.info.id.clone()),
                    gpu.memory.used.load(std::sync::atomic::Ordering::Acquire),
                )
            })
            .unwrap_or((None, 0));
        #[cfg(not(feature = "cuda"))]
        let (gpu, gpu_resident_bytes) = (None, 0);
        ExecutionReport {
            #[cfg(feature = "cuda")]
            gpu_launches: self
                .inner
                .metrics
                .gpu_launches
                .load(std::sync::atomic::Ordering::Relaxed),
            #[cfg(not(feature = "cuda"))]
            gpu_launches: 0,
            #[cfg(not(feature = "cuda"))]
            transfers: TransferReport::default(),
            #[cfg(feature = "cuda")]
            transfers: {
                use std::sync::atomic::Ordering::Relaxed;
                let metrics = &self.inner.metrics;
                TransferReport {
                    uploads: metrics.uploads.load(Relaxed),
                    upload_bytes: metrics.upload_bytes.load(Relaxed),
                    downloads: metrics.downloads.load(Relaxed),
                    download_bytes: metrics.download_bytes.load(Relaxed),
                    cache_hits: metrics.cache_hits.load(Relaxed),
                    synchronization_ns: metrics.synchronization_ns.load(Relaxed),
                }
            },
            mode: self.inner.mode,
            cpu_capacity: self.resources().capacity(),
            gpu,
            gpu_diagnostic: self.inner.gpu_diagnostic.clone(),
            cpu_resident_bytes: self
                .inner
                .memory
                .used
                .load(std::sync::atomic::Ordering::Acquire),
            gpu_resident_bytes,
        }
    }
}
