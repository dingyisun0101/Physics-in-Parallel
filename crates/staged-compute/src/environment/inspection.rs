#[cfg(not(feature = "cuda"))]
use super::{BackendDiagnostic, BackendStatus};
use super::{ComputeEnvironment, CpuInfo};

impl ComputeEnvironment {
    /// Inspects this build and process-visible hardware without numerical work.
    ///
    /// Driver querying may initialize its discovery interface. This does not
    /// acquire resources, allocate scientific storage or prove kernel execution.
    pub fn inspect() -> Self {
        let capacity = std::thread::available_parallelism();
        let cpu = CpuInfo {
            architecture: std::env::consts::ARCH,
            capacity: capacity.as_ref().ok().map(|count| count.get()),
            backend_built: cfg!(feature = "cpu"),
            diagnostic: capacity.err().map(|error| error.to_string()),
        };
        #[cfg(feature = "cuda")]
        let (cuda, gpus) = super::cuda::inspect();
        #[cfg(not(feature = "cuda"))]
        let (cuda, gpus) = (
            BackendStatus::Unavailable(BackendDiagnostic::NotBuilt),
            Vec::new(),
        );
        Self { cpu, cuda, gpus }
    }
}
