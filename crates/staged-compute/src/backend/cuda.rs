use crate::{Error, GpuInfo, Phase, Result};

/// One initialized CUDA runtime, hidden behind our execution contracts.
pub(crate) struct Cuda {
    /// Original stable identity and discovery facts.
    pub(crate) info: GpuInfo,
    /// CubeCL owns compilation, allocation pools, streams and device dispatch.
    pub(crate) client: cubecl::client::Client,
    /// Staged payload accounting, independent from host allocation accounting.
    pub(crate) memory: std::sync::Arc<super::Memory>,
}

impl Cuda {
    /// Initializes the selected UUID's current ordinal before any model filling.
    pub(crate) fn new(info: GpuInfo, limit: Option<usize>) -> Result<Self> {
        let device = cubecl::Device::cuda(info.ordinal)
            .map_err(|error| Error::new(Phase::Backend, error.to_string()))?;
        let client = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| device.client()))
            .map_err(|payload| {
                let message = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("unrecognized panic payload");
                Error::new(
                    Phase::Backend,
                    format!("CUDA runtime initialization failed: {message}"),
                )
            })?;
        Ok(Self {
            info,
            client,
            memory: std::sync::Arc::new(super::Memory {
                used: std::sync::atomic::AtomicUsize::new(0),
                limit,
            }),
        })
    }
}
