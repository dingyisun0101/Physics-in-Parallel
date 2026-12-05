use crate::{Error, GpuInfo, Phase, Result};

/// One initialized CUDA runtime, hidden behind our execution contracts.
pub(crate) struct Cuda {
    /// Original stable identity and discovery facts.
    pub(crate) info: GpuInfo,
    /// One lazy vendor stream shares CubeCL's primary context and admitted device.
    external: std::sync::Mutex<Option<super::external_stream::ExternalStream>>,
    /// CubeCL owns compilation, allocation pools, streams and device dispatch.
    pub(crate) client: cubecl::client::Client,
    /// Staged payload accounting, independent from host allocation accounting.
    pub(crate) memory: std::sync::Arc<crate::backend::Memory>,
}

impl Cuda {
    /// Serializes vendor calls and retains the stream until the device owner drops.
    pub(crate) fn with_external_stream<T>(
        &self,
        operation: impl FnOnce(usize) -> Result<T>,
    ) -> Result<T> {
        let mut stream = self
            .external
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if stream.is_none() {
            *stream = Some(super::external_stream::ExternalStream::new(
                self.info.ordinal,
            )?);
        }
        stream
            .as_ref()
            .expect("initialized vendor stream")
            .execute(operation)
    }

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
            external: std::sync::Mutex::new(None),
            client,
            memory: std::sync::Arc::new(crate::backend::Memory {
                used: std::sync::atomic::AtomicUsize::new(0),
                limit,
            }),
        })
    }
}
