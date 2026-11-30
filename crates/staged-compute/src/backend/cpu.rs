use cubecl::client::Client;
use cubecl_environment::stream::Stream;

/// CubeCL client and stable logical stream for one execution context.
pub(crate) struct Cpu {
    /// Type-erased CubeCL runtime client, never a separate native worker pool.
    pub(crate) client: Client,
    /// Identity remains stable when Workflow moves calls across OS threads.
    pub(crate) stream: Stream,
}

impl Cpu {
    /// Creates a CPU client through CubeCL's public device facade.
    pub(crate) fn new() -> crate::Result<Self> {
        let device = cubecl::Device::cpu()
            .map_err(|error| crate::Error::new(crate::Phase::Backend, error.to_string()))?;
        Ok(Self {
            client: device.client(),
            stream: Stream::new(),
        })
    }
}
