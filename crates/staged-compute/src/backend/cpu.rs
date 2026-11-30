use cubecl::client::Client;
use cubecl_environment::stream::Stream;
use std::sync::OnceLock;

/// CubeCL client and stable logical stream for one execution context.
pub(crate) struct Cpu {
    /// Type-erased CubeCL runtime client, never a separate native worker pool.
    client: OnceLock<Client>,
    /// Validated device identity, without starting its runtime for host-only work.
    device: cubecl::Device,
    /// Identity remains stable when Workflow moves calls across OS threads.
    pub(crate) stream: Stream,
}

impl Cpu {
    /// Creates a CPU client through CubeCL's public device facade.
    pub(crate) fn new() -> crate::Result<Self> {
        let device = cubecl::Device::cpu()
            .map_err(|error| crate::Error::new(crate::Phase::Backend, error.to_string()))?;
        Ok(Self {
            client: OnceLock::new(),
            device,
            stream: Stream::new(),
        })
    }

    /// Initializes CubeCL only when a primitive requests backend services.
    pub(crate) fn client(&self) -> &Client {
        self.client.get_or_init(|| self.device.client())
    }
}
