use std::fmt;

/// Stable identity of a process-accessible numerical device.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DeviceId {
    /// The process-visible CPU set.
    Cpu,
    /// CUDA UUID, independent of the device's current enumeration ordinal.
    Cuda([u8; 16]),
}

impl fmt::Display for DeviceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => formatter.write_str("cpu"),
            Self::Cuda(uuid) => {
                formatter.write_str("cuda:")?;
                for byte in uuid {
                    write!(formatter, "{byte:02x}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::str::FromStr for DeviceId {
    type Err = crate::Error;
    /// Parses our stable identity encoding; process-local numeric ordinals are rejected.
    fn from_str(text: &str) -> crate::Result<Self> {
        if text == "cpu" {
            return Ok(Self::Cpu);
        }
        let hex = text
            .strip_prefix("cuda:")
            .filter(|hex| hex.len() == 32 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .ok_or_else(|| {
                crate::Error::new(
                    crate::Phase::Resource,
                    "expected cpu or cuda:<32 hexadecimal UUID digits>",
                )
            })?;
        let mut uuid = [0_u8; 16];
        for (index, byte) in uuid.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16)
                .expect("validated ASCII hexadecimal");
        }
        Ok(Self::Cuda(uuid))
    }
}

/// Stage-specific reason that an optional backend cannot be selected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BackendDiagnostic {
    /// This application did not include the backend feature.
    NotBuilt,
    /// The dynamic driver library cannot be loaded.
    DriverUnavailable,
    /// Driver initialization or querying failed; original diagnostic retained.
    DriverFailure(String),
    /// No device is visible to this process.
    NoDevice,
    /// Discovery succeeded but the explicitly requested stable identity was absent.
    RequestedDeviceUnavailable(DeviceId),
    /// Device runtime initialization failed.
    InitializationFailure(String),
}

/// Discovery outcome; detection alone does not establish kernel execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BackendStatus {
    /// Backend support and process-visible devices were detected.
    Detected,
    /// An expected absence or a preserved discovery failure.
    Unavailable(BackendDiagnostic),
}

/// CPU facts visible to this process, not a grant or physical-core count.
#[derive(Clone, Debug)]
pub struct CpuInfo {
    /// Target architecture of this application.
    pub architecture: &'static str,
    /// Available logical capacity under process restrictions, if query succeeded.
    pub capacity: Option<usize>,
    /// Whether the CPU execution backend was included in this application.
    pub backend_built: bool,
    /// Preserved error from the process-capacity query, if any.
    pub diagnostic: Option<String>,
}

/// GPU facts obtained without allocating numerical state or launching a kernel.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    /// Stable physical or partition identity returned by the driver.
    pub id: DeviceId,
    /// Human-readable hardware name.
    pub name: String,
    /// Total device memory; not available capacity or an admission promise.
    pub memory_bytes: usize,
    /// CUDA compute capability major and minor numbers.
    pub compute_capability: (u32, u32),
    /// CUDA driver API version, distinct from an installed toolkit version.
    pub driver_api_version: i32,
    /// Current process-local ordinal, used only inside the adapter.
    #[cfg(feature = "cuda")]
    pub(crate) ordinal: usize,
}

impl GpuInfo {
    /// Copies the stable identity for explicit context configuration.
    pub fn id(&self) -> DeviceId {
        self.id.clone()
    }
}

/// A partial hardware inventory; an unavailable GPU never hides CPU information.
#[derive(Clone, Debug)]
pub struct ComputeEnvironment {
    /// CPU capacity and build support.
    pub cpu: CpuInfo,
    /// CUDA discovery status, including disabled-build diagnostics.
    pub cuda: BackendStatus,
    /// Devices visible to this process, respecting driver visibility policy.
    pub gpus: Vec<GpuInfo>,
}

impl fmt::Display for ComputeEnvironment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "CPU: {} capacity={:?} backend_built={}",
            self.cpu.architecture, self.cpu.capacity, self.cpu.backend_built
        )?;
        writeln!(formatter, "CUDA discovery: {:?}", self.cuda)?;
        for gpu in &self.gpus {
            writeln!(
                formatter,
                "{}: {} memory_bytes={} compute_capability={}.{} driver_api={}",
                gpu.id,
                gpu.name,
                gpu.memory_bytes,
                gpu.compute_capability.0,
                gpu.compute_capability.1,
                gpu.driver_api_version
            )?;
        }
        Ok(())
    }
}
