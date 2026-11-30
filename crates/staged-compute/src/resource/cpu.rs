use crate::{Error, Phase, Result};

/// Lifetime owner of a caller's granted execution resources.
///
/// Implementors keep admission active until their final owner is dropped.
/// This is a lifetime contract, not a scheduler or an assertion of OS isolation.
pub trait ResourceLease: Send + Sync + 'static {}

/// An exclusive allocation of the CPU set visible to this process.
///
/// CubeCL 0.11.4 uses that whole set and can spawn additional barrier workers.
/// `capacity` describes CPU capacity, never an OS-thread limit. The caller must
/// exclude competing numerical allocations for the lease's lifetime.
#[derive(Clone, Debug)]
pub struct CpuResources {
    /// Capacity reserved by the external resource authority.
    capacity: usize,
    /// Optional maximum accounted payload bytes in live staged buffers.
    memory_bytes: Option<usize>,
}

impl CpuResources {
    /// Declares ownership of the process-visible CPU set for standalone execution.
    pub fn process() -> Result<Self> {
        let capacity = std::thread::available_parallelism()
            .map_err(|error| Error::caused_by(Phase::Resource, error))?
            .get();
        Ok(Self {
            capacity,
            memory_bytes: None,
        })
    }

    /// Accepts a caller-granted exclusive capacity and rejects a partial CPU set.
    ///
    /// This does not establish exclusivity: the caller's lease owns that policy.
    pub fn exclusive(capacity: usize) -> Result<Self> {
        let available = Self::process()?;
        if capacity != available.capacity {
            return Err(Error::new(
                Phase::Resource,
                format!(
                    "CubeCL CPU requires the whole visible CPU set ({}); allocation {capacity} cannot be enforced",
                    available.capacity
                ),
            ));
        }
        Ok(available)
    }

    /// Limits accounted payload bytes of live staged buffer allocations.
    ///
    /// Empty raw buffers are charged one byte. Upstream allocation alignment,
    /// cached capacity, host snapshots, compiler memory and worker stacks are
    /// outside this budget; it is not a bound on process memory usage.
    pub fn with_memory_limit(mut self, bytes: usize) -> Self {
        self.memory_bytes = Some(bytes);
        self
    }

    /// Returns reserved CPU capacity, independently of backend worker count.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the optional staged resident-buffer limit.
    pub fn memory_limit(&self) -> Option<usize> {
        self.memory_bytes
    }
}
