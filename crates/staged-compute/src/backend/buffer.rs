use crate::ResourceLease;
#[cfg(feature = "cpu")]
use crate::{Error, Phase, Result};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Shared payload-byte accounting for live staged-owned buffer allocations.
pub(crate) struct Memory {
    /// Current allocated bytes; decremented when the last buffer alias drops.
    pub(crate) used: AtomicUsize,
    /// Caller-specified buffer budget, excluding upstream caches and stacks.
    #[cfg(feature = "cpu")]
    pub(crate) limit: Option<usize>,
}

impl Memory {
    /// Reserves bytes transactionally, rejecting budget exhaustion and overflow.
    #[cfg(feature = "cpu")]
    pub(crate) fn reserve(self: &Arc<Self>, bytes: usize) -> Result<Reservation> {
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes)
                    .filter(|next| self.limit.is_none_or(|limit| *next <= limit))
            })
            .map(|_| Reservation {
                memory: Arc::clone(self),
                bytes,
            })
            .map_err(|_| Error::new(Phase::Resource, "resident buffer budget exceeded"))
    }
}

/// Transactional allocation accounting, including unwinding before handle creation.
pub(crate) struct Reservation {
    /// Shared accounting owner.
    memory: Arc<Memory>,
    /// Bytes charged once for all aliases of this allocation.
    bytes: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.memory.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// One allocation and its accounting lifetime, shared by aliases within an instance.
pub(crate) struct BufferInner {
    /// Backend context identity; prevents cross-context buffer submission.
    pub(crate) owner: usize,
    /// Keeps the context identity alive even when the primary reservation is on GPU.
    #[cfg(feature = "cuda")]
    pub(crate) _owner: Arc<Memory>,
    /// Logical allocation size in bytes.
    pub(crate) bytes: usize,
    /// Accounting owner retained through every buffer alias.
    pub(crate) _reservation: Reservation,
    /// CubeCL allocation; no mandatory backend types in definition-only builds.
    #[cfg(feature = "cpu")]
    pub(crate) handle: cubecl::server::Handle,
    /// Primary physical allocation; logical identity never changes during copying.
    #[cfg(feature = "cpu")]
    pub(crate) home: crate::ExecutionTarget,
    /// Present only for contexts with an eligible accelerator; CPU fast paths skip it.
    #[cfg(feature = "cuda")]
    pub(crate) coherence: Option<std::sync::Mutex<super::coherence::Residency>>,
    /// Admission stays active even if a primitive retains a buffer past its plan.
    pub(crate) _lease: Option<Arc<dyn ResourceLease>>,
}

/// Opaque resident storage used by primitive operation implementations.
///
/// Cloning aliases the same allocation; it is **not** an independent snapshot.
/// Independent launches allocate their own state. Use instance observation for
/// an owned host snapshot. Raw CubeCL handles are exposed only inside a scoped,
/// unsafe kernel-launch callback.
#[derive(Clone)]
pub struct Buffer {
    /// Shared allocation, context and accounting ownership.
    pub(crate) inner: Arc<BufferInner>,
}

impl Buffer {
    /// Returns the logical allocation length in bytes.
    pub fn byte_len(&self) -> usize {
        self.inner.bytes
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("bytes", &self.byte_len())
            .finish_non_exhaustive()
    }
}
