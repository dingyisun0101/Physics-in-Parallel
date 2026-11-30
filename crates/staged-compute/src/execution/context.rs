use crate::backend::Memory;
use crate::{Buffer, CpuResources, Error, KernelContext, Phase, ResourceLease, Result};
use std::cell::Cell;
#[cfg(feature = "cpu")]
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, atomic::Ordering};

/// Process-wide mutual exclusion for CubeCL's single CPU kernel arena.
/// This protects backend execution; it never chooses experiments or allocates
/// caller budgets. Workflow remains responsible for competing task admission.
static CPU_ARENA: Mutex<()> = Mutex::new(());

thread_local! {
    /// Prevents same-thread recursion from deadlocking the non-reentrant CPU arena.
    static IN_SCOPE: Cell<bool> = const { Cell::new(false) };
}

/// Restores scope-entry state on every return and unwind path.
struct ScopeEntry;
impl ScopeEntry {
    /// Rejects nested execution; nested work must be composed into the definition.
    fn enter() -> Result<Self> {
        if IN_SCOPE.with(|active| active.replace(true)) {
            return Err(Error::new(
                Phase::Execution,
                "nested execution scope; compose definitions instead",
            ));
        }
        Ok(Self)
    }
}
impl Drop for ScopeEntry {
    fn drop(&mut self) {
        IN_SCOPE.with(|active| active.set(false));
    }
}

/// Execution environment selected once and retained by prepared/live objects.
#[derive(Clone)]
pub struct Context {
    /// Shared runtime, immutable resource grant and accounting owner.
    pub(crate) inner: Arc<Inner>,
}

/// Shared lifetime of one backend context, including external admission ownership.
pub(crate) struct Inner {
    /// Granted capacity and optional buffer-byte limit.
    pub(crate) resources: CpuResources,
    /// Shared accounting retained independently by every allocated buffer.
    pub(crate) memory: Arc<Memory>,
    /// External admission guard retained until every context owner drops.
    pub(crate) _lease: Option<Arc<dyn ResourceLease>>,
    /// Optional real CPU implementation, absent in definition-only builds.
    #[cfg(feature = "cpu")]
    pub(crate) cpu: crate::backend::Cpu,
}

impl Context {
    /// Creates a standalone CPU context using the entire process-visible CPU set.
    ///
    /// The caller owns admission policy. No numerical operation runs here.
    /// Definition-only builds return an explicit feature-disabled error.
    pub fn cpu() -> Result<Self> {
        Self::cpu_with_resources(CpuResources::process()?, None)
    }

    /// Creates a context from a caller's exclusive CPU allocation and lifetime guard.
    ///
    /// Partial allocations are rejected rather than pretending Rayon can constrain
    /// CubeCL workers. The optional lease is retained by plans and live instances.
    pub fn cpu_with_resources(
        resources: CpuResources,
        lease: Option<Arc<dyn ResourceLease>>,
    ) -> Result<Self> {
        CpuResources::exclusive(resources.capacity())?;
        #[cfg(feature = "cpu")]
        {
            let memory = Arc::new(Memory {
                used: AtomicUsize::new(0),
                limit: resources.memory_limit(),
            });
            let cpu = crate::backend::Cpu::new()?;
            Ok(Self {
                inner: Arc::new(Inner {
                    resources,
                    memory,
                    _lease: lease,
                    cpu,
                }),
            })
        }
        #[cfg(not(feature = "cpu"))]
        {
            let _ = (resources, lease);
            Err(Error::new(
                Phase::Backend,
                "CPU execution requires the cpu feature",
            ))
        }
    }

    /// Returns the actual accepted CPU allocation, not a worker-thread count.
    pub fn resources(&self) -> &CpuResources {
        &self.inner.resources
    }

    /// Returns charged payload bytes of live staged resident buffer allocations.
    ///
    /// This excludes upstream allocation overhead, caches and host observations.
    pub fn resident_bytes(&self) -> usize {
        self.inner.memory.used.load(Ordering::Acquire)
    }

    /// Returns a process-local identity used only for buffer ownership validation.
    pub(crate) fn identity(&self) -> usize {
        // Every buffer retains this accounting allocation. Its address cannot
        // be reused while a buffer survives the context that created it.
        Arc::as_ptr(&self.inner.memory) as usize
    }

    /// Runs one bounded backend scope and drains pending work even after failure.
    ///
    /// All incoming and newly allocated buffers remain alive through checked
    /// completion. Panics become failures; cleanup never fabricates success.
    pub(crate) fn scope<T>(
        &self,
        phase: Phase,
        incoming: Vec<Buffer>,
        operation: impl FnOnce(&KernelContext<'_>) -> Result<T>,
    ) -> Result<T> {
        let _entry = ScopeEntry::enter()?;
        let _arena = CPU_ARENA
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let run = || {
            let context = KernelContext::new(self, incoming)?;
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(&context)))
                    .unwrap_or_else(|payload| {
                        let message = payload
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| payload.downcast_ref::<&str>().copied())
                            .unwrap_or("operation panicked");
                        Err(Error::new(phase, message))
                    });
            let completion = context.finish();
            match (result, completion) {
                (Ok(value), Ok(())) => Ok(value),
                (Err(error), Ok(())) => Err(error),
                (Ok(_), Err(error)) => Err(error),
                (Err(error), Err(cleanup)) => Err(Error::caused_by(phase, error)
                    .in_operation(format!("completion also failed: {cleanup}"))),
            }
        };
        #[cfg(feature = "cpu")]
        {
            self.inner.cpu.stream.enter(run)
        }
        #[cfg(not(feature = "cpu"))]
        {
            run()
        }
    }
}
