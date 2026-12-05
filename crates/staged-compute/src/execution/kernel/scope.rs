#[cfg(feature = "cpu")]
use crate::backend::BufferInner;
use crate::{Buffer, Error, ExecutionContext, ExecutionTarget, Phase, Result};
use std::cell::{Cell, RefCell};
#[cfg(feature = "cpu")]
use std::sync::Arc;
#[cfg(feature = "cpu")]
use std::sync::{Mutex, MutexGuard};

/// Serializes access to CubeCL's CPU arena without serializing unrelated host work.
/// Admission and experiment dispatch remain the caller's responsibility.
#[cfg(feature = "cpu")]
static CPU_ARENA: Mutex<()> = Mutex::new(());

/// Scoped storage and launch services for a primitive operation implementation.
///
/// Ordinary mathematical users never handle buffers or raw clients. This context
/// exists only during checked initialization, transition or observation calls.
pub struct KernelContext<'a> {
    /// Resource-authorized backend owner.
    pub(super) context: &'a ExecutionContext,
    /// Selected execution family; nested host access restores it on every exit.
    pub(super) target: Cell<ExecutionTarget>,
    /// Allocations kept alive until completion, including partial failed output.
    pub(super) pending: RefCell<Vec<Buffer>>,
    /// Written aliases are invalidated if the enclosing operation fails later.
    #[cfg(feature = "cuda")]
    pub(super) writes: RefCell<Vec<std::sync::Weak<BufferInner>>>,
    /// A bufferless kernel still requires checked completion, including on panic.
    pub(super) launched: Cell<u8>,
    /// Acquired at first backend access and retained through completion/drop.
    #[cfg(feature = "cpu")]
    pub(super) arena: RefCell<Option<MutexGuard<'static, ()>>>,
}

impl<'a> KernelContext<'a> {
    /// Completes submitted work before releasing scope-retained buffer references.
    /// Live values keep their buffers; weak write tracking still invalidates live
    /// writable aliases if a later operation in this scope fails.
    pub fn complete_pending(&self) -> Result<()> {
        // Native host work has nothing to synchronize or release. Keep this
        // frequent graph-boundary check outside the larger completion routine.
        if self.launched.get() == 0 && self.pending.borrow().is_empty() {
            return Ok(());
        }
        self.finish()?;
        self.pending.borrow_mut().clear();
        self.launched.set(0);
        Ok(())
    }
    /// Creates a scope over caller-retained authoritative inputs.
    pub(crate) fn new(
        context: &'a ExecutionContext,
        pending: Vec<Buffer>,
        target: ExecutionTarget,
    ) -> Result<Self> {
        let scope = Self {
            context,
            target: Cell::new(target),
            pending: RefCell::new(pending),
            #[cfg(feature = "cuda")]
            writes: RefCell::new(Vec::new()),
            launched: Cell::new(0),
            #[cfg(feature = "cpu")]
            arena: RefCell::new(None),
        };
        for buffer in scope.pending.borrow().iter() {
            scope.validate(buffer)?;
        }
        Ok(scope)
    }

    /// Acquires the shared backend arena once; pure CPU-owned work needs no arena.
    #[cfg(feature = "cpu")]
    pub(super) fn require_arena(&self) {
        let mut arena = self.arena.borrow_mut();
        if arena.is_none() {
            *arena = Some(
                CPU_ARENA
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
        }
    }

    /// Rejects cross-context buffers before an unsafe backend submission.
    pub(super) fn validate(&self, buffer: &Buffer) -> Result<()> {
        if buffer.inner.owner != self.context.identity() {
            return Err(Error::new(
                Phase::Execution,
                "buffer belongs to another context",
            ));
        }
        Ok(())
    }

    /// Validates and retains output ownership before it can cross a scope boundary.
    pub(crate) fn retain(&self, buffers: Vec<Buffer>) -> Result<()> {
        for buffer in &buffers {
            self.validate(buffer)?;
        }
        self.pending.borrow_mut().extend(buffers);
        Ok(())
    }

    /// Allocates byte-addressed storage under the caller's resident-buffer budget.
    pub fn allocate(&self, bytes: usize) -> Result<Buffer> {
        self.create(bytes, None)
    }

    /// Materializes supplied bytes into backend-owned storage automatically.
    pub fn upload(&self, bytes: &[u8]) -> Result<Buffer> {
        self.create(bytes.len(), Some(bytes))
    }

    /// Creates and tracks an allocation; partial work remains owned through sync.
    fn create(&self, bytes: usize, data: Option<&[u8]>) -> Result<Buffer> {
        #[cfg(feature = "cpu")]
        {
            let target = self.target.get();
            let reservation = self.memory_for(target)?.reserve(bytes.max(1))?;
            let client = self.client_for(target)?;
            let handle = match data {
                _ if bytes == 0 => client.empty(1),
                Some(data) => client.create_from_slice(data),
                None => client.empty(bytes),
            };
            let buffer = Buffer {
                inner: Arc::new(BufferInner {
                    owner: self.context.identity(),
                    #[cfg(feature = "cuda")]
                    _owner: Arc::clone(&self.context.inner.memory),
                    bytes,
                    _reservation: reservation,
                    home: target,
                    #[cfg(feature = "cuda")]
                    coherence: self.context.inner.gpu.as_ref().map(|_| {
                        Mutex::new(crate::backend::coherence::Residency::new(
                            target,
                            handle.clone(),
                            bytes,
                            data.is_some(),
                        ))
                    }),
                    handle,
                    _lease: self.context.inner._lease.clone(),
                }),
            };
            self.pending.borrow_mut().push(buffer.clone());
            if data.is_some() && target == ExecutionTarget::Gpu {
                self.record_transfer(ExecutionTarget::Cpu, bytes);
            }
            Ok(buffer)
        }
        #[cfg(not(feature = "cpu"))]
        {
            let _ = (bytes, data);
            Err(Error::new(Phase::Backend, "CPU feature is disabled"))
        }
    }

    /// Reads a resident value at an explicit observation/materialization boundary.
    pub fn read(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        self.read_range(buffer, 0..buffer.byte_len())
    }

    /// Reads an owned host snapshot of one checked byte range automatically.
    pub fn read_range(&self, buffer: &Buffer, range: std::ops::Range<usize>) -> Result<Vec<u8>> {
        self.validate(buffer)?;
        Self::validate_range(buffer, &range)?;
        if range.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cpu")]
        {
            #[cfg(feature = "cuda")]
            if let Some(coherence) = &buffer.inner.coherence {
                return coherence
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .read(self, buffer, range);
            }
            self.client_for(ExecutionTarget::Cpu)?
                .read_one(Self::slice(buffer, range))
                .map(|bytes| bytes.to_vec())
                .map_err(|error| Error::caused_by(Phase::Observation, error))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Err(Error::new(Phase::Backend, "CPU feature is disabled"))
        }
    }

    /// Invokes a CubeCL kernel against validated, retained buffers.
    ///
    /// # Safety
    ///
    /// The callback must satisfy the generated kernel's shape, type, bounds and
    /// aliasing requirements. It must declare every accessed input/output here,
    /// allocate only through this context, and never retain the client/handles or
    /// submit work after returning. These are trusted primitive-author contracts,
    /// not a security boundary against malicious Rust implementations.
    #[cfg(feature = "cpu")]
    pub unsafe fn launch(
        &self,
        inputs: &[&Buffer],
        outputs: &[&Buffer],
        launch: impl FnOnce(
            &cubecl::client::Client,
            &[cubecl::server::Handle],
            &[cubecl::server::Handle],
        ) -> Result<()>,
    ) -> Result<()> {
        for buffer in inputs.iter().chain(outputs) {
            self.validate(buffer)?;
        }
        self.pending
            .borrow_mut()
            .extend(inputs.iter().chain(outputs).map(|buffer| (*buffer).clone()));
        let target = self.target.get();
        let input_handles = inputs
            .iter()
            .map(|buffer| self.acquire(buffer, target, true))
            .collect::<Result<Vec<_>>>()?;
        let output_handles = outputs
            .iter()
            .map(|buffer| {
                #[cfg(feature = "cuda")]
                let preserve = buffer.inner.coherence.as_ref().is_some_and(|coherence| {
                    coherence
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .initialized()
                });
                #[cfg(not(feature = "cuda"))]
                let preserve = false;
                self.acquire(buffer, target, preserve)
            })
            .collect::<Result<Vec<_>>>()?;
        // Set before invoking user code so unwinding cannot skip its completion.
        self.launched
            .set(self.launched.get() | if target == ExecutionTarget::Gpu { 2 } else { 1 });
        for buffer in outputs {
            self.written(buffer, target, 0..buffer.byte_len());
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            launch(self.client_for(target)?, &input_handles, &output_handles)
        }));
        match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => {
                for buffer in outputs {
                    self.fail(buffer);
                }
                Err(error)
            }
            Err(payload) => {
                for buffer in outputs {
                    self.fail(buffer);
                }
                std::panic::resume_unwind(payload)
            }
        }
    }

    /// Waits for work and checks each retained buffer without reading its contents.
    pub(crate) fn finish(&self) -> Result<()> {
        let pending = self.pending.borrow();
        for buffer in pending.iter() {
            self.validate(buffer)?;
        }
        // A host-only scope has submitted nothing to CubeCL. Entering its device
        // thread only to flush an empty stream adds an unrelated launch floor.
        if pending.is_empty() && self.launched.get() == 0 {
            return Ok(());
        }
        #[cfg(feature = "cpu")]
        {
            #[cfg(feature = "cuda")]
            if self.context.inner.gpu.is_some() {
                let started = std::time::Instant::now();
                let mut handles = [Vec::new(), Vec::new()];
                for buffer in pending.iter() {
                    if let Some(coherence) = &buffer.inner.coherence {
                        for (target, handle) in coherence
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .handles()
                        {
                            handles[usize::from(target == ExecutionTarget::Gpu)].push(handle);
                        }
                    }
                }
                let mut failure = None;
                for (index, target) in [ExecutionTarget::Cpu, ExecutionTarget::Gpu]
                    .into_iter()
                    .enumerate()
                {
                    if handles[index].is_empty() && self.launched.get() & (1 << index) == 0 {
                        continue;
                    }
                    let result = cubecl_environment::future::block_on(
                        self.client_for(target)?.sync_buffers(handles[index].iter()),
                    );
                    if let Err(error) = result {
                        failure = Some(Error::caused_by(Phase::Backend, error));
                    }
                }
                self.context.inner.metrics.synchronization_ns.fetch_add(
                    started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                if let Some(error) = failure {
                    for buffer in pending.iter() {
                        self.fail(buffer);
                    }
                    return Err(error);
                }
                return Ok(());
            }
            cubecl_environment::future::block_on(
                self.client_for(ExecutionTarget::Cpu)?
                    .sync_buffers(pending.iter().map(|buffer| &buffer.inner.handle)),
            )
            .map_err(|error| Error::caused_by(Phase::Backend, error))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Ok(())
        }
    }
}
