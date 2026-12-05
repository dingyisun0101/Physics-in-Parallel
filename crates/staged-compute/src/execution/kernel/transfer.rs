use crate::{Buffer, Error, ExecutionTarget, KernelContext, Phase, Result};
use std::cell::Cell;
use std::ops::Range;
#[cfg(feature = "cpu")]
use std::sync::Arc;

impl KernelContext<'_> {
    /// Selects a primitive implementation using this scope's admitted environment.
    /// It performs no transfer and does not change the current operation target.
    pub fn placement_for(&self, profile: crate::ExecutionProfile) -> crate::PlacementReport {
        self.context.placement_for(profile)
    }
    /// Reports hardware formats admitted by this environment, without initializing a device.
    pub fn gpu_capabilities(&self) -> Option<crate::DeviceCapabilities> {
        self.context.gpu_capabilities()
    }
    /// Returns the admitted device payload limit without constructing diagnostics.
    /// `None` denotes no GPU; `Some(0)` denotes a zero-byte payload limit.
    pub fn gpu_payload_limit(&self) -> Option<usize> {
        self.context.gpu_payload_limit()
    }
    /// Tests whether the complete logical buffer has a current replica on a target.
    /// The result is an observation of residency, not a request to move data.
    pub fn buffer_is_resident(&self, buffer: &Buffer, target: ExecutionTarget) -> Result<bool> {
        self.validate(buffer)?;
        #[cfg(feature = "cuda")]
        if let Some(coherence) = &buffer.inner.coherence {
            return Ok(coherence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .current(target, buffer.byte_len()));
        }
        #[cfg(feature = "cpu")]
        return Ok(buffer.inner.home == target);
        #[cfg(not(feature = "cpu"))]
        {
            let _ = target;
            Ok(false)
        }
    }

    /// Runs an implementation on its prepared target within the existing scope.
    /// Admission, streams, coherence and completion remain owned by this context.
    pub fn on_target<T>(
        &self,
        target: ExecutionTarget,
        operation: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<T> {
        if target == ExecutionTarget::Gpu {
            #[cfg(feature = "cpu")]
            self.client_for(target)?;
            #[cfg(not(feature = "cpu"))]
            return Err(Error::new(Phase::Backend, "GPU backend is unavailable"));
        }
        struct Restore<'a>(&'a Cell<ExecutionTarget>, ExecutionTarget);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let restore = Restore(&self.target, self.target.replace(target));
        let result = operation(self);
        drop(restore);
        result
    }
    /// Returns the target bound for this operation controller.
    pub fn target(&self) -> ExecutionTarget {
        self.target.get()
    }

    /// Runs a declared host-only suboperation while retaining coherent storage.
    /// Scoped numerical data must be accessed through this context's services.
    pub fn on_cpu<T>(&self, operation: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        struct Restore<'a>(&'a Cell<ExecutionTarget>, ExecutionTarget);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let restore = Restore(&self.target, self.target.replace(ExecutionTarget::Cpu));
        let result = operation(self);
        drop(restore);
        result
    }

    /// Overwrites a checked byte region on the CPU without reading old contents.
    /// Later consumers receive only the newly invalidated regions automatically.
    pub fn write_range(&self, buffer: &Buffer, offset: usize, bytes: &[u8]) -> Result<()> {
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| Error::new(Phase::Execution, "write range overflow"))?;
        let range = offset..end;
        self.validate(buffer)?;
        Self::validate_range(buffer, &range)?;
        if bytes.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "cpu")]
        {
            self.pending.borrow_mut().push(buffer.clone());
            #[cfg(feature = "cuda")]
            let handle = if let Some(coherence) = &buffer.inner.coherence {
                coherence
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .acquire(self, buffer, ExecutionTarget::Cpu, range.clone(), false)?
            } else {
                Self::slice(buffer, range.clone())
            };
            #[cfg(not(feature = "cuda"))]
            let handle = Self::slice(buffer, range.clone());
            self.client_for(ExecutionTarget::Cpu)?.write(
                &handle,
                cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()),
            );
            self.written(buffer, ExecutionTarget::Cpu, range);
            Ok(())
        }
        #[cfg(not(feature = "cpu"))]
        {
            Err(Error::new(
                Phase::Backend,
                "CPU execution requires the cpu feature",
            ))
        }
    }

    /// Provides a temporary host view, publishing changes only after successful return.
    /// The view cannot escape; snapshots and other allocations remain independent.
    pub fn edit_range<T>(
        &self,
        buffer: &Buffer,
        range: Range<usize>,
        edit: impl FnOnce(&mut [u8]) -> Result<T>,
    ) -> Result<T> {
        let mut bytes = self.read_range(buffer, range.clone())?;
        let result = edit(&mut bytes)?;
        self.write_range(buffer, range.start, &bytes)?;
        Ok(result)
    }

    pub(super) fn validate_range(buffer: &Buffer, range: &Range<usize>) -> Result<()> {
        if range.start > range.end || range.end > buffer.byte_len() {
            Err(Error::new(
                Phase::Execution,
                "byte range exceeds logical allocation",
            ))
        } else {
            Ok(())
        }
    }

    #[cfg(feature = "cpu")]
    pub(crate) fn client_for(&self, target: ExecutionTarget) -> Result<&cubecl::client::Client> {
        match target {
            ExecutionTarget::Cpu => {
                self.require_arena();
                Ok(self.context.inner.cpu.client())
            }
            ExecutionTarget::Gpu => {
                #[cfg(feature = "cuda")]
                if let Some(gpu) = &self.context.inner.gpu {
                    return Ok(&gpu.client);
                }
                Err(Error::new(
                    Phase::Backend,
                    "execution context has no admitted GPU",
                ))
            }
        }
    }
    #[cfg(feature = "cpu")]
    pub(crate) fn memory_for(
        &self,
        target: ExecutionTarget,
    ) -> Result<&Arc<crate::backend::Memory>> {
        match target {
            ExecutionTarget::Cpu => Ok(&self.context.inner.memory),
            ExecutionTarget::Gpu => {
                #[cfg(feature = "cuda")]
                if let Some(gpu) = &self.context.inner.gpu {
                    return Ok(&gpu.memory);
                }
                Err(Error::new(
                    Phase::Resource,
                    "no GPU payload budget is admitted",
                ))
            }
        }
    }
    #[cfg(feature = "cpu")]
    pub(super) fn slice(buffer: &Buffer, range: Range<usize>) -> cubecl::server::Handle {
        buffer
            .inner
            .handle
            .clone()
            .offset_start(range.start as u64)
            .offset_end((buffer.byte_len() - range.end) as u64)
    }
    #[cfg(feature = "cpu")]
    pub(super) fn acquire(
        &self,
        buffer: &Buffer,
        target: ExecutionTarget,
        preserve: bool,
    ) -> Result<cubecl::server::Handle> {
        #[cfg(feature = "cuda")]
        if let Some(coherence) = &buffer.inner.coherence {
            return coherence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .acquire(self, buffer, target, 0..buffer.byte_len(), preserve);
        }
        let _ = preserve;
        if buffer.inner.home != target {
            return Err(Error::new(
                Phase::Backend,
                "buffer cannot be used on an unadmitted device",
            ));
        }
        Ok(buffer.inner.handle.clone())
    }
    #[cfg(feature = "cpu")]
    pub(super) fn acquire_range(
        &self,
        buffer: &Buffer,
        target: ExecutionTarget,
        range: Range<usize>,
        preserve: bool,
    ) -> Result<cubecl::server::Handle> {
        #[cfg(feature = "cuda")]
        if let Some(coherence) = &buffer.inner.coherence {
            return coherence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .acquire(self, buffer, target, range, preserve);
        }
        let _ = preserve;
        if buffer.inner.home != target {
            return Err(Error::new(
                Phase::Backend,
                "buffer cannot be used on an unadmitted device",
            ));
        }
        Ok(Self::slice(buffer, range))
    }
    #[cfg(feature = "cpu")]
    pub(super) fn written(&self, buffer: &Buffer, target: ExecutionTarget, range: Range<usize>) {
        #[cfg(feature = "cuda")]
        if let Some(coherence) = &buffer.inner.coherence {
            self.writes.borrow_mut().push(Arc::downgrade(&buffer.inner));
            coherence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .written(target, range);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (buffer, target, range);
    }
    #[cfg(feature = "cpu")]
    pub(super) fn fail(&self, buffer: &Buffer) {
        #[cfg(feature = "cuda")]
        if let Some(coherence) = &buffer.inner.coherence {
            coherence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .fail();
        }
        #[cfg(not(feature = "cuda"))]
        let _ = buffer;
    }

    /// Invalidates exported writable aliases after a later controller failure.
    pub(crate) fn fail_writes(&self) {
        #[cfg(feature = "cuda")]
        for inner in self
            .writes
            .borrow()
            .iter()
            .filter_map(std::sync::Weak::upgrade)
        {
            self.fail(&Buffer { inner });
        }
    }
    #[cfg(feature = "cpu")]
    pub(crate) fn record_transfer(&self, source: ExecutionTarget, bytes: usize) {
        #[cfg(feature = "cuda")]
        {
            let metrics = &self.context.inner.metrics;
            let (count, total) = match source {
                ExecutionTarget::Cpu => (&metrics.uploads, &metrics.upload_bytes),
                ExecutionTarget::Gpu => (&metrics.downloads, &metrics.download_bytes),
            };
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            total.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (source, bytes);
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn record_cache_hit(&self) {
        self.context
            .inner
            .metrics
            .cache_hits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(feature = "cuda")]
impl KernelContext<'_> {
    /// Whether an optional numerical CUDA library is loadable in this GPU context.
    pub fn cuda_library_available(&self, library: crate::CudaLibrary) -> bool {
        self.context.cuda_library_available(library)
    }
}
