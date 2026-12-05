//! Primitive-author access declarations over checked logical byte regions.
use crate::{Buffer, KernelContext};
#[cfg(feature = "cpu")]
use crate::{ExecutionTarget, Result};
use std::ops::Range;

/// Access semantics used to preserve or invalidate physical replicas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BufferAccessMode {
    /// Reads existing contents without changing the logical value.
    Read,
    /// Reads and replaces the declared contents.
    Modify,
    /// Replaces every declared byte without reading its old contents.
    Overwrite,
}

/// One byte region read or written by a kernel implementation.
pub struct BufferAccess<'a> {
    buffer: &'a Buffer,
    range: Range<usize>,
    mode: BufferAccessMode,
}

impl<'a> BufferAccess<'a> {
    /// Declares a read; launch validates bounds and context ownership.
    pub fn read(buffer: &'a Buffer, range: Range<usize>) -> Self {
        Self {
            buffer,
            range,
            mode: BufferAccessMode::Read,
        }
    }
    /// Declares a read/write access, preserving the old region first.
    pub fn modify(buffer: &'a Buffer, range: Range<usize>) -> Self {
        Self {
            buffer,
            range,
            mode: BufferAccessMode::Modify,
        }
    }
    /// Declares complete replacement, avoiding transfer of old destination data.
    pub fn overwrite(buffer: &'a Buffer, range: Range<usize>) -> Self {
        Self {
            buffer,
            range,
            mode: BufferAccessMode::Overwrite,
        }
    }
    /// Borrows the logical allocation, without exposing a physical handle.
    pub fn buffer(&self) -> &Buffer {
        self.buffer
    }
    /// Returns the declared byte range.
    pub fn byte_range(&self) -> Range<usize> {
        self.range.clone()
    }
    /// Returns whether old contents are read and/or replaced.
    pub fn mode(&self) -> BufferAccessMode {
        self.mode
    }
}

impl KernelContext<'_> {
    /// Submits a kernel with explicit region reads, modifications and overwrites.
    ///
    /// # Safety
    /// The backend adapter must uphold kernel representation, alignment, bounds
    /// and alias rules. Handles correspond to the declared byte regions in order.
    /// Every access must be declared; overwrite regions must be completely filled
    /// without reading previous contents. No client/handle may escape the callback.
    #[cfg(feature = "cpu")]
    pub unsafe fn launch_access(
        &self,
        accesses: &[BufferAccess<'_>],
        launch: impl FnOnce(&cubecl::client::Client, &[cubecl::server::Handle]) -> Result<()>,
    ) -> Result<()> {
        for access in accesses {
            self.validate(access.buffer)?;
            Self::validate_range(access.buffer, &access.range)?;
        }
        self.retain(
            accesses
                .iter()
                .map(|access| access.buffer.clone())
                .collect(),
        )?;
        let target = self.target.get();
        let handles = accesses
            .iter()
            .map(|access| {
                self.acquire_range(
                    access.buffer,
                    target,
                    access.range.clone(),
                    access.mode != BufferAccessMode::Overwrite,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(feature = "cuda")]
        if target == ExecutionTarget::Gpu {
            self.context
                .inner
                .metrics
                .gpu_launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.launched
            .set(self.launched.get() | if target == ExecutionTarget::Gpu { 2 } else { 1 });
        for access in accesses
            .iter()
            .filter(|access| access.mode != BufferAccessMode::Read)
        {
            self.written(access.buffer, target, access.range.clone());
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            launch(self.client_for(target)?, &handles)
        }));
        match result {
            Ok(Ok(())) => Ok(()),
            failed => {
                for access in accesses
                    .iter()
                    .filter(|access| access.mode != BufferAccessMode::Read)
                {
                    self.fail(access.buffer);
                }
                match failed {
                    Ok(Err(error)) => Err(error),
                    Err(payload) => std::panic::resume_unwind(payload),
                    _ => unreachable!(),
                }
            }
        }
    }
}
