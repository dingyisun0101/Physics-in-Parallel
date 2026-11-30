#[cfg(feature = "cpu")]
use crate::backend::BufferInner;
use crate::{Buffer, Context, Error, Phase, Result};
use std::cell::RefCell;
#[cfg(feature = "cpu")]
use std::sync::Arc;

/// Scoped storage and launch services for a primitive operation implementation.
///
/// Ordinary mathematical users never handle buffers or raw clients. This context
/// exists only during checked initialization, transition or observation calls.
pub struct KernelContext<'a> {
    /// Resource-authorized backend owner.
    context: &'a Context,
    /// Allocations kept alive until completion, including partial failed output.
    pending: RefCell<Vec<Buffer>>,
}

impl<'a> KernelContext<'a> {
    /// Creates a scope over caller-retained authoritative inputs.
    pub(crate) fn new(context: &'a Context, pending: Vec<Buffer>) -> Result<Self> {
        let scope = Self {
            context,
            pending: RefCell::new(Vec::new()),
        };
        scope.retain(pending)?;
        Ok(scope)
    }

    /// Rejects cross-context buffers before an unsafe backend submission.
    fn validate(&self, buffer: &Buffer) -> Result<()> {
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
            let reservation = self.context.inner.memory.reserve(bytes.max(1))?;
            let handle = match data {
                _ if bytes == 0 => self.context.inner.cpu.client.empty(1),
                Some(data) => self.context.inner.cpu.client.create_from_slice(data),
                None => self.context.inner.cpu.client.empty(bytes),
            };
            let buffer = Buffer {
                inner: Arc::new(BufferInner {
                    owner: self.context.identity(),
                    bytes,
                    _reservation: reservation,
                    handle,
                    _lease: self.context.inner._lease.clone(),
                }),
            };
            self.pending.borrow_mut().push(buffer.clone());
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
        self.validate(buffer)?;
        if buffer.byte_len() == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cpu")]
        {
            self.context
                .inner
                .cpu
                .client
                .read_one(buffer.inner.handle.clone())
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
        let inputs = inputs
            .iter()
            .map(|buffer| buffer.inner.handle.clone())
            .collect::<Vec<_>>();
        let outputs = outputs
            .iter()
            .map(|buffer| buffer.inner.handle.clone())
            .collect::<Vec<_>>();
        launch(&self.context.inner.cpu.client, &inputs, &outputs)
    }

    /// Waits for work and checks each retained buffer without reading its contents.
    pub(crate) fn finish(&self) -> Result<()> {
        let pending = self.pending.borrow();
        for buffer in pending.iter() {
            self.validate(buffer)?;
        }
        #[cfg(feature = "cpu")]
        {
            cubecl_environment::future::block_on(
                self.context
                    .inner
                    .cpu
                    .client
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
