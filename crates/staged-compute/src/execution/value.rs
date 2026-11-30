use crate::{Buffer, KernelContext, Result};
use std::sync::Arc;

/// Logical value contract supplied by an owning library or application.
///
/// Metadata describes immutable binding invariants, not necessarily runtime
/// shape. Dynamic extents may live in the value and be validated by its owner.
/// Every authoritative resident buffer must be returned by `buffers`. A snapshot
/// must be an independent host value, never a borrowed view or device-handle alias.
pub trait Value: Send + Sync + 'static {
    /// Immutable descriptor available before numerical materialization.
    type Metadata: Clone + PartialEq + Send + Sync + 'static;
    /// Owned host observation produced at an explicit materialization boundary.
    type Snapshot: Send + 'static;
    /// Reports the binding invariants of this realized value.
    fn metadata(&self) -> Self::Metadata;
    /// Lists every authoritative resident buffer, including nested values.
    fn buffers(&self) -> Vec<Buffer>;
    /// Produces an independent host observation using automatic backend reads.
    fn observe(&self, context: &KernelContext<'_>) -> Result<Self::Snapshot>;
}

/// Explicitly supplied host input; it does not imply GPU portability of `T`.
///
/// `T::clone` must produce independent mutable data or share only immutable
/// data. Rust's `Clone` bound cannot enforce this semantic requirement; a shared
/// mutex or other interior-mutable alias does not satisfy independent snapshots.
#[derive(Clone, Debug)]
pub struct Host<T: Clone + Send + Sync + 'static> {
    /// Caller-owned data cloned only when an independent launch is initialized.
    pub(crate) value: T,
}

impl<T: Clone + Send + Sync + 'static> Host<T> {
    /// Retains a supplied value; deferred generation uses [`crate::Input::deferred`].
    pub fn new(value: T) -> Self {
        Self { value }
    }
    /// Borrows the supplied host value from an operation implementation.
    pub fn get(&self) -> &T {
        &self.value
    }
}

impl<T: Clone + Send + Sync + 'static> Value for Host<T> {
    type Metadata = ();
    type Snapshot = T;
    fn metadata(&self) {}
    fn buffers(&self) -> Vec<Buffer> {
        Vec::new()
    }
    fn observe(&self, _: &KernelContext<'_>) -> Result<T> {
        Ok(self.value.clone())
    }
}

impl<A: Value, B: Value> Value for (Arc<A>, Arc<B>) {
    type Metadata = (A::Metadata, B::Metadata);
    type Snapshot = (A::Snapshot, B::Snapshot);
    fn metadata(&self) -> Self::Metadata {
        (self.0.metadata(), self.1.metadata())
    }
    fn buffers(&self) -> Vec<Buffer> {
        let mut buffers = self.0.buffers();
        buffers.extend(self.1.buffers());
        buffers
    }
    fn observe(&self, context: &KernelContext<'_>) -> Result<Self::Snapshot> {
        Ok((self.0.observe(context)?, self.1.observe(context)?))
    }
}
