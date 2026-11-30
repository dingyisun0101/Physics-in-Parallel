use crate::{KernelContext, Result, Value};
use std::sync::Arc;

/// A source with metadata available before its contents are materialized.
///
/// File acquisition and verification belong to the caller. A deferred loader
/// should retain owned immutable bytes or an owning verified source, not a path
/// whose contents can silently change between preparation and initialization.
pub struct Input<T: Value> {
    /// Binding invariants known without running the loader.
    pub(crate) metadata: T::Metadata,
    /// Per-launch producer; never invoked by definition construction/preparation.
    pub(crate) load: Arc<Loader<T>>,
}

/// Source materialization callback executed under the context's resource scope.
type Loader<T> = dyn Fn(&KernelContext<'_>) -> Result<T> + Send + Sync;

impl<T: Value> Input<T> {
    /// Retains a deferred initializer and its immutable binding metadata.
    pub fn deferred(
        metadata: T::Metadata,
        load: impl Fn(&KernelContext<'_>) -> Result<T> + Send + Sync + 'static,
    ) -> Self {
        Self {
            metadata,
            load: Arc::new(load),
        }
    }
}

impl<T: Value + Clone> Input<T> {
    /// Retains a supplied value and clones it only when a launch is initialized.
    ///
    /// `Clone` must create independent mutable state or share only immutable data.
    /// An opaque device handle clone does not satisfy independent initialization.
    pub fn owned(value: T) -> Self {
        let metadata = value.metadata();
        Self::deferred(metadata, move |_| Ok(value.clone()))
    }
}
