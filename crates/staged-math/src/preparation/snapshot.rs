//! Immutable typed algorithm dependencies use the ordinary graph and run ownership.
use super::{
    runtime::{Payload, ResidentStorage},
    value::NativeSnapshot,
};
use crate::domain::{Axis, ResolvedSelection};
use staged_compute::{KernelContext, Phase};
use std::{any::Any, sync::Arc};

/// Canonical numerical source from which an immutable algorithm owner is rebuilt.
/// Numerical arrays remain homogeneous inside the implementation, never in an element enum.
pub(crate) trait RunSnapshot: Any + Send + Sync {
    fn source_snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot>;
}
struct SnapshotPayload<T: RunSnapshot> {
    owner: Arc<T>,
    length: usize,
    complete: bool,
}
fn immutable_error() -> staged_compute::Error {
    staged_compute::Error::new(Phase::Execution, "a run snapshot cannot be edited")
}
impl ResidentStorage {
    pub(crate) fn from_run_snapshot<T: RunSnapshot>(value: T, length: usize) -> Self {
        Self {
            payload: Box::new(SnapshotPayload {
                owner: Arc::new(value),
                length,
                complete: true,
            }),
        }
    }
    pub(crate) fn run_snapshot<T: RunSnapshot>(&self) -> staged_compute::Result<&T> {
        let payload: &dyn Any = self.payload.as_ref();
        payload
            .downcast_ref::<SnapshotPayload<T>>()
            .filter(|payload| payload.complete)
            .map(|payload| payload.owner.as_ref())
            .ok_or_else(|| {
                staged_compute::Error::new(
                    Phase::Execution,
                    "algorithm dependency has a different run-snapshot kind",
                )
            })
    }
}
impl<T: RunSnapshot> Payload for SnapshotPayload<T> {
    fn alias(&self) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            length: self.length,
            complete: self.complete,
        })
    }
    #[cfg(feature = "cpu")]
    fn len(&self) -> usize {
        self.length
    }
    fn selected(&self, _: &[Axis], _: &ResolvedSelection) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            length: self.length,
            complete: false,
        })
    }
    fn permuted(&self, _: &[usize]) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            length: self.length,
            complete: false,
        })
    }
    #[cfg(feature = "cpu")]
    fn write(&self, _: &KernelContext<'_>, _: &NativeSnapshot) -> staged_compute::Result<()> {
        Err(immutable_error())
    }
    #[cfg(feature = "cpu")]
    fn write_selection(
        &self,
        _: &KernelContext<'_>,
        _: &[Axis],
        _: &ResolvedSelection,
        _: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        Err(immutable_error())
    }
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        if !self.complete {
            return Err(immutable_error());
        }
        self.owner.source_snapshot(context)
    }
    fn snapshot_selection(
        &self,
        _: &KernelContext<'_>,
        _: &[Axis],
        _: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        Err(immutable_error())
    }
}
