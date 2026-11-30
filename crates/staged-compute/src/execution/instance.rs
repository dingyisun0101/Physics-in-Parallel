use crate::{Phase, Prepared, Result, Value};

/// Independent initialized state retaining its immutable binding and executable.
///
/// There is no Clone implementation or dtype/backend setter. Observation creates
/// an owned snapshot; a prepared definition can initialize another instance.
pub struct Instance<T: Value> {
    /// Per-launch state; never shared by cloning a prepared plan.
    pub(crate) value: T,
    /// Resource and binding owner retained for the complete live instance.
    pub(crate) prepared: Prepared<T>,
}

impl<T: Value> Instance<T> {
    /// Constructs a live root only after checked initialization succeeds.
    pub(crate) fn new(value: T, prepared: Prepared<T>) -> Self {
        Self { value, prepared }
    }
    /// Produces an independent host observation, performing required reads.
    pub fn observe(&self) -> Result<T::Snapshot> {
        self.prepared
            .graph
            .context
            .scope(Phase::Observation, self.value.buffers(), |context| {
                self.value.observe(context)
            })
    }
    /// Borrows a policy fixed during preparation; it cannot be changed in place.
    pub fn binding<P: Send + Sync + 'static>(&self) -> Option<&P> {
        self.prepared.binding()
    }
}
