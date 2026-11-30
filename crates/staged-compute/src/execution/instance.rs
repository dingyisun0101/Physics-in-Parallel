use crate::{Observation, Phase, Prepared, Result, Value};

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
        self.prepared.graph.context.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Observation,
            self.value.buffers(),
            |context| self.value.observe(context),
        )
    }
    /// Evaluates one typed measurement without first reading the whole value.
    pub fn observe_with<O: Observation<T>>(&self, observation: O) -> Result<O::Output> {
        let target = match observation.execution() {
            crate::ObservationExecution::Cpu => crate::ExecutionTarget::Cpu,
            crate::ObservationExecution::Resident => self.prepared.graph.placement.target,
        };
        self.prepared.graph.context.scope_on(
            target,
            Phase::Observation,
            self.value.buffers(),
            |context| observation.observe(context, &self.value),
        )
    }
    /// Borrows a policy fixed during preparation; it cannot be changed in place.
    pub fn binding<P: Send + Sync + 'static>(&self) -> Option<&P> {
        self.prepared.binding()
    }
    /// Explains the immutable placement decision retained by this instance.
    pub fn placement_report(&self) -> &crate::PlacementReport {
        self.prepared.placement_report()
    }
}
