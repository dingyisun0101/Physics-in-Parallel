use crate::{Error, Instance, Observation, Phase, PreparedState, Result, Value};

/// Independently owned retained state with checked transitions and observations.
pub struct StatefulInstance<T: Value> {
    /// Per-launch logical root and resource owner.
    initial: Instance<T>,
    /// Shared immutable transition binding.
    prepared: PreparedState<T>,
    /// Number of successful complete transitions, not an imposed scientific clock.
    completed: u64,
    /// Prevents partial failed state from masquerading as a successful result.
    failed: bool,
}

impl<T: Value> StatefulInstance<T> {
    /// Constructs a ready instance only after checked initialization succeeds.
    pub(crate) fn new(initial: Instance<T>, prepared: PreparedState<T>) -> Self {
        Self::restored(initial, prepared, 0)
    }
    /// A validated independent checkpoint supplies the successful-transition count.
    pub(crate) fn restored(
        initial: Instance<T>,
        prepared: PreparedState<T>,
        completed: u64,
    ) -> Self {
        Self {
            initial,
            prepared,
            completed,
            failed: false,
        }
    }
    /// Executes one declared transition and waits for authoritative outputs.
    ///
    /// Failure or panic poisons this instance. No rollback or implicit retry is
    /// promised; restore or initialize a new independent instance instead.
    pub fn execute(&mut self) -> Result<()> {
        self.ensure_ready()?;
        let next = self
            .completed
            .checked_add(1)
            .ok_or_else(|| Error::new(Phase::Execution, "completed-transition count overflow"))?;
        let context = &self.prepared.initial.graph.context;
        let metadata = self.prepared.initial.metadata();
        let value = &mut self.initial.value;
        let result = context.scope_on(
            self.prepared.placement_report().target,
            Phase::Execution,
            value.buffers(),
            |context| {
                let result = (self.prepared.transition.execute)(context, value);
                let retained = context.retain(value.buffers());
                result?;
                retained?;
                if value.metadata() != *metadata {
                    return Err(Error::new(
                        Phase::Execution,
                        "transition changed its fixed binding",
                    ));
                }
                Ok(())
            },
        );
        match result {
            Ok(()) => {
                self.completed = next;
                Ok(())
            }
            Err(error) => {
                self.failed = true;
                Err(error.in_operation(&self.prepared.name))
            }
        }
    }
    /// Produces an independent host snapshot only from coherent live state.
    pub fn observe(&self) -> Result<T::Snapshot> {
        self.ensure_ready()?;
        self.initial.observe()
    }
    /// Evaluates a typed measurement only while retained state remains coherent.
    pub fn observe_with<O: Observation<T>>(&self, observation: O) -> Result<O::Output> {
        self.ensure_ready()?;
        self.initial.observe_with(observation)
    }
    /// Returns successful completed transitions, never counting a failed call.
    pub fn completed_steps(&self) -> u64 {
        self.completed
    }
    /// Reports whether an execution failure made this instance unusable.
    pub fn is_failed(&self) -> bool {
        self.failed
    }
    /// Borrows the representation/configuration policy fixed at preparation.
    pub fn binding<P: Send + Sync + 'static>(&self) -> Option<&P> {
        self.prepared.binding()
    }
    /// Explains placement of initialization and the retained transition together.
    pub fn placement_report(&self) -> &crate::PlacementReport {
        self.prepared.placement_report()
    }
    /// Rejects observation and retry of partially modified failed state.
    fn ensure_ready(&self) -> Result<()> {
        if self.failed {
            return Err(Error::new(
                Phase::Execution,
                "instance failed; restore or initialize a new instance",
            ));
        }
        Ok(())
    }
}
