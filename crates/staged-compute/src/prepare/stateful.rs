use crate::{
    Bindings, Definition, Error, ExecutionContext, Phase, Prepared, PreparedTransition, Result,
    StatefulInstance, Transition, Value,
};
use std::sync::Arc;

/// Immutable initialization and transition executable shared across live instances.
pub struct PreparedState<T: Value> {
    /// Bound initialization graph and fixed metadata.
    pub(crate) initial: Prepared<T>,
    /// Fixed retained transition controller.
    pub(crate) transition: Arc<PreparedTransition<T>>,
    /// Human-readable owner for transition errors.
    pub(crate) name: String,
}

impl<T: Value> Clone for PreparedState<T> {
    fn clone(&self) -> Self {
        Self {
            initial: self.initial.clone(),
            transition: Arc::clone(&self.transition),
            name: self.name.clone(),
        }
    }
}

impl<T: Value> PreparedState<T> {
    /// Resolves both requirement sets before lowering either execution phase.
    pub(crate) fn build(
        definition: &Definition<T>,
        transition: Arc<dyn Transition<T>>,
        context: &ExecutionContext,
        bindings: Bindings,
    ) -> Result<Self> {
        let name = transition.name().to_owned();
        if name.trim().is_empty() {
            return Err(Error::new(
                Phase::Preparation,
                "transition name must not be empty",
            ));
        }
        let mut initial = Prepared::build_with(definition, context, bindings, |requirements| {
            transition
                .requirements(requirements)
                .map_err(|error| error.in_operation(&name))
        })?;
        let prepared = transition
            .prepare(&initial.preparation_context(), initial.metadata())
            .map_err(|error| error.in_operation(&name))?;
        initial.include_transition(&prepared.profile);
        Ok(Self {
            initial,
            transition: Arc::new(prepared),
            name,
        })
    }
    /// Creates independent live state without invoking its transition.
    pub fn initialize(&self) -> Result<StatefulInstance<T>> {
        Ok(StatefulInstance::new(
            self.initial.initialize()?,
            self.clone(),
        ))
    }
    /// Restores independent state from a deferred source without rerunning initialization.
    ///
    /// The source must declare exactly the prepared state's immutable metadata.
    /// The caller owns checkpoint provenance, numerical validation and the meaning
    /// of its completed-transition count. Source loading runs under resource admission.
    pub fn restore(
        &self,
        source: crate::Input<T>,
        completed_steps: u64,
    ) -> Result<StatefulInstance<T>> {
        if source.metadata != *self.initial.metadata() {
            return Err(Error::new(
                Phase::Preparation,
                "restored state metadata differs from the prepared transition",
            ));
        }
        let initial = Definition::input(source)
            .prepare_with(
                &self.initial.graph.context,
                self.initial.graph.bindings.clone(),
            )?
            .initialize()?;
        Ok(StatefulInstance::restored(
            initial,
            self.clone(),
            completed_steps,
        ))
    }
    /// Borrows the immutable policy shared by initialization and every transition.
    pub fn binding<P: Send + Sync + 'static>(&self) -> Option<&P> {
        self.initial.binding()
    }
    /// Reports placement after considering both initialization and retained work.
    pub fn placement_report(&self) -> &crate::PlacementReport {
        self.initial.placement_report()
    }
}
