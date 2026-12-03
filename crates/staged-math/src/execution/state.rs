use super::{ExecutionContext, MathematicalObject, ObjectCollection};
use crate::{
    Result,
    execution::UpdatePlan,
    preparation::{CollectionBindings, PreparedRetained, ResidentObjects},
};
use std::sync::Arc;

/// Immutable initial definitions with one explicit retained transition.
pub struct StatefulObjectCollection {
    pub(super) initial: ObjectCollection,
    pub(super) transition: UpdatePlan,
}
impl StatefulObjectCollection {
    /// Binds initialization and every update together before filling any numbers.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedStatefulObjectCollection> {
        let mut roots = self.initial.roots.clone();
        roots.extend(self.transition.retained.iter().cloned());
        Ok(PreparedStatefulObjectCollection {
            prepared: crate::preparation::prepare_retained(&roots, &self.transition, context)?,
        })
    }
    /// Prepares and initializes one independent state without executing an update.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<StatefulObjectCollectionState> {
        self.prepare(context)?.initialize()
    }
    /// Resolves the complete source batch and every future update before numerical filling.
    pub fn prepare_from(
        &self,
        sources: super::Initializers,
        context: &ExecutionContext,
    ) -> Result<PreparedStatefulObjectCollection> {
        let mut roots = self.initial.roots.clone();
        roots.extend(sources.roots);
        Self {
            initial: ObjectCollection { roots },
            transition: self.transition.clone(),
        }
        .prepare(context)
    }
    /// Initializes independent authoritative inputs and state through one admitted run.
    pub fn initialize_from(
        &self,
        sources: super::Initializers,
        context: &ExecutionContext,
    ) -> Result<StatefulObjectCollectionState> {
        self.prepare_from(sources, context)?.initialize()
    }
}

/// Reusable transition preparation; representations and destinations cannot rebind.
pub struct PreparedStatefulObjectCollection {
    pub(super) prepared: PreparedRetained,
}
impl PreparedStatefulObjectCollection {
    /// Borrows all bindings resolved jointly for initial values and future updates.
    pub fn binding_report(&self) -> &super::BindingReport {
        &self.prepared.bindings.report
    }
    /// Reports a fixed binding for an included object without numerical observation.
    pub fn representation_of<O: MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> Result<&'static str> {
        let slot = self
            .prepared
            .bindings
            .slot(object.object_key(), object.object_requirements())?;
        Ok(self.prepared.bindings.metadata[slot].representation)
    }
    /// Fills initial state once; subsequent execute calls read this live owner.
    pub fn initialize(&self) -> Result<StatefulObjectCollectionState> {
        Ok(StatefulObjectCollectionState {
            instance: self.prepared.initialize()?,
            bindings: Arc::clone(&self.prepared.bindings),
            owner_slots: Arc::clone(&self.prepared.owner_slots),
        })
    }
}

/// One independently owned state; compute owns execution, admission and failure state.
pub struct StatefulObjectCollectionState {
    pub(super) instance: staged_compute::StatefulInstance<ResidentObjects>,
    pub(super) bindings: Arc<CollectionBindings>,
    /// Canonical owners are checkpointed once; aliases are restored from the prepared graph.
    pub(super) owner_slots: Arc<[usize]>,
}
impl StatefulObjectCollectionState {
    /// Executes exactly one transition, without imposing a scientific timestep.
    /// A failed transition poisons this state and is never automatically retried.
    pub fn execute(&mut self) -> Result<()> {
        self.instance
            .execute()
            .map_err(crate::preparation::execution_error)
    }
    /// Counts only complete successful transitions.
    pub fn completed_steps(&self) -> u64 {
        self.instance.completed_steps()
    }
    /// Reports a failure that prevents further execution and observation.
    pub fn is_failed(&self) -> bool {
        self.instance.is_failed()
    }
    /// Borrows the immutable joint numerical bindings.
    pub fn binding_report(&self) -> &super::BindingReport {
        &self.bindings.report
    }
    /// Reports one included object's fixed representation without reading its values.
    pub fn representation_of<O: MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> Result<&'static str> {
        let slot = self
            .bindings
            .slot(object.object_key(), object.object_requirements())?;
        Ok(self.bindings.metadata[slot].representation)
    }
    /// Observes only an included object; aliases never escape as mutable owners.
    pub fn observe<O: MathematicalObject + ?Sized>(&self, object: &O) -> Result<O::Observation> {
        let slot = self
            .bindings
            .slot(object.object_key(), object.object_requirements())?;
        object.observation_from(
            self.instance
                .observe_with(crate::preparation::RootObservation(slot))
                .map_err(crate::preparation::execution_error)?,
        )
    }
}
