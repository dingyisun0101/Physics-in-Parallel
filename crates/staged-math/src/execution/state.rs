use super::{ExecutionContext, MathematicalObject, ObjectCollection};
use crate::{
    Result,
    execution::UpdatePlan,
    preparation::{CollectionBindings, PreparedRetained, ResidentObjects},
};
use std::sync::Arc;

/// Immutable initial definitions with one explicit retained transition.
pub struct StatefulObjectCollection {
    /// One live retained program, initialized only through an explicit transition.
    pub(super) materialized: super::Materialization<StatefulObjectCollectionState>,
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
    pub fn instantiate(&self, context: &ExecutionContext) -> Result<StatefulObjectCollectionState> {
        self.prepare(context)?.instantiate()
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
            materialized: Default::default(),
            initial: ObjectCollection {
                roots,
                materialized: Default::default(),
            },
            transition: self.transition.clone(),
        }
        .prepare(context)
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
    pub fn instantiate(&self) -> Result<StatefulObjectCollectionState> {
        Ok(StatefulObjectCollectionState {
            instance: self.prepared.instantiate()?,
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

impl StatefulObjectCollection {
    /// Initializes this collection/program in place and binds all selected aliases to its owner.
    pub fn materialize(&mut self, context: &super::ExecutionContext) -> crate::Result<()> {
        let roots = {
            let mut roots = self.initial.roots.clone();
            roots.extend(self.transition.retained.iter().cloned());
            roots
        };
        super::materialize_collection(&self.materialized, &roots, || self.instantiate(context))
    }
}

impl StatefulObjectCollection {
    /// Observes one included mathematical object from this materialized collection.
    pub fn observe<O: super::MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> crate::Result<O::Observation> {
        self.materialized.with(|state| state.observe(object))
    }
    /// Reports a selected object's fixed representation without transferring its values.
    pub fn representation_of<O: super::MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> crate::Result<&'static str> {
        self.materialized
            .with(|state| state.representation_of(object))
    }
}

impl StatefulObjectCollection {
    /// Applies one retained transition to this existing numerical run.
    pub fn execute(&mut self) -> crate::Result<()> {
        self.materialized
            .with_mut(super::StatefulObjectCollectionState::execute)
    }
    /// Counts completed transitions of this run; accessing an unmaterialized plan errors.
    pub fn completed_steps(&self) -> crate::Result<u64> {
        self.materialized.with(|state| Ok(state.completed_steps()))
    }
    /// Captures an independent checkpoint without changing live numerical values.
    pub fn checkpoint(
        &self,
        program_revision: impl Into<String>,
    ) -> crate::Result<super::StateCheckpoint> {
        self.materialized
            .with(|state| state.checkpoint(program_revision))
    }
}

impl super::CollectionOwner for StatefulObjectCollectionState {
    fn root_binding(
        &self,
        root: &crate::preparation::CapturedObject,
    ) -> crate::Result<(usize, super::ObjectBinding)> {
        let slot = self.bindings.slot(root.identity.key, root.requirements())?;
        Ok((
            slot,
            self.bindings.report.objects[self.bindings.report.outputs[slot]].clone(),
        ))
    }
    fn observe_slot(
        &self,
        slot: usize,
    ) -> crate::Result<crate::preparation::value::NativeObservation> {
        self.instance
            .observe_with(crate::preparation::RootObservation(slot))
            .map_err(crate::preparation::execution_error)
    }
}
