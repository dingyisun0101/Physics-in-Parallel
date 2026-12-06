//! A single update uses the same retained engine with a default observation target.
use super::{
    ExecutionContext, MathematicalObject, PreparedStatefulObjectCollection,
    StatefulObjectCollectionState, Update, UpdatePlan,
};
use crate::{
    Result,
    preparation::{RootObservation, execution_error, value::NativeObservation},
};

/// Reusable preparation of one update, including its default observation role.
pub struct PreparedUpdate<Observation> {
    prepared: PreparedStatefulObjectCollection,
    slot: usize,
    observation: fn(NativeObservation) -> Observation,
}

impl<Observation> PreparedUpdate<Observation> {
    /// Borrows jointly resolved initial-state and transition bindings before filling data.
    pub fn binding_report(&self) -> &super::BindingReport {
        self.prepared.binding_report()
    }

    /// Creates independent starting state; no retained update has executed yet.
    pub fn instantiate(&self) -> Result<UpdateState<Observation>> {
        Ok(UpdateState {
            state: self.prepared.instantiate()?,
            slot: self.slot,
            observation: self.observation,
        })
    }
}

/// Independent retained run for one written destination.
pub struct UpdateState<Observation> {
    state: StatefulObjectCollectionState,
    slot: usize,
    observation: fn(NativeObservation) -> Observation,
}

impl<Observation> UpdateState<Observation> {
    /// Applies the retained update exactly once; failure follows the common poisoned-state contract.
    pub fn execute(&mut self) -> Result<()> {
        self.state.execute()
    }
    /// Observes the selected written destination, including its mathematical view indices.
    pub fn observe(&self) -> Result<Observation> {
        Ok((self.observation)(
            self.state
                .instance
                .observe_with(RootObservation(self.slot))
                .map_err(execution_error)?,
        ))
    }
    /// Observes an explicitly retained object or the automatically retained written owner.
    pub fn observe_object<O: MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> Result<O::Observation> {
        self.state.observe(object)
    }
    /// Counts only complete successful transitions.
    pub fn completed_steps(&self) -> u64 {
        self.state.completed_steps()
    }
    /// Reports backend failure that prevents further execution or observation.
    pub fn is_failed(&self) -> bool {
        self.state.is_failed()
    }
    /// Borrows immutable numerical bindings for the retained run.
    pub fn binding_report(&self) -> &super::BindingReport {
        self.state.binding_report()
    }
}

pub(crate) fn prepare_single_update<
    O: MathematicalObject + super::object::NumericalObservation + ?Sized,
>(
    destination: &O,
    update: Update,
    context: &ExecutionContext,
) -> Result<PreparedUpdate<O::Observation>> {
    let prepared = UpdatePlan::ordered((update,)).prepare(context)?;
    let slot = prepared
        .prepared
        .bindings
        .slot(destination.object_key(), destination.object_requirements())?;
    Ok(PreparedUpdate {
        prepared,
        slot,
        observation: O::from_observation,
    })
}

/// One command publishes the same destination identities as its retained-plan equivalent.
pub(crate) fn materialize_update<Observation: 'static>(
    owner: &super::Materialization<UpdateState<Observation>>,
    update: Update,
    _context: &ExecutionContext,
    initialize: impl FnOnce() -> Result<UpdateState<Observation>>,
) -> Result<()> {
    let roots = UpdatePlan::ordered((update,)).collection().initial.roots;
    super::materialize_collection(owner, &roots, initialize)
}

impl<Observation: 'static> super::CollectionOwner for UpdateState<Observation> {
    fn root_binding(
        &self,
        root: &crate::preparation::CapturedObject,
    ) -> Result<(usize, super::ObjectBinding)> {
        super::CollectionOwner::root_binding(&self.state, root)
    }
    fn observe_slot(&self, slot: usize) -> Result<NativeObservation> {
        super::CollectionOwner::observe_slot(&self.state, slot)
    }
}
