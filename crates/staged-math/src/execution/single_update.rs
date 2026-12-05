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
    pub fn materialize(&self) -> Result<UpdateState<Observation>> {
        Ok(UpdateState {
            state: self.prepared.materialize()?,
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
