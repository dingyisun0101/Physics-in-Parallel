use super::{ExecutionContext, MathematicalObject};
use crate::{
    Result,
    preparation::{
        CapturedObject, CollectionBindings, PreparedCollection, ResidentObjects, observe_root,
        prepare_collection,
    },
};
use std::sync::Arc;

/// Included definitions prepared together with per-object representation rules.
#[derive(Default)]
pub struct ObjectCollection {
    /// One receiver-owned collection; a new builder starts a fresh lifecycle.
    pub(super) materialized: super::Materialization<ObjectCollectionState>,
    /// Root recipes own their identities; include never fills numerical values.
    pub(super) roots: Vec<CapturedObject>,
}
impl ObjectCollection {
    /// Starts an empty definition collection; include at least one object to prepare.
    pub fn new() -> Self {
        Self::default()
    }
    /// Includes a definition by identity, preserving any alias-specific requirements.
    /// Repeated identities are retained once after their constraints agree.
    pub fn include<O: MathematicalObject + ?Sized>(mut self, object: &O) -> Self {
        self.materialized = Default::default();
        self.roots.push(object.capture());
        self
    }
    /// Attaches an explicitly ordered or simultaneous retained transition.
    pub fn with_transition(
        self,
        transition: crate::execution::UpdatePlan,
    ) -> super::StatefulObjectCollection {
        super::StatefulObjectCollection {
            materialized: Default::default(),
            initial: self,
            transition,
        }
    }
    /// Resolves all roots and shared dependencies before filling any numerical data.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedObjectCollection> {
        Ok(PreparedObjectCollection {
            prepared: prepare_collection(&self.roots, context)?,
        })
    }
    /// Prepares and initializes one independent collection owner.
    pub fn instantiate(&self, context: &ExecutionContext) -> Result<ObjectCollectionState> {
        self.prepare(context)?.instantiate()
    }
    /// Jointly binds a whole source set and retains each initialized input once.
    /// The collection and its declarations remain reusable for independent launches.
    pub fn prepare_from(
        &self,
        sources: super::Initializers,
        context: &ExecutionContext,
    ) -> Result<PreparedObjectCollection> {
        let mut roots = self.roots.clone();
        roots.extend(sources.roots);
        Self {
            roots,
            materialized: Default::default(),
        }
        .prepare(context)
    }
}

/// Reusable joint preparation with fixed representations for every included object.
pub struct PreparedObjectCollection {
    prepared: PreparedCollection,
}
impl PreparedObjectCollection {
    /// Borrows all bindings and explicit retained output ordinals before filling.
    pub fn binding_report(&self) -> &super::BindingReport {
        &self.prepared.bindings.report
    }
    /// Reports one included object's selected representation without observing values.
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
    /// Initializes an independent collection; shared dependencies fill once per launch.
    pub fn instantiate(&self) -> Result<ObjectCollectionState> {
        Ok(ObjectCollectionState {
            instance: self.prepared.instantiate()?,
            bindings: Arc::clone(&self.prepared.bindings),
        })
    }
}

/// One ready collection owner; aliases cannot escape as independently mutable states.
pub struct ObjectCollectionState {
    instance: staged_compute::Instance<ResidentObjects>,
    bindings: Arc<CollectionBindings>,
}
impl ObjectCollectionState {
    /// Moves a composite's authoritative owner without exposing mutable root aliases.
    #[cfg(feature = "structures")]
    pub(crate) fn into_selected_roots(
        self,
        selectors: &[(usize, crate::preparation::ObjectRequirements)],
    ) -> Result<(staged_compute::Instance<ResidentObjects>, Vec<usize>)> {
        let slots = selectors
            .iter()
            .map(|&(key, requirements)| self.bindings.slot(key, requirements))
            .collect::<Result<Vec<_>>>()?;
        Ok((self.instance, slots))
    }
    /// Borrows fixed per-object bindings without numerical observation.
    pub fn binding_report(&self) -> &super::BindingReport {
        &self.bindings.report
    }
    /// Reports a fixed representation, rejecting new incompatible lookup requirements.
    pub fn representation_of<O: MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> Result<&'static str> {
        let slot = self
            .bindings
            .slot(object.object_key(), object.object_requirements())?;
        Ok(self.bindings.metadata[slot].representation)
    }
    /// Observes only the requested included object into independent host values.
    /// The original definition identifies it; this does not cast or rebind it.
    pub fn observe<O: MathematicalObject + ?Sized>(&self, object: &O) -> Result<O::Observation> {
        let slot = self
            .bindings
            .slot(object.object_key(), object.object_requirements())?;
        object.observation_from(observe_root(&self.instance, slot)?)
    }
}

impl ObjectCollection {
    /// Initializes this collection/program in place and binds all selected aliases to its owner.
    pub fn materialize(&mut self, context: &super::ExecutionContext) -> crate::Result<()> {
        let roots = self.roots.clone();
        super::materialize_collection(&self.materialized, &roots, || self.instantiate(context))
    }
}

impl ObjectCollection {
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

impl super::CollectionOwner for ObjectCollectionState {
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
        crate::preparation::observe_root(&self.instance, slot)
    }
}
