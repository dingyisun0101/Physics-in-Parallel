//! A mathematical identity owns one live binding; immutable recipes still support independent runs.
use super::{ExecutionContext, Materialization, ObjectBinding};
use crate::{
    Error, ErrorKind, Result, object::InferredDefinition, preparation::value::NativeObservation,
};
use std::{
    any::Any,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Observation callbacks are erased once per owner, never once per element.
type ErasedState = dyn Any + Send + Sync;
type ObservationCallback = dyn Fn(&ErasedState) -> Result<NativeObservation> + Send + Sync;

/// Type erasure is confined to the object boundary; numerical storage and kernels keep native types.
pub(crate) struct ReadyObject {
    binding: ObjectBinding,
    state: Box<ErasedState>,
    observation: Box<ObservationCallback>,
    /// A batch becomes observable only after every selected identity has its owner.
    published: Arc<AtomicBool>,
}
impl ReadyObject {
    /// Retains an already initialized execution owner without copying its numerical payload.
    pub(crate) fn new<S: Send + Sync + 'static>(
        state: S,
        binding: ObjectBinding,
        observation: fn(&S) -> Result<NativeObservation>,
    ) -> Self {
        Self {
            binding,
            state: Box::new(state),
            observation: Box::new(move |state| {
                observation(state.downcast_ref::<S>().ok_or_else(wrong_role)?)
            }),
            published: Arc::new(AtomicBool::new(true)),
        }
    }
    /// Observation reads the shared owner and performs any backend transfer through compute.
    fn observe(&self) -> Result<NativeObservation> {
        self.ensure_published()?;
        (self.observation)(&*self.state)
    }
    /// Role-specific diagnostics borrow the actual cache, not a reconstructed numerical copy.
    #[cfg(any(feature = "algorithms", feature = "structures"))]
    fn with_state<S: Send + Sync + 'static, R>(
        &self,
        action: impl FnOnce(&S) -> Result<R>,
    ) -> Result<R> {
        self.ensure_published()?;
        action(self.state.downcast_ref::<S>().ok_or_else(wrong_role)?)
    }
    fn ensure_published(&self) -> Result<()> {
        if self.published.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(Error::new(
                ErrorKind::Execution,
                "the complete materialization batch has not been published",
            ))
        }
    }
}
fn wrong_role() -> Error {
    Error::new(
        ErrorKind::Execution,
        "this identity was materialized through another mathematical role; use its shared numerical observation",
    )
}

/// Private adaptation between a mathematical role and its existing specialized owner.
pub(crate) trait MaterializationRole {
    type State: Send + Sync + 'static;
    fn materialization_definition(&self) -> &InferredDefinition;
    fn initialize_object(&self, context: &ExecutionContext) -> Result<ReadyObject>;
}

/// The single public in-place transition; duplicate aliases are rejected before initialization.
pub(crate) fn materialize_object<O: MaterializationRole>(
    object: &O,
    context: &ExecutionContext,
) -> Result<()> {
    let definition = object.materialization_definition();
    let captured = crate::preparation::CapturedObject::new(definition.clone());
    let mut reservations = {
        let _configuration = crate::object::configuration_snapshot();
        let mut cells = std::collections::BTreeMap::new();
        captured.collect_materializations(&mut cells);
        cells
            .into_iter()
            .map(|(key, cell)| Ok((key, cell.reserve()?)))
            .collect::<Result<Vec<_>>>()?
    };
    let owner = object.initialize_object(context)?;
    let index = reservations
        .binary_search_by_key(&definition.key(), |(key, _)| *key)
        .map_err(|_| {
            Error::new(
                ErrorKind::Execution,
                "materialization root has no reserved identity",
            )
        })?;
    let (_, reservation) = &mut reservations[index];
    reservation.store(owner)?;
    reservation.commit();
    Ok(())
}
/// Mutation of initializer/requirements is unavailable after the owner starts binding.
pub(crate) fn ensure_unmaterialized<O: MaterializationRole>(object: &O) -> Result<()> {
    match object.materialization_definition().node.materialized.get() {
        Some(state) => state.ensure_unmaterialized(),
        None => Ok(()),
    }
}
/// A read-only snapshot validates alias requirements against the one fixed live binding.
pub(crate) fn observe_object<O: MaterializationRole>(object: &O) -> Result<NativeObservation> {
    let definition = object.materialization_definition();
    definition.node.materialization().with(|state| {
        validate_binding(definition, &state.binding)?;
        state.observe()
    })
}
/// Borrows specialized diagnostics through the same identity rather than a public state conversion.
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) fn with_object_state<O: MaterializationRole, R>(
    object: &O,
    action: impl FnOnce(&O::State) -> Result<R>,
) -> Result<R> {
    let definition = object.materialization_definition();
    definition.node.materialization().with(|state| {
        validate_binding(definition, &state.binding)?;
        state.with_state(action)
    })
}
fn validate_binding(definition: &InferredDefinition, binding: &ObjectBinding) -> Result<()> {
    definition
        .domains
        .intersection(definition.node.domain.admissible())?
        .intersection(
            crate::preparation::representation_domain(binding.representation)?.admissible(),
        )?;
    if let Some(required) = definition
        .representation
        .filter(|required| *required != binding.representation)
    {
        return Err(Error::new(
            ErrorKind::Representation,
            format!(
                "alias requires {required}, but this live owner is bound to {}; request an explicit independent conversion",
                binding.representation
            ),
        ));
    }
    if let Some(required) = definition
        .storage
        .filter(|required| required.name() != binding.storage)
    {
        return Err(Error::new(
            ErrorKind::Representation,
            format!(
                "alias requires {} storage, but this live owner uses {}",
                required.name(),
                binding.storage
            ),
        ));
    }
    if definition
        .integer_bounds
        .is_some_and(|required| Some(required) != binding.integer_bounds)
    {
        return Err(Error::new(
            ErrorKind::Domain,
            "alias lifetime bounds conflict with the materialized owner's fixed bounds",
        ));
    }
    Ok(())
}

/// A collection root observes the collection's single owner, including later retained writes.
struct CollectionRoot<S> {
    owner: Materialization<S>,
    slot: usize,
}

/// Existing collection owners expose only retained-root observations and fixed metadata.
pub(crate) trait CollectionOwner: Send + Sync + 'static {
    fn root_binding(
        &self,
        root: &crate::preparation::CapturedObject,
    ) -> Result<(usize, ObjectBinding)>;
    fn observe_slot(&self, slot: usize) -> Result<NativeObservation>;
}
fn observe_collection_root<S: CollectionOwner>(
    root: &CollectionRoot<S>,
) -> Result<NativeObservation> {
    root.owner.with(|owner| owner.observe_slot(root.slot))
}

/// Reserves the complete selected root set and atomically publishes one retained owner.
/// No initializer runs if any selected identity already belongs to another live owner.
pub(crate) fn materialize_collection<S: CollectionOwner>(
    owner: &Materialization<S>,
    roots: &[crate::preparation::CapturedObject],
    initialize: impl FnOnce() -> Result<S>,
) -> Result<()> {
    let mut owner_reservation = owner.reserve()?;
    let mut selected = std::collections::BTreeMap::new();
    for root in roots {
        selected
            .entry(root.identity.key)
            .or_insert_with(|| root.clone());
    }
    let mut reserved = {
        let _configuration = crate::object::configuration_snapshot();
        let mut cells = std::collections::BTreeMap::new();
        for root in roots {
            root.collect_materializations(&mut cells);
        }
        cells
            .into_iter()
            .map(|(key, cell)| Ok((key, cell.reserve()?)))
            .collect::<Result<Vec<_>>>()?
    };
    let state = initialize()?;
    let publication = Arc::new(AtomicBool::new(false));
    let bindings = selected
        .iter()
        .map(|(key, root)| Ok((*key, state.root_binding(root)?)))
        .collect::<Result<Vec<_>>>()?;
    owner_reservation.store(state)?;
    for (key, (slot, binding)) in bindings {
        let index = reserved
            .binary_search_by_key(&key, |(identity, _)| *identity)
            .map_err(|_| {
                Error::new(
                    ErrorKind::Execution,
                    "collection root has no reserved identity",
                )
            })?;
        let (_, reservation) = &mut reserved[index];
        let mut ready = ReadyObject::new(
            CollectionRoot {
                owner: owner.clone(),
                slot,
            },
            binding,
            observe_collection_root::<S>,
        );
        ready.published = Arc::clone(&publication);
        reservation.store(ready)?;
    }
    publication.store(true, Ordering::Release);
    for (key, reservation) in &mut reserved {
        if selected.contains_key(key) {
            reservation.commit();
        }
    }
    owner_reservation.commit();
    Ok(())
}

/// Adapts existing qualified numerical owners without introducing another execution path.
macro_rules! materializable_role {
    ($object:ty, $state:ty, |$this:ident| $definition:expr, |$ready:ident| $observation:expr) => {
        impl crate::execution::MaterializationRole for $object {
            type State = $state;
            fn materialization_definition(&$this) -> &crate::object::InferredDefinition { $definition }
            fn initialize_object(&self, context: &crate::execution::ExecutionContext) -> crate::Result<crate::execution::ReadyObject> {
                let prepared = self.prepare(context)?;
                let report = prepared.binding_report();
                let output = *report.outputs.first().ok_or_else(|| crate::Error::new(crate::ErrorKind::Execution, "materialization plan has no output"))?;
                let binding = report.objects[output].clone();
                let state: Self::State = prepared.instantiate()?;
                fn observation($ready: &$state) -> crate::Result<crate::preparation::value::NativeObservation> { $observation }
                Ok(crate::execution::ReadyObject::new(state, binding, observation))
            }
        }
        impl $object {
            /// Initializes this existing identity once; failure leaves it unmaterialized.
            pub fn materialize(&mut self, context: &crate::execution::ExecutionContext) -> crate::Result<()> {
                crate::execution::materialize_object(self, context)
            }
        }
    };
}
pub(crate) use materializable_role;
