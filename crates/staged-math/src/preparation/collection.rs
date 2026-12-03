#[cfg(feature = "structures")]
mod derivation;
mod hybrid;
use super::{
    collector::{CapturedObject, ObjectIdentity},
    graph,
    plan::{BindingReport, execution_error},
    value::{NativeObservation, ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result};
#[cfg(feature = "structures")]
pub(crate) use derivation::{convert_roots, derive_roots};
use staged_compute::{
    Definition, ExecutionContext, Input, Instance, KernelContext, Observation, Prepared, Value,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// Included roots retain only weak identity tokens after preparation.
pub(crate) struct CollectionBindings {
    pub(crate) report: BindingReport,
    pub(crate) metadata: Vec<ObjectMetadata>,
    pub(crate) slots: HashMap<usize, usize>,
    /// Weak control blocks prevent pointer reuse without keeping input payload alive.
    pub(super) _identities: Vec<ObjectIdentity>,
}
impl CollectionBindings {
    /// An included definition selects a retained root; lookup cannot impose a new binding.
    pub(crate) fn slot(
        &self,
        key: usize,
        requirements: super::collector::ObjectRequirements,
    ) -> Result<usize> {
        let slot = *self.slots.get(&key).ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "mathematical object was not included in this collection's preparation",
            )
        })?;
        let metadata = &self.metadata[slot];
        requirements
            .domains
            .intersection(requirements.domain.admissible())?
            .intersection(
                super::resolve::representation_domain(metadata.representation)?.admissible(),
            )
            .map_err(|error| {
                Error::new(
                    error.kind(),
                    "lookup cannot change the object's prepared mathematical domain",
                )
            })?;
        if requirements
            .representation
            .is_some_and(|required| required != metadata.representation)
        {
            return Err(Error::new(
                ErrorKind::Representation,
                format!(
                    "ready object is bound to {}; lookup cannot change its representation",
                    metadata.representation
                ),
            ));
        }
        if requirements
            .storage
            .is_some_and(|storage| storage != metadata.storage)
        {
            return Err(Error::new(
                ErrorKind::Representation,
                "lookup cannot change the object's prepared storage",
            ));
        }
        if requirements
            .integer_bounds
            .is_some_and(|required| metadata.integer_bounds != Some(required))
        {
            return Err(Error::new(
                ErrorKind::Domain,
                "lookup cannot change the object's prepared integer lifetime bounds",
            ));
        }
        Ok(slot)
    }
}
pub(crate) struct PreparedCollection {
    compute: Prepared<ResidentObjects>,
    pub(crate) bindings: Arc<CollectionBindings>,
}
impl PreparedCollection {
    pub(crate) fn initialize(&self) -> Result<Instance<ResidentObjects>> {
        self.compute.initialize().map_err(execution_error)
    }
}

/// Compute owns the entire collection's initialization and resource lifetime.
pub(crate) struct ResidentObjects {
    pub(super) values: Vec<ResidentValue>,
}
impl Value for ResidentObjects {
    type Metadata = Vec<ObjectMetadata>;
    type Snapshot = Vec<NativeObservation>;
    fn metadata(&self) -> Self::Metadata {
        self.values.iter().map(Value::metadata).collect()
    }
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        self.values.iter().flat_map(Value::buffers).collect()
    }
    fn observe(&self, context: &KernelContext<'_>) -> staged_compute::Result<Self::Snapshot> {
        self.values
            .iter()
            .map(|value| value.observe(context))
            .collect()
    }
}

pub(crate) fn prepare_collection(
    roots: &[CapturedObject],
    context: &ExecutionContext,
) -> Result<PreparedCollection> {
    let mut graph = graph::bind(roots)?;
    let mut slots = HashMap::new();
    let mut identities = Vec::new();
    let mut seen = HashSet::new();
    for root in roots {
        if seen.insert(root.identity.key) {
            slots.insert(root.identity.key, identities.len());
            identities.push(root.identity.clone());
        }
    }
    let components = hybrid::loaders(&mut graph, context)?;
    let metadata = graph.metadata.clone();
    let root_count = metadata.len();
    let input = Input::deferred(metadata, move |context| {
        let mut roots: Vec<Option<ResidentValue>> = (0..root_count).map(|_| None).collect();
        for (slots, initialize, target) in &components {
            let values = context.on_target(*target, |context| initialize(context))?;
            for (slot, value) in slots.iter().zip(values) {
                roots[*slot] = Some(value);
            }
        }
        let values = roots
            .into_iter()
            .map(|root| {
                root.ok_or_else(|| {
                    staged_compute::Error::new(
                        staged_compute::Phase::Initialization,
                        "missing included mathematical object",
                    )
                })
            })
            .collect::<staged_compute::Result<_>>()?;
        Ok(ResidentObjects { values })
    });
    let compute = Definition::input(input)
        .prepare(context)
        .map_err(execution_error)?;
    Ok(PreparedCollection {
        compute,
        bindings: Arc::new(CollectionBindings {
            report: graph.report,
            metadata: graph.metadata,
            slots,
            _identities: identities,
        }),
    })
}

/// Readback addresses one included object, without copying unrelated roots.
pub(crate) struct RootObservation(pub(crate) usize);
impl Observation<ResidentObjects> for RootObservation {
    type Output = NativeObservation;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        state: &ResidentObjects,
    ) -> staged_compute::Result<Self::Output> {
        state.values[self.0].observe(context)
    }
}
pub(crate) fn observe_root(
    instance: &Instance<ResidentObjects>,
    slot: usize,
) -> Result<NativeObservation> {
    instance
        .observe_with(RootObservation(slot))
        .map_err(execution_error)
}
