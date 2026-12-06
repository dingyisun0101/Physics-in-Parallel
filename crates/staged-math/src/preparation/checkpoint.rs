//! Restores only canonical owner inputs; the original alias graph retains its validated sharing.
use super::{
    collection::ResidentObjects,
    general::{GeneralPlan, failure},
    retained::PreparedRetained,
};
use crate::{Error, ErrorKind, Result, input::EncodedObject};
use staged_compute::{Input, KernelContext, Observation, Value};
use std::sync::Arc;

/// One coherent state observation encodes canonical owners without duplicated aliases.
pub(crate) struct CheckpointObservation {
    pub(crate) owner_slots: Arc<[usize]>,
}
impl Observation<ResidentObjects> for CheckpointObservation {
    type Output = Vec<EncodedObject>;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        state: &ResidentObjects,
    ) -> staged_compute::Result<Self::Output> {
        self.owner_slots
            .iter()
            .map(|slot| {
                let value = &state.values[*slot];
                let observation = value.observe(context)?;
                crate::input::encode_object(&observation.values, &observation.metadata)
                    .map_err(failure)
            })
            .collect()
    }
}
impl PreparedRetained {
    /// Header and source bindings are checked before any decoder or initializer runs.
    pub(crate) fn restore(
        &self,
        owners: &[EncodedObject],
        completed_steps: u64,
    ) -> Result<staged_compute::StatefulInstance<ResidentObjects>> {
        if owners.len() != self.owner_slots.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "checkpoint canonical owner count differs from the prepared program",
            ));
        }
        let sources = owners
            .iter()
            .map(EncodedObject::retained_source)
            .collect::<Result<Vec<_>>>()?;
        let graph = super::graph::bind_with_equalities(&sources, &[], true)?;
        let expected = self
            .owner_slots
            .iter()
            .map(|slot| self.program.metadata[*slot].clone())
            .collect::<Vec<_>>();
        for (slot, (actual, expected)) in graph.metadata.iter().zip(expected).enumerate() {
            if actual.axes != expected.axes {
                return Err(Error::new(
                    ErrorKind::Indices,
                    format!(
                        "checkpoint owner {} has different mathematical axes from the prepared program",
                        slot + 1
                    ),
                ));
            }
            if actual.representation != expected.representation {
                return Err(Error::new(
                    ErrorKind::Representation,
                    format!(
                        "checkpoint owner {} uses {}; the prepared owner requires {}; restoration never casts",
                        slot + 1,
                        actual.representation,
                        expected.representation
                    ),
                ));
            }
            if actual.storage != expected.storage {
                return Err(Error::new(
                    ErrorKind::Representation,
                    format!(
                        "checkpoint owner {} uses {} storage; the prepared owner requires {}",
                        slot + 1,
                        actual.storage.name(),
                        expected.storage.name()
                    ),
                ));
            }
            if actual.integer_bounds != expected.integer_bounds {
                return Err(Error::new(
                    ErrorKind::Domain,
                    format!(
                        "checkpoint owner {} has different fixed integer lifetime bounds from the prepared program",
                        slot + 1
                    ),
                ));
            }
        }
        let loader = GeneralPlan::compile(&graph)?;
        let program = Arc::clone(&self.program);
        #[cfg(feature = "algorithms")]
        let owner_slots = Arc::clone(&self.owner_slots);
        let source = Input::deferred(program.metadata.clone(), move |context| {
            #[allow(
                unused_mut,
                reason = "algorithm snapshots are reconstructed only when that layer is enabled"
            )]
            let mut owners = loader.instantiate(context)?;
            #[cfg(feature = "algorithms")]
            for (slot, node) in &program.snapshots {
                let input = owner_slots
                    .iter()
                    .position(|owner| owner == slot)
                    .expect("prepared snapshots are canonical owners");
                owners[input].storage =
                    program
                        .plan
                        .restore_snapshot(context, *node, &owners[input])?;
            }
            let values = program
                .restoration
                .evaluate(&program.plan, context, &owners)?;
            Ok(ResidentObjects { values })
        });
        self.compute
            .restore(source, completed_steps)
            .map_err(super::execution_error)
    }
}
