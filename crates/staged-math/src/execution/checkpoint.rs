//! Mathematical checkpoint contents are independent of files, atomic replacement and study policy.
use super::{PreparedStatefulObjectCollection, StatefulObjectCollectionState};
use crate::{
    Error, ErrorKind, Result,
    input::{ByteOrder, EncodedObject},
};
use std::sync::Arc;

/// Version of retained-owner metadata and the completed-transition counter.
pub const STATE_CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Raw encoded canonical owners for one application-identified retained program.
///
/// The application supplies a stable revision identifying equations, constants,
/// update order and owner inclusion order. All mutable numerical and stochastic
/// state must be included in the retained collection. External callback state is
/// outside this format. A checkpoint does not serialize executable closures.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(try_from = "CheckpointWire", into = "CheckpointWire")
)]
pub struct StateCheckpoint {
    /// Retained header schema; numerical owners retain their own schema versions.
    schema_version: u32,
    /// Application-authored identity of equations, constants and owner order.
    program_revision: String,
    /// Successful transitions completed before the saved numerical state.
    completed_steps: u64,
    /// Independent raw canonical owners, excluding alias duplicates.
    owner_objects: Vec<EncodedObject>,
}
impl StateCheckpoint {
    /// Validates header and owner sources without filling any numerical state.
    pub fn from_parts(
        schema_version: u32,
        program_revision: impl Into<String>,
        completed_steps: u64,
        owner_objects: Vec<EncodedObject>,
    ) -> Result<Self> {
        let program_revision = program_revision.into();
        if schema_version != STATE_CHECKPOINT_SCHEMA_VERSION {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "unsupported retained-state checkpoint schema",
            ));
        }
        if program_revision.trim().is_empty() || owner_objects.is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "checkpoint requires a nonempty program revision and at least one canonical owner",
            ));
        }
        Ok(Self {
            schema_version,
            program_revision,
            completed_steps,
            owner_objects,
        })
    }
    /// Reports this checkpoint header's schema, independently of object wire versions.
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }
    /// Borrows the application-authored revision; it is never inferred from matching shapes.
    pub fn program_revision(&self) -> &str {
        &self.program_revision
    }
    /// Counts complete successful transitions preceding this snapshot.
    pub fn completed_steps(&self) -> u64 {
        self.completed_steps
    }
    /// Borrows raw canonical owner sources in prepared inclusion order, excluding aliases.
    pub fn owner_objects(&self) -> &[EncodedObject] {
        &self.owner_objects
    }
}
impl StatefulObjectCollectionState {
    /// Captures coherent canonical owners once; failed states cannot be checkpointed.
    pub fn checkpoint(
        &self,
        program_revision: impl Into<String>,
        byte_order: ByteOrder,
    ) -> Result<StateCheckpoint> {
        let program_revision = program_revision.into();
        if program_revision.trim().is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "checkpoint program revision must not be empty",
            ));
        }
        let owners = self
            .instance
            .observe_with(crate::preparation::CheckpointObservation {
                owner_slots: Arc::clone(&self.owner_slots),
                byte_order,
            })
            .map_err(crate::preparation::execution_error)?;
        StateCheckpoint::from_parts(
            STATE_CHECKPOINT_SCHEMA_VERSION,
            program_revision,
            self.completed_steps(),
            owners,
        )
    }
}
impl PreparedStatefulObjectCollection {
    /// Restores independent owners and aliases without rerunning initializers or rebinding types.
    /// Revision, owner order, axes, representation, storage and lifetime bounds must match.
    pub fn restore(
        &self,
        checkpoint: &StateCheckpoint,
        program_revision: &str,
    ) -> Result<StatefulObjectCollectionState> {
        if checkpoint.program_revision() != program_revision {
            return Err(Error::new(
                ErrorKind::Domain,
                "checkpoint program revision differs; explicitly migrate changed equations or owner order",
            ));
        }
        Ok(StatefulObjectCollectionState {
            instance: self
                .prepared
                .restore(checkpoint.owner_objects(), checkpoint.completed_steps())?,
            bindings: Arc::clone(&self.prepared.bindings),
            owner_slots: Arc::clone(&self.prepared.owner_slots),
        })
    }
}
/// Serde checks the same constructor contract and rejects unknown fields.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointWire {
    schema_version: u32,
    program_revision: String,
    completed_steps: u64,
    owner_objects: Vec<EncodedObject>,
}
#[cfg(feature = "serde")]
impl From<StateCheckpoint> for CheckpointWire {
    fn from(value: StateCheckpoint) -> Self {
        Self {
            schema_version: value.schema_version,
            program_revision: value.program_revision,
            completed_steps: value.completed_steps,
            owner_objects: value.owner_objects,
        }
    }
}
#[cfg(feature = "serde")]
impl TryFrom<CheckpointWire> for StateCheckpoint {
    type Error = Error;
    fn try_from(value: CheckpointWire) -> Result<Self> {
        Self::from_parts(
            value.schema_version,
            value.program_revision,
            value.completed_steps,
            value.owner_objects,
        )
    }
}
