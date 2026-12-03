//! Retained snapshots use the same file framing as individual mathematical owners.
use super::StateCheckpoint;
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointMetadata {
    schema_version: u32,
    program_revision: String,
    completed_steps: u64,
}
impl StateCheckpoint {
    /// Prepares writing an already captured coherent checkpoint without another numerical observation.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Record::described(
                "state_checkpoint",
                &CheckpointMetadata {
                    schema_version: self.schema_version(),
                    program_revision: self.program_revision().to_owned(),
                    completed_steps: self.completed_steps(),
                },
                self.owner_objects().to_vec(),
            )
        })
    }
    /// Prepares a raw checkpoint read; restore against a prepared program performs numerical filling.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            let count = record.objects.len();
            let (metadata, objects): (CheckpointMetadata, _) =
                record.into_described("state_checkpoint", count)?;
            Self::from_parts(
                metadata.schema_version,
                metadata.program_revision,
                metadata.completed_steps,
                objects,
            )
        })
    }
}
