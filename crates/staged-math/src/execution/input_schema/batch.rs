//! Whole-model batches retain canonical numerical sources rather than executable recipes.
use super::definition::InputDescriptor;
use crate::{
    Error, ErrorKind, Result,
    input::EncodedObject,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
use std::collections::HashSet;
#[derive(Clone)]
pub(super) struct InputEntry {
    pub(super) key: String,
    pub(super) descriptor: InputDescriptor,
    pub(super) object: EncodedObject,
}
/// Immutable canonical input data for one stable model schema; values decode at initialization.
#[derive(Clone)]
pub struct ModelInputBatch {
    revision: String,
    pub(super) entries: Vec<InputEntry>,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchMetadata {
    schema_version: u32,
    revision: String,
    inputs: Vec<EntryMetadata>,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryMetadata {
    key: String,
    descriptor: InputDescriptor,
}
impl ModelInputBatch {
    pub(super) fn new(revision: String, entries: Vec<InputEntry>) -> Result<Self> {
        let mut keys = HashSet::new();
        if revision.trim().is_empty()
            || entries
                .iter()
                .any(|entry| entry.key.trim().is_empty() || !keys.insert(entry.key.as_str()))
        {
            return Err(Error::new(
                ErrorKind::Domain,
                "canonical model inputs require a stable revision and unique nonempty field keys",
            ));
        }
        Ok(Self { revision, entries })
    }
    /// Borrows the model schema revision, with no decoded numerical values.
    pub fn revision(&self) -> &str {
        &self.revision
    }
    /// Lists saved semantic keys; matching shapes never substitute for these identities.
    pub fn input_keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.iter().map(|entry| entry.key.as_str())
    }
    /// Prepares one canonical write for every input in this immutable batch.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Record::described(
                "model_inputs",
                &BatchMetadata {
                    schema_version: 1,
                    revision: self.revision.clone(),
                    inputs: self
                        .entries
                        .iter()
                        .map(|entry| EntryMetadata {
                            key: entry.key.clone(),
                            descriptor: entry.descriptor.clone(),
                        })
                        .collect(),
                },
                self.entries
                    .iter()
                    .map(|entry| entry.object.clone())
                    .collect(),
            )
        })
    }
    /// Prepares whole-batch metadata and raw-byte loading; no numerical owners are filled.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            let count = record.objects.len();
            let (metadata, objects): (BatchMetadata, _) =
                record.into_described("model_inputs", count)?;
            if metadata.schema_version != 1 || metadata.inputs.len() != objects.len() {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "canonical model input metadata has an unsupported version or inconsistent field count",
                ));
            }
            Self::new(
                metadata.revision,
                metadata
                    .inputs
                    .into_iter()
                    .zip(objects)
                    .map(|(metadata, object)| InputEntry {
                        key: metadata.key,
                        descriptor: metadata.descriptor,
                        object,
                    })
                    .collect(),
            )
        })
    }
    /// Supplies an already loaded batch to a model without repeating file I/O.
    pub fn into_source<Inputs>(self) -> super::PreparedModelInputSource<'static, Inputs> {
        super::source::PreparedModelInputSource::from_batch(self)
    }
}
