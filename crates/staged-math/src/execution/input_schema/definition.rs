//! Input registration captures mathematical identities locally and persists only stable field keys.
use super::batch::{InputEntry, ModelInputBatch};
use crate::{
    Error, ErrorKind, Result,
    execution::{InitializableObject, Initializers, StatefulObjectCollectionState},
    input::EncodedObject,
    preparation::CapturedObject,
};
use std::{collections::HashSet, sync::Arc};

/// Role metadata is mathematical structure; it contains no process-local object identity.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct InputDescriptor {
    pub(crate) role: String,
    pub(crate) metadata: serde_json::Value,
}
/// Closed role adapters keep model schemas independent of higher mathematical layer imports.
pub(crate) trait InputSchemaObject:
    InitializableObject + Clone + Send + Sync + 'static
{
    fn input_descriptor(&self) -> Result<InputDescriptor>;
    fn encode_input(observation: Self::Observation) -> Result<EncodedObject>;
    fn validate_input_descriptor(&self, descriptor: &InputDescriptor) -> Result<()> {
        let expected = self.input_descriptor()?;
        if expected.role != descriptor.role || expected.metadata != descriptor.metadata {
            return Err(Error::new(
                ErrorKind::Domain,
                "model input role or structural metadata differs from its declaration",
            ));
        }
        Ok(())
    }
}
type Capture = Arc<dyn Fn(&StatefulObjectCollectionState) -> Result<EncodedObject> + Send + Sync>;
type Validate = Arc<dyn Fn(&InputDescriptor) -> Result<()> + Send + Sync>;

/// A mathematical declaration supported by stable model input schemas.
/// This closed marker supports generic registration without exposing wire metadata or graph identities.
#[allow(
    private_bounds,
    reason = "canonical input roles use a closed internal metadata protocol"
)]
pub trait ModelInputObject: InputSchemaObject {}
impl<Object: InputSchemaObject> ModelInputObject for Object {}
#[derive(Clone)]
struct Input {
    key: String,
    declaration: CapturedObject,
    descriptor: InputDescriptor,
    capture: Capture,
    validate: Validate,
}
/// A stable application-authored schema for a model's uninitialized numerical inputs.
/// Keys identify semantic fields, independently of optional display names or axis labels.
#[derive(Clone)]
pub struct ModelInputSchema {
    pub(super) revision: String,
    inputs: Vec<Input>,
}
impl ModelInputSchema {
    /// Establishes the model input schema revision; it must change when field meaning changes.
    pub fn new(revision: impl Into<String>) -> Result<Self> {
        let revision = revision.into();
        if revision.trim().is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "model input schema requires a nonempty stable revision",
            ));
        }
        Ok(Self {
            revision,
            inputs: Vec::new(),
        })
    }
    /// Registers an input once; duplicate keys, aliases and existing initializers are errors.
    pub fn with_input<Object: ModelInputObject>(
        mut self,
        key: impl Into<String>,
        object: &Object,
    ) -> Result<Self> {
        let key = key.into();
        let declaration = object.capture();
        if key.trim().is_empty() || self.inputs.iter().any(|input| input.key == key) {
            return Err(Error::new(
                ErrorKind::Domain,
                "model input keys must be nonempty and unique",
            ));
        }
        if !declaration.is_uninitialized_input() {
            return Err(Error::new(
                ErrorKind::Domain,
                "model schemas register uninitialized declarations, not existing initializers or derived expressions",
            ));
        }
        if self
            .inputs
            .iter()
            .any(|input| input.declaration.identity.key == declaration.identity.key)
        {
            return Err(Error::new(
                ErrorKind::Aliasing,
                "an input declaration or alias is already registered under another key",
            ));
        }
        let descriptor = object.input_descriptor()?;
        let observed = object.clone();
        let validated = object.clone();
        self.inputs.push(Input {
            key,
            declaration,
            descriptor,
            capture: Arc::new(move |state| Object::encode_input(state.observe(&observed)?)),
            validate: Arc::new(move |source| validated.validate_input_descriptor(source)),
        });
        Ok(self)
    }
    /// Borrows the stable schema revision, independently of runtime allocation identities.
    pub fn revision(&self) -> &str {
        &self.revision
    }
    /// Lists semantic input keys in registration order; mathematical axis names remain optional.
    pub fn input_keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.inputs.iter().map(|input| input.key.as_str())
    }
    /// Captures current registered values as inputs for another launch, without serializing equations.
    pub fn capture_from(&self, state: &StatefulObjectCollectionState) -> Result<ModelInputBatch> {
        let entries = self
            .inputs
            .iter()
            .map(|input| {
                Ok(InputEntry {
                    key: input.key.clone(),
                    descriptor: input.descriptor.clone(),
                    object: (input.capture)(state)?,
                })
            })
            .collect::<Result<_>>()?;
        ModelInputBatch::new(self.revision.clone(), entries)
    }
    /// Validates a complete raw batch and associates sources without numerical decoding or filling.
    pub fn initializers_from(&self, batch: &ModelInputBatch) -> Result<Initializers> {
        self.bind(batch, &std::collections::HashMap::new())
    }
    pub(super) fn bind(
        &self,
        batch: &ModelInputBatch,
        conversions: &std::collections::HashMap<String, super::source::Conversion>,
    ) -> Result<Initializers> {
        if self.revision != batch.revision() {
            return Err(Error::new(
                ErrorKind::Domain,
                format!(
                    "model input schema revision differs: expected {:?}, found {:?}",
                    self.revision,
                    batch.revision()
                ),
            ));
        }
        let known: HashSet<_> = self.inputs.iter().map(|input| input.key.as_str()).collect();
        let entries: std::collections::HashMap<_, _> = batch
            .entries
            .iter()
            .map(|entry| (entry.key.as_str(), entry))
            .collect();
        for entry in &batch.entries {
            if !known.contains(entry.key.as_str()) {
                return Err(Error::new(
                    ErrorKind::Domain,
                    format!("unknown model input {:?}", entry.key),
                ));
            }
        }
        for key in conversions.keys() {
            if !known.contains(key.as_str()) {
                return Err(Error::new(
                    ErrorKind::Domain,
                    format!("conversion names unknown model input {key:?}"),
                ));
            }
        }
        let mut sources = Initializers::new();
        for input in &self.inputs {
            let entry = entries.get(input.key.as_str()).ok_or_else(|| {
                Error::new(
                    ErrorKind::Domain,
                    format!("missing model input {:?}", input.key),
                )
            })?;
            (input.validate)(&entry.descriptor)?;
            let definition = if let Some(conversion) = conversions.get(&input.key) {
                (conversion.define)(&entry.object)?
            } else {
                entry.object.definition()?
            };
            sources = sources
                .with_captured_source(input.declaration.clone(), CapturedObject::new(definition))?;
        }
        Ok(sources)
    }
}
