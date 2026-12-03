//! Typed source adaptation leaves the model's ordinary in-memory input structure unchanged.
use super::ModelInputBatch;
use crate::{
    Error, ErrorKind, Result,
    execution::{Initializers, MathematicalModel, ModelInputSource},
    input::EncodedObject,
    object::InferredDefinition,
    scalar::Representation,
    serialization::{PreparedDeserialization, SerializationSource},
};
use std::{collections::HashMap, marker::PhantomData};
pub(super) struct Conversion {
    pub(super) define: fn(&EncodedObject) -> Result<InferredDefinition>,
}
enum Source<'a> {
    File(PreparedDeserialization<'a, ModelInputBatch>),
    Batch(ModelInputBatch),
}
/// Prepared complete input source; its type parameter is the model's Rust input structure, not a dtype.
pub struct PreparedModelInputSource<'a, Inputs> {
    source: Source<'a>,
    conversions: HashMap<String, Conversion>,
    inputs: PhantomData<fn() -> Inputs>,
}
/// Retains one canonical source for a future model `initialize_from` or `prepare_from` call.
/// The model's input-structure type is inferred by that call.
pub fn prepare_model_inputs_from<'a, Inputs>(
    source: impl Into<SerializationSource<'a>>,
) -> Result<PreparedModelInputSource<'a, Inputs>> {
    Ok(PreparedModelInputSource {
        source: Source::File(ModelInputBatch::prepare_deserialization_from(source)?),
        conversions: HashMap::new(),
        inputs: PhantomData,
    })
}
impl<Inputs> PreparedModelInputSource<'_, Inputs> {
    pub(super) fn from_batch(batch: ModelInputBatch) -> Self {
        Self {
            source: Source::Batch(batch),
            conversions: HashMap::new(),
            inputs: PhantomData,
        }
    }
    /// Requests one explicit conversion for a named input, leaving other dtypes independently bound.
    pub fn with_conversion_for<R: Representation>(self, key: impl Into<String>) -> Result<Self> {
        self.conversion(key, |source| source.converted::<R>(false))
    }
    /// Requires exact numerical round trips when this input initializes in its new representation.
    pub fn with_exact_conversion_for<R: Representation>(
        self,
        key: impl Into<String>,
    ) -> Result<Self> {
        self.conversion(key, |source| source.converted::<R>(true))
    }
    fn conversion(
        mut self,
        key: impl Into<String>,
        define: fn(&EncodedObject) -> Result<InferredDefinition>,
    ) -> Result<Self> {
        let key = key.into();
        if key.trim().is_empty() || self.conversions.contains_key(&key) {
            return Err(Error::new(
                ErrorKind::Representation,
                "choose an explicit conversion target once per nonempty model input key",
            ));
        }
        self.conversions.insert(key, Conversion { define });
        Ok(self)
    }
}
impl<Inputs> ModelInputSource<Inputs> for PreparedModelInputSource<'_, Inputs> {
    fn initializers_for<Model: MathematicalModel<Inputs = Inputs> + ?Sized>(
        self,
        model: &Model,
    ) -> Result<Initializers> {
        let schema = model.input_schema()?;
        let batch = match self.source {
            Source::File(source) => source.execute()?,
            Source::Batch(batch) => batch,
        };
        schema.bind(&batch, &self.conversions)
    }
}
