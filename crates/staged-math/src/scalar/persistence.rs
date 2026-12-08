//! Scalar persistence retains raw source metadata until ordinary initialization.
use super::{Scalar, ScalarObservation, ScalarState};
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
impl Scalar {
    /// Prepares a canonical write of this materialized identity; capture and I/O wait for execution.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Ok(Record::single("scalar", self.observe()?.encoded_object()?))
        })
    }
    /// Prepares a canonical read without opening its endpoint or filling a scalar.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            record.into_single("scalar")?.scalar_definition()
        })
    }
}
impl PreparedDeserialization<'_, Scalar> {
    /// Describes explicit launch-time conversion into one new scalar representation.
    pub fn with_conversion_to<R: super::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            record
                .into_single("scalar")?
                .converted_scalar_definition::<R>()
        })
    }
    /// Rejects numerical changes when the new scalar owner initializes.
    pub fn with_exact_conversion_to<R: super::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            record
                .into_single("scalar")?
                .exactly_converted_scalar_definition::<R>()
        })
    }
}
macro_rules! save {
    ($($object:ty),*) => {$ (
        impl $object {
            /// Prepares I/O; coherent current values are captured only when the plan executes.
            pub fn prepare_serialization_to<'a>(&'a self, destination: impl Into<SerializationDestination<'a>>) -> Result<PreparedSerialization<'a>> {
                PreparedSerialization::new(destination, move || Ok(Record::single("scalar", self.encoded_object()?)))
            }
        }
    )*};
}
save!(ScalarState, ScalarObservation);

impl crate::execution::InputSchemaObject for Scalar {
    fn input_descriptor(&self) -> Result<crate::execution::InputDescriptor> {
        Ok(crate::execution::InputDescriptor {
            role: "scalar".into(),
            metadata: serde_json::Value::Null,
        })
    }
    fn encode_input(observation: ScalarObservation) -> Result<crate::input::EncodedObject> {
        observation.encoded_object()
    }
}
